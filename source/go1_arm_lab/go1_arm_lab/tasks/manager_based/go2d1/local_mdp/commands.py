# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sub-module containing command generators for pose tracking."""

from __future__ import annotations
from dataclasses import MISSING

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.utils import configclass
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, FRAME_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.math import combine_frame_transforms, compute_pose_error, quat_from_euler_xyz, quat_unique, subtract_frame_transforms
from ..util.torch_utils import euler_from_quat_wxyz, quat_apply_wxyz, sphere2cart, quat_mul_wxyz
from ..util.markers import SPHERE_MARKER_CFG

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedEnv
    
class HemispherePoseCommand(CommandTerm):

    cfg: HemispherePoseCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: HemispherePoseCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)
        
        # extract the robot and body index for which the command is generated
        self.robot: Articulation = env.scene[cfg.asset_name]

        self.body_idx = self.robot.find_bodies(cfg.body_name)[0][0]

        # create buffers
        # -- commands: (x, y, z, qw, qx, qy, qz) in root frame
        self.pose_command_b = torch.zeros(self.num_envs, 7, device=self.device)
        self.pose_command_b[:, 3] = 1.0
        self.pose_command_w = torch.zeros_like(self.pose_command_b)
        
        # configuration constants for spherical coordinate system
        self.arm_base_offset = torch.tensor([
            cfg.sphere_center.x_offset, 
            cfg.sphere_center.y_offset, 
            cfg.sphere_center.z_invariant_offset
        ], device=self.device, dtype=torch.float).repeat(self.num_envs, 1)
        
        # Get terrain height sensor if provided (for rough terrain)
        # If None, z_invariant_offset is treated as absolute world height (for flat terrain)
        self.height_scanner = None
        if cfg.sphere_center.height_scanner_name is not None:
            if cfg.sphere_center.height_scanner_name in env.scene.sensors:
                self.height_scanner = env.scene.sensors[cfg.sphere_center.height_scanner_name]
        
        # -- metrics
        self.metrics["position_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["orientation_error"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        msg = "HemispherePoseCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired pose command. Shape is (num_envs, 7).

        The first three elements correspond to the position, followed by the quaternion orientation in (w, x, y, z).
        """
        return self.pose_command_b

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        # transform command from arm coordinate frame to simulation world frame
        # arm coordinate frame is base yaw-aligned, independent of robot roll/pitch
        sphere_center_world = self._get_ee_goal_spherical_center()
        base_yaw_quat = self._get_base_yaw_quat()
        
        self.pose_command_w[:, :3], self.pose_command_w[:, 3:] = combine_frame_transforms(
            sphere_center_world,
            base_yaw_quat,
            self.pose_command_b[:, :3],
            self.pose_command_b[:, 3:],
        )
        # compute the error
        pos_error, rot_error = compute_pose_error(
            self.pose_command_w[:, :3],
            self.pose_command_w[:, 3:],
            self.robot.data.body_pos_w[:, self.body_idx],
            self.robot.data.body_quat_w[:, self.body_idx],
        )
        self.metrics["position_error"] = torch.norm(pos_error, dim=-1)
        self.metrics["orientation_error"] = torch.norm(rot_error, dim=-1)

    def _resample_command(self, env_ids: Sequence[int]):
        """Sample new pose targets in spherical coordinates and convert to cartesian.
        
        If height_scanner is available, ensures that sampled commands are above terrain height.
        """
        # Create random generator for sampling
        r = torch.empty(len(env_ids), device=self.device)
        
        # Get terrain height if height scanner is available
        if self.height_scanner is not None:
            ray_hits_z = self.height_scanner.data.ray_hits_w[env_ids, :, 2]
            # Check for valid sensor data
            if not (torch.isnan(ray_hits_z).any() or torch.isinf(ray_hits_z).any() or torch.max(torch.abs(ray_hits_z)) > 1e6):
                terrain_height = torch.mean(ray_hits_z, dim=1)
            else:
                terrain_height = None
        else:
            terrain_height = None
        
        # Initialize mask for environments that need resampling
        needs_resample = torch.ones(len(env_ids), dtype=torch.bool, device=self.device)
        max_attempts = 100  # Maximum resampling attempts to avoid infinite loop
        
        # Prepare buffers for all environments
        cart_coords_world = torch.zeros(len(env_ids), 3, device=self.device)
        sphere_coords = torch.zeros(len(env_ids), 3, device=self.device)
        
        for attempt in range(max_attempts):
            if not needs_resample.any():
                break
                
            # Get indices that need resampling
            resample_indices = needs_resample.nonzero(as_tuple=True)[0]
            
            # Sample spherical coordinates (l, pitch, yaw) for environments that need resampling
            sphere_coords[resample_indices, 0] = r[resample_indices].uniform_(*self.cfg.ranges.pos_l)  # radial distance
            sphere_coords[resample_indices, 1] = r[resample_indices].uniform_(*self.cfg.ranges.pos_p)  # polar angle (pitch)
            sphere_coords[resample_indices, 2] = r[resample_indices].uniform_(*self.cfg.ranges.pos_y)  # azimuthal angle (yaw)
            
            # Convert spherical coordinates to cartesian coordinates
            cart_coords = sphere2cart(sphere_coords[resample_indices])
            
            # Get the spherical coordinate system center
            base_yaw_quat = self._get_base_yaw_quat()[env_ids[resample_indices]]
            sphere_center_world = self._get_ee_goal_spherical_center()[env_ids[resample_indices]]
            
            # Transform cartesian coordinates from sphere frame to world frame
            cart_coords_world_rotated = quat_apply_wxyz(base_yaw_quat, cart_coords)
            cart_coords_world[resample_indices] = sphere_center_world + cart_coords_world_rotated
            
            # Check if commands are above terrain height
            if terrain_height is not None:
                above_terrain = cart_coords_world[resample_indices, 2] >= terrain_height[resample_indices]
                needs_resample[resample_indices] = ~above_terrain
            else:
                # No terrain check needed
                needs_resample[:] = False
        
        # Transform from world frame to arm coordinate frame (base yaw-aligned)
        # The command should be in the arm coordinate frame, not the full robot base frame
        # This ensures that robot roll/pitch don't affect the sampled targets
        base_yaw_quat_all = self._get_base_yaw_quat()[env_ids]
        sphere_center_world_all = self._get_ee_goal_spherical_center()[env_ids]
        
        # Convert world coordinates to arm coordinate frame (yaw-aligned, roll/pitch-invariant)
        self.pose_command_b[env_ids, :3], _ = subtract_frame_transforms(
            sphere_center_world_all,
            base_yaw_quat_all,
            cart_coords_world,
            torch.zeros(len(env_ids), 4, device=self.device)  # dummy quaternion
        )
        
        # Sample orientation in arm coordinate frame (alpha, beta, gamma correspond to roll, pitch, yaw)
        # The orientation is defined directly in the arm coordinate frame, independent of robot base orientation
        euler_angles_sphere = torch.zeros(len(env_ids), 3, device=self.device)
        euler_angles_sphere[:, 0] = r.uniform_(*self.cfg.ranges.orn_alpha)  # roll
        euler_angles_sphere[:, 1] = r.uniform_(*self.cfg.ranges.orn_beta)   # pitch  
        euler_angles_sphere[:, 2] = r.uniform_(*self.cfg.ranges.orn_gamma)  # yaw
        
        # Convert euler angles to quaternion in arm coordinate frame
        # Since arm coordinate = sphere coordinate = base yaw-aligned frame,
        # this quaternion is already in the correct frame (independent of robot roll/pitch)
        self.pose_command_b[env_ids, 3:] = quat_from_euler_xyz(
            euler_angles_sphere[:, 0], 
            euler_angles_sphere[:, 1], 
            euler_angles_sphere[:, 2]
        )
        
        # Make sure the quaternion has real part as positive
        if self.cfg.make_quat_unique:
            self.pose_command_b[env_ids, 3:] = quat_unique(self.pose_command_b[env_ids, 3:])     


    def _update_command(self):
        pass
    
    def _get_ee_goal_spherical_center(self):
        """Get the center of the spherical coordinate system in world frame.
        
        Note:
            For flat terrain (height_scanner=None), z_invariant_offset is in the world frame.
            For rough terrain (height_scanner provided), z_invariant_offset is added to terrain height.
        """
        base_yaw_quat = self._get_base_yaw_quat()
        
        # Apply XY offset in robot's yaw-aligned frame
        xy_offset = torch.cat([
            self.arm_base_offset[:, :2],
            torch.zeros(self.num_envs, 1, device=self.device)
        ], dim=1)
        xy_offset_world = quat_apply_wxyz(base_yaw_quat, xy_offset)
        
        # Determine Z coordinate based on whether height scanner is available
        if self.height_scanner is not None:
            # Rough terrain: adjust z_invariant_offset based on terrain height
            ray_hits_z = self.height_scanner.data.ray_hits_w[..., 2]
            if torch.isnan(ray_hits_z).any() or torch.isinf(ray_hits_z).any() or torch.max(torch.abs(ray_hits_z)) > 1e6:
                # Invalid sensor data, fallback to using z_invariant_offset as absolute world height
                center_z = torch.full((self.num_envs, 1), self.arm_base_offset[0, 2], device=self.device)
            else:
                # Valid sensor data: z_invariant_offset added to mean terrain height
                center_z = torch.mean(ray_hits_z, dim=1, keepdim=True) + self.arm_base_offset[:, 2:3]
        else:
            # Flat terrain: use z_invariant_offset as absolute world Z coordinate
            center_z = torch.full((self.num_envs, 1), self.arm_base_offset[0, 2], device=self.device)
        
        # Combine XY (robot position + offset) with Z (terrain-adjusted or absolute)
        center = torch.cat([
            self.robot.data.root_pos_w[:, :2] + xy_offset_world[:, :2],
            center_z
        ], dim=1)
        
        return center

    def _get_base_yaw_quat(self):
        """Get base yaw-only quaternion."""
        roll, pitch, yaw = euler_from_quat_wxyz(self.robot.data.root_quat_w)
        return quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)

    def _set_debug_vis_impl(self, debug_vis: bool):
        # create markers if necessary for the first tome
        if debug_vis:
            if not hasattr(self, "goal_pose_visualizer"):
                # -- goal pose
                self.goal_pose_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
                # -- current body pose
                self.current_pose_visualizer = VisualizationMarkers(self.cfg.current_pose_visualizer_cfg)
            # set their visibility to true
            self.goal_pose_visualizer.set_visibility(True)
            self.current_pose_visualizer.set_visibility(True)
            
            # -- sphere center visualizer
            if self.cfg.visualize_sphere_center:
                if not hasattr(self, "sphere_center_visualizer"):
                    self.sphere_center_visualizer = VisualizationMarkers(self.cfg.sphere_center_visualizer_cfg)
                self.sphere_center_visualizer.set_visibility(True)
            
            # -- sphere frame visualizer
            if self.cfg.visualize_sphere_frame:
                if not hasattr(self, "sphere_frame_visualizer"):
                    self.sphere_frame_visualizer = VisualizationMarkers(self.cfg.sphere_frame_visualizer_cfg)
                self.sphere_frame_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer.set_visibility(False)
                self.current_pose_visualizer.set_visibility(False)
            if hasattr(self, "sphere_center_visualizer"):
                self.sphere_center_visualizer.set_visibility(False)
            if hasattr(self, "sphere_frame_visualizer"):
                self.sphere_frame_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # check if robot is initialized
        # note: this is needed in-case the robot is de-initialized. we can't access the data
        if not self.robot.is_initialized:
            return
        # update the markers
        # -- goal pose
        self.goal_pose_visualizer.visualize(self.pose_command_w[:, :3], self.pose_command_w[:, 3:])
        # -- current body pose
        body_pose_w = self.robot.data.body_state_w[:, self.body_idx]
        self.current_pose_visualizer.visualize(body_pose_w[:, :3], body_pose_w[:, 3:7])
        
        # -- sphere center (if enabled)
        if self.cfg.visualize_sphere_center and hasattr(self, "sphere_center_visualizer"):
            sphere_center = self._get_ee_goal_spherical_center()
            # Use identity quaternion for sphere marker (orientation doesn't matter)
            identity_quat = torch.zeros(self.num_envs, 4, device=self.device)
            identity_quat[:, 0] = 1.0  # w = 1
            self.sphere_center_visualizer.visualize(sphere_center, identity_quat)
        
        # -- sphere frame (if enabled)
        if self.cfg.visualize_sphere_frame and hasattr(self, "sphere_frame_visualizer"):
            sphere_center = self._get_ee_goal_spherical_center()
            base_yaw_quat = self._get_base_yaw_quat()
            self.sphere_frame_visualizer.visualize(sphere_center, base_yaw_quat)

@configclass
class HemispherePoseCommandCfg(CommandTermCfg):
        """Configuration for the end-effector trajectory command generator."""

        class_type: type = HemispherePoseCommand

        asset_name: str = MISSING
        """Name of the asset in the environment for which the commands are generated."""

        body_name: str = MISSING
        """Name of the end-effector body in the asset for which the commands are generated."""

        @configclass
        class Ranges:
            """Uniform distribution ranges for the trajectory commands."""

            # Spherical coordinate ranges
            pos_l: tuple[float, float] = MISSING
            """Range for the spherical radial coordinate (in m)."""

            pos_p: tuple[float, float] = MISSING
            """Range for the spherical polar angle (in rad)."""

            pos_y: tuple[float, float] = MISSING
            """Range for the spherical azimuthal angle (in rad)."""

            # Orientation ranges
            orn_alpha: tuple[float, float] = MISSING
            """Range for the roll orientation (in rad)."""

            orn_beta: tuple[float, float] = MISSING
            """Range for the pitch orientation (in rad)."""

            orn_gamma: tuple[float, float] = MISSING
            """Range for the yaw orientation (in rad)."""

        ranges: Ranges = MISSING
        """Distribution ranges for the trajectory commands."""

        @configclass
        class SphereCenter:
            """Configuration for the spherical coordinate system center."""

            x_offset: float = 0.0
            """X offset from robot base to sphere center (in m)."""

            y_offset: float = 0.0
            """Y offset from robot base to sphere center (in m)."""

            z_invariant_offset: float = 0.0
            """Z coordinate of sphere center (in m).
            
            If height_scanner_name=None (flat terrain): absolute world Z coordinate.
            If height_scanner_name provided (rough terrain): offset added to terrain height.
            """

            height_scanner_name: str | None = None
            """Name of the height scanner sensor in the scene.
            
            If None: z_invariant_offset is treated as absolute world height (for flat terrain).
            If provided: z_invariant_offset is added to terrain height (for rough terrain).
            """

        sphere_center: SphereCenter = SphereCenter()
        """Configuration for the spherical coordinate system center."""

        arm_induced_pitch: float = 0.0
        """Additional pitch angle induced by arm configuration (in rad)."""
        
        make_quat_unique: bool = True
        """Whether to make the quaternion unique by ensuring positive real part."""

        goal_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
            prim_path="/Visuals/Command/ee_goal_pose"
        )
        """The configuration for the goal pose visualization marker."""

        current_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
            prim_path="/Visuals/Command/ee_current_pose"
        )
        """The configuration for the current pose visualization marker."""

        sphere_center_visualizer_cfg: VisualizationMarkersCfg = SPHERE_MARKER_CFG.replace(
            prim_path="/Visuals/Command/sphere_center"
        )
        """The configuration for the sphere center visualization marker."""

        sphere_frame_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
            prim_path="/Visuals/Command/sphere_frame"
        )
        """The configuration for the sphere coordinate frame visualization marker."""

        visualize_sphere_center: bool = False
        """Whether to visualize the sphere center with a sphere marker."""

        visualize_sphere_frame: bool = False
        """Whether to visualize the sphere coordinate frame with a frame marker."""

        # Set the scale of the visualization markers
        goal_pose_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        current_pose_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        sphere_center_visualizer_cfg.markers["sphere"].radius = 0.02
        sphere_frame_visualizer_cfg.markers["frame"].scale = (0.15, 0.15, 0.15)
        
class EndEffectorTrajectoryCommand(CommandTerm):
    """Command generator for generating end-effector trajectory commands.
    
    This command generator creates smooth trajectories for the end-effector by sampling
    start and end poses in spherical coordinates, then interpolating between them.
    It includes collision checking, orientation control, and visualization support.
    
    The trajectory is generated in a height-roll-pitch-invariant coordinate system
    centered at the arm base position.
    """

    cfg: EndEffectorTrajectoryCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: EndEffectorTrajectoryCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)
        
        # extract the robot and body index for which the command is generated
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.body_idx = self.robot.find_bodies(cfg.body_name)[0][0]
        
        # import utility functions
        from ..util.torch_utils import torch_rand_float, sphere2cart, quat_apply_wxyz, quat_from_euler_xyz, euler_from_quat_wxyz

        # store references to utility functions
        self.torch_rand_float = torch_rand_float
        self.sphere2cart = sphere2cart 
        self.quat_apply_wxyz = quat_apply_wxyz
        self.quat_from_euler_xyz = quat_from_euler_xyz
        self.euler_from_quat_wxyz = euler_from_quat_wxyz

        # create buffers for commands
        # -- pose command: (x, y, z, qw, qx, qy, qz) in base frame
        self.pose_command_b = torch.zeros(self.num_envs, 7, device=self.device)
        self.pose_command_b[:, 3] = 1.0  # initialize quaternion w component
        self.pose_command_w = torch.zeros_like(self.pose_command_b)

        # trajectory buffers in spherical coordinates
        self.ee_start_pos_sphere_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.ee_goal_pos_sphere_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.traj_ee_goal_pos_sphere_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.traj_ee_goal_pos_cart_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.traj_ee_goal_pos_cart_w = torch.zeros(self.num_envs, 3, device=self.device)

        # orientation buffers
        self.ee_goal_orn_delta_rpy = torch.zeros(self.num_envs, 3, device=self.device)
        self.traj_ee_goal_orn_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
        self.traj_ee_goal_orn_quat_w[:, 0] = 1.0  # initialize quaternion w component

        # timing buffers
        self.traj_timesteps = torch.zeros(self.num_envs, device=self.device)
        self.traj_total_timesteps = torch.zeros(self.num_envs, device=self.device)
        self.goal_timer = torch.zeros(self.num_envs, device=self.device)

        # configuration constants
        self.arm_base_offset = torch.tensor([
            cfg.sphere_center.x_offset, 
            cfg.sphere_center.y_offset, 
            cfg.sphere_center.z_invariant_offset
        ], device=self.device, dtype=torch.float).repeat(self.num_envs, 1)
        
        # Get terrain height sensor if provided (for rough terrain)
        # If None, z_invariant_offset is treated as absolute world height (for flat terrain)
        self.height_scanner = None
        if cfg.sphere_center.height_scanner_name is not None:
            if cfg.sphere_center.height_scanner_name in env.scene.sensors:
                self.height_scanner = env.scene.sensors[cfg.sphere_center.height_scanner_name]
        
        self.collision_lower_limits_b = torch.tensor(cfg.collision_lower_limits_b, device=self.device, dtype=torch.float)
        self.collision_upper_limits_b = torch.tensor(cfg.collision_upper_limits_b, device=self.device, dtype=torch.float)
        self.collision_check_t = torch.linspace(0, 1, cfg.num_collision_check_samples, device=self.device)[None, None, :]

        # initialize positions
        self.init_ee_start_pos_sphere_b = torch.tensor(cfg.ranges.init_pos_start, device=self.device).unsqueeze(0)
        self.init_ee_end_pos_sphere_b = torch.tensor(cfg.ranges.init_pos_end, device=self.device).unsqueeze(0)

        # -- metrics
        self.metrics["position_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["orientation_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["trajectory_progress"] = torch.zeros(self.num_envs, device=self.device)

        # get step time from environment
        self.step_dt = env.step_dt
        self.is_first_resample = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def __str__(self) -> str:
        msg = "EndEffectorTrajectoryCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += f"\tTeleop mode: {self.cfg.teleop_mode}\n"
        return msg

    @property
    def command(self) -> torch.Tensor:
        """The desired pose command. Shape is (num_envs, 7).

        The first three elements correspond to the position, followed by the quaternion orientation in (w, x, y, z).
        """
        return self.pose_command_b

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = slice(None)
        self.is_first_resample[env_ids] = True

        return super().reset(env_ids)

    def _update_metrics(self):
        """Update metrics for trajectory tracking performance."""
        # transform command from base frame to simulation world frame
        arm_base_world_pos = self._get_ee_goal_spherical_center()
        base_yaw_quat = self._get_base_yaw_quat()
        
        self.pose_command_w[:, :3], self.pose_command_w[:, 3:] = combine_frame_transforms(
            arm_base_world_pos,
            base_yaw_quat,
            self.pose_command_b[:, :3],
            self.pose_command_b[:, 3:],
        )

        # compute the error
        pos_error, rot_error = compute_pose_error(
            self.pose_command_w[:, :3],
            self.pose_command_w[:, 3:],
            self.robot.data.body_state_w[:, self.body_idx, :3],
            self.robot.data.body_state_w[:, self.body_idx, 3:7],
        )
        self.metrics["position_error"] = torch.norm(pos_error, dim=-1)
        self.metrics["orientation_error"] = torch.norm(rot_error, dim=-1)
        
        # trajectory progress (0 to 1)
        progress = torch.clip(self.goal_timer / self.traj_timesteps, 0, 1)
        self.metrics["trajectory_progress"] = progress

    def _resample_command(self, env_ids: Sequence[int]):
        if self.cfg.teleop_mode:
            self.ee_start_pos_sphere_b[env_ids] = self.init_ee_start_pos_sphere_b[:]
            self.ee_goal_pos_sphere_b[env_ids] = self.init_ee_end_pos_sphere_b[:]
            self.ee_goal_orn_delta_rpy[env_ids, :] = 0
        else:
            is_init = self.is_first_resample[env_ids].any()
            self._resample_ee_goal(env_ids, is_init=is_init)
            
            self.is_first_resample[env_ids] = False

        # Resample timing
        self.traj_timesteps[env_ids] = self.torch_rand_float(
            self.cfg.ranges.traj_time[0], self.cfg.ranges.traj_time[1], 
            (len(env_ids), 1), device=self.device
        ).squeeze() / self.step_dt
        
        self.traj_total_timesteps[env_ids] = self.traj_timesteps[env_ids] + self.torch_rand_float(
            self.cfg.ranges.hold_time[0], self.cfg.ranges.hold_time[1], 
            (len(env_ids), 1), device=self.device
        ).squeeze() / self.step_dt

        # Reset timers
        self.goal_timer[env_ids] = 0.0

    def _update_command(self):
        """Update the current trajectory command based on timing."""
        if not self.cfg.teleop_mode:
            # Update trajectory interpolation
            t = torch.clip(self.goal_timer / self.traj_timesteps, 0, 1)
            self.traj_ee_goal_pos_sphere_b[:] = torch.lerp(
                self.ee_start_pos_sphere_b, self.ee_goal_pos_sphere_b, t[:, None]
            )

        # Convert from spherical to cartesian coordinates
        self.traj_ee_goal_pos_cart_b[:] = self.sphere2cart(self.traj_ee_goal_pos_sphere_b)
        
        # Transform to world frame
        base_yaw_quat = self._get_base_yaw_quat()
        ee_goal_cart_yaw_global = self.quat_apply_wxyz(base_yaw_quat, self.traj_ee_goal_pos_cart_b)
        self.traj_ee_goal_pos_cart_w = self._get_ee_goal_spherical_center() + ee_goal_cart_yaw_global

        # Compute orientation
        default_yaw = torch.atan2(ee_goal_cart_yaw_global[:, 1], ee_goal_cart_yaw_global[:, 0])
        default_pitch = -self.traj_ee_goal_pos_sphere_b[:, 1] + self.cfg.arm_induced_pitch
        self.traj_ee_goal_orn_quat_w = self.quat_from_euler_xyz(
            self.ee_goal_orn_delta_rpy[:, 0] + torch.pi / 2,
            default_pitch + self.ee_goal_orn_delta_rpy[:, 1],
            self.ee_goal_orn_delta_rpy[:, 2] + default_yaw
        )

        # Update pose command in base frame
        arm_base_world_pos = self._get_ee_goal_spherical_center()
        base_yaw_quat = self._get_base_yaw_quat()
        
        self.pose_command_b[:, :3], self.pose_command_b[:, 3:] = subtract_frame_transforms(
            arm_base_world_pos,
            base_yaw_quat,
            self.traj_ee_goal_pos_cart_w,
            self.traj_ee_goal_orn_quat_w,
        )

        # Increment timer and check for resampling
        self.goal_timer += 1
        resample_ids = (self.goal_timer > self.traj_total_timesteps).nonzero(as_tuple=False).flatten()
        if len(resample_ids) > 0:
            self._resample_ee_goal(resample_ids)

    def _resample_ee_goal(self, env_ids: Sequence[int], is_init: bool = False):
        """Resample end-effector goal positions and orientations."""
        if len(env_ids) == 0:
            return

        init_env_ids = env_ids.clone()

        if is_init:
            # Initialize with default positions
            self.ee_goal_orn_delta_rpy[env_ids, :] = 0
            self.ee_start_pos_sphere_b[env_ids] = self.init_ee_start_pos_sphere_b[:]
            self.ee_goal_pos_sphere_b[env_ids] = self.init_ee_end_pos_sphere_b[:]
        else:
            # Sample new orientation deltas
            self._resample_ee_goal_delta_orientation_once(env_ids)
            # Previous goal becomes new start
            self.ee_start_pos_sphere_b[env_ids] = self.ee_goal_pos_sphere_b[env_ids].clone()
            
            # Sample new goal with collision checking
            for i in range(10):  # Maximum 10 attempts
                self._resample_ee_goal_position_once(env_ids)
                collision_mask = self._collision_check(env_ids)
                env_ids = env_ids[collision_mask]
                if len(env_ids) == 0:
                    break

        # Resample trajectory timing for all initially specified environments
        traj_time_seconds = self.torch_rand_float(
            self.cfg.ranges.traj_time[0], self.cfg.ranges.traj_time[1], 
            (len(init_env_ids), 1), device=self.device
        ).squeeze(-1)  # Keep batch dimension
        hold_time_seconds = self.torch_rand_float(
            self.cfg.ranges.hold_time[0], self.cfg.ranges.hold_time[1], 
            (len(init_env_ids), 1), device=self.device
        ).squeeze(-1)  # Keep batch dimension
        
        self.traj_timesteps[init_env_ids] = traj_time_seconds / self.step_dt
        self.traj_total_timesteps[init_env_ids] = (traj_time_seconds + hold_time_seconds) / self.step_dt

        # Reset goal timer for all initially specified environments
        self.goal_timer[init_env_ids] = 0.0

    def _resample_ee_goal_position_once(self, env_ids: Sequence[int]):
        """Sample new goal positions in spherical coordinates."""
        self.ee_goal_pos_sphere_b[env_ids, 0] = self.torch_rand_float(
            self.cfg.ranges.pos_l[0], self.cfg.ranges.pos_l[1], 
            (len(env_ids), 1), device=self.device
        ).squeeze(1)
        self.ee_goal_pos_sphere_b[env_ids, 1] = self.torch_rand_float(
            self.cfg.ranges.pos_p[0], self.cfg.ranges.pos_p[1], 
            (len(env_ids), 1), device=self.device
        ).squeeze(1)
        self.ee_goal_pos_sphere_b[env_ids, 2] = self.torch_rand_float(
            self.cfg.ranges.pos_y[0], self.cfg.ranges.pos_y[1], 
            (len(env_ids), 1), device=self.device
        ).squeeze(1)

    def _resample_ee_goal_delta_orientation_once(self, env_ids: Sequence[int]):
        """Sample new orientation deltas."""
        ee_goal_delta_orn_r = self.torch_rand_float(
            self.cfg.ranges.delta_orn_r[0], self.cfg.ranges.delta_orn_r[1], 
            (len(env_ids), 1), device=self.device
        )
        ee_goal_delta_orn_p = self.torch_rand_float(
            self.cfg.ranges.delta_orn_p[0], self.cfg.ranges.delta_orn_p[1], 
            (len(env_ids), 1), device=self.device
        )
        ee_goal_delta_orn_y = self.torch_rand_float(
            self.cfg.ranges.delta_orn_y[0], self.cfg.ranges.delta_orn_y[1], 
            (len(env_ids), 1), device=self.device
        )
        self.ee_goal_orn_delta_rpy[env_ids, :] = torch.cat([
            ee_goal_delta_orn_r, ee_goal_delta_orn_p, ee_goal_delta_orn_y
        ], dim=-1)

    def _collision_check(self, env_ids: Sequence[int]):
        """Check if trajectory collides with obstacles or goes underground.
        
        For rough terrain with height_scanner, checks against actual terrain height.
        For flat terrain, checks against fixed underground_limit_b.
        """
        # Interpolate along trajectory
        ee_targets_sphere_b = torch.lerp(
            self.ee_start_pos_sphere_b[env_ids, ..., None], 
            self.ee_goal_pos_sphere_b[env_ids, ..., None], 
            self.collision_check_t
        ).squeeze(-1)
        
        # Convert to cartesian coordinates in arm coordinate frame
        ee_targets_cart_arm = self.sphere2cart(
            torch.permute(ee_targets_sphere_b, (2, 0, 1)).reshape(-1, 3)
        ).reshape(self.cfg.num_collision_check_samples, -1, 3)
        
        # Transform to world frame to check against terrain height
        base_yaw_quat = self._get_base_yaw_quat()[env_ids]
        sphere_center_world = self._get_ee_goal_spherical_center()[env_ids]
        
        # Transform trajectory points to world frame
        ee_targets_world = torch.zeros(self.cfg.num_collision_check_samples, len(env_ids), 3, device=self.device)
        for i in range(self.cfg.num_collision_check_samples):
            ee_cart_rotated = self.quat_apply_wxyz(base_yaw_quat, ee_targets_cart_arm[i])
            ee_targets_world[i] = sphere_center_world + ee_cart_rotated
        
        # Check collision with bounding box (in arm coordinate frame)
        collision_mask = torch.any(
            torch.logical_and(
                torch.all(ee_targets_cart_arm < self.collision_upper_limits_b, dim=-1),
                torch.all(ee_targets_cart_arm > self.collision_lower_limits_b, dim=-1)
            ), dim=0
        )
        
        # Check underground collision
        if self.height_scanner is not None:
            # Rough terrain: check against actual terrain height
            ray_hits_z = self.height_scanner.data.ray_hits_w[env_ids, :, 2]
            if not (torch.isnan(ray_hits_z).any() or torch.isinf(ray_hits_z).any() or torch.max(torch.abs(ray_hits_z)) > 1e6):
                terrain_height = torch.mean(ray_hits_z, dim=1)  # (len(env_ids),)
                # Check if any point along trajectory is below terrain
                underground_mask = torch.any(ee_targets_world[..., 2] < terrain_height[None, :], dim=0)
            else:
                # Invalid sensor data, use fixed underground limit
                underground_mask = torch.any(ee_targets_cart_arm[..., 2] < self.cfg.underground_limit_b, dim=0)
        else:
            # Flat terrain: use fixed underground limit in arm coordinate frame
            underground_mask = torch.any(ee_targets_cart_arm[..., 2] < self.cfg.underground_limit_b, dim=0)
        
        return collision_mask | underground_mask

    def _get_ee_goal_spherical_center(self):
        """Get the center of the spherical coordinate system in world frame.
        
        Note:
            For flat terrain (height_scanner=None), z_invariant_offset is in the world frame.
            For rough terrain (height_scanner provided), z_invariant_offset is added to terrain height.
        """
        base_yaw_quat = self._get_base_yaw_quat()
        
        # Apply XY offset in robot's yaw-aligned frame
        xy_offset = torch.cat([
            self.arm_base_offset[:, :2],
            torch.zeros(self.num_envs, 1, device=self.device)
        ], dim=1)
        xy_offset_world = self.quat_apply_wxyz(base_yaw_quat, xy_offset)
        
        # Determine Z coordinate based on whether height scanner is available
        if self.height_scanner is not None:
            # Rough terrain: adjust z_invariant_offset based on terrain height
            ray_hits_z = self.height_scanner.data.ray_hits_w[..., 2]
            if torch.isnan(ray_hits_z).any() or torch.isinf(ray_hits_z).any() or torch.max(torch.abs(ray_hits_z)) > 1e6:
                # Invalid sensor data, fallback to using z_invariant_offset as absolute world height
                center_z = torch.full((self.num_envs, 1), self.arm_base_offset[0, 2], device=self.device)
            else:
                # Valid sensor data: z_invariant_offset added to mean terrain height
                center_z = torch.mean(ray_hits_z, dim=1, keepdim=True) + self.arm_base_offset[:, 2:3]
        else:
            # Flat terrain: use z_invariant_offset as absolute world Z coordinate
            center_z = torch.full((self.num_envs, 1), self.arm_base_offset[0, 2], device=self.device)
        
        # Combine XY (robot position + offset) with Z (terrain-adjusted or absolute)
        center = torch.cat([
            self.robot.data.root_pos_w[:, :2] + xy_offset_world[:, :2],
            center_z
        ], dim=1)
        
        return center

    def _get_base_yaw_quat(self):
        """Get base yaw-only quaternion."""
        _, _, base_yaw_euler = self.euler_from_quat_wxyz(self.robot.data.root_quat_w)
        return self.quat_from_euler_xyz(torch.tensor(0), torch.tensor(0), base_yaw_euler)

    def _set_debug_vis_impl(self, debug_vis: bool):
        """Set up debug visualization markers."""
        if debug_vis:
            if not hasattr(self, "goal_pose_visualizer"):
                # Goal pose marker
                self.goal_pose_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
                # Current pose marker
                self.current_pose_visualizer = VisualizationMarkers(self.cfg.current_pose_visualizer_cfg)
                # Trajectory marker
                self.trajectory_visualizer = VisualizationMarkers(self.cfg.trajectory_visualizer_cfg)
            
            self.goal_pose_visualizer.set_visibility(True)
            self.current_pose_visualizer.set_visibility(True)
            self.trajectory_visualizer.set_visibility(True)
            
            # Sphere center visualizer
            if self.cfg.visualize_sphere_center:
                if not hasattr(self, "sphere_center_visualizer"):
                    self.sphere_center_visualizer = VisualizationMarkers(self.cfg.sphere_center_visualizer_cfg)
                self.sphere_center_visualizer.set_visibility(True)
            
            # Sphere frame visualizer
            if self.cfg.visualize_sphere_frame:
                if not hasattr(self, "sphere_frame_visualizer"):
                    self.sphere_frame_visualizer = VisualizationMarkers(self.cfg.sphere_frame_visualizer_cfg)
                self.sphere_frame_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer.set_visibility(False)
                self.current_pose_visualizer.set_visibility(False)
                self.trajectory_visualizer.set_visibility(False)
            if hasattr(self, "sphere_center_visualizer"):
                self.sphere_center_visualizer.set_visibility(False)
            if hasattr(self, "sphere_frame_visualizer"):
                self.sphere_frame_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        """Update debug visualization."""
        if not self.robot.is_initialized:
            return

        # Visualize goal pose
        self.goal_pose_visualizer.visualize(
            self.traj_ee_goal_pos_cart_w, self.traj_ee_goal_orn_quat_w
        )
        
        # Visualize current pose
        body_pose_w = self.robot.data.body_state_w[:, self.body_idx]
        self.current_pose_visualizer.visualize(body_pose_w[:, :3], body_pose_w[:, 3:7])
        
        # Visualize trajectory
        # Generate trajectory points for visualization
        t_viz = torch.linspace(0, 1, 10, device=self.device)[None, None, None, :]
        ee_targets_sphere = torch.lerp(
            self.ee_start_pos_sphere_b[..., None], 
            self.ee_goal_pos_sphere_b[..., None], 
            t_viz
        ).squeeze(0)  # (num_envs, 3, 10)

        ee_targets_cart_local = torch.stack([
            self.sphere2cart(ee_targets_sphere[..., i]) for i in range(10)
        ], dim=-1)  # (num_envs, 3, 10)

        base_yaw_quat = self._get_base_yaw_quat()
        ee_targets_cart_rot = torch.stack([
            self.quat_apply_wxyz(base_yaw_quat, ee_targets_cart_local[..., i]) for i in range(10)
        ], dim=-1)  # (num_envs, 3, 10)

        center = self._get_ee_goal_spherical_center()  # (num_envs, 3)
        ee_targets_cart_world = ee_targets_cart_rot + center[:, :, None]  # (num_envs, 3, 10)

        points = ee_targets_cart_world.permute(0, 2, 1).reshape(-1, 3)  # (num_envs*10, 3)
        pos_np = points.detach().cpu().numpy()
        self.trajectory_visualizer.visualize(pos_np, None)
        
        # Visualize sphere center (if enabled)
        if self.cfg.visualize_sphere_center and hasattr(self, "sphere_center_visualizer"):
            sphere_center = self._get_ee_goal_spherical_center()
            # Use identity quaternion for sphere marker (orientation doesn't matter)
            identity_quat = torch.zeros(self.num_envs, 4, device=self.device)
            identity_quat[:, 0] = 1.0  # w = 1
            self.sphere_center_visualizer.visualize(sphere_center, identity_quat)
        
        # Visualize sphere frame (if enabled)
        if self.cfg.visualize_sphere_frame and hasattr(self, "sphere_frame_visualizer"):
            sphere_center = self._get_ee_goal_spherical_center()
            base_yaw_quat = self._get_base_yaw_quat()
            self.sphere_frame_visualizer.visualize(sphere_center, base_yaw_quat)

@configclass
class EndEffectorTrajectoryCommandCfg(CommandTermCfg):
    """Configuration for the end-effector trajectory command generator."""

    class_type: type = EndEffectorTrajectoryCommand

    asset_name: str = MISSING
    """Name of the asset in the environment for which the commands are generated."""

    body_name: str = MISSING
    """Name of the end-effector body in the asset for which the commands are generated."""

    teleop_mode: bool = False
    """Whether to use teleoperation mode (no automatic goal resampling)."""

    num_collision_check_samples: int = 10
    """Number of samples to check for collision along the trajectory."""

    underground_limit_b: float = 0.0
    """Lower limit for z-coordinate in base frame to prevent underground goals."""

    @configclass
    class Ranges:
        """Uniform distribution ranges for the trajectory commands."""

        # Spherical coordinate ranges
        pos_l: tuple[float, float] = MISSING
        """Range for the spherical radial coordinate (in m)."""

        pos_p: tuple[float, float] = MISSING
        """Range for the spherical polar angle (in rad)."""

        pos_y: tuple[float, float] = MISSING
        """Range for the spherical azimuthal angle (in rad)."""

        # Orientation delta ranges
        delta_orn_r: tuple[float, float] = MISSING
        """Range for the roll orientation delta (in rad)."""

        delta_orn_p: tuple[float, float] = MISSING
        """Range for the pitch orientation delta (in rad)."""

        delta_orn_y: tuple[float, float] = MISSING
        """Range for the yaw orientation delta (in rad)."""

        # Timing ranges
        traj_time: tuple[float, float] = MISSING
        """Range for trajectory execution time (in s)."""

        hold_time: tuple[float, float] = MISSING
        """Range for goal holding time (in s)."""

        # Initial position ranges for initialization
        init_pos_start: tuple[float, float, float] = (0.5, 0.0, 0.0)
        """Initial start position in spherical coordinates."""

        init_pos_end: tuple[float, float, float] = (0.6, 0.0, 0.0)
        """Initial end position in spherical coordinates."""

    ranges: Ranges = MISSING
    """Distribution ranges for the trajectory commands."""

    @configclass
    class SphereCenter:
        """Configuration for the spherical coordinate system center."""

        x_offset: float = 0.03
        """X offset from robot base to sphere center (in m)."""

        y_offset: float = 0.0
        """Y offset from robot base to sphere center (in m)."""

        z_invariant_offset: float = 0.0
        """Z coordinate of sphere center (in m).
        
        If height_scanner_name=None (flat terrain): absolute world Z coordinate.
        If height_scanner_name provided (rough terrain): offset added to terrain height.
        """

        height_scanner_name: str | None = None
        """Name of the height scanner sensor in the scene.
        
        If None: z_invariant_offset is treated as absolute world height (for flat terrain).
        If provided: z_invariant_offset is added to terrain height (for rough terrain).
        """

    sphere_center: SphereCenter = SphereCenter()
    """Configuration for the spherical coordinate system center."""

    collision_lower_limits_b: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    """Lower collision limits in base frame (x, y, z) in meters."""

    collision_upper_limits_b: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Upper collision limits in base frame (x, y, z) in meters."""

    arm_induced_pitch: float = 0.0
    """Additional pitch angle induced by arm configuration (in rad)."""

    goal_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/ee_goal_pose"
    )
    """The configuration for the goal pose visualization marker."""

    current_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/ee_current_pose"
    )
    """The configuration for the current pose visualization marker."""

    trajectory_visualizer_cfg: VisualizationMarkersCfg = SPHERE_MARKER_CFG.replace(
        prim_path="/Visuals/Command/ee_trajectory"
    )
    """The configuration for the trajectory visualization marker."""

    sphere_center_visualizer_cfg: VisualizationMarkersCfg = SPHERE_MARKER_CFG.replace(
        prim_path="/Visuals/Debug/arm_coord_center"
    )
    """The configuration for the sphere center visualization marker."""

    sphere_frame_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Debug/arm_coord_frame"
    )
    """The configuration for the sphere coordinate frame visualization marker."""

    visualize_sphere_center: bool = False
    """Whether to visualize the sphere center with a sphere marker."""

    visualize_sphere_frame: bool = False
    """Whether to visualize the sphere coordinate frame with a frame marker."""

    # Set the scale of the visualization markers
    goal_pose_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
    current_pose_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
    trajectory_visualizer_cfg.markers["sphere"].radius = 0.005
    sphere_center_visualizer_cfg.markers["sphere"].radius = 0.05
    sphere_frame_visualizer_cfg.markers["frame"].scale = (0.15, 0.15, 0.15) 

# Baseline class
import isaaclab.utils.math as math_utils
import omni.log # type: ignore

class CurriculumUniformPoseCommand(CommandTerm):
    """Command generator for generating pose commands uniformly.

    The command generator generates poses by sampling positions uniformly within specified
    regions in cartesian space. For orientation, it samples uniformly the euler angles
    (roll-pitch-yaw) and converts them into quaternion representation (w, x, y, z).

    The position and orientation commands are generated in the base frame of the robot, and not the
    simulation world frame. This means that users need to handle the transformation from the
    base frame to the simulation world frame themselves.

    .. caution::

        Sampling orientations uniformly is not strictly the same as sampling euler angles uniformly.
        This is because rotations are defined by 3D non-Euclidean space, and the mapping
        from euler angles to rotations is not one-to-one.

    """
    cfg: CurriculumUniformPoseCommandCfg

    def __init__(self, cfg: CurriculumUniformPoseCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)
        
        # extract the robot and body index for which the command is generated
        self.robot: Articulation = env.scene[cfg.asset_name]

        self.body_idx = self.robot.find_bodies(cfg.body_name)[0][0]

        # create buffers
        # -- commands: (x, y, z, qw, qx, qy, qz) in root frame
        self.pose_command_b = torch.zeros(self.num_envs, 7, device=self.device)
        self.pose_command_w_z = torch.zeros(self.num_envs, 1, device=self.device)
        self.pose_command_b[:, 3] = 1.0
        self.pose_command_w = torch.zeros_like(self.pose_command_b)
        # -- metrics
        self.metrics["position_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["orientation_error"] = torch.zeros(self.num_envs, device=self.device)
        self.curr_ee_goal = torch.zeros(self.num_envs, 3, device=self.device)
        self.env = env

        self.num_env_step=24

    def __str__(self) -> str:
        msg = "UniformPoseCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired pose command. Shape is (num_envs, 7).

        The first three elements correspond to the position, followed by the quaternion orientation in (w, x, y, z).
        """
        return self.pose_command_b

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        # transform command from base frame to simulation world frame

        self.pose_command_w[:, :3], self.pose_command_w[:, 3:] = combine_frame_transforms(
            self.robot.data.root_pos_w,
            self.robot.data.root_quat_w,
            self.pose_command_b[:, :3],
            self.pose_command_b[:, 3:],
        )
        if self.cfg.enable_curriculum or self.cfg.is_play == True:
            self.pose_command_w[:, 2] = self.pose_command_w_z[:, 0] 

        # compute the error    
        pos_error, rot_error = compute_pose_error(
            self.pose_command_w[:, :3],
            self.pose_command_w[:, 3:],
            self.robot.data.body_state_w[:, self.body_idx, :3],
            self.robot.data.body_state_w[:, self.body_idx, 3:7],
        )
        self.metrics["position_error"] = torch.norm(pos_error, dim=-1)
        self.metrics["orientation_error"] = torch.norm(rot_error, dim=-1)


    def _resample_command(self, env_ids: Sequence[int]):
        # sample new pose targets
        
        # -- position
        euler_angles = torch.zeros_like(self.pose_command_b[env_ids, :3])        
        r = torch.empty(len(env_ids), device=self.device)
        r_1 = torch.empty(1, device=self.device)

        if self.cfg.enable_curriculum == True:

            count = torch.tensor(self.env.common_step_counter / self.num_env_step / self.cfg.curriculum_iterations)
            self.pose_command_b[env_ids, 0] = (r.uniform_(*self.cfg.ranges_init.pos_x))  * torch.clamp((1 - count), 0, 1) + \
                                              (r.uniform_(*self.cfg.ranges_final.pos_x)) * torch.clamp((count), 0, 1)
            self.pose_command_b[env_ids, 1] = (r.uniform_(*self.cfg.ranges_init.pos_y))  * torch.clamp((1 - count), 0, 1) + \
                                              (r.uniform_(*self.cfg.ranges_final.pos_y)) * torch.clamp((count), 0, 1)
            self.pose_command_w_z[env_ids, 0] = (r.uniform_(*self.cfg.ranges_init.pos_z))  * torch.clamp((1 - count), 0, 1) + \
                                              (r.uniform_(*self.cfg.ranges_final.pos_z)) * torch.clamp((count), 0, 1)
            self.pose_command_b[env_ids, 2] = self.pose_command_w_z[env_ids, 0]  - self.robot.data.root_pos_w[env_ids, 2] 
                                              
            for i in range(len(env_ids)):
                length_arm = torch.norm(torch.stack([self.pose_command_b[i, 0], 
                                                     self.pose_command_b[i, 1], 
                                                     self.pose_command_b[i, 2] 
                                                    ])) 
                while((length_arm > 0.7) or (length_arm < 0.3) or (self.pose_command_b[i, 0] < 0.45 and torch.abs(self.pose_command_b[i, 1]) < 0.2)):
                        self.pose_command_b[i, 0] = (r_1.uniform_(*self.cfg.ranges_init.pos_x))  * torch.clamp((1 - count), 0, 1) + \
                                                        (r_1.uniform_(*self.cfg.ranges_final.pos_x)) * torch.clamp((count), 0, 1) 
                        self.pose_command_b[i, 1] = (r_1.uniform_(*self.cfg.ranges_init.pos_y))  * torch.clamp((1 - count), 0, 1) + \
                                                        (r_1.uniform_(*self.cfg.ranges_final.pos_y)) * torch.clamp((count), 0, 1)
                        self.pose_command_w_z[i, 0] = (r_1.uniform_(*self.cfg.ranges_init.pos_z))  * torch.clamp((1 - count), 0, 1) + \
                                                        (r_1.uniform_(*self.cfg.ranges_final.pos_z)) * torch.clamp((count), 0, 1)
                        self.pose_command_b[i, 2] = self.pose_command_w_z[i, 0] - self.robot.data.root_pos_w[i, 2]                     
                        length_arm = torch.norm(torch.stack([self.pose_command_b[i, 0], 
                                                        self.pose_command_b[i, 1], 
                                                         self.pose_command_b[i, 2]
                                                        ])) 
            
            euler_angles[:, 0] = r.uniform_(*self.cfg.ranges_init.roll) * torch.clamp((1 - count), 0, 1) + \
                                 r.uniform_(*self.cfg.ranges_final.roll) * torch.clamp((count), 0, 1)
                                 
            delta_x = self.pose_command_b[env_ids, 0] 
            delta_y = self.pose_command_b[env_ids, 1] 
            delta_z = self.pose_command_b[env_ids, 2]

            euler_angles[:, 1] = - torch.atan2(delta_z, torch.sqrt(delta_x**2 + delta_y**2)) + \
                                    r.uniform_(*self.cfg.ranges_init.pitch) * torch.clamp((1 - count), 0, 1) + \
                                    r.uniform_(*self.cfg.ranges_final.pitch) * torch.clamp((count), 0, 1)   
                                    
            euler_angles[:, 2] = torch.atan2(delta_y, delta_x) + \
                                r.uniform_(*self.cfg.ranges_init.yaw) * torch.clamp((1 - count), 0, 1) + \
                                r.uniform_(*self.cfg.ranges_final.yaw) * torch.clamp((count), 0, 1) 
            # roll useless 
          
        elif self.cfg.is_play == True:
            self.pose_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.pos_x)
            self.pose_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.pos_y)
            self.pose_command_w_z[env_ids, 0] = r.uniform_(*self.cfg.ranges.pos_z)
            self.pose_command_b[env_ids, 2] =  self.pose_command_w_z[env_ids, 0] - self.robot.data.root_pos_w[env_ids, 2] 

            delta_x = self.pose_command_b[env_ids, 0] 
            delta_y = self.pose_command_b[env_ids, 1] 
            delta_z = self.pose_command_b[env_ids, 2]         
            euler_angles[:, 0] = r.uniform_(*self.cfg.ranges.roll)
            euler_angles[:, 1] = - torch.atan2(delta_z, torch.sqrt(delta_x**2 + delta_y**2)) + r.uniform_(*self.cfg.ranges.pitch)
            euler_angles[:, 2] = torch.atan2(delta_y, delta_x) + r.uniform_(*self.cfg.ranges.yaw)
        else:
            self.pose_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.pos_x)
            self.pose_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.pos_y)
            self.pose_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.pos_z)    
            euler_angles[:, 0] = r.uniform_(*self.cfg.ranges.roll)
            euler_angles[:, 1] = r.uniform_(*self.cfg.ranges.pitch)
            euler_angles[:, 2] = r.uniform_(*self.cfg.ranges.yaw)

        quat = quat_from_euler_xyz(euler_angles[:, 0], euler_angles[:, 1], euler_angles[:, 2])
        # make sure the quaternion has real part as positive
        self.pose_command_b[env_ids, 3:] = quat_unique(quat) if self.cfg.make_quat_unique else quat     


    def _update_command(self):
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        # create markers if necessary for the first tome
        if debug_vis:
            if not hasattr(self, "goal_pose_visualizer"):
                # -- goal pose
                self.goal_pose_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
                # -- current body pose
                self.current_pose_visualizer = VisualizationMarkers(self.cfg.current_pose_visualizer_cfg)
            # set their visibility to true
            self.goal_pose_visualizer.set_visibility(True)
            self.current_pose_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer.set_visibility(False)
                self.current_pose_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # check if robot is initialized
        # note: this is needed in-case the robot is de-initialized. we can't access the data
        if not self.robot.is_initialized:
            return
        # update the markers
        # -- goal pose
        self.goal_pose_visualizer.visualize(self.pose_command_w[:, :3], self.pose_command_w[:, 3:])
        # -- current body pose
        body_pose_w = self.robot.data.body_state_w[:, self.body_idx]
        self.current_pose_visualizer.visualize(body_pose_w[:, :3], body_pose_w[:, 3:7])



@configclass
class CurriculumUniformPoseCommandCfg(CommandTermCfg):
    """Configuration for uniform pose command generator."""

    class_type: type = CurriculumUniformPoseCommand

    asset_name: str = MISSING
    """Name of the asset in the environment for which the commands are generated."""

    body_name: str = MISSING
    """Name of the body in the asset for which the commands are generated."""

    make_quat_unique: bool = False
    """Whether to make the quaternion unique or not. Defaults to False.

    If True, the quaternion is made unique by ensuring the real part is positive.
    """
    enable_curriculum: bool = False

    curriculum_iterations: float = 1.0
    """   max curriculum iteration for the pose command, which is valid when enable_curriculum = True
    Optimal accuracy is achieved at num_env=4096, while other settings may lead to suboptimal results.
    check pose_command.py for more details
    """
    
    @configclass
    class Ranges:
        """Uniform distribution ranges for the pose commands."""

        pos_x: tuple[float, float] = MISSING
        """Range for the x position (in m)."""

        pos_y: tuple[float, float] = MISSING
        """Range for the y position (in m)."""

        pos_z: tuple[float, float] = MISSING
        """Range for the z position (in m)."""

        roll: tuple[float, float] = MISSING
        """Range for the roll angle (in rad)."""

        pitch: tuple[float, float] = MISSING
        """Range for the pitch angle (in rad)."""

        yaw: tuple[float, float] = MISSING
        """Range for the yaw angle (in rad)."""

    ranges: Ranges = MISSING
    """Ranges for the commands,  which is valid when enable_curriculum = False."""
    
    ranges_init: Ranges = None
    """The initial range, which is valid when enable_curriculum = True."""

    ranges_final: Ranges = None
    """The maximum range, which is valid when enable_curriculum = True."""

    goal_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/goal_pose")
    """The configuration for the goal pose visualization marker. Defaults to FRAME_MARKER_CFG."""

    current_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/body_pose"
    )
    """The configuration for the current pose visualization marker. Defaults to FRAME_MARKER_CFG."""

    # Set the scale of the visualization markers to (0.1, 0.1, 0.1)
    goal_pose_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
    current_pose_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)


class CurriculumUniformVelocityCommand(CommandTerm):
    r"""Command generator that generates a velocity command in SE(2) from uniform distribution.

    The command comprises of a linear velocity in x and y direction and an angular velocity around
    the z-axis. It is given in the robot's base frame.

    If the :attr:`cfg.heading_command` flag is set to True, the angular velocity is computed from the heading
    error similar to doing a proportional control on the heading error. The target heading is sampled uniformly
    from the provided range. Otherwise, the angular velocity is sampled uniformly from the provided range.

    Mathematically, the angular velocity is computed as follows from the heading command:

    .. math::

        \omega_z = \frac{1}{2} \text{wrap_to_pi}(\theta_{\text{target}} - \theta_{\text{current}})

    """

    cfg: CurriculumUniformVelocityCommandCfg
    """The configuration of the command generator."""

    def __init__(self, cfg: CurriculumUniformVelocityCommandCfg, env: ManagerBasedEnv):
        """Initialize the command generator.

        Args:
            cfg: The configuration of the command generator.
            env: The environment.

        Raises:
            ValueError: If the heading command is active but the heading range is not provided.
        """
        # initialize the base class
        super().__init__(cfg, env)
        # self.env = env ###
        # check configuration
        if self.cfg.heading_command and self.cfg.ranges_final.heading is None:
            raise ValueError(
                "The velocity command has heading commands active (heading_command=True) but the `ranges_final.heading`"
                " parameter is set to None."
            )
        if self.cfg.ranges_final.heading and not self.cfg.heading_command:
            omni.log.warn(
                f"The velocity command has the 'ranges_final.heading' attribute set to '{self.cfg.ranges_final.heading}'"
                " but the heading command is not active. Consider setting the flag for the heading command to True."
            )

        # obtain the robot asset
        # -- robot
        self.robot: Articulation = env.scene[cfg.asset_name]

        # crete buffers to store the command
        # -- command: x vel, y vel, yaw vel, heading
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_target = torch.zeros(self.num_envs, device=self.device)
        self.is_heading_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_standing_env = torch.zeros_like(self.is_heading_env)
        # -- metrics
        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
        self.curr_base_goal = torch.zeros(self.num_envs, 3, device=self.device)
        self.env = env

        self.num_env_step=24
        
    def __str__(self) -> str:
        """Return a string representation of the command generator."""
        msg = "UniformVelocityCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += f"\tHeading command: {self.cfg.heading_command}\n"
        if self.cfg.heading_command:
            msg += f"\tHeading probability: {self.cfg.rel_heading_envs}\n"
        msg += f"\tStanding probability: {self.cfg.rel_standing_envs}"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired base velocity command in the base frame. Shape is (num_envs, 3)."""
        return self.vel_command_b

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        # time for which the command was executed
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt
        # logs data
        self.metrics["error_vel_xy"] += (
            torch.norm(self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b[:, :2], dim=-1) / max_command_step
        )
        self.metrics["error_vel_yaw"] += (
            torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_ang_vel_b[:, 2]) / max_command_step
        )

    def _resample_command(self, env_ids: Sequence[int]):
        
        r = torch.empty(len(env_ids), device=self.device)
        if self.cfg.enable_curriculum:
            count = torch.tensor(self.env.common_step_counter / self.num_env_step / self.cfg.curriculum_iterations)
            self.vel_command_b[env_ids, 0] = (r.uniform_(*self.cfg.ranges_init.lin_vel_x)) * torch.clamp((1 - count), 0, 1) + (r.uniform_(*self.cfg.ranges_final.lin_vel_x)) * torch.clamp(count, 0, 1)
            self.vel_command_b[env_ids, 1] = (r.uniform_(*self.cfg.ranges_init.lin_vel_y)) * torch.clamp((1 - count), 0, 1) + (r.uniform_(*self.cfg.ranges_final.lin_vel_y)) * torch.clamp(count, 0, 1)
            self.vel_command_b[env_ids, 2] = (r.uniform_(*self.cfg.ranges_init.ang_vel_z)) * torch.clamp((1 - count), 0, 1) + (r.uniform_(*self.cfg.ranges_final.ang_vel_z)) * torch.clamp(count, 0, 1)

        else:
            self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
            self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
            self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)    

        # heading target
        if self.cfg.heading_command:
            self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
            # update heading envs
            self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
        # update standing envs
        self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs
        
    def _update_command(self):
        """Post-processes the velocity command.

        This function sets velocity command to zero for standing environments and computes angular
        velocity from heading direction if the heading_command flag is set.
        """
        # Compute angular velocity from heading direction
        if self.cfg.heading_command:
            # resolve indices of heading envs
            env_ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
            # compute angular velocity
            heading_error = math_utils.wrap_to_pi(self.heading_target[env_ids] - self.robot.data.heading_w[env_ids])
            self.vel_command_b[env_ids, 2] = torch.clip(
                self.cfg.heading_control_stiffness * heading_error,
                min=self.cfg.ranges.ang_vel_z[0],
                max=self.cfg.ranges.ang_vel_z[1],
            )
        # Enforce standing (i.e., zero velocity command) for standing envs
        # TODO: check if conversion is needed
        standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
        self.vel_command_b[standing_env_ids, :] = 0.0

    def _set_debug_vis_impl(self, debug_vis: bool):
        # set visibility of markers
        # note: parent only deals with callbacks. not their visibility
        if debug_vis:
            # create markers if necessary for the first tome
            if not hasattr(self, "goal_vel_visualizer"):
                # -- goal
                self.goal_vel_visualizer = VisualizationMarkers(self.cfg.goal_vel_visualizer_cfg)
                # -- current
                self.current_vel_visualizer = VisualizationMarkers(self.cfg.current_vel_visualizer_cfg)

            # set their visibility to true
            self.goal_vel_visualizer.set_visibility(True)
            self.current_vel_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_vel_visualizer"):
                self.goal_vel_visualizer.set_visibility(False)
                self.current_vel_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # check if robot is initialized
        # note: this is needed in-case the robot is de-initialized. we can't access the data
        if not self.robot.is_initialized:
            return
        # get marker location
        # -- base state
        base_pos_w = self.robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.5
        # -- resolve the scales and quaternions
        vel_des_arrow_scale, vel_des_arrow_quat = self._resolve_xy_velocity_to_arrow(self.command[:, :2])
        vel_arrow_scale, vel_arrow_quat = self._resolve_xy_velocity_to_arrow(self.robot.data.root_lin_vel_b[:, :2])
        # display markers
        self.goal_vel_visualizer.visualize(base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale)
        self.current_vel_visualizer.visualize(base_pos_w, vel_arrow_quat, vel_arrow_scale)

    """
    Internal helpers.
    """

    def _resolve_xy_velocity_to_arrow(self, xy_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Converts the XY base velocity command to arrow direction rotation."""
        # obtain default scale of the marker
        default_scale = self.goal_vel_visualizer.cfg.markers["arrow"].scale
        # arrow-scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(xy_velocity.shape[0], 1)
        arrow_scale[:, 0] *= torch.linalg.norm(xy_velocity, dim=1) * 3.0
        # arrow-direction
        heading_angle = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
        # convert everything back from base to world frame
        base_quat_w = self.robot.data.root_quat_w
        arrow_quat = math_utils.quat_mul(base_quat_w, arrow_quat)

        return arrow_scale, arrow_quat

    
@configclass
class CurriculumUniformVelocityCommandCfg(CommandTermCfg):
    """Configuration for the uniform velocity command generator."""

    class_type: type = CurriculumUniformVelocityCommand

    asset_name: str = MISSING
    """Name of the asset in the environment for which the commands are generated."""

    heading_command: bool = False
    """Whether to use heading command or angular velocity command. Defaults to False.

    If True, the angular velocity command is computed from the heading error, where the
    target heading is sampled uniformly from provided range. Otherwise, the angular velocity
    command is sampled uniformly from provided range.
    """

    heading_control_stiffness: float = 1.0
    """Scale factor to convert the heading error to angular velocity command. Defaults to 1.0."""

    rel_standing_envs: float = 0.0
    """The sampled probability of environments that should be standing still. Defaults to 0.0."""

    rel_heading_envs: float = 1.0
    """The sampled probability of environments where the robots follow the heading-based angular velocity command
    (the others follow the sampled angular velocity command). Defaults to 1.0.

    This parameter is only used if :attr:`heading_command` is True.
    """
    enable_curriculum: bool = False
    """Go2Arm curriculum flag.
    check velocity_command.py for more details
    """
    
    @configclass
    class Ranges:
        """Uniform distribution ranges for the velocity commands."""

        lin_vel_x: tuple[float, float] = MISSING
        """Range for the linear-x velocity command (in m/s)."""

        lin_vel_y: tuple[float, float] = MISSING
        """Range for the linear-y velocity command (in m/s)."""

        ang_vel_z: tuple[float, float] = MISSING
        """Range for the angular-z velocity command (in rad/s)."""

        heading: tuple[float, float] | None = None
        """Range for the heading command (in rad). Defaults to None.

        This parameter is only used if :attr:`~UniformVelocityCommandCfg.heading_command` is True.
        """

    ranges: Ranges = MISSING
    """Distribution ranges for the velocity commands, which is valid when enable_curriculum = False."""
    
    ranges_init: Ranges = None
    """The initial range, which is valid when enable_curriculum = True.
    check velocity_command.py for more details"""
    
    ranges_final: Ranges = None
    """The maximum range, which is valid when enable_curriculum = True.
    check velocity_command.py for more details"""

    curriculum_iterations: float = 1.0
    """max curriculum iteration for the velocity command, which is valid when enable_curriculum = True.
    Optimal accuracy is achieved at num_env=4096, while other settings may lead to suboptimal results.
    check velocity_command.py for more details"""

    goal_vel_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_goal"
    )
    """The configuration for the goal velocity visualization marker. Defaults to GREEN_ARROW_X_MARKER_CFG."""

    current_vel_visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_current"
    )
    """The configuration for the current velocity visualization marker. Defaults to BLUE_ARROW_X_MARKER_CFG."""

    # Set the scale of the visualization markers to (0.5, 0.5, 0.5)
    goal_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
    current_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)