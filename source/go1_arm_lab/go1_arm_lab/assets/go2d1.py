# go2d1.py
import os

import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.actuators import DCMotorCfg

# Resolve the URDF path relative to this file:
# repo/
#   assets/
#     go2d1.py  <-- this file
#     urdf/go2d1.urdf
#     meshes/...
current_dir = os.path.dirname(os.path.abspath(__file__))
urdf_file_path = os.path.join(current_dir, "urdf", "go2d1.urdf")

# --- Actuator groups ---------------------------------------------------------
# GO2 legs (DC motors, same specs as your example snippet)
GO2_LEG_ACTUATOR_CFG = DCMotorCfg(
    joint_names_expr=[
        ".*_hip_joint",
        ".*_thigh_joint",
        ".*_calf_joint",
    ],
    effort_limit=23.5,
    saturation_effort=23.5,
    velocity_limit=30.0,
    stiffness=25.0,
    damping=0.5,
    friction=0.0,
)

# D1 arm (conservative defaults; adjust limits as needed)
# If your URDF uses different joint names, update the regex below.
D1_ARM_ACTUATOR_CFG = DCMotorCfg(
    joint_names_expr=[
        # Match D1 arm joints in this URDF
        # Joints are named exactly: Joint1 ... Joint6
        "Joint[1-6]",
    ],
    velocity_limit=3.14,         # ~180 deg/s
    effort_limit=10.0,
    saturation_effort=10.0,
    stiffness=10.0,
    damping=0.5,
    friction=0.0,
    armature=0.01,
)

# --- Articulation configuration ---------------------------------------------
GO2D1CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=False,
        asset_path=urdf_file_path,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=0.0, damping=0.0
            )
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Base pose: slightly higher than your USD config; matches GO2 example
        pos=(0.0, 0.0, 0.38),
        # Leg joint presets copied from the GO2 URDF example you provided
        joint_pos={
            ".*L_hip_joint": 0.0,
            ".*R_hip_joint": -0.0,
            "F.*_thigh_joint": 0.8,
            "R.*_thigh_joint": 0.8,
            ".*_calf_joint": -1.5,
            # (Arm joints left to URDF defaults; add explicit angles here if needed)
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": GO2_LEG_ACTUATOR_CFG,
        "arm": D1_ARM_ACTUATOR_CFG,
    },
)
