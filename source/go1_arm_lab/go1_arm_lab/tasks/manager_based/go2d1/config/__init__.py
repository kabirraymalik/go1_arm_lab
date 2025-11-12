
# SPDX-License-Identifier: Apache-2.0

import gymnasium as gym

from . import flat_env_cfg
from .agents import rsl_rl_ppo_cfg

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Flat-go2d1",
    entry_point="go1_arm_lab.tasks.manager_based.go2d1.manager_env:ManagerRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.go2d1FlatEnvCfg,
        "rsl_rl_cfg_entry_point": rsl_rl_ppo_cfg.Go2d1FlatPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Flat-go2d1-Play",
    entry_point="go1_arm_lab.tasks.manager_based.go2d1.manager_env:ManagerRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.go2d1FlatEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": rsl_rl_ppo_cfg.Go2d1FlatPPORunnerCfg,
    },
)
