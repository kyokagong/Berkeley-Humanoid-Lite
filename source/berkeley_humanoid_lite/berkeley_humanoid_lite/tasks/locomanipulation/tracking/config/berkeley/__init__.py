"""Register Berkeley Humanoid Lite whole-body tracking."""

import gymnasium as gym

from . import agents, env_cfg


gym.register(
    id="Tracking-Berkeley-Humanoid-Lite-WholeBody-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.BerkeleyHumanoidLiteWholeBodyEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLiteWholeBodyPPORunnerCfg,
    },
)

