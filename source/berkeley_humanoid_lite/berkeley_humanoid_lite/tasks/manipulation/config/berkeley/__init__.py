"""Register the first fixed-hand Berkeley manipulation task."""

import gymnasium as gym

gym.register(
    id="Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "berkeley_humanoid_lite.tasks.manipulation.config.berkeley.env_cfg:"
            "BerkeleyFixedHandReachEnvCfg"
        ),
    },
)

gym.register(
    id="Isaac-Berkeley-Humanoid-Lite-FixedHand-Push-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "berkeley_humanoid_lite.tasks.manipulation.config.berkeley.env_cfg:"
            "BerkeleyFixedHandPushEnvCfg"
        ),
    },
)
