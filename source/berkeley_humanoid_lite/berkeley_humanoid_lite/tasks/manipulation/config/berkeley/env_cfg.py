"""Berkeley Humanoid Lite fixed-hand Reach configuration."""

from isaaclab.utils import configclass

from berkeley_humanoid_lite.tasks.manipulation.fixed_hand_env_cfg import FixedHandPushEnvCfg, FixedHandReachEnvCfg
from berkeley_humanoid_lite_assets.robots.berkeley_humanoid_lite import HUMANOID_LITE_CFG


@configclass
class BerkeleyFixedHandReachEnvCfg(FixedHandReachEnvCfg):
    """Use the complete 22-joint robot while exposing only its ten arm joints."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.robot = HUMANOID_LITE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.articulation_props.fix_root_link = True
        self.scene.robot.init_state.joint_pos["arm_left_elbow_pitch_joint"] = 0.35
        self.scene.robot.init_state.joint_pos["arm_right_elbow_pitch_joint"] = -0.35


@configclass
class BerkeleyFixedHandPushEnvCfg(FixedHandPushEnvCfg):
    """Use the same full fixed-base robot and exact 10D action contract for Push."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.robot = HUMANOID_LITE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.articulation_props.fix_root_link = True
        self.scene.robot.init_state.joint_pos["arm_left_elbow_pitch_joint"] = 0.70
        self.scene.robot.init_state.joint_pos["arm_right_elbow_pitch_joint"] = -0.70
