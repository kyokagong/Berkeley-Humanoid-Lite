"""Berkeley Humanoid Lite 50 Hz whole-body tracking environment."""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import berkeley_humanoid_lite.tasks.locomotion.velocity.mdp as locomotion_mdp
from berkeley_humanoid_lite.tasks.locomotion.velocity.config.humanoid.env_cfg import (
    BerkeleyHumanoidLiteEnvCfg,
    CommandsCfg as LocomotionCommandsCfg,
    EventsCfg,
    ObservationsCfg as LocomotionObservationsCfg,
    RewardsCfg as LocomotionRewardsCfg,
    TerminationsCfg,
)
from berkeley_humanoid_lite.tasks.locomanipulation.tracking import mdp
from berkeley_humanoid_lite.tasks.manipulation.contracts import ARM_JOINT_NAMES
from berkeley_humanoid_lite_assets.robots.berkeley_humanoid_lite import HUMANOID_LITE_LEG_JOINTS


ARM_ENTITY = SceneEntityCfg("robot", joint_names=list(ARM_JOINT_NAMES), preserve_order=True)


@configclass
class CommandsCfg(LocomotionCommandsCfg):
    arm_joint_reference = mdp.ArmJointPositionCommandCfg(
        asset_name="robot",
        joint_names=list(ARM_JOINT_NAMES),
        resampling_time_range=(1.5, 3.0),
        debug_vis=False,
    )

    def __post_init__(self):
        self.base_velocity.rel_standing_envs = 0.25
        self.base_velocity.debug_vis = False


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(LocomotionObservationsCfg.PolicyCfg):
        arm_joint_reference = ObsTerm(
            func=mdp.arm_joint_reference_rel,
            params={"command_name": "arm_joint_reference", "asset_cfg": ARM_ENTITY},
        )

    @configclass
    class CriticCfg(PolicyCfg):
        base_lin_vel = ObsTerm(func=locomotion_mdp.base_lin_vel)

        def __post_init__(self):
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class ActionsCfg:
    arm_joint_pos = locomotion_mdp.JointPositionToLimitsActionCfg(
        asset_name="robot",
        joint_names=list(ARM_JOINT_NAMES),
        scale=mdp.ARM_RANGE_FRACTION,
        preserve_order=True,
    )
    leg_joint_pos = locomotion_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=HUMANOID_LITE_LEG_JOINTS,
        scale=0.25,
        preserve_order=True,
        use_default_offset=True,
    )


@configclass
class RewardsCfg(LocomotionRewardsCfg):
    termination_penalty = RewTerm(func=locomotion_mdp.is_terminated, weight=-100.0)
    joint_deviation_shoulder = None
    joint_deviation_elbow = None
    arm_joint_tracking_exp = RewTerm(
        func=mdp.arm_joint_tracking_exp,
        params={
            "command_name": "arm_joint_reference",
            "asset_cfg": ARM_ENTITY,
            "range_fraction": mdp.ARM_RANGE_FRACTION,
            "std": 0.25,
        },
        weight=3.0,
    )
    arm_joint_error_l1 = RewTerm(
        func=mdp.arm_joint_error_l1,
        params={
            "command_name": "arm_joint_reference",
            "asset_cfg": ARM_ENTITY,
            "range_fraction": mdp.ARM_RANGE_FRACTION,
        },
        weight=-0.25,
    )


@configclass
class BerkeleyHumanoidLiteWholeBodyEnvCfg(BerkeleyHumanoidLiteEnvCfg):
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.decimation = 4
        self.sim.render_interval = self.decimation
        self.scene.robot.init_state.joint_pos.update(mdp.ARM_NEUTRAL_POSITIONS)

