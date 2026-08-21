"""Base configuration for fixed-root, fixed-hand manipulation."""

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass

from . import mdp
from .contracts import ARM_JOINT_NAMES

HAND_BODY_NAMES = ("arm_left_hand_link", "arm_right_hand_link")
ARM_ENTITY = SceneEntityCfg("robot", joint_names=list(ARM_JOINT_NAMES), preserve_order=True)
HANDS_ENTITY = SceneEntityCfg("robot", body_names=list(HAND_BODY_NAMES), preserve_order=True)
LEFT_TARGET_MARKER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/Reach/LeftTarget",
    markers={
        "target": sim_utils.SphereCfg(
            radius=0.035,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.05, 0.05)),
        )
    },
)
RIGHT_TARGET_MARKER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/Reach/RightTarget",
    markers={
        "target": sim_utils.SphereCfg(
            radius=0.035,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.15, 0.8)),
        )
    },
)
CURRENT_HAND_MARKER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/Reach/CurrentHand",
    markers={
        "current": sim_utils.SphereCfg(
            radius=0.001,
            visible=False,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5), opacity=0.0),
        )
    },
)


@configclass
class FixedHandReachSceneCfg(InteractiveSceneCfg):
    """A full humanoid articulation with its root fixed and no synthetic grasp mechanism."""

    robot: ArticulationCfg = MISSING
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    camera_chest = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/CameraChest",
        # Rendering already runs once per 20 Hz policy step.  Updating on every
        # render avoids Camera's floating-period scheduler occasionally
        # reusing the preceding frame near an update boundary.
        update_period=0.0,
        height=224,
        width=224,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=8.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 3.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(-0.08, 0.0, 0.82),
            rot=(0.0, -0.6088, 0.0, 0.7934),
            convention="world",
        ),
    )


@configclass
class CommandsCfg:
    """Independent reachable targets; one hand is selected per episode."""

    left_ee_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=HAND_BODY_NAMES[0],
        resampling_time_range=(10.0, 10.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(-0.04, -0.02),
            pos_y=(0.247, 0.253),
            pos_z=(0.485, 0.495),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(-math.pi, math.pi),
        ),
        goal_pose_visualizer_cfg=LEFT_TARGET_MARKER_CFG,
        current_pose_visualizer_cfg=CURRENT_HAND_MARKER_CFG.replace(prim_path="/Visuals/Reach/LeftCurrentHand"),
    )
    right_ee_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=HAND_BODY_NAMES[1],
        resampling_time_range=(10.0, 10.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(-0.04, -0.02),
            pos_y=(-0.253, -0.247),
            pos_z=(0.485, 0.495),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(-math.pi, math.pi),
        ),
        goal_pose_visualizer_cfg=RIGHT_TARGET_MARKER_CFG,
        current_pose_visualizer_cfg=CURRENT_HAND_MARKER_CFG.replace(prim_path="/Visuals/Reach/RightCurrentHand"),
    )


@configclass
class ActionsCfg:
    """Ten absolute arm joint targets in the frozen contract order."""

    arm_action = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(ARM_JOINT_NAMES),
        scale=1.0,
        preserve_order=True,
        use_default_offset=False,
    )


@configclass
class ObservationsCfg:
    """Proprioception and selected target used by the first Reach policy."""

    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.joint_pos, params={"asset_cfg": ARM_ENTITY})
        camera_top = ObsTerm(
            func=mdp.rgb_image,
            params={"sensor_cfg": SceneEntityCfg("camera_chest")},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Reset the real articulation and select the instructed hand."""

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.01, 0.01),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    select_target_hand = EventTerm(func=mdp.randomize_target_hand, mode="reset")


@configclass
class RewardsCfg:
    """Reach progress, terminal quality, and safety shaping."""

    progress = RewTerm(func=mdp.reach_progress, weight=20.0, params={"asset_cfg": HANDS_ENTITY})
    distance = RewTerm(
        func=mdp.selected_hand_distance,
        weight=-0.5,
        params={"asset_cfg": HANDS_ENTITY},
    )
    success = RewTerm(
        func=mdp.reach_success_bonus,
        weight=5.0,
        params={"asset_cfg": HANDS_ENTITY, "distance_threshold": 0.04},
    )
    action_change = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    joint_limit = RewTerm(
        func=mdp.arm_joint_limit_margin,
        weight=-1.0,
        params={"asset_cfg": ARM_ENTITY, "margin": 0.08},
    )
    non_target_motion = RewTerm(
        func=mdp.non_target_arm_motion,
        weight=-0.002,
        params={"asset_cfg": ARM_ENTITY},
    )


@configclass
class TerminationsCfg:
    """Separate terminal labels are required by data export and future RLinf rollouts."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(
        func=mdp.reach_success,
        params={"asset_cfg": HANDS_ENTITY, "distance_threshold": 0.04, "hold_steps": 3},
    )
    failure = DoneTerm(
        func=mdp.reach_failure,
        params={"asset_cfg": ARM_ENTITY, "limit_tolerance": 1.0e-4},
    )


@configclass
class FixedHandReachEnvCfg(ManagerBasedRLEnvCfg):
    """200 Hz physics and 20 Hz absolute joint-position control."""

    scene: FixedHandReachSceneCfg = FixedHandReachSceneCfg(num_envs=128, env_spacing=2.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self) -> None:
        self.decimation = 10
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.disable_contact_processing = False
        self.num_rerenders_on_reset = 3
        self.viewer.eye = (1.8, 1.8, 1.2)


@configclass
class FixedHandPushSceneCfg(FixedHandReachSceneCfg):
    """Reach scene extended with only real collision-backed Push assets."""

    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.50, 0.90, 0.04),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.35, dynamic_friction=0.2),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.22, 0.18)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.275, 0.0, 0.34)),
    )
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.CuboidCfg(
            size=(0.06, 0.06, 0.06),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.03),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.15, dynamic_friction=0.08),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.08, 0.05)),
            activate_contact_sensors=True,
            semantic_tags=[("class", "push_object")],
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.065, 0.25, 0.39)),
    )
    target_left = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TargetLeft",
        spawn=sim_utils.CuboidCfg(
            size=(0.10, 0.10, 0.003),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.8, 0.1)),
            semantic_tags=[("class", "push_target")],
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.17, 0.25, 0.362)),
    )
    target_right = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TargetRight",
        spawn=sim_utils.CuboidCfg(
            size=(0.10, 0.10, 0.003),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.8, 0.1)),
            semantic_tags=[("class", "push_target")],
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.17, -0.25, 0.362)),
    )
    object_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        update_period=0.005,
        history_length=3,
    )


@configclass
class PushEventCfg(EventCfg):
    """Reset selected hand before placing the cube on its matching side."""

    reset_object = EventTerm(
        func=mdp.reset_push_object,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("object")},
    )


@configclass
class PushRewardsCfg:
    """Real-contact Push shaping."""

    hand_object = RewTerm(
        func=mdp.selected_hand_object_distance,
        weight=-0.2,
        params={"hand_cfg": HANDS_ENTITY},
    )
    object_target_progress = RewTerm(func=mdp.object_target_progress, weight=30.0)
    object_target_distance = RewTerm(func=mdp.object_target_distance, weight=-1.0)
    success = RewTerm(func=mdp.push_success_bonus, weight=10.0, params={"target_radius": 0.05})
    object_fall = RewTerm(func=mdp.object_fall, weight=-10.0)
    action_change = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    joint_limit = RewTerm(
        func=mdp.arm_joint_limit_margin,
        weight=-1.0,
        params={"asset_cfg": ARM_ENTITY, "margin": 0.08},
    )
    non_target_motion = RewTerm(
        func=mdp.non_target_arm_motion,
        weight=-0.002,
        params={"asset_cfg": ARM_ENTITY},
    )


@configclass
class PushTerminationsCfg:
    """Physical Push outcome predicates independent of reward sign."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.push_success, params={"target_radius": 0.05, "hold_steps": 3})
    failure = DoneTerm(
        func=mdp.push_failure,
        params={"arm_cfg": ARM_ENTITY, "limit_tolerance": 1.0e-4},
    )


@configclass
class FixedHandPushEnvCfg(FixedHandReachEnvCfg):
    """Fixed-root Push curriculum with a real table and dynamic cube."""

    scene: FixedHandPushSceneCfg = FixedHandPushSceneCfg(num_envs=128, env_spacing=2.0)
    rewards: PushRewardsCfg = PushRewardsCfg()
    terminations: PushTerminationsCfg = PushTerminationsCfg()
    events: PushEventCfg = PushEventCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.commands.left_ee_pose.debug_vis = False
        self.commands.right_ee_pose.debug_vis = False
