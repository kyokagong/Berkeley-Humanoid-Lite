"""Configuration contract for the fixed-root Berkeley Reach environment."""

import unittest

from isaaclab.app import AppLauncher


simulation_app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402

from berkeley_humanoid_lite.tasks.manipulation.contracts import ARM_JOINT_NAMES  # noqa: E402
from berkeley_humanoid_lite.tasks.manipulation.config.berkeley.env_cfg import (  # noqa: E402
    BerkeleyFixedHandReachEnvCfg,
)


TASK_ID = "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0"


def tearDownModule() -> None:
    simulation_app.close()


class ReachConfigTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = BerkeleyFixedHandReachEnvCfg()

    def test_fixed_root_and_control_frequencies(self) -> None:
        self.assertTrue(self.cfg.scene.robot.spawn.articulation_props.fix_root_link)
        self.assertAlmostEqual(self.cfg.sim.dt, 1.0 / 200.0)
        self.assertEqual(self.cfg.decimation, 10)
        self.assertAlmostEqual(1.0 / (self.cfg.sim.dt * self.cfg.decimation), 20.0)

    def test_absolute_action_is_the_exact_ten_joint_contract(self) -> None:
        action = self.cfg.actions.arm_action
        self.assertEqual(tuple(action.joint_names), ARM_JOINT_NAMES)
        self.assertTrue(action.preserve_order)
        self.assertFalse(action.use_default_offset)
        self.assertEqual(action.scale, 1.0)
        initial = self.cfg.scene.robot.init_state.joint_pos
        self.assertGreater(initial["arm_left_elbow_pitch_joint"], 0.0)
        self.assertLess(initial["arm_right_elbow_pitch_joint"], 0.0)

    def test_both_hand_frames_and_explicit_outcomes(self) -> None:
        self.assertEqual(self.cfg.commands.left_ee_pose.body_name, "arm_left_hand_link")
        self.assertEqual(self.cfg.commands.right_ee_pose.body_name, "arm_right_hand_link")
        self.assertIsNotNone(self.cfg.terminations.success)
        self.assertIsNotNone(self.cfg.terminations.failure)

    def test_one_chest_rgbd_camera_has_stable_mount_and_outputs(self) -> None:
        camera = self.cfg.scene.camera_chest
        self.assertEqual((camera.height, camera.width), (224, 224))
        self.assertEqual(camera.data_types, ["rgb", "distance_to_image_plane"])
        self.assertEqual(camera.update_period, 0.0)
        self.assertEqual(self.cfg.sim.render_interval, self.cfg.decimation)
        self.assertIn("/Robot/base/CameraChest", camera.prim_path)
        self.assertFalse(hasattr(self.cfg.scene, "camera_wrist_left"))
        self.assertFalse(hasattr(self.cfg.scene, "camera_wrist_right"))

    def test_policy_observation_exposes_only_vla_inputs(self) -> None:
        terms = set(self.cfg.observations.policy.__dict__)
        self.assertTrue({"state", "camera_top"} <= terms)
        self.assertFalse({"camera_wrist_left", "camera_wrist_right"} & terms)
        self.assertFalse(
            {"selected_target_position", "selected_hand", "arm_joint_velocity", "previous_action"} & terms
        )
        self.assertFalse(self.cfg.observations.policy.concatenate_terms)

    def test_reach_and_push_are_registered_at_this_gate(self) -> None:
        self.assertIn(TASK_ID, gym.registry)
        self.assertIn("Isaac-Berkeley-Humanoid-Lite-FixedHand-Push-v0", gym.registry)
        for deferred_task in ("Hook", "BimanualPinch"):
            self.assertNotIn(f"Isaac-Berkeley-Humanoid-Lite-FixedHand-{deferred_task}-v0", gym.registry)


if __name__ == "__main__":
    unittest.main()
