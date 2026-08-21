"""Configuration contract for the real-contact fixed-hand Push environment."""

import unittest

from isaaclab.app import AppLauncher


simulation_app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402

from berkeley_humanoid_lite.tasks.manipulation.config.berkeley.env_cfg import (  # noqa: E402
    BerkeleyFixedHandPushEnvCfg,
)


TASK_ID = "Isaac-Berkeley-Humanoid-Lite-FixedHand-Push-v0"


def tearDownModule() -> None:
    simulation_app.close()


class PushConfigTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = BerkeleyFixedHandPushEnvCfg()

    def test_real_table_object_target_and_contact_sensor_exist(self) -> None:
        self.assertIsNotNone(self.cfg.scene.table)
        self.assertIsNotNone(self.cfg.scene.object)
        self.assertIsNotNone(self.cfg.scene.target_left)
        self.assertIsNotNone(self.cfg.scene.target_right)
        self.assertTrue(self.cfg.scene.object.spawn.activate_contact_sensors)
        self.assertIn("/Object", self.cfg.scene.object_contact.prim_path)

    def test_success_and_failure_are_explicit_physics_predicates(self) -> None:
        self.assertEqual(self.cfg.terminations.success.func.__name__, "push_success")
        self.assertEqual(self.cfg.terminations.failure.func.__name__, "push_failure")
        self.assertIn("target_radius", self.cfg.terminations.success.params)
        self.assertIsNotNone(self.cfg.rewards.object_target_progress)
        self.assertIsNotNone(self.cfg.rewards.object_fall)

    def test_only_physics_backed_push_is_registered(self) -> None:
        self.assertIn(TASK_ID, gym.registry)
        self.assertNotIn("Isaac-Berkeley-Humanoid-Lite-FixedHand-Hook-v0", gym.registry)
        self.assertNotIn("Isaac-Berkeley-Humanoid-Lite-FixedHand-BimanualPinch-v0", gym.registry)


if __name__ == "__main__":
    unittest.main()
