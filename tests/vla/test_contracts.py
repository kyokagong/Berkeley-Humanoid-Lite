import unittest

import torch
from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

from berkeley_humanoid_lite.tasks.manipulation.contracts import (
    ARM_JOINT_NAMES,
    clip_arm_targets,
    validate_arm_vector,
)
from berkeley_humanoid_lite_assets.robots.berkeley_humanoid_lite import HUMANOID_LITE_ARM_JOINTS


EXPECTED_ARM_JOINT_NAMES = (
    "arm_left_shoulder_pitch_joint",
    "arm_left_shoulder_roll_joint",
    "arm_left_shoulder_yaw_joint",
    "arm_left_elbow_pitch_joint",
    "arm_left_elbow_roll_joint",
    "arm_right_shoulder_pitch_joint",
    "arm_right_shoulder_roll_joint",
    "arm_right_shoulder_yaw_joint",
    "arm_right_elbow_pitch_joint",
    "arm_right_elbow_roll_joint",
)


def tearDownModule():
    simulation_app.close()


class ArmContractTest(unittest.TestCase):
    def test_joint_order_is_the_asset_order(self):
        self.assertEqual(ARM_JOINT_NAMES, EXPECTED_ARM_JOINT_NAMES)
        self.assertEqual(ARM_JOINT_NAMES, tuple(HUMANOID_LITE_ARM_JOINTS))
        self.assertEqual(len(set(ARM_JOINT_NAMES)), 10)

    def test_validate_arm_vector_rejects_wrong_width_and_non_finite_values(self):
        validate_arm_vector(torch.zeros(2, 10), name="state")

        with self.assertRaisesRegex(ValueError, "last dimension must be 10"):
            validate_arm_vector(torch.zeros(2, 9), name="state")

        values = torch.zeros(2, 10)
        values[1, 4] = torch.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_arm_vector(values, name="action")

    def test_clip_arm_targets_applies_joint_and_per_step_limits(self):
        current = torch.zeros(1, 10)
        targets = torch.tensor([[2.0, -2.0, 0.4, -0.4, 0.05, 1.0, -1.0, 0.3, -0.3, 0.0]])
        lower = torch.full((10,), -0.25)
        upper = torch.full((10,), 0.25)

        clipped = clip_arm_targets(targets, current, lower, upper, max_delta=0.1)

        expected = torch.tensor([[0.1, -0.1, 0.1, -0.1, 0.05, 0.1, -0.1, 0.1, -0.1, 0.0]])
        torch.testing.assert_close(clipped, expected)


if __name__ == "__main__":
    unittest.main()
