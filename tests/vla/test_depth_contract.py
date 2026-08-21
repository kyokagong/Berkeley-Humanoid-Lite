"""Pure tensor tests for the synchronized chest-depth side channel."""

import unittest

import torch
from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app
from berkeley_humanoid_lite.tasks.manipulation.contracts import (
    depth_quality,
    encode_depth_mm,
    project_points_ros,
)


def tearDownModule() -> None:
    simulation_app.close()


class DepthContractTest(unittest.TestCase):
    def test_depth_encoder_uses_uint16_millimetres_and_zero_for_invalid_values(self) -> None:
        depth_m = torch.tensor(
            [[[[0.10], [0.1234], [3.0], [0.0], [-1.0], [float("inf")], [float("nan")], [3.1]]]],
            dtype=torch.float32,
        )

        encoded = encode_depth_mm(depth_m, min_m=0.1, max_m=3.0)

        self.assertEqual(encoded.dtype, torch.uint16)
        self.assertEqual(encoded.shape, depth_m.shape)
        self.assertEqual(encoded.flatten().tolist(), [100, 123, 3000, 0, 0, 0, 0, 0])

    def test_depth_quality_ignores_invalid_values_and_reports_metric_quantiles(self) -> None:
        depth_m = torch.tensor(
            [[[[0.1], [0.2]], [[0.3], [float("inf")]]]],
            dtype=torch.float32,
        )

        quality = depth_quality(depth_m, min_m=0.1, max_m=3.0)

        self.assertAlmostEqual(float(quality["valid_fraction"]), 0.75)
        self.assertAlmostEqual(float(quality["minimum_m"]), 0.1)
        self.assertAlmostEqual(float(quality["p01_m"]), 0.102, places=5)
        self.assertAlmostEqual(float(quality["p05_m"]), 0.11, places=5)
        self.assertAlmostEqual(float(quality["p50_m"]), 0.2, places=5)

    def test_depth_quality_rejects_a_frame_without_valid_depth(self) -> None:
        with self.assertRaisesRegex(ValueError, "no valid depth"):
            depth_quality(
                torch.tensor([[[[float("inf")]]]], dtype=torch.float32),
                min_m=0.1,
                max_m=3.0,
            )

    def test_depth_contract_rejects_invalid_ranges_and_shapes(self) -> None:
        depth = torch.ones((1, 2, 2, 1), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "min_m"):
            encode_depth_mm(depth, min_m=3.0, max_m=0.1)
        with self.assertRaisesRegex(ValueError, "last dimension"):
            depth_quality(torch.ones((1, 2, 2), dtype=torch.float32), min_m=0.1, max_m=3.0)

    def test_ros_projection_returns_pixels_and_rejects_points_behind_camera(self) -> None:
        points_world = torch.tensor(
            [[0.0, 0.0, 1.0], [1.0, 0.0, 2.0], [0.0, 1.0, 2.0], [0.0, 0.0, -1.0]]
        )
        intrinsics = torch.tensor([[100.0, 0.0, 112.0], [0.0, 100.0, 112.0], [0.0, 0.0, 1.0]])

        pixels, visible = project_points_ros(
            points_world,
            camera_position_world=torch.zeros(3),
            camera_quaternion_world_ros=torch.tensor([1.0, 0.0, 0.0, 0.0]),
            intrinsics=intrinsics,
        )

        torch.testing.assert_close(
            pixels[:3],
            torch.tensor([[112.0, 112.0], [162.0, 112.0], [112.0, 162.0]]),
        )
        self.assertEqual(visible.tolist(), [True, True, True, False])


if __name__ == "__main__":
    unittest.main()
