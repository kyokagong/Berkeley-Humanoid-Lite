"""Dataset gates exercised against an episode captured from real Isaac PhysX."""

import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.vla.collect_lerobot import (
    CAMERA_NAMES,
    DEPTH_DIR_NAME,
    ReachCaptureController,
    apply_capture_profile,
    build_capture_subprocess_command,
    camera_calibration_manifest,
    capture_seed,
    episode_source_id,
    split_both_task_arguments,
    trajectory_derivative_report,
)
from scripts.vla.validate_dataset import (
    validate_depth_frame,
    validate_episode,
    validate_initial_action_contract,
)


REAL_EPISODE = Path("outputs/vla/datasets/raw_chest_rgbd_v1_smoke/push/episode_000000")
REAL_CHEST_DEPTH = Path(
    "outputs/vla/cameras/chest_rgbd_v3/calibration/push_formal/"
    "samples/seed_3000/camera_chest_depth_mm.png"
)


class DatasetValidatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not REAL_EPISODE.exists():
            raise RuntimeError(
                f"real capture is missing: run scripts/vla/collect_lerobot.py for {REAL_EPISODE}"
            )

    def test_real_push_episode_passes_all_physical_and_visual_gates(self) -> None:
        report = validate_episode(REAL_EPISODE)

        self.assertEqual(report["task"], "push")
        self.assertEqual(report["frames"], 59)
        self.assertEqual(report["state_shape"], [59, 10])
        self.assertEqual(report["action_shape"], [59, 10])
        self.assertTrue(report["success_recomputed"])
        self.assertEqual(report["terminal_success_hold_frames"], 3)
        self.assertEqual(set(report["camera_min_channel_variance"]), {"camera_top"})
        self.assertEqual(report["depth_encoding"], "uint16_png_mm")
        self.assertEqual(report["depth_scale_m"], 0.001)
        self.assertEqual(report["depth_frames"], 59)
        self.assertGreaterEqual(report["minimum_workspace_depth_valid_fraction"], 0.95)
        self.assertLessEqual(report["max_state_velocity_rad_s"], 2.0)
        self.assertLessEqual(report["max_action_velocity_rad_s"], 2.0)

    def test_single_rgb_and_real_uint16_depth_contract(self) -> None:
        self.assertEqual(CAMERA_NAMES, ("camera_top",))
        self.assertEqual(DEPTH_DIR_NAME, "camera_chest_depth")
        quality = validate_depth_frame(REAL_CHEST_DEPTH, task="push")
        self.assertEqual(quality["dtype"], "uint16")
        self.assertEqual(quality["shape"], [224, 224])
        self.assertGreaterEqual(quality["workspace_valid_fraction"], 0.95)

    def test_frozen_camera_calibration_covers_100_real_seeds(self) -> None:
        manifest = camera_calibration_manifest(
            Path("outputs/vla/cameras/chest_rgbd_v3/calibration")
        )
        self.assertEqual(manifest["version"], "chest_rgbd_v3")
        self.assertEqual(manifest["seed_count"], 100)
        self.assertEqual(manifest["profiles"], 4)
        self.assertEqual(len(manifest["sha256"]), 64)

    def test_capture_rejects_real_trajectory_that_exceeds_state_jerk_gate(self) -> None:
        import numpy as np

        with np.load(
            "outputs/vla/datasets/raw_chest_rgbd_v1_formal/push/episode_000018/data.npz"
        ) as invalid:
            report = trajectory_derivative_report(invalid["state"], invalid["action"])
        self.assertFalse(report["passed"])
        self.assertGreater(report["state_jerk"], 150.0)

    def test_capture_seed_namespaces_tasks_and_roles(self) -> None:
        self.assertEqual(capture_seed("reach", 9000, 1), 9000)
        self.assertEqual(capture_seed("reach", 9000, 2), 9001)
        self.assertEqual(capture_seed("push", 9000, 1), 1009000)
        self.assertEqual(
            episode_source_id("held_out", "push", 1009000),
            "held_out:push:seed:1009000",
        )

    def test_both_tasks_run_in_separate_isaac_processes(self) -> None:
        commands = split_both_task_arguments(
            ["collect_lerobot.py", "--task", "both", "--headless"]
        )
        self.assertEqual(commands[0], ["collect_lerobot.py", "--task", "reach", "--headless"])
        self.assertEqual(commands[1], ["collect_lerobot.py", "--task", "push", "--headless"])
        self.assertIsNone(
            split_both_task_arguments(["collect_lerobot.py", "--task", "reach"])
        )
        self.assertEqual(
            build_capture_subprocess_command(
                "/isaac/python3",
                commands[0],
            ),
            [
                "/isaac/python3",
                "collect_lerobot.py",
                "--task",
                "reach",
                "--headless",
            ],
        )

    def test_formal_profile_widens_real_reset_ranges(self) -> None:
        left_ranges = SimpleNamespace(
            pos_x=(-0.04, -0.02),
            pos_y=(0.247, 0.253),
            pos_z=(0.485, 0.495),
        )
        right_ranges = SimpleNamespace(
            pos_x=(-0.04, -0.02),
            pos_y=(-0.253, -0.247),
            pos_z=(0.485, 0.495),
        )
        cfg = SimpleNamespace(
            events=SimpleNamespace(
                reset_robot_joints=SimpleNamespace(
                    params={"position_range": (-0.01, 0.01)}
                ),
                reset_object=SimpleNamespace(params={}),
            ),
            commands=SimpleNamespace(
                left_ee_pose=SimpleNamespace(ranges=left_ranges),
                right_ee_pose=SimpleNamespace(ranges=right_ranges),
            ),
        )

        apply_capture_profile(cfg, task="push", profile="formal")

        self.assertEqual(
            cfg.events.reset_robot_joints.params["position_range"],
            (-0.03, 0.03),
        )
        self.assertEqual(cfg.events.reset_object.params["x_range"], (-0.10, -0.04))
        self.assertEqual(
            cfg.events.reset_object.params["y_abs_range"],
            (0.235, 0.265),
        )
        self.assertEqual(left_ranges.pos_x, (-0.08, 0.01))
        self.assertEqual(left_ranges.pos_y, (0.22, 0.28))
        self.assertEqual(left_ranges.pos_z, (0.45, 0.53))
        self.assertEqual(right_ranges.pos_y, (-0.28, -0.22))

    def test_heldout_profile_is_wider_than_formal_training(self) -> None:
        left_ranges = SimpleNamespace(pos_x=None, pos_y=None, pos_z=None)
        right_ranges = SimpleNamespace(pos_x=None, pos_y=None, pos_z=None)
        cfg = SimpleNamespace(
            events=SimpleNamespace(
                reset_robot_joints=SimpleNamespace(params={}),
                reset_object=SimpleNamespace(params={}),
            ),
            commands=SimpleNamespace(
                left_ee_pose=SimpleNamespace(ranges=left_ranges),
                right_ee_pose=SimpleNamespace(ranges=right_ranges),
            ),
        )

        apply_capture_profile(cfg, task="push", profile="heldout")

        self.assertEqual(cfg.events.reset_robot_joints.params["position_range"], (-0.05, 0.05))
        self.assertEqual(cfg.events.reset_object.params["x_range"], (-0.11, -0.03))
        self.assertEqual(cfg.events.reset_object.params["y_abs_range"], (0.225, 0.275))
        self.assertEqual(left_ranges.pos_x, (-0.10, 0.03))
        self.assertEqual(left_ranges.pos_y, (0.20, 0.30))
        self.assertEqual(left_ranges.pos_z, (0.43, 0.55))
        self.assertEqual(right_ranges.pos_y, (-0.30, -0.20))

    def test_far_reach_accepts_only_the_targeted_distance_bucket(self) -> None:
        controller = ReachCaptureController("far")
        self.assertFalse(controller.initialize(0.119))
        controller.reset()
        self.assertTrue(controller.initialize(0.135))
        controller.reset()
        self.assertFalse(controller.initialize(0.151))

    def test_terminal_correction_starts_recording_inside_four_to_eight_cm(self) -> None:
        import torch

        controller = ReachCaptureController("terminal_correction")
        self.assertTrue(controller.initialize(0.12))
        target = torch.zeros(3)
        controller.control_target(torch.tensor([0.09, 0.0, 0.0]), target)
        self.assertFalse(controller.recording)
        controller.control_target(torch.tensor([0.07, 0.0, 0.0]), target)
        self.assertTrue(controller.recording)
        self.assertAlmostEqual(controller.report()["recording_start_distance_m"], 0.07, places=6)

    def test_overshoot_recovery_crosses_target_before_recording(self) -> None:
        import torch

        controller = ReachCaptureController("overshoot_recovery", overshoot_offset=0.06)
        self.assertTrue(controller.initialize(0.12))
        target = torch.zeros(3)
        controller.control_target(torch.tensor([-0.03, 0.0, 0.0]), target)
        self.assertFalse(controller.recording)
        controller.control_target(torch.tensor([0.02, 0.05, 0.0]), target)
        self.assertFalse(controller.recording)
        controller.control_target(torch.tensor([0.02, 0.05, 0.0]), target)
        self.assertTrue(controller.recording)
        report = controller.report()
        self.assertGreater(report["recording_start_distance_m"], 0.05)
        self.assertAlmostEqual(report["overshoot_crossing_projection_m"], 0.02, places=6)
        self.assertAlmostEqual(report["overshoot_recording_projection_m"], 0.02, places=6)
        self.assertAlmostEqual(
            report["overshoot_min_distance_before_recording_m"],
            0.03,
            places=6,
        )

    def test_overshoot_rejects_radial_motion_smaller_than_offline_gate(self) -> None:
        import torch

        controller = ReachCaptureController("overshoot_recovery")
        controller.phase = "overshoot_deviation"
        controller.overshoot_direction = torch.tensor([1.0, 0.0, 0.0])
        controller.overshoot_target = torch.tensor([0.1, 0.0, 0.0])
        controller.distance_trace = [0.034]

        controller.control_target(torch.tensor([0.050, 0.0, 0.0]), torch.zeros(3))
        self.assertFalse(controller.recording)

        controller.control_target(torch.tensor([0.055, 0.0, 0.0]), torch.zeros(3))
        self.assertTrue(controller.recording)

    def test_action_clip_recovery_records_real_bounded_perturbation(self) -> None:
        import torch

        controller = ReachCaptureController(
            "action_clip_recovery",
            action_clip_max_delta=0.08,
            action_clip_request_delta=0.20,
        )
        self.assertTrue(controller.initialize(0.12))
        target = torch.zeros(3)
        controller.control_target(torch.tensor([0.065, 0.0, 0.0]), target)
        self.assertTrue(controller.action_clip_active)
        controller.record_action_clip(
            torch.tensor([[0.20, 0.0]]),
            torch.tensor([[0.08, 0.0]]),
        )
        controller.control_target(torch.tensor([0.076, 0.0, 0.0]), target)
        report = controller.report()
        self.assertTrue(controller.recording)
        self.assertEqual(report["action_clip_values"], 1)
        self.assertAlmostEqual(report["action_clip_max_requested_delta_rad"], 0.20)
        self.assertAlmostEqual(report["action_clip_max_applied_delta_rad"], 0.08)

    def test_delayed_reach_requires_state_aligned_first_action(self) -> None:
        import numpy as np

        state = np.zeros((3, 10), dtype=np.float32)
        action = np.zeros((3, 10), dtype=np.float32)
        action[0, 2] = 0.0032
        reach_capture = {
            "mode": "terminal_correction",
            "recording_command_contract": "state_aligned_jerk_limited_v1",
            "recording_command_reinitialized": True,
            "recording_initial_max_action_delta_rad": 0.0032,
        }

        measured = validate_initial_action_contract(
            state,
            action,
            reach_capture,
            source="synthetic contract arrays",
        )

        self.assertAlmostEqual(measured, 0.0032, places=6)

    def test_delayed_reach_rejects_hidden_pre_roll_command(self) -> None:
        import numpy as np

        state = np.zeros((3, 10), dtype=np.float32)
        action = np.zeros((3, 10), dtype=np.float32)
        action[0, 2] = 0.061
        reach_capture = {
            "mode": "overshoot_recovery",
            "recording_command_contract": "state_aligned_jerk_limited_v1",
            "recording_command_reinitialized": True,
            "recording_initial_max_action_delta_rad": 0.061,
        }

        with self.assertRaisesRegex(ValueError, "jerk-limited restart limit"):
            validate_initial_action_contract(
                state,
                action,
                reach_capture,
                source="synthetic contract arrays",
            )

    def test_delayed_reach_rejects_missing_reinitialization_evidence(self) -> None:
        import numpy as np

        values = np.zeros((3, 10), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "no state-aligned command contract"):
            validate_initial_action_contract(
                values,
                values,
                {"mode": "action_clip_recovery"},
                source="synthetic contract arrays",
            )

    def test_all_tasks_reject_first_action_above_deployment_limit(self) -> None:
        import numpy as np

        state = np.zeros((3, 10), dtype=np.float32)
        action = np.zeros((3, 10), dtype=np.float32)
        action[0, 0] = 0.081
        with self.assertRaisesRegex(ValueError, "exceeds deployment limit"):
            validate_initial_action_contract(
                state,
                action,
                None,
                source="synthetic contract arrays",
            )


if __name__ == "__main__":
    unittest.main()
