import json
import os
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.vla.eval_lingbot_v2 import (
    SeededPolicy,
    _raw_observation,
    action_error_metrics,
    assert_disjoint_episode_sources,
    build_vla_observation,
    depth_shadow_telemetry,
    enter_native_runtime,
    episode_video_paths,
    msgpack_packb,
    msgpack_unpackb,
    numeric_summary,
    resolve_eval_paths,
    runtime_versions,
    summarize_closed_loop,
    summarize_overfit,
    tree_sha256,
    use_oracle_terminal_correction,
    validate_action_chunk,
    write_closed_loop_report,
)


class LingBotEvaluationTest(unittest.TestCase):
    def test_open_loop_restores_lerobot_float_image_to_uint8(self):
        import torch

        sample = {
            "observation.state": torch.zeros(10),
            "observation.images.camera_top": torch.tensor(
                [[[0.0, 0.5, 1.0]], [[0.25, 0.75, 0.5]], [[1.0, 0.0, 0.25]]],
                dtype=torch.float32,
            ),
            "task": "Move the left hand to the red target.",
        }
        observation = _raw_observation(sample, ["observation.images.camera_top"])
        image = observation["observation.images.camera_top"]
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image.shape, (1, 3, 3))
        np.testing.assert_array_equal(
            image[0],
            np.array(
                [[0, 64, 255], [128, 191, 0], [255, 128, 64]],
                dtype=np.uint8,
            ),
        )

    def test_action_metrics_ignore_padding(self):
        ground_truth = np.array([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
        prediction = np.array([[[2.0, 0.0], [2.0, 6.0], [-100.0, -100.0]]])
        metrics = action_error_metrics(
            ground_truth,
            prediction,
            valid_steps=np.array([[True, True, False]]),
        )
        self.assertEqual(metrics["valid_values"], 4)
        self.assertAlmostEqual(metrics["mae"], 1.5)
        self.assertAlmostEqual(metrics["mse"], 2.5)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(2.5))

    def test_action_metrics_reject_bad_shapes(self):
        with self.assertRaisesRegex(ValueError, "same shape"):
            action_error_metrics(np.zeros((1, 2, 3)), np.zeros((1, 2, 4)))
        with self.assertRaisesRegex(ValueError, "valid_steps"):
            action_error_metrics(
                np.zeros((1, 2, 3)),
                np.zeros((1, 2, 3)),
                valid_steps=np.ones((1, 3), dtype=bool),
            )

    def test_overfit_summary_requires_material_loss_drop(self):
        passed = summarize_overfit(
            [(step, value) for step, value in enumerate([1.0] * 20 + [0.25] * 20, 1)]
        )
        self.assertEqual(passed["status"], "passed")
        self.assertEqual(passed["steps"], 40)
        self.assertAlmostEqual(passed["last_to_first_median_ratio"], 0.25)

        failed = summarize_overfit(
            [(step, value) for step, value in enumerate([1.0] * 20 + [0.8] * 20, 1)]
        )
        self.assertEqual(failed["status"], "failed")

    def test_episode_sources_must_be_disjoint(self):
        assert_disjoint_episode_sources(["seed:100/reach:0"], ["seed:900/reach:0"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            assert_disjoint_episode_sources(
                ["seed:100/reach:0", "seed:100/push:0"],
                ["seed:100/reach:0"],
            )

    def test_tree_hash_covers_relative_paths_and_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "a").mkdir()
            (root / "a" / "value.txt").write_text("one")
            first = tree_sha256(root)
            self.assertEqual(first, tree_sha256(root))
            (root / "a" / "value.txt").write_text("two")
            self.assertNotEqual(first, tree_sha256(root))

    def test_eval_paths_are_frozen_before_runtime_chdir(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = root / "runtime"
            runtime.mkdir()
            names = (
                "lingbot_path",
                "checkpoint",
                "qwen_path",
                "norm_stats",
                "robot_config",
                "dataset",
                "output",
            )
            with chdir(root):
                resolved = resolve_eval_paths(
                    SimpleNamespace(**{name: Path(name) for name in names})
                )
                with chdir(runtime):
                    self.assertEqual(resolved["checkpoint"], root / "checkpoint")

    def test_native_server_enters_runtime_containing_robot_config(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = Path(temp)
            robot_config = runtime / "configs/robot_configs/berkeley_humanoid_lite.yaml"
            robot_config.parent.mkdir(parents=True)
            robot_config.write_text("states: []\n")
            previous = Path.cwd()
            try:
                enter_native_runtime(runtime)
                self.assertEqual(Path.cwd(), runtime)
            finally:
                os.chdir(previous)

    def test_runtime_versions_are_plain_yaml_scalars(self):
        import yaml

        versions = runtime_versions()
        self.assertTrue(all(value is None or type(value) is str for value in versions.values()))
        self.assertIn("pytorch:", yaml.safe_dump(versions))

    def test_msgpack_round_trip_preserves_numpy_observation(self):
        observation = {
            "observation.state": np.arange(10, dtype=np.float32),
            "observation.images.camera_top": np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
            "task": "Move the left hand to the red target.",
        }
        unpacked = msgpack_unpackb(msgpack_packb(observation))
        np.testing.assert_array_equal(unpacked["observation.state"], observation["observation.state"])
        np.testing.assert_array_equal(
            unpacked["observation.images.camera_top"],
            observation["observation.images.camera_top"],
        )
        self.assertTrue(unpacked["observation.state"].flags.writeable)
        self.assertTrue(unpacked["observation.images.camera_top"].flags.writeable)
        self.assertEqual(unpacked["task"], observation["task"])

    def test_single_camera_payload_has_no_wrist_inputs(self):
        observation = build_vla_observation(
            state=np.zeros(10, dtype=np.float32),
            camera_top=np.zeros((224, 224, 3), dtype=np.uint8),
            task="Move the left hand to the red target.",
            inference_seed=7,
        )
        self.assertEqual(
            set(observation),
            {
                "observation.state",
                "observation.images.camera_top",
                "task",
                "_inference_seed",
            },
        )

    def test_depth_shadow_telemetry_stays_out_of_model_payload(self):
        depth = np.full((224, 224), 1.25, dtype=np.float32)
        depth[0, 0] = np.inf
        metrics = depth_shadow_telemetry(depth, task="push")
        self.assertEqual(metrics["shape"], [224, 224])
        self.assertGreater(metrics["valid_fraction"], 0.99)
        self.assertEqual(metrics["workspace_valid_fraction"], 1.0)
        self.assertAlmostEqual(metrics["p50_m"], 1.25)
        self.assertFalse(metrics["depth_shadow_would_hold"])
        self.assertEqual(metrics["depth_shadow_reasons"], [])

    def test_seeded_policy_repeats_real_torch_sampling_without_forwarding_seed(self):
        import torch

        class RandomPolicy:
            def infer(self, observation):
                self.observation = observation
                return {"value": torch.rand(4).numpy()}

        delegate = RandomPolicy()
        policy = SeededPolicy(delegate)
        first = policy.infer({"_inference_seed": 1234, "state": "real"})
        second = policy.infer({"_inference_seed": 1234, "state": "real"})
        np.testing.assert_array_equal(first["value"], second["value"])
        self.assertEqual(delegate.observation, {"state": "real"})

    def test_seeded_policy_copies_read_only_wire_arrays_before_native_inference(self):
        class InspectPolicy:
            def infer(self, observation):
                self.observation = observation
                return {"action": np.zeros((50, 10), dtype=np.float32)}

        wire_image = np.zeros((2, 3, 3), dtype=np.uint8)
        wire_image.flags.writeable = False
        delegate = InspectPolicy()
        SeededPolicy(delegate).infer({"observation.images.camera_top": wire_image})
        native_image = delegate.observation["observation.images.camera_top"]
        self.assertTrue(native_image.flags.writeable)
        self.assertIsNot(native_image, wire_image)

    def test_action_chunk_requires_exact_model_shape_and_finite_values(self):
        wire_chunk = msgpack_unpackb(
            msgpack_packb({"action": np.zeros((50, 10), dtype=np.float32)})
        )["action"]
        chunk = validate_action_chunk(
            wire_chunk,
            model_chunk_size=50,
            execution_horizon=5,
        )
        self.assertEqual(chunk.shape, (50, 10))
        self.assertTrue(chunk.flags.writeable)
        with self.assertRaisesRegex(ValueError, "expected action chunk"):
            validate_action_chunk(
                np.zeros((5, 10), dtype=np.float32),
                model_chunk_size=50,
                execution_horizon=5,
            )
        invalid = np.zeros((50, 10), dtype=np.float32)
        invalid[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_action_chunk(invalid, model_chunk_size=50, execution_horizon=5)
        with self.assertRaisesRegex(ValueError, "execution_horizon"):
            validate_action_chunk(chunk, model_chunk_size=50, execution_horizon=51)

    def test_oracle_terminal_correction_is_reach_only_and_diagnostic(self):
        self.assertTrue(
            use_oracle_terminal_correction(task="reach", distance=0.079, threshold=0.08)
        )
        self.assertFalse(
            use_oracle_terminal_correction(task="reach", distance=0.081, threshold=0.08)
        )
        self.assertFalse(
            use_oracle_terminal_correction(task="reach", distance=0.01, threshold=0.0)
        )
        with self.assertRaisesRegex(ValueError, "only valid for Reach"):
            use_oracle_terminal_correction(task="push", distance=0.01, threshold=0.08)

    def test_closed_loop_summary_enforces_reach_and_push_gates(self):
        passed = summarize_closed_loop(
            [
                {"task": "reach", "episodes": 10, "successes": 8},
                {"task": "push", "episodes": 10, "successes": 6},
            ]
        )
        self.assertEqual(passed["status"], "passed")
        self.assertEqual(passed["task_metrics"]["reach"]["success_rate"], 0.8)
        self.assertEqual(passed["task_metrics"]["push"]["success_rate"], 0.6)

        failed = summarize_closed_loop(
            [
                {"task": "reach", "episodes": 10, "successes": 8},
                {"task": "push", "episodes": 10, "successes": 5},
            ]
        )
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["failed_tasks"], ["push"])

    def test_numeric_summary_reports_latency_distribution(self):
        self.assertEqual(
            numeric_summary([1.0, 2.0, 3.0, 4.0]),
            {"count": 4, "mean": 2.5, "median": 2.5, "p95": 3.85, "max": 4.0},
        )
        self.assertEqual(
            numeric_summary([]),
            {"count": 0, "mean": None, "median": None, "p95": None, "max": None},
        )

    def test_episode_video_paths_keep_success_and_failure_outputs_separate(self):
        success_path, failure_path = episode_video_paths(
            success=True,
            success_video_dir=Path("success"),
            failure_video_dir=Path("failure"),
            task="push",
            episode_index=5,
            seed=1050005,
            outcome="success",
        )
        self.assertEqual(
            success_path,
            Path("success/push/episode_005_seed_1050005_success.mp4"),
        )
        self.assertIsNone(failure_path)

        success_path, failure_path = episode_video_paths(
            success=False,
            success_video_dir=Path("success"),
            failure_video_dir=Path("failure"),
            task="reach",
            episode_index=1,
            seed=50001,
            outcome="time_out",
        )
        self.assertIsNone(success_path)
        self.assertEqual(
            failure_path,
            Path("failure/reach/episode_001_seed_50001_time_out.mp4"),
        )

        success_path, failure_path = episode_video_paths(
            success=True,
            success_video_dir=None,
            failure_video_dir=Path("failure"),
            task="reach",
            episode_index=0,
            seed=50000,
            outcome="success",
        )
        self.assertIsNone(success_path)
        self.assertIsNone(failure_path)

    def test_aggregate_report_lists_success_and_failure_videos(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reports = {}
            for task, successes in (("reach", 1), ("push", 0)):
                path = root / f"{task}.json"
                path.write_text(
                    json.dumps(
                        {
                            "task": task,
                            "episodes": 1,
                            "successes": successes,
                            "action_clip": {},
                            "latency_ms": {},
                            "depth_shadow": {"frames": 1},
                            "episode_results": [
                                {
                                    "success_video": f"success/{task}.mp4" if successes else None,
                                    "failure_video": None if successes else f"failure/{task}.mp4",
                                }
                            ],
                        }
                    )
                )
                reports[task] = path
            output = root / "summary.json"
            summary = write_closed_loop_report(
                SimpleNamespace(
                    reach=reports["reach"],
                    push=reports["push"],
                    checkpoint=root / "checkpoint",
                    output=output,
                )
            )
            self.assertEqual(summary["success_videos"], ["success/reach.mp4"])
            self.assertEqual(summary["failure_videos"], ["failure/push.mp4"])
            self.assertEqual(summary["depth_shadow"], {"reach": {"frames": 1}, "push": {"frames": 1}})


if __name__ == "__main__":
    unittest.main()
