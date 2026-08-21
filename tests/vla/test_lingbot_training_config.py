"""Contract for the first real 4xRTX4090 LingBot-v2 run."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from scripts.vla import check_lingbot_training


CONFIG_PATH = Path("configs/vla/berkeley_humanoid_lite_lingbot_v2_4x4090.yaml")
LAUNCHER_PATH = Path("scripts/vla/train_lingbot_v2_4x4090.sh")
ROBOT_CONFIG_PATH = Path("configs/vla/robot_configs/berkeley_humanoid_lite.yaml")


class LingBotTrainingConfigTest(unittest.TestCase):
    def test_memory_safe_four_gpu_contract(self) -> None:
        config = yaml.safe_load(CONFIG_PATH.read_text())
        model = config["model"]
        data = config["data"]
        train = config["train"]

        self.assertEqual(model["config_key"], "LingbotVLAV2Config")
        self.assertEqual(data["data_name"], "berkeley_humanoid_lite")
        self.assertEqual(data["joints"], [{"arm.position": 14}])
        self.assertEqual(data["cameras"], ["camera_top"])
        self.assertEqual(data["img_size"], 224)
        self.assertFalse(data["use_future_image"])
        self.assertEqual(data["sampling_strategy"], "task_episode_balanced")
        self.assertEqual(train["data_parallel_mode"], "fsdp2")
        self.assertNotIn("data_parallel_size", train)
        self.assertTrue(train["enable_full_shard"])
        self.assertTrue(train["module_fsdp_enable"])
        self.assertTrue(train["vlm_fsdp"])
        self.assertTrue(train["enable_gradient_checkpointing"])
        self.assertTrue(train["train_expert_only"])
        self.assertTrue(train["freeze_vision_encoder"])
        self.assertFalse(train["precompute_grid_thw"])
        self.assertEqual(train["attention_implementation"], "eager")
        self.assertTrue(train["enable_mixed_precision"])
        self.assertFalse(train["enable_fp32"])
        self.assertEqual(train["init_device"], "meta")
        self.assertEqual(train["micro_batch_size"], 1)
        self.assertEqual(train["global_batch_size"], 4)
        self.assertEqual(train["gradient_accumulation_steps"], 1)
        self.assertEqual(train["optimizer"], "adamw")
        self.assertFalse(train["use_compile"])
        self.assertEqual(train["align_params"], {})

    def test_launcher_uses_a_writable_huggingface_cache(self) -> None:
        launcher = LAUNCHER_PATH.read_text()
        self.assertIn('export HF_HOME="${VLA_OUTPUT_DIR}/.cache/huggingface"', launcher)

    def test_launcher_exposes_cuda_driver_link_stub_for_triton(self) -> None:
        launcher = LAUNCHER_PATH.read_text()
        self.assertIn("CUDA_DRIVER_STUB_DIR", launcher)
        self.assertIn('export LIBRARY_PATH="${CUDA_DRIVER_STUB_DIR}:${LIBRARY_PATH:-}"', launcher)

    def test_runtime_robot_config_uses_the_real_absolute_norm_stats_path(self) -> None:
        self.assertTrue(
            hasattr(check_lingbot_training, "materialize_robot_config"),
            "runtime robot config materialization is missing",
        )
        norm_stats = Path("assets/norm_stats/berkeley_humanoid_lite.json").resolve()
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "berkeley_humanoid_lite.yaml"
            check_lingbot_training.materialize_robot_config(
                ROBOT_CONFIG_PATH,
                norm_stats,
                destination,
            )
            runtime_config = yaml.safe_load(destination.read_text())

        self.assertEqual(runtime_config["norm_stats"], str(norm_stats))
        self.assertEqual(
            yaml.safe_load(ROBOT_CONFIG_PATH.read_text())["norm_stats"],
            "assets/norm_stats/berkeley_humanoid_lite.json",
        )

    def test_launcher_propagates_upstream_torchrun_failure(self) -> None:
        launcher = LAUNCHER_PATH.read_text()
        self.assertIn('source "${LINGBOT_VLA_V2_PATH}/train.sh"', launcher)
        self.assertNotIn('bash "${LINGBOT_VLA_V2_PATH}/train.sh"', launcher)

    def test_launcher_explicitly_selects_all_four_gpus(self) -> None:
        launcher = LAUNCHER_PATH.read_text()
        self.assertIn("export CUDA_VISIBLE_DEVICES=0,1,2,3", launcher)

    def test_launcher_supports_step_overrides_and_resume(self) -> None:
        launcher = LAUNCHER_PATH.read_text()
        self.assertIn('VLA_MAX_STEPS="${VLA_MAX_STEPS:-20}"', launcher)
        self.assertIn('VLA_SAVE_STEPS="${VLA_SAVE_STEPS:-${VLA_MAX_STEPS}}"', launcher)
        self.assertIn('VLA_RESUME="${VLA_RESUME:-0}"', launcher)
        self.assertIn('--train.max_steps "${VLA_MAX_STEPS}"', launcher)
        self.assertIn('--train.save_steps "${VLA_SAVE_STEPS}"', launcher)
        self.assertIn("--resume", launcher)
        self.assertIn("log_before_resume.txt", launcher)

    def test_launcher_supports_controlled_sampler_ablation(self) -> None:
        launcher = LAUNCHER_PATH.read_text()
        self.assertIn(
            'VLA_SAMPLING_STRATEGY="${VLA_SAMPLING_STRATEGY:-task_episode_balanced}"',
            launcher,
        )
        self.assertIn('--data.sampling_strategy "${VLA_SAMPLING_STRATEGY}"', launcher)

    def test_formal_dataset_size_and_norm_stats_are_runtime_inputs(self) -> None:
        launcher = LAUNCHER_PATH.read_text()
        self.assertIn('VLA_EXPECTED_EPISODES="${VLA_EXPECTED_EPISODES:-32}"', launcher)
        self.assertIn('VLA_NORM_STATS_PATH:-', launcher)
        self.assertIn('--expected-episodes "${VLA_EXPECTED_EPISODES}"', launcher)
        self.assertIn('PREFLIGHT_REPORT="${VLA_OUTPUT_DIR}/preflight_report.json"', launcher)
        self.assertIn(
            'PREFLIGHT_REPORT="${VLA_OUTPUT_DIR}/preflight_resume_to_${VLA_MAX_STEPS}.json"',
            launcher,
        )
        self.assertIn('--report "${PREFLIGHT_REPORT}"', launcher)
        self.assertIn('--norm-stats "${NORM_STATS_PATH}"', launcher)

        check_lingbot_training.validate_dataset_manifest(
            {
                "episodes": 128,
                "frames": 4000,
                "fps": 20,
                "features": {
                    "observation.images.camera_top": {"dtype": "video"},
                },
                "depth_sidecar": {
                    "directory": "camera_chest_depth",
                    "encoding": "uint16_png_mm",
                    "scale_m": 0.001,
                },
            },
            expected_episodes=128,
        )
        with self.assertRaisesRegex(ValueError, "expected 128 episodes"):
            check_lingbot_training.validate_dataset_manifest(
                {
                    "episodes": 32,
                    "frames": 928,
                    "fps": 20,
                    "features": {
                        "observation.images.camera_top": {"dtype": "video"},
                    },
                    "depth_sidecar": {
                        "directory": "camera_chest_depth",
                        "encoding": "uint16_png_mm",
                        "scale_m": 0.001,
                    },
                },
                expected_episodes=128,
            )

    def test_preflight_rejects_legacy_multi_camera_dataset(self) -> None:
        manifest = {
            "episodes": 32,
            "frames": 1000,
            "fps": 20,
            "features": {
                "observation.images.camera_top": {"dtype": "video"},
                "observation.images.camera_wrist_left": {"dtype": "video"},
            },
            "depth_sidecar": {
                "directory": "camera_chest_depth",
                "encoding": "uint16_png_mm",
                "scale_m": 0.001,
            },
        }
        with self.assertRaisesRegex(ValueError, "one camera_top"):
            check_lingbot_training.validate_dataset_manifest(manifest, expected_episodes=32)


if __name__ == "__main__":
    unittest.main()
