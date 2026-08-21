"""Unit contracts for the LingBot real-training preflight."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.vla import check_lingbot_training
from scripts.vla.check_lingbot_training import REQUIRED_PACKAGE_VERSIONS, validate_package_versions


class LingBotPreflightTest(unittest.TestCase):
    def test_exact_training_stack_is_accepted(self) -> None:
        validate_package_versions(dict(REQUIRED_PACKAGE_VERSIONS))

    def test_dependency_drift_is_rejected_with_the_package_name(self) -> None:
        versions = dict(REQUIRED_PACKAGE_VERSIONS)
        versions["numpy"] = "2.2.6"
        with self.assertRaisesRegex(RuntimeError, "numpy"):
            validate_package_versions(versions)

    def test_resume_requires_a_complete_distributed_checkpoint(self) -> None:
        self.assertTrue(
            hasattr(check_lingbot_training, "validate_output_directory"),
            "resume-aware output validation is missing",
        )
        with TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "log.txt").write_text("prior run")
            with self.assertRaisesRegex(FileNotFoundError, "distributed checkpoint"):
                check_lingbot_training.validate_output_directory(output, resume=True)

            checkpoint = output / "checkpoints/global_step_100"
            (checkpoint / "model").mkdir(parents=True)
            (checkpoint / "optimizer").mkdir()
            (checkpoint / "model/.metadata").touch()
            (checkpoint / "optimizer/.metadata").touch()
            latest = check_lingbot_training.validate_output_directory(output, resume=True)

        self.assertEqual(latest.name, "global_step_100")

    def test_fresh_run_still_rejects_nonempty_output(self) -> None:
        self.assertTrue(
            hasattr(check_lingbot_training, "validate_output_directory"),
            "output validation helper is missing",
        )
        with TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "existing").touch()
            with self.assertRaisesRegex(FileExistsError, "non-empty"):
                check_lingbot_training.validate_output_directory(output, resume=False)


if __name__ == "__main__":
    unittest.main()
