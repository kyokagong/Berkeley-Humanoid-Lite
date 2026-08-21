"""Contracts for four-rank LingBot memory and optimizer-state evidence."""

import tempfile
import unittest
from pathlib import Path

import torch

from scripts.vla import lingbot_memory
from scripts.vla.lingbot_memory import LingBotMemoryRecorder, aggregate_rank_reports


class LingBotMemoryReportTest(unittest.TestCase):
    def test_optimizer_rejects_frozen_parameters(self) -> None:
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
        model[0].requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters())
        recorder = LingBotMemoryRecorder(Path("/tmp/not-written"), rank=0, local_rank=0)
        recorder.track_model(model)
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            recorder.validate_optimizer(optimizer)

    def test_aggregate_enforces_rank_count_and_memory_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rank in range(4):
                (root / f"memory_rank{rank}.json").write_text(
                    '{"rank": %d, "stages": [{"stage": "after_backward", '
                    '"peak_reserved_bytes": 1000}], "optimizer": '
                    '{"frozen_parameter_state_count": 0}}' % rank
                )
            report = aggregate_rank_reports(root, world_size=4, limit_bytes=2000)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["max_peak_reserved_bytes"], 1000)

    def test_aggregate_rejects_memory_over_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "memory_rank0.json").write_text(
                '{"rank": 0, "stages": [{"stage": "after_backward", '
                '"peak_reserved_bytes": 2001}], "optimizer": '
                '{"frozen_parameter_state_count": 0}}'
            )
            report = aggregate_rank_reports(root, world_size=1, limit_bytes=2000)
            self.assertEqual(report["status"], "failed")

    def test_resume_summary_requires_real_checkpoint_and_five_new_steps(self) -> None:
        self.assertTrue(
            hasattr(lingbot_memory, "summarize_resume_run"),
            "resume report summarizer is missing",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "log_before_resume.txt").write_text("Step 100/100\n")
            (root / "log.txt").write_text(
                "Load distributed checkpoint from "
                f"{root}/checkpoints/global_step_100 successfully!\n"
                + "".join(f"Step {step}/232, Loss 0.1\n" for step in range(101, 106))
                + "Distributed checkpoint saved at "
                f"{root}/checkpoints/global_step_105 successfully!\n"
            )
            for name, peak in (
                ("memory_report_before_resume.json", 1000),
                ("memory_report.json", 1100),
            ):
                (root / name).write_text(
                    '{"status": "passed", "max_peak_reserved_bytes": %d, '
                    '"frozen_parameter_state_count": 0}' % peak
                )
            for step in (100, 105):
                checkpoint = root / f"checkpoints/global_step_{step}"
                (checkpoint / "model").mkdir(parents=True)
                (checkpoint / "optimizer").mkdir()
                (checkpoint / "model/.metadata").touch()
                (checkpoint / "optimizer/.metadata").touch()

            report = lingbot_memory.summarize_resume_run(root)

        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["start_step"], 100)
        self.assertEqual(report["end_step"], 105)
        self.assertEqual(report["continued_steps"], [101, 102, 103, 104, 105])
        self.assertEqual(report["resume_max_peak_reserved_bytes"], 1100)


if __name__ == "__main__":
    unittest.main()
