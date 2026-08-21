"""Per-rank CUDA memory and optimizer-state evidence for real LingBot training."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch


class LingBotMemoryRecorder:
    def __init__(self, output_dir: Path, rank: int, local_rank: int):
        self.output_dir = output_dir
        self.rank = rank
        self.local_rank = local_rank
        self.stages: list[dict] = []
        self.parameter_names: dict[int, str] = {}
        self.frozen_parameter_ids: set[int] = set()
        self.optimizer_evidence = {
            "parameter_count": 0,
            "state_parameter_count": 0,
            "frozen_parameter_state_count": 0,
        }

    @property
    def rank_path(self) -> Path:
        return self.output_dir / f"memory_rank{self.rank}.json"

    def track_model(self, model: torch.nn.Module) -> None:
        self.parameter_names = {id(parameter): name for name, parameter in model.named_parameters()}
        self.frozen_parameter_ids = {
            id(parameter) for parameter in model.parameters() if not parameter.requires_grad
        }

    def record(self, stage: str) -> None:
        self.stages.append(
            {
                "stage": stage,
                "allocated_bytes": torch.cuda.memory_allocated(self.local_rank),
                "reserved_bytes": torch.cuda.memory_reserved(self.local_rank),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.local_rank),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.local_rank),
            }
        )
        self.write()

    def validate_optimizer(self, optimizer: torch.optim.Optimizer) -> None:
        parameter_ids = {
            id(parameter) for group in optimizer.param_groups for parameter in group["params"]
        }
        frozen = parameter_ids & self.frozen_parameter_ids
        if frozen:
            names = sorted(self.parameter_names.get(identifier, "<unknown>") for identifier in frozen)
            raise RuntimeError(f"optimizer contains frozen parameters: {names[:10]}")
        frozen_state = {id(parameter) for parameter in optimizer.state} & self.frozen_parameter_ids
        self.optimizer_evidence = {
            "parameter_count": len(parameter_ids),
            "state_parameter_count": len(optimizer.state),
            "frozen_parameter_state_count": len(frozen_state),
        }
        if frozen_state:
            raise RuntimeError("optimizer allocated state for frozen parameters")
        self.write()

    def write(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "rank": self.rank,
            "local_rank": self.local_rank,
            "stages": self.stages,
            "optimizer": self.optimizer_evidence,
        }
        temporary = self.rank_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(self.rank_path)


def aggregate_rank_reports(output_dir: Path, world_size: int, limit_bytes: int) -> dict:
    ranks = []
    for rank in range(world_size):
        path = output_dir / f"memory_rank{rank}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing rank memory report: {path}")
        ranks.append(json.loads(path.read_text()))
    max_peak = max(
        stage["peak_reserved_bytes"] for report in ranks for stage in report["stages"]
    )
    frozen_states = sum(
        report["optimizer"]["frozen_parameter_state_count"] for report in ranks
    )
    report = {
        "status": "passed" if max_peak <= limit_bytes and frozen_states == 0 else "failed",
        "world_size": world_size,
        "memory_limit_bytes": limit_bytes,
        "max_peak_reserved_bytes": max_peak,
        "frozen_parameter_state_count": frozen_states,
        "ranks": ranks,
    }
    (output_dir / "memory_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def summarize_resume_run(output_dir: Path) -> dict:
    before_log = output_dir / "log_before_resume.txt"
    resume_log = output_dir / "log.txt"
    if not before_log.is_file() or not before_log.read_text():
        raise FileNotFoundError(f"missing pre-resume training log: {before_log}")
    text = resume_log.read_text()
    if "Traceback" in text or "OutOfMemory" in text:
        raise RuntimeError("resume log contains a training failure")

    loaded = re.search(
        r"Load distributed checkpoint from ([^\n]+/global_step_(\d+)) successfully!",
        text,
    )
    saved = re.search(
        r"Distributed checkpoint saved at ([^\n]+/global_step_(\d+)) successfully!",
        text,
    )
    if not loaded or not saved:
        raise RuntimeError("resume log does not prove checkpoint load and save")
    start_step = int(loaded.group(2))
    end_step = int(saved.group(2))
    continued_steps = sorted(
        {int(step) for step in re.findall(r"\bStep (\d+)/\d+,", text) if int(step) > start_step}
    )
    expected_steps = list(range(start_step + 1, end_step + 1))
    if continued_steps != expected_steps or len(continued_steps) < 5:
        raise RuntimeError(
            f"resume must execute at least five consecutive steps: got {continued_steps}"
        )

    for checkpoint in (Path(loaded.group(1)), Path(saved.group(1))):
        for relative in ("model/.metadata", "optimizer/.metadata"):
            if not (checkpoint / relative).is_file():
                raise FileNotFoundError(f"incomplete distributed checkpoint: {checkpoint}")

    before_memory = json.loads((output_dir / "memory_report_before_resume.json").read_text())
    resume_memory = json.loads((output_dir / "memory_report.json").read_text())
    for memory in (before_memory, resume_memory):
        if memory["status"] != "passed" or memory["frozen_parameter_state_count"] != 0:
            raise RuntimeError("memory or frozen-optimizer-state gate failed")

    report = {
        "status": "passed",
        "loaded_checkpoint": loaded.group(1),
        "saved_checkpoint": saved.group(1),
        "start_step": start_step,
        "end_step": end_step,
        "continued_steps": continued_steps,
        "initial_max_peak_reserved_bytes": before_memory["max_peak_reserved_bytes"],
        "resume_max_peak_reserved_bytes": resume_memory["max_peak_reserved_bytes"],
        "frozen_parameter_state_count": 0,
    }
    (output_dir / "resume_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-run", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize_resume_run(args.resume_run), indent=2))


if __name__ == "__main__":
    _main()
