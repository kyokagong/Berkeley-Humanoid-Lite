#!/usr/bin/env python3
"""Evaluate explicit RLInf SFT checkpoints and copy the best immutable actor."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPOSITORY_ROOT / "source" / "berkeley_humanoid_lite"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

METRIC_ALIASES = {
    "first_action_mae": "first_action_mae_rad",
    "first_action_mae_rad": "first_action_mae_rad",
    "first_5_step_mae": "first_5_step_mae_rad",
    "first_5_step_mae_rad": "first_5_step_mae_rad",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_candidate_source(candidate: dict) -> Path:
    actor_dir = Path(candidate["actor_dir"]).expanduser().resolve()
    weight = actor_dir / "model_state_dict" / "full_weights.pt"
    if not weight.is_file():
        raise FileNotFoundError(f"source actor weight is missing: {weight}")
    actual = _sha256(weight)
    if candidate.get("source_weight_sha256") != actual:
        raise ValueError(
            f"source actor weight checksum changed for step {candidate.get('step')}: "
            f"expected {candidate.get('source_weight_sha256')}, got {actual}"
        )
    return weight


def choose_candidate(
    candidates: Iterable[dict],
    *,
    metric_key: str,
    direction: str,
) -> dict:
    if direction not in {"min", "max"}:
        raise ValueError("direction must be min or max")
    eligible = []
    for candidate in candidates:
        metrics = candidate.get("metrics", {})
        metric = metrics.get(metric_key)
        non_finite = int(metrics.get("non_finite_count", 0))
        if non_finite or not isinstance(metric, (int, float)) or not math.isfinite(metric):
            continue
        eligible.append(candidate)
    if not eligible:
        raise ValueError("no finite candidate is eligible for checkpoint selection")
    if direction == "min":
        return min(eligible, key=lambda candidate: (candidate["metrics"][metric_key], int(candidate["step"])))
    return min(eligible, key=lambda candidate: (-candidate["metrics"][metric_key], int(candidate["step"])))


def _resolved_run_config(run: Path) -> dict:
    config_path = run / "tensorboard" / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"resolved training config is missing: {config_path}")
    import yaml

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"resolved training config is invalid: {config_path}")
    return config


def _evaluate_candidate(
    *,
    actor_dir: Path,
    validation_dataset: Path,
    base_model: Path,
    norm_stats: Path,
    config_name: str,
    samples: int,
    output: Path,
) -> dict:
    command = [
        sys.executable,
        str(REPOSITORY_ROOT / "scripts" / "vla" / "evaluate_openpi_batch.py"),
        "--dataset",
        str(validation_dataset),
        "--base-model",
        str(base_model),
        "--trained-actor",
        str(actor_dir),
        "--config-name",
        config_name,
        "--norm-stats",
        str(norm_stats),
        "--samples",
        str(samples),
        "--seed",
        "0",
        "--batch-size",
        "4",
        "--output",
        str(output),
    ]
    subprocess.run(command, cwd=REPOSITORY_ROOT, check=True)
    report = json.loads(output.read_text(encoding="utf-8"))
    trained = dict(report["evaluations"]["trained"])
    training = report["training"]
    trained["non_finite_count"] = int(trained.get("non_finite_count", 0)) + int(
        training.get("loss_non_finite_count", 0)
    ) + int(training.get("grad_non_finite_count", 0))
    return {"metrics": trained, "evaluation_report": str(output), "window_indices": report["window_indices"]}


def select_checkpoints(args: argparse.Namespace) -> dict:
    if args.mode != "sft_open_loop":
        raise ValueError("--mode must be sft_open_loop")
    run = args.run.expanduser().resolve()
    validation_dataset = args.validation_dataset.expanduser().resolve()
    output_actor = args.output_actor.expanduser().resolve()
    report_path = args.report.expanduser().resolve()
    if output_actor.exists():
        raise FileExistsError(f"selected actor output already exists: {output_actor}")
    steps = [int(step) for step in args.steps]
    if not steps or any(step <= 0 for step in steps) or len(steps) != len(set(steps)):
        raise ValueError("--steps must contain unique positive integers")
    metric_key = METRIC_ALIASES.get(args.metric)
    if metric_key is None:
        raise ValueError(f"unsupported metric {args.metric!r}")
    config = _resolved_run_config(run)
    model_cfg = config["actor"]["model"]
    base_model = Path(model_cfg["model_path"]).expanduser().resolve()
    norm_stats = Path(model_cfg["openpi_data"]["norm_stats_path"]).expanduser().resolve()
    config_name = str(model_cfg["openpi"]["config_name"])
    for path, label in (
        (validation_dataset / "view_manifest.json", "validation dataset"),
        (base_model / "model.safetensors", "base model"),
        (norm_stats, "training normalization stats"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} is missing: {path}")

    candidate_report_dir = report_path.parent / f"{report_path.stem}_candidates"
    candidate_report_dir.mkdir(parents=True, exist_ok=True)
    candidates = []
    for step in sorted(steps):
        actor_dir = run / "checkpoints" / f"global_step_{step}" / "actor"
        weight = actor_dir / "model_state_dict" / "full_weights.pt"
        if not weight.is_file():
            raise FileNotFoundError(f"source actor weight is missing: {weight}")
        candidate = {
            "step": step,
            "actor_dir": str(actor_dir),
            "source_weight_sha256": _sha256(weight),
        }
        evaluation_path = candidate_report_dir / f"global_step_{step}.json"
        candidate.update(
            _evaluate_candidate(
                actor_dir=actor_dir,
                validation_dataset=validation_dataset,
                base_model=base_model,
                norm_stats=norm_stats,
                config_name=config_name,
                samples=args.samples,
                output=evaluation_path,
            )
        )
        verify_candidate_source(candidate)
        candidates.append(candidate)

    selected = choose_candidate(candidates, metric_key=metric_key, direction=args.direction)
    verify_candidate_source(selected)
    shutil.copytree(Path(selected["actor_dir"]), output_actor, copy_function=shutil.copy2)

    from berkeley_humanoid_lite.vla.openpi_actor import materialize_actor_sidecars, validate_actor_artifact

    contract_path = args.contract_manifest.expanduser().resolve()
    if not contract_path.is_file():
        raise FileNotFoundError(f"contract manifest is missing: {contract_path}")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    openpi = model_cfg["openpi"]
    openpi_config = {
        "config_name": config_name,
        "action_horizon": 10,
        "execute_steps": 5,
        "denoise_steps": int(openpi.get("num_steps", model_cfg.get("num_steps", 5))),
        "action_env_dim": int(openpi["action_env_dim"]),
        "raw_action_dim": 32,
        "num_images_in_input": int(openpi["num_images_in_input"]),
        "train_expert_only": bool(openpi["train_expert_only"]),
        "discrete_state_input": True,
    }
    artifact = materialize_actor_sidecars(
        output_actor,
        norm_stats_path=norm_stats,
        contract_manifest=contract,
        openpi_config=openpi_config,
    )
    validate_actor_artifact(output_actor)
    selection = {
        "version": "berkeley_rlinf_sft_selection_v1",
        "mode": args.mode,
        "run": str(run),
        "validation_dataset": str(validation_dataset),
        "validation_dataset_manifest_sha256": _sha256(validation_dataset / "view_manifest.json"),
        "samples": args.samples,
        "metric": metric_key,
        "direction": args.direction,
        "tie_break": "earlier_step",
        "candidates": candidates,
        "selected_step": int(selected["step"]),
        "selected_source_actor": selected["actor_dir"],
        "selected_source_weight_sha256": selected["source_weight_sha256"],
        "output_actor": str(output_actor),
        "output_artifact": artifact,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_actor / "selection_manifest.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return selection


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", nargs="+", type=int, required=True)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--metric", default="first_action_mae")
    parser.add_argument("--direction", choices=("min", "max"), default="min")
    parser.add_argument("--output-actor", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--contract-manifest",
        type=Path,
        default=REPOSITORY_ROOT / "configs" / "vla" / "berkeley_fixed_arm_v1_contract.json",
    )
    return parser


def main() -> None:
    report = select_checkpoints(build_parser().parse_args())
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
