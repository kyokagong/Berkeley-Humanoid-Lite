#!/usr/bin/env python3
"""Evaluate base and trained RLInf OpenPI actors on fixed real LeRobot windows."""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
from pathlib import Path

import numpy as np


def select_window_indices(*, dataset_size: int, samples: int, seed: int) -> np.ndarray:
    if dataset_size <= 0 or samples <= 0:
        raise ValueError("dataset_size and samples must be positive")
    if samples > dataset_size:
        raise ValueError(f"samples={samples} exceeds dataset_size={dataset_size}")
    return np.random.default_rng(seed).choice(dataset_size, size=samples, replace=False)


def compute_masked_action_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    valid_action_mask: np.ndarray,
) -> dict:
    prediction = np.asarray(prediction, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    valid = np.asarray(valid_action_mask, dtype=bool)
    if prediction.shape != target.shape or prediction.shape != valid.shape:
        raise ValueError(
            f"prediction, target, and mask shapes differ: {prediction.shape}, "
            f"{target.shape}, {valid.shape}"
        )
    if prediction.ndim != 3 or prediction.shape[-1] != 10:
        raise ValueError(f"expected [B,H,10] actions, got {prediction.shape}")
    if not valid.any():
        raise ValueError("valid_action_mask contains no valid elements")
    non_finite = valid & ~np.isfinite(prediction)
    safe_prediction = np.where(np.isfinite(prediction), prediction, target)
    error = np.abs(safe_prediction - target)

    def masked_mean(values, mask) -> float:
        count = int(mask.sum())
        if count == 0:
            raise ValueError("metric mask contains no valid elements")
        return float(values[mask].sum(dtype=np.float64) / count)

    first_action_mask = valid[:, :1]
    first_five_mask = valid[:, : min(5, valid.shape[1])]
    per_joint = [masked_mean(error[..., joint], valid[..., joint]) for joint in range(10)]
    return {
        "first_action_mae_rad": masked_mean(error[:, :1], first_action_mask),
        "first_5_step_mae_rad": masked_mean(
            error[:, : first_five_mask.shape[1]], first_five_mask
        ),
        "per_joint_mae_rad": per_joint,
        "pad_fraction": float(1.0 - valid.sum() / valid.size),
        "non_finite_count": int(non_finite.sum()),
        "valid_action_elements": int(valid.sum()),
    }


def evaluate_s0_numeric_gate(training: dict, trained: dict) -> dict:
    checks = {
        "loss_reduction": {
            "value": float(training["loss_reduction_fraction"]),
            "threshold": 0.9,
            "passed": float(training["loss_reduction_fraction"]) >= 0.9,
        },
        "first_action_mae_rad": {
            "value": float(trained["first_action_mae_rad"]),
            "threshold": 0.02,
            "passed": float(trained["first_action_mae_rad"]) <= 0.02,
        },
        "first_5_step_mae_rad": {
            "value": float(trained["first_5_step_mae_rad"]),
            "threshold": 0.03,
            "passed": float(trained["first_5_step_mae_rad"]) <= 0.03,
        },
        "non_finite": {
            "value": int(
                training["loss_non_finite_count"]
                + training["grad_non_finite_count"]
                + trained["non_finite_count"]
            ),
            "threshold": 0,
            "passed": (
                training["loss_non_finite_count"]
                + training["grad_non_finite_count"]
                + trained["non_finite_count"]
            )
            == 0,
        },
    }
    return {
        "passed": all(check["passed"] for check in checks.values()),
        "checks": checks,
    }


def _read_training_metrics(tensorboard_dir: Path) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(tensorboard_dir))
    accumulator.Reload()
    loss_events = accumulator.Scalars("train/loss")
    grad_events = accumulator.Scalars("train/grad_norm")
    if len(loss_events) < 20 or len(grad_events) != len(loss_events):
        raise ValueError(
            f"incomplete TensorBoard scalars: loss={len(loss_events)}, grad={len(grad_events)}"
        )
    losses = [event.value for event in loss_events]
    grads = [event.value for event in grad_events]
    first20_median = statistics.median(losses[:20])
    last20_median = statistics.median(losses[-20:])
    return {
        "tensorboard_dir": str(tensorboard_dir),
        "step_count": len(losses),
        "first_step": int(loss_events[0].step),
        "last_step": int(loss_events[-1].step),
        "first20_loss_median": first20_median,
        "last20_loss_median": last20_median,
        "loss_reduction_fraction": 1.0 - last20_median / first20_median,
        "minimum_loss": min(losses),
        "final_loss": losses[-1],
        "loss_non_finite_count": sum(not math.isfinite(value) for value in losses),
        "grad_non_finite_count": sum(not math.isfinite(value) for value in grads),
        "minimum_grad_norm": min(grads),
        "maximum_grad_norm": max(grads),
    }


def _infer_norm_stats(dataset: Path) -> Path:
    candidate = dataset.parent.parent / "assets" / dataset.name / "norm_stats.json"
    if not candidate.is_file():
        raise FileNotFoundError(
            f"normalization stats not found at inferred path {candidate}; pass --norm-stats"
        )
    return candidate


def _load_windows(dataset_path: Path, *, samples: int, seed: int):
    from rlinf.data.lerobot_success_view import LeRobotSuccessfulViewDataset

    dataset = LeRobotSuccessfulViewDataset(
        dataset_path,
        delta_timestamps={"actions": [step / 20 for step in range(10)]},
    )
    indices = select_window_indices(dataset_size=len(dataset), samples=samples, seed=seed)
    rows = [dataset[int(index)] for index in indices]
    images = np.stack([np.asarray(row["image"]) for row in rows])
    states = np.stack([np.asarray(row["state"], dtype=np.float32) for row in rows])
    actions = np.stack([np.asarray(row["actions"], dtype=np.float32) for row in rows])
    padding = np.stack([np.asarray(row["actions_is_pad"], dtype=bool) for row in rows])
    valid = np.broadcast_to((~padding)[..., None], actions.shape).copy()
    tasks = [str(row["task"]) for row in rows]
    return indices, images, states, actions, valid, tasks


def _predict(
    *,
    model_path: Path,
    config_name: str,
    norm_stats: Path,
    images: np.ndarray,
    states: np.ndarray,
    tasks: list[str],
    seed: int,
    batch_size: int,
) -> np.ndarray:
    import torch
    from omegaconf import OmegaConf
    from rlinf.models.embodiment.openpi import get_model

    if not torch.cuda.is_available():
        raise RuntimeError("OpenPI batch evaluation requires CUDA")
    cfg = OmegaConf.create(
        {
            "model_path": str(model_path),
            "openpi": {
                "config_name": config_name,
                "num_images_in_input": 1,
                "action_chunk": 10,
                "action_env_dim": 10,
                "num_steps": 5,
                "train_expert_only": True,
            },
            "openpi_data": {"norm_stats_path": str(norm_stats)},
        }
    )
    model = get_model(cfg, torch_dtype=torch.bfloat16).to("cuda:0").eval()
    predictions = []
    try:
        for start in range(0, len(images), batch_size):
            stop = min(start + batch_size, len(images))
            torch.manual_seed(seed + start)
            env_obs = {
                "main_images": torch.as_tensor(images[start:stop], device="cuda:0"),
                "states": torch.as_tensor(states[start:stop], device="cuda:0"),
                "task_descriptions": tasks[start:stop],
                "wrist_images": None,
                "extra_view_images": None,
            }
            with torch.inference_mode():
                action, _ = model.predict_action_batch(
                    env_obs, mode="eval", compute_values=False
                )
            predictions.append(action.detach().float().cpu().numpy())
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return np.concatenate(predictions, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--trained-actor", type=Path, required=True)
    parser.add_argument("--config-name", default="pi05_berkeley_reach")
    parser.add_argument("--norm-stats", type=Path)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset = args.dataset.expanduser().resolve()
    norm_stats = (
        args.norm_stats.expanduser().resolve()
        if args.norm_stats is not None
        else _infer_norm_stats(dataset)
    )
    for path, label in (
        (dataset / "view_manifest.json", "dataset manifest"),
        (args.base_model.expanduser().resolve() / "model.safetensors", "base model"),
        (norm_stats, "normalization stats"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"missing {label}: {path}")
    trained_actor = args.trained_actor.expanduser().resolve()
    if not trained_actor.is_dir():
        raise FileNotFoundError(f"missing trained actor: {trained_actor}")
    tensorboard_dir = trained_actor.parents[2] / "tensorboard"
    if not tensorboard_dir.is_dir():
        raise FileNotFoundError(f"missing training TensorBoard directory: {tensorboard_dir}")

    indices, images, states, target, valid, tasks = _load_windows(
        dataset, samples=args.samples, seed=args.seed
    )
    evaluations = {}
    for label, model_path in (
        ("base", args.base_model.expanduser().resolve()),
        ("trained", trained_actor),
    ):
        prediction = _predict(
            model_path=model_path,
            config_name=args.config_name,
            norm_stats=norm_stats,
            images=images,
            states=states,
            tasks=tasks,
            seed=args.seed,
            batch_size=args.batch_size,
        )
        evaluations[label] = compute_masked_action_metrics(prediction, target, valid)

    training_metrics = _read_training_metrics(tensorboard_dir)
    s0_gate = evaluate_s0_numeric_gate(training_metrics, evaluations["trained"])
    report = {
        "passed": s0_gate["passed"],
        "dataset": str(dataset),
        "base_model": str(args.base_model.expanduser().resolve()),
        "trained_actor": str(trained_actor),
        "config_name": args.config_name,
        "norm_stats": str(norm_stats),
        "samples": args.samples,
        "seed": args.seed,
        "window_indices": indices.tolist(),
        "training": training_metrics,
        "evaluations": evaluations,
        "joint_0_5_diagnostic": {
            "joint_0_mae_rad": evaluations["trained"]["per_joint_mae_rad"][0],
            "joint_5_mae_rad": evaluations["trained"]["per_joint_mae_rad"][5],
            "absolute_difference_rad": abs(
                evaluations["trained"]["per_joint_mae_rad"][0]
                - evaluations["trained"]["per_joint_mae_rad"][5]
            ),
        },
        "s0_gate": s0_gate,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
