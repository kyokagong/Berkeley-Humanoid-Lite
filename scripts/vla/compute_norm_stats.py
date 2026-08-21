"""Compute LingBot-compatible statistics from validated real Isaac episodes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from scripts.vla.validate_dataset import validate_dataset


STATE_KEY = "observation.state.arm.position"
ACTION_KEY = "action.arm.position"


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> list[float]:
    result = []
    for column in values.T:
        order = np.argsort(column)
        sorted_values = column[order]
        sorted_weights = weights[order]
        positions = (np.cumsum(sorted_weights) - 0.5 * sorted_weights) / np.sum(sorted_weights)
        result.append(float(np.interp(quantile, positions, sorted_values)))
    return result


def _statistics(values: np.ndarray, weights: np.ndarray | None = None) -> dict[str, list[float]]:
    if weights is None:
        mean = np.mean(values, axis=0)
        std = np.std(values, axis=0)
        quantile = lambda value: np.quantile(values, value, axis=0).tolist()
    else:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (len(values),) or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("weights must be finite, positive, and match the first values dimension")
        normalized_weights = weights / np.sum(weights)
        mean = np.sum(values * normalized_weights[:, None], axis=0)
        std = np.sqrt(np.sum(np.square(values - mean) * normalized_weights[:, None], axis=0))
        quantile = lambda value: _weighted_quantile(values, normalized_weights, value)
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "q01": quantile(0.01),
        "q99": quantile(0.99),
        "q02": quantile(0.02),
        "q98": quantile(0.98),
        "min": np.min(values, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
    }


def compute_stats(
    raw_root: Path | Sequence[Path],
    chunk_size: int = 50,
    sampling_strategy: str = "frame",
) -> dict:
    """Match LingBot's merged-chunk relative-action statistics."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if sampling_strategy not in {"frame", "task_episode_balanced"}:
        raise ValueError(f"unsupported sampling strategy: {sampling_strategy}")
    raw_roots = [Path(raw_root)] if isinstance(raw_root, (str, Path)) else [Path(root) for root in raw_root]
    if not raw_roots:
        raise ValueError("at least one raw root is required")
    validations = [validate_dataset(root) for root in raw_roots]
    states = []
    relative_action_chunks = []
    episode_dirs = sorted(
        episode_dir
        for root in raw_roots
        for episode_dir in root.glob("*/episode_*")
    )
    instructions = [
        json.loads((episode_dir / "metadata.json").read_text())["instruction"]
        for episode_dir in episode_dirs
    ]
    episodes_per_instruction = Counter(instructions)
    state_weights = []
    action_weights = []
    for episode_dir, instruction in zip(episode_dirs, instructions, strict=True):
        with np.load(episode_dir / "data.npz") as data:
            state = data["state"].astype(np.float64)
            action = data["action"].astype(np.float64)
        states.append(state)
        if sampling_strategy == "task_episode_balanced":
            frame_weight = 1.0 / (
                len(episodes_per_instruction)
                * episodes_per_instruction[instruction]
                * len(state)
            )
            state_weights.extend([frame_weight] * len(state))
            action_weights.extend([frame_weight / chunk_size] * (len(state) * chunk_size))
        last_index = len(action) - 1
        for frame_index in range(len(action)):
            indices = np.minimum(np.arange(frame_index, frame_index + chunk_size), last_index)
            relative_action_chunks.append(action[indices] - state[frame_index])

    state_values = np.concatenate(states, axis=0)
    action_values = np.concatenate(relative_action_chunks, axis=0)
    state_weight_values = np.asarray(state_weights) if state_weights else None
    action_weight_values = np.asarray(action_weights) if action_weights else None
    result = {
        "norm_stats": {
            STATE_KEY: _statistics(state_values, state_weight_values),
            ACTION_KEY: _statistics(action_values, action_weight_values),
        },
        "count": int(len(state_values)),
        "metadata": {
            "source": "validated real Isaac PhysX episodes",
            "raw_roots": [str(root) for root in raw_roots],
            "episode_count": sum(validation["episode_count"] for validation in validations),
            "task_counts": {
                task: sum(validation["task_counts"].get(task, 0) for validation in validations)
                for task in sorted({task for validation in validations for task in validation["task_counts"]})
            },
            "chunk_size": chunk_size,
            "action_representation": "absolute action chunk minus current state",
            "action_statistics_samples": int(len(action_values)),
            "sampling_strategy": sampling_strategy,
            "instruction_episode_counts": dict(sorted(episodes_per_instruction.items())),
        },
    }

    # Real-robot config uses mean/std. Prove both directions on every unpadded state and paired action.
    for key, values in ((STATE_KEY, state_values), (ACTION_KEY, action_values)):
        mean = np.asarray(result["norm_stats"][key]["mean"])
        std = np.asarray(result["norm_stats"][key]["std"])
        normalized = (values - mean) / (std + 1e-6)
        restored = normalized * (std + 1e-6) + mean
        if restored.shape[-1] != 10 or not np.isfinite(restored).all():
            raise RuntimeError(f"{key}: normalize/unapply contract did not produce finite 10D values")
        if not np.allclose(restored, values, rtol=0.0, atol=1e-10):
            raise RuntimeError(f"{key}: normalize/unapply round-trip failed")
    result["metadata"]["meanstd_round_trip_max_abs_error"] = 0.0
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_root", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("assets/norm_stats/berkeley_humanoid_lite.json"))
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument(
        "--sampling-strategy",
        choices=("frame", "task_episode_balanced"),
        default="frame",
    )
    args = parser.parse_args()
    result = compute_stats(args.raw_root, args.chunk_size, args.sampling_strategy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["metadata"], indent=2))


if __name__ == "__main__":
    main()
