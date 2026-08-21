"""Run the native LingBot-v2 FeatureTransform round-trip on a real sample."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lingbot-path", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument(
        "--robot-config",
        type=Path,
        default=Path("configs/vla/robot_configs/berkeley_humanoid_lite.yaml"),
    )
    parser.add_argument(
        "--norm-stats",
        type=Path,
        default=Path("assets/norm_stats/berkeley_humanoid_lite.json"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/vla/datasets/feature_transform_report.json"),
    )
    args = parser.parse_args()
    sys.path.insert(0, str(args.lingbot_path.resolve()))

    from lingbotvla.data.vla_data.utils import FeatureTransform

    data_config = SimpleNamespace(
        joints=["{'arm.position': 14}"],
        cameras=["camera_top"],
        norm_type=["{'arm.position': 'meanstd'}"],
    )
    model_config = SimpleNamespace(max_state_dim=55, max_action_dim=55)
    transform = FeatureTransform(
        args.robot_config.resolve(),
        data_config,
        model_config,
        processor=None,
        disabled_image_features=True,
        norm_stats_path=args.norm_stats.resolve(),
    )

    with np.load(args.episode / "data.npz") as episode:
        state = torch.from_numpy(episode["state"][0])
        absolute_action = torch.from_numpy(episode["action"][0]).unsqueeze(0)
    relative_action = absolute_action - state
    normalized = transform.normalizer.normalize(
        {
            "observation.state.arm.position": state,
            "action.arm.position": relative_action,
        }
    )
    padded_state = torch.zeros(55, dtype=torch.float32)
    padded_action = torch.zeros(1, 55, dtype=torch.float32)
    padded_state[:10] = normalized["observation.state.arm.position"]
    padded_action[:, :10] = normalized["action.arm.position"]
    state_mask = torch.zeros(55, dtype=torch.bool)
    action_mask = torch.zeros(55, dtype=torch.bool)
    state_mask[:10] = True
    action_mask[:10] = True
    restored = transform.unapply(
        {
            "state": padded_state,
            "actions": padded_action,
            "state_joint_mask": state_mask,
            "action_joint_mask": action_mask,
        }
    )["action"]

    if restored.shape != (1, 10) or not torch.isfinite(restored).all():
        raise RuntimeError(f"native FeatureTransform returned {restored.shape} or non-finite values")
    if transform.images != ["observation.images.camera_top"]:
        raise RuntimeError(f"native FeatureTransform derived unexpected image inputs: {transform.images}")
    max_error = float(torch.max(torch.abs(restored - absolute_action)))
    if max_error > 1e-5:
        raise RuntimeError(f"native FeatureTransform round-trip error is {max_error}")
    report = {
        "source": str(args.lingbot_path.resolve()),
        "feature_transform": f"{FeatureTransform.__module__}.{FeatureTransform.__name__}",
        "episode": str(args.episode),
        "raw_action_shape": list(absolute_action.shape),
        "restored_action_shape": list(restored.shape),
        "finite": True,
        "max_abs_error": max_error,
        "canonical_state_dim": 55,
        "canonical_action_dim": 55,
        "active_arm_dim": 10,
        "camera_names": ["camera_top"],
        "num_images": len(transform.images),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
