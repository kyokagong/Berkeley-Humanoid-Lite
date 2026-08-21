"""Evaluate a real LingBot-VLA-v2 checkpoint and freeze Phase-1 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


OVERFIT_WINDOW = 20
OVERFIT_MAX_RATIO = 0.5
CLOSED_LOOP_GATES = {"reach": 0.8, "push": 0.6}
DEPTH_MIN_M = 0.1
DEPTH_MAX_M = 3.0
WORKSPACE_DEPTH_ROWS = slice(70, 155)
WORKSPACE_DEPTH_COLUMNS = slice(40, 184)


def build_vla_observation(
    *,
    state: np.ndarray,
    camera_top: np.ndarray,
    task: str,
    inference_seed: int,
) -> dict:
    """Build the exact one-camera payload consumed by the native LingBot sidecar."""
    if state.shape != (10,) or state.dtype != np.float32 or not np.isfinite(state).all():
        raise ValueError(f"invalid state payload: shape={state.shape}, dtype={state.dtype}")
    if camera_top.shape != (224, 224, 3) or camera_top.dtype != np.uint8:
        raise ValueError(
            f"invalid camera_top payload: shape={camera_top.shape}, dtype={camera_top.dtype}"
        )
    return {
        "observation.state": state,
        "observation.images.camera_top": camera_top,
        "task": task,
        "_inference_seed": int(inference_seed),
    }


def depth_shadow_telemetry(depth_m: np.ndarray, *, task: str) -> dict:
    """Measure synchronized chest depth without adding it to the model payload."""
    if task not in CLOSED_LOOP_GATES:
        raise ValueError(f"unsupported depth telemetry task: {task}")
    depth_m = np.asarray(depth_m)
    if depth_m.shape != (224, 224) or depth_m.dtype != np.float32:
        raise ValueError(f"invalid depth telemetry: shape={depth_m.shape}, dtype={depth_m.dtype}")
    valid = np.isfinite(depth_m) & (depth_m >= DEPTH_MIN_M) & (depth_m <= DEPTH_MAX_M)
    values = depth_m[valid]
    if not values.size:
        raise ValueError("depth telemetry has no valid pixels")
    p01, p05, p50 = np.quantile(values, [0.01, 0.05, 0.50])
    workspace_valid_fraction = float(
        valid[WORKSPACE_DEPTH_ROWS, WORKSPACE_DEPTH_COLUMNS].mean()
    )
    minimum_workspace_fraction = 0.95 if task == "push" else 0.20
    shadow_reasons = []
    if workspace_valid_fraction < minimum_workspace_fraction:
        shadow_reasons.append("low_workspace_valid_fraction")
    if p01 < 0.12:
        shadow_reasons.append("near_field")
    return {
        "shape": list(depth_m.shape),
        "valid_fraction": float(valid.mean()),
        "workspace_valid_fraction": workspace_valid_fraction,
        "p01_m": float(p01),
        "p05_m": float(p05),
        "p50_m": float(p50),
        "depth_shadow_would_hold": bool(shadow_reasons),
        "depth_shadow_reasons": shadow_reasons,
    }


def summarize_depth_shadow(samples: Sequence[dict]) -> dict:
    if not samples:
        return {"frames": 0}
    return {
        "frames": len(samples),
        "valid_fraction": numeric_summary([sample["valid_fraction"] for sample in samples]),
        "workspace_valid_fraction": numeric_summary(
            [sample["workspace_valid_fraction"] for sample in samples]
        ),
        "p01_m": numeric_summary([sample["p01_m"] for sample in samples]),
        "p05_m": numeric_summary([sample["p05_m"] for sample in samples]),
        "p50_m": numeric_summary([sample["p50_m"] for sample in samples]),
        "timestamp_age_ms": numeric_summary([sample["timestamp_age_ms"] for sample in samples]),
        "stale_frames": sum(sample["stale"] for sample in samples),
        "would_hold_frames": sum(sample["depth_shadow_would_hold"] for sample in samples),
    }


class SeededPolicy:
    """Set real sampler RNG state from a per-request seed before native inference."""

    def __init__(self, policy) -> None:
        self.policy = policy

    def infer(self, observation):
        import torch

        observation = {
            key: value.copy() if isinstance(value, np.ndarray) and not value.flags.writeable else value
            for key, value in observation.items()
        }
        seed = observation.pop("_inference_seed", None)
        if seed is not None:
            seed = int(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            np.random.seed(seed % (2**32))
        return self.policy.infer(observation)


def _msgpack_numpy(obj):
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"unsupported NumPy dtype: {obj.dtype}")
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    raise TypeError(f"cannot encode {type(obj).__name__}")


def _unpack_msgpack_numpy(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"],
            dtype=np.dtype(obj[b"dtype"]),
            shape=obj[b"shape"],
        ).copy()
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def msgpack_packb(value) -> bytes:
    import msgpack

    return msgpack.packb(value, default=_msgpack_numpy)


def msgpack_unpackb(value: bytes):
    import msgpack

    return msgpack.unpackb(value, object_hook=_unpack_msgpack_numpy)


def validate_action_chunk(
    chunk: np.ndarray,
    *,
    model_chunk_size: int,
    execution_horizon: int,
) -> np.ndarray:
    if not 1 <= execution_horizon <= model_chunk_size:
        raise ValueError(
            f"execution_horizon must be in [1, {model_chunk_size}], got {execution_horizon}"
        )
    chunk = np.asarray(chunk, dtype=np.float32).copy()
    expected = (model_chunk_size, 10)
    if chunk.shape != expected:
        raise ValueError(f"expected action chunk {expected}, got {chunk.shape}")
    if not np.isfinite(chunk).all():
        raise ValueError("action chunk must contain only finite values")
    return chunk


def use_oracle_terminal_correction(*, task: str, distance: float, threshold: float) -> bool:
    """Enable the diagnostic oracle only in the configured Reach terminal region."""
    if threshold < 0:
        raise ValueError("oracle terminal threshold must be non-negative")
    if task != "reach" and threshold > 0:
        raise ValueError("oracle terminal correction is only valid for Reach")
    return task == "reach" and threshold > 0 and distance <= threshold


def numeric_summary(values: Sequence[float]) -> dict[str, float | int | None]:
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    if not np.isfinite(values).all():
        raise ValueError("numeric summary requires finite values")
    return {
        "count": int(values.size),
        "mean": round(float(values.mean()), 6),
        "median": round(float(np.median(values)), 6),
        "p95": round(float(np.percentile(values, 95)), 6),
        "max": round(float(values.max()), 6),
    }


def summarize_closed_loop(reports: Sequence[dict]) -> dict:
    by_task = {report["task"]: report for report in reports}
    if set(by_task) != set(CLOSED_LOOP_GATES) or len(reports) != len(CLOSED_LOOP_GATES):
        raise ValueError("closed-loop summary requires exactly one reach and one push report")
    task_metrics = {}
    failed_tasks = []
    for task, threshold in CLOSED_LOOP_GATES.items():
        report = by_task[task]
        episodes = int(report["episodes"])
        successes = int(report["successes"])
        if episodes < 1 or not 0 <= successes <= episodes:
            raise ValueError(f"invalid {task} episode counts: {successes}/{episodes}")
        rate = successes / episodes
        task_metrics[task] = {
            "episodes": episodes,
            "successes": successes,
            "success_rate": rate,
            "required_success_rate": threshold,
            "passed": rate >= threshold,
        }
        if rate < threshold:
            failed_tasks.append(task)
    return {
        "kind": "native_lingbot_isaac_closed_loop",
        "status": "failed" if failed_tasks else "passed",
        "model_chunk_size": 50,
        "execution_horizon": 5,
        "control_hz": 20,
        "task_metrics": task_metrics,
        "failed_tasks": failed_tasks,
    }


def action_error_metrics(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    *,
    valid_steps: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compute native-action errors while excluding episode padding."""
    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if ground_truth.shape != prediction.shape:
        raise ValueError(
            f"ground_truth and prediction must have the same shape: "
            f"{ground_truth.shape} != {prediction.shape}"
        )
    if ground_truth.ndim != 3:
        raise ValueError(f"actions must have shape [batch, time, joints], got {ground_truth.shape}")
    if valid_steps is None:
        valid_steps = np.ones(ground_truth.shape[:2], dtype=bool)
    valid_steps = np.asarray(valid_steps, dtype=bool)
    if valid_steps.shape != ground_truth.shape[:2]:
        raise ValueError(
            f"valid_steps must have shape {ground_truth.shape[:2]}, got {valid_steps.shape}"
        )
    mask = np.broadcast_to(valid_steps[..., None], ground_truth.shape)
    error = prediction[mask] - ground_truth[mask]
    if not error.size or not np.isfinite(error).all():
        raise ValueError("action error contains no valid finite values")
    mse = float(np.mean(np.square(error)))
    return {
        "valid_values": int(error.size),
        "mae": float(np.mean(np.abs(error))),
        "mse": mse,
        "rmse": math.sqrt(mse),
        "max_abs_error": float(np.max(np.abs(error))),
    }


def summarize_overfit(
    scalar_values: Sequence[tuple[int, float]],
    *,
    window: int = OVERFIT_WINDOW,
    maximum_ratio: float = OVERFIT_MAX_RATIO,
) -> dict[str, float | int | str]:
    """Gate a small-data run by a robust first/last-window loss reduction."""
    values_by_step = {int(step): float(value) for step, value in scalar_values}
    ordered = sorted(values_by_step.items())
    if len(ordered) < 2 * window:
        raise ValueError(f"overfit gate requires at least {2 * window} scalar values")
    if not all(math.isfinite(value) for _, value in ordered):
        raise ValueError("training loss contains non-finite values")
    first = statistics.median(value for _, value in ordered[:window])
    last = statistics.median(value for _, value in ordered[-window:])
    if first <= 0:
        raise ValueError("first-window median loss must be positive")
    ratio = last / first
    return {
        "status": "passed" if ratio <= maximum_ratio else "failed",
        "steps": len(ordered),
        "first_step": ordered[0][0],
        "last_step": ordered[-1][0],
        "window": window,
        "first_window_median": first,
        "last_window_median": last,
        "last_to_first_median_ratio": ratio,
        "maximum_allowed_ratio": maximum_ratio,
    }


def read_tensorboard_scalars(run_dir: Path, tag: str = "training/vla_loss") -> list[tuple[int, float]]:
    """Read and merge scalar events across a resumed TensorBoard run."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = sorted(Path(run_dir).glob("runs/events.out.tfevents.*"))
    if not events:
        raise FileNotFoundError(f"no TensorBoard events under {run_dir}/runs")
    values: dict[int, float] = {}
    for event_file in events:
        accumulator = EventAccumulator(str(event_file)).Reload()
        if tag not in accumulator.Tags()["scalars"]:
            continue
        values.update((event.step, event.value) for event in accumulator.Scalars(tag))
    if not values:
        raise ValueError(f"TensorBoard tag not found: {tag}")
    return sorted(values.items())


def assert_disjoint_episode_sources(train_sources: Iterable[str], heldout_sources: Iterable[str]) -> None:
    overlap = set(train_sources) & set(heldout_sources)
    if overlap:
        raise ValueError(f"train/held-out episode sources overlap: {sorted(overlap)[:5]}")


def tree_sha256(root: Path) -> str:
    """Hash file names and bytes so generated artifacts need no git revision."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    digest = hashlib.sha256()
    files = [root] if root.is_file() else sorted(path for path in root.rglob("*") if path.is_file())
    for path in files:
        relative = path.name if root.is_file() else path.relative_to(root).as_posix()
        digest.update(relative.encode())
        digest.update(b"\0")
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def runtime_versions() -> dict[str, str | None]:
    """Return plain YAML-safe version scalars (TorchVersion is not one)."""
    import torch

    return {
        "python": str(platform.python_version()),
        "pytorch": str(torch.__version__),
        "cuda": None if torch.version.cuda is None else str(torch.version.cuda),
    }


def enter_native_runtime(runtime: Path) -> None:
    runtime = Path(runtime).resolve()
    robot_config = runtime / "configs/robot_configs/berkeley_humanoid_lite.yaml"
    if not robot_config.is_file():
        raise FileNotFoundError(robot_config)
    os.chdir(runtime)


def write_overfit_report(run_dir: Path, output: Path) -> dict:
    summary = summarize_overfit(read_tensorboard_scalars(run_dir))
    report = {
        "kind": "32_episode_real_isaac_overfit_gate",
        "run_dir": str(Path(run_dir).resolve()),
        "tensorboard_tag": "training/vla_loss",
        **summary,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _raw_observation(sample: dict, image_keys: Sequence[str]) -> dict:
    import torch

    observation = {
        "observation.state": sample["observation.state"].float().cpu(),
        "task": sample["task"],
    }
    for key in image_keys:
        image = sample[key]
        if image.shape[0] == 3:
            image = image.permute(1, 2, 0)
        if image.shape[-1] != 3:
            raise ValueError(f"{key}: expected RGB image, got {tuple(image.shape)}")
        if image.is_floating_point():
            if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                raise ValueError(f"{key}: expected finite RGB values in [0, 1]")
            image = (image * 255).round()
        observation[key] = image.to(torch.uint8).cpu().numpy()
    return observation


def _cpu_tensors(values: dict) -> dict:
    import torch

    return {
        key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
        for key, value in values.items()
        if key not in {"pil_images", "future_pil_images"}
    }


def resolve_eval_paths(args) -> dict[str, Path]:
    """Freeze CLI paths before upstream deploy temporarily changes cwd."""
    return {
        name: Path(getattr(args, name)).resolve()
        for name in (
            "lingbot_path",
            "checkpoint",
            "qwen_path",
            "norm_stats",
            "robot_config",
            "dataset",
            "output",
        )
    }


def _load_native_policy(
    *,
    lingbot_path: Path,
    checkpoint: Path,
    qwen_path: Path,
    norm_stats: Path,
    robot_config: Path,
    runtime: Path,
):
    import torch
    import yaml

    lingbot_path = Path(lingbot_path).resolve()
    checkpoint = Path(checkpoint).resolve()
    qwen_path = Path(qwen_path).resolve()
    norm_stats = Path(norm_stats).resolve()
    robot_config = Path(robot_config).resolve()
    runtime = Path(runtime).resolve()
    sys.path.insert(0, str(lingbot_path))
    os.environ["QWEN3VL_PATH"] = str(qwen_path)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server

    robot_destination = runtime / "configs/robot_configs/berkeley_humanoid_lite.yaml"
    config = yaml.safe_load(robot_config.read_text())
    config["norm_stats"] = str(norm_stats)
    robot_destination.parent.mkdir(parents=True, exist_ok=True)
    robot_destination.write_text(yaml.safe_dump(config, sort_keys=False))

    previous_cwd = Path.cwd()
    os.chdir(runtime)
    try:
        policy = LingbotVLAv2Server(
            path_to_pi_model=str(checkpoint),
            robot_norm_path=str(norm_stats),
            use_length=50,
            chunk_ret=True,
            use_bf16=True,
            use_fp32=False,
            use_compile=False,
        )
        policy.reset("berkeley_humanoid_lite")
    finally:
        os.chdir(previous_cwd)

    if policy.config.chunk_size != 50:
        raise RuntimeError(f"expected checkpoint chunk size 50, got {policy.config.chunk_size}")
    if not torch.cuda.is_available():
        raise RuntimeError("real LingBot evaluation requires CUDA")
    return policy


def _load_policy_and_dataset(args):
    paths = resolve_eval_paths(args)
    data_root = paths["dataset"]
    policy = _load_native_policy(
        lingbot_path=paths["lingbot_path"],
        checkpoint=paths["checkpoint"],
        qwen_path=paths["qwen_path"],
        norm_stats=paths["norm_stats"],
        robot_config=paths["robot_config"],
        runtime=paths["output"].parent / "native_deploy_runtime",
    )
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lingbotvla.data.vla_data.base_dataset import LeRobotDataset

    metadata = LeRobotDatasetMetadata(data_root.name, root=data_root)
    delta_timestamps = {
        action_key: [step / metadata.fps for step in range(policy.config.chunk_size)]
        for action_key in policy.vla.feature_transform.org_features["actions"]
    }
    dataset = LeRobotDataset(data_root.name, root=data_root, delta_timestamps=delta_timestamps)
    return policy, dataset


def _sample_with_fixed_noise(policy, transformed: dict, seed: int):
    import torch

    device = torch.device("cuda")
    state = transformed["state"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(
        (1, policy.config.chunk_size, policy.config.max_action_dim),
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    image_grid_thw = transformed.get("image_grid_thw")
    if image_grid_thw is not None:
        image_grid_thw = image_grid_thw.to(device=device, dtype=torch.long)
    policy.vla.eval()
    policy.vla.config.use_cache = True
    policy.vla.model.config.use_cache = True
    with torch.inference_mode():
        normalized = policy.vla.model.sample_actions(
            transformed["images"].unsqueeze(0).to(device=device, dtype=torch.bfloat16),
            transformed["img_masks"].unsqueeze(0).to(device=device),
            transformed["lang_tokens"].unsqueeze(0).to(device=device),
            transformed["lang_masks"].unsqueeze(0).to(device=device),
            state,
            noise=noise,
            image_grid_thw=image_grid_thw,
        )
    native_item = dict(transformed)
    native_item["state"] = transformed["state"].float().cpu()
    native_item["actions"] = normalized[0].float().cpu()
    native = policy.vla.feature_transform.unapply(native_item)["action"]
    if native.shape != (50, 10):
        raise RuntimeError(f"official unapply produced {tuple(native.shape)}, expected (50, 10)")
    return normalized[0].float().cpu(), native.float().cpu(), noise[0].float().cpu()


def evaluate_open_loop(args) -> dict:
    """Run deterministic native open-loop inference and emit a parity artifact."""
    import torch

    policy, dataset = _load_policy_and_dataset(args)
    image_keys = list(policy.vla.feature_transform.org_features["images"])
    episodes = dataset.meta.episodes
    if args.episode_ids:
        episode_ids = args.episode_ids
    else:
        episode_ids = [int(index) for index in episodes["episode_index"]]

    all_gt: list[np.ndarray] = []
    all_prediction: list[np.ndarray] = []
    all_valid: list[np.ndarray] = []
    task_chunks: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        "reach": [],
        "push": [],
    }
    episode_reports = []
    golden = None
    for episode_id in episode_ids:
        row = episodes.filter(lambda example: example["episode_index"] == episode_id)[0]
        start = int(row["dataset_from_index"])
        end = int(row["dataset_to_index"])
        episode_gt = []
        episode_prediction = []
        episode_valid = []
        for data_index in range(start, end, args.action_horizon):
            sample = dataset[data_index]
            raw = _raw_observation(sample, image_keys)
            transformed = policy._prepare_model_input(raw)
            seed = args.noise_seed + data_index
            normalized, native, noise = _sample_with_fixed_noise(policy, transformed, seed)
            ground_truth = sample["action"].float().cpu()
            valid = ~sample["action_is_pad"].bool().cpu()
            ground_truth = ground_truth[: args.action_horizon]
            prediction = native[: args.action_horizon]
            valid = valid[: args.action_horizon]
            episode_gt.append(ground_truth.numpy())
            episode_prediction.append(prediction.numpy())
            episode_valid.append(valid.numpy())
            task = "push" if "push" in sample["task"].lower() else "reach"
            task_chunks[task].append((ground_truth.numpy(), prediction.numpy(), valid.numpy()))
            if golden is None:
                golden = {
                    "format_version": 1,
                    "checkpoint": str(args.checkpoint.resolve()),
                    "dataset": str(args.dataset.resolve()),
                    "episode_index": int(sample["episode_index"]),
                    "frame_index": int(sample["frame_index"]),
                    "noise_seed": seed,
                    "raw_observation": {
                        key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
                        for key, value in raw.items()
                    },
                    "normalized_inputs": _cpu_tensors(transformed),
                    "fixed_normalized_noise": noise,
                    "sampled_normalized_chunk": normalized,
                    "unapplied_action_10d": native,
                    "ground_truth_action_10d": sample["action"].float().cpu(),
                    "action_is_pad": sample["action_is_pad"].bool().cpu(),
                }
        gt = np.stack(episode_gt)
        prediction = np.stack(episode_prediction)
        valid = np.stack(episode_valid)
        metrics = action_error_metrics(gt, prediction, valid_steps=valid)
        episode_reports.append({"episode_index": episode_id, **metrics})
        all_gt.extend(episode_gt)
        all_prediction.extend(episode_prediction)
        all_valid.extend(episode_valid)

    if golden is None:
        raise RuntimeError("no evaluation samples were produced")
    metrics = action_error_metrics(
        np.stack(all_gt),
        np.stack(all_prediction),
        valid_steps=np.stack(all_valid),
    )
    task_metrics = {}
    for task, chunks in task_chunks.items():
        if chunks:
            gt, prediction, valid = zip(*chunks)
            task_metrics[task] = action_error_metrics(
                np.stack(gt), np.stack(prediction), valid_steps=np.stack(valid)
            )

    golden_path = args.output.parent / "golden_batch.pt"
    torch.save(golden, golden_path)
    report = {
        "kind": args.dataset_role,
        "status": "passed",
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset": str(args.dataset.resolve()),
        "episode_ids": episode_ids,
        "action_horizon": args.action_horizon,
        "noise_seed": args.noise_seed,
        "padding_excluded": True,
        "normalize_unapply_shape": [50, 10],
        "metrics": metrics,
        "task_metrics": task_metrics,
        "episodes": episode_reports,
        "golden_batch": str(golden_path.resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def serve_native_policy(args) -> None:
    policy = _load_native_policy(
        lingbot_path=args.lingbot_path,
        checkpoint=args.checkpoint,
        qwen_path=args.qwen_path,
        norm_stats=args.norm_stats,
        robot_config=args.robot_config,
        runtime=args.runtime_dir,
    )
    from deploy.websocket_policy_server import WebsocketPolicyServer

    enter_native_runtime(args.runtime_dir)
    metadata = {
        "kind": "lingbot_vla_v2_native_sidecar",
        "checkpoint": str(args.checkpoint.resolve()),
        "model_chunk_size": 50,
        "action_dim": 10,
        "per_request_inference_seed": True,
        "camera_names": ["camera_top"],
    }
    print(json.dumps({"status": "model_loaded", "host": args.host, "port": args.port, **metadata}), flush=True)
    WebsocketPolicyServer(
        SeededPolicy(policy),
        host=args.host,
        port=args.port,
        metadata=metadata,
    ).serve_forever()


def episode_video_paths(
    *,
    success: bool,
    success_video_dir: Path | None,
    failure_video_dir: Path,
    task: str,
    episode_index: int,
    seed: int,
    outcome: str,
) -> tuple[Path | None, Path | None]:
    if success:
        path = (
            None
            if success_video_dir is None
            else success_video_dir / task / f"episode_{episode_index:03d}_seed_{seed}_success.mp4"
        )
        return path, None
    return None, failure_video_dir / task / f"episode_{episode_index:03d}_seed_{seed}_{outcome}.mp4"


def _write_video(path: Path, frames: Sequence[np.ndarray], fps: int = 20) -> None:
    import imageio.v2 as imageio

    if not frames:
        raise ValueError("cannot write an empty video")
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8) as writer:
        for frame in frames:
            writer.append_data(frame)


def evaluate_closed_loop_task(args) -> dict:
    import torch
    from isaaclab.app import AppLauncher

    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite closed-loop report: {args.output}")
    if args.episodes < 1:
        raise ValueError("--episodes must be positive")
    if args.task not in CLOSED_LOOP_GATES:
        raise ValueError(f"unsupported closed-loop task: {args.task}")
    use_oracle_terminal_correction(
        task=args.task,
        distance=float("inf"),
        threshold=args.oracle_terminal_distance,
    )

    simulation_app = AppLauncher(headless=True, enable_cameras=True, device=args.device).app
    env = None
    connection = None
    try:
        import gymnasium as gym
        import websockets.sync.client
        from isaaclab.utils.math import combine_frame_transforms

        import berkeley_humanoid_lite.tasks  # noqa: F401
        from berkeley_humanoid_lite.tasks.manipulation.config.berkeley.env_cfg import (
            BerkeleyFixedHandPushEnvCfg,
            BerkeleyFixedHandReachEnvCfg,
        )
        from berkeley_humanoid_lite.tasks.manipulation.contracts import (
            ARM_JOINT_NAMES,
            CHEST_CAMERA_SENSOR,
            DEPTH_DATA_TYPE,
            clip_arm_targets,
        )
        from scripts.vla.collect_lerobot import (
            CAMERA_NAMES,
            TASK_IDS,
            apply_capture_profile,
            capture_seed,
            episode_source_id,
        )
        from scripts.vla.scripted_expert import damped_least_squares_targets

        cfg = BerkeleyFixedHandReachEnvCfg() if args.task == "reach" else BerkeleyFixedHandPushEnvCfg()
        apply_capture_profile(cfg, task=args.task, profile=args.randomization_profile)
        cfg.scene.num_envs = 1
        cfg.sim.device = args.device
        env = gym.make(TASK_IDS[args.task], cfg=cfg)
        unwrapped = env.unwrapped
        robot = unwrapped.scene["robot"]
        chest_camera = unwrapped.scene.sensors[CHEST_CAMERA_SENSOR]
        joint_ids = robot.find_joints(list(ARM_JOINT_NAMES), preserve_order=True)[0]
        hand_body_ids = [
            robot.find_bodies(name)[0][0]
            for name in ("arm_left_hand_link", "arm_right_hand_link")
        ]
        jacobian_body_ids = [
            body_id - 1 if robot.is_fixed_base else body_id for body_id in hand_body_ids
        ]

        uri = f"ws://{args.host}:{args.port}"
        deadline = time.monotonic() + args.connect_timeout
        while True:
            try:
                connection = websockets.sync.client.connect(
                    uri,
                    compression=None,
                    max_size=None,
                    open_timeout=min(10.0, args.connect_timeout),
                )
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out connecting to native policy server at {uri}")
                time.sleep(1.0)
        server_metadata = msgpack_unpackb(connection.recv())
        if server_metadata.get("model_chunk_size") != args.model_chunk_size:
            raise RuntimeError(f"server model chunk mismatch: {server_metadata}")
        connection.send(msgpack_packb({"reset": True, "robo_name": "berkeley_humanoid_lite"}))
        reset_response = msgpack_unpackb(connection.recv())
        if reset_response.get("action") is not None:
            raise RuntimeError(f"unexpected policy reset response: {reset_response}")

        inference_ms = []
        round_trip_ms = []
        observation_transfer_ms = []
        observation_pack_ms = []
        response_unpack_ms = []
        env_step_ms = []
        action_age_sim_ms = []
        action_age_wall_ms = []
        total_action_values = 0
        clipped_action_values = 0
        joint_limit_clip_values = 0
        max_delta_clip_values = 0
        non_finite_chunks = 0
        depth_shadow_samples = []
        episode_results = []

        for episode_index in range(args.episodes):
            seed = capture_seed(args.task, args.seed_base, episode_index + 1)
            observations, _ = env.reset(seed=seed)
            side_index = int(unwrapped.target_hand_index[0])
            side_name = "left" if side_index == 0 else "right"
            instruction = (
                f"Move the {side_name} hand to the {'red' if side_index == 0 else 'blue'} target."
                if args.task == "reach"
                else f"Use the {side_name} hand to push the red cube into the green target."
            )
            episode_frames = []
            episode_distances = []
            episode_inference_ms = []
            episode_round_trip_ms = []
            episode_env_step_ms = []
            episode_depth_shadow = []
            episode_reward = 0.0
            episode_steps = 0
            replans = 0
            success = False
            outcome = "time_out"
            max_contact_force = 0.0
            min_joint_margin = float("inf")
            clip_values_start = clipped_action_values
            limit_clip_start = joint_limit_clip_values
            delta_clip_start = max_delta_clip_values
            done = False
            oracle_active = False
            oracle_steps = 0
            oracle_activated_distance = None

            while not done and episode_steps < unwrapped.max_episode_length:
                policy_observation = observations["policy"]
                if args.task == "reach" and not oracle_active:
                    left_target = unwrapped.command_manager.get_command("left_ee_pose")[:, :3]
                    right_target = unwrapped.command_manager.get_command("right_ee_pose")[:, :3]
                    target_root = left_target if side_index == 0 else right_target
                    target_position, _ = combine_frame_transforms(
                        robot.data.root_pos_w,
                        robot.data.root_quat_w,
                        target_root,
                    )
                    current_distance = float(
                        torch.linalg.vector_norm(
                            target_position[0] - robot.data.body_pos_w[0, hand_body_ids[side_index]]
                        )
                    )
                    oracle_active = use_oracle_terminal_correction(
                        task=args.task,
                        distance=current_distance,
                        threshold=args.oracle_terminal_distance,
                    )
                    if oracle_active:
                        oracle_activated_distance = current_distance
                transfer_start = time.perf_counter()
                if CAMERA_NAMES != ("camera_top",):
                    raise RuntimeError(f"closed loop requires one canonical camera, got {CAMERA_NAMES}")
                raw_observation = build_vla_observation(
                    state=policy_observation["state"][0].cpu().numpy().astype(np.float32),
                    camera_top=policy_observation["camera_top"][0].cpu().numpy(),
                    task=instruction,
                    inference_seed=seed * 1000 + replans,
                )
                depth_sample = depth_shadow_telemetry(
                    chest_camera.data.output[DEPTH_DATA_TYPE][0, ..., 0].cpu().numpy(),
                    task=args.task,
                )
                timestamp_age_ms = float(
                    (chest_camera._timestamp[0] - chest_camera._timestamp_last_update[0]) * 1000.0
                )
                depth_sample["timestamp_age_ms"] = timestamp_age_ms
                depth_sample["stale"] = timestamp_age_ms > chest_camera.cfg.update_period * 1000.0 + 1.0e-3
                depth_shadow_samples.append(depth_sample)
                episode_depth_shadow.append(depth_sample)
                transfer_value = (time.perf_counter() - transfer_start) * 1000
                observation_transfer_ms.append(transfer_value)

                if oracle_active:
                    action_chunk = None
                else:
                    pack_start = time.perf_counter()
                    payload = msgpack_packb(raw_observation)
                    pack_value = (time.perf_counter() - pack_start) * 1000
                    observation_pack_ms.append(pack_value)
                    request_start = time.perf_counter()
                    connection.send(payload)
                    response = connection.recv()
                    request_end = time.perf_counter()
                    unpack_start = time.perf_counter()
                    result = msgpack_unpackb(response)
                    unpack_value = (time.perf_counter() - unpack_start) * 1000
                    response_unpack_ms.append(unpack_value)
                    round_trip_value = (request_end - request_start) * 1000
                    round_trip_ms.append(round_trip_value)
                    episode_round_trip_ms.append(round_trip_value)
                    server_inference = float(result["server_timing"]["infer_ms"])
                    inference_ms.append(server_inference)
                    episode_inference_ms.append(server_inference)
                    replans += 1

                    try:
                        action_chunk = validate_action_chunk(
                            result["action"],
                            model_chunk_size=args.model_chunk_size,
                            execution_horizon=args.execution_horizon,
                        )
                    except ValueError as error:
                        if "finite" not in str(error):
                            raise
                        non_finite_chunks += 1
                        outcome = "non_finite_action"
                        break

                chunk_received_at = time.perf_counter()
                for prefix_index in range(args.execution_horizon):
                    policy_observation = observations["policy"]
                    episode_frames.append(
                        policy_observation["camera_top"][0].cpu().numpy()
                    )
                    current = robot.data.joint_pos[:, joint_ids]
                    limits = robot.data.soft_joint_pos_limits[:, joint_ids]
                    lower = limits[..., 0] + args.joint_limit_margin
                    upper = limits[..., 1] - args.joint_limit_margin
                    if oracle_active:
                        hand_position = robot.data.body_pos_w[:, hand_body_ids]
                        full_jacobian = robot.root_physx_view.get_jacobians()
                        position_jacobian = torch.stack(
                            [
                                full_jacobian[:, body_id, :3, :][:, :, joint_ids]
                                for body_id in jacobian_body_ids
                            ],
                            dim=1,
                        )
                        left_target = unwrapped.command_manager.get_command("left_ee_pose")[:, :3]
                        right_target = unwrapped.command_manager.get_command("right_ee_pose")[:, :3]
                        target_root = left_target if side_index == 0 else right_target
                        target_position, _ = combine_frame_transforms(
                            robot.data.root_pos_w,
                            robot.data.root_quat_w,
                            target_root,
                        )
                        target = damped_least_squares_targets(
                            current,
                            hand_position,
                            target_position,
                            position_jacobian,
                            unwrapped.target_hand_index,
                            lower,
                            upper,
                            damping=args.oracle_damping,
                            gain=args.oracle_gain,
                            max_delta=args.oracle_ik_max_delta,
                            nullspace_gain=args.oracle_nullspace_gain,
                        )
                        default_position = robot.data.default_joint_pos[:, joint_ids]
                        if side_index == 0:
                            target[:, 5:] = default_position[:, 5:]
                        else:
                            target[:, :5] = default_position[:, :5]
                        oracle_steps += 1
                    else:
                        target = torch.from_numpy(action_chunk[prefix_index]).to(
                            device=unwrapped.device,
                            dtype=robot.data.joint_pos.dtype,
                        )[None]
                    hard_bounded = torch.clamp(target, min=lower, max=upper)
                    safe_action = clip_arm_targets(
                        target,
                        current,
                        lower,
                        upper,
                        max_delta=args.max_delta,
                    )
                    limit_changed = torch.abs(hard_bounded - target) > 1.0e-6
                    delta_changed = torch.abs(safe_action - hard_bounded) > 1.0e-6
                    clipped = torch.abs(safe_action - target) > 1.0e-6
                    joint_limit_clip_values += int(limit_changed.sum())
                    max_delta_clip_values += int(delta_changed.sum())
                    clipped_action_values += int(clipped.sum())
                    total_action_values += target.numel()
                    action_age_sim_ms.append(prefix_index * 1000.0 / 20.0)
                    action_age_wall_ms.append((time.perf_counter() - chunk_received_at) * 1000)

                    step_start = time.perf_counter()
                    next_observations, reward, terminated, truncated, _ = env.step(safe_action)
                    step_value = (time.perf_counter() - step_start) * 1000
                    env_step_ms.append(step_value)
                    episode_env_step_ms.append(step_value)
                    episode_reward += float(reward[0])
                    episode_steps += 1
                    position = robot.data.joint_pos[:, joint_ids]
                    actual_limits = robot.data.soft_joint_pos_limits[:, joint_ids]
                    min_joint_margin = min(
                        min_joint_margin,
                        float(
                            torch.minimum(
                                position - actual_limits[..., 0],
                                actual_limits[..., 1] - position,
                            ).min()
                        ),
                    )
                    done = bool((terminated | truncated)[0])
                    success = bool(unwrapped.termination_manager.get_term("success")[0])
                    failure = bool(unwrapped.termination_manager.get_term("failure")[0])
                    distance = (
                        float(unwrapped._last_reach_success_distance[0])
                        if args.task == "reach"
                        else float(unwrapped._last_push_success_distance[0])
                    )
                    episode_distances.append(distance)
                    if args.task == "push":
                        forces = unwrapped.scene["object_contact"].data.net_forces_w
                        max_contact_force = max(
                            max_contact_force,
                            float(torch.linalg.vector_norm(forces, dim=-1).max()),
                        )
                    observations = next_observations
                    if done:
                        outcome = "success" if success else ("failure" if failure else "time_out")
                        break

            success_video_path, failure_video_path = episode_video_paths(
                success=success,
                success_video_dir=args.success_video_dir,
                failure_video_dir=args.failure_video_dir,
                task=args.task,
                episode_index=episode_index,
                seed=seed,
                outcome=outcome,
            )
            video_path = success_video_path or failure_video_path
            if video_path is not None:
                _write_video(video_path, episode_frames)
            initial_distance = episode_distances[0] if episode_distances else None
            final_distance = episode_distances[-1] if episode_distances else None
            progress = (
                initial_distance - final_distance
                if initial_distance is not None and final_distance is not None
                else None
            )
            result = {
                "episode_index": episode_index,
                "capture_seed": seed,
                "episode_source_id": episode_source_id("held_out", args.task, seed),
                "target_hand": side_name,
                "instruction": instruction,
                "success": success,
                "outcome": outcome,
                "steps": episode_steps,
                "replans": replans,
                "inference_seed_base": seed * 1000,
                "reward": episode_reward,
                "initial_distance_m": initial_distance,
                "final_distance_m": final_distance,
                "best_distance_m": min(episode_distances) if episode_distances else None,
                "progress_m": progress,
                "min_joint_margin_rad": None if math.isinf(min_joint_margin) else min_joint_margin,
                "action_clip": {
                    "total_values": episode_steps * 10,
                    "clipped_values": clipped_action_values - clip_values_start,
                    "joint_limit_clip_values": joint_limit_clip_values - limit_clip_start,
                    "max_delta_clip_values": max_delta_clip_values - delta_clip_start,
                },
                "max_contact_force_n": max_contact_force if args.task == "push" else None,
                "inference_latency_ms": numeric_summary(episode_inference_ms),
                "round_trip_latency_ms": numeric_summary(episode_round_trip_ms),
                "env_step_latency_ms": numeric_summary(episode_env_step_ms),
                "depth_shadow": summarize_depth_shadow(episode_depth_shadow),
                "oracle_terminal_correction": {
                    "enabled": args.oracle_terminal_distance > 0,
                    "activated": oracle_steps > 0,
                    "threshold_m": args.oracle_terminal_distance,
                    "activated_distance_m": oracle_activated_distance,
                    "steps": oracle_steps,
                },
                "success_video": str(success_video_path) if success_video_path else None,
                "failure_video": str(failure_video_path) if failure_video_path else None,
            }
            episode_results.append(result)
            print(
                f"[closed-loop] {args.task} {episode_index + 1}/{args.episodes} "
                f"seed={seed} outcome={outcome} steps={episode_steps} "
                f"distance={final_distance}",
                flush=True,
            )

        successes = sum(episode["success"] for episode in episode_results)
        gate_eligible = args.oracle_terminal_distance == 0
        report = {
            "kind": (
                "native_lingbot_isaac_closed_loop_task"
                if gate_eligible
                else "native_lingbot_isaac_oracle_terminal_diagnostic"
            ),
            "task": args.task,
            "dataset_role": "held_out",
            "randomization_profile": args.randomization_profile,
            "seed_base": args.seed_base,
            "episodes": args.episodes,
            "successes": successes,
            "success_rate": successes / args.episodes,
            "required_success_rate": CLOSED_LOOP_GATES[args.task],
            "gate_eligible": gate_eligible,
            "passed": gate_eligible and successes / args.episodes >= CLOSED_LOOP_GATES[args.task],
            "oracle_terminal_distance_m": args.oracle_terminal_distance,
            "oracle_ik": {
                "damping": args.oracle_damping,
                "gain": args.oracle_gain,
                "max_delta_rad": args.oracle_ik_max_delta,
                "nullspace_gain": args.oracle_nullspace_gain,
            },
            "model_chunk_size": args.model_chunk_size,
            "execution_horizon": args.execution_horizon,
            "control_hz": 20,
            "max_delta_rad": args.max_delta,
            "joint_limit_margin_rad": args.joint_limit_margin,
            "action_clip": {
                "total_values": total_action_values,
                "clipped_values": clipped_action_values,
                "clipped_ratio": (
                    clipped_action_values / total_action_values if total_action_values else 0.0
                ),
                "joint_limit_clip_values": joint_limit_clip_values,
                "max_delta_clip_values": max_delta_clip_values,
                "non_finite_chunks": non_finite_chunks,
            },
            "latency_ms": {
                "server_inference": numeric_summary(inference_ms),
                "round_trip": numeric_summary(round_trip_ms),
                "observation_transfer": numeric_summary(observation_transfer_ms),
                "observation_pack": numeric_summary(observation_pack_ms),
                "response_unpack": numeric_summary(response_unpack_ms),
                "env_step": numeric_summary(env_step_ms),
                "action_age_sim": numeric_summary(action_age_sim_ms),
                "action_age_wall": numeric_summary(action_age_wall_ms),
            },
            "depth_shadow": summarize_depth_shadow(depth_shadow_samples),
            "server_metadata": server_metadata,
            "episode_results": episode_results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        if connection is not None:
            connection.close()
        if env is not None:
            env.close()
        simulation_app.close()


def write_closed_loop_report(args) -> dict:
    reports = [json.loads(path.read_text()) for path in (args.reach, args.push)]
    summary = summarize_closed_loop(reports)
    summary["checkpoint"] = str(args.checkpoint.resolve())
    summary["task_reports"] = {
        report["task"]: str(path.resolve())
        for report, path in zip(reports, (args.reach, args.push))
    }
    summary["action_clip"] = {
        task: report["action_clip"] for task, report in ((item["task"], item) for item in reports)
    }
    summary["latency_ms"] = {
        task: report["latency_ms"] for task, report in ((item["task"], item) for item in reports)
    }
    summary["depth_shadow"] = {
        task: report["depth_shadow"] for task, report in ((item["task"], item) for item in reports)
    }
    summary["success_videos"] = [
        episode["success_video"]
        for report in reports
        for episode in report["episode_results"]
        if episode["success_video"]
    ]
    summary["failure_videos"] = [
        episode["failure_video"]
        for report in reports
        for episode in report["episode_results"]
        if episode["failure_video"]
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def write_run_manifest(args) -> dict:
    import importlib.metadata
    import yaml

    joint_manifest = json.loads(args.joint_order.read_text())
    manifest = {
        "format_version": 1,
        "phase": "P1.4",
        **runtime_versions(),
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("transformers", "lerobot", "flash-attn", "safetensors")
        },
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": tree_sha256(args.checkpoint),
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": tree_sha256(args.dataset),
        "norm_stats": str(args.norm_stats.resolve()),
        "norm_stats_sha256": tree_sha256(args.norm_stats),
        "robot_config": str(args.robot_config.resolve()),
        "robot_config_sha256": tree_sha256(args.robot_config),
        "joint_order": str(args.joint_order.resolve()),
        "joint_order_sha256": joint_manifest["sha256"],
        "lingbot_source": str(args.lingbot_path.resolve()),
        "lingbot_source_sha256": tree_sha256(args.lingbot_path),
        "launch_arguments": sys.argv,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(manifest, sort_keys=False))
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_native_policy_paths(command_parser) -> None:
        command_parser.add_argument("--lingbot-path", required=True, type=Path)
        command_parser.add_argument("--checkpoint", required=True, type=Path)
        command_parser.add_argument("--qwen-path", required=True, type=Path)
        command_parser.add_argument("--robot-config", required=True, type=Path)
        command_parser.add_argument("--norm-stats", required=True, type=Path)

    overfit = subparsers.add_parser("overfit-report")
    overfit.add_argument("--run", required=True, type=Path)
    overfit.add_argument("--output", required=True, type=Path)
    evaluate = subparsers.add_parser("open-loop")
    add_native_policy_paths(evaluate)
    evaluate.add_argument("--dataset", required=True, type=Path)
    evaluate.add_argument("--output", required=True, type=Path)
    evaluate.add_argument("--dataset-role", choices=("overfit", "held_out"), required=True)
    evaluate.add_argument("--episode-ids", nargs="*", type=int)
    evaluate.add_argument("--action-horizon", default=50, type=int)
    evaluate.add_argument("--noise-seed", default=20260726, type=int)
    server = subparsers.add_parser("serve")
    add_native_policy_paths(server)
    server.add_argument("--runtime-dir", required=True, type=Path)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", default=8006, type=int)
    closed_loop = subparsers.add_parser("closed-loop")
    closed_loop.add_argument("--task", choices=("reach", "push"), required=True)
    closed_loop.add_argument("--episodes", default=16, type=int)
    closed_loop.add_argument("--seed-base", default=50000, type=int)
    closed_loop.add_argument(
        "--randomization-profile",
        choices=("baseline", "formal", "heldout"),
        default="heldout",
    )
    closed_loop.add_argument("--model-chunk-size", default=50, type=int)
    closed_loop.add_argument("--execution-horizon", default=5, type=int)
    closed_loop.add_argument("--max-delta", default=0.08, type=float)
    closed_loop.add_argument("--joint-limit-margin", default=0.05, type=float)
    closed_loop.add_argument(
        "--oracle-terminal-distance",
        default=0.0,
        type=float,
        help="Diagnostic only: switch Reach to exact simulator target pose inside this distance.",
    )
    closed_loop.add_argument("--oracle-damping", default=0.05, type=float)
    closed_loop.add_argument("--oracle-gain", default=0.8, type=float)
    closed_loop.add_argument("--oracle-ik-max-delta", default=0.08, type=float)
    closed_loop.add_argument("--oracle-nullspace-gain", default=0.0, type=float)
    closed_loop.add_argument("--host", default="127.0.0.1")
    closed_loop.add_argument("--port", default=8006, type=int)
    closed_loop.add_argument("--connect-timeout", default=120.0, type=float)
    closed_loop.add_argument("--device", default="cpu")
    closed_loop.add_argument("--failure-video-dir", required=True, type=Path)
    closed_loop.add_argument("--success-video-dir", type=Path)
    closed_loop.add_argument("--output", required=True, type=Path)
    closed_loop_report = subparsers.add_parser("closed-loop-report")
    closed_loop_report.add_argument("--reach", required=True, type=Path)
    closed_loop_report.add_argument("--push", required=True, type=Path)
    closed_loop_report.add_argument("--checkpoint", required=True, type=Path)
    closed_loop_report.add_argument("--output", required=True, type=Path)
    manifest = subparsers.add_parser("manifest")
    manifest.add_argument("--lingbot-path", required=True, type=Path)
    manifest.add_argument("--checkpoint", required=True, type=Path)
    manifest.add_argument("--dataset", required=True, type=Path)
    manifest.add_argument("--robot-config", required=True, type=Path)
    manifest.add_argument("--norm-stats", required=True, type=Path)
    manifest.add_argument("--joint-order", required=True, type=Path)
    manifest.add_argument("--output", required=True, type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    os.environ.setdefault("HF_HOME", "/tmp/berkeley-lingbot-eval-hf")
    if args.command == "overfit-report":
        report = write_overfit_report(args.run, args.output)
        print(json.dumps(report, indent=2))
    elif args.command == "open-loop":
        report = evaluate_open_loop(args)
        print(json.dumps(report, indent=2))
    elif args.command == "serve":
        serve_native_policy(args)
    elif args.command == "closed-loop":
        report = evaluate_closed_loop_task(args)
        print(json.dumps(report, indent=2))
    elif args.command == "closed-loop-report":
        print(json.dumps(write_closed_loop_report(args), indent=2))
    elif args.command == "manifest":
        print(json.dumps(write_run_manifest(args), indent=2))


if __name__ == "__main__":
    main()
