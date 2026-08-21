"""Validate real Berkeley Humanoid Lite episodes before LeRobot export."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DIRECTIONAL_MOTION_THRESHOLD_RAD = 0.005
DIRECTIONAL_OPPOSITION_COSINE = -0.25
from PIL import Image

CAMERA_NAMES = ("camera_top",)
DEPTH_DIR_NAME = "camera_chest_depth"
DEPTH_INVALID_VALUE = 0
DEPTH_SCALE_M = 0.001
WORKSPACE_DEPTH_ROWS = slice(70, 155)
WORKSPACE_DEPTH_COLUMNS = slice(40, 184)
FPS = 20
HOLD_FRAMES = 3
DEPLOYMENT_INITIAL_ACTION_DELTA_LIMIT_RAD = 0.08
DELAYED_RECORDING_INITIAL_ACTION_DELTA_LIMIT_RAD = 0.01
DELAYED_REACH_CAPTURE_MODES = {
    "terminal_correction",
    "overshoot_recovery",
    "action_clip_recovery",
}
LIMITS = {
    "state_velocity": 2.0,
    "state_acceleration": 8.0,
    "state_jerk": 150.0,
    "action_velocity": 2.0,
    "action_acceleration": 25.0,
    "action_jerk": 500.0,
}


def _maximum_derivatives(values: np.ndarray) -> tuple[float, float, float]:
    velocity = np.diff(values, axis=0) * FPS
    acceleration = np.diff(velocity, axis=0) * FPS
    jerk = np.diff(acceleration, axis=0) * FPS

    def maximum(array: np.ndarray) -> float:
        return float(np.max(np.abs(array))) if array.size else 0.0

    return maximum(velocity), maximum(acceleration), maximum(jerk)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_initial_action_contract(
    state: np.ndarray,
    action: np.ndarray,
    reach_capture: dict | None,
    *,
    source: str,
) -> float:
    """Reject first actions that require hidden pre-recording controller state."""
    initial_max_delta = float(np.max(np.abs(action[0] - state[0])))
    _require(
        initial_max_delta <= DEPLOYMENT_INITIAL_ACTION_DELTA_LIMIT_RAD + 1.0e-5,
        f"{source}: initial action-state delta {initial_max_delta:.5f} exceeds "
        f"deployment limit {DEPLOYMENT_INITIAL_ACTION_DELTA_LIMIT_RAD:.2f}",
    )
    if reach_capture and reach_capture.get("mode") in DELAYED_REACH_CAPTURE_MODES:
        _require(
            reach_capture.get("recording_command_contract") == "state_aligned_jerk_limited_v1",
            f"{source}: delayed Reach recording has no state-aligned command contract",
        )
        _require(
            reach_capture.get("recording_command_reinitialized") is True,
            f"{source}: delayed Reach recording did not reinitialize hidden command state",
        )
        reported_delta = reach_capture.get("recording_initial_max_action_delta_rad")
        _require(reported_delta is not None, f"{source}: missing initial action-delta metadata")
        _require(
            abs(float(reported_delta) - initial_max_delta) <= 1.0e-5,
            f"{source}: initial action-delta metadata does not match recorded arrays",
        )
        _require(
            initial_max_delta <= DELAYED_RECORDING_INITIAL_ACTION_DELTA_LIMIT_RAD + 1.0e-5,
            f"{source}: delayed Reach initial action-state delta {initial_max_delta:.5f} "
            f"exceeds jerk-limited restart limit "
            f"{DELAYED_RECORDING_INITIAL_ACTION_DELTA_LIMIT_RAD:.2f}",
        )
    return initial_max_delta


def validate_depth_frame(path: Path, *, task: str) -> dict:
    """Validate one synchronized uint16-mm chest depth frame."""
    _require(task in {"reach", "push"}, f"unsupported task {task}")
    depth_mm = np.asarray(Image.open(path))
    _require(depth_mm.shape == (224, 224), f"bad depth shape in {path}: {depth_mm.shape}")
    _require(depth_mm.dtype == np.uint16, f"bad depth dtype in {path}: {depth_mm.dtype}")
    valid = depth_mm != DEPTH_INVALID_VALUE
    workspace_valid_fraction = float(
        valid[WORKSPACE_DEPTH_ROWS, WORKSPACE_DEPTH_COLUMNS].mean()
    )
    minimum = 0.95 if task == "push" else 0.20
    _require(
        workspace_valid_fraction >= minimum,
        f"{path}: workspace depth valid fraction {workspace_valid_fraction:.4f} is below {minimum:.2f}",
    )
    valid_metres = depth_mm[valid].astype(np.float32) * DEPTH_SCALE_M
    _require(bool(valid_metres.size), f"{path}: no valid depth pixels")
    p01, p05, p50 = np.quantile(valid_metres, [0.01, 0.05, 0.50])
    return {
        "path": str(path),
        "shape": list(depth_mm.shape),
        "dtype": str(depth_mm.dtype),
        "valid_fraction": float(valid.mean()),
        "workspace_valid_fraction": workspace_valid_fraction,
        "p01_m": float(p01),
        "p05_m": float(p05),
        "p50_m": float(p50),
    }


def validate_episode(episode_dir: Path) -> dict:
    """Validate one real-capture episode and return measured evidence."""
    episode_dir = Path(episode_dir)
    metadata = json.loads((episode_dir / "metadata.json").read_text())
    with np.load(episode_dir / "data.npz") as data:
        required = {
            "state",
            "action",
            "timestamp",
            "done",
            "success",
            "success_distance",
            "success_on_table",
            "joint_lower",
            "joint_upper",
        }
        _require(required <= set(data.files), f"{episode_dir}: missing arrays {required - set(data.files)}")
        arrays = {name: data[name].copy() for name in required}

    state = arrays["state"]
    action = arrays["action"]
    timestamp = arrays["timestamp"]
    done = arrays["done"]
    recorded_success = arrays["success"]
    distance = arrays["success_distance"]
    on_table = arrays["success_on_table"]
    lower = arrays["joint_lower"]
    upper = arrays["joint_upper"]
    frames = state.shape[0]

    _require(state.shape == (frames, 10), f"{episode_dir}: state shape is {state.shape}")
    _require(action.shape == (frames, 10), f"{episode_dir}: action shape is {action.shape}")
    _require(state.dtype == np.float32 and action.dtype == np.float32, "state/action must be float32")
    _require(timestamp.shape == done.shape == recorded_success.shape == distance.shape == (frames,), "bad scalar shapes")
    _require(done.dtype == np.bool_ and recorded_success.dtype == np.bool_, "done/success must be bool")
    _require(on_table.shape == (frames,) and on_table.dtype == np.bool_, "success_on_table must be bool[T]")
    _require(lower.shape == upper.shape == (10,), "joint limits must be [10]")
    for name, values in arrays.items():
        if values.dtype != np.bool_:
            _require(bool(np.isfinite(values).all()), f"{episode_dir}: non-finite values in {name}")

    expected_timestamp = np.arange(frames, dtype=np.float64) / FPS
    _require(timestamp.dtype == np.float64, "timestamp must be float64")
    _require(bool(np.allclose(timestamp, expected_timestamp, rtol=0.0, atol=1e-9)), "timestamps are not exact 20 Hz")
    _require(frames >= HOLD_FRAMES, "episode is shorter than success hold")
    _require(bool(done[-1]) and int(done.sum()) == 1, "done must be true exactly on the final frame")
    _require(bool(recorded_success[-1]) and int(recorded_success.sum()) == 1, "recorded success must be terminal only")
    _require(bool(np.all(lower < upper)), "invalid joint limits")
    _require(bool(np.all(state >= lower - 1e-4) and np.all(state <= upper + 1e-4)), "state exceeds joint limits")
    _require(bool(np.all(action >= lower - 1e-4) and np.all(action <= upper + 1e-4)), "action exceeds joint limits")

    derivatives = {}
    for name, values in (("state", state), ("action", action)):
        velocity, acceleration, jerk = _maximum_derivatives(values)
        derivatives[name] = (velocity, acceleration, jerk)
        _require(velocity <= LIMITS[f"{name}_velocity"], f"{name} velocity {velocity:.3f} exceeds limit")
        _require(
            acceleration <= LIMITS[f"{name}_acceleration"],
            f"{name} acceleration {acceleration:.3f} exceeds limit",
        )
        _require(jerk <= LIMITS[f"{name}_jerk"], f"{name} jerk {jerk:.3f} exceeds limit")

    task = metadata["task"]
    _require(task in {"reach", "push"}, f"unsupported task {task}")
    _require(metadata.get("camera_names") == list(CAMERA_NAMES), "bad camera_names metadata")
    _require(metadata.get("depth_directory") == DEPTH_DIR_NAME, "bad depth directory metadata")
    _require(metadata.get("depth_encoding") == "uint16_png_mm", "bad depth encoding metadata")
    _require(metadata.get("depth_scale_m") == DEPTH_SCALE_M, "bad depth scale metadata")
    _require(metadata.get("depth_invalid_value") == DEPTH_INVALID_VALUE, "bad depth invalid value")
    threshold = 0.04 if task == "reach" else 0.05
    terminal_predicate = distance[-HOLD_FRAMES:] < threshold
    if task == "push":
        terminal_predicate &= on_table[-HOLD_FRAMES:]
    success_recomputed = bool(terminal_predicate.all() and done[-1])
    _require(success_recomputed, f"{episode_dir}: physical success does not hold for {HOLD_FRAMES} frames")
    reach_capture = metadata.get("reach_capture")
    initial_max_action_delta = validate_initial_action_contract(
        state,
        action,
        reach_capture,
        source=str(episode_dir),
    )
    if task == "reach" and reach_capture is not None:
        mode = reach_capture["mode"]
        _require(
            mode
            in {
                "standard",
                "far",
                "terminal_correction",
                "overshoot_recovery",
                "action_clip_recovery",
            },
            f"{episode_dir}: unsupported Reach capture mode {mode}",
        )
        initial_distance = float(reach_capture["initial_distance_m"])
        recording_start_distance = float(reach_capture["recording_start_distance_m"])
        trace = np.asarray(reach_capture["distance_trace_m"], dtype=np.float64)
        pre_roll_steps = int(reach_capture["pre_roll_steps"])
        _require(bool(np.isfinite(trace).all()) and trace.size, f"{episode_dir}: invalid Reach distance trace")
        _require(0 <= pre_roll_steps < trace.size, f"{episode_dir}: invalid Reach pre-roll length")
        _require(
            abs(trace[pre_roll_steps] - recording_start_distance) <= 1.0e-5,
            f"{episode_dir}: recording start does not match Reach trace",
        )
        if mode == "far":
            _require(0.12 <= initial_distance <= 0.15, f"{episode_dir}: far Reach start is out of range")
        elif mode == "terminal_correction":
            _require(
                0.04 <= recording_start_distance <= 0.08,
                f"{episode_dir}: terminal correction start is out of range",
            )
            _require(pre_roll_steps > 0, f"{episode_dir}: terminal correction has no real pre-roll")
        elif mode == "overshoot_recovery":
            pre_roll = trace[: pre_roll_steps + 1]
            crossing_projection = float(reach_capture["overshoot_crossing_projection_m"])
            _require(
                reach_capture.get("overshoot_control")
                == "bounded_dls_cross_then_joint_gradient",
                f"{episode_dir}: unsupported overshoot pre-roll controller",
            )
            _require(pre_roll_steps > 0, f"{episode_dir}: overshoot recovery has no real pre-roll")
            _require(
                crossing_projection >= 0.01,
                f"{episode_dir}: hand did not cross the target before overshoot recovery",
            )
            _require(
                recording_start_distance >= 0.05,
                f"{episode_dir}: overshoot recovery starts inside the success boundary",
            )
            _require(
                float(pre_roll.min()) + 0.02 < recording_start_distance,
                f"{episode_dir}: overshoot trace does not cross and move away from the target",
            )
            reported_minimum = reach_capture.get("overshoot_min_distance_before_recording_m")
            if reported_minimum is not None:
                _require(
                    abs(float(reported_minimum) - float(pre_roll.min())) <= 1.0e-5,
                    f"{episode_dir}: overshoot minimum-distance metadata does not match trace",
                )
        elif mode == "action_clip_recovery":
            reference_distance = float(reach_capture["action_clip_reference_distance_m"])
            max_delta = float(reach_capture["action_clip_max_delta_rad"])
            requested_delta = float(reach_capture["action_clip_max_requested_delta_rad"])
            applied_delta = float(reach_capture["action_clip_max_applied_delta_rad"])
            _require(pre_roll_steps > 0, f"{episode_dir}: action-clip recovery has no real pre-roll")
            _require(
                recording_start_distance >= reference_distance + 0.005,
                f"{episode_dir}: action-clip perturbation did not move away from the target",
            )
            _require(
                int(reach_capture["action_clip_steps"]) > 0
                and int(reach_capture["action_clip_values"]) > 0,
                f"{episode_dir}: action-clip recovery did not trigger clipping",
            )
            _require(
                requested_delta > max_delta + 1.0e-6,
                f"{episode_dir}: requested action did not exceed the max-delta boundary",
            )
            _require(
                applied_delta <= max_delta + 1.0e-5,
                f"{episode_dir}: applied perturbation exceeded the max-delta boundary",
            )

    camera_variance = {}
    for camera in CAMERA_NAMES:
        image_files = sorted((episode_dir / camera).glob("*.png"))
        _require(len(image_files) == frames, f"{episode_dir}: {camera} has {len(image_files)} frames")
        minimum_variance = float("inf")
        for index, image_file in enumerate(image_files):
            _require(image_file.name == f"{index:06d}.png", f"{episode_dir}: non-contiguous {camera} frames")
            image = np.asarray(Image.open(image_file).convert("RGB"))
            _require(image.shape == (224, 224, 3) and image.dtype == np.uint8, f"bad image {image_file}")
            minimum_variance = min(minimum_variance, float(np.var(image, axis=(0, 1)).min()))
        _require(minimum_variance >= 1.0, f"{episode_dir}: black/constant frame in {camera}")
        camera_variance[camera] = minimum_variance

    depth_files = sorted((episode_dir / DEPTH_DIR_NAME).glob("*.png"))
    _require(len(depth_files) == frames, f"{episode_dir}: depth has {len(depth_files)} frames")
    depth_reports = []
    for index, depth_file in enumerate(depth_files):
        _require(depth_file.name == f"{index:06d}.png", f"{episode_dir}: non-contiguous depth frames")
        depth_reports.append(validate_depth_frame(depth_file, task=task))
    minimum_workspace_depth_valid_fraction = min(
        report["workspace_valid_fraction"] for report in depth_reports
    )

    return {
        "episode": str(episode_dir),
        "task": task,
        "frames": frames,
        "state_shape": list(state.shape),
        "action_shape": list(action.shape),
        "success_recomputed": success_recomputed,
        "terminal_success_hold_frames": HOLD_FRAMES,
        "terminal_success_distance_m": float(distance[-1]),
        "camera_min_channel_variance": camera_variance,
        "depth_encoding": metadata["depth_encoding"],
        "depth_scale_m": metadata["depth_scale_m"],
        "depth_frames": len(depth_reports),
        "minimum_workspace_depth_valid_fraction": minimum_workspace_depth_valid_fraction,
        "max_state_velocity_rad_s": derivatives["state"][0],
        "max_state_acceleration_rad_s2": derivatives["state"][1],
        "max_state_jerk_rad_s3": derivatives["state"][2],
        "max_action_velocity_rad_s": derivatives["action"][0],
        "max_action_acceleration_rad_s2": derivatives["action"][1],
        "max_action_jerk_rad_s3": derivatives["action"][2],
        "initial_max_action_delta_rad": initial_max_action_delta,
        "reach_capture_mode": reach_capture["mode"] if reach_capture else None,
    }


def validate_dataset(root: Path) -> dict:
    episode_dirs = sorted(Path(root).glob("*/episode_*"))
    _require(bool(episode_dirs), f"no episodes found under {root}")
    reports = [validate_episode(path) for path in episode_dirs]
    return {
        "root": str(root),
        "episode_count": len(reports),
        "task_counts": {
            task: sum(report["task"] == task for report in reports) for task in ("reach", "push")
        },
        "episodes": reports,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _canonical_json_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _rlinf_episode_rows(root: Path) -> tuple[dict, list[dict]]:
    view_path = root / "view_manifest.json"
    summary_path = root / "collection_summary.json"
    _require(summary_path.is_file(), f"missing collection summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if view_path.is_file():
        view = json.loads(view_path.read_text(encoding="utf-8"))
        rows = []
        source_by_index = {
            int(row["raw_episode_index"]): row for row in summary.get("episodes", [])
        }
        for reference in view.get("episodes", []):
            raw_index = int(reference["raw_episode_index"])
            _require(raw_index in source_by_index, f"view references missing raw episode {raw_index}")
            row = dict(source_by_index[raw_index])
            _require(
                Path(row["raw_shard"]).resolve() == Path(reference["raw_shard"]).resolve(),
                f"view raw shard mismatch for episode {raw_index}",
            )
            rows.append(row)
        _require(len(rows) == int(view.get("episode_count", -1)), "view episode count mismatch")
        return summary, rows
    return summary, list(summary.get("episodes", []))


def validate_rlinf_lerobot_dataset(
    root: Path,
    *,
    expected_fps: int = 20,
    expected_action_dim: int = 10,
    expected_camera: str = "image",
    strict_transition_alignment: bool = False,
) -> dict:
    """Validate RLInf's real LeRobot shards and their cross-repository manifest."""
    import av
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(root).resolve()
    summary, rows = _rlinf_episode_rows(root)
    _require(bool(rows), f"no RLInf LeRobot episodes found under {root}")
    for key in (
        "split",
        "seed_registry",
        "seed_registry_sha256",
        "contract_sha256",
        "joint_order_sha256",
    ):
        _require(bool(summary.get(key)), f"collection summary missing {key}")
    _require(len(str(summary["seed_registry_sha256"])) == 64, "bad seed registry checksum")
    _require(len(str(summary["contract_sha256"])) == 64, "bad contract checksum")
    _require(len(str(summary["joint_order_sha256"])) == 64, "bad joint-order checksum")
    joint_names = summary.get("joint_names")
    _require(
        isinstance(joint_names, list) and len(joint_names) == expected_action_dim,
        "collection summary has no exact action joint order",
    )
    _require(
        _canonical_json_sha256(joint_names) == summary["joint_order_sha256"],
        "action joint order checksum differs from collection summary",
    )
    registry_path = Path(summary["seed_registry"]).resolve()
    _require(registry_path.is_file(), f"missing seed registry: {registry_path}")
    registry_bytes = registry_path.read_bytes()
    _require(
        hashlib.sha256(registry_bytes).hexdigest() == summary["seed_registry_sha256"],
        "seed registry checksum differs from collection summary",
    )
    registry = json.loads(registry_bytes)
    registry_rows = registry.get("splits", {}).get(summary["split"])
    _require(isinstance(registry_rows, list), "collection split is absent from seed registry")
    registered_seeds = {
        int(row["seed"]): row for row in registry_rows if row.get("qualified") is True
    }

    reports = []
    all_checksums: dict[str, str] = {}
    for row in rows:
        shard = Path(row["raw_shard"]).resolve()
        source = f"raw_episode_index={row.get('raw_episode_index')} shard={shard}"
        info_path = shard / "meta" / "info.json"
        parquet_files = sorted(shard.glob("data/**/*.parquet"))
        video_files = sorted(shard.glob("videos/**/*.mp4"))
        _require(info_path.is_file(), f"{source}: missing meta/info.json")
        _require(bool(parquet_files), f"{source}: missing parquet data")
        _require(bool(video_files), f"{source}: missing video for camera {expected_camera}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        _require(row.get("split") == summary["split"], f"{source}: split differs from summary")
        _require(int(row["seed"]) in registered_seeds, f"{source}: seed is not qualified in registry")
        _require(int(info["fps"]) == expected_fps, f"{source}: fps is {info['fps']}, expected {expected_fps}")
        _require(int(row["fps"]) == expected_fps, f"{source}: manifest fps mismatch")
        _require(info["features"][expected_camera]["shape"] == [224, 224, 3], f"{source}: bad image schema")
        _require(
            info["features"][expected_camera]["dtype"] == "video",
            f"{source}: camera must be archived as real video",
        )
        archived_camera_keys = sorted(
            key
            for key, feature in info["features"].items()
            if feature.get("dtype") in {"image", "video"}
        )
        _require(
            archived_camera_keys == [expected_camera],
            f"{source}: expected exactly one archived camera {expected_camera!r}",
        )
        _require(
            info["features"]["state"]["shape"] == [expected_action_dim]
            and info["features"]["actions"]["shape"] == [expected_action_dim],
            f"{source}: bad state/action schema",
        )

        video_frame_count = 0
        for video_path in video_files:
            with av.open(str(video_path)) as container:
                video_frame_count += sum(1 for _ in container.decode(video=0))

        dataset = LeRobotDataset(repo_id=str(shard))
        frames = len(dataset)
        _require(frames == int(row["frame_count"]), f"{source}: frame count differs from manifest")
        _require(video_frame_count == frames, f"{source}: video frame count {video_frame_count} != {frames}")
        states = []
        actions = []
        timestamps = []
        dones = []
        successes = []
        images = []
        tasks = []
        for frame_index in range(frames):
            frame = dataset[frame_index]
            state = _to_numpy(frame["state"])
            action = _to_numpy(frame["actions"])
            image = _to_numpy(frame[expected_camera])
            _require(state.shape == (expected_action_dim,), f"{source}: state shape at frame {frame_index}")
            _require(action.shape == (expected_action_dim,), f"{source}: action shape at frame {frame_index}")
            _require(image.shape == (3, 224, 224), f"{source}: image shape at frame {frame_index}")
            _require(state.dtype == np.float32 and action.dtype == np.float32, f"{source}: state/action dtype")
            _require(bool(np.isfinite(state).all() and np.isfinite(action).all()), f"{source}: non-finite state/action")
            _require(bool(np.isfinite(image).all()), f"{source}: non-finite image")
            _require(int(_to_numpy(frame["frame_index"])) == frame_index, f"{source}: non-contiguous frame index")
            states.append(state)
            actions.append(action)
            images.append(image)
            timestamps.append(float(_to_numpy(frame["timestamp"])))
            dones.append(bool(_to_numpy(frame["done"])))
            successes.append(bool(_to_numpy(frame["is_success"])))
            tasks.append(str(frame["task"]))

        states = np.stack(states)
        actions = np.stack(actions)
        images = np.stack(images)
        timestamps = np.asarray(timestamps)
        dones = np.asarray(dones, dtype=bool)
        successes = np.asarray(successes, dtype=bool)
        lower = np.asarray(row.get("joint_lower_rad"), dtype=np.float32)
        upper = np.asarray(row.get("joint_upper_rad"), dtype=np.float32)
        _require(
            lower.shape == upper.shape == (expected_action_dim,),
            f"{source}: missing or invalid real joint limits",
        )
        _require(
            bool(np.isfinite(lower).all() and np.isfinite(upper).all() and np.all(lower < upper)),
            f"{source}: non-finite or inverted real joint limits",
        )
        expected_timestamps = np.arange(frames, dtype=np.float64) / expected_fps
        _require(
            bool(np.allclose(timestamps, expected_timestamps, rtol=0.0, atol=1.0e-6)),
            f"{source}: timestamps are not on the {expected_fps} Hz grid",
        )
        _require(bool(dones[-1]) and int(dones.sum()) == 1, f"{source}: done is not final-only")
        _require(bool(successes.any()) == bool(row["success"]), f"{source}: success label mismatch")
        _require(bool(np.max(images) - np.min(images) > 1.0e-3), f"{source}: image stream is empty")
        if frames > 1:
            per_transition_change = np.max(
                np.abs(np.diff(images.astype(np.float32), axis=0)), axis=(1, 2, 3)
            )
            _require(
                bool(np.all(per_transition_change > 1.0e-4)),
                f"{source}: image stream contains a frozen or duplicate adjacent frame",
            )
        _require(
            bool(np.all(states >= lower - 1.0e-4) and np.all(states <= upper + 1.0e-4)),
            f"{source}: state exceeds real joint limits",
        )
        _require(
            bool(np.all(actions >= lower - 1.0e-4) and np.all(actions <= upper + 1.0e-4)),
            f"{source}: action exceeds real joint limits",
        )
        action_delta = np.abs(actions - states)
        _require(bool(np.all(action_delta <= 0.08 + 1.0e-5)), f"{source}: transition alignment action delta exceeds 0.08")
        subthreshold_opposed_transitions = 0
        weakly_opposed_transitions = 0
        if strict_transition_alignment and frames > 1:
            requested_motion = actions[:-1] - states[:-1]
            observed_motion = states[1:] - states[:-1]
            direction_dot = (requested_motion * observed_motion).sum(axis=1)
            requested_norm = np.linalg.norm(requested_motion, axis=1)
            observed_norm = np.linalg.norm(observed_motion, axis=1)
            raw_opposed = direction_dot < -1.0e-5
            meaningful_motion = observed_norm >= DIRECTIONAL_MOTION_THRESHOLD_RAD
            direction_cosine = direction_dot / np.maximum(
                requested_norm * observed_norm,
                np.finfo(np.float32).eps,
            )
            opposed = (
                raw_opposed
                & meaningful_motion
                & (direction_cosine <= DIRECTIONAL_OPPOSITION_COSINE)
            )
            subthreshold_opposed_transitions = int((raw_opposed & ~meaningful_motion).sum())
            weakly_opposed_transitions = int(
                (raw_opposed & meaningful_motion & ~opposed).sum()
            )
            _require(not bool(opposed.any()), f"{source}: transition alignment has opposed state motion")

        expected_task = (
            "Reach the red target with the left hand."
            if row["side"] == "left" and row["target_color"] == "red"
            else "Reach the blue target with the right hand."
            if row["side"] == "right" and row["target_color"] == "blue"
            else None
        )
        _require(expected_task is not None, f"{source}: selected hand and target color disagree")
        _require(row.get("template_id") == "reach_selected_hand_v1", f"{source}: bad template id")
        _require(all(task == expected_task for task in tasks), f"{source}: task text disagrees with selected hand")

        paths = [info_path, *parquet_files, *video_files]
        checksums = {str(path): _sha256(path) for path in paths}
        all_checksums.update(checksums)
        reports.append(
            {
                "raw_episode_index": int(row["raw_episode_index"]),
                "seed": int(row["seed"]),
                "split": row["split"],
                "shard": str(shard),
                "frames": frames,
                "fps": expected_fps,
                "side": row["side"],
                "task": expected_task,
                "success": bool(row["success"]),
                "max_action_state_delta_rad": float(action_delta.max()),
                "subthreshold_opposed_transitions": subthreshold_opposed_transitions,
                "weakly_opposed_transitions": weakly_opposed_transitions,
                "checksums": checksums,
            }
        )

    return {
        "passed": True,
        "format": "rlinf_lerobot",
        "root": str(root),
        "episode_count": len(reports),
        "total_frames": sum(report["frames"] for report in reports),
        "expected_fps": expected_fps,
        "expected_action_dim": expected_action_dim,
        "expected_camera": expected_camera,
        "strict_transition_alignment": strict_transition_alignment,
        "contract_sha256": summary["contract_sha256"],
        "joint_order_sha256": summary["joint_order_sha256"],
        "seed_registry_sha256": summary["seed_registry_sha256"],
        "file_checksums": all_checksums,
        "episodes": reports,
    }


def _berkeley_replay_cfg(*, seed: int, profile: str):
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "env_type": "isaaclab",
            "total_num_envs": 1,
            "auto_reset": False,
            "ignore_terminations": False,
            "use_rel_reward": False,
            "strict_success_info": True,
            "strict_done_mask": True,
            "seed": seed,
            "reward_coef": 1.0,
            "max_episode_steps": 200,
            "video_cfg": {"save_video": False, "fps": 20},
            "init_params": {
                "id": "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0",
                "num_envs": 1,
                "task_description": "Reach the instructed target with the selected hand.",
                "profile": profile,
            },
        }
    )


def replay_rlinf_lerobot_dataset(
    root: Path,
    *,
    replay_env: str,
    replay_samples: int,
) -> dict:
    """Rebuild real Isaac and verify recorded first transitions deterministically."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from rlinf.envs.isaaclab.tasks.berkeley_reach import (
        BERKELEY_REACH_TASK_ID,
        IsaaclabBerkeleyReachEnv,
    )

    _require(replay_env == BERKELEY_REACH_TASK_ID, f"unsupported replay env {replay_env!r}")
    _require(replay_samples > 0, "replay_samples must be positive when replay is enabled")
    root = Path(root).resolve()
    summary, rows = _rlinf_episode_rows(root)
    _require(bool(rows), f"no RLInf LeRobot episodes found under {root}")
    registry_path = Path(summary["seed_registry"]).resolve()
    _require(registry_path.is_file(), f"missing replay seed registry: {registry_path}")
    registry_bytes = registry_path.read_bytes()
    _require(
        hashlib.sha256(registry_bytes).hexdigest() == summary["seed_registry_sha256"],
        "replay seed registry checksum differs from collection summary",
    )
    registry = json.loads(registry_bytes)
    profile = str(registry.get("profile", ""))
    _require(profile in {"formal", "heldout"}, f"unsupported replay profile {profile!r}")
    selected_rows = rows[: min(replay_samples, len(rows))]
    _require(
        len(selected_rows) == min(replay_samples, len(rows)),
        "could not select replay samples",
    )

    env = None
    reports = []
    try:
        first_seed = int(selected_rows[0]["seed"])
        env = IsaaclabBerkeleyReachEnv(
            cfg=_berkeley_replay_cfg(seed=first_seed, profile=profile),
            num_envs=1,
            seed_offset=0,
            total_num_processes=1,
            worker_info=None,
        )
        for sample_index, row in enumerate(selected_rows):
            shard = Path(row["raw_shard"]).resolve()
            dataset = LeRobotDataset(repo_id=str(shard))
            _require(len(dataset) >= 2, f"replay shard has fewer than two frames: {shard}")
            recorded_state = _to_numpy(dataset[0]["state"]).astype(np.float32, copy=False)
            recorded_action = _to_numpy(dataset[0]["actions"]).astype(np.float32, copy=False)
            recorded_next_state = _to_numpy(dataset[1]["state"]).astype(np.float32, copy=False)
            env.task_description = str(row["task"])
            observation, _ = env.reset(seed=int(row["seed"]))
            replay_state = observation["states"][0].detach().cpu().numpy()
            initial_max_error = float(np.max(np.abs(replay_state - recorded_state)))
            _require(
                initial_max_error <= 1.0e-5,
                f"replay sample {sample_index}: reset state max error {initial_max_error:.3e}",
            )
            action = torch.as_tensor(
                recorded_action, dtype=torch.float32, device=env.device
            ).unsqueeze(0)
            next_observation, _, terminated, truncated, info = env.step(action.clone())
            _require(
                not bool((terminated | truncated)[0]),
                f"replay sample {sample_index}: first transition unexpectedly terminated",
            )
            executed = info["executed_actions"][0].detach().cpu().numpy()
            executed_max_error = float(np.max(np.abs(executed - recorded_action)))
            _require(
                executed_max_error <= 1.0e-7,
                f"replay sample {sample_index}: executed action differs from archive",
            )
            replay_next_state = next_observation["states"][0].detach().cpu().numpy()
            next_state_max_error = float(
                np.max(np.abs(replay_next_state - recorded_next_state))
            )
            _require(
                next_state_max_error <= 1.0e-4,
                f"replay sample {sample_index}: next state max error {next_state_max_error:.3e}",
            )
            requested_delta = recorded_action - recorded_state
            recorded_delta = recorded_next_state - recorded_state
            replay_delta = replay_next_state - replay_state
            recorded_alignment = float(np.dot(requested_delta, recorded_delta))
            replay_alignment = float(np.dot(requested_delta, replay_delta))
            _require(
                recorded_alignment >= -1.0e-5 and replay_alignment >= -1.0e-5,
                f"replay sample {sample_index}: action and next-state direction disagree",
            )
            reports.append(
                {
                    "sample_index": sample_index,
                    "raw_episode_index": int(row["raw_episode_index"]),
                    "seed": int(row["seed"]),
                    "shard": str(shard),
                    "frame_index": 0,
                    "initial_state_max_error_rad": initial_max_error,
                    "executed_action_max_error_rad": executed_max_error,
                    "next_state_max_error_rad": next_state_max_error,
                    "recorded_direction_dot": recorded_alignment,
                    "replay_direction_dot": replay_alignment,
                }
            )
    finally:
        if env is not None:
            env.close()

    return {
        "passed": True,
        "env": replay_env,
        "requested_samples": replay_samples,
        "replayed_samples": len(reports),
        "profile": profile,
        "seed_registry": str(registry_path),
        "samples": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--format", choices=("native", "rlinf_lerobot"), default="native")
    parser.add_argument("--expected-fps", type=int, default=20)
    parser.add_argument("--expected-action-dim", type=int, default=10)
    parser.add_argument("--expected-camera", default="image")
    parser.add_argument("--strict-transition-alignment", action="store_true")
    parser.add_argument("--replay-env")
    parser.add_argument("--replay-samples", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.format == "rlinf_lerobot":
        _require(
            bool(args.replay_env) == (args.replay_samples > 0),
            "--replay-env and positive --replay-samples must be provided together",
        )
        report = validate_rlinf_lerobot_dataset(
            args.root,
            expected_fps=args.expected_fps,
            expected_action_dim=args.expected_action_dim,
            expected_camera=args.expected_camera,
            strict_transition_alignment=args.strict_transition_alignment,
        )
        if args.replay_env:
            report["replay"] = replay_rlinf_lerobot_dataset(
                args.root,
                replay_env=args.replay_env,
                replay_samples=args.replay_samples,
            )
    else:
        report = validate_dataset(args.root)
    output = json.dumps(report, indent=2) + "\n"
    output_path = args.output or args.report
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
