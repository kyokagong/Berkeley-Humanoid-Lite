"""Capture real Isaac expert episodes and export them with the official LeRobot v3 writer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

from berkeley_humanoid_lite.capture_profiles import apply_capture_profile


CAMERA_NAMES = ("camera_top",)
DEPTH_DIR_NAME = "camera_chest_depth"
DEPTH_MIN_M = 0.1
DEPTH_MAX_M = 3.0
DEPTH_SCALE_M = 0.001
DEPTH_INVALID_VALUE = 0
WORKSPACE_DEPTH_ROWS = slice(70, 155)
WORKSPACE_DEPTH_COLUMNS = slice(40, 184)
TRAJECTORY_LIMITS = {
    "state_velocity": 2.0,
    "state_acceleration": 8.0,
    "state_jerk": 150.0,
    "action_velocity": 2.0,
    "action_acceleration": 25.0,
    "action_jerk": 500.0,
}
TASK_IDS = {
    "reach": "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0",
    "push": "Isaac-Berkeley-Humanoid-Lite-FixedHand-Push-v0",
}
REACH_CAPTURE_MODES = (
    "standard",
    "far",
    "terminal_correction",
    "overshoot_recovery",
    "action_clip_recovery",
)
DELAYED_REACH_CAPTURE_MODES = (
    "terminal_correction",
    "overshoot_recovery",
    "action_clip_recovery",
)


class ReachCaptureController:
    """Prepare real far/terminal/recovery states before recording expert actions."""

    def __init__(
        self,
        mode: str,
        *,
        initial_distance_min: float | None = None,
        initial_distance_max: float | None = None,
        terminal_start_max: float = 0.08,
        overshoot_offset: float = 0.06,
        action_clip_max_delta: float = 0.08,
        action_clip_request_delta: float = 0.20,
    ) -> None:
        if mode not in REACH_CAPTURE_MODES:
            raise ValueError(f"unsupported Reach capture mode: {mode}")
        default_min = 0.12 if mode == "far" else (0.08 if mode != "standard" else 0.0)
        default_max = 0.15 if mode != "standard" else float("inf")
        self.mode = mode
        self.initial_distance_min = default_min if initial_distance_min is None else initial_distance_min
        self.initial_distance_max = default_max if initial_distance_max is None else initial_distance_max
        self.terminal_start_max = terminal_start_max
        self.overshoot_offset = overshoot_offset
        self.action_clip_max_delta = action_clip_max_delta
        self.action_clip_request_delta = action_clip_request_delta
        if not 0 <= self.initial_distance_min < self.initial_distance_max:
            raise ValueError("initial Reach distance bounds must be increasing and non-negative")
        if not 0.04 < terminal_start_max <= 0.10:
            raise ValueError("terminal correction must start between 0.04 m and 0.10 m")
        if not 0.01 <= overshoot_offset <= 0.08:
            raise ValueError("overshoot offset must be in [0.01, 0.08] m")
        if not 0 < action_clip_max_delta < action_clip_request_delta:
            raise ValueError("action clip request delta must exceed the positive max delta")
        self.reset()

    def reset(self) -> None:
        self.phase = "record" if self.mode in {"standard", "far"} else "approach"
        self.recording = self.phase == "record"
        self.initial_distance = None
        self.recording_start_distance = None
        self.recording_start_trace_index = 0 if self.recording else None
        self.distance_trace = []
        self.overshoot_target = None
        self.overshoot_direction = None
        self.overshoot_steps = 0
        self.overshoot_crossing_projection = None
        self.overshoot_recording_projection = None
        self.overshoot_min_distance_before_recording = None
        self.action_clip_reference_distance = None
        self.action_clip_steps = 0
        self.action_clip_values = 0
        self.action_clip_max_requested_delta = 0.0
        self.action_clip_max_applied_delta = 0.0
        self.recording_command_reinitialized = False
        self.recording_initial_max_action_delta = None
        self.success_counter = 0

    def initialize(self, distance: float) -> bool:
        self.initial_distance = distance
        accepted = self.initial_distance_min <= distance <= self.initial_distance_max
        if accepted and self.recording:
            self.recording_start_distance = distance
            self.recording_start_trace_index = 0
        return accepted

    def control_target(self, hand_position, true_target):
        import torch

        distance = float(torch.linalg.vector_norm(true_target - hand_position))
        self.distance_trace.append(distance)
        if self.mode == "terminal_correction" and self.phase == "approach":
            if 0.04 <= distance <= self.terminal_start_max:
                self.phase = "record"
                self.recording = True
                self.recording_start_distance = distance
                self.recording_start_trace_index = len(self.distance_trace) - 1
            return true_target

        if self.mode == "overshoot_recovery":
            if self.phase == "approach" and distance <= 0.06:
                direction = true_target - hand_position
                direction = direction / torch.linalg.vector_norm(direction).clamp(min=1.0e-6)
                self.overshoot_direction = direction
                self.overshoot_target = true_target + direction * self.overshoot_offset
                self.phase = "overshoot"
            if self.phase == "overshoot":
                self.overshoot_steps += 1
                projection = float(torch.dot(hand_position - true_target, self.overshoot_direction))
                if projection >= 0.01:
                    lateral = torch.cross(
                        self.overshoot_direction,
                        torch.tensor(
                            [0.0, 0.0, 1.0],
                            dtype=hand_position.dtype,
                            device=hand_position.device,
                        ),
                        dim=0,
                    )
                    if torch.linalg.vector_norm(lateral) < 1.0e-6:
                        lateral = torch.cross(
                            self.overshoot_direction,
                            torch.tensor(
                                [0.0, 1.0, 0.0],
                                dtype=hand_position.dtype,
                                device=hand_position.device,
                            ),
                            dim=0,
                        )
                    lateral = lateral / torch.linalg.vector_norm(lateral).clamp(min=1.0e-6)
                    self.overshoot_crossing_projection = projection
                    self.overshoot_target = (
                        true_target
                        + self.overshoot_direction * 0.02
                        + lateral * self.overshoot_offset
                    )
                    self.phase = "overshoot_deviation"
                return self.overshoot_target
            if self.phase == "overshoot_deviation":
                self.overshoot_steps += 1
                projection = float(torch.dot(hand_position - true_target, self.overshoot_direction))
                minimum_distance = min(self.distance_trace)
                if distance >= 0.05 and distance > minimum_distance + 0.02:
                    self.phase = "record"
                    self.recording = True
                    self.recording_start_distance = distance
                    self.recording_start_trace_index = len(self.distance_trace) - 1
                    self.overshoot_recording_projection = projection
                    self.overshoot_min_distance_before_recording = minimum_distance
                    return true_target
                return self.overshoot_target

        if self.mode == "action_clip_recovery":
            if self.phase == "approach" and distance <= 0.07:
                self.phase = "action_clip"
                self.action_clip_reference_distance = distance
            if self.phase == "action_clip":
                if distance >= self.action_clip_reference_distance + 0.005:
                    self.phase = "record"
                    self.recording = True
                    self.recording_start_distance = distance
                    self.recording_start_trace_index = len(self.distance_trace) - 1
                elif self.action_clip_steps >= 20:
                    self.phase = "failed"
                return true_target
        return true_target

    @property
    def action_clip_active(self) -> bool:
        return self.mode == "action_clip_recovery" and self.phase == "action_clip"

    @property
    def overshoot_active(self) -> bool:
        return self.mode == "overshoot_recovery" and self.phase in {
            "overshoot",
            "overshoot_deviation",
        }

    @property
    def overshoot_deviation_active(self) -> bool:
        return self.mode == "overshoot_recovery" and self.phase == "overshoot_deviation"

    def record_action_clip(self, requested_delta, applied_delta) -> None:
        import torch

        self.action_clip_steps += 1
        self.action_clip_values += int(
            (torch.abs(applied_delta - requested_delta) > 1.0e-6).sum()
        )
        self.action_clip_max_requested_delta = max(
            self.action_clip_max_requested_delta,
            float(torch.abs(requested_delta).max()),
        )
        self.action_clip_max_applied_delta = max(
            self.action_clip_max_applied_delta,
            float(torch.abs(applied_delta).max()),
        )

    def record_command_reinitialization(self, initial_max_action_delta: float) -> None:
        if self.mode not in DELAYED_REACH_CAPTURE_MODES or not self.recording:
            raise RuntimeError("command reinitialization is only valid when delayed Reach recording starts")
        if self.recording_command_reinitialized:
            raise RuntimeError("recording command was reinitialized more than once")
        self.recording_command_reinitialized = True
        self.recording_initial_max_action_delta = initial_max_action_delta

    def update_success(self, distance: float, *, threshold: float = 0.04, hold_steps: int = 3) -> bool:
        if not self.recording:
            self.success_counter = 0
            return False
        self.success_counter = self.success_counter + 1 if distance < threshold else 0
        return self.success_counter >= hold_steps

    def report(self) -> dict:
        return {
            "mode": self.mode,
            "initial_distance_m": self.initial_distance,
            "recording_start_distance_m": self.recording_start_distance,
            "pre_roll_steps": self.recording_start_trace_index,
            "distance_trace_m": self.distance_trace,
            "overshoot_offset_m": self.overshoot_offset if self.mode == "overshoot_recovery" else None,
            "overshoot_crossing_projection_m": self.overshoot_crossing_projection,
            "overshoot_recording_projection_m": self.overshoot_recording_projection,
            "overshoot_min_distance_before_recording_m": self.overshoot_min_distance_before_recording,
            "overshoot_control": (
                "bounded_dls_cross_then_joint_gradient"
                if self.mode == "overshoot_recovery"
                else None
            ),
            "action_clip_reference_distance_m": self.action_clip_reference_distance,
            "action_clip_steps": self.action_clip_steps,
            "action_clip_values": self.action_clip_values,
            "action_clip_max_delta_rad": (
                self.action_clip_max_delta if self.mode == "action_clip_recovery" else None
            ),
            "action_clip_request_delta_rad": (
                self.action_clip_request_delta if self.mode == "action_clip_recovery" else None
            ),
            "action_clip_max_requested_delta_rad": self.action_clip_max_requested_delta,
            "action_clip_max_applied_delta_rad": self.action_clip_max_applied_delta,
            "recording_command_contract": "state_aligned_jerk_limited_v1",
            "recording_command_reinitialized": self.recording_command_reinitialized,
            "recording_initial_max_action_delta_rad": self.recording_initial_max_action_delta,
        }


def capture_seed(task: str, seed_base: int, attempt: int) -> int:
    if task not in TASK_IDS or attempt < 1:
        raise ValueError(f"invalid capture seed inputs: task={task}, attempt={attempt}")
    return seed_base + (1_000_000 if task == "push" else 0) + attempt - 1


def episode_source_id(dataset_role: str, task: str, seed: int) -> str:
    return f"{dataset_role}:{task}:seed:{seed}"


def camera_calibration_manifest(root: Path) -> dict:
    """Validate and hash the frozen four-profile chest-camera inspection evidence."""
    root = Path(root)
    reports = sorted(root.glob("*/inspection.json"))
    if len(reports) != 4:
        raise FileNotFoundError(f"expected four camera inspection reports under {root}, got {len(reports)}")
    digest = hashlib.sha256()
    seed_count = 0
    for path in reports:
        payload = path.read_bytes()
        report = json.loads(payload)
        if not report.get("passed") or report.get("issues"):
            raise ValueError(f"camera calibration did not pass: {path}")
        seed_count += int(report["seed_count"])
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(payload)
    if seed_count != 100:
        raise ValueError(f"camera calibration must cover 100 seeds, got {seed_count}")
    return {
        "version": root.parent.name,
        "root": str(root.resolve()),
        "profiles": len(reports),
        "seed_count": seed_count,
        "sha256": digest.hexdigest(),
    }


def trajectory_derivative_report(state, action, *, fps: int = 20) -> dict:
    """Apply the offline trajectory gate before accepting a successful episode."""
    import numpy as np

    def maxima(values) -> tuple[float, float, float]:
        velocity = np.diff(values, axis=0) * fps
        acceleration = np.diff(velocity, axis=0) * fps
        jerk = np.diff(acceleration, axis=0) * fps
        maximum = lambda array: float(np.max(np.abs(array))) if array.size else 0.0
        return maximum(velocity), maximum(acceleration), maximum(jerk)

    state_velocity, state_acceleration, state_jerk = maxima(state)
    action_velocity, action_acceleration, action_jerk = maxima(action)
    report = {
        "state_velocity": state_velocity,
        "state_acceleration": state_acceleration,
        "state_jerk": state_jerk,
        "action_velocity": action_velocity,
        "action_acceleration": action_acceleration,
        "action_jerk": action_jerk,
    }
    report["passed"] = all(report[name] <= limit for name, limit in TRAJECTORY_LIMITS.items())
    return report


def split_both_task_arguments(argv: list[str]) -> list[list[str]] | None:
    """Keep each Isaac environment type in its own process."""
    arguments = list(argv)
    if "--task" in arguments:
        index = arguments.index("--task") + 1
        if index >= len(arguments) or arguments[index] != "both":
            return None
        return [
            arguments[:index] + [task] + arguments[index + 1 :]
            for task in ("reach", "push")
        ]
    return [
        arguments + ["--task", task]
        for task in ("reach", "push")
    ]


def build_capture_subprocess_command(python: str, argv: list[str]) -> list[str]:
    return [python, *argv]


def _export_lerobot() -> None:
    parser = argparse.ArgumentParser(description="Export real raw Isaac episodes to LeRobot v3.")
    parser.add_argument("export", nargs="?")
    parser.add_argument("--raw-root", type=Path, action="append")
    parser.add_argument("--output", type=Path, default=Path("outputs/vla/datasets/lerobot_v3"))
    parser.add_argument("--repo-id", default="local/berkeley_humanoid_lite_vla")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", "/tmp/berkeley-humanoid-lite-hf-cache")

    import numpy as np
    from PIL import Image
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing LeRobot dataset: {args.output}")
    raw_roots = args.raw_root or [Path("outputs/vla/datasets/raw")]
    episode_dirs = sorted(
        episode_dir
        for raw_root in raw_roots
        for episode_dir in raw_root.glob("*/episode_*")
    )
    if not episode_dirs:
        raise FileNotFoundError(f"no real raw episodes under {args.raw_root}")

    vector_names = [f"joint_{index}" for index in range(10)]
    features = {
        "observation.state": {"dtype": "float32", "shape": (10,), "names": vector_names},
        "action": {"dtype": "float32", "shape": (10,), "names": vector_names},
        "next.done": {"dtype": "bool", "shape": (1,), "names": None},
        "next.success": {"dtype": "bool", "shape": (1,), "names": None},
    }
    for camera in CAMERA_NAMES:
        features[f"observation.images.{camera}"] = {
            "dtype": "video",
            "shape": (224, 224, 3),
            "names": ["height", "width", "channels"],
        }

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=args.output,
        fps=20,
        robot_type="berkeley_humanoid_lite_fixed_hand",
        features=features,
        use_videos=True,
        image_writer_threads=4,
    )
    for episode_dir in episode_dirs:
        metadata = json.loads((episode_dir / "metadata.json").read_text())
        data = np.load(episode_dir / "data.npz")
        for frame_index in range(len(data["action"])):
            frame = {
                "observation.state": data["state"][frame_index],
                "action": data["action"][frame_index],
                "next.done": np.asarray([data["done"][frame_index]], dtype=np.bool_),
                "next.success": np.asarray([data["success"][frame_index]], dtype=np.bool_),
                "task": metadata["instruction"],
            }
            for camera in CAMERA_NAMES:
                frame[f"observation.images.{camera}"] = np.asarray(
                    Image.open(episode_dir / camera / f"{frame_index:06d}.png").convert("RGB")
                )
            dataset.add_frame(frame)
        dataset.save_episode()
    dataset.finalize()

    loaded = LeRobotDataset(args.repo_id, root=args.output)
    result = {
        "format": "LeRobotDataset v3.0",
        "repo_id": args.repo_id,
        "episodes": loaded.num_episodes,
        "frames": loaded.num_frames,
        "fps": loaded.fps,
        "features": loaded.features,
        "depth_sidecar": {
            "raw_roots": [str(path) for path in raw_roots],
            "directory": DEPTH_DIR_NAME,
            "encoding": "uint16_png_mm",
            "scale_m": DEPTH_SCALE_M,
            "invalid_value": DEPTH_INVALID_VALUE,
        },
    }
    (args.output / "berkeley_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def _capture_raw() -> None:
    import torch
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Capture real Isaac expert episodes.")
    parser.add_argument("--task", choices=("reach", "push", "both"), default="both")
    parser.add_argument("--episodes-per-task", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("outputs/vla/datasets/raw"))
    parser.add_argument("--seed-base", type=int, default=100)
    parser.add_argument(
        "--camera-calibration",
        type=Path,
        default=Path("outputs/vla/cameras/chest_rgbd_v3/calibration"),
    )
    parser.add_argument(
        "--dataset-role",
        choices=("overfit", "formal_train", "held_out"),
        default="overfit",
    )
    parser.add_argument(
        "--randomization-profile",
        choices=("baseline", "formal", "heldout"),
        default="baseline",
    )
    parser.add_argument(
        "--reach-capture-mode",
        choices=REACH_CAPTURE_MODES,
        default="standard",
    )
    parser.add_argument("--reach-initial-distance-min", type=float)
    parser.add_argument("--reach-initial-distance-max", type=float)
    parser.add_argument("--reach-terminal-start-max", type=float, default=0.08)
    parser.add_argument("--reach-overshoot-offset", type=float, default=0.06)
    parser.add_argument("--reach-action-clip-max-delta", type=float, default=0.08)
    parser.add_argument("--reach-action-clip-request-delta", type=float, default=0.20)
    parser.add_argument("--balance-target-hand", action="store_true")
    parser.add_argument("--target-hand", choices=("auto", "left", "right"), default="auto")
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(device="cpu", enable_cameras=True)
    args = parser.parse_args()
    simulation_app = AppLauncher(args).app

    try:
        import gymnasium as gym
        import numpy as np
        from PIL import Image

        import berkeley_humanoid_lite.tasks  # noqa: F401
        from isaaclab.utils.math import combine_frame_transforms

        from berkeley_humanoid_lite.tasks.manipulation.config.berkeley.env_cfg import (
            BerkeleyFixedHandPushEnvCfg,
            BerkeleyFixedHandReachEnvCfg,
        )
        from berkeley_humanoid_lite.tasks.manipulation.contracts import (
            ARM_JOINT_NAMES,
            CHEST_CAMERA_SENSOR,
            DEPTH_DATA_TYPE,
            clip_arm_targets,
            encode_depth_mm,
        )
        from scripts.vla.scripted_expert import damped_least_squares_targets, jerk_limited_targets

        if args.episodes_per_task < 1:
            raise ValueError("--episodes-per-task must be positive")
        if args.seed_base < 0:
            raise ValueError("--seed-base must be non-negative")
        if args.task != "reach" and args.reach_capture_mode != "standard":
            raise ValueError("non-standard --reach-capture-mode requires --task reach")
        if args.balance_target_hand and args.episodes_per_task < 2:
            raise ValueError("--balance-target-hand requires at least two episodes")
        if args.balance_target_hand and args.target_hand != "auto":
            raise ValueError("--balance-target-hand and fixed --target-hand are mutually exclusive")
        tasks = ("reach", "push") if args.task == "both" else (args.task,)
        args.output.mkdir(parents=True, exist_ok=True)
        camera_calibration = camera_calibration_manifest(args.camera_calibration)
        all_episodes = []

        for task in tasks:
            cfg = BerkeleyFixedHandReachEnvCfg() if task == "reach" else BerkeleyFixedHandPushEnvCfg()
            apply_capture_profile(cfg, task=task, profile=args.randomization_profile)
            if task == "reach" and args.reach_capture_mode in {
                "terminal_correction",
                "overshoot_recovery",
                "action_clip_recovery",
            }:
                cfg.terminations.success.params["hold_steps"] = 1000
                cfg.episode_length_s = 16.0
            cfg.scene.num_envs = 1
            cfg.sim.device = args.device
            env = gym.make(TASK_IDS[task], cfg=cfg)
            attempts = 1
            current_seed = capture_seed(task, args.seed_base, attempts)
            observations, _ = env.reset(seed=current_seed)
            unwrapped = env.unwrapped
            robot = unwrapped.scene["robot"]
            chest_camera = unwrapped.scene.sensors[CHEST_CAMERA_SENSOR]
            joint_ids = robot.find_joints(list(ARM_JOINT_NAMES), preserve_order=True)[0]
            command_position = robot.data.joint_pos[:, joint_ids].clone()
            command_velocity = torch.zeros_like(command_position)
            command_acceleration = torch.zeros_like(command_position)
            body_ids = [
                robot.find_bodies(name)[0][0]
                for name in ("arm_left_hand_link", "arm_right_hand_link")
            ]
            jacobian_body_ids = [
                body_id - 1 if robot.is_fixed_base else body_id for body_id in body_ids
            ]
            push_phase = torch.zeros(1, dtype=torch.long, device=unwrapped.device)
            reach_controller = (
                ReachCaptureController(
                    args.reach_capture_mode,
                    initial_distance_min=args.reach_initial_distance_min,
                    initial_distance_max=args.reach_initial_distance_max,
                    terminal_start_max=args.reach_terminal_start_max,
                    overshoot_offset=args.reach_overshoot_offset,
                    action_clip_max_delta=args.reach_action_clip_max_delta,
                    action_clip_request_delta=args.reach_action_clip_request_delta,
                )
                if task == "reach"
                else None
            )
            episode_frames = []
            episode_side = int(unwrapped.target_hand_index[0])
            side_successes = [0, 0]
            side_quotas = [
                (args.episodes_per_task + 1) // 2,
                args.episodes_per_task // 2,
            ]
            episode_initialized = False
            successes = 0
            episode_steps = 0
            max_attempts = args.episodes_per_task * (
                50 if args.reach_capture_mode != "standard" or args.balance_target_hand else 4
            )

            while successes < args.episodes_per_task:
                if attempts > max_attempts:
                    raise RuntimeError(f"too many failed {task} capture attempts")
                policy = observations["policy"]
                for camera in CAMERA_NAMES:
                    image = policy[camera]
                    if image.shape != (1, 224, 224, 3) or image.dtype != torch.uint8:
                        raise RuntimeError(f"invalid {camera} tensor: {image.shape}, {image.dtype}")
                    if torch.var(image[0].float(), dim=(0, 1)).min() < 1.0:
                        raise RuntimeError(f"black or constant frame from {camera}")
                depth = chest_camera.data.output[DEPTH_DATA_TYPE]
                if depth.shape != (1, 224, 224, 1) or depth.dtype != torch.float32:
                    raise RuntimeError(f"invalid chest depth tensor: {depth.shape}, {depth.dtype}")
                depth_mm = encode_depth_mm(depth, min_m=DEPTH_MIN_M, max_m=DEPTH_MAX_M)[
                    0, ..., 0
                ].cpu().numpy()
                workspace_valid_fraction = float(
                    (
                        depth_mm[
                            WORKSPACE_DEPTH_ROWS,
                            WORKSPACE_DEPTH_COLUMNS,
                        ]
                        != DEPTH_INVALID_VALUE
                    ).mean()
                )
                minimum_depth_fraction = 0.95 if task == "push" else 0.20
                if workspace_valid_fraction < minimum_depth_fraction:
                    raise RuntimeError(
                        f"workspace depth valid fraction {workspace_valid_fraction:.4f} "
                        f"is below {minimum_depth_fraction:.2f}"
                    )

                joint_position = robot.data.joint_pos[:, joint_ids]
                hand_position = robot.data.body_pos_w[:, body_ids]
                full_jacobian = robot.root_physx_view.get_jacobians()
                position_jacobian = torch.stack(
                    [
                        full_jacobian[:, body_id, :3, :][:, :, joint_ids]
                        for body_id in jacobian_body_ids
                    ],
                    dim=1,
                )
                if task == "reach":
                    left_target = unwrapped.command_manager.get_command("left_ee_pose")[:, :3]
                    right_target = unwrapped.command_manager.get_command("right_ee_pose")[:, :3]
                    target_root = torch.where(
                        unwrapped.target_hand_index[:, None] == 0,
                        left_target,
                        right_target,
                    )
                    target_position, _ = combine_frame_transforms(
                        robot.data.root_pos_w,
                        robot.data.root_quat_w,
                        target_root,
                    )
                    true_target_position = target_position[0].clone()
                    selected_position = hand_position[0, episode_side]
                    initial_distance = float(
                        torch.linalg.vector_norm(target_position[0] - selected_position)
                    )
                    side_available = (
                        (
                            args.target_hand == "auto"
                            or episode_side == (0 if args.target_hand == "left" else 1)
                        )
                        and (
                            not args.balance_target_hand
                            or side_successes[episode_side] < side_quotas[episode_side]
                        )
                    )
                    if not episode_initialized:
                        if not reach_controller.initialize(initial_distance) or not side_available:
                            attempts += 1
                            current_seed = capture_seed(task, args.seed_base, attempts)
                            observations, _ = env.reset(seed=current_seed)
                            episode_side = int(unwrapped.target_hand_index[0])
                            command_position = robot.data.joint_pos[:, joint_ids].clone()
                            command_velocity.zero_()
                            command_acceleration.zero_()
                            reach_controller.reset()
                            continue
                        episode_initialized = True
                    was_recording = reach_controller.recording
                    target_position = reach_controller.control_target(
                        selected_position,
                        true_target_position,
                    ).unsqueeze(0)
                    recording_started = not was_recording and reach_controller.recording
                    if recording_started:
                        command_position = joint_position.clone()
                        command_velocity.zero_()
                        command_acceleration.zero_()
                    record_frame = reach_controller.recording
                else:
                    recording_started = False
                    record_frame = True
                    position_jacobian[:, :, :, [1, 2, 4, 6, 7, 9]] = 0.0
                    object_position = unwrapped.scene["object"].data.root_pos_w
                    selected_position = hand_position[:, unwrapped.target_hand_index[0]]
                    approach = object_position.clone()
                    approach[:, 0] += 0.085
                    approach[:, 1:] = selected_position[:, 1:]
                    if torch.abs(selected_position[0, 0] - approach[0, 0]) < 0.035:
                        push_phase[0] = 1
                    push = object_position.clone()
                    push[:, 0] -= 0.04
                    push[:, 1:] = selected_position[:, 1:]
                    target_position = torch.where(push_phase[:, None] == 0, approach, push)

                limits = robot.data.soft_joint_pos_limits[:, joint_ids]
                trajectory_lower = limits[..., 0] + 0.05
                trajectory_upper = limits[..., 1] - 0.05
                action = damped_least_squares_targets(
                    joint_position,
                    hand_position,
                    target_position,
                    position_jacobian,
                    unwrapped.target_hand_index,
                    trajectory_lower,
                    trajectory_upper,
                )
                action_clip_active = task == "reach" and reach_controller.action_clip_active
                overshoot_active = task == "reach" and reach_controller.overshoot_active
                overshoot_deviation_active = (
                    task == "reach" and reach_controller.overshoot_deviation_active
                )
                if action_clip_active:
                    away_direction = selected_position - target_position[0]
                    away_direction = away_direction / torch.linalg.vector_norm(
                        away_direction
                    ).clamp(min=1.0e-6)
                    joint_direction = (
                        position_jacobian[0, episode_side].transpose(0, 1) @ away_direction
                    )
                    if episode_side == 0:
                        joint_direction[5:] = 0.0
                    else:
                        joint_direction[:5] = 0.0
                    direction_scale = torch.abs(joint_direction).max()
                    if direction_scale < 1.0e-6:
                        joint_direction.zero_()
                        joint_direction[3 if episode_side == 0 else 8] = 1.0
                        direction_scale = 1.0
                    requested_delta = (
                        joint_direction
                        / direction_scale
                        * reach_controller.action_clip_request_delta
                    ).unsqueeze(0)
                    requested_action = joint_position + requested_delta
                    action = clip_arm_targets(
                        requested_action,
                        joint_position,
                        trajectory_lower,
                        trajectory_upper,
                        max_delta=reach_controller.action_clip_max_delta,
                    )
                    reach_controller.record_action_clip(
                        requested_delta,
                        action - joint_position,
                    )
                elif overshoot_deviation_active:
                    away_direction = selected_position - true_target_position
                    away_direction = away_direction / torch.linalg.vector_norm(
                        away_direction
                    ).clamp(min=1.0e-6)
                    joint_direction = (
                        position_jacobian[0, episode_side].transpose(0, 1) @ away_direction
                    )
                    if episode_side == 0:
                        joint_direction[5:] = 0.0
                    else:
                        joint_direction[:5] = 0.0
                    direction_scale = torch.abs(joint_direction).max()
                    if direction_scale < 1.0e-6:
                        joint_direction.zero_()
                        joint_direction[3 if episode_side == 0 else 8] = 1.0
                        direction_scale = 1.0
                    action = torch.clamp(
                        joint_position
                        + (joint_direction / direction_scale * 0.04).unsqueeze(0),
                        min=trajectory_lower,
                        max=trajectory_upper,
                    )
                default_position = robot.data.default_joint_pos[:, joint_ids]
                if episode_side == 0:
                    action[:, 5:] = default_position[:, 5:]
                else:
                    action[:, :5] = default_position[:, :5]
                if task == "push":
                    action[:, [1, 2, 4, 6, 7, 9]] = default_position[:, [1, 2, 4, 6, 7, 9]]
                if action_clip_active or overshoot_active:
                    command_position = action.clone()
                    command_velocity.zero_()
                    command_acceleration.zero_()
                else:
                    command_position, command_velocity, command_acceleration = jerk_limited_targets(
                        command_position,
                        command_velocity,
                        command_acceleration,
                        action,
                        dt=0.04,
                        max_velocity=0.7,
                        max_acceleration=5.0,
                        max_jerk=50.0,
                        lower=limits[..., 0],
                        upper=limits[..., 1],
                    )
                    action = command_position
                if recording_started:
                    reach_controller.record_command_reinitialization(
                        float(torch.abs(action - joint_position).max())
                    )

                next_observations, _, terminated, truncated, _ = env.step(action)
                episode_steps += 1
                done = bool((terminated | truncated)[0])
                success = bool(unwrapped.termination_manager.get_term("success")[0])
                if task == "reach":
                    success_distance = float(unwrapped._last_reach_success_distance[0])
                    success_on_table = True
                    if args.reach_capture_mode in {
                        "terminal_correction",
                        "overshoot_recovery",
                        "action_clip_recovery",
                    }:
                        success = reach_controller.update_success(success_distance)
                        failure = bool(unwrapped.termination_manager.get_term("failure")[0])
                        done = success or failure or bool(truncated[0])
                else:
                    success_distance = float(unwrapped._last_push_success_distance[0])
                    success_on_table = bool(unwrapped._last_push_object_on_table[0])
                if record_frame:
                    episode_frames.append(
                        {
                            "state": policy["state"][0].cpu().numpy().astype(np.float32),
                            "action": action[0].cpu().numpy().astype(np.float32),
                            "images": {
                                camera: policy[camera][0].cpu().numpy()
                                for camera in CAMERA_NAMES
                            },
                            "depth_mm": depth_mm,
                            "workspace_depth_valid_fraction": workspace_valid_fraction,
                            "done": done,
                            "success": success,
                            "success_distance": success_distance,
                            "success_on_table": success_on_table,
                        }
                    )
                observations = next_observations
                if episode_steps % 10 == 0:
                    print(
                        f"[capture] {task} attempt {attempts}: step {episode_steps}/"
                        f"{unwrapped.max_episode_length}, distance={success_distance:.4f}",
                        flush=True,
                    )

                if done:
                    derivative_report = None
                    if success:
                        derivative_report = trajectory_derivative_report(
                            np.stack([frame["state"] for frame in episode_frames]),
                            np.stack([frame["action"] for frame in episode_frames]),
                        )
                        if not derivative_report["passed"]:
                            success = False
                            print(
                                f"[capture] rejected {task} attempt {attempts}: "
                                f"trajectory derivatives {derivative_report}",
                                flush=True,
                            )
                    if success:
                        task_dir = args.output / task
                        episode_dir = task_dir / f"episode_{successes:06d}"
                        if episode_dir.exists():
                            raise FileExistsError(f"refusing to overwrite {episode_dir}")
                        episode_dir.mkdir(parents=True)
                        for camera in CAMERA_NAMES:
                            (episode_dir / camera).mkdir()
                        (episode_dir / DEPTH_DIR_NAME).mkdir()
                        state = np.stack([frame["state"] for frame in episode_frames])
                        actions = np.stack([frame["action"] for frame in episode_frames])
                        done_values = np.asarray([frame["done"] for frame in episode_frames], dtype=np.bool_)
                        success_values = np.asarray(
                            [frame["success"] for frame in episode_frames], dtype=np.bool_
                        )
                        success_distance = np.asarray(
                            [frame["success_distance"] for frame in episode_frames], dtype=np.float32
                        )
                        success_on_table = np.asarray(
                            [frame["success_on_table"] for frame in episode_frames], dtype=np.bool_
                        )
                        timestamps = np.arange(len(episode_frames), dtype=np.float64) / 20.0
                        np.savez_compressed(
                            episode_dir / "data.npz",
                            state=state,
                            action=actions,
                            timestamp=timestamps,
                            done=done_values,
                            success=success_values,
                            success_distance=success_distance,
                            success_on_table=success_on_table,
                            joint_lower=limits[0, :, 0].cpu().numpy().astype(np.float32),
                            joint_upper=limits[0, :, 1].cpu().numpy().astype(np.float32),
                        )
                        side_name = "left" if episode_side == 0 else "right"
                        instruction = (
                            f"Move the {side_name} hand to the "
                            f"{'red' if episode_side == 0 else 'blue'} target."
                            if task == "reach"
                            else f"Use the {side_name} hand to push the red cube into the green target."
                        )
                        metadata = {
                            "task": task,
                            "instruction": instruction,
                            "target_hand": side_name,
                            "dataset_role": args.dataset_role,
                            "randomization_profile": args.randomization_profile,
                            "capture_seed": current_seed,
                            "episode_source_id": episode_source_id(
                                args.dataset_role, task, current_seed
                            ),
                            "fps": 20,
                            "joint_names": list(ARM_JOINT_NAMES),
                            "frames": len(episode_frames),
                            "source": "real Isaac PhysX scripted expert",
                            "camera_names": list(CAMERA_NAMES),
                            "camera_sensor": CHEST_CAMERA_SENSOR,
                            "camera_parent_link": "base",
                            "camera_intrinsics": chest_camera.data.intrinsic_matrices[0].cpu().tolist(),
                            "camera_extrinsics_parent": {
                                "position": list(cfg.scene.camera_chest.offset.pos),
                                "quaternion": list(cfg.scene.camera_chest.offset.rot),
                                "convention": cfg.scene.camera_chest.offset.convention,
                            },
                            "depth_directory": DEPTH_DIR_NAME,
                            "depth_encoding": "uint16_png_mm",
                            "depth_scale_m": DEPTH_SCALE_M,
                            "depth_invalid_value": DEPTH_INVALID_VALUE,
                            "depth_min_m": DEPTH_MIN_M,
                            "depth_max_m": DEPTH_MAX_M,
                            "workspace_depth_roi": {
                                "rows": [WORKSPACE_DEPTH_ROWS.start, WORKSPACE_DEPTH_ROWS.stop],
                                "columns": [
                                    WORKSPACE_DEPTH_COLUMNS.start,
                                    WORKSPACE_DEPTH_COLUMNS.stop,
                                ],
                            },
                            "camera_calibration": camera_calibration,
                            "trajectory_derivatives": derivative_report,
                            "reach_capture": reach_controller.report() if task == "reach" else None,
                        }
                        (episode_dir / "metadata.json").write_text(
                            json.dumps(metadata, indent=2) + "\n"
                        )
                        for frame_index, frame in enumerate(episode_frames):
                            for camera in CAMERA_NAMES:
                                Image.fromarray(frame["images"][camera], mode="RGB").save(
                                    episode_dir / camera / f"{frame_index:06d}.png"
                                )
                            Image.fromarray(frame["depth_mm"]).save(
                                episode_dir / DEPTH_DIR_NAME / f"{frame_index:06d}.png"
                            )
                        all_episodes.append(str(episode_dir))
                        successes += 1
                        side_successes[episode_side] += 1
                        print(
                            f"[capture] {task} episode {successes}/{args.episodes_per_task}: "
                            f"{len(episode_frames)} frames",
                            flush=True,
                        )
                    episode_frames = []
                    episode_steps = 0
                    episode_initialized = False
                    push_phase[0] = 0
                    if reach_controller is not None:
                        reach_controller.reset()
                    if successes < args.episodes_per_task:
                        attempts += 1
                        current_seed = capture_seed(task, args.seed_base, attempts)
                        observations, _ = env.reset(seed=current_seed)
                        episode_side = int(unwrapped.target_hand_index[0])
                        command_position = robot.data.joint_pos[:, joint_ids].clone()
                        command_velocity.zero_()
                        command_acceleration.zero_()

            env.close()

        joint_manifest = json.loads(Path("outputs/vla/contracts/joint_order.json").read_text())
        completed_episodes = [
            str(path.parent)
            for path in sorted(args.output.glob("*/episode_*/data.npz"))
        ]
        completed_metadata = [
            json.loads((Path(episode) / "metadata.json").read_text())
            for episode in completed_episodes
        ]
        manifest = {
            "format": "real Isaac raw staging for LeRobot v3.0",
            "dataset_role": args.dataset_role,
            "randomization_profile": args.randomization_profile,
            "reach_capture_mode": args.reach_capture_mode,
            "balance_target_hand": args.balance_target_hand,
            "target_hand": args.target_hand,
            "seed_base": args.seed_base,
            "fps": 20,
            "episodes": completed_episodes,
            "episode_sources": [
                metadata["episode_source_id"] for metadata in completed_metadata
            ],
            "episode_count": len(completed_episodes),
            "joint_order_sha256": joint_manifest["sha256"],
            "camera_names": list(CAMERA_NAMES),
            "depth_directory": DEPTH_DIR_NAME,
            "depth_encoding": "uint16_png_mm",
            "depth_scale_m": DEPTH_SCALE_M,
            "depth_invalid_value": DEPTH_INVALID_VALUE,
            "camera_calibration": camera_calibration,
        }
        manifest_bytes = json.dumps(manifest, indent=2).encode()
        manifest["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest, indent=2), flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "export":
        _export_lerobot()
    else:
        split_commands = split_both_task_arguments(sys.argv)
        if split_commands:
            import subprocess

            for command in split_commands:
                subprocess.run(
                    build_capture_subprocess_command(sys.executable, command),
                    check=True,
                )
        else:
            _capture_raw()
