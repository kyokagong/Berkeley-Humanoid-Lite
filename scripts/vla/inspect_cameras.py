"""Render and validate the chest RGB-D stream used by the Berkeley VLA."""

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, default=Path("outputs/vla/cameras"))
parser.add_argument("--task", choices=("reach", "push"), default="reach")
parser.add_argument("--randomization-profile", choices=("baseline", "formal", "heldout"), default="baseline")
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--seed-count", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu", enable_cameras=True)
args = parser.parse_args()
simulation_app = AppLauncher(args).app


import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import berkeley_humanoid_lite.tasks  # noqa: F401, E402
from berkeley_humanoid_lite.tasks.manipulation.contracts import (  # noqa: E402
    CAMERA_NAMES,
    CHEST_CAMERA_SENSOR,
    DEPTH_DATA_TYPE,
    depth_quality,
    encode_depth_mm,
    project_points_ros,
)
from berkeley_humanoid_lite.tasks.manipulation.config.berkeley.env_cfg import (  # noqa: E402
    BerkeleyFixedHandPushEnvCfg,
    BerkeleyFixedHandReachEnvCfg,
)
from scripts.vla.collect_lerobot import TASK_IDS, apply_capture_profile  # noqa: E402
from isaaclab.utils.math import combine_frame_transforms  # noqa: E402


DEPTH_MIN_M = 0.1
DEPTH_MAX_M = 3.0
IMAGE_MARGIN_PX = 8.0
WORKSPACE_DEPTH_ROWS = slice(70, 155)
WORKSPACE_DEPTH_COLUMNS = slice(40, 184)


def _depth_preview(depth: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth) & (depth >= DEPTH_MIN_M) & (depth <= DEPTH_MAX_M)
    preview = np.zeros(depth.shape, dtype=np.uint8)
    preview[valid] = np.round(
        (1.0 - (depth[valid] - DEPTH_MIN_M) / (DEPTH_MAX_M - DEPTH_MIN_M)) * 255.0
    ).astype(np.uint8)
    return preview


def _task_keypoints(unwrapped, task: str) -> tuple[list[str], torch.Tensor]:
    robot = unwrapped.scene["robot"]
    hand_ids = [
        robot.find_bodies(name)[0][0]
        for name in ("arm_left_hand_link", "arm_right_hand_link")
    ]
    names = ["hand_left", "hand_right"]
    points = [robot.data.body_pos_w[0, hand_id] for hand_id in hand_ids]
    if task == "reach":
        left_root = unwrapped.command_manager.get_command("left_ee_pose")[:, :3]
        right_root = unwrapped.command_manager.get_command("right_ee_pose")[:, :3]
        for name, target_root in (("target_left", left_root), ("target_right", right_root)):
            target_world, _ = combine_frame_transforms(
                robot.data.root_pos_w,
                robot.data.root_quat_w,
                target_root,
            )
            names.append(name)
            points.append(target_world[0])
    else:
        target_left_position, _ = unwrapped.scene["target_left"].get_world_poses()
        target_right_position, _ = unwrapped.scene["target_right"].get_world_poses()
        names.extend(["object", "target_left", "target_right"])
        points.extend(
            [
                unwrapped.scene["object"].data.root_pos_w[0],
                target_left_position[0],
                target_right_position[0],
            ]
        )
    return names, torch.stack(points)


def main() -> None:
    if args.seed_count < 1:
        raise ValueError("--seed-count must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite camera inspection: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cfg = BerkeleyFixedHandReachEnvCfg() if args.task == "reach" else BerkeleyFixedHandPushEnvCfg()
    apply_capture_profile(cfg, task=args.task, profile=args.randomization_profile)
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    env = gym.make(TASK_IDS[args.task], cfg=cfg)
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    arm_ids = unwrapped.action_manager.get_term("arm_action")._joint_ids
    seed_reports = []
    all_issues = []

    for seed_index in range(args.seed_count):
        seed = args.seed + seed_index
        observations, _ = env.reset(seed=seed)
        action = robot.data.default_joint_pos[:, arm_ids].to(torch.float32)
        for _ in range(3):
            observations, _, _, _, _ = env.step(action)

        policy = observations["policy"]
        state = policy["state"]
        if state.shape != (1, 10) or state.dtype != torch.float32 or not torch.isfinite(state).all():
            raise RuntimeError(f"invalid arm state contract: shape={tuple(state.shape)}, dtype={state.dtype}")

        seed_issues = []
        image = policy[CAMERA_NAMES[0]]
        if image.shape != (1, 224, 224, 3) or image.dtype != torch.uint8:
            raise RuntimeError(f"camera_top violates RGB contract: shape={tuple(image.shape)}, dtype={image.dtype}")
        image_np = image[0].cpu().numpy()
        channel_variance = image_np.reshape(-1, 3).var(axis=0).tolist()
        nonzero_fraction = float((image_np != 0).any(axis=-1).mean())
        if min(channel_variance) < 1.0 or nonzero_fraction < 0.05:
            seed_issues.append(
                f"camera_top looks blank: channel_variance={channel_variance}, nonzero_fraction={nonzero_fraction}"
            )

        sensor = unwrapped.scene.sensors[CHEST_CAMERA_SENSOR]
        depth = sensor.data.output[DEPTH_DATA_TYPE]
        if depth.shape != (1, 224, 224, 1) or depth.dtype != torch.float32:
            raise RuntimeError(f"invalid chest depth tensor: shape={tuple(depth.shape)}, dtype={depth.dtype}")
        quality = {
            name: float(value)
            for name, value in depth_quality(depth, min_m=DEPTH_MIN_M, max_m=DEPTH_MAX_M).items()
        }
        workspace_quality = {
            name: float(value)
            for name, value in depth_quality(
                depth[:, WORKSPACE_DEPTH_ROWS, WORKSPACE_DEPTH_COLUMNS, :],
                min_m=DEPTH_MIN_M,
                max_m=DEPTH_MAX_M,
            ).items()
        }
        minimum_workspace_depth_fraction = 0.95 if args.task == "push" else 0.20
        if workspace_quality["valid_fraction"] < minimum_workspace_depth_fraction:
            seed_issues.append(
                "workspace depth valid fraction "
                f"{workspace_quality['valid_fraction']:.4f} is below "
                f"{minimum_workspace_depth_fraction:.2f}"
            )

        keypoint_names, keypoints_world = _task_keypoints(unwrapped, args.task)
        pixels, in_front = project_points_ros(
            keypoints_world,
            camera_position_world=sensor.data.pos_w[0],
            camera_quaternion_world_ros=sensor.data.quat_w_ros[0],
            intrinsics=sensor.data.intrinsic_matrices[0],
        )
        in_frame = (
            in_front
            & (pixels[:, 0] >= IMAGE_MARGIN_PX)
            & (pixels[:, 0] < 224.0 - IMAGE_MARGIN_PX)
            & (pixels[:, 1] >= IMAGE_MARGIN_PX)
            & (pixels[:, 1] < 224.0 - IMAGE_MARGIN_PX)
        )
        projected = {}
        for name, point, pixel, visible in zip(
            keypoint_names,
            keypoints_world,
            pixels,
            in_frame,
            strict=True,
        ):
            projected[name] = {
                "world": point.cpu().tolist(),
                "pixel": pixel.cpu().tolist(),
                "inside_margin": bool(visible),
            }
            if not visible:
                seed_issues.append(f"{name} projects outside the {IMAGE_MARGIN_PX:.0f}px image margin")

        save_sample = seed_index == 0 or bool(seed_issues)
        sample_paths = {}
        if save_sample:
            sample_dir = args.output_dir / "samples" / f"seed_{seed}"
            sample_dir.mkdir(parents=True, exist_ok=True)
            rgb_path = sample_dir / "camera_top.png"
            depth_path = sample_dir / "camera_chest_depth_mm.png"
            preview_path = sample_dir / "camera_chest_depth_preview.png"
            Image.fromarray(image_np, mode="RGB").save(rgb_path)
            depth_mm = encode_depth_mm(depth, min_m=DEPTH_MIN_M, max_m=DEPTH_MAX_M)[
                0, ..., 0
            ].cpu().numpy()
            depth_m = depth[0, ..., 0].cpu().numpy()
            Image.fromarray(depth_mm, mode="I;16").save(depth_path)
            Image.fromarray(_depth_preview(depth_m), mode="L").save(preview_path)
            sample_paths = {
                "rgb": str(rgb_path),
                "depth_mm": str(depth_path),
                "depth_preview": str(preview_path),
            }

        seed_reports.append(
            {
                "seed": seed,
                "passed": not seed_issues,
                "issues": seed_issues,
                "rgb_channel_variance": channel_variance,
                "rgb_nonzero_fraction": nonzero_fraction,
                "depth_quality": quality,
                "workspace_depth_quality": workspace_quality,
                "minimum_workspace_depth_fraction": minimum_workspace_depth_fraction,
                "projected_keypoints": projected,
                "sample_paths": sample_paths,
            }
        )
        all_issues.extend(f"seed {seed}: {issue}" for issue in seed_issues)

    sensor = unwrapped.scene.sensors[CHEST_CAMERA_SENSOR]
    result = {
        "passed": not all_issues,
        "issues": all_issues,
        "task": args.task,
        "randomization_profile": args.randomization_profile,
        "seed": args.seed,
        "seed_count": args.seed_count,
        "camera_names": list(CAMERA_NAMES),
        "sensor_name": CHEST_CAMERA_SENSOR,
        "depth_data_type": DEPTH_DATA_TYPE,
        "depth_encoding": "uint16_png_mm",
        "depth_scale_m": 0.001,
        "depth_invalid_value": 0,
        "depth_min_m": DEPTH_MIN_M,
        "depth_max_m": DEPTH_MAX_M,
        "workspace_depth_roi": {
            "rows": [WORKSPACE_DEPTH_ROWS.start, WORKSPACE_DEPTH_ROWS.stop],
            "columns": [WORKSPACE_DEPTH_COLUMNS.start, WORKSPACE_DEPTH_COLUMNS.stop],
        },
        "image_margin_px": IMAGE_MARGIN_PX,
        "intrinsic_matrix": sensor.data.intrinsic_matrices[0].cpu().tolist(),
        "position_world": sensor.data.pos_w[0].cpu().tolist(),
        "quaternion_world_ros": sensor.data.quat_w_ros[0].cpu().tolist(),
        "seeds": seed_reports,
    }
    (args.output_dir / "inspection.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    env.close()
    if all_issues:
        raise RuntimeError("; ".join(all_issues))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
