"""Audit fixed-seed Reach targets against the real arm joint workspace."""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial.transform import Rotation


def origin_transform(joint: ET.Element) -> np.ndarray:
    origin = joint.find("origin")
    transform = np.eye(4)
    if origin is not None:
        transform[:3, 3] = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")
        transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    return transform


class UrdfArmKinematics:
    def __init__(self, urdf: Path) -> None:
        root = ET.parse(urdf).getroot()
        self.joints_by_child = {
            joint.find("child").attrib["link"]: joint
            for joint in root.findall("joint")
        }

    def hand_position(self, side: str, joint_positions: dict[str, float]) -> np.ndarray:
        chain = []
        link = f"arm_{side}_hand_link"
        while link != "base":
            joint = self.joints_by_child[link]
            chain.append(joint)
            link = joint.find("parent").attrib["link"]

        transform = np.eye(4)
        for joint in reversed(chain):
            transform = transform @ origin_transform(joint)
            if joint.attrib["type"] != "fixed":
                axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
                rotation = np.eye(4)
                rotation[:3, :3] = Rotation.from_rotvec(
                    axis * joint_positions[joint.attrib["name"]]
                ).as_matrix()
                transform = transform @ rotation
        return transform[:3, 3]


class ReachQualificationContext:
    """Live Isaac and URDF state reused while qualifying many deterministic seeds."""

    def __init__(
        self,
        *,
        env,
        profile: str,
        kinematics: UrdfArmKinematics,
        joint_names: list[str],
        joint_ids: list[int],
        body_ids: list[int],
        joint_limit_margin: float,
    ) -> None:
        self.env = env
        self.profile = profile
        self.kinematics = kinematics
        self.joint_names = joint_names
        self.joint_ids = joint_ids
        self.body_ids = body_ids
        self.joint_limit_margin = joint_limit_margin


def initial_distance_stratum(distance_m: float) -> str:
    """Map the approved Reach start-distance envelope into three fixed strata."""
    if distance_m < 0.08:
        return "near"
    if distance_m < 0.12:
        return "mid"
    return "far"


def solve_target(
    *,
    kinematics: UrdfArmKinematics,
    side: str,
    joint_names: list[str],
    lower: np.ndarray,
    upper: np.ndarray,
    target_root: np.ndarray,
    seed: int,
) -> dict:
    side_slice = slice(0, 5) if side == "left" else slice(5, 10)
    selected_names = joint_names[side_slice]
    bounds = list(zip(lower[side_slice], upper[side_slice], strict=True))

    def objective(values: np.ndarray) -> float:
        position = kinematics.hand_position(side, dict(zip(selected_names, values, strict=True)))
        return float(np.sum(np.square(position - target_root)))

    result = differential_evolution(
        objective,
        bounds,
        seed=seed,
        maxiter=400,
        popsize=20,
        tol=1.0e-10,
        polish=True,
        updating="immediate",
        workers=1,
    )
    return {
        "minimum_distance_m": math.sqrt(float(result.fun)),
        "joint_position": [float(value) for value in result.x],
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "function_evaluations": int(result.nfev),
    }


def capture_seed_candidate(seed: int, profile: str, context: ReachQualificationContext) -> dict[str, object]:
    """Capture one deterministic target and cross-check real Isaac against URDF FK."""
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    if profile != context.profile:
        raise ValueError(f"qualification context profile is {context.profile!r}, got {profile!r}")

    env = context.env
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    env.reset(seed=seed)
    side_index = int(unwrapped.target_hand_index[0])
    side = "left" if side_index == 0 else "right"
    target_root = (
        unwrapped.command_manager.get_command("left_ee_pose" if side == "left" else "right_ee_pose")[0, :3]
        .cpu()
        .numpy()
    )
    root_position = robot.data.root_pos_w[0].cpu().numpy()
    isaac_hand_root = robot.data.body_pos_w[0, context.body_ids[side_index]].cpu().numpy() - root_position
    joint_position = robot.data.joint_pos[0, context.joint_ids].cpu().numpy()
    limits = robot.data.soft_joint_pos_limits[0, context.joint_ids].cpu().numpy()
    urdf_hand_root = context.kinematics.hand_position(
        side,
        dict(zip(context.joint_names, joint_position, strict=True)),
    )
    fk_error = float(np.linalg.norm(urdf_hand_root - isaac_hand_root))
    initial_distance = float(np.linalg.norm(isaac_hand_root - target_root))
    return {
        "seed": seed,
        "profile": profile,
        "side": side,
        "target_root_m": target_root.tolist(),
        "initial_hand_root_m": isaac_hand_root.tolist(),
        "initial_distance_m": initial_distance,
        "initial_distance_stratum": initial_distance_stratum(initial_distance),
        "urdf_isaac_fk_error_m": fk_error,
        "_soft_joint_pos_limits": limits.tolist(),
    }


def solve_seed_candidate(
    candidate: dict[str, object],
    *,
    kinematics: UrdfArmKinematics,
    joint_names: list[str],
    joint_limit_margin: float,
) -> dict[str, object]:
    """Run the fixed global IK qualification for one captured Isaac candidate."""
    side = str(candidate["side"])
    seed = int(candidate["seed"])
    limits = np.asarray(candidate["_soft_joint_pos_limits"])
    lower = limits[:, 0] + joint_limit_margin
    upper = limits[:, 1] - joint_limit_margin
    solved = solve_target(
        kinematics=kinematics,
        side=side,
        joint_names=joint_names,
        lower=lower,
        upper=upper,
        target_root=np.asarray(candidate["target_root_m"]),
        seed=seed,
    )
    side_slice = slice(0, 5) if side == "left" else slice(5, 10)
    solved_position = np.asarray(solved["joint_position"])
    raw_lower = limits[side_slice, 0]
    raw_upper = limits[side_slice, 1]
    minimum_joint_margin = float(np.min(np.minimum(solved_position - raw_lower, raw_upper - solved_position)))
    joint_margin_qualified = minimum_joint_margin + 1.0e-8 >= joint_limit_margin
    qualified = bool(
        solved["minimum_distance_m"] <= 0.025
        and solved["optimizer_success"]
        and candidate["urdf_isaac_fk_error_m"] <= 1.0e-5
        and joint_margin_qualified
    )
    public_candidate = {key: value for key, value in candidate.items() if not key.startswith("_")}
    return {
        **public_candidate,
        "minimum_joint_margin_rad": minimum_joint_margin,
        "joint_margin_qualified": joint_margin_qualified,
        "kinematically_within_success_threshold": solved["minimum_distance_m"] < 0.04,
        "qualified": qualified,
        **solved,
    }


def solve_seed_candidate_from_urdf(
    candidate: dict[str, object],
    urdf: str,
    joint_names: list[str],
    joint_limit_margin: float,
) -> dict[str, object]:
    """Pickle-safe process entry point; each DE instance still uses workers=1."""
    return solve_seed_candidate(
        candidate,
        kinematics=UrdfArmKinematics(Path(urdf)),
        joint_names=joint_names,
        joint_limit_margin=joint_limit_margin,
    )


def qualify_seed(seed: int, profile: str, context: ReachQualificationContext) -> dict[str, object]:
    """Qualify one deterministic Isaac reset against real URDF joint-limited IK."""
    candidate = capture_seed_candidate(seed, profile, context)
    return solve_seed_candidate(
        candidate,
        kinematics=context.kinematics,
        joint_names=context.joint_names,
        joint_limit_margin=context.joint_limit_margin,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--urdf",
        type=Path,
        default=Path(
            "source/berkeley_humanoid_lite_assets/data/robots/berkeley_humanoid/"
            "berkeley_humanoid_lite/urdf/berkeley_humanoid_lite.urdf"
        ),
    )
    parser.add_argument("--seed-base", type=int, default=50000)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--joint-limit-margin", type=float, default=0.05)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/vla/diagnostics/reach_workspace_fixed_seeds.json"),
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes < 1 or args.joint_limit_margin < 0:
        raise ValueError("episodes must be positive and joint-limit-margin must be non-negative")

    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(headless=True, enable_cameras=False, device=args.device).app
    env = None
    try:
        import gymnasium as gym
        import torch

        import berkeley_humanoid_lite.tasks  # noqa: F401
        from berkeley_humanoid_lite.tasks.manipulation.config.berkeley.env_cfg import (
            BerkeleyFixedHandReachEnvCfg,
        )
        from berkeley_humanoid_lite.tasks.manipulation.contracts import ARM_JOINT_NAMES
        from scripts.vla.collect_lerobot import TASK_IDS, apply_capture_profile, capture_seed

        cfg = BerkeleyFixedHandReachEnvCfg()
        apply_capture_profile(cfg, task="reach", profile="heldout")
        cfg.scene.num_envs = 1
        cfg.sim.device = args.device
        cfg.scene.camera_chest = None
        cfg.observations.policy.camera_top = None
        env = gym.make(TASK_IDS["reach"], cfg=cfg)
        unwrapped = env.unwrapped
        robot = unwrapped.scene["robot"]
        joint_names = list(ARM_JOINT_NAMES)
        joint_ids = robot.find_joints(joint_names, preserve_order=True)[0]
        body_ids = [
            robot.find_bodies(name)[0][0]
            for name in ("arm_left_hand_link", "arm_right_hand_link")
        ]
        kinematics = UrdfArmKinematics(args.urdf)
        context = ReachQualificationContext(
            env=env,
            profile="heldout",
            kinematics=kinematics,
            joint_names=joint_names,
            joint_ids=joint_ids,
            body_ids=body_ids,
            joint_limit_margin=args.joint_limit_margin,
        )
        episodes = []

        for episode_index in range(args.episodes):
            seed = capture_seed("reach", args.seed_base, episode_index + 1)
            result = qualify_seed(seed, "heldout", context)
            episodes.append({"episode_index": episode_index, **result})
            print(
                f"[workspace] seed={seed} side={result['side']} "
                f"initial={episodes[-1]['initial_distance_m']:.6f} "
                f"minimum={result['minimum_distance_m']:.6f}",
                flush=True,
            )

        feasible = sum(row["kinematically_within_success_threshold"] for row in episodes)
        report = {
            "kind": "real_urdf_global_reach_workspace_audit",
            "seed_base": args.seed_base,
            "episodes": args.episodes,
            "success_threshold_m": 0.04,
            "joint_limit_margin_rad": args.joint_limit_margin,
            "feasible_episodes": feasible,
            "feasible_rate": feasible / args.episodes,
            "urdf": str(args.urdf.resolve()),
            "solver": {
                "name": "scipy.optimize.differential_evolution",
                "maxiter": 400,
                "popsize": 20,
                "tol": 1.0e-10,
            },
            "episode_results": episodes,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: report[key] for key in report if key != "episode_results"}, indent=2))
    finally:
        if env is not None:
            env.close()
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
