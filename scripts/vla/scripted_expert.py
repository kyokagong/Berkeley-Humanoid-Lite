"""Real Jacobian-based scripted expert for Berkeley fixed-hand Reach."""

from __future__ import annotations

import hashlib
import json
import traceback
from pathlib import Path

import torch

from berkeley_humanoid_lite.expert import (
    QUALIFIED_DLS_DAMPING,
    QUALIFIED_DLS_GAIN,
    QUALIFIED_DLS_NULLSPACE_GAIN,
    QUALIFIED_DLS_ONLY_DISTANCE_M,
    QUALIFIED_DLS_PHASE_STEPS,
    QUALIFIED_JOINT_SAFETY_MARGIN_RAD,
    QUALIFIED_POSTURE_GUIDE_STEPS,
    QUALIFIED_POSTURE_MAX_DELTA_RAD,
    QUALIFIED_POSTURE_SERVO_GAIN,
    blend_qualified_posture_action as _blend_qualified_posture_action,
    damped_least_squares_targets as _damped_least_squares_targets,
    inset_joint_limits,
    integrate_dls_action,
    qualified_posture_blend_for_step,
    qualified_planner_contract,
)


def task_id_for(task: str) -> str:
    """Return the single registered Isaac task id for an expert task."""
    ids = {
        "reach": "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0",
        "push": "Isaac-Berkeley-Humanoid-Lite-FixedHand-Push-v0",
    }
    try:
        return ids[task]
    except KeyError as exc:
        raise ValueError(f"unsupported expert task: {task}") from exc


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def jerk_limited_targets(
    position: torch.Tensor,
    velocity: torch.Tensor,
    acceleration: torch.Tensor,
    desired_position: torch.Tensor,
    *,
    dt: float,
    max_velocity: float,
    max_acceleration: float,
    max_jerk: float,
    lower: torch.Tensor | None = None,
    upper: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance absolute joint targets through a third-order online limiter."""
    if not (position.shape == velocity.shape == acceleration.shape == desired_position.shape):
        raise ValueError("trajectory state and desired_position must have identical shapes")
    if dt <= 0 or min(max_velocity, max_acceleration, max_jerk) <= 0:
        raise ValueError("trajectory limits and dt must be positive")
    if (lower is None) != (upper is None):
        raise ValueError("lower and upper must be provided together")
    if lower is not None and (lower.shape != position.shape or upper.shape != position.shape):
        raise ValueError("joint limits must match trajectory state shape")

    desired_velocity = torch.clamp((desired_position - position) / dt, -max_velocity, max_velocity)
    desired_acceleration = torch.clamp(
        (desired_velocity - velocity) / dt,
        -max_acceleration,
        max_acceleration,
    )
    acceleration = acceleration + torch.clamp(
        desired_acceleration - acceleration,
        -max_jerk * dt,
        max_jerk * dt,
    )
    velocity = torch.clamp(velocity + acceleration * dt, -max_velocity, max_velocity)
    position = position + velocity * dt
    if lower is not None:
        clamped_position = torch.maximum(torch.minimum(position, upper), lower)
        hit_limit = clamped_position != position
        position = clamped_position
        velocity = torch.where(hit_limit, torch.zeros_like(velocity), velocity)
        acceleration = torch.where(hit_limit, torch.zeros_like(acceleration), acceleration)
    return position.to(torch.float32), velocity.to(torch.float32), acceleration.to(torch.float32)


def damped_least_squares_targets(
    joint_position: torch.Tensor,
    hand_position: torch.Tensor,
    target_position: torch.Tensor,
    position_jacobian: torch.Tensor,
    selected_hand: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    damping: float = 0.05,
    gain: float = 0.8,
    max_delta: float = 0.08,
    nullspace_gain: float = 0.0,
    posture_target: torch.Tensor | None = None,
    posture_gain: float = 0.0,
) -> torch.Tensor:
    """Map real hand position error and Jacobians to safe absolute 10D joint targets."""
    return _damped_least_squares_targets(
        joint_position,
        hand_position,
        target_position,
        position_jacobian,
        selected_hand,
        lower,
        upper,
        damping=damping,
        gain=gain,
        max_delta=max_delta,
        nullspace_gain=nullspace_gain,
        posture_target=posture_target,
        posture_gain=posture_gain,
    )


def load_seed_split(path: Path, split: str, episodes: int) -> tuple[dict, list[dict]]:
    """Load an exact, unique qualification seed sequence from the versioned registry."""
    registry = json.loads(path.read_text(encoding="utf-8"))
    if split not in registry.get("splits", {}):
        raise ValueError(f"seed registry has no split {split!r}")
    rows = registry["splits"][split]
    if episodes > len(rows):
        raise ValueError(f"requested {episodes} episodes but split {split!r} contains {len(rows)} seeds")
    selected = rows[:episodes]
    seeds = [int(row["seed"]) for row in selected]
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"split {split!r} contains duplicate seeds")
    if not all(row.get("qualified") is True for row in selected):
        raise ValueError(f"split {split!r} contains an unqualified seed")
    return registry, selected


def load_qualification_candidates(path: Path, split: str, episodes: int) -> tuple[dict, list[dict]]:
    """Load qualified candidates retained by the real Isaac/URDF qualification audit."""
    report = json.loads(path.read_text(encoding="utf-8"))
    if split not in report.get("candidate_results", {}):
        raise ValueError(f"qualification report has no candidate split {split!r}")
    rows = [row for row in report["candidate_results"][split] if row.get("qualified") is True]
    if episodes > len(rows):
        raise ValueError(f"requested {episodes} episodes but candidate split {split!r} contains {len(rows)} rows")
    return report, rows[:episodes]


def reach_failure_with_diagnostics(env, asset_cfg, limit_tolerance: float) -> torch.Tensor:
    """Run the real Reach failure predicate while preserving pre-reset diagnostics."""
    from berkeley_humanoid_lite.tasks.manipulation import mdp

    robot = env.scene[asset_cfg.name]
    position = robot.data.joint_pos[:, asset_cfg.joint_ids]
    velocity = robot.data.joint_vel[:, asset_cfg.joint_ids]
    limits = robot.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    non_finite = ~torch.isfinite(position).all(dim=-1) | ~torch.isfinite(velocity).all(dim=-1)
    margin = torch.minimum(position - limits[..., 0], limits[..., 1] - position).min(dim=-1).values
    at_limit = ((position <= limits[..., 0] + limit_tolerance) | (
        position >= limits[..., 1] - limit_tolerance
    )).any(dim=-1)
    env._planner_last_joint_margin = margin.clone()
    env._planner_last_non_finite = non_finite.clone()
    env._planner_last_at_joint_limit = at_limit.clone()
    return mdp.reach_failure(env, asset_cfg, limit_tolerance)


def _qualified_posture_target(row: dict, joint_position: torch.Tensor, selected_index: int) -> torch.Tensor:
    """Place the registry's real joint-limited IK solution into the selected 5D arm."""
    values = row.get("joint_position")
    if not isinstance(values, list) or len(values) != 5:
        raise ValueError(f"qualified seed {row.get('seed')} must contain a 5D IK posture")
    target = joint_position.clone()
    arm_slice = slice(0, 5) if selected_index == 0 else slice(5, 10)
    target[:, arm_slice] = torch.tensor(values, dtype=joint_position.dtype, device=joint_position.device)
    return target


def blend_qualified_posture_action(
    joint_position: torch.Tensor,
    dls_action: torch.Tensor,
    posture_target: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    max_delta: float,
    posture_blend: float,
    posture_servo_gain: float = 1.0,
) -> torch.Tensor:
    """Blend DLS with a bounded step toward the qualified global IK posture."""
    return _blend_qualified_posture_action(
        joint_position,
        dls_action,
        posture_target,
        lower,
        upper,
        max_delta=max_delta,
        posture_blend=posture_blend,
        posture_servo_gain=posture_servo_gain,
    )


def run_reach_seed_qualification(
    env,
    rows: list[dict],
    *,
    damping: float,
    gain: float,
    max_delta: float,
    nullspace_gain: float,
    posture_gain: float,
    posture_blend: float,
    posture_guide_steps: int,
    dls_phase_steps: int,
    posture_servo_gain: float,
    hold_steps: int,
) -> tuple[list[dict], bool, int]:
    """Evaluate registered Reach seeds sequentially in the real single-environment simulator."""
    from isaaclab.utils.math import combine_frame_transforms

    from berkeley_humanoid_lite.tasks.manipulation.contracts import ARM_JOINT_NAMES

    unwrapped = env.unwrapped
    if unwrapped.num_envs != 1:
        raise ValueError("registered planner qualification requires exactly one Isaac environment")
    robot = unwrapped.scene["robot"]
    joint_ids = robot.find_joints(list(ARM_JOINT_NAMES), preserve_order=True)[0]
    body_ids = [robot.find_bodies(name)[0][0] for name in ("arm_left_hand_link", "arm_right_hand_link")]
    jacobian_body_ids = [body_id - 1 if robot.is_fixed_base else body_id for body_id in body_ids]
    results = []
    reset_contamination = False
    simulator_steps = 0

    for row in rows:
        seed = int(row["seed"])
        env.reset(seed=seed)
        if int(unwrapped.episode_length_buf[0]) != 0:
            reset_contamination = True

        selected_index = int(unwrapped.target_hand_index[0])
        selected_side = "left" if selected_index == 0 else "right"
        left_target = unwrapped.command_manager.get_command("left_ee_pose")[:, :3]
        right_target = unwrapped.command_manager.get_command("right_ee_pose")[:, :3]
        target_root = torch.where(unwrapped.target_hand_index[:, None] == 0, left_target, right_target)
        target_world, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, target_root)
        initial_hand = robot.data.body_pos_w[0, body_ids[selected_index]]
        initial_distance = float(torch.linalg.vector_norm(target_world[0] - initial_hand))
        target_error = max(
            abs(actual - expected)
            for actual, expected in zip(target_root[0].cpu().tolist(), row["target_root_m"], strict=True)
        )
        seed_contract_match = (
            selected_side == row["side"]
            and target_error <= 1.0e-6
            and abs(initial_distance - float(row["initial_distance_m"])) <= 1.0e-5
        )
        reset_contamination |= not seed_contract_match

        episode_steps = 0
        first_action_jump = None
        max_action_jump = 0.0
        minimum_distance = initial_distance
        final_distance = initial_distance
        minimum_joint_margin = float("inf")
        non_finite = False
        max_success_hold = 0
        final_posture_error = float("inf")
        previous_action = None
        success = failure = timeout = False

        while not (success or failure or timeout):
            joint_position = robot.data.joint_pos[:, joint_ids]
            hand_position = robot.data.body_pos_w[:, body_ids]
            full_jacobian = robot.root_physx_view.get_jacobians()
            position_jacobian = torch.stack(
                [full_jacobian[:, body_id, :3, :][:, :, joint_ids] for body_id in jacobian_body_ids],
                dim=1,
            )
            left_target = unwrapped.command_manager.get_command("left_ee_pose")[:, :3]
            right_target = unwrapped.command_manager.get_command("right_ee_pose")[:, :3]
            target_root = torch.where(unwrapped.target_hand_index[:, None] == 0, left_target, right_target)
            target_world, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, target_root)
            selected_position = hand_position[0, int(unwrapped.target_hand_index[0])]
            observed_distance = float(torch.linalg.vector_norm(target_world[0] - selected_position))
            limits = robot.data.soft_joint_pos_limits[:, joint_ids]
            safe_lower, safe_upper = inset_joint_limits(
                limits[..., 0],
                limits[..., 1],
                margin=QUALIFIED_JOINT_SAFETY_MARGIN_RAD,
            )
            observed_margin = float(
                torch.minimum(joint_position - limits[..., 0], limits[..., 1] - joint_position).min()
            )
            minimum_distance = min(minimum_distance, observed_distance)
            minimum_joint_margin = min(minimum_joint_margin, observed_margin)
            max_success_hold = max(max_success_hold, int(unwrapped._reach_success_counter[0]))

            posture_target = _qualified_posture_target(row, joint_position, selected_index)
            posture_target = torch.maximum(torch.minimum(posture_target, safe_upper), safe_lower)
            selected_slice = slice(0, 5) if selected_index == 0 else slice(5, 10)
            final_posture_error = float(
                torch.max(torch.abs(posture_target[:, selected_slice] - joint_position[:, selected_slice]))
            )
            dls_action = damped_least_squares_targets(
                joint_position,
                hand_position,
                target_world,
                position_jacobian,
                unwrapped.target_hand_index,
                safe_lower,
                safe_upper,
                damping=damping,
                gain=gain,
                max_delta=max_delta,
                nullspace_gain=nullspace_gain,
                posture_target=posture_target,
                posture_gain=posture_gain,
            )
            if previous_action is None:
                previous_action = joint_position.clone()
            dls_action = integrate_dls_action(
                previous_action,
                dls_action,
                joint_position,
                safe_lower,
                safe_upper,
                max_delta=max_delta,
            )
            action = blend_qualified_posture_action(
                joint_position,
                dls_action,
                posture_target,
                safe_lower,
                safe_upper,
                max_delta=max_delta,
                posture_blend=posture_blend
                * qualified_posture_blend_for_step(
                    episode_steps,
                    guide_steps=posture_guide_steps,
                    dls_steps=dls_phase_steps,
                    target_distance_m=observed_distance,
                ),
                posture_servo_gain=posture_servo_gain,
            )
            default_arm_position = robot.data.default_joint_pos[:, joint_ids]
            if selected_index == 0:
                action[:, 5:] = default_arm_position[:, 5:]
            else:
                action[:, :5] = default_arm_position[:, :5]
            previous_action = action.clone()
            action_jump = float(torch.max(torch.abs(action - joint_position)))
            if first_action_jump is None:
                first_action_jump = action_jump
            max_action_jump = max(max_action_jump, action_jump)
            non_finite |= not bool(torch.isfinite(action).all() and torch.isfinite(joint_position).all())

            _, reward, terminated, truncated, _ = env.step(action)
            simulator_steps += 1
            episode_steps += 1
            success = bool(unwrapped.termination_manager.get_term("success")[0])
            failure = bool(unwrapped.termination_manager.get_term("failure")[0])
            timeout = bool(truncated[0])
            final_distance = float(unwrapped._last_reach_success_distance[0])
            final_margin = float(unwrapped._planner_last_joint_margin[0])
            minimum_distance = min(minimum_distance, final_distance)
            minimum_joint_margin = min(minimum_joint_margin, final_margin)
            non_finite |= bool(unwrapped._planner_last_non_finite[0]) or not bool(torch.isfinite(reward).all())
            if success:
                max_success_hold = max(max_success_hold, hold_steps)

            if bool(terminated[0] or truncated[0]) and int(unwrapped.episode_length_buf[0]) != 0:
                reset_contamination = True

        at_joint_limit = bool(unwrapped._planner_last_at_joint_limit[0])
        result = {
            "seed": seed,
            "side": selected_side,
            "initial_distance_m": initial_distance,
            "registry_initial_distance_m": float(row["initial_distance_m"]),
            "final_distance_m": final_distance,
            "minimum_distance_m": minimum_distance,
            "episode_steps": episode_steps,
            "success": success,
            "failure": failure,
            "timeout": timeout,
            "success_hold_steps": max_success_hold,
            "first_action_jump_rad": first_action_jump,
            "max_action_jump_rad": max_action_jump,
            "minimum_joint_margin_rad": minimum_joint_margin,
            "final_ik_posture_error_rad": final_posture_error,
            "joint_limit_failure": failure and at_joint_limit,
            "non_finite": non_finite,
            "seed_contract_match": seed_contract_match,
            "target_root_max_error_m": target_error,
        }
        results.append(result)
        print(
            f"[planner-gate] seed={seed} side={selected_side} success={success} "
            f"final={final_distance:.6f} min={minimum_distance:.6f} "
            f"steps={episode_steps} first_jump={first_action_jump:.6f} "
            f"joint_margin={minimum_joint_margin:.6f} ik_q_error={final_posture_error:.6f}",
            flush=True,
        )

    return results, reset_contamination, simulator_steps


def main() -> None:
    import argparse

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--task", choices=("reach", "push"), default="reach")
    parser.add_argument("--damping", type=float, default=QUALIFIED_DLS_DAMPING)
    parser.add_argument("--gain", type=float, default=QUALIFIED_DLS_GAIN)
    parser.add_argument("--max-delta", type=float, default=QUALIFIED_POSTURE_MAX_DELTA_RAD)
    parser.add_argument("--nullspace-gain", type=float, default=QUALIFIED_DLS_NULLSPACE_GAIN)
    parser.add_argument("--ik-guide-gain", type=float, default=0.0)
    parser.add_argument("--ik-guide-blend", type=float, default=1.0)
    parser.add_argument("--ik-guide-steps", type=int, default=QUALIFIED_POSTURE_GUIDE_STEPS)
    parser.add_argument("--dls-phase-steps", type=int, default=QUALIFIED_DLS_PHASE_STEPS)
    parser.add_argument(
        "--ik-servo-gain", type=float, default=QUALIFIED_POSTURE_SERVO_GAIN
    )
    parser.add_argument("--seed-registry", type=Path)
    parser.add_argument("--qualification-candidates", type=Path)
    parser.add_argument("--split")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--debug", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(device="cpu")
    args = parser.parse_args()
    simulation_app = AppLauncher(args).app
    env = None

    try:
        import gymnasium as gym

        import berkeley_humanoid_lite.tasks  # noqa: F401
        from isaaclab.utils.math import combine_frame_transforms

        from berkeley_humanoid_lite.tasks.manipulation.config.berkeley.env_cfg import (
            BerkeleyFixedHandPushEnvCfg,
            BerkeleyFixedHandReachEnvCfg,
        )
        from berkeley_humanoid_lite.capture_profiles import apply_capture_profile
        from berkeley_humanoid_lite.tasks.manipulation.contracts import ARM_JOINT_NAMES

        if args.episodes < args.num_envs:
            raise ValueError("--episodes must be at least --num-envs")
        if args.ik_guide_steps <= 0 or args.dls_phase_steps <= 0:
            raise ValueError("--ik-guide-steps and --dls-phase-steps must be positive")
        source_count = sum(path is not None for path in (args.seed_registry, args.qualification_candidates))
        if (source_count == 0) != (args.split is None) or source_count > 1:
            raise ValueError("provide exactly one seed source with --split, or neither")
        if source_count and (args.task != "reach" or args.num_envs != 1):
            raise ValueError("registered qualification supports only --task reach --num-envs 1")
        if args.output is None:
            args.output = Path(f"outputs/vla/expert/{args.task}_metrics.json")
        registry = seed_rows = None
        if args.seed_registry is not None:
            registry, seed_rows = load_seed_split(args.seed_registry, args.split, args.episodes)
        elif args.qualification_candidates is not None:
            registry, seed_rows = load_qualification_candidates(
                args.qualification_candidates, args.split, args.episodes
            )
        cfg = BerkeleyFixedHandReachEnvCfg() if args.task == "reach" else BerkeleyFixedHandPushEnvCfg()
        if registry is not None:
            apply_capture_profile(cfg, task="reach", profile=registry["profile"])
            cfg.terminations.failure.func = reach_failure_with_diagnostics
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device
        cfg.scene.camera_chest = None
        cfg.observations.policy.camera_top = None
        task_id = task_id_for(args.task)
        env = gym.make(task_id, cfg=cfg)

        if seed_rows is not None:
            hold_steps = int(cfg.terminations.success.params["hold_steps"])
            per_seed, reset_contamination, steps = run_reach_seed_qualification(
                env,
                seed_rows,
                damping=args.damping,
                gain=args.gain,
                max_delta=args.max_delta,
                nullspace_gain=args.nullspace_gain,
                posture_gain=args.ik_guide_gain,
                posture_blend=args.ik_guide_blend,
                posture_guide_steps=args.ik_guide_steps,
                dls_phase_steps=args.dls_phase_steps,
                posture_servo_gain=args.ik_servo_gain,
                hold_steps=hold_steps,
            )
            side_metrics = {}
            for side in ("left", "right"):
                side_rows = [row for row in per_seed if row["side"] == side]
                side_successes = sum(row["success"] for row in side_rows)
                side_metrics[side] = {
                    "episodes": len(side_rows),
                    "successes": side_successes,
                    "success_rate": side_successes / len(side_rows) if side_rows else 0.0,
                }
            successes = sum(row["success"] for row in per_seed)
            failures = sum(row["failure"] for row in per_seed)
            timeouts = sum(row["timeout"] for row in per_seed)
            non_finite_count = sum(row["non_finite"] for row in per_seed)
            joint_limit_failures = sum(row["joint_limit_failure"] for row in per_seed)
            first_action_violations = sum(
                row["first_action_jump_rad"] > args.max_delta + 1.0e-6 for row in per_seed
            )
            hold_violations = sum(
                row["success"] and row["success_hold_steps"] != hold_steps for row in per_seed
            )
            seed_contract_violations = sum(not row["seed_contract_match"] for row in per_seed)
            success_rate = successes / len(per_seed)
            planner_contract = qualified_planner_contract(list(ARM_JOINT_NAMES), device=args.device)
            requested_planner = {
                "damping": args.damping,
                "gain": args.gain,
                "max_delta": args.max_delta,
                "nullspace_gain": args.nullspace_gain,
                "ik_guide_gain": args.ik_guide_gain,
                "ik_guide_blend": args.ik_guide_blend,
                "ik_guide_steps": args.ik_guide_steps,
                "dls_phase_steps": args.dls_phase_steps,
                "ik_servo_gain": args.ik_servo_gain,
            }
            for key, value in requested_planner.items():
                if planner_contract[key] != value:
                    raise ValueError(f"qualification override {key}={value} is not the shared planner contract")
            passed = (
                success_rate >= 0.95
                and all(values["episodes"] > 0 and values["success_rate"] >= 0.95 for values in side_metrics.values())
                and failures == 0
                and non_finite_count == 0
                and joint_limit_failures == 0
                and first_action_violations == 0
                and hold_violations == 0
                and seed_contract_violations == 0
                and not reset_contamination
            )
            metrics = {
                "passed": passed,
                "kind": "real_isaac_reach_planner_qualification",
                "task": args.task,
                "task_id": task_id,
                "seed_source": str((args.seed_registry or args.qualification_candidates).resolve()),
                "seed_source_kind": "registry" if args.seed_registry is not None else "qualification_candidates",
                "seed_registry_version": registry["version"],
                "seed_registry_profile": registry["profile"],
                "split": args.split,
                "episodes": len(per_seed),
                "successes": successes,
                "failures": failures,
                "timeouts": timeouts,
                "success_rate": success_rate,
                "side_metrics": side_metrics,
                "simulator_steps": steps,
                "num_envs": args.num_envs,
                "device": args.device,
                "reset_contamination": reset_contamination,
                "seed_contract_violations": seed_contract_violations,
                "non_finite_episodes": non_finite_count,
                "joint_limit_failures": joint_limit_failures,
                "first_action_jump_violations": first_action_violations,
                "success_hold_violations": hold_violations,
                "required_success_rate": 0.95,
                "required_side_success_rate": 0.95,
                "required_success_hold_steps": hold_steps,
                "damping": args.damping,
                "gain": args.gain,
                "max_delta": args.max_delta,
                "nullspace_gain": args.nullspace_gain,
                "ik_guide_gain": args.ik_guide_gain,
                "ik_guide_blend": args.ik_guide_blend,
                "ik_guide_steps": args.ik_guide_steps,
                "dls_phase_steps": args.dls_phase_steps,
                "ik_servo_gain": args.ik_servo_gain,
                "planner_contract": planner_contract,
                "planner_contract_sha256": canonical_sha256(planner_contract),
                "per_seed": per_seed,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({key: value for key, value in metrics.items() if key != "per_seed"}, indent=2))
            if not passed:
                raise RuntimeError(f"Reach planner qualification gate failed; inspect {args.output}")
            return

        env.reset(seed=23)
        unwrapped = env.unwrapped
        robot = unwrapped.scene["robot"]
        joint_ids = robot.find_joints(list(ARM_JOINT_NAMES), preserve_order=True)[0]
        body_ids = [robot.find_bodies(name)[0][0] for name in ("arm_left_hand_link", "arm_right_hand_link")]
        jacobian_body_ids = [body_id - 1 if robot.is_fixed_base else body_id for body_id in body_ids]
        push_phase = torch.zeros(args.num_envs, dtype=torch.long, device=unwrapped.device)

        successes = failures = timeouts = completed = steps = 0
        reset_contamination = False
        while completed < args.episodes:
            joint_position = robot.data.joint_pos[:, joint_ids]
            hand_position = robot.data.body_pos_w[:, body_ids]
            full_jacobian = robot.root_physx_view.get_jacobians()
            position_jacobian = torch.stack(
                [full_jacobian[:, body_id, :3, :][:, :, joint_ids] for body_id in jacobian_body_ids],
                dim=1,
            )
            if args.task == "push":
                position_jacobian[:, :, :, [1, 2, 4, 6, 7, 9]] = 0.0
            if args.task == "reach":
                left_target = unwrapped.command_manager.get_command("left_ee_pose")[:, :3]
                right_target = unwrapped.command_manager.get_command("right_ee_pose")[:, :3]
                target_root = torch.where(unwrapped.target_hand_index[:, None] == 0, left_target, right_target)
                target_position, _ = combine_frame_transforms(
                    robot.data.root_pos_w,
                    robot.data.root_quat_w,
                    target_root,
                )
            else:
                object_position = unwrapped.scene["object"].data.root_pos_w
                batch_ids = torch.arange(unwrapped.num_envs, device=unwrapped.device)
                selected_position = hand_position[batch_ids, unwrapped.target_hand_index]
                approach = object_position.clone()
                approach[:, 0] += 0.085
                approach[:, 1:] = selected_position[:, 1:]
                push_phase = torch.where(
                    torch.abs(selected_position[:, 0] - approach[:, 0]) < 0.035,
                    torch.ones_like(push_phase),
                    push_phase,
                )
                push = object_position.clone()
                push[:, 0] -= 0.04
                push[:, 1:] = selected_position[:, 1:]
                target_position = torch.where(push_phase[:, None] == 0, approach, push)
            limits = robot.data.soft_joint_pos_limits[:, joint_ids]
            action = damped_least_squares_targets(
                joint_position,
                hand_position,
                target_position,
                position_jacobian,
                unwrapped.target_hand_index,
                limits[..., 0],
                limits[..., 1],
                damping=args.damping,
                gain=args.gain,
                max_delta=args.max_delta,
                nullspace_gain=args.nullspace_gain,
            )
            default_arm_position = robot.data.default_joint_pos[:, joint_ids]
            left_selected = unwrapped.target_hand_index == 0
            action[left_selected, 5:] = default_arm_position[left_selected, 5:]
            action[~left_selected, :5] = default_arm_position[~left_selected, :5]
            if args.task == "push":
                action[:, [1, 2, 4, 6, 7, 9]] = default_arm_position[:, [1, 2, 4, 6, 7, 9]]

            lengths_before = unwrapped.episode_length_buf.clone()
            _, reward, terminated, truncated, _ = env.step(action)
            done = terminated | truncated
            success = unwrapped.termination_manager.get_term("success")
            failure = unwrapped.termination_manager.get_term("failure")
            if args.debug and args.task == "push" and (steps % 5 == 0 or done[0]):
                from berkeley_humanoid_lite.tasks.manipulation import mdp as manipulation_mdp

                object_local = unwrapped.scene["object"].data.root_pos_w[0] - unwrapped.scene.env_origins[0]
                selected_hand_position = (
                    robot.data.body_pos_w[0, body_ids[unwrapped.target_hand_index[0]]] - unwrapped.scene.env_origins[0]
                )
                contact_force = torch.linalg.vector_norm(
                    unwrapped.scene["object_contact"].data.net_forces_w[0]
                )
                margin = torch.minimum(
                    robot.data.joint_pos[0, joint_ids] - limits[0, :, 0],
                    limits[0, :, 1] - robot.data.joint_pos[0, joint_ids],
                ).min()
                print(
                    "[debug] "
                    f"step={steps} phase={int(push_phase[0])} object={object_local.cpu().tolist()} "
                    f"hand={selected_hand_position.cpu().tolist()} contact_n={float(contact_force):.4f} "
                    f"on_table={bool(manipulation_mdp.object_on_table(unwrapped)[0])} "
                    f"min_joint_margin={float(margin):.5f} "
                    f"min_joint_index={int(torch.argmin(torch.minimum(robot.data.joint_pos[0, joint_ids] - limits[0, :, 0], limits[0, :, 1] - robot.data.joint_pos[0, joint_ids])))} "
                    f"success={bool(success[0])} "
                    f"failure={bool(failure[0])}",
                    flush=True,
                )
            done_count = int(done.sum().item())
            if done_count:
                remaining = args.episodes - completed
                accepted = done.nonzero(as_tuple=True)[0][:remaining]
                successes += int(success[accepted].sum().item())
                failures += int(failure[accepted].sum().item())
                timeouts += int(truncated[accepted].sum().item())
                completed += len(accepted)
                push_phase[done] = 0

            lengths_after = unwrapped.episode_length_buf
            non_done = ~done
            if not torch.equal(lengths_after[non_done], lengths_before[non_done] + 1):
                reset_contamination = True
                raise RuntimeError("a vectorized reset changed a non-terminal environment")
            if not torch.isfinite(reward).all() or not torch.isfinite(action).all():
                raise RuntimeError("expert produced non-finite action or reward")
            steps += 1

        success_rate = successes / completed
        required_success_rate = 0.95 if args.task == "reach" else 0.90
        metrics = {
            "passed": (
                success_rate >= required_success_rate
                and (failures == 0 if args.task == "reach" else True)
                and not reset_contamination
            ),
            "task": args.task,
            "task_id": task_id,
            "episodes": completed,
            "successes": successes,
            "failures": failures,
            "timeouts": timeouts,
            "success_rate": success_rate,
            "vector_steps": steps,
            "num_envs": args.num_envs,
            "reset_contamination": reset_contamination,
            "damping": args.damping,
            "gain": args.gain,
            "max_delta": args.max_delta,
            "nullspace_gain": args.nullspace_gain,
            "required_success_rate": required_success_rate,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics, indent=2), flush=True)
        if not metrics["passed"]:
            raise RuntimeError(f"{args.task.title()} expert gate failed: {metrics}")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
