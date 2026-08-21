#!/usr/bin/env python3
"""Evaluate a packaged RLInf/OpenPI actor in the real Berkeley Isaac task."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
for _source_root in (
    REPOSITORY_ROOT / "source" / "berkeley_humanoid_lite",
    REPOSITORY_ROOT / "source" / "berkeley_humanoid_lite_assets",
):
    if str(_source_root) not in sys.path:
        sys.path.insert(0, str(_source_root))

TASK_ID = "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0"
CONFIG_NAME = "pi05_berkeley_reach"
TASK_PROMPTS = {
    "left": "Reach the red target with the left hand.",
    "right": "Reach the blue target with the right hand.",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default=TASK_ID)
    parser.add_argument("--actor-dir", type=Path, required=True)
    parser.add_argument("--openpi-config", default=CONFIG_NAME)
    parser.add_argument("--seed-registry", type=Path, required=True)
    parser.add_argument("--split", default="acceptance")
    parser.add_argument("--num-episodes", type=int, default=64)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--denoise-steps", type=int, default=5)
    parser.add_argument("--action-horizon", type=int, default=10)
    parser.add_argument("--execute-steps", type=int, default=5)
    parser.add_argument("--max-episode-steps", type=int, default=200)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def resolve_cli_args(args: argparse.Namespace) -> argparse.Namespace:
    args.actor_dir = args.actor_dir.expanduser().resolve()
    args.seed_registry = args.seed_registry.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.video_dir is not None:
        args.video_dir = args.video_dir.expanduser().resolve()
    if args.task != TASK_ID:
        raise ValueError(f"--task must be {TASK_ID!r}")
    if args.openpi_config != CONFIG_NAME:
        raise ValueError(f"--openpi-config must be {CONFIG_NAME!r}")
    if args.num_envs != 1:
        raise ValueError("--num-envs must be 1 for registry-ordered evaluation")
    if args.action_horizon != 10:
        raise ValueError("--action-horizon must be 10")
    if args.execute_steps != 5:
        raise ValueError("--execute-steps must be 5")
    if args.denoise_steps != 5:
        raise ValueError("--denoise-steps must be 5")
    if args.num_episodes <= 0:
        raise ValueError("--num-episodes must be positive")
    if args.max_episode_steps <= 0:
        raise ValueError("--max-episode-steps must be positive")
    return args


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0 or successes < 0 or successes > total:
        raise ValueError("Wilson interval requires 0 <= successes <= total and total > 0")
    observed = successes / total
    denominator = 1.0 + z * z / total
    centre = observed + z * z / (2.0 * total)
    radius = z * math.sqrt(observed * (1.0 - observed) / total + z * z / (4.0 * total * total))
    return (max(0.0, (centre - radius) / denominator), min(1.0, (centre + radius) / denominator))


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _env_cfg(*, seed: int, profile: str, max_episode_steps: int, video_dir: Path | None = None):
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
            "max_episode_steps": max_episode_steps,
            "video_cfg": {
                "save_video": video_dir is not None,
                "video_base_dir": str(video_dir) if video_dir is not None else None,
                "info_on_video": False,
                "fps": 20,
            },
            "init_params": {
                "id": TASK_ID,
                "num_envs": 1,
                "task_description": "Reach the instructed target with the selected hand.",
                "profile": profile,
            },
        }
    )


def _load_registry(path: Path, *, split: str, count: int) -> tuple[dict, list[dict], str]:
    if not path.is_file():
        raise FileNotFoundError(f"seed registry is missing: {path}")
    payload = path.read_bytes()
    registry = json.loads(payload)
    rows = registry.get("splits", {}).get(split)
    if not isinstance(rows, list):
        raise ValueError(f"seed registry has no list split {split!r}")
    if count > len(rows):
        raise ValueError(f"--num-episodes={count} exceeds split size {len(rows)}")
    selected = rows[:count]
    profile = registry.get("profile")
    if profile not in {"formal", "heldout"}:
        raise ValueError(f"seed registry profile must be formal or heldout, got {profile!r}")
    if any(row.get("qualified") is not True for row in selected):
        raise ValueError(f"split {split!r} contains an unqualified row")
    seeds = [int(row["seed"]) for row in selected]
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"split {split!r} contains duplicate seeds")
    if any(row.get("side") not in TASK_PROMPTS for row in selected):
        raise ValueError(f"split {split!r} contains an invalid side")
    return registry, selected, hashlib.sha256(payload).hexdigest()


def _termination_reason(*, success: bool, failure: bool, terminated: bool, truncated: bool) -> str:
    if success:
        return "success"
    if failure:
        return "failure"
    if truncated:
        return "timeout"
    if terminated:
        return "terminated"
    return "incomplete"


def evaluate(args: argparse.Namespace) -> dict:
    import torch

    from berkeley_humanoid_lite.vla.openpi_actor import (
        limit_action_delta,
        load_openpi_actor,
        validate_actor_artifact,
    )
    from rlinf.envs.isaaclab.tasks.berkeley_reach import IsaaclabBerkeleyReachEnv
    from rlinf.envs.wrappers import RecordVideo

    args = resolve_cli_args(args)
    manifest = validate_actor_artifact(args.actor_dir)
    actor_config = json.loads((args.actor_dir / "openpi_config.json").read_text(encoding="utf-8"))
    if int(actor_config.get("denoise_steps", 5)) != args.denoise_steps:
        raise ValueError("--denoise-steps differs from the packaged OpenPI config")
    registry, rows, registry_sha256 = _load_registry(
        args.seed_registry, split=args.split, count=args.num_episodes
    )
    profile = str(registry["profile"])
    actor = load_openpi_actor(
        args.actor_dir, device=args.device, expected_config_name=args.openpi_config
    )
    env = None
    episodes: list[dict] = []
    errors: list[dict] = []
    all_inference_seconds: list[float] = []
    started = time.time()
    try:
        env = IsaaclabBerkeleyReachEnv(
            cfg=_env_cfg(
                seed=int(rows[0]["seed"]),
                profile=profile,
                max_episode_steps=args.max_episode_steps,
                video_dir=args.video_dir,
            ),
            num_envs=1,
            seed_offset=0,
            total_num_processes=1,
            worker_info=None,
        )
        if args.video_dir is not None:
            env = RecordVideo(env, env.video_cfg)
        for episode_index, row in enumerate(rows):
            seed = int(row["seed"])
            side = str(row["side"])
            actor.reset()
            env.task_description = TASK_PROMPTS[side]
            inference_seconds: list[float] = []
            max_requested_delta = 0.0
            max_executed_delta = 0.0
            success = failure = terminated_value = truncated_value = False
            final_error = None
            step_count = 0
            inference_index = 0
            try:
                observation, _ = env.reset(seed=seed)
                while step_count < args.max_episode_steps:
                    action_step = actor.next_action(
                        observation,
                        seed=seed * 1_000_000 + inference_index,
                    )
                    if action_step.replanned:
                        inference_index += 1
                        if action_step.inference_seconds is None:
                            raise RuntimeError("replanned action omitted inference latency")
                        inference_seconds.append(action_step.inference_seconds)
                        all_inference_seconds.append(action_step.inference_seconds)
                    requested = action_step.action.to(
                        device=observation["states"].device, dtype=torch.float32
                    )
                    safe_action, requested_delta, executed_delta = limit_action_delta(
                        requested,
                        observation["states"],
                        max_delta=0.08,
                    )
                    max_requested_delta = max(max_requested_delta, requested_delta)
                    max_executed_delta = max(max_executed_delta, executed_delta)
                    observation, _, terminated, truncated, info = env.step(
                        safe_action, auto_reset=False
                    )
                    step_count += 1
                    terminated_value = bool(terminated[0].item())
                    truncated_value = bool(truncated[0].item())
                    success = bool(info["success"][0].item())
                    failure = bool(info["failure"][0].item())
                    final_error = float(info["target_distance"][0].item())
                    if terminated_value or truncated_value:
                        break
                if not (terminated_value or truncated_value):
                    raise RuntimeError("episode reached evaluator step limit without truncation")
                if actor.pending_steps and not (terminated_value or truncated_value):
                    raise RuntimeError("actor retained commands for an unfinished episode")
                episodes.append(
                    {
                        "episode_index": episode_index,
                        "seed": seed,
                        "split": args.split,
                        "side": side,
                        "success": success,
                        "failure": failure,
                        "final_error_m": final_error,
                        "episode_steps": step_count,
                        "max_requested_delta_rad": max_requested_delta,
                        "max_executed_delta_rad": max_executed_delta,
                        "termination_reason": _termination_reason(
                            success=success,
                            failure=failure,
                            terminated=terminated_value,
                            truncated=truncated_value,
                        ),
                        "inference_count": len(inference_seconds),
                        "inference_p50_seconds": _percentile(inference_seconds, 50),
                        "inference_p95_seconds": _percentile(inference_seconds, 95),
                        "stale_action_count": actor.stale_action_count,
                        "model_checksum": manifest["model_sha256"],
                    }
                )
            except Exception as exc:
                actor.reset()
                errors.append(
                    {
                        "episode_index": episode_index,
                        "seed": seed,
                        "split": args.split,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
            finally:
                if args.video_dir is not None:
                    env.flush_video(
                        f"episode_{episode_index:02d}_{side}_seed_{seed}"
                    )
    finally:
        if env is not None:
            env.close()
        del actor
        gc.collect()
        torch.cuda.empty_cache()
        # OpenPI enables torch.compile internally. Its non-daemon compile pool
        # otherwise keeps this actor-only CLI and its CUDA context alive after
        # the JSON report has already been written.
        from torch._inductor.async_compile import shutdown_compile_workers

        shutdown_compile_workers()

    successes = sum(bool(row["success"]) for row in episodes)
    completed = len(episodes)
    wilson = wilson_interval(successes, completed) if completed else (0.0, 1.0)
    safety_errors = sum(row["max_executed_delta_rad"] > 0.080001 for row in episodes)
    stale_actions = sum(int(row["stale_action_count"]) for row in episodes)
    report = {
        "version": "berkeley_openpi_closed_loop_eval_v1",
        "passed": completed == args.num_episodes and not errors and safety_errors == 0 and stale_actions == 0,
        "task": args.task,
        "actor_dir": str(args.actor_dir),
        "openpi_config": args.openpi_config,
        "seed_registry": str(args.seed_registry),
        "seed_registry_sha256": registry_sha256,
        "split": args.split,
        "profile": profile,
        "model_checksum": manifest["model_sha256"],
        "contract_version": manifest["contract_version"],
        "requested_episodes": args.num_episodes,
        "completed_episodes": completed,
        "successes": successes,
        "success_rate": successes / completed if completed else None,
        "success_wilson_95": {"low": wilson[0], "high": wilson[1]},
        "inference_p50_seconds": _percentile(all_inference_seconds, 50),
        "inference_p95_seconds": _percentile(all_inference_seconds, 95),
        "stale_action_count": stale_actions,
        "shape_nonfinite_or_runtime_error_count": len(errors),
        "safety_error_count": safety_errors,
        "elapsed_seconds": time.time() - started,
        "video_dir": str(args.video_dir) if args.video_dir is not None else None,
        "video_files": (
            sorted(str(path) for path in args.video_dir.rglob("*.mp4"))
            if args.video_dir is not None
            else []
        ),
        "episodes": episodes,
        "errors": errors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    args = resolve_cli_args(build_parser().parse_args())
    report = evaluate(args)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
