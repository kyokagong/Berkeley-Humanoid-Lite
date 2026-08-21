"""Run the registered Berkeley fixed-hand Reach environment with real Isaac physics."""

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num-envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--output", type=Path, default=Path("outputs/vla/reach/smoke.json"))
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu", enable_cameras=True)
args = parser.parse_args()
simulation_app = AppLauncher(args).app


import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import berkeley_humanoid_lite.tasks  # noqa: F401, E402
from berkeley_humanoid_lite.tasks.manipulation.config.berkeley.env_cfg import (  # noqa: E402
    BerkeleyFixedHandReachEnvCfg,
)
from berkeley_humanoid_lite.tasks.manipulation.contracts import ARM_JOINT_NAMES  # noqa: E402


TASK_ID = "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0"


def _all_finite(value: object) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all().item())
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    return True


def main() -> None:
    if args.num_envs < 2:
        raise ValueError("--num-envs must be at least 2 to verify an isolated reset")
    if args.steps < 10:
        raise ValueError("--steps must be at least 10")
    if TASK_ID not in gym.registry:
        raise RuntimeError(f"{TASK_ID} was not registered")

    cfg = BerkeleyFixedHandReachEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.commands.left_ee_pose.debug_vis = False
    cfg.commands.right_ee_pose.debug_vis = False
    env = gym.make(TASK_ID, cfg=cfg)
    unwrapped = env.unwrapped

    observations, _ = env.reset(seed=7)
    if unwrapped.action_manager.total_action_dim != len(ARM_JOINT_NAMES):
        raise RuntimeError(f"unexpected action dimension: {unwrapped.action_manager.total_action_dim}")
    if not _all_finite(observations):
        raise RuntimeError("reset produced non-finite observations")

    robot = unwrapped.scene["robot"]
    arm_ids = unwrapped.action_manager.get_term("arm_action")._joint_ids
    lower = robot.data.soft_joint_pos_limits[0, arm_ids, 0]
    upper = robot.data.soft_joint_pos_limits[0, arm_ids, 1]
    center = robot.data.default_joint_pos[:, arm_ids]
    safe_span = 0.1 * (upper - lower)

    terminated_count = 0
    truncated_count = 0
    isolated_reset_verified = False
    for step in range(args.steps):
        noise = (2.0 * torch.rand_like(center) - 1.0) * safe_span
        action = torch.clamp(center + noise, min=lower + 0.05, max=upper - 0.05).to(torch.float32)
        observations, reward, terminated, truncated, _ = env.step(action)

        if action.shape != (args.num_envs, len(ARM_JOINT_NAMES)):
            raise RuntimeError(f"unexpected action shape at step {step}: {tuple(action.shape)}")
        if not _all_finite(observations) or not bool(torch.isfinite(reward).all().item()):
            raise RuntimeError(f"non-finite observation or reward at step {step}")
        terminated_count += int(terminated.sum().item())
        truncated_count += int(truncated.sum().item())

        if step == args.steps // 4:
            before = unwrapped.episode_length_buf.clone()
            unwrapped._reset_idx(torch.tensor([0], device=unwrapped.device))
            after = unwrapped.episode_length_buf.clone()
            isolated_reset_verified = bool(
                after[0] == 0
                and torch.equal(after[1:], before[1:])
                and unwrapped.target_hand_index.shape == (args.num_envs,)
            )
            if not isolated_reset_verified:
                raise RuntimeError("resetting env 0 changed another environment")

    metrics = {
        "passed": True,
        "task_id": TASK_ID,
        "num_envs": args.num_envs,
        "control_steps": args.steps,
        "physics_steps": args.steps * cfg.decimation,
        "physics_hz": 1.0 / cfg.sim.dt,
        "control_hz": 1.0 / (cfg.sim.dt * cfg.decimation),
        "action_shape": [args.num_envs, len(ARM_JOINT_NAMES)],
        "action_dtype": "float32",
        "action_joint_names": list(ARM_JOINT_NAMES),
        "robot_joint_count": robot.num_joints,
        "isolated_reset_verified": isolated_reset_verified,
        "finite_observations_and_rewards": True,
        "terminated_transitions": terminated_count,
        "truncated_transitions": truncated_count,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
