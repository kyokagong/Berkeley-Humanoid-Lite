"""Probe Isaac Lab's terminal observation and internal auto-reset semantics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--output",
    type=Path,
    default=Path("outputs/vla/runtime/isaac_terminal_observation_probe_v1.json"),
)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True)
args = parser.parse_args()
simulation_app = AppLauncher(args).app


import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import berkeley_humanoid_lite.tasks  # noqa: E402, F401
from berkeley_humanoid_lite.tasks.manipulation.config.berkeley.env_cfg import (  # noqa: E402
    BerkeleyFixedHandReachEnvCfg,
)


TASK_ID = "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0"


def main() -> None:
    """Force a one-step timeout and compare returned observations with live state."""
    cfg = BerkeleyFixedHandReachEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = "cuda:0"
    cfg.episode_length_s = cfg.sim.dt * cfg.decimation
    cfg.commands.left_ee_pose.debug_vis = False
    cfg.commands.right_ee_pose.debug_vis = False
    env = gym.make(TASK_ID, cfg=cfg)
    try:
        initial_obs, initial_info = env.reset(seed=91)
        unwrapped = env.unwrapped
        action_term = unwrapped.action_manager.get_term("arm_action")
        robot = unwrapped.scene["robot"]
        action = robot.data.joint_pos[:, action_term._joint_ids].clone().to(torch.float32)
        initial_state = initial_obs["policy"]["state"].clone()
        initial_target_hand = unwrapped.target_hand_index.clone()

        returned_obs, reward, terminated, truncated, infos = env.step(action)
        live_state = robot.data.joint_pos[:, action_term._joint_ids].clone()
        returned_state = returned_obs["policy"]["state"].clone()
        episode_length_after = unwrapped.episode_length_buf.clone()
        target_hand_after = unwrapped.target_hand_index.clone()

        report = {
            "task_id": TASK_ID,
            "forced_episode_steps": 1,
            "terminated": terminated.cpu().tolist(),
            "truncated": truncated.cpu().tolist(),
            "reward": reward.cpu().tolist(),
            "initial_info_keys": sorted(initial_info),
            "step_info_keys": sorted(infos),
            "has_final_observation": "final_observation" in infos,
            "has_terminal_observation": "terminal_observation" in infos,
            "episode_length_after": episode_length_after.cpu().tolist(),
            "returned_matches_live_state": bool(torch.allclose(returned_state, live_state)),
            "returned_matches_initial_state": bool(torch.allclose(returned_state, initial_state)),
            "target_hand_initial": initial_target_hand.cpu().tolist(),
            "target_hand_after": target_hand_after.cpu().tolist(),
            "internal_auto_reset": bool(truncated.all() and (episode_length_after == 0).all()),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
