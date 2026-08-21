"""Capture real Berkeley hand Jacobians for the pure DLS expert contract test."""

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("outputs/vla/expert/kinematics_sample.json"))
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args = parser.parse_args()
simulation_app = AppLauncher(args).app


import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import berkeley_humanoid_lite.tasks  # noqa: F401, E402
from isaaclab.utils.math import combine_frame_transforms  # noqa: E402

from berkeley_humanoid_lite.tasks.manipulation.config.berkeley.env_cfg import (  # noqa: E402
    BerkeleyFixedHandReachEnvCfg,
)
from berkeley_humanoid_lite.tasks.manipulation.contracts import ARM_JOINT_NAMES  # noqa: E402


TASK_ID = "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0"
HAND_NAMES = ("arm_left_hand_link", "arm_right_hand_link")


def main() -> None:
    cfg = BerkeleyFixedHandReachEnvCfg()
    cfg.scene.num_envs = 2
    cfg.sim.device = args.device
    cfg.scene.camera_chest = None
    cfg.observations.policy.camera_top = None
    env = gym.make(TASK_ID, cfg=cfg)
    env.reset(seed=19)
    unwrapped = env.unwrapped
    unwrapped.target_hand_index[:] = torch.tensor([0, 1], device=unwrapped.device)
    robot = unwrapped.scene["robot"]

    joint_ids = robot.find_joints(list(ARM_JOINT_NAMES), preserve_order=True)[0]
    body_ids = [robot.find_bodies(name)[0][0] for name in HAND_NAMES]
    jacobian_body_ids = [body_id - 1 if robot.is_fixed_base else body_id for body_id in body_ids]
    full_jacobian = robot.root_physx_view.get_jacobians()
    jacobians = torch.stack(
        [full_jacobian[:, body_id, :3, :][:, :, joint_ids] for body_id in jacobian_body_ids],
        dim=1,
    )

    left_target = unwrapped.command_manager.get_command("left_ee_pose")[:, :3]
    right_target = unwrapped.command_manager.get_command("right_ee_pose")[:, :3]
    target_root = torch.where(unwrapped.target_hand_index[:, None] == 0, left_target, right_target)
    target_world, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, target_root)

    payload = {
        "source": "real Isaac PhysX articulation after reset",
        "joint_names": list(ARM_JOINT_NAMES),
        "selected_hand": unwrapped.target_hand_index.cpu().tolist(),
        "joint_position": robot.data.joint_pos[:, joint_ids].cpu().tolist(),
        "hand_position_world": robot.data.body_pos_w[:, body_ids].cpu().tolist(),
        "target_position_world": target_world.cpu().tolist(),
        "position_jacobian": jacobians.cpu().tolist(),
        "lower": robot.data.soft_joint_pos_limits[:, joint_ids, 0].cpu().tolist(),
        "upper": robot.data.soft_joint_pos_limits[:, joint_ids, 1].cpu().tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "jacobian_shape": list(jacobians.shape)}, indent=2), flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
