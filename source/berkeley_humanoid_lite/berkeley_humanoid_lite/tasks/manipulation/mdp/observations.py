"""Observation terms for fixed-hand manipulation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _target_hand_index(env: ManagerBasedEnv) -> torch.Tensor:
    """Create the neutral pre-reset value needed while ObservationManager infers term shapes."""
    if not hasattr(env, "target_hand_index"):
        env.target_hand_index = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    return env.target_hand_index


def selected_hand_one_hot(env: ManagerBasedEnv) -> torch.Tensor:
    """Return ``[left, right]`` for the target hand selected at reset."""
    return torch.nn.functional.one_hot(_target_hand_index(env), num_classes=2).to(dtype=torch.float32)


def selected_target_position(env: ManagerBasedEnv) -> torch.Tensor:
    """Return the selected hand's target position in the robot root frame."""
    left = env.command_manager.get_command("left_ee_pose")[:, :3]
    right = env.command_manager.get_command("right_ee_pose")[:, :3]
    return torch.where(_target_hand_index(env)[:, None] == 0, left, right)


def rgb_image(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return an unnormalized uint8 RGB tensor, dropping renderer alpha if present."""
    image = env.scene.sensors[sensor_cfg.name].data.output["rgb"][..., :3]
    return image.to(dtype=torch.uint8).clone()
