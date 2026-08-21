"""Explicit success and failure predicates for fixed-hand Reach."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from .rewards import selected_hand_distance
from .rewards import object_on_table, object_target_distance

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reach_success(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    distance_threshold: float,
    hold_steps: int,
) -> torch.Tensor:
    """Terminate only after the selected hand remains within tolerance for consecutive control steps."""
    distance = selected_hand_distance(env, asset_cfg)
    env._last_reach_success_distance = distance
    reached = distance < distance_threshold
    env._reach_success_counter = torch.where(reached, env._reach_success_counter + 1, 0)
    return env._reach_success_counter >= hold_steps


def reach_failure(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, limit_tolerance: float) -> torch.Tensor:
    """Fail on non-finite robot state or an arm joint at its configured soft limit."""
    robot: Articulation = env.scene[asset_cfg.name]
    position = robot.data.joint_pos[:, asset_cfg.joint_ids]
    velocity = robot.data.joint_vel[:, asset_cfg.joint_ids]
    limits = robot.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    non_finite = ~torch.isfinite(position).all(dim=-1) | ~torch.isfinite(velocity).all(dim=-1)
    at_limit = ((position <= limits[..., 0] + limit_tolerance) | (
        position >= limits[..., 1] - limit_tolerance
    )).any(dim=-1)
    return non_finite | at_limit


def push_success(
    env: ManagerBasedRLEnv,
    target_radius: float,
    hold_steps: int,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Require the cube to remain inside the target and on the table for consecutive steps."""
    distance = object_target_distance(env, object_cfg)
    on_table = object_on_table(env, object_cfg)
    env._last_push_success_distance = distance
    env._last_push_object_on_table = on_table
    reached = (distance < target_radius) & on_table
    env._push_success_counter = torch.where(reached, env._push_success_counter + 1, 0)
    return env._push_success_counter >= hold_steps


def push_failure(
    env: ManagerBasedRLEnv,
    arm_cfg: SceneEntityCfg,
    limit_tolerance: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Fail on arm-limit/non-finite state, cube fall, or cube leaving the real table workspace."""
    return reach_failure(env, arm_cfg, limit_tolerance) | ~object_on_table(env, object_cfg)
