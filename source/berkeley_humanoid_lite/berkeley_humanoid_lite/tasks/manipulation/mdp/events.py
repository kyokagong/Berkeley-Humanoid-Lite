"""Reset events for fixed-hand manipulation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_target_hand(env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
    """Select left or right with equal probability and clear stateful task metrics."""
    if not hasattr(env, "target_hand_index"):
        env.target_hand_index = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    if not hasattr(env, "_previous_reach_distance"):
        env._previous_reach_distance = torch.full((env.num_envs,), torch.nan, device=env.device)
    if not hasattr(env, "_reach_success_counter"):
        env._reach_success_counter = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    env.target_hand_index[env_ids] = torch.randint(0, 2, (len(env_ids),), device=env.device)
    env._previous_reach_distance[env_ids] = torch.nan
    env._reach_success_counter[env_ids] = 0


def reset_push_object(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    x_range: tuple[float, float] = (-0.07, -0.06),
    y_abs_range: tuple[float, float] = (0.245, 0.255),
) -> None:
    """Place a real dynamic cube on the selected side of the table."""
    object_asset: RigidObject = env.scene[asset_cfg.name]
    count = len(env_ids)
    positions = torch.zeros((count, 3), device=env.device)
    positions[:, 0] = torch.empty(count, device=env.device).uniform_(*x_range)
    side = torch.where(env.target_hand_index[env_ids] == 0, 1.0, -1.0)
    positions[:, 1] = side * torch.empty(count, device=env.device).uniform_(*y_abs_range)
    positions[:, 2] = 0.39
    positions += env.scene.env_origins[env_ids]
    orientation = torch.zeros((count, 4), device=env.device)
    orientation[:, 0] = 1.0
    object_asset.write_root_pose_to_sim(torch.cat((positions, orientation), dim=-1), env_ids=env_ids)
    object_asset.write_root_velocity_to_sim(torch.zeros((count, 6), device=env.device), env_ids=env_ids)

    if not hasattr(env, "_previous_object_target_distance"):
        env._previous_object_target_distance = torch.full((env.num_envs,), torch.nan, device=env.device)
    if not hasattr(env, "_push_success_counter"):
        env._push_success_counter = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    env._previous_object_target_distance[env_ids] = torch.nan
    env._push_success_counter[env_ids] = 0
