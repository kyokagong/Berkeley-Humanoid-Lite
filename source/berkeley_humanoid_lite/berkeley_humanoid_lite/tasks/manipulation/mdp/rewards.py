"""Reward terms for the selected-hand Reach task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def selected_hand_distance(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Compute target distance for each environment's selected hand."""
    robot: Articulation = env.scene[asset_cfg.name]
    left_command = env.command_manager.get_command("left_ee_pose")[:, :3]
    right_command = env.command_manager.get_command("right_ee_pose")[:, :3]
    target_b = torch.where(env.target_hand_index[:, None] == 0, left_command, right_command)
    target_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, target_b)

    body_positions = robot.data.body_pos_w[:, asset_cfg.body_ids]
    batch = torch.arange(env.num_envs, device=env.device)
    hand_position = body_positions[batch, env.target_hand_index]
    return torch.linalg.vector_norm(hand_position - target_w, dim=-1)


def reach_progress(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward reduction in selected-hand distance since the prior control step."""
    distance = selected_hand_distance(env, asset_cfg)
    previous = env._previous_reach_distance
    progress = torch.where(torch.isfinite(previous), previous - distance, torch.zeros_like(distance))
    env._previous_reach_distance = distance.detach()
    return progress


def reach_success_bonus(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, distance_threshold: float
) -> torch.Tensor:
    """Return an instantaneous success bonus; termination separately enforces a hold duration."""
    return (selected_hand_distance(env, asset_cfg) < distance_threshold).to(dtype=torch.float32)


def arm_joint_limit_margin(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, margin: float) -> torch.Tensor:
    """Penalize arm positions entering a fixed angular margin near either soft limit."""
    robot: Articulation = env.scene[asset_cfg.name]
    position = robot.data.joint_pos[:, asset_cfg.joint_ids]
    limits = robot.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    distance_to_limit = torch.minimum(position - limits[..., 0], limits[..., 1] - position)
    return torch.clamp(margin - distance_to_limit, min=0.0).sum(dim=-1)


def non_target_arm_motion(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint velocity in the five-joint arm that was not selected."""
    robot: Articulation = env.scene[asset_cfg.name]
    velocity = robot.data.joint_vel[:, asset_cfg.joint_ids]
    left_motion = velocity[:, :5].square().sum(dim=-1)
    right_motion = velocity[:, 5:].square().sum(dim=-1)
    return torch.where(env.target_hand_index == 0, right_motion, left_motion)


def push_target_position(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return the selected side's fixed target center in world coordinates."""
    target = torch.zeros((env.num_envs, 3), device=env.device)
    target[:, 0] = -0.17
    target[:, 1] = torch.where(env.target_hand_index == 0, 0.25, -0.25)
    target[:, 2] = 0.39
    return target + env.scene.env_origins


def selected_hand_object_distance(
    env: ManagerBasedRLEnv,
    hand_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Distance from the selected hand frame to the dynamic cube center."""
    robot: Articulation = env.scene[hand_cfg.name]
    object_asset: RigidObject = env.scene[object_cfg.name]
    hand_positions = robot.data.body_pos_w[:, hand_cfg.body_ids]
    batch = torch.arange(env.num_envs, device=env.device)
    selected_position = hand_positions[batch, env.target_hand_index]
    return torch.linalg.vector_norm(selected_position - object_asset.data.root_pos_w, dim=-1)


def object_target_distance(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Planar distance between the dynamic cube and selected target region."""
    object_asset: RigidObject = env.scene[object_cfg.name]
    return torch.linalg.vector_norm(object_asset.data.root_pos_w[:, :2] - push_target_position(env)[:, :2], dim=-1)


def object_target_progress(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward reduction in planar object-to-target distance."""
    distance = object_target_distance(env, object_cfg)
    previous = env._previous_object_target_distance
    progress = torch.where(torch.isfinite(previous), previous - distance, torch.zeros_like(distance))
    env._previous_object_target_distance = distance.detach()
    return progress


def object_on_table(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Whether the cube center remains over and on top of the physical table."""
    object_asset: RigidObject = env.scene[object_cfg.name]
    local = object_asset.data.root_pos_w - env.scene.env_origins
    return (
        (local[:, 0] >= -0.50)
        & (local[:, 0] <= -0.03)
        & (torch.abs(local[:, 1]) <= 0.42)
        & (local[:, 2] >= 0.375)
        & (local[:, 2] <= 0.43)
    )


def object_fall(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Penalty indicator for a cube that left the table support."""
    return (~object_on_table(env, object_cfg)).to(dtype=torch.float32)


def push_success_bonus(
    env: ManagerBasedRLEnv,
    target_radius: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Instantaneous physical Push success indicator."""
    return ((object_target_distance(env, object_cfg) < target_radius) & object_on_table(env, object_cfg)).float()
