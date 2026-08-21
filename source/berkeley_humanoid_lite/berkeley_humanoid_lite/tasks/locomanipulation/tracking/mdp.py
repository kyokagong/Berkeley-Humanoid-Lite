"""Minimal command, observation, and reward terms for whole-body tracking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from berkeley_humanoid_lite.tasks.manipulation.contracts import ARM_JOINT_NAMES

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


ARM_RANGE_FRACTION = 0.8
# 0.08 rad per 50 ms at the VLA boundary equals 0.032 rad per 20 ms WBC tick.
ARM_MAX_COMMAND_DELTA_RAD = 0.032
ARM_NEUTRAL_POSITIONS = dict(
    zip(
        ARM_JOINT_NAMES,
        (-0.392699, 0.523599, 0.0, 0.785398, 0.0, 0.392699, -0.523599, 0.0, -0.785398, 0.0),
        strict=True,
    )
)


def command_curriculum_scale(step: int, warmup_steps: int, ramp_steps: int) -> float:
    """Return the arm-command range multiplier for the integrated W0-to-W2 curriculum."""
    if step <= warmup_steps:
        return 0.0
    if ramp_steps <= 0:
        return 1.0
    return min(1.0, (step - warmup_steps) / ramp_steps)


def _safe_half_range(robot: Articulation, joint_ids, range_fraction: float) -> torch.Tensor:
    default = robot.data.default_joint_pos[:, joint_ids]
    limits = robot.data.soft_joint_pos_limits[:, joint_ids]
    return range_fraction * torch.minimum(default - limits[..., 0], limits[..., 1] - default).clamp_min(1.0e-3)


class ArmJointPositionCommand(CommandTerm):
    """Generate smooth absolute 10D arm-joint references inside the action envelope."""

    cfg: ArmJointPositionCommandCfg

    def __init__(self, cfg: ArmJointPositionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        if not 0.0 < cfg.range_fraction <= 1.0:
            raise ValueError(f"range_fraction must be in (0, 1], got {cfg.range_fraction}")
        if cfg.max_delta_rad <= 0.0:
            raise ValueError(f"max_delta_rad must be positive, got {cfg.max_delta_rad}")

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.joint_ids, self.joint_names = self.robot.find_joints(cfg.joint_names, preserve_order=True)
        if tuple(self.joint_names) != tuple(ARM_JOINT_NAMES):
            raise ValueError(f"arm command joint order mismatch: {self.joint_names}")

        self._command = torch.zeros(self.num_envs, len(self.joint_ids), device=self.device)
        self._target = torch.zeros_like(self._command)
        self._tracking_error_sq_sum = torch.zeros(self.num_envs, device=self.device)
        self._tracking_sample_count = torch.zeros(self.num_envs, device=self.device)
        self.metrics["tracking_rmse_rad"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        count = self._tracking_sample_count[env_ids].clamp_min(1.0)
        self.metrics["tracking_rmse_rad"][env_ids] = torch.sqrt(self._tracking_error_sq_sum[env_ids] / count)
        current = self.robot.data.joint_pos[env_ids][:, self.joint_ids]
        self._command[env_ids] = current
        self._target[env_ids] = current
        metrics = super().reset(env_ids)
        self._tracking_error_sq_sum[env_ids] = 0.0
        self._tracking_sample_count[env_ids] = 0.0
        return metrics

    def _update_metrics(self):
        error = self.robot.data.joint_pos[:, self.joint_ids] - self._command
        self._tracking_error_sq_sum += torch.mean(error.square(), dim=-1)
        self._tracking_sample_count += 1.0

    def _resample_command(self, env_ids: Sequence[int]):
        default = self.robot.data.default_joint_pos[env_ids][:, self.joint_ids]
        half_range = _safe_half_range(self.robot, self.joint_ids, self.cfg.range_fraction)[env_ids]
        scale = command_curriculum_scale(
            self._env.common_step_counter,
            self.cfg.warmup_steps,
            self.cfg.ramp_steps,
        )
        sample = 2.0 * torch.rand((len(env_ids), len(self.joint_ids)), device=self.device) - 1.0
        self._target[env_ids] = default + scale * half_range * sample

    def _update_command(self):
        delta = torch.clamp(
            self._target - self._command,
            min=-self.cfg.max_delta_rad,
            max=self.cfg.max_delta_rad,
        )
        self._command += delta


@configclass
class ArmJointPositionCommandCfg(CommandTermCfg):
    """Configuration for :class:`ArmJointPositionCommand`."""

    class_type: type[CommandTerm] = ArmJointPositionCommand
    asset_name: str = MISSING
    joint_names: list[str] = MISSING
    range_fraction: float = ARM_RANGE_FRACTION
    max_delta_rad: float = ARM_MAX_COMMAND_DELTA_RAD
    warmup_steps: int = 24_000
    ramp_steps: int = 48_000


def arm_joint_reference_rel(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Return the absolute arm reference relative to the task-specific default pose."""
    robot: Articulation = env.scene[asset_cfg.name]
    return env.command_manager.get_command(command_name) - robot.data.default_joint_pos[:, asset_cfg.joint_ids]


def _normalized_arm_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    range_fraction: float,
) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    reference = env.command_manager.get_command(command_name)
    half_range = _safe_half_range(robot, asset_cfg.joint_ids, range_fraction)
    return (robot.data.joint_pos[:, asset_cfg.joint_ids] - reference) / half_range


def arm_joint_tracking_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    range_fraction: float,
    std: float,
) -> torch.Tensor:
    """Reward normalized 10D arm-reference tracking with an exponential kernel."""
    error = _normalized_arm_error(env, command_name, asset_cfg, range_fraction)
    return torch.exp(-torch.mean(error.square(), dim=-1) / std**2)


def arm_joint_error_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    range_fraction: float,
) -> torch.Tensor:
    """Penalize mean absolute normalized arm-reference error."""
    return torch.mean(torch.abs(_normalized_arm_error(env, command_name, asset_cfg, range_fraction)), dim=-1)
