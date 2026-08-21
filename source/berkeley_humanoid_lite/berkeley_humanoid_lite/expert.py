"""Reusable real-simulator expert kernels for Berkeley manipulation."""

from __future__ import annotations

import torch

QUALIFIED_DLS_DAMPING = 0.05
QUALIFIED_DLS_GAIN = 1.2
QUALIFIED_DLS_NULLSPACE_GAIN = 0.0
QUALIFIED_DLS_ONLY_DISTANCE_M = 0.04
QUALIFIED_DLS_PHASE_STEPS = 80
QUALIFIED_POSTURE_SERVO_GAIN = 1.0
QUALIFIED_POSTURE_MAX_DELTA_RAD = 0.08
QUALIFIED_POSTURE_GUIDE_STEPS = 10
QUALIFIED_JOINT_SAFETY_MARGIN_RAD = 0.05


def qualified_planner_contract(joint_names: list[str] | tuple[str, ...], *, device: str) -> dict[str, object]:
    """Return the canonical metadata for the dynamically qualified planner."""
    return {
        "version": "qualified_ik_servo_dls_v2",
        "joint_names": list(joint_names),
        "damping": QUALIFIED_DLS_DAMPING,
        "gain": QUALIFIED_DLS_GAIN,
        "max_delta": QUALIFIED_POSTURE_MAX_DELTA_RAD,
        "nullspace_gain": QUALIFIED_DLS_NULLSPACE_GAIN,
        "ik_guide_gain": 0.0,
        "ik_guide_blend": 1.0,
        "ik_guide_steps": QUALIFIED_POSTURE_GUIDE_STEPS,
        "dls_phase_steps": QUALIFIED_DLS_PHASE_STEPS,
        "dls_only_distance_m": QUALIFIED_DLS_ONLY_DISTANCE_M,
        "ik_servo_gain": QUALIFIED_POSTURE_SERVO_GAIN,
        "joint_safety_margin_rad": QUALIFIED_JOINT_SAFETY_MARGIN_RAD,
        "device": device,
    }


def qualified_posture_blend_for_step(
    episode_step: int,
    *,
    guide_steps: int = QUALIFIED_POSTURE_GUIDE_STEPS,
    dls_steps: int = QUALIFIED_DLS_PHASE_STEPS,
    target_distance_m: float | None = None,
) -> float:
    """Periodically return to global IK posture before refining with local DLS."""
    if episode_step < 0 or guide_steps <= 0 or dls_steps <= 0:
        raise ValueError("planner phase steps must be positive and episode_step non-negative")
    if target_distance_m is not None:
        if target_distance_m < 0:
            raise ValueError("target_distance_m must be non-negative")
        if target_distance_m <= QUALIFIED_DLS_ONLY_DISTANCE_M:
            return 0.0
    return 1.0 if episode_step % (guide_steps + dls_steps) < guide_steps else 0.0


def inset_joint_limits(
    lower: torch.Tensor, upper: torch.Tensor, *, margin: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inset real soft limits for planner targets without changing the robot contract."""
    if lower.shape != upper.shape:
        raise ValueError("lower and upper joint limits must have identical shapes")
    if margin <= 0 or not torch.isfinite(lower).all() or not torch.isfinite(upper).all():
        raise ValueError("joint-limit inset requires positive margin and finite limits")
    safe_lower = lower + margin
    safe_upper = upper - margin
    if torch.any(safe_lower >= safe_upper):
        raise ValueError("joint-limit inset collapses at least one joint range")
    return safe_lower, safe_upper


def integrate_dls_action(
    previous_action: torch.Tensor,
    instantaneous_action: torch.Tensor,
    joint_position: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    max_delta: float,
) -> torch.Tensor:
    """Accumulate DLS increments in command space while bounding the real next target."""
    tensors = (previous_action, instantaneous_action, joint_position, lower, upper)
    if not all(value.shape == joint_position.shape for value in tensors):
        raise ValueError("DLS integration tensors must have identical shapes")
    if max_delta <= 0 or not all(torch.isfinite(value).all() for value in tensors):
        raise ValueError("DLS integration requires finite tensors and positive max_delta")
    if torch.any(lower >= upper):
        raise ValueError("DLS integration requires ordered joint limits")
    delta = instantaneous_action - joint_position
    target = previous_action + delta
    target = joint_position + torch.clamp(target - joint_position, -max_delta, max_delta)
    return torch.maximum(torch.minimum(target, upper), lower).to(torch.float32)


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
    batch = joint_position.shape[0] if joint_position.ndim == 2 else -1
    expected = {
        "joint_position": (batch, 10),
        "hand_position": (batch, 2, 3),
        "target_position": (batch, 3),
        "position_jacobian": (batch, 2, 3, 10),
        "selected_hand": (batch,),
        "lower": (batch, 10),
        "upper": (batch, 10),
    }
    values = {
        "joint_position": joint_position,
        "hand_position": hand_position,
        "target_position": target_position,
        "position_jacobian": position_jacobian,
        "selected_hand": selected_hand,
        "lower": lower,
        "upper": upper,
    }
    for name, shape in expected.items():
        if tuple(values[name].shape) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {tuple(values[name].shape)}")
    if posture_target is not None and tuple(posture_target.shape) != (batch, 10):
        raise ValueError(f"posture_target must have shape {(batch, 10)}, got {tuple(posture_target.shape)}")
    if selected_hand.dtype not in (torch.int32, torch.int64) or torch.any((selected_hand < 0) | (selected_hand > 1)):
        raise ValueError("selected_hand must contain integer left/right indices 0 or 1")
    if damping <= 0 or gain <= 0 or max_delta <= 0 or min(nullspace_gain, posture_gain) < 0:
        raise ValueError("DLS limits must be positive and posture gains must be non-negative")
    if not all(torch.isfinite(value).all() for name, value in values.items() if name != "selected_hand"):
        raise ValueError("expert inputs must be finite")
    if posture_target is not None and not torch.isfinite(posture_target).all():
        raise ValueError("posture_target must be finite")

    batch_ids = torch.arange(batch, device=joint_position.device)
    column_ids = selected_hand[:, None] * 5 + torch.arange(5, device=joint_position.device)[None, :]
    selected_position = hand_position[batch_ids, selected_hand]
    selected_jacobian_full = position_jacobian[batch_ids, selected_hand]
    selected_jacobian = torch.gather(
        selected_jacobian_full,
        dim=2,
        index=column_ids[:, None, :].expand(-1, 3, -1),
    )
    error = target_position - selected_position
    identity = torch.eye(3, dtype=joint_position.dtype, device=joint_position.device).expand(batch, -1, -1)
    damped_inverse = torch.linalg.solve(
        selected_jacobian @ selected_jacobian.transpose(1, 2) + damping**2 * identity,
        identity,
    )
    pseudoinverse = selected_jacobian.transpose(1, 2) @ damped_inverse
    delta = gain * (pseudoinverse @ error.unsqueeze(-1)).squeeze(-1)
    if posture_target is not None and posture_gain:
        selected_current = torch.gather(joint_position, 1, column_ids)
        selected_target = torch.gather(posture_target, 1, column_ids)
        delta = delta + posture_gain * (selected_target - selected_current)
    if nullspace_gain:
        selected_current = torch.gather(joint_position, 1, column_ids)
        selected_lower = torch.gather(lower, 1, column_ids)
        selected_upper = torch.gather(upper, 1, column_ids)
        selected_posture_target = (
            0.5 * (selected_lower + selected_upper)
            if posture_target is None
            else torch.gather(posture_target, 1, column_ids)
        )
        half_range = torch.clamp(0.5 * (selected_upper - selected_lower), min=1.0e-6)
        posture_error = (selected_posture_target - selected_current) / half_range
        joint_identity = torch.eye(5, dtype=joint_position.dtype, device=joint_position.device).expand(
            batch, -1, -1
        )
        nullspace = joint_identity - pseudoinverse @ selected_jacobian
        delta = delta + nullspace_gain * (nullspace @ posture_error.unsqueeze(-1)).squeeze(-1)
    delta = torch.clamp(delta, min=-max_delta, max=max_delta)

    result = joint_position.clone()
    result.scatter_(1, column_ids, torch.gather(joint_position, 1, column_ids) + delta)
    result = torch.maximum(torch.minimum(result, upper), lower)
    result = joint_position + torch.clamp(result - joint_position, min=-max_delta, max=max_delta)
    return torch.maximum(torch.minimum(result, upper), lower).to(dtype=torch.float32)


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
    """Blend DLS with a bounded step toward a qualified global IK posture."""
    if not 0.0 <= posture_blend <= 1.0:
        raise ValueError("posture_blend must be in [0, 1]")
    if posture_servo_gain <= 0:
        raise ValueError("posture_servo_gain must be positive")
    posture_action = joint_position + torch.clamp(
        posture_servo_gain * (posture_target - joint_position), -max_delta, max_delta
    )
    posture_action = torch.maximum(torch.minimum(posture_action, upper), lower)
    action = torch.lerp(dls_action, posture_action, posture_blend)
    action = joint_position + torch.clamp(action - joint_position, -max_delta, max_delta)
    return torch.maximum(torch.minimum(action, upper), lower).to(torch.float32)
