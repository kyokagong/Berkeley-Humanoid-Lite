"""Shared state and action contract for Berkeley fixed-hand manipulation."""

import torch
from isaaclab.utils.math import quat_apply_inverse

from berkeley_humanoid_lite_assets.robots.berkeley_humanoid_lite import HUMANOID_LITE_ARM_JOINTS

ARM_JOINT_NAMES = tuple(HUMANOID_LITE_ARM_JOINTS)
ARM_ACTION_DIM = len(ARM_JOINT_NAMES)
ARM_CONTRACT_VERSION = "berkeley_fixed_arm_v1"
PHYSICS_HZ = 200
CONTROL_HZ = 20
MAX_ACTION_DELTA_RAD = 0.08
LINGBOT_CANONICAL_ARM_DIM = 14
CAMERA_NAMES = ("camera_top",)
CHEST_CAMERA_SENSOR = "camera_chest"
DEPTH_DATA_TYPE = "distance_to_image_plane"


def arm_contract_manifest() -> dict[str, object]:
    """Return the frozen RLInf-facing fixed-arm runtime contract."""
    return {
        "version": ARM_CONTRACT_VERSION,
        "joint_names": list(ARM_JOINT_NAMES),
        "state": {"shape": [ARM_ACTION_DIM], "dtype": "float32"},
        "action": {
            "shape": [ARM_ACTION_DIM],
            "dtype": "float32",
            "type": "absolute_joint_position",
            "unit": "rad",
        },
        "camera_names": list(CAMERA_NAMES),
        "camera_shape": [224, 224, 3],
        "camera_dtype": "uint8",
        "physics_hz": PHYSICS_HZ,
        "control_hz": CONTROL_HZ,
        "max_action_delta_rad": MAX_ACTION_DELTA_RAD,
    }


def validate_arm_vector(values: torch.Tensor, *, name: str) -> None:
    """Validate the last dimension and numerical values of an arm tensor."""
    if values.ndim == 0 or values.shape[-1] != ARM_ACTION_DIM:
        raise ValueError(f"{name} last dimension must be {ARM_ACTION_DIM}, got shape {tuple(values.shape)}")
    if not torch.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")


def clip_arm_targets(
    targets: torch.Tensor,
    current: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    max_delta: float,
) -> torch.Tensor:
    """Apply hard joint limits and a maximum position change per control step."""
    validate_arm_vector(targets, name="targets")
    validate_arm_vector(current, name="current")
    if targets.shape != current.shape:
        raise ValueError(f"targets and current must have identical shapes, got {targets.shape} and {current.shape}")
    if max_delta <= 0:
        raise ValueError(f"max_delta must be positive, got {max_delta}")

    lower = torch.as_tensor(lower, dtype=targets.dtype, device=targets.device)
    upper = torch.as_tensor(upper, dtype=targets.dtype, device=targets.device)
    validate_arm_vector(lower, name="lower")
    validate_arm_vector(upper, name="upper")
    if torch.any(lower > upper):
        raise ValueError("lower joint limits must not exceed upper joint limits")

    bounded = torch.clamp(targets, min=lower, max=upper)
    bounded = current + torch.clamp(bounded - current, min=-max_delta, max=max_delta)
    return torch.clamp(bounded, min=lower, max=upper)


def _valid_depth_mask(depth_m: torch.Tensor, min_m: float, max_m: float) -> torch.Tensor:
    if depth_m.ndim != 4 or depth_m.shape[-1] != 1:
        raise ValueError(f"depth last dimension must be 1 in [B,H,W,1], got {tuple(depth_m.shape)}")
    if min_m <= 0.0 or max_m <= min_m:
        raise ValueError(f"depth range requires 0 < min_m < max_m, got min_m={min_m}, max_m={max_m}")
    return torch.isfinite(depth_m) & (depth_m >= min_m) & (depth_m <= max_m)


def encode_depth_mm(depth_m: torch.Tensor, *, min_m: float, max_m: float) -> torch.Tensor:
    """Encode metric depth as uint16 millimetres with zero reserved for invalid pixels."""
    valid = _valid_depth_mask(depth_m, min_m, max_m)
    millimetres = torch.where(valid, torch.round(depth_m * 1000.0), 0.0)
    return millimetres.to(torch.uint16)


def depth_quality(depth_m: torch.Tensor, *, min_m: float, max_m: float) -> dict[str, torch.Tensor]:
    """Return finite metric depth statistics without allowing invalid pixels into quantiles."""
    valid = _valid_depth_mask(depth_m, min_m, max_m)
    values = depth_m[valid]
    if values.numel() == 0:
        raise ValueError("depth frame has no valid depth")
    quantiles = torch.quantile(values.to(torch.float32), torch.tensor([0.01, 0.05, 0.5], device=values.device))
    return {
        "valid_fraction": valid.to(torch.float32).mean(),
        "minimum_m": values.min(),
        "p01_m": quantiles[0],
        "p05_m": quantiles[1],
        "p50_m": quantiles[2],
    }


def project_points_ros(
    points_world: torch.Tensor,
    *,
    camera_position_world: torch.Tensor,
    camera_quaternion_world_ros: torch.Tensor,
    intrinsics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project world points into one ROS optical camera and flag positive-depth points."""
    if points_world.ndim != 2 or points_world.shape[-1] != 3:
        raise ValueError(f"points_world must be [N,3], got {tuple(points_world.shape)}")
    if camera_position_world.shape != (3,) or camera_quaternion_world_ros.shape != (4,):
        raise ValueError("camera position/quaternion must have shapes [3] and [4]")
    if intrinsics.shape != (3, 3):
        raise ValueError(f"intrinsics must be [3,3], got {tuple(intrinsics.shape)}")
    points_camera = quat_apply_inverse(
        camera_quaternion_world_ros.expand(points_world.shape[0], -1),
        points_world - camera_position_world,
    )
    depth = points_camera[:, 2]
    visible = torch.isfinite(points_camera).all(dim=-1) & (depth > 0.0)
    safe_depth = torch.where(visible, depth, torch.ones_like(depth))
    pixels = torch.stack(
        (
            intrinsics[0, 0] * points_camera[:, 0] / safe_depth + intrinsics[0, 2],
            intrinsics[1, 1] * points_camera[:, 1] / safe_depth + intrinsics[1, 2],
        ),
        dim=-1,
    )
    return pixels, visible
