"""Actor-only RLInf/OpenPI loading and receding-horizon inference."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

ACTION_DIM = 10
RAW_ACTION_DIM = 32
ACTION_HORIZON = 10
EXECUTE_STEPS = 5
MAX_ACTION_DELTA_RAD = 0.08
ARTIFACT_VERSION = "berkeley_openpi_actor_v1"
SIDECAR_NAMES = (
    "norm_stats.json",
    "contract_manifest.json",
    "openpi_config.json",
    "artifact_manifest.json",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json(value: object) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def _write_json_once(path: Path, value: object) -> None:
    payload = _canonical_json(value)
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"refusing to overwrite a different actor sidecar: {path}")
        return
    path.write_text(payload, encoding="utf-8")


def materialize_actor_sidecars(
    actor_dir: Path | str,
    *,
    norm_stats_path: Path | str,
    contract_manifest: Mapping[str, object],
    openpi_config: Mapping[str, object],
) -> dict[str, object]:
    """Package the non-weight inputs required to reproduce actor inference."""
    actor_dir = Path(actor_dir).expanduser().resolve()
    weight_path = actor_dir / "model_state_dict" / "full_weights.pt"
    norm_stats_path = Path(norm_stats_path).expanduser().resolve()
    if not weight_path.is_file():
        raise FileNotFoundError(f"actor weight is missing: {weight_path}")
    if not norm_stats_path.is_file():
        raise FileNotFoundError(f"normalization stats are missing: {norm_stats_path}")
    actor_dir.mkdir(parents=True, exist_ok=True)

    packaged_stats = actor_dir / "norm_stats.json"
    if packaged_stats.exists():
        if _sha256(packaged_stats) != _sha256(norm_stats_path):
            raise FileExistsError(f"refusing to overwrite different normalization stats: {packaged_stats}")
    else:
        shutil.copyfile(norm_stats_path, packaged_stats)
    _write_json_once(actor_dir / "contract_manifest.json", dict(contract_manifest))
    _write_json_once(actor_dir / "openpi_config.json", dict(openpi_config))

    manifest = {
        "artifact_version": ARTIFACT_VERSION,
        "contract_version": contract_manifest.get("version"),
        "model_file": "model_state_dict/full_weights.pt",
        "model_sha256": _sha256(weight_path),
        "norm_stats_sha256": _sha256(packaged_stats),
        "contract_sha256": _sha256(actor_dir / "contract_manifest.json"),
        "openpi_config_sha256": _sha256(actor_dir / "openpi_config.json"),
    }
    _write_json_once(actor_dir / "artifact_manifest.json", manifest)
    return manifest


def validate_actor_artifact(actor_dir: Path | str) -> dict[str, object]:
    """Fail fast if an actor artifact is incomplete, inconsistent, or tampered."""
    actor_dir = Path(actor_dir).expanduser().resolve()
    for relative in SIDECAR_NAMES:
        path = actor_dir / relative
        if not path.is_file():
            raise FileNotFoundError(f"required actor sidecar is missing: {path}")
    weight_path = actor_dir / "model_state_dict" / "full_weights.pt"
    if not weight_path.is_file():
        raise FileNotFoundError(f"actor weight is missing: {weight_path}")

    try:
        manifest = json.loads((actor_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
        contract = json.loads((actor_dir / "contract_manifest.json").read_text(encoding="utf-8"))
        openpi_config = json.loads((actor_dir / "openpi_config.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"invalid actor sidecar JSON: {exc}") from exc

    if manifest.get("artifact_version") != ARTIFACT_VERSION:
        raise ValueError(f"unsupported actor artifact version: {manifest.get('artifact_version')!r}")
    if contract.get("version") != manifest.get("contract_version"):
        raise ValueError("contract version differs from artifact manifest")
    if contract.get("action", {}).get("shape") != [ACTION_DIM]:
        raise ValueError(f"contract action shape must be [{ACTION_DIM}]")
    if len(contract.get("joint_names", [])) != ACTION_DIM:
        raise ValueError(f"contract joint_names must contain {ACTION_DIM} entries")
    required_config = {
        "config_name": "pi05_berkeley_reach",
        "action_horizon": ACTION_HORIZON,
        "execute_steps": EXECUTE_STEPS,
    }
    for key, expected in required_config.items():
        if openpi_config.get(key) != expected:
            raise ValueError(f"OpenPI config {key} must be {expected!r}, got {openpi_config.get(key)!r}")

    checks = {
        "model_sha256": weight_path,
        "norm_stats_sha256": actor_dir / "norm_stats.json",
        "contract_sha256": actor_dir / "contract_manifest.json",
        "openpi_config_sha256": actor_dir / "openpi_config.json",
    }
    for field, path in checks.items():
        actual = _sha256(path)
        if manifest.get(field) != actual:
            label = field.removesuffix("_sha256")
            raise ValueError(f"{label} checksum differs from actor artifact manifest")
    return manifest


@dataclass(frozen=True)
class ChunkPrediction:
    raw_chunk: torch.Tensor
    action_chunk: torch.Tensor
    commands: torch.Tensor
    inference_seconds: float


@dataclass(frozen=True)
class ActionStep:
    action: torch.Tensor
    replanned: bool
    inference_seconds: float | None


class OpenPIActor:
    """Minimal five-of-ten receding-horizon wrapper around an RLInf OpenPI model."""

    def __init__(
        self,
        model: Any,
        *,
        action_horizon: int = ACTION_HORIZON,
        execute_steps: int = EXECUTE_STEPS,
        model_checksum: str | None = None,
    ):
        if action_horizon != ACTION_HORIZON:
            raise ValueError(f"action_horizon must be {ACTION_HORIZON}, got {action_horizon}")
        if execute_steps != EXECUTE_STEPS:
            raise ValueError(f"execute_steps must be {EXECUTE_STEPS}, got {execute_steps}")
        self.model = model
        self.action_horizon = action_horizon
        self.execute_steps = execute_steps
        self.model_checksum = model_checksum
        self._commands: list[torch.Tensor] = []
        self._stale_action_count = 0

    @property
    def pending_steps(self) -> int:
        return len(self._commands)

    @property
    def stale_action_count(self) -> int:
        return self._stale_action_count

    def reset(self) -> None:
        self._commands.clear()

    @staticmethod
    def _prepare_observation(observation: Mapping[str, Any]) -> dict[str, Any]:
        prepared = dict(observation)
        prepared.setdefault("wrist_images", None)
        prepared.setdefault("extra_view_images", None)
        states = prepared.get("states")
        images = prepared.get("main_images")
        tasks = prepared.get("task_descriptions")
        if not isinstance(states, torch.Tensor) or tuple(states.shape) != (1, ACTION_DIM):
            shape = tuple(states.shape) if isinstance(states, torch.Tensor) else None
            raise ValueError(f"actor states must have shape [1, {ACTION_DIM}], got {shape}")
        if states.dtype != torch.float32 or not torch.isfinite(states).all():
            raise ValueError("actor states must contain finite float32 values")
        if not isinstance(images, torch.Tensor) or tuple(images.shape) != (1, 224, 224, 3):
            shape = tuple(images.shape) if isinstance(images, torch.Tensor) else None
            raise ValueError(f"actor main_images must have shape [1, 224, 224, 3], got {shape}")
        if images.dtype != torch.uint8:
            raise TypeError(f"actor main_images must use uint8, got {images.dtype}")
        if not isinstance(tasks, list) or len(tasks) != 1 or not isinstance(tasks[0], str):
            raise ValueError("actor task_descriptions must contain one string")
        return prepared

    def predict_chunk(self, observation: Mapping[str, Any], *, seed: int) -> ChunkPrediction:
        prepared = self._prepare_observation(observation)
        torch.manual_seed(int(seed))
        started = time.perf_counter()
        with torch.inference_mode():
            actions, info = self.model.predict_action_batch(
                prepared, mode="eval", compute_values=False
            )
        inference_seconds = time.perf_counter() - started
        raw = info.get("model_actions")
        if not isinstance(actions, torch.Tensor) or tuple(actions.shape) != (1, ACTION_HORIZON, ACTION_DIM):
            shape = tuple(actions.shape) if isinstance(actions, torch.Tensor) else None
            raise ValueError(f"OpenPI unnormalized actions must have shape [1, 10, 10], got {shape}")
        if not isinstance(raw, torch.Tensor) or tuple(raw.shape) != (1, ACTION_HORIZON, RAW_ACTION_DIM):
            shape = tuple(raw.shape) if isinstance(raw, torch.Tensor) else None
            raise ValueError(f"OpenPI raw actions must have shape [1, 10, 32], got {shape}")
        if not torch.isfinite(actions).all() or not torch.isfinite(raw).all():
            raise ValueError("OpenPI returned non-finite actions")
        return ChunkPrediction(
            raw_chunk=raw,
            action_chunk=actions,
            commands=actions[:, :EXECUTE_STEPS],
            inference_seconds=inference_seconds,
        )

    def next_action(self, observation: Mapping[str, Any], *, seed: int) -> ActionStep:
        inference_seconds = None
        replanned = not self._commands
        if replanned:
            prediction = self.predict_chunk(observation, seed=seed)
            self._commands = [prediction.commands[:, index].clone() for index in range(EXECUTE_STEPS)]
            inference_seconds = prediction.inference_seconds
        return ActionStep(
            action=self._commands.pop(0),
            replanned=replanned,
            inference_seconds=inference_seconds,
        )


def limit_action_delta(
    requested: torch.Tensor,
    current: torch.Tensor,
    *,
    max_delta: float = MAX_ACTION_DELTA_RAD,
) -> tuple[torch.Tensor, float, float]:
    """Apply the frozen per-control-step delta limit and expose both deltas."""
    if tuple(requested.shape) != (1, ACTION_DIM) or tuple(current.shape) != (1, ACTION_DIM):
        raise ValueError("requested and current actions must both have shape [1, 10]")
    if requested.dtype != torch.float32 or current.dtype != torch.float32:
        raise TypeError("requested and current actions must both use float32")
    if not torch.isfinite(requested).all() or not torch.isfinite(current).all():
        raise ValueError("requested and current actions must be finite")
    if max_delta <= 0:
        raise ValueError(f"max_delta must be positive, got {max_delta}")
    delta = requested - current
    limited = current + torch.clamp(delta, min=-max_delta, max=max_delta)
    return limited, float(delta.abs().max().item()), float((limited - current).abs().max().item())


def load_openpi_actor(
    actor_dir: Path | str,
    *,
    device: str = "cuda:0",
    expected_config_name: str = "pi05_berkeley_reach",
) -> OpenPIActor:
    """Load only the OpenPI policy and inference transforms from one packaged checkpoint."""
    actor_dir = Path(actor_dir).expanduser().resolve()
    manifest = validate_actor_artifact(actor_dir)
    openpi_config = json.loads((actor_dir / "openpi_config.json").read_text(encoding="utf-8"))
    if openpi_config["config_name"] != expected_config_name:
        raise ValueError(
            f"actor uses {openpi_config['config_name']!r}, CLI requested {expected_config_name!r}"
        )
    if not torch.cuda.is_available() and device.startswith("cuda"):
        raise RuntimeError("OpenPI actor evaluation requires CUDA")

    from omegaconf import OmegaConf
    from rlinf.models.embodiment.openpi import get_model

    cfg = OmegaConf.create(
        {
            "model_path": str(actor_dir),
            "openpi": {
                "config_name": openpi_config["config_name"],
                "num_images_in_input": int(openpi_config.get("num_images_in_input", 1)),
                "action_chunk": ACTION_HORIZON,
                "action_env_dim": ACTION_DIM,
                "num_steps": int(openpi_config.get("denoise_steps", 5)),
                "train_expert_only": True,
                "sft_image_augmentation": False,
            },
            "openpi_data": {"norm_stats_path": str(actor_dir / "norm_stats.json")},
        }
    )
    model = get_model(cfg, torch_dtype=torch.bfloat16).to(device).eval()
    return OpenPIActor(
        model,
        action_horizon=ACTION_HORIZON,
        execute_steps=EXECUTE_STEPS,
        model_checksum=str(manifest["model_sha256"]),
    )
