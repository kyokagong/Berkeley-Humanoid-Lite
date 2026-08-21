"""Verify the real combined RLInf, OpenPI, LeRobot, CUDA, and Isaac runtime."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


TASK_ID = "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0"


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rlinf-root", type=Path, required=True)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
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


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    """Hash an artifact without reading the complete checkpoint into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def all_finite(value: object) -> bool:
    """Return whether all tensors nested in an observation are finite."""
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all().item())
    if isinstance(value, dict):
        return all(all_finite(item) for item in value.values())
    return True


def base_versions() -> dict[str, str]:
    """Read the immutable base versions recorded by the derived image."""
    required = {
        "python": "RLINF_BASE_PYTHON_VERSION",
        "torch": "RLINF_BASE_TORCH_VERSION",
        "cuda": "RLINF_BASE_CUDA_VERSION",
    }
    values = {key: os.environ.get(variable, "") for key, variable in required.items()}
    missing = [required[key] for key, value in values.items() if not value]
    if missing:
        raise RuntimeError(f"derived runtime did not record base versions: {missing}")
    return values


def validate_checkpoint(model_dir: Path) -> tuple[bool, str, dict[str, object]]:
    """Validate the user-confirmed LeRobot pi05 checkpoint and its exact hash."""
    config_path = model_dir / "config.json"
    weights_path = model_dir / "model.safetensors"
    if not model_dir.is_dir() or not config_path.is_file() or not weights_path.is_file():
        return False, "", {}

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("type") != "pi05":
        raise RuntimeError(f"checkpoint config type must be 'pi05', got {config.get('type')!r}")

    actual_sha256 = sha256_file(weights_path)
    expected_sha256 = os.environ.get("PI05_EXPECTED_SHA256", "")
    if not expected_sha256:
        raise RuntimeError("PI05_EXPECTED_SHA256 must contain the user-confirmed checkpoint hash")
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            "pi05 model.safetensors checksum mismatch: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )
    return True, actual_sha256, config


def run_isaac_smoke() -> dict[str, object]:
    """Reset and step one real Berkeley Isaac environment on CUDA."""
    if TASK_ID not in gym.registry:
        raise RuntimeError(f"Berkeley task is not registered: {TASK_ID}")

    cfg = BerkeleyFixedHandReachEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = "cuda:0"
    cfg.commands.left_ee_pose.debug_vis = False
    cfg.commands.right_ee_pose.debug_vis = False
    env = gym.make(TASK_ID, cfg=cfg)
    try:
        observations, _ = env.reset(seed=7)
        if not all_finite(observations):
            raise RuntimeError("Isaac reset produced non-finite observations")

        unwrapped = env.unwrapped
        action_term = unwrapped.action_manager.get_term("arm_action")
        robot = unwrapped.scene["robot"]
        action = robot.data.joint_pos[:, action_term._joint_ids].clone().to(torch.float32)
        observations, reward, terminated, truncated, infos = env.step(action)
        if not all_finite(observations) or not bool(torch.isfinite(reward).all().item()):
            raise RuntimeError("Isaac step produced non-finite observations or rewards")
        return {
            "task_id": TASK_ID,
            "num_envs": 1,
            "action_shape": list(action.shape),
            "reward": reward.detach().cpu().tolist(),
            "terminated": terminated.detach().cpu().tolist(),
            "truncated": truncated.detach().cpu().tolist(),
            "info_keys": sorted(infos),
        }
    finally:
        env.close()


def main() -> None:
    """Run every runtime gate and atomically publish its JSON evidence."""
    report: dict[str, object] = {
        "passed": False,
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "rlinf_root": str(args.rlinf_root.resolve()),
        "model": str(args.model.resolve()),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "berkeley_task_registered": TASK_ID in gym.registry,
        "rlinf_version": None,
        "openpi_import": False,
        "rlinf_openpi_runtime_import": False,
        "lerobot_pi05_import": False,
        "pi05_checkpoint_exists": False,
        "torch_changed_from_base": True,
        "cuda_tensor_smoke": False,
        "isaac_one_env_smoke": False,
    }
    try:
        if not args.rlinf_root.is_dir():
            raise RuntimeError(f"RLInf root does not exist: {args.rlinf_root}")

        recorded_base = base_versions()
        report["base_versions"] = recorded_base
        report["torch_changed_from_base"] = not (
            torch.__version__ == recorded_base["torch"]
            and str(torch.version.cuda) == recorded_base["cuda"]
            and report["python"] == recorded_base["python"]
        )
        if report["torch_changed_from_base"]:
            raise RuntimeError(
                "derived runtime changed Python/Torch/CUDA from the authoritative Isaac base"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        cuda_result = (torch.ones(8, device="cuda:0") * 2.0).sum().item()
        report["cuda_tensor_smoke"] = cuda_result == 16.0

        importlib.import_module("rlinf")
        report["rlinf_version"] = importlib.metadata.version("rlinf")

        openpi_module = importlib.import_module(
            "rlinf.models.embodiment.openpi_pytorch.pi0_model.pi0_config"
        )
        report["openpi_import"] = hasattr(openpi_module, "Pi0Config")

        importlib.import_module("openpi.transforms")
        runtime_module = importlib.import_module(
            "rlinf.models.embodiment.openpi.openpi_action_model"
        )
        report["rlinf_openpi_runtime_import"] = hasattr(
            runtime_module, "OpenPi0ForRLActionPrediction"
        )

        lerobot_module = importlib.import_module("lerobot.policies.pi05")
        report["lerobot_pi05_import"] = hasattr(lerobot_module, "PI05Policy")

        checkpoint_exists, checkpoint_sha256, checkpoint_config = validate_checkpoint(args.model)
        report["pi05_checkpoint_exists"] = checkpoint_exists
        report["pi05_model_sha256"] = checkpoint_sha256
        report["pi05_checkpoint_type"] = checkpoint_config.get("type")
        report["pi05_checkpoint_format"] = "lerobot"

        report["isaac_smoke"] = run_isaac_smoke()
        report["isaac_one_env_smoke"] = True
        report["passed"] = all(
            (
                report["cuda_available"],
                report["berkeley_task_registered"],
                report["rlinf_version"] == "0.4.0",
                report["openpi_import"],
                report["rlinf_openpi_runtime_import"],
                report["lerobot_pi05_import"],
                report["pi05_checkpoint_exists"],
                not report["torch_changed_from_base"],
                report["cuda_tensor_smoke"],
                report["isaac_one_env_smoke"],
            )
        )
        if not report["passed"]:
            raise RuntimeError("one or more runtime gates failed")
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(args.output)
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
