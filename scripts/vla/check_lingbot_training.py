"""Fail-fast checks for the real four-GPU LingBot-v2 training launch."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import torch
import yaml


REQUIRED_PACKAGE_VERSIONS = {
    "torch": "2.8.0",
    "torchvision": "0.23.0",
    "torchaudio": "2.8.0",
    "transformers": "4.57.3",
    "tokenizers": "0.22.2",
    "datasets": "3.6.0",
    "huggingface-hub": "0.34.3",
    "safetensors": "0.5.3",
    "numpy": "1.26.4",
    "opencv-python-headless": "4.11.0.86",
    "flash-attn": "2.8.3",
    "lerobot": "0.4.2",
    "lingbotvla": "0.0.1",
}


def validate_package_versions(installed: dict[str, str]) -> None:
    mismatches = [
        f"{package}: required {required}, got {installed.get(package, 'not installed')}"
        for package, required in REQUIRED_PACKAGE_VERSIONS.items()
        if installed.get(package) != required
    ]
    if mismatches:
        raise RuntimeError("LingBot training dependency drift:\n" + "\n".join(mismatches))


def _required_path(cli_value: str | None, environment_name: str, kind: str) -> Path:
    value = cli_value or os.environ.get(environment_name)
    if not value:
        raise ValueError(f"{environment_name} is required")
    path = Path(value).expanduser().resolve()
    if kind == "directory" and not path.is_dir():
        raise FileNotFoundError(f"{environment_name} directory does not exist: {path}")
    if kind == "file" and not path.is_file():
        raise FileNotFoundError(f"{environment_name} file does not exist: {path}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _cuda_driver_link_stub() -> Path:
    for entry in os.environ.get("LIBRARY_PATH", "").split(os.pathsep):
        if entry and (Path(entry) / "libcuda.so").is_file():
            return Path(entry).resolve()
    raise RuntimeError(
        "LIBRARY_PATH must include a directory containing libcuda.so so Triton can link fused kernels"
    )


def materialize_robot_config(source: Path, norm_stats: Path, destination: Path) -> None:
    config = yaml.safe_load(source.read_text())
    config["norm_stats"] = str(norm_stats.resolve())
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(config, sort_keys=False))


def validate_output_directory(output: Path, *, resume: bool) -> Path | None:
    if not output.exists() or not any(output.iterdir()):
        if resume:
            raise FileNotFoundError(f"resume requires a distributed checkpoint under: {output}")
        return None
    if not resume:
        raise FileExistsError(f"refusing to reuse non-empty output directory: {output}")

    checkpoints = []
    for path in (output / "checkpoints").glob("global_step_*"):
        match = re.fullmatch(r"global_step_(\d+)", path.name)
        if match and (path / "model/.metadata").is_file() and (path / "optimizer/.metadata").is_file():
            checkpoints.append((int(match.group(1)), path))
    if not checkpoints:
        raise FileNotFoundError(f"resume requires a complete distributed checkpoint under: {output}")
    return max(checkpoints)[1]


def validate_dataset_manifest(manifest: dict, *, expected_episodes: int) -> None:
    if manifest.get("episodes") != expected_episodes:
        raise ValueError(
            f"expected {expected_episodes} episodes, got dataset manifest: {manifest}"
        )
    if manifest.get("frames", 0) < expected_episodes:
        raise ValueError(f"dataset has fewer frames than episodes: {manifest}")
    if manifest.get("fps") != 20:
        raise ValueError("dataset must be 20 Hz")
    image_features = sorted(
        name
        for name in manifest.get("features", {})
        if name.startswith("observation.images.")
    )
    if image_features != ["observation.images.camera_top"]:
        raise ValueError(f"dataset must contain exactly one camera_top video, got {image_features}")
    depth_sidecar = manifest.get("depth_sidecar", {})
    if depth_sidecar.get("directory") != "camera_chest_depth":
        raise ValueError(f"dataset has invalid depth sidecar directory: {depth_sidecar}")
    if depth_sidecar.get("encoding") != "uint16_png_mm" or depth_sidecar.get("scale_m") != 0.001:
        raise ValueError(f"dataset has invalid depth sidecar encoding: {depth_sidecar}")


def _validate_with_native_parser(lingbot: Path, config_path: Path) -> None:
    code = """
import sys
from tasks.vla.train_lingbotvla import Arguments
from lingbotvla.utils.arguments import parse_args

sys.argv = ["native-config-check", sys.argv[1]]
args = parse_args(Arguments)
assert args.model.config_key == "LingbotVLAV2Config"
assert args.data.data_name == "berkeley_humanoid_lite"
assert args.train.data_parallel_mode == "fsdp2"
assert args.train.data_parallel_size == 4
assert args.train.gradient_accumulation_steps == 1
assert args.train.align_params == {}
print("NATIVE_CONFIG_OK")
"""
    environment = os.environ.copy()
    environment.update(
        {
            "LOCAL_RANK": "0",
            "RANK": "0",
            "WORLD_SIZE": "4",
            "MPLCONFIGDIR": "/tmp/berkeley-lingbot-preflight-matplotlib",
            "PYTHONPATH": str(lingbot)
            + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""),
        }
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(config_path)],
        cwd=lingbot,
        env=environment,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or "NATIVE_CONFIG_OK" not in result.stdout:
        raise RuntimeError(
            "LingBot native config parser rejected the training config:\n"
            + result.stdout
            + result.stderr
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lingbot-path")
    parser.add_argument("--checkpoint")
    parser.add_argument("--qwen-path")
    parser.add_argument("--dataset", default="outputs/vla/datasets/lerobot_v3")
    parser.add_argument(
        "--config",
        default="configs/vla/berkeley_humanoid_lite_lingbot_v2_4x4090.yaml",
    )
    parser.add_argument(
        "--robot-config",
        default="configs/vla/robot_configs/berkeley_humanoid_lite.yaml",
    )
    parser.add_argument("--norm-stats", default="assets/norm_stats/berkeley_humanoid_lite.json")
    parser.add_argument("--joint-manifest", default="outputs/vla/contracts/joint_order.json")
    parser.add_argument("--output-dir")
    parser.add_argument("--report")
    parser.add_argument("--runtime-robot-config")
    parser.add_argument("--expected-episodes", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if sys.version_info < (3, 11):
        raise RuntimeError(f"Python >=3.11 is required, got {platform.python_version()}")
    torch_version = torch.__version__.split("+", 1)[0]
    if torch_version != "2.8.0":
        raise RuntimeError(f"PyTorch 2.8.0 baseline is required, got {torch.__version__}")
    installed_versions = {}
    for package in REQUIRED_PACKAGE_VERSIONS:
        try:
            installed_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            installed_versions[package] = "not installed"
    validate_package_versions(installed_versions)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if torch.cuda.device_count() != 4:
        raise RuntimeError(f"exactly four visible GPUs are required, got {torch.cuda.device_count()}")

    gpus = []
    for index in range(4):
        properties = torch.cuda.get_device_properties(index)
        if "4090" not in properties.name and properties.total_memory < 24_000_000_000:
            raise RuntimeError(
                f"GPU {index} must be an RTX 4090 or have >=24 GB, got "
                f"{properties.name} with {properties.total_memory} bytes"
            )
        gpus.append(
            {
                "rank": index,
                "name": properties.name,
                "memory_bytes": properties.total_memory,
                "compute_capability": f"{properties.major}.{properties.minor}",
            }
        )

    lingbot = _required_path(args.lingbot_path, "LINGBOT_VLA_V2_PATH", "directory")
    checkpoint = _required_path(args.checkpoint, "LINGBOT_VLA_V2_CHECKPOINT", "directory")
    qwen = _required_path(args.qwen_path, "QWEN3VL_PATH", "directory")
    output_value = args.output_dir or os.environ.get("VLA_OUTPUT_DIR")
    if not output_value:
        raise ValueError("VLA_OUTPUT_DIR is required")
    output = Path(output_value).expanduser().resolve()
    dataset = Path(args.dataset).resolve()
    config_path = Path(args.config).resolve()
    robot_config = Path(args.robot_config).resolve()
    norm_stats = Path(args.norm_stats).resolve()
    joint_manifest = Path(args.joint_manifest).resolve()

    required_files = [
        lingbot / "train.sh",
        lingbot / "tasks/vla/train_lingbotvla.py",
        lingbot / "lingbotvla/data/vla_data/utils.py",
        checkpoint / "config.json",
        qwen / "config.json",
        dataset / "berkeley_manifest.json",
        config_path,
        robot_config,
        norm_stats,
        joint_manifest,
    ]
    missing = [str(path) for path in required_files if not path.is_file()]
    if not list(checkpoint.glob("*.safetensors")):
        missing.append(f"{checkpoint}/*.safetensors")
    if missing:
        raise FileNotFoundError("required real training assets are missing:\n" + "\n".join(missing))
    for protected in (lingbot, checkpoint, qwen, dataset):
        if output == protected or _is_relative_to(output, protected):
            raise ValueError(f"output directory must be isolated from inputs: {output} is under {protected}")
    resume_checkpoint = validate_output_directory(output, resume=args.resume)

    config = yaml.safe_load(config_path.read_text())
    train = config["train"]
    if not (
        train["data_parallel_mode"] == "fsdp2"
        and train["enable_full_shard"]
        and train["init_device"] == "meta"
        and train["train_expert_only"]
        and train["align_params"] == {}
    ):
        raise ValueError("training config does not satisfy the 4x4090 FSDP2 contract")
    _validate_with_native_parser(lingbot, config_path)
    dataset_manifest = json.loads((dataset / "berkeley_manifest.json").read_text())
    validate_dataset_manifest(
        dataset_manifest,
        expected_episodes=args.expected_episodes,
    )
    cuda_driver_link_stub = _cuda_driver_link_stub()

    report = {
        "status": "passed",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "packages": installed_versions,
        "gpus": gpus,
        "lingbot_path": str(lingbot),
        "checkpoint": str(checkpoint),
        "qwen_path": str(qwen),
        "dataset": str(dataset),
        "output_dir": str(output),
        "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint else None,
        "native_config_parse": "passed",
        "cuda_driver_link_stub": str(cuda_driver_link_stub),
        "hashes": {
            "training_config": _sha256(config_path),
            "robot_config": _sha256(robot_config),
            "norm_stats": _sha256(norm_stats),
            "joint_manifest": _sha256(joint_manifest),
            "dataset_manifest": _sha256(dataset / "berkeley_manifest.json"),
            "lingbot_training_entry": _sha256(lingbot / "tasks/vla/train_lingbotvla.py"),
        },
    }
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    if args.runtime_robot_config:
        materialize_robot_config(
            robot_config,
            norm_stats,
            Path(args.runtime_robot_config),
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
