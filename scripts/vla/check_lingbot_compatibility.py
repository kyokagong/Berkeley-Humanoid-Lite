"""Run real single-GPU LingBot-v2 compatibility checks on Berkeley data."""

from __future__ import annotations

import argparse
import atexit
import json
import os
import socket
import sys
import time
from pathlib import Path

import torch


DISABLED_ALIGNMENT_PREFIXES = (
    "model.current_video_align_",
    "model.depth_align_",
    "model.future_depth_align_",
    "model.future_video_align_",
    "model.current_shared_task_proj.",
    "model.future_shared_task_proj.",
)


def validate_checkpoint_coverage(
    active_names: set[str], checkpoint_names: set[str]
) -> list[str]:
    missing = sorted(active_names - checkpoint_names)
    if missing:
        raise RuntimeError(f"checkpoint is missing active model weights: {missing[:10]}")
    extras = sorted(checkpoint_names - active_names)
    unknown = [
        name for name in extras if not name.startswith(DISABLED_ALIGNMENT_PREFIXES)
    ]
    if unknown:
        raise RuntimeError(f"checkpoint has unexpected non-alignment weights: {unknown[:10]}")
    return extras


def validate_optimizer_parameters(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> None:
    trainable = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    frozen = {id(parameter) for parameter in model.parameters() if not parameter.requires_grad}
    optimizer_parameters = {
        id(parameter) for group in optimizer.param_groups for parameter in group["params"]
    }
    if optimizer_parameters & frozen:
        raise RuntimeError("optimizer contains frozen parameters")
    if optimizer_parameters != trainable:
        missing = len(trainable - optimizer_parameters)
        extra = len(optimizer_parameters - trainable)
        raise RuntimeError(f"optimizer/trainable mismatch: missing={missing}, extra={extra}")


def _tensor_shapes(batch: dict) -> dict[str, list[int]]:
    return {
        name: list(value.shape)
        for name, value in batch.items()
        if isinstance(value, torch.Tensor)
    }


def _cuda_memory(device: torch.device) -> dict[str, int]:
    return {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def _to_device(batch: dict, device: torch.device) -> dict:
    return {
        name: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for name, value in batch.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lingbot-path", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--qwen-path", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--robot-config-root", required=True, type=Path)
    parser.add_argument("--norm-stats", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    cli = parser.parse_args()

    for path in (
        cli.lingbot_path,
        cli.checkpoint,
        cli.qwen_path,
        cli.dataset,
        cli.config,
        cli.robot_config_root,
        cli.norm_stats,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    sys.path.insert(0, str(cli.lingbot_path.resolve()))
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "4")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from tasks.vla.train_lingbotvla import Arguments
    from lingbotvla.data import VLADataCollatorWithPacking, build_vla_dataset
    from lingbotvla.distributed.parallel_state import init_parallel_state
    from lingbotvla.models import build_foundation_model, build_processor
    from lingbotvla.models.config_registry import get_config_registry
    from lingbotvla.optim import build_optimizer
    from lingbotvla.utils.arguments import parse_args
    original_argv = sys.argv
    sys.argv = [
        "compatibility",
        str(cli.config.resolve()),
        "--model.model_path",
        str(cli.checkpoint.resolve()),
        "--model.tokenizer_path",
        str(cli.qwen_path.resolve()),
        "--data.train_path",
        str(cli.dataset.resolve()),
        "--data.robot_config_root",
        str(cli.robot_config_root.resolve()),
        "--data.norm_stats_file",
        str(cli.norm_stats.resolve()),
    ]
    try:
        args = parse_args(Arguments)
    finally:
        sys.argv = original_argv

    config_kwargs = {**vars(args.model), **vars(args.train)}
    # The official checkpoint contains native depth/video alignment heads. Stage 1
    # intentionally omits those modules with align_params={}, so use the same
    # non-strict load mode as LingBot's FSDP2 meta-loading path and independently
    # prove below that every active parameter is present in the checkpoint.
    config_kwargs["post_training"] = False
    config_cls = get_config_registry().get_config_cls_from_config_key(args.model.config_key)(
        **config_kwargs
    )
    processor = build_processor(args.model.tokenizer_path)
    args.data.chunk_size = args.train.chunk_size
    dataset = build_vla_dataset(
        dataset_config=args.data,
        model_config=args.model,
        config=config_cls,
        processor=processor,
        use_depth_align=False,
    )
    collator = VLADataCollatorWithPacking()
    single_cpu = collator([dataset[0]])
    pair_cpu = collator([dataset[0], dataset[1]])

    if single_cpu["state"].shape != (1, 55):
        raise RuntimeError(f"unexpected single state shape: {single_cpu['state'].shape}")
    if single_cpu["actions"].shape != (1, 50, 55):
        raise RuntimeError(f"unexpected single action shape: {single_cpu['actions'].shape}")
    if pair_cpu["state"].shape != (2, 55) or pair_cpu["actions"].shape != (2, 50, 55):
        raise RuntimeError("native batch-of-two shape contract failed")
    if single_cpu["state_joint_mask"].sum().item() != 10:
        raise RuntimeError("canonical state mask must expose exactly ten Berkeley joints")
    if single_cpu["joint_mask"].sum().item() != 500:
        raise RuntimeError("canonical action mask must expose 10 joints across 50 steps")

    device = torch.device(cli.device)
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        port = server.getsockname()[1]
    torch.distributed.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=0,
        world_size=1,
    )
    atexit.register(torch.distributed.destroy_process_group)
    init_parallel_state(dp_size=1, dp_mode="fsdp2")

    timings: dict[str, float] = {}
    memory: dict[str, dict[str, int]] = {}
    started = time.perf_counter()
    model = build_foundation_model(
        config_path="lingbot_vla_v2",
        config_cls=config_cls,
        weights_path=str(cli.checkpoint.resolve()),
        torch_dtype="bfloat16",
        init_device="cpu",
        config_kwargs=config_kwargs,
        moe_implementation=args.model.moe_implementation,
    )
    timings["load_checkpoint_seconds"] = time.perf_counter() - started

    checkpoint_index = json.loads(
        (cli.checkpoint / "model.safetensors.index.json").read_text()
    )
    checkpoint_names = set(checkpoint_index["weight_map"])
    parameter_names = {name for name, _ in model.named_parameters()}
    buffer_names = {name for name, _ in model.named_buffers()}
    active_names = parameter_names | (buffer_names & checkpoint_names)
    ignored_alignment_weights = validate_checkpoint_coverage(active_names, checkpoint_names)

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    frozen_qwen = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if ".qwenvl." in name
    ]
    if not frozen_qwen or any(parameter.requires_grad for _, parameter in frozen_qwen):
        raise RuntimeError("Qwen parameters are not fully frozen")

    started = time.perf_counter()
    model.to(device)
    timings["move_to_gpu_seconds"] = time.perf_counter() - started
    memory["model_on_gpu"] = _cuda_memory(device)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    optimizer = build_optimizer(
        model,
        lr=args.train.lr,
        optimizer_type=args.train.optimizer,
        post_training=True,
    )
    validate_optimizer_parameters(model, optimizer)
    optimizer_parameter_count = sum(
        parameter.numel() for group in optimizer.param_groups for parameter in group["params"]
    )

    single = _to_device(single_cpu, device)
    pair = _to_device(pair_cpu, device)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        started = time.perf_counter()
        single_outputs = model(**single)
        timings["single_forward_seconds"] = time.perf_counter() - started
        single_loss = single_outputs[0]
        if not torch.isfinite(single_loss):
            raise RuntimeError("single-sample loss is not finite")
        memory["single_forward"] = _cuda_memory(device)

        started = time.perf_counter()
        pair_outputs = model(**pair)
        timings["batch_two_forward_seconds"] = time.perf_counter() - started
        pair_loss = pair_outputs[0]
        if not torch.isfinite(pair_loss):
            raise RuntimeError("batch-of-two loss is not finite")
        memory["batch_two_forward"] = _cuda_memory(device)

    del pair_outputs, pair
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        backward_outputs = model(**single)
        backward_loss = backward_outputs[0]
    backward_loss.backward()
    timings["single_backward_seconds"] = time.perf_counter() - started
    memory["single_backward"] = _cuda_memory(device)

    if any(parameter.grad is not None for _, parameter in frozen_qwen):
        raise RuntimeError("frozen Qwen parameters received gradients")
    trainable_gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    if not trainable_gradients:
        raise RuntimeError("no trainable action-expert gradient was produced")
    if any(not torch.isfinite(gradient).all() for gradient in trainable_gradients):
        raise RuntimeError("non-finite action-expert gradient")

    optimizer.zero_grad(set_to_none=True)
    del backward_outputs
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    # Match LingBot-v2's official deployment path: training disables KV cache,
    # while iterative flow-matching inference requires the cached visual/language prefix.
    model.config.use_cache = True
    model.model.config.use_cache = True
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        started = time.perf_counter()
        canonical_actions = model.sample_actions(
            images=single["images"],
            img_masks=single["img_masks"],
            lang_tokens=single["lang_tokens"],
            lang_masks=single["lang_masks"],
            state=single["state"],
            image_grid_thw=single.get("image_grid_thw"),
        )
        timings["sample_actions_seconds"] = time.perf_counter() - started
    memory["sample_actions"] = _cuda_memory(device)
    if canonical_actions.shape != (1, 50, 55) or not torch.isfinite(canonical_actions).all():
        raise RuntimeError(f"invalid canonical action output: {canonical_actions.shape}")

    native_item = dataset.feature_transform.unapply(
        {
            "actions": canonical_actions[0].float().cpu(),
            "state": single_cpu["state"][0],
            "state_joint_mask": single_cpu["state_joint_mask"][0],
            "action_joint_mask": single_cpu["action_joint_mask"][0],
        }
    )
    native_actions = native_item["action"]
    if native_actions.shape != (50, 10) or not torch.isfinite(native_actions).all():
        raise RuntimeError(f"invalid Berkeley action output: {native_actions.shape}")

    report = {
        "status": "passed",
        "checkpoint": str(cli.checkpoint.resolve()),
        "qwen_path": str(cli.qwen_path.resolve()),
        "dataset_length": len(dataset),
        "single_shapes": _tensor_shapes(single_cpu),
        "batch_two_shapes": _tensor_shapes(pair_cpu),
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "optimizer_parameters": optimizer_parameter_count,
        "frozen_qwen_parameters": sum(parameter.numel() for _, parameter in frozen_qwen),
        "frozen_qwen_gradients_none": True,
        "checkpoint_active_weights_complete": True,
        "ignored_disabled_alignment_weights": ignored_alignment_weights,
        "trainable_gradient_tensor_count": len(trainable_gradients),
        "single_loss": float(single_loss),
        "batch_two_loss": float(pair_loss),
        "backward_loss": float(backward_loss.detach()),
        "canonical_action_shape": list(canonical_actions.shape),
        "native_action_shape": list(native_actions.shape),
        "timings": timings,
        "cuda_memory": memory,
    }
    cli.report.parent.mkdir(parents=True, exist_ok=True)
    cli.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    torch.distributed.destroy_process_group()
    atexit.unregister(torch.distributed.destroy_process_group)


if __name__ == "__main__":
    main()
