"""Inject the real checkpoint into LingBot-v2's FSDP2 meta-load path."""

from __future__ import annotations

import os
from pathlib import Path
from types import MethodType


def main() -> None:
    checkpoint = Path(os.environ["LINGBOT_VLA_V2_CHECKPOINT"]).resolve()
    output_dir = Path(os.environ["VLA_OUTPUT_DIR"]).resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"LingBot-v2 checkpoint directory does not exist: {checkpoint}")

    from lingbot_memory import LingBotMemoryRecorder, aggregate_rank_reports
    from tasks.vla import train_lingbotvla as upstream

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    recorder = LingBotMemoryRecorder(output_dir, rank=rank, local_rank=local_rank)
    native_build_model = upstream.build_foundation_model
    native_parallelize = upstream.build_parallelize_model
    native_build_optimizer = upstream.build_optimizer

    def build_model_with_memory(*args, **kwargs):
        model = native_build_model(*args, **kwargs)
        recorder.track_model(model)
        recorder.record("after_model_load")
        return model

    def parallelize_with_checkpoint(model, *args, **kwargs):
        if kwargs.get("init_device") == "meta":
            if kwargs.get("weights_path") not in (None, str(checkpoint)):
                raise ValueError("conflicting FSDP2 checkpoint paths")
            kwargs["weights_path"] = str(checkpoint)
        parallel_model = native_parallelize(model, *args, **kwargs)
        recorder.track_model(parallel_model)
        recorder.record("after_fsdp_wrap")
        forward_count = 0

        def after_forward(_module, _inputs, _output):
            nonlocal forward_count
            forward_count += 1
            if forward_count <= 2:
                recorder.record(f"after_forward_step_{forward_count}")

        parallel_model.register_forward_hook(after_forward)
        return parallel_model

    def build_optimizer_with_memory(model, *args, **kwargs):
        optimizer = native_build_optimizer(model, *args, **kwargs)
        recorder.validate_optimizer(optimizer)
        recorder.record("after_optimizer_create")
        native_step = optimizer.step
        step_count = 0

        def step_with_memory(_optimizer, *step_args, **step_kwargs):
            nonlocal step_count
            step_count += 1
            if step_count <= 2:
                recorder.record(f"after_backward_step_{step_count}")
            result = native_step(*step_args, **step_kwargs)
            recorder.validate_optimizer(optimizer)
            if step_count <= 2:
                recorder.record(f"after_optimizer_step_{step_count}")
            return result

        optimizer.step = MethodType(step_with_memory, optimizer)
        return optimizer

    def reject_teacher(*_args, **_kwargs):
        raise RuntimeError("Stage 1 training forbids depth/video teacher loading")

    upstream.build_foundation_model = build_model_with_memory
    upstream.build_parallelize_model = parallelize_with_checkpoint
    upstream.build_optimizer = build_optimizer_with_memory
    upstream.build_depth_model = reject_teacher
    upstream.build_video_model = reject_teacher
    upstream.main()

    if rank == 0:
        report = aggregate_rank_reports(
            output_dir,
            world_size=world_size,
            limit_bytes=int(21.5 * 1024**3),
        )
        if report["status"] != "passed":
            raise RuntimeError(
                f"LingBot memory gate failed: peak={report['max_peak_reserved_bytes']} "
                f"limit={report['memory_limit_bytes']}"
            )


if __name__ == "__main__":
    main()
