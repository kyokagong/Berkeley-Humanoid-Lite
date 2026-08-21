# SFT v4 step 5000 视频设计

## 目标

只展示 `sft_v4/checkpoints/global_step_5000` 的当前闭环效果，不选择 checkpoint，不运行正式
validation/acceptance，不推进 DAgger 或 RL。

## 设计

- 使用 `reach_seed_registry_v4.json` 的前 4 个 `schema_smoke` seeds，避免消耗正式评测 split。
- 复用 `eval_rlinf_openpi.py`、真实 `IsaaclabBerkeleyReachEnv` 和已有 `RecordVideo`；仅增加可选
  `--video-dir`。
- 每个 episode 单独 flush 为 20 FPS MP4，画面就是策略输入的 224×224 `camera_top`。
- 将 step 5000 权重复制到独立 visualization actor 并补齐 stats/contract/config sidecars；源 checkpoint 不改动。
- JSON 只作为这 4 个诊断 episodes 的说明，不作为 Task 13 gate。

## 验证

- CLI 单元测试验证 video path 和 env video config。
- 真实 Isaac rollout 后用 `ffprobe` 验证 MP4 可解码、帧数大于 1、20 FPS。
- 视频 report 的 actor checksum 必须等于 step 5000 权重 checksum。
