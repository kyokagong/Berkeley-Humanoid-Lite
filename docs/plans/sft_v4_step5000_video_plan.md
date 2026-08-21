# SFT v4 Step 5000 Video Execution Plan

**Goal:** 用真实 Isaac 视频展示最终 SFT checkpoint 的当前效果。

**Architecture:** 给现有 evaluator 增加可选 `RecordVideo` 包装；使用独立 visualization actor 和
schema-smoke seeds，保持正式 validation/acceptance 未触碰。

**Constraints:** 不使用 Git；不使用 mock；不运行后续 checkpoint selection、acceptance、DAgger 或 RL。

- [ ] 在 `tests/vla/test_eval_rlinf_openpi_cli.py` 写 video CLI/env config RED test。
- [ ] 在 `scripts/vla/eval_rlinf_openpi.py` 最小实现 `--video-dir`、wrapper 和 per-episode flush。
- [ ] 构建独立 step 5000 actor artifact，校验 checksum。
- [ ] 运行 4 个 schema-smoke episodes 并录制 MP4。
- [ ] 用 ffprobe 和 JSON report 验证并展示视频。
