# Task 12 成功轨迹视频设计

## 目标

为 `scripts/vla/eval_lingbot_v2.py closed-loop` 增加成功 episode 的 MP4 保存能力，并使用第二档
step 1000 checkpoint 对原正式 Reach/Push 16 + 16 held-out seeds 完整复跑，生成真实成功视频。

## 接口与兼容性

- 新增可选参数 `--success-video-dir PATH`。
- 未传参数时保持当前行为：只保存失败视频，现有命令和报告兼容。
- 传入参数且 episode 成功时，保存到
  `PATH/<task>/episode_<index>_seed_<seed>_success.mp4`。
- 失败视频仍写入 `--failure-video-dir`，路径和命名不变。
- 分任务报告为成功 episode 增加 `success_video` 字段；失败 episode 为 `null`。
- 现有 `failure_video` 字段不改变含义。

## 真实复跑

使用 `formal_tier2_1000step_01` 的 step 1000 HF checkpoint、正式 robot config 和 tier2 norm stats。
Reach 使用 seeds 50000–50015，Push 使用 seeds 1050000–1050015；chunk 50、execution horizon 5、
20 Hz、max delta 0.08 rad、joint-limit margin 0.05 rad 均保持不变。

为避免覆盖原 Task 12 指标，复跑报告写入 `task12/success_video_rerun/`；成功视频写入
`task12/success_videos/`，失败视频写入 `task12/success_video_rerun/failure_videos/`。

## 测试与验收

1. 先增加单元测试，证明成功/失败分别选择正确目录和字段；在生产代码修改前测试必须因缺少新功能失败。
2. 修改评估器后运行全部纯 Python VLA 测试和 `compileall`。
3. 启动真实 LingBot native sidecar，并完整运行 Reach/Push 16 + 16。
4. 验收成功报告中的每个 `success_video` 都存在、非空、可由 FFmpeg/imageio 解码至少一帧。
5. 验收失败 episode 仍只有 `failure_video`，成功和失败路径不得同时存在。

## 非目标

不增加任意 seed 过滤器，不改变策略推理、场景随机化、安全裁剪、成功判定或原有 Task 12 报告。
不使用 mock，不修改 RLinf，不使用 git。
