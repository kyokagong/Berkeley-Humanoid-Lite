# Berkeley Humanoid Lite 胸部 RGB-D VLA 优化设计

## 1. 决策摘要

Berkeley Humanoid Lite 的 VLA 视觉输入从三路 RGB 改为一台安装在胸部的 RGB-D 传感器：

- 删除世界坐标固定的外部 `camera_top`；
- 删除被手部模型遮挡的 `camera_wrist_left` 和 `camera_wrist_right`；
- 在机器人 `base` link 前胸位置挂载 `camera_chest`；
- LingBot-VLA-v2 第一版只消费该传感器的 RGB；
- Depth 同步采集，第一版仅用于数据质量、可见性分析和安全 shadow mode；
- 不复制胸部图像填充三路输入，不向模型输入黑色腕部图像；
- 不启用 LingBot depth/future-video teacher，不在本阶段开发深度编码器；
- 胸部 RGB 单目 SFT 和 Task 12 闭环通过后，才继续 RLinf；
- RGB-D 主动安全和深度模型融合属于后续独立阶段。

该方案保持原有 10D state/action、20 Hz 控制、50-step model chunk、5-step execution horizon、四卡
FSDP2 action-expert-only 训练不变，只替换视觉契约。

### 1.1 已冻结的 C2 实测参数

2026-07-29 的真实 Isaac 标定最终冻结为 `chest_rgbd_v3`：

```text
parent prim:       {ENV_REGEX_NS}/Robot/base/CameraChest
offset position:  (-0.08, 0.0, 0.82) m
offset quaternion:(0.0, -0.6088, 0.0, 0.7934), world convention
focal length:     8.0 mm
aperture:         20.955 mm
resolution:       224 × 224
clipping range:   0.1–3.0 m
workspace ROI:    rows [70,155), columns [40,184)
```

最终证据位于 `outputs/vla/cameras/chest_rgbd_v3/calibration/*/inspection.json`。四组分别为
Reach formal、Reach held-out、Push formal、Push held-out，每组 25 seed，共 100/100 通过。最差
工作区有效 Depth 比例分别为 23.11%、22.93%、98.37%、98.37%，所有手、目标和物体投影均满足
8 px 边距。`chest_rgbd_v1` 和 `chest_rgbd_v2` 是被明确拒绝的标定尝试，不得用于数据采集。

## 2. 现状与问题

当前实现的三路相机为：

| 逻辑名称 | 物理/仿真位置 | 问题 |
|---|---|---|
| `camera_top` | 世界坐标固定相机 | 不是机载相机，无法形成可信的 sim-to-real 视觉契约 |
| `camera_wrist_left` | 左手 link，偏移约 2.5 cm | 画面被手部网格严重遮挡 |
| `camera_wrist_right` | 右手 link，偏移约 2.5 cm | 画面被手部网格严重遮挡 |

三路名称贯穿环境 observation、Isaac 数据采集、LeRobot schema、LingBot robot config、训练配置、
FeatureTransform 检查、原生闭环和后续 RLinf 契约。因此本次修改是完整的 observation contract
升级，不是只修改 `CameraCfg`。

当前正式 tier-2 基线为：

- 128 Reach + 128 Push 正式训练；
- 16 Reach + 16 Push held-out；
- 4 × RTX 4090，1000 optimizer steps；
- 每卡最大 reserved memory：18,356,371,456 bytes，约 17.09 GiB；
- Task 12 Reach：4/16，25%；
- Task 12 Push：3/16，18.75%；
- Reach/Push action clip ratio 分别约 13.85% 和 13.30%；
- 三路图像原生 sidecar 推理中位数约 1.15 秒。

这些产物保留为历史对照，不覆盖、不续训。

## 3. 方案比较

### 3.1 推荐：单路胸部 RGB 输入

LingBot `FeatureTransform` 从 `data.cameras` 构造有序图像列表，action policy 根据输入 tensor 动态
计算 `num_images`。因此将 `data.cameras` 固定为单元素列表在 action-only 路径上结构可行。

优点：

- 观测与实际传感器一致；
- 不浪费视觉 token；
- 删除无信息的遮挡图像；
- 减少渲染、数据传输、视觉 activation 和推理负担；
- 对现有 LingBot action head 的改动最小。

风险：

- 官方预训练和当前 Berkeley checkpoint 主要使用三路视角，单路 fine-tuning 存在视觉分布变化；
- 单胸部视角可能被手臂遮挡；
- 细粒度接触阶段缺少近距离腕部视觉。

风险通过相机标定、同一正式数据量重训和 Task 12 实测处理，不通过复制图像规避。

### 3.2 拒绝：保留三槽位并填充

以下方式均不采用：

- 把胸部 RGB 复制三份；
- 保留两个全黑腕部图像；
- 保留被遮挡的腕部图像；
- 在数据层把缺失腕部图像静默补零。

这些方式会浪费 token，使模型学习虚假的多视角关系，并掩盖真实部署只有一台传感器的事实。

### 3.3 延后：RGB 与 Depth 直接融合

LingBot 的 depth alignment teacher 用于辅助对齐，不等于策略直接消费 RGB-D。直接融合至少需要：

- Depth encoder/tokenizer；
- RGB/Depth 时空对齐和有效 mask；
- 融合位置和 attention 设计；
- 新 checkpoint 类型；
- 新 LeRobot depth schema；
- FSDP、显存和 RLinf adapter 重新验证。

在单目闭环尚未通过时同时修改模型结构会混淆故障来源，因此不进入 C0–C5。

## 4. 新 observation contract

### 4.1 Isaac 场景传感器

场景只保留一台传感器：

```text
scene.camera_chest
prim: {ENV_REGEX_NS}/Robot/base/CameraChest
data_types:
  - rgb
  - distance_to_image_plane
resolution: 224 × 224
update_period: 0.05 s
```

第一版不修改生成式 URDF/USD。Camera prim 直接作为 `base` 的子 prim；等真实支架和外参冻结后，再
决定是否在机器人描述中增加固定 `camera_link`。

### 4.2 模型 observation

模型只接收：

```text
observation.state                 float32[10]
observation.images.camera_top     uint8[224,224,3]
task                              string
```

`camera_top` 是 LingBot 的逻辑主视角名称，其数据来自物理传感器 `camera_chest`。这样既保留
LingBot 预训练中的主视角语义，又避免在环境中把胸部硬件错误命名为 top camera。

robot config：

```yaml
images:
  - observation.images.camera_top
```

训练配置：

```yaml
data:
  cameras:
    - camera_top
```

### 4.3 Depth 旁路

运行时 Depth 保持为：

```text
distance_to_image_plane float32[B,224,224,1]
单位：米
```

Depth 不进入 `policy` observation，不通过 WebSocket 发给 LingBot，不进入 action model 的 batch。
采集器、相机检查器和安全监控直接从 `scene.camera_chest.data.output` 读取。

## 5. 相机安装与标定

机器人 `base` link 覆盖胸部主体，左右肩关节相对 `base` 位于约 z=0.764 m，因此胸部相机挂在
`base` 是当前资产中的正确父级。具体 offset 不在设计阶段猜定，使用真实 Isaac 预览校准。

初始搜索范围：

- 位于 `base` 前表面外侧，不能落入 torso mesh；
- 保持 y 方向居中；
- 高度位于双肩以下、胸部上半区；
- 光轴朝向 Reach/Push 工作区；
- 水平视场目标 80°–90°；
- clipping range 初始为 0.1–3.0 m；
- RGB 和 Depth 使用同一 Camera prim 和同一内外参。

标定覆盖至少 100 个固定 seed，包含 Reach/Push、左右手、formal 和 held-out 随机化。每个 seed
检查：

- 左右手中心在图像范围内；
- Reach 目标或 Push 物体与目标在图像范围内；
- 关键点距图像边界至少 8 px；
- RGB 非黑屏、非恒定；
- Depth shape/dtype 正确；
- Push 有实体桌面，工作区有效 Depth 比例至少 95%；
- Reach 没有实体桌面或背景平面，工作区有效 Depth 比例至少 20%，同时所有手和目标投影有效；
- RGB/Depth frame id 和采集 timestamp 一致；
- 预览中不存在持续的 torso 自遮挡。

相机 offset、内参、clipping range 和校准 seed 结果写入 inspection manifest 后冻结。正式数据集
不得在相机外参未冻结时采集。

## 6. Depth 存储契约

Depth 暂不进入 LeRobot VLA training features。原始 episode 保存为：

```text
episode_xxxxxx/
├── camera_top/
│   ├── 000000.png
│   └── ...
├── camera_chest_depth/
│   ├── 000000.png
│   └── ...
├── data.npz
└── metadata.json
```

序列化规则：

- 内存：float32 米；
- 磁盘：uint16 PNG 毫米；
- `depth_mm = round(depth_m * 1000)`；
- 非有限值、非正值和 clipping range 外数据写为 0；
- 0 表示无效；
- 解码为米时乘 `0.001`；
- 每帧 RGB 和 Depth 文件使用相同的六位 frame index。

metadata 增加：

```text
depth_encoding: uint16_png_mm
depth_scale_m: 0.001
depth_invalid_value: 0
depth_min_m
depth_max_m
camera_parent_link: base
camera_intrinsics
camera_extrinsics_parent
camera_contract_version
```

LeRobot v3 只导出单路 RGB、state、action、done、success 和 task。dataset manifest 记录 Depth
sidecar 根目录及其 tree hash，使未来 RGB-D 转换仍可追溯。

## 7. Depth 安全策略

第一阶段不能使用未经标定的全图最小深度直接制动，因为相机会看到机器人的手臂。

C0–C5 只实现：

1. `telemetry`：有效率、中心工作区 p01/p05/p50、最近有效距离和 timestamp age；
2. `shadow mode`：根据可配置 ROI、距离阈值和连续帧数计算 would_hold；
3. 日志：记录 shadow trigger、RGB/Depth stale 和无效帧。

Depth shadow mode 不修改 action。当前 finite check、关节限位、0.08 rad max-delta 和异常终止继续
作为 C0–C5 的权威安全层。

主动 hold 只能在独立验证误报/漏报，并解决 robot self-mask 后启用，不属于本计划完成条件。

## 8. 数据、训练和评估迁移

### 8.1 产物版本

新产物使用独立目录，禁止覆盖原三相机产物：

```text
outputs/vla/cameras/chest_rgbd_v1/
outputs/vla/datasets/raw_chest_rgbd_v1_*/
outputs/vla/datasets/lerobot_v3_chest_rgbd_v1_*/
outputs/vla/lingbot_v2/chest_rgbd_v1_*/
assets/norm_stats/berkeley_humanoid_lite_chest_rgbd_v1_*.json
```

### 8.2 Pilot

- 16 Reach + 16 Push；
- 真实 Isaac scripted expert；
- 单路 RGB + 同步 Depth sidecar；
- LeRobot export/readback；
- 单相机 FeatureTransform；
- 真实 LingBot one-batch forward/backward；
- 4 卡 20-step、100-step 和 resume。

### 8.3 正式数据

为与 tier-2 做单变量比较：

- train：128 Reach + 128 Push；
- held-out：16 Reach + 16 Push；
- held-out 使用现有更宽的目标、初始关节和物体范围；
- train/held-out seed namespace 不重叠；
- 重新计算 norm stats 和全部 manifest。

2026-07-29 的实际执行进一步把离线 derivative gate 前移到采集器。第一批 formal Push 中有 2 条
成功轨迹分别因 state jerk 158.85 和 150.94 rad/s³ 被离线校验拒绝；第一批 held-out Push 中有
1 条因 state acceleration 8.571 rad/s² 被拒绝。没有放宽原门槛，也没有覆盖原批次。最终数据为：

| 数据 | Raw | LeRobot | Episodes | Frames |
|---|---|---|---:|---:|
| train | `raw_chest_rgbd_v1_formal_v2` | `lerobot_v3_chest_rgbd_v1_formal` | 256 | 10,165 |
| held-out | `raw_chest_rgbd_v1_heldout_v2` | `lerobot_v3_chest_rgbd_v1_heldout` | 32 | 1,299 |

最终 formal 最坏 state jerk 为 99.97 rad/s³，held-out 为 65.17 rad/s³；两者 source-id 交集为 0。
正式 norm stats 只读取 train，包含 508,250 个相对 action 样本。两份 LeRobot 数据经官方 0.4.2
reader 回读，均只有 `observation.images.camera_top` 一个视频 feature。

### 8.4 正式训练

- 初始化：`/data/kk/models/lingbot-vla-v2-6b`；
- 不从三相机 step-500/1000 checkpoint 续训；
- Python 3.11 以上；
- PyTorch 2.8；
- 4 × RTX 4090；
- FSDP2 FULL_SHARD；
- action-expert-only；
- frozen vision encoder；
- depth/future-video teacher 关闭；
- micro batch 1、global batch 4；
- 首轮 1000 optimizer steps。

单路相机不改变模型持久参数/梯度/AdamW 状态，只减少视觉 token 和 activation。仍执行两步完整
optimizer memory gate：

```text
max_memory_reserved <= 21.5 GiB / rank
rank peak difference <= 0.5 GiB，或给出明确原因
```

若 1000 steps Task 12 未通过但相较基线明显改善，在同一 256 条数据上继续到至少 2520 steps。
不得同时扩数据和改训练参数。

## 9. C5 Task 12 门槛

使用新 checkpoint、新单相机 robot config、新 norm stats 和与三相机基线相同的 held-out
闭环 seed：`--seed-base 50000`，即 Reach `50000–50015`、Push `1050000–1050015`。
训练/LeRobot held-out 数据使用独立的 `400000` namespace；它用于 open-loop，不能替代上述
固定闭环 seed。

| Task | Episodes | 通过门槛 |
|---|---:|---:|
| Reach | 16 | success rate ≥ 80% |
| Push | 16 | success rate ≥ 60% |

同时记录：

- 成功和失败视频；
- action clip ratio；
- joint-limit/max-delta clip 分类；
- VLA inference latency；
- WebSocket round-trip；
- env step latency；
- RGB/Depth stale；
- Depth shadow trigger；
- 每 episode 末端距离和终止原因。

Task 12 不通过时，RLinf 继续阻塞。

## 10. RLinf 后续边界

C5 通过后，RLinf 只消费：

```text
state[10] + camera_top RGB × 1 + language
```

Depth 只以标量 safety extras 进入 rollout metrics，不保存完整 depth frame：

```text
depth_valid_fraction
depth_p01_m
depth_p05_m
depth_timestamp_age_ms
depth_shadow_would_hold
```

RLinf adapter 必须从配置读取 camera list，不能硬编码三个视角。先做单相机 golden batch、原生/RLinf
inference parity 和 frozen-policy Task 12，再开始 GRPO。

未来若直接融合 Depth，必须定义新的 model/dataset/checkpoint contract，例如
`lingbotvla_v2_rgbd`，不得静默改变本设计的 `lingbotvla_v2` RGB checkpoint 含义。

## 11. 风险与停止条件

| 风险 | 检测 | 处理 |
|---|---|---|
| 胸部相机看不全左右工作区 | 100-seed inspection | 重新标定，不开始采集 |
| 单视角预训练迁移不足 | pilot overfit、held-out、Task 12 | 保持数据不变延长训练；仍失败再分析数据 |
| Depth 无效/空洞 | valid ratio、分位数、预览 | 只记录，不影响 C0–C5 action |
| 单相机代码仍残留 wrist key | `rg`、contract tests | 阶段退出前清零运行时硬编码 |
| 旧 checkpoint 被误用 | manifest/checkpoint origin gate | 拒绝启动 |
| 推理仍远慢于 250 ms | latency report | 不阻塞仿真 SFT，但阻塞真实机器人部署 |
| Task 12 未达门槛 | 16+16 固定 gate | 不进入 RLinf |

## 12. 多轮反思结论

1. **减少相机是否会丢失信息？** 会，但当前腕部画面本身几乎无有效信息；真实单胸部传感器比虚假三视角更可靠。
2. **是否保留三路接口以兼容 checkpoint？** 不保留。结构兼容不能以错误 observation 语义为代价。
3. **是否应把 Depth 立即送进模型？** 不应。当前失败变量已包含相机、数据和训练，先固定单目基线。
4. **Depth 是否应立即制动？** 不应。没有 self-mask 时近距离手臂会触发误报，先 shadow。
5. **是否复用现有 1000-step checkpoint？** 不复用。它已经适配旧三视角分布，应从官方 base 做干净对照。
6. **单相机是否必然解决 Task 12？** 不保证。它修复 observation contract，但动作 clip、数据覆盖和训练步数仍可能限制成功率。
7. **是否直接开发 RLinf 以节省时间？** 不应。C5 未通过时接入 RLinf 会再次混合环境、模型和框架变量。
8. **是否现在修改 URDF 加传感器 link？** 不需要。相机支架与外参尚未冻结，Isaac task 内挂载足够完成 C0–C5。
9. **LeRobot readback 能否直接转成 uint8？** 不能。真实 reader 返回 `[0,1]` 的 float32 CHW；
   open-loop wrapper 必须先乘 255、四舍五入并检查有限范围，否则直接 cast 会生成近乎全黑图像。
10. **训练 held-out seed 是否等同 C5 seed？** 不等同。`400000` namespace 固化 open-loop 样本；
    C5 继续使用历史基线的 `50000` seed base，确保闭环成功率可直接比较。

## 13. C0–C5 执行记录与最终判定

### 13.1 已落地的单相机链路

方案已按冻结契约完成真实实现：

- Isaac 场景只有 `camera_chest`，同时输出 `rgb` 和 `distance_to_image_plane`；
- LingBot 逻辑输入只有 `observation.images.camera_top`，没有复制图像或空白 wrist 槽位；
- raw 数据逐帧保存 RGB PNG 与同步 `uint16` 毫米 Depth PNG；
- LeRobot v3 只导出一个 RGB video feature，Depth 由 manifest 关联 sidecar；
- open-loop、native sidecar 和 Task 12 均使用一个 224×224 RGB；
- Depth 只生成 telemetry/shadow 结论，没有改变 action；
- state/action 仍为固定 10D，控制、安全裁剪和任务成功条件没有随相机迁移而修改。

最终相机标定哈希为
`1142fec0655a4444d421081b1b5a1feaa39bb77740e7d05ce35620232bd70cab`。Reach/Push 的
formal/held-out 四组各 25 seed，100/100 通过；正式和 held-out 数据 manifest 都引用同一哈希。

真实数据产物为：

| 数据 | Reach | Push | 总 episodes | Frames | 模型相机 |
|---|---:|---:|---:|---:|---|
| Pilot | 16 | 16 | 32 | 1,461 | `camera_top` × 1 |
| Formal train | 128 | 128 | 256 | 10,165 | `camera_top` × 1 |
| Held-out | 16 | 16 | 32 | 1,299 | `camera_top` × 1 |

Formal 和 held-out 的 `episode_source_id` 不重叠；正式 norm stats 只读取 train。采集、验证和
LeRobot reader readback 都使用真实 Isaac/PhysX 和真实文件，没有 mock。

### 13.2 四卡训练与显存证据

正式训练从 `/data/kk/models/lingbot-vla-v2-6b` 初始化，在
`/data/miniconda3/envs/lingbotvla` 的 Python 3.12.13、PyTorch 2.8.0+cu128 环境中使用
4 × RTX 4090、FSDP2 FULL_SHARD、BF16 和 action-expert-only 配置执行。

首轮 1000 steps 完成后，由于闭环较三相机基线改善但仍未通过，严格保持数据、相机、optimizer、
held-out seed 和安全参数不变，从完整 DCP model/optimizer 状态续训到 2520 steps。最终证据：

- 2520/2520 个 loss 点均有限；
- 前 20 steps loss 中位数 0.71777，最后 20 steps 中位数 0.23486；
- 四个 rank 的 peak reserved 都是 17,284,726,784 bytes，约 16.10 GiB；
- 低于 21.5 GiB gate 约 5.40 GiB；
- optimizer 875 个 state 全属于可训练参数，冻结参数 state 为 0；
- DCP model、DCP optimizer 和 HF checkpoint 均完整；
- HF checkpoint 为 3 个 safetensors，总权重 12,452,772,206 bytes。

因此“四张 4090 无法承载 LingBot-VLA-v2 真实训练”已经由实测否定。当前失败不属于 OOM、
checkpoint 不完整或 optimizer 未恢复。

### 13.3 Open-loop 结果

两个 checkpoint 使用同一 32 episode held-out、同一 noise seed、同一 padding mask：

| Checkpoint | Overall MAE | Reach MAE | Push MAE |
|---|---:|---:|---:|
| step 1000 | 0.073414 | 0.090635 | 0.066293 |
| step 2520 | 0.061210 | 0.075418 | 0.055336 |
| 相对变化 | -16.62% | -16.79% | -16.53% |

延长到一轮数据量后，三个 MAE 都改善，但 open-loop 只用于诊断，不能替代闭环 gate。

### 13.4 Task 12 闭环结果

所有比较都使用 Reach `50000–50015`、Push `1050000–1050015`：

| 模型 | Reach | Push | C5 |
|---|---:|---:|---|
| 历史三相机 step 1000 | 4/16 = 25.0% | 3/16 = 18.75% | 失败 |
| 单胸部相机 step 1000 | 6/16 = 37.5% | 3/16 = 18.75% | 失败 |
| 单胸部相机 step 2520 | 8/16 = 50.0% | 13/16 = 81.25% | 失败 |
| 门槛 | ≥80% | ≥60% | 两项同时满足 |

step 2520 的 Push 已超过门槛 21.25 个百分点，但 Reach 仍低 30 个百分点。最终 32 个 episode
全部有视频：21 个 success、11 个 failure；均为 H.264、224×224，FFprobe 验证可读取。

最终 action telemetry：

| Task | clip ratio | joint-limit values | max-delta values | non-finite chunks |
|---|---:|---:|---:|---:|
| Reach | 9.89% | 331 | 1,745 | 0 |
| Push | 17.08% | 2 | 2,560 | 0 |

Reach 左手为 5/10、右手为 3/6，两侧都是 50%，不是单侧失效。8 个 timeout 失败中，左右手的
best-distance 中位数分别为 0.0599 m 和 0.0611 m，而成功阈值约为 0.04 m；多数失败已经接近目标，
但策略在最后约 2 cm 的精确收敛阶段停滞或振荡。失败 final-distance 中位数约 0.0702 m 和
0.0689 m，说明一部分轨迹达到最近点后又离开目标。下一轮重点应是 Reach 终段纠偏数据和
闭环稳定性，而不是继续同比扩充 Push。

原生推理仍是部署风险：Reach/Push server inference 中位数分别为 1145.10/1141.39 ms，
远高于 5-step execution horizon 对应的 250 ms。仿真通过异步 action chunk 可以运行，但该延迟
仍阻塞真实机器人部署优化结论。

### 13.5 Depth shadow 结论

最终评估没有 stale Depth frame，但 Reach 423/423、Push 305/305 次推理都会触发当前
`would_hold`。两项 p01 分别约 0.1011 m 和 0.1018 m，几乎贴近 0.1 m clipping near plane。
这说明胸部相机的机器人自体像素进入了安全 ROI；它不是环境前方障碍。

因此本阶段坚持 shadow-only 是正确的。启用主动 hold 前必须先加入基于机器人几何/分割的
self-mask，或重新定义经过标定的任务 ROI 和连续帧规则；不能直接把当前全量 trigger 接到制动。

### 13.6 多轮复盘

1. **相机契约修复有效，但不是充分条件。** 单胸部 RGB-D 消除了遮挡 wrist 和不可部署的外部相机，
   Push 从 18.75% 提升到 81.25%；Reach 仍只有 50%，证明 observation 修复不能代替任务数据覆盖。
2. **更多训练确实有用，但任务收益不均衡。** 1000→2520 steps 同时降低三个 open-loop MAE，
   Push 闭环大幅提升，Reach 只提升 12.5 个百分点。继续只看总 loss 会掩盖 Reach 瓶颈。
3. **Open-loop 不能作为 RLinf 放行依据。** step 2520 的离线误差全面改善，C5 仍因 Reach 失败；
   框架接入必须继续服从物理闭环门槛。
4. **Reach 失败不是明显左右手不平衡。** 两侧成功率均为 50%，失败最近距离也相近。最小下一实验
   应针对约 4–8 cm 目标距离的终段修正、overshoot 和 recovery 采样，而非只补某一只手。
5. **不能通过放宽安全裁剪换成功率。** Reach 仍有 9.89% action values 被裁剪，Push 虽通过但
   max-delta clip 更高。安全边界不应作为掩盖 action 分布错配的调参项。
6. **Depth 现在不能主动制动。** 100% shadow trigger 明确证明缺少 self-mask 会造成全程误停。
7. **真实部署仍有独立时延门槛。** 约 1.14 s 的原生推理不会因仿真闭环成功自动消失，需要后续
   独立做缓存、量化、并行或更短模型的可测优化。

### 13.7 C5 决策

**C5 状态：失败。** Push 通过，Reach 未通过。依照冻结方案，RLinf Task 13–18 继续阻塞，没有
开始 RLinf 代码修改或训练。

建议下一阶段只改变一个变量：保持当前单相机、256 条数据、step-2520 checkpoint、optimizer 和
安全包络不变，新增针对 Reach timeout 失败邻域的真实 Isaac recovery/terminal-correction 数据，
重新计算 train-only norm stats 后做小规模续训/对照训练。只有固定 16+16 seed 的 Reach 达到
80%、Push 保持至少 60%，才解除 RLinf gate。
