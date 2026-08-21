# Berkeley Humanoid Lite 接入 VLA 与 RLinf 的设计方案

> 状态：两阶段实施设计基线
> 日期：2026-07-26
> 目标模型：LingBot-VLA 2.0
> 阶段 1：Berkeley Humanoid Lite + LingBot-VLA v2，4 × RTX 4090
> 阶段 2：接入 RLinf 0.3 主干进行 RL 后训练
> 文档目录：`docs/design`。

## 1. 结论摘要

整体路线不训练普通 pick-and-place，也不为固定手爪虚构开合关节或“接触即吸附”机制。固定手爪任务包括：

1. `Reach`：根据语言指令将指定手移动到目标附近，阶段 1 必做。
2. `Push`：将指定物体推入目标区域，阶段 1 必做。
3. `Hook/Carry`：用固定手爪勾取带把手或凹槽的物体并移动，在 Reach/Push 稳定后扩展。
4. `Bimanual Pinch`：通过双臂相向运动夹持大物体，在接触物理稳定后扩展。

系统采用分层控制：

- LingBot-VLA v2 只负责视觉、语言理解和上肢任务动作。
- 第一阶段固定机器人基座，下肢不进入 VLA 动作空间。
- 后续移动操作阶段，VLA 输出三维移动命令，现有 locomotion policy 负责站立、平衡和 12 个腿部关节。
- 监督状态机负责 idle、stand、active、recovery 和 fault，VLA 不承担实时安全闭环。

第一阶段 Berkeley 原始动作空间是 10 维手臂关节目标。LingBot-VLA v2 内部仍使用 55 维 canonical representation，但只激活 `arm.position` 中对应 Berkeley 10 个关节的位置，其余维度由模型数据管线填充并通过 mask 排除。

实施被明确拆成两个可以独立验收的阶段：

1. **阶段 1：Berkeley + LingBot-v2 原生训练。** 在 Berkeley 仓库维护任务、数据契约、LingBot robot config 和 4 × RTX 4090 训练入口；使用 LingBot-v2 原生 torchrun/FSDP2 完成 SFT、checkpoint 恢复和 Isaac 闭环评估。本阶段不依赖、不修改 RLinf。
2. **阶段 2：RLinf 对接。** 只在阶段 1 checkpoint 和闭环行为稳定后，在 RLinf 中新增 Berkeley env wrapper 和独立 `lingbotvla_v2` adapter，先做 inference parity，再做 GRPO。

RLinf 现有适配器是 LingBot-VLA v1、Qwen2.5-VL、RoboTwin 14 维动作的专用实现，不能通过替换 checkpoint 路径升级为 v2。

运行时版本策略：

- 所有新环境使用 Python 3.11 或更高版本。
- LingBot-VLA v2 的首个可复现基线固定为 PyTorch 2.8.0。
- `PyTorch >= 2.8` 是兼容目标，不是一开始就使用的无上限依赖声明。
- 在 2.9 或更高版本通过完整兼容矩阵前，训练锁文件不得静默升级 PyTorch。
- 现有 Isaac Sim 5.1 容器仍是 PyTorch 2.7 的已验证环境。阶段 1 采用离线数据采集、4 卡 SFT、闭环评估三个分开的进程/作业，不要求 Isaac 和 LingBot 训练共享 Python 环境。阶段 2 再决定统一 PyTorch 2.8 或使用 Isaac sidecar。

## 2. 设计目标与非目标

### 2.1 阶段 1 目标：Berkeley + LingBot-v2

- 建立 Berkeley 固定基座、固定手爪的 Isaac Lab manipulation task。
- 建立相机、语言、手臂状态和 10 维动作的稳定机器人契约。
- 采集并导出 LeRobot v2.1 或 v3.0 数据。
- 使用 Berkeley 数据完成 LingBot-VLA v2 SFT。
- 在 4 × RTX 4090 24 GB 上完成可恢复的多卡训练。
- 使用 LingBot-v2 原生 inference wrapper 完成 Isaac 闭环评估。
- 输出阶段 2 可消费的 checkpoint、robot config、norm stats 和基准结果。
- 保持未来接入 OpenPI、GR00T 等其他 VLA 的环境侧接口稳定。

### 2.2 阶段 2 目标：RLinf

- 在 RLinf 中加载阶段 1 LingBot-v2 checkpoint。
- Berkeley env wrapper 与阶段 1 原生环境行为一致。
- RLinf inference 与 LingBot 原生 inference 数值对齐。
- 实现 flow-matching policy 的 rollout、log-prob 重算和 GRPO。
- 证明 RL 后训练相对阶段 1 SFT baseline 能提升至少一个任务的 held-out success rate。

### 2.3 第一阶段非目标

- 普通开合夹爪 pick-and-place。
- 真实机器人执行。
- 全 22 关节端到端 VLA 控制。
- 用 VLA 直接维持站立和平衡。
- 移动操作和长距离导航。
- 一次性抽象出适配所有 VLA 的通用模型基类。
- 修改现有 locomotion policy 的奖励、动作顺序或控制频率。
- 使用虚拟吸附、隐藏 weld constraint 或自动抓取替代真实接触。
- 修改 RLinf。
- 在数据采集或闭环仿真同时运行 4 卡 SFT。

## 3. 已核对的现状

### 3.1 Berkeley Humanoid Lite

当前完整 humanoid 有 22 个可动关节：

- 手臂 10 维：左右各 5 个关节。
- 腿部 12 维：左右各 6 个关节。

当前 locomotion policy：

- Isaac 仿真步长为 0.005 秒。
- decimation 为 8。
- policy 频率为 25 Hz。
- 输入为速度命令和本体状态。
- 输出为 22 维关节位置动作。

现有任务只包含 locomotion，不包含：

- manipulation scene；
- 面向 VLA 的 RGB 相机；
- 语言指令；
- 操作物体；
- reach、push、hook、pinch 奖励；
- LeRobot 数据采集；
- RLinf manipulation wrapper。

当前 URDF 中存在：

- `arm_left_hand_link`
- `arm_right_hand_link`

两个 hand link 都通过 fixed joint 连接，没有开合关节。这与第一阶段“固定手爪”假设一致。

但是当前两个 hand link 只有 visual 和 inertial，没有 collision。于是：

- Reach 可以仅使用 hand link pose 开始开发。
- Push、Hook/Carry、Bimanual Pinch 在添加真实匹配的碰撞几何前不可验收。

这不是增加夹爪关节，而是补齐固定手爪已有实体的碰撞模型。

另一个需要显式管理的差异是命名：

| 语义 | Isaac 资产名称 | 低层控制名称 |
|---|---|---|
| 左肩 pitch | `arm_left_shoulder_pitch_joint` | `left_shoulder_pitch_joint` |
| 左肩 roll | `arm_left_shoulder_roll_joint` | `left_shoulder_roll_joint` |
| 左肩 yaw | `arm_left_shoulder_yaw_joint` | `left_shoulder_yaw_joint` |
| 左肘 pitch | `arm_left_elbow_pitch_joint` | `left_elbow_joint` |
| 左肘 roll / wrist yaw | `arm_left_elbow_roll_joint` | `left_wrist_yaw_joint` |
| 右臂 | 同样规则 | 同样规则 |

第一阶段只运行仿真，但机器人契约必须保存这份显式映射，不能依赖字符串替换。

### 3.2 LingBot-VLA v2

LingBot-VLA v2 使用 Qwen3-VL 和 MoE action expert。其 canonical state/action 总维度为 55：

| 类型 | 维度 |
|---|---:|
| arm joint position | 14 |
| end-effector pose | 14 |
| gripper / effector position | 2 |
| dexterous hand position | 12 |
| waist position | 4 |
| head position | 2 |
| mobility signal | 3 |
| reserved | 4 |
| 合计 | 55 |

55 维是模型内部的最大表达空间，不要求每台机器人都提供 55 个执行器。LingBot 数据管线通过 robot config 完成：

- 原始 state/action 字段切片；
- 统一字段映射；
- padding；
- 有效维度 mask；
- normalization；
- action unapply。

官方下游数据流程是：

1. 准备 LeRobot v2.1 或 v3.0 数据。
2. 准备 robot config。
3. 计算本机器人的 normalization statistics。
4. 进行 post-training。

官方代码当前精确固定：

- Python 安装脚本：3.12；
- package 声明：Python `>=3.8`；
- PyTorch：2.8.0；
- torchvision：0.23.0；
- torchaudio：2.8.0；
- Triton：3.4.0；
- FlashAttention：2.8.3；
- Transformers：4.57.3。

安装脚本会断言 PyTorch 必须恰好为 2.8.0。因此，“理论上可运行于 PyTorch 2.8 以上”和“当前上游已支持 PyTorch 2.8 以上”不是同一件事。

### 3.3 RLinf

RLinf 主干已具备：

- actor、rollout、env worker 分层；
- FSDP actor；
- Hugging Face rollout；
- 多环境并行；
- action chunk 执行；
- PPO、actor-critic、GRPO 等训练流程；
- Isaac Lab env base class 和 task registry；
- 每个 node group 指定 Python interpreter 的能力；
- LingBot-VLA v1 + RoboTwin 的 GRPO 示例。

RLinf 当前 Isaac 示例是 Franka stack cube：

- 7 维 end-effector action；
- main camera + wrist camera；
- OpenPI 或 GR00T；
- 不可直接复用为 Berkeley 的 10 维 joint-position task。

RLinf 当前 LingBot 适配器硬编码了：

- Qwen2.5-VL；
- RoboTwin state layout；
- 14 维动作；
- RoboTwin normalization；
- v1 action expert。

它值得作为 flow-SDE、trajectory chain 和 log-prob recomputation 的实现参考，但不应被改造成同时兼容 v1/v2 的条件分支集合。

本地 RLinf 主干已经包含 `install_berkeley_humanoid_env()`，会安装 Berkeley assets 和 task package。这一入口应复用和修正，不再新增第二套 Berkeley 安装脚本。但它目前不包含 VLA task、LingBot-v2 或 RL 训练能力。

## 4. 总体架构

### 4.1 两阶段交付边界

```mermaid
flowchart LR
    subgraph P1["阶段 1：Berkeley 仓库"]
        ENV["Isaac manipulation task"] --> DATA["LeRobot dataset"]
        DATA --> SFT["LingBot-v2 原生 FSDP2 SFT<br/>4 × RTX 4090"]
        SFT --> CKPT["SFT checkpoint"]
        CKPT --> EVAL["原生 LingBot + Isaac 闭环评估"]
    end
    subgraph P2["阶段 2：RLinf 仓库"]
        CKPT --> ADAPTER["lingbotvla_v2 adapter"]
        ENV --> WRAPPER["Berkeley env wrapper"]
        ADAPTER --> PARITY["Inference parity"]
        WRAPPER --> PARITY
        PARITY --> GRPO["RLinf GRPO"]
    end
```

阶段 1 的完成不以 RLinf 能否启动为条件。阶段 2 不重新定义 Berkeley 的：

- 10 维关节顺序；
- observation/action schema；
- robot config；
- normalization statistics；
- 相机语义；
- success predicate；
- SFT baseline checkpoint。

这些产物由阶段 1 固化，阶段 2 只能适配和验证，不能悄悄重排或重新归一化。

### 4.2 阶段 2 最终训练数据流

```mermaid
flowchart LR
    L["语言指令"] --> V["LingBot-VLA v2"]
    C["RGB 相机"] --> V
    S["10D 手臂状态"] --> V
    V --> F["FeatureTransform / unapply"]
    F --> A["10D 绝对关节目标"]
    A --> G["限位、限速与动作滤波"]
    G --> E["Isaac Lab Berkeley manipulation env"]
    E --> C
    E --> S
    E --> R["奖励、成功与终止"]
    R --> W["RLinf rollout result"]
    W --> P["GRPO actor update"]
    P --> V
```

### 4.3 长期移动操作架构

```mermaid
flowchart TD
    SUP["Supervisor"] --> IDLE["Idle / Stand"]
    SUP --> VLA["VLA manipulation"]
    SUP --> REC["Recovery / Fault"]
    VLA --> ARM["10D arms"]
    VLA --> MOB["3D mobility command"]
    MOB --> LOC["Existing locomotion policy"]
    LOC --> LEG["12D leg targets"]
    ARM --> LOW["Low-level joint servo"]
    LEG --> LOW
```

第一阶段只实现上图的 `VLA -> ARM`，`MOB` 固定为零，机器人基座固定。

## 5. 第一阶段任务设计

### 5.1 机器人形态

使用完整 humanoid asset，但采用 fixed-root manipulation configuration：

- 保留 torso、双臂、手部和腿部几何。
- root 固定，避免把平衡问题混入 manipulation MVP。
- 12 个腿部关节保持默认姿态，不进入 observation/action。
- 只为 10 个 arm joint 创建 action term。
- 手部末端 frame 使用 `arm_left_hand_link` 和 `arm_right_hand_link`。

不单独制作“只有双臂”的第二份机器人模型，除非完整资产的 fixed-root 配置出现无法解决的性能问题。

### 5.2 固定手爪碰撞

在 Push 之前完成：

- 为左右 hand link 添加 collision。
- 优先使用由真实外形生成的 convex collision。
- 如果原始 mesh 不适合作为碰撞体，使用少量 box/capsule 近似。
- collision 尺寸必须记录，并用 mesh overlay 截图检查。
- 左右手 collision 必须镜像一致。
- 不增加 revolute/prismatic joint。
- 不增加自动 attach。

验收：

- 手部能与标准测试方块产生稳定接触。
- 静止接触没有明显穿透、爆炸或非物理弹射。
- 左右手接触法向和摩擦行为一致。

### 5.3 Reach

指令示例：

- “Move the left hand to the red target.”
- “用右手接近蓝色球。”

随机化：

- 目标颜色、形状和位置；
- 相机轻微外参扰动；
- 光照和材质；
- 初始手臂姿态。

成功：

- 指定 hand frame 到目标的距离小于阈值；
- 连续保持若干控制步；
- 未发生关节限位或不允许的桌面碰撞。

奖励：

- 末端距离改善；
- 最终成功奖励；
- 动作变化率惩罚；
- 关节限位惩罚；
- 非目标手的大幅动作惩罚。

### 5.4 Push

指令示例：

- “Push the red cube into the green area.”
- “用左手把黄色圆柱推向右侧标记。”

成功：

- 物体中心进入目标区域；
- 物体保持在桌面上；
- 机器人没有把物体推出工作区。

奖励：

- hand 到物体的接近；
- 物体到目标的距离改善；
- 成功奖励；
- 物体跌落和越界惩罚；
- 动作平滑惩罚。

### 5.5 Hook/Carry

物体必须有与真实固定手爪相匹配的把手、孔或槽。任务不允许隐藏约束。

课程：

1. 手爪已经处于把手附近，只学习插入/勾住。
2. 从随机初始位置接近并勾住。
3. 勾住后水平移动。
4. 勾住后抬升并移动到目标区域。

成功：

- 物体通过真实接触随手运动；
- 达到指定高度或区域；
- 中途没有依赖自动 attach。

### 5.6 Bimanual Pinch

选择尺寸足够大的软质或规则刚体，使两个固定手爪可以从两侧接触。

课程：

1. 两手同步接近。
2. 建立双侧接触。
3. 水平搬移。
4. 小幅抬升。

成功除了物体位置外，还必须检查：

- 左右手同时接触；
- 接触持续时间；
- 物体没有穿透手部；
- 夹持力或接触冲量没有异常尖峰。

### 5.7 任务顺序

严格按以下顺序实现和验收：

```text
Reach
  -> hand collision validation
  -> Push
  -> Hook/Carry
  -> Bimanual Pinch
```

如果 Push 的接触不稳定，不进入 Hook/Carry。这样可以区分模型失败与资产物理失败。

## 6. 机器人 observation/action 契约

### 6.1 关节顺序

唯一允许的仿真顺序：

```text
0  arm_left_shoulder_pitch_joint
1  arm_left_shoulder_roll_joint
2  arm_left_shoulder_yaw_joint
3  arm_left_elbow_pitch_joint
4  arm_left_elbow_roll_joint
5  arm_right_shoulder_pitch_joint
6  arm_right_shoulder_roll_joint
7  arm_right_shoulder_yaw_joint
8  arm_right_elbow_pitch_joint
9  arm_right_elbow_roll_joint
```

此顺序必须同时出现在：

- Isaac observation；
- Isaac action；
- LeRobot state/action；
- LingBot robot config；
- normalization statistics；
- RLinf model adapter；
- 单元测试 golden vector。

禁止在不同层按字典序重新排序。

### 6.2 Observation

策略可见 observation：

```text
main_images:        uint8 [B, H, W, 3]
wrist_images:       two uint8 image tensors
states:             float32 [B, 10], radians
task_descriptions:  list[str]
```

推荐相机：

- front/head-like scene camera：主视角；
- left wrist camera；
- right wrist camera。

第一阶段真实机器人是否已有对应相机不影响仿真闭环，但在开始 sim-to-real 数据采集前必须对齐相机数量、安装位置、视场角和图像延迟。

奖励计算所需的物体位姿、目标位姿、接触信息和末端真值属于 privileged information，不进入 VLA observation。

### 6.3 Action

环境原生动作：

```text
q_target: float32 [B, 10], radians
```

选择绝对关节目标作为环境边界，因为：

- 与现有低层位置控制一致；
- 容易执行 joint limit 和 velocity limit；
- 数据集含义清楚；
- LingBot `FeatureTransform` 可以在模型内部转为相对动作。

数据集保存绝对下一步关节目标。LingBot robot config 对 `action.arm.position` 使用：

```yaml
subtract_state: true
```

于是：

- 数据和环境边界是绝对 `q_target`。
- 模型内部学习相对当前状态的 `delta q`。
- `FeatureTransform.unapply()` 将模型输出还原为 Berkeley 10 维动作。

动作应用前执行：

1. active dimension 检查；
2. NaN/Inf 检查；
3. hard joint limit clip；
4. 每控制周期最大位置变化 clip；
5. 可选的一阶滤波；
6. 连续异常时终止 episode。

### 6.4 LingBot robot config

示意配置：

```yaml
states:
  - observation.state.arm.position:
      origin_keys:
        - observation.state:
            start: 0
            end: 5
        - observation.state:
            start: 5
            end: 10

actions:
  - action.arm.position:
      origin_keys:
        - action:
            start: 0
            end: 5
        - action:
            start: 5
            end: 10
      subtract_state: true

images:
  - observation.images.camera_top
  - observation.images.camera_wrist_left
  - observation.images.camera_wrist_right

norm_stats: assets/norm_stats/berkeley_humanoid_lite.json
```

模型配置仍声明：

```yaml
joints:
  - arm.position: 14
```

有效数据为 10 维，`arm.position` 的剩余 4 维是 padding。不要手工假设 55 维绝对索引；有效 mask 应由 LingBot `FeatureTransform` 和 model config 生成。

## 7. 控制频率与 action chunk

建议第一阶段：

- physics：200 Hz；
- joint position control：20 Hz；
- LingBot chunk size：保留 checkpoint 兼容值 50；
- execution horizon：初始为 5 个控制步；
- 每 5 步重新推理一次，形成 receding-horizon control。

原因：

- 官方报告 10 个 denoising steps 在 4090D 上约 130 ms；
- 20 Hz 单步只有 50 ms，无法假定每步都完成一次 VLA 推理；
- 执行全部 50 步相当于 2.5 秒开环，过长；
- 模型输出 50 步但只执行前 5 步，可以兼顾 checkpoint 结构和闭环反馈。

训练时必须明确区分：

- `model_chunk_size = 50`
- `execution_horizon = 5`
- `env_control_hz = 20`

不得把三者都命名为 `num_action_chunks`。

RLinf 当前 `MultiStepRolloutWorker` 使用 `model_cfg.num_action_chunks` 同时：

- 计算一次推理要执行多少个环境 step；
- 计算每个 rollout epoch 的 chunk 次数；
- 决定 rollout result 的时间维度。

因此不能只修改配置名称。需要做一个向后兼容的 worker 改动：

```text
model_chunk_size =
    model_cfg.get("model_chunk_size", model_cfg.num_action_chunks)

execution_horizon =
    model_cfg.get("execution_horizon", model_cfg.num_action_chunks)

n_rollout_chunks =
    max_steps_per_rollout_epoch // execution_horizon
```

执行路径：

1. 模型产生 `[B, model_chunk_size, 10]`。
2. worker 只把 `actions[:, :execution_horizon]` 发送给 `env.chunk_step()`。
3. rollout storage 保存 executed prefix 对应的 reward、done 和 observation。
4. policy trajectory 可以保留完整模型 chunk，但增加 `action_time_mask`。
5. GRPO/PPO log-prob、entropy 和 ratio 只聚合 `action_time_mask=True` 的前缀。

必须满足：

```text
1 <= execution_horizon <= model_chunk_size
```

旧模型未配置 `execution_horizon` 时保持当前行为，避免破坏已有 OpenPI、GR00T 和 LingBot-v1 实验。

需要记录：

- VLA inference latency；
- env step latency；
- image transfer latency；
- action age；
- 被安全层 clip 的动作比例。

## 8. LeRobot 数据设计

### 8.1 Episode 字段

每个 timestep 至少包含：

```text
observation.state              float32[10]
action                         float32[10]
observation.images.camera_top  RGB
observation.images.camera_wrist_left
observation.images.camera_wrist_right
task                           string
timestamp
episode_index
frame_index
next.done
next.success
```

额外 metadata：

- joint order；
- radians 单位；
- control frequency；
- camera intrinsics/extrinsics；
- task variant；
- random seed；
- object and target identifiers；
- simulator/version；
- robot config version。

### 8.2 数据来源

优先顺序：

1. Isaac scripted expert + differential IK；
2. 仿真 teleoperation；
3. 成功轨迹筛选和人工检查；
4. 后续真实机器人数据。

Reach 和 Push 先使用 scripted expert，减少在 MVP 阶段开发完整遥操作栈的工作量。Hook/Carry 和 Bimanual Pinch 若 scripted expert 质量不足，再接入仿真 teleoperation。

现有 teleop 代码使用的 end-effector 名称偏向 elbow frame。新 manipulation expert 和 teleop 必须显式使用 hand link frame，不能直接照搬。

#### 8.2.1 Scripted expert 的依据和定位

当前生成方式属于机器人学习中常见的 `scripted expert / oracle policy -> simulator demonstration ->
behavior cloning` 路线，不是由 VLA 自举生成标签，也不是 mock 数据：

- DLS 逆运动学来自经典的阻尼最小二乘 Jacobian 控制。Isaac Lab 官方
  `DifferentialIKController` 同样使用 PhysX Jacobian，支持 DLS 和批量 PyTorch 计算。
- RLBench 使用任务 waypoint 和 motion planner 为随机任务实例持续生成 demonstration。
- ManiSkill 提供 programmed motion-planning solutions 生成 imitation-learning demonstrations。
- RoboTwin 2.0 使用任务脚本、cuRobo、成功 seed 搜索和仿真随机化大规模合成双臂数据。

Berkeley MVP 选择更小的实现：Reach/Push 不需要完整碰撞路径规划器，直接使用 PhysX 实时 Jacobian、
DLS 和两阶段任务状态机。等任务出现障碍绕行、抓取序列或长时程接触后，再升级到 motion planner、
Isaac Lab Mimic 或 teleoperation；不要继续堆叠不可维护的任务状态机。

#### 8.2.2 当前专家算法

每个控制步从仿真读取真实的：

```text
q                 [B, 10]       arm joint positions
hand_position     [B, 2, 3]     left/right hand world positions
J                 [B, 2, 3, 10] PhysX position Jacobians
target_position   [B, 3]
joint_limits      [B, 10, 2]
```

选中左臂或右臂的 5 个关节后计算：

```text
error   = target_position - selected_hand_position
delta_q = gain * J^T * solve(J * J^T + damping^2 * I, error)
q_target = clip(q + clip(delta_q, -max_delta, max_delta), lower, upper)
```

首个基线固定：

- `damping = 0.05`；
- `gain = 0.8`；
- `max_delta = 0.08 rad / control step`；
- 物理频率 200 Hz，数据/控制频率 20 Hz；
- 未选中的手臂保持默认关节姿态；
- 所有输入、输出先做 shape 和 finite 检查。

Reach 直接将指定 hand frame 移到随机目标。Push 使用两阶段有限状态机：

1. `approach`：先移动到物体后方约 0.085 m；
2. `push`：接近阈值 0.035 m 后，将目标切到沿推送方向约 0.04 m；
3. 固定不参与平面推送的关节，降低垂直/横向扰动；
4. 只有物体进入目标区域且仍在桌面上才接受轨迹。

专家使用目标、物体位姿、Jacobian 和接触判定等 privileged state 生成标签；这些字段不进入 VLA
observation。VLA 只接收三路 RGB、语言指令和 10D 关节状态。

#### 8.2.3 采集、成功筛选和格式转换

每个 episode reset 会随机化目标手、目标/物体初始状态和任务 seed。每个 20 Hz timestep 先记录当前
observation，再执行专家的 10D 绝对关节目标，并记录：

```text
observation.state[10]
action[10]
camera_top RGB
camera_wrist_left RGB
camera_wrist_right RGB
timestamp
done / success
success_distance / object_on_table
```

只有显式 success termination 的 episode 才写入正式数据；单任务尝试次数超过目标 episode 数的四倍即失败，
不允许无限搜索成功 seed。原始 staging 使用 NPZ、JSON 和逐帧 PNG，随后通过官方
`LeRobotDataset.create/add_frame/save_episode/finalize` 写成 LeRobot v3 video dataset，并再次使用官方
reader 回读。

当前已生成并验证的 P1 overfit 数据：

- 原始数据：`outputs/vla/datasets/raw`；
- LeRobot v3：`outputs/vla/datasets/lerobot_v3`；
- 16 Reach + 16 Push，共 32 episode、928 frame；
- 20 Hz、三路 224×224 RGB、10D state/action；
- robot config 将 10D 映射到 LingBot 55D canonical space，其余维度由 mask 排除；
- norm stats、dataset manifest 和 joint-order manifest 独立保存并参与 checkpoint 追溯。

#### 8.2.4 能力边界与正式数据扩展

32 episode 数据只用于 schema、真实 forward/backward、动作反变换和小数据 overfit gate，不能作为最终
稳健策略的数据规模。Scripted expert 还存在轨迹风格单一、依赖 privileged state、失败恢复覆盖不足和
sim-to-real gap。正式数据按以下顺序扩展：

1. 增加目标位置、相机外参、光照、材质、桌面和物理参数随机化；
2. 增加初始手臂姿态、物体扰动、接触失败和恢复轨迹；
3. 随机化 expert gain/damping/速度并加入 collision-aware planner，避免只学习一种 DLS 轨迹；
4. 保留失败 episode 作为分析数据，但行为克隆默认只消费经验证的成功 demonstration；
5. 用少量真实机器人 teleoperation 数据校准视觉和动力学差异；
6. 对复杂任务使用 Isaac Lab Mimic/trajectory retargeting 扩增，而不是虚构吸附或夹爪关节。

### 8.3 数据质量检查

每个数据集构建时检查：

- state/action 长度恒为 10；
- 图片和 state/action 时间戳对齐；
- 没有 NaN/Inf；
- 关节值不超限；
- action velocity/acceleration/jerk 不异常；
- 静止帧比例；
- 相机丢帧和黑帧；
- 指令与目标对象一致；
- success 标签来自任务条件，不来自正奖励推断。

对每个 dataset version 重新计算 norm stats。不得沿用 RoboTwin statistics。

## 9. Berkeley 仓库改动边界

建议新增：

```text
source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/
├── __init__.py
├── fixed_hand_env_cfg.py
├── mdp/
│   ├── observations.py
│   ├── rewards.py
│   ├── events.py
│   └── terminations.py
└── config/berkeley/
    ├── __init__.py
    └── env_cfg.py

scripts/vla/
├── collect_lerobot.py
├── validate_dataset.py
├── scripted_expert.py
├── eval_lingbot_v2.py
└── train_lingbot_v2_4x4090.sh

configs/vla/
├── berkeley_humanoid_lite_lingbot_v2_4x4090.yaml
└── robot_configs/
    └── berkeley_humanoid_lite.yaml
```

建议 Gym task IDs：

```text
Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0
Isaac-Berkeley-Humanoid-Lite-FixedHand-Push-v0
Isaac-Berkeley-Humanoid-Lite-FixedHand-Hook-v0
Isaac-Berkeley-Humanoid-Lite-FixedHand-BimanualPinch-v0
```

不复用 `Velocity-Berkeley-Humanoid-Lite-v0`，因为 locomotion 与 manipulation 的 scene、observations、actions、rewards 和 termination 都不同。

资产侧：

- 在 URDF 中补充 hand collision。
- 重新生成 USD。
- 对比 hand visual/collision。
- 不改变现有 22 维 joint order。
- 不改变 locomotion 使用的 action scale。

### 9.1 阶段 1 的代码所有权

阶段 1 不把 LingBot-v2 源码复制进 Berkeley 仓库。通过：

```text
LINGBOT_VLA_V2_PATH=/absolute/path/to/lingbot-vla-v2
```

引用独立的上游源码目录。Berkeley 仓库只保存：

- task 和 asset 改动；
- Berkeley robot config；
- Berkeley post-training config；
- 数据采集/校验工具；
- 4 卡训练启动脚本；
- 原生 checkpoint 闭环评估脚本；
- 版本和产物 manifest。

训练脚本在启动前检查：

- `LINGBOT_VLA_V2_PATH` 存在；
- Python `>=3.11`；
- PyTorch 首个基线为 2.8.0；
- 可见 GPU 数量恰好为 4；
- 每张卡是 RTX 4090 或显存不少于 24 GB；
- checkpoint、Qwen3-VL 和数据路径存在；
- robot config 与 norm stats 存在；
- 输出目录不是源码目录。

阶段 1 不修改 RLinf，也不依赖 `/data/kk/RLinf` 能被 import。

阶段 1 产物建议写入生成目录：

```text
outputs/vla/lingbot_v2/<run_id>/
├── manifest.yaml
├── resolved_training_config.yaml
├── robot_config.yaml
├── norm_stats.json
├── dataset_manifest.json
├── checkpoints/
├── tensorboard/
├── open_loop_metrics.json
├── closed_loop_metrics.json
└── videos/
```

`manifest.yaml` 至少记录：

- Berkeley source revision identifier，由用户的外部版本管理流程提供；
- LingBot-v2 source revision identifier；
- Python/PyTorch/CUDA/FlashAttention 版本；
- GPU 名称、显存和拓扑摘要；
- checkpoint 输入与输出路径；
- dataset/norm stats hash；
- joint-order hash；
- 完整启动参数。

设计和实现过程不要求 Codex 使用 git；revision identifier 可以由用户提供，或使用源码归档 hash。

### 9.2 为什么官方 4 × A6000 配置不能直接照搬

LingBot-v2 官方文档给出的 4 卡示例是 4 × A6000，并说明每卡约需 49 GB。RTX 4090 只有 24 GB，因此“能使用 4 卡启动 torchrun”不等于“官方完整配置能装入 4 × 4090”。

#### 9.2.1 模型并不只有 Qwen3-VL 4B

Qwen3-VL 4B 的 BF16 权重可以装入单张 4090，但 LingBot-VLA v2 的完整训练对象还包括 MoE action expert 和对齐头。根据官方 6 个 safetensors 分片的 header，主 checkpoint 全部为 F32，精确统计为：

| 模块 | 参数量 | FP32 大小 | 占比 |
|---|---:|---:|---:|
| Qwen3-VL backbone | 4,437,815,808 | 16.532 GiB | 69.60% |
| Action expert routed experts | 1,358,954,496 | 5.062 GiB | 21.31% |
| Action expert 其他参数 | 368,439,168 | 1.373 GiB | 5.78% |
| Action expert shared experts | 58,392,576 | 0.218 GiB | 0.92% |
| Action expert router | 884,736 | 0.003 GiB | 0.01% |
| Depth/video/query alignment heads | 149,521,408 | 0.557 GiB | 2.35% |
| State/action/time projections | 1,899,319 | 0.007 GiB | 0.03% |
| **总计** | **6,375,907,511** | **23.752 GiB** | **100%** |

所以必须区分：

- Qwen3-VL backbone：约 4.438B 参数；
- 完整 LingBot-VLA v2：约 6.376B 参数；
- `train_expert_only: true` 后仍有约 1.938B 可训练参数，而不是一个很小的 adapter。

完整 checkpoint 的 FP32 权重已经接近一张 4090 的全部物理显存。模型加载不得先把完整 FP32 模型移动到单卡再执行 FSDP wrap，必须使用 meta initialization 和 sharded load。

#### 9.2.2 LingBot 混合精度的持久状态仍是 FP32

LingBot-v2 当前训练代码在启用 mixed precision 时先将模型转为 FP32，再通过 FSDP2 的 `MixedPrecisionPolicy` 将前向/反向的展开参数转换为 BF16。由此得到：

- FSDP parameter shard：FP32；
- optimizer 更新的原始参数：FP32；
- AdamW 一阶、二阶状态：FP32；
- gradient reduction：FP32；
- 前向/反向计算参数：通常 BF16；
- `enable_fp32: true` 时 action expert 的计算参数和激活也是 FP32。

因此标准 AdamW 对每个可训练参数的持久显存预算是：

```text
FP32 parameter        4 bytes
FP32 gradient         4 bytes
AdamW exp_avg         4 bytes
AdamW exp_avg_sq      4 bytes
--------------------------------
合计                 16 bytes
```

这里不再额外计算一份 FP32 master weight，因为 FSDP 保存的原始 FP32 parameter 本身就是 master parameter。

#### 9.2.3 全参数训练不适合 4 × 4090

设总参数量 `P = 6,375,907,511`，4 卡 FSDP2 FULL_SHARD 的理想持久显存为：

| 项目 | 每卡显存 |
|---|---:|
| FP32 parameter shard | 5.938 GiB |
| FP32 gradient shard | 5.938 GiB |
| AdamW m/v shard | 11.876 GiB |
| **持久状态小计** | **23.752 GiB** |

该数字尚未包含：

- FSDP all-gather、reduce-scatter 和 prefetch buffer；
- forward/backward activations；
- CUDA context、NCCL 和 attention workspace；
- allocator reserved memory 与碎片；
- depth/video teacher；
- `torch.compile` graph 和 workspace。

所以即使使用 FULL_SHARD，全参数 AdamW 的持久状态也已经占满单卡。DDP 更不可行，其每卡参数、梯度和 AdamW 状态合计约 95.008 GiB。

官方配置还使用 `enable_full_shard: false`，即 `reshard_after_forward: false`。这会在 forward 后保留展开参数以减少 backward 通信，并同时启用 future image、depth teacher、DINO-Video teacher 和 FP32 action expert。因此官方报告约 49 GB/卡是合理结果，不能把同一配置直接迁移到 24 GB 4090。

#### 9.2.4 Action-expert-only 的每卡显存预算

第一阶段把训练目标收窄为 Berkeley action adaptation：

- 从官方 LingBot-v2 6B checkpoint 开始；
- `train_expert_only: true`；
- 冻结 Qwen3-VL backbone；
- 初始冻结 vision encoder；
- 训练 action expert、state projection 和必要的 action input/output projection；
- 不在首个闭环中训练 depth/video teacher 分支；
- 不在首个闭环中联合训练 locomotion。

冻结 Qwen 后：

```text
总参数 P       = 6.375907511B
可训练参数 T   = 1.938091703B
FSDP shard 数  = 4
```

每卡持久显存为：

```text
M_persistent = 4P/4 + 4T/4 + 8T/4
             = 11.353 GiB
```

| 项目 | 每卡显存 |
|---|---:|
| 冻结 Qwen FP32 parameter shard | 4.133 GiB |
| 可训练 expert/head FP32 parameter shard | 1.805 GiB |
| 可训练 FP32 gradient shard | 1.805 GiB |
| AdamW m/v shard | 3.610 GiB |
| **持久状态小计** | **11.353 GiB** |

在 micro batch 1、224 像素图像、gradient checkpointing、无 auxiliary teacher 的前提下，工程峰值预算是：

| 显存类别 | 每卡预算 |
|---|---:|
| 参数、梯度、AdamW 持久状态 | 11.35 GiB |
| FSDP 通信与 prefetch buffer | 0.5～1.5 GiB |
| Action expert activations | 2～4 GiB |
| Frozen Qwen forward 临时张量 | 0.5～1.5 GiB |
| CUDA、NCCL、attention workspace | 1.5～2.5 GiB |
| allocator 碎片和其他张量 | 0.5～1 GiB |
| **预计峰值** | **15.5～20.5 GiB** |

这是用于决定首个 smoke 配置的预算，不是未经实测的容量保证。相机数量、image token 数、action chunk、FSDP wrap 边界和预取行为都会改变峰值。正式训练要求所有 rank 的 `max_memory_reserved` 不超过 21.5 GiB，以保留至少约 2 GiB 的安全余量。

Berkeley/LingBot 的 55 维 state 和 `50 × 55` action target 本身不是显存瓶颈。单样本使用 FP32 时二者合计约 11 KB，远小于视觉 activation、模型状态和通信 buffer。

#### 9.2.5 4 卡首个训练配置

首个 4 卡显存基线：

```yaml
train:
  data_parallel_mode: fsdp2
  enable_full_shard: true
  module_fsdp_enable: true
  vlm_fsdp: true
  enable_gradient_checkpointing: true
  train_expert_only: true
  freeze_vision_encoder: true
  micro_batch_size: 1
  gradient_accumulation_steps: 1
  global_batch_size: 4
  use_compile: false
  optimizer: adamw
  enable_fp32: false
```

数据侧首个显存基线：

```yaml
data:
  img_size: 224
  use_future_image: false
```

辅助 teacher 首轮必须通过空配置整体关闭：

```yaml
train:
  align_params: {}
```

只将 depth/video loss weight 设为 0 不足以关闭 teacher。当前训练入口以 `align_params != {}` 判断是否构建 depth alignment 路径，所以保留非空 `align_params` 仍可能加载 MoGe、LingBot-Depth 和 DINO-Video。

模型加载还应使用：

```yaml
train:
  init_device: meta
```

禁止先执行完整 FP32 `model.cuda()` 再 wrap FSDP。若四个 rank 各自在 CPU 构建完整 FP32 模型，仅模型副本就接近 95 GiB；主机内存至少建议 128 GB，无法确认 sharded/meta load 时建议 192 GB 或更高。

#### 9.2.6 显存 smoke 的观测点

AdamW 状态通常在第一次 `optimizer.step()` 时延迟创建，因此只完成 forward 或 backward 不能证明配置可训练。显存 smoke 至少执行两个完整 optimizer step，并在每个 rank 记录：

1. 模型构建后；
2. FSDP wrap 和 sharded load 后；
3. 第一次 forward 后；
4. 第一次 backward 后；
5. 第一次 optimizer step 后；
6. 第二次 optimizer step 后。

记录指标：

```python
torch.cuda.memory_allocated()
torch.cuda.memory_reserved()
torch.cuda.max_memory_allocated()
torch.cuda.max_memory_reserved()
```

验收条件：

- 每卡 `max_memory_reserved <= 21.5 GiB`；
- 四个 rank 的峰值差异不超过 0.5 GiB，或有明确的 rank-specific 原因；
- 第一次 `optimizer.step()` 不发生 AdamW state 初始化 OOM；
- 第二步后 reserved memory 不继续无界增长；
- 模型清单确认 depth/video teacher 没有被构建。

这些是 4 × 24 GB 的起始配置和验收预算，不是未经测量的“保证可装下”。

#### 9.2.7 4 × RTX 4090 实测结果

2026-07-26 已使用真实官方 6B checkpoint、Qwen3-VL 4B、32 个 Berkeley Isaac episode 和
4 个 FSDP2 rank 完成 20-step、100-step 和 100→105 resume。不是空模型、随机 tensor 或
dummy dataset。

运行时模型统计为：

```text
总参数             6,226,384,951
可训练参数         1,788,569,143
冻结 Qwen 参数     4,437,815,808
可训练 parameter tensors       875
```

估算章节使用 checkpoint index 得到的 6.376B/1.938B 比实际 active model 高约 0.149B；
原因是官方 checkpoint 还包含本阶段关闭的 depth/video alignment heads。训练 loader 允许这些
已知 extra keys，但没有实例化 teacher，也没有把它们放入 optimizer。正式容量结论应以运行时
模型和 per-rank CUDA recorder 为准。

20-step 与 100-step 首两步的四个 rank 数值一致：

| 观测点 | allocated/卡 | reserved/卡 | 历史 peak allocated | 历史 peak reserved |
|---|---:|---:|---:|---:|
| FSDP wrap + sharded load | 5.831 GiB | 5.943 GiB | 7.642 GiB | 7.816 GiB |
| forward 1 | 7.726 GiB | 11.498 GiB | 9.709 GiB | 11.498 GiB |
| backward 1 | 7.523 GiB | 13.559 GiB | 10.728 GiB | 13.559 GiB |
| optimizer step 1 | 10.856 GiB | 14.787 GiB | 12.524 GiB | 14.787 GiB |
| forward 2 | 11.057 GiB | 16.906 GiB | 13.041 GiB | 16.906 GiB |
| backward/optimizer step 2 | 10.856 GiB | 17.096 GiB | 14.059 GiB | 17.096 GiB |

因此实测显存分布可以解释为：

- FSDP sharded model 常驻约 5.83 GiB allocated；
- 第一次 forward/activation/通信把 reserved 推到 11.50 GiB；
- backward 临时张量把 reserved 推到 13.56 GiB；
- AdamW 为 875 个可训练 tensor 延迟创建 m/v 后，allocated 增加约 3.33 GiB；
- 第二步由于 allocator 和 FSDP buffer 稳态达到 17.10 GiB；
- step 64 的 `nvidia-smi` 与 step 4 相同，均约 18.35 GiB/卡，没有随步数增长；
- 100→105 DCP resume 的 peak reserved 为 17.211 GiB，仍低于 21.5 GiB；
- 四个 rank 的 frozen optimizer state 均为 0。

显存门限余量：

```text
21.500 GiB gate - 17.096 GiB initial peak = 4.404 GiB
21.500 GiB gate - 17.211 GiB resume peak  = 4.289 GiB
```

注意 `nvidia-smi` 约 18.35 GiB 与 PyTorch peak reserved 17.10/17.21 GiB 不矛盾；
前者还包含 CUDA context、NCCL 和 PyTorch allocator 之外的进程显存。

真实产物：

```text
outputs/vla/lingbot_v2/task10_20step_03/memory_report.json
outputs/vla/lingbot_v2/task10_20step_03/checkpoints/global_step_20/
outputs/vla/lingbot_v2/task10_100step_01/memory_report_before_resume.json
outputs/vla/lingbot_v2/task10_100step_01/memory_report.json
outputs/vla/lingbot_v2/task10_100step_01/resume_report.json
outputs/vla/lingbot_v2/task10_100step_01/checkpoints/global_step_{100,105}/
```

每个 step 100/105 checkpoint 含 64 个 model DCP 分片、64 个 optimizer DCP 分片、
非空 metadata 和 3 个 HF safetensors，单个 checkpoint 约 49 GiB。resume 日志明确从
`Step: 100/105` 开始并执行 101–105，没有重新从 step 1 训练。

本轮还暴露并修复了两个启动边界：

1. LingBot-v2 当前解析 `--data.norm_stats_file`，但 dataset builder 没有向
   `FeatureTransform` 传递该覆盖值。Berkeley launcher 现在在每个 run 内生成 runtime robot
   YAML，将 norm stats 固化为真实绝对路径，不修改上游源码。
2. 上游 `train.sh` 使用 `torchrun | tee` 且没有 `pipefail`，rank 失败会被错误报告为成功。
   Berkeley launcher 改为在自己的 `set -euo pipefail` shell 中 `source` 上游脚本，并显式
   设置 `CUDA_VISIBLE_DEVICES=0,1,2,3`。

#### 9.2.8 32-episode overfit 与独立 held-out open-loop 实测

同一个 100→105 run 的 TensorBoard `training/vla_loss` 有 105 个真实 optimizer step：

```text
前 20 步中位数             0.390747
后 20 步中位数             0.106323
后/前比例                  0.272102
overfit gate               <= 0.5，passed
```

因此该 checkpoint 通过 P1-M4 小数据 overfit，但仍不称为正式 SFT。原 32 episode 全部被训练
读取，不能再从中切一个“验证集”。为避免数据泄漏，另用 `seed_base=9000` 在真实 Isaac 中采集
16 Reach + 16 Push；Push seed 使用独立的 `1_000_000` namespace。每条 metadata 和 raw manifest
记录 `dataset_role`、`capture_seed` 和 `episode_source_id`。

held-out 数据的真实产物：

```text
outputs/vla/datasets/raw_heldout/                         32 episodes
outputs/vla/datasets/raw_heldout/validation_report.json
outputs/vla/datasets/lerobot_v3_heldout/                  933 frames
outputs/vla/lingbot_v2/task10_100step_01/overfit_metrics.json
outputs/vla/lingbot_v2/task10_100step_01/heldout_open_loop_metrics.json
outputs/vla/lingbot_v2/task10_100step_01/golden_batch.pt
```

官方 LeRobot v3 writer/reader 回读确认三路 224×224 AV1 RGB、20 Hz 和 10D state/action。原生
LingBot Qwen3VL deploy server 加载 step 105 HF checkpoint，以保存的固定 flow noise 执行完整
10-step denoise。误差计算显式排除 `action_is_pad`，没有沿用上游 evaluator 把尾部 padding 当真值
的行为：

| 数据 | 有效 action 标量 | MAE | MSE | RMSE |
|---|---:|---:|---:|---:|
| held-out overall | 9,330 | 0.063132 | 0.013605 | 0.116639 |
| Reach | 1,500 | 0.041233 | 0.005517 | 0.074279 |
| Push | 7,830 | 0.067327 | 0.015154 | 0.123102 |

golden artifact 保存原始三相机/语言/10D state、官方 FeatureTransform 后的 tensors、固定 55D
flow noise、sampled normalized `(50, 55)` chunk、`action_is_pad` 和 unapply 后 `(50, 10)` action。
阶段 2 必须复用 noise；否则 flow sampler 的随机性会被误判为 adapter 不等价。

采集时还复现了一个生命周期问题：同一 Isaac App 先关闭 Reach env 再创建 Push env 会持续占用
CPU/GPU 但不产生 episode。两类专家本身分别正常。采集入口现在把 `--task both` 自动拆成两个
顺序子进程，使每种环境拥有独立 Isaac App 生命周期；已完成的 raw episode 不会被覆盖。

### 9.3 4 × 4090 训练升级阶梯

只允许一次改变一个显存变量：

1. **P1-M0：模型加载。** 四个 rank 成功加载 full-shard 模型。
2. **P1-M1：单步 backward。** micro batch 1，完成 forward/backward/optimizer step。
3. **P1-M2：20-step memory smoke。** 无 OOM、显存不持续增长。
4. **P1-M3：100-step checkpoint smoke。** 保存、退出、恢复并继续训练。
5. **P1-M4：小数据 overfit。** 32 个 episode 上 loss 明显下降。
6. **P1-M5：正式 SFT。** 扩展 dataset 和训练步数。

如果 P1-M1 仍然 OOM，按顺序处理：

1. 核对 `enable_full_shard` 是否真的生效，而不是各卡复制完整模型。
2. 核对冻结参数没有 optimizer state 和 gradient。
3. 核对 depth/video teacher 没有被构建。
4. 启用 activation offload 或 FSDP CPU offload，但记录吞吐影响。
5. 缩短训练 action chunk 或减少相机，只能作为有明确模型兼容性验证的最后手段。

第一阶段不直接引入未经 LingBot-v2 验证的 QLoRA、量化 optimizer 或自定义 CUDA kernel；这些会同时改变数值、checkpoint 和 FSDP 路径。

### 9.4 多卡启动与 batch 语义

LingBot-v2 的 `train.sh` 根据 `CUDA_VISIBLE_DEVICES` 计算 `NPROC_PER_NODE` 并使用 `torchrun`。Berkeley wrapper 的目标调用形态：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
bash "$LINGBOT_VLA_V2_PATH/train.sh" \
tasks/vla/train_lingbotvla.py \
/data/kk/Berkeley-Humanoid-Lite/configs/vla/berkeley_humanoid_lite_lingbot_v2_4x4090.yaml
```

实际脚本应先进入 LingBot-v2 根目录，并将 Berkeley config、dataset、norm stats 和 output 全部转换为绝对路径。

global batch 必须满足：

```text
global_batch_size
= micro_batch_size
× data_parallel_size
× gradient_accumulation_steps
```

4 卡初始值：

```text
1 × 4 × 1 = 4
```

需要更大的有效 batch 时优先增加 gradient accumulation，不增加 micro batch。不得沿用官方 RoboTwin config 中与 4 卡不一致的 `global_batch_size: 3`。

### 9.5 4 卡训练运行方式

4 张 GPU 在不同作业阶段复用，不同时运行：

```text
作业 A：Isaac 数据采集
  -> 关闭 Isaac
作业 B：4 × 4090 LingBot SFT
  -> 关闭训练
作业 C：Isaac + LingBot closed-loop evaluation
```

这样避免：

- Isaac renderer 抢占训练显存；
- 不同 PyTorch 版本加载到同一进程；
- 训练吞吐受仿真波动影响；
- 误把 online RL 当成阶段 1 SFT。

4 卡 smoke 验收：

- `WORLD_SIZE=4`；
- 四个 rank 均有训练日志；
- 每卡 peak reserved memory 小于物理显存并留出安全余量；
- 20 step 后显存无单调增长；
- loss 在各 rank 聚合一致；
- 100 step 无 NaN/Inf；
- DCP checkpoint 可由 4 rank 恢复；
- 恢复后 global step、optimizer 和 scheduler 连续；
- 不要求 Isaac 同时运行。

## 10. RLinf 仓库改动边界

本节全部属于阶段 2。只有阶段 1 同时交付以下产物后才开始：

```text
Berkeley SFT checkpoint
Berkeley robot config
Berkeley norm stats
dataset manifest
joint-order manifest
native inference golden batch
Isaac closed-loop baseline metrics
4 × 4090 training/resume report
```

阶段 2 的第一项工作不是 GRPO，而是用 golden batch 证明 RLinf adapter 与阶段 1 原生 LingBot wrapper 等价。

### 10.1 Isaac task wrapper

新增：

```text
rlinf/envs/isaaclab/tasks/berkeley_fixed_hand.py
```

职责：

- 根据 task ID 启动 Berkeley Isaac env；
- 将 Isaac observation 转为 RLinf observation；
- 将 10 维 action chunk 送入 env；
- 保留 task description；
- 读取明确的 success/failure 指标；
- 处理 reset state IDs；
- 支持 train/eval camera 配置。

在：

```text
rlinf/envs/isaaclab/__init__.py
```

注册上述四个任务。

现有 `IsaaclabBaseEnv._record_metrics()` 使用 `step_reward > 0` 推断 success，且 `step()` 丢弃底层 infos。这不适合带 shaped reward 的 Berkeley task。

最小修复方案：

- Berkeley wrapper 覆盖 metrics 记录逻辑；
- success 只读取 task 输出的 boolean success；
- failure 读取 boolean failure；
- reward 保持独立。

只有当第二个 Isaac task 也需要同样行为时，再把这个修复上移到通用 base class。

### 10.2 LingBot-VLA v2 model package

新增：

```text
rlinf/models/embodiment/lingbotvla_v2/
├── __init__.py
├── lingbotvla_v2_policy.py
├── preprocessing.py
├── flow_sampler.py
└── sft_builder.py
```

并注册新的：

```text
model_type: lingbotvla_v2
```

不要让 `model_type: lingbotvla` 根据 checkpoint 内容猜测 v1/v2。

注册和分发至少涉及：

- `rlinf/config.py` 的 `SupportedModel` 常量；
- `rlinf/models/__init__.py` 的 lazy model builder；
- FSDP actor worker 中按 model type 选择 SFT/embodied forward 的分支；
- FSDP wrap/no-split policy；
- checkpoint save/load 与 rollout weight sync；
- `requirements/install.sh` 的独立 `lingbotvla_v2` model installer；
- Berkeley env 与 LingBot-v2 组合的安装分支。

安装入口必须继续保留 `lingbotvla` v1。新的 installer 指向官方
`Robbyant/lingbot-vla-v2` 或用户明确提供的 `LINGBOT_VLA_V2_PATH`，不能复用当前指向 RLinf v1 fork 的 `LINGBOT_PATH`。

`LingbotVlaV2Policy` 实现 RLinf `BasePolicy`：

- `predict_action_batch()`：rollout 采样；
- `default_forward()`：actor 重新计算 log-prob；
- `sft_forward()` 或 RLinf 对应的 SFT 路径；
- checkpoint overlay；
- FSDP wrap policy；
- active action mask；
- MoE auxiliary loss。

直接复用 LingBot-v2：

- `LingbotVlaV2Policy`；
- Qwen3-VL patch；
- processor；
- `FeatureTransform`；
- normalization；
- model config。

不要在 RLinf 中复制完整 LingBot-v2 源码。

### 10.3 RL sampling 与 log-prob

LingBot-v2 原生 `sample_actions()` 面向推理，并不自动提供 RLinf 训练所需的 action log-prob。

GRPO 适配必须产生并保存：

- initial action noise；
- denoising timesteps；
- selected denoising step indices；
- stochastic trajectory chain；
- old log-probs；
- normalized actions；
- action/state valid masks；
- language tokens/masks；
- image tokens或可重建输入；
- episode/group identifiers。

actor update 时使用相同：

- noise schedule；
- timestep；
- SDE variance；
- action mask；
- normalization；
- observation；

重新计算 new log-probs。

必须验证：

```text
rollout old_logprob
≈ actor forward recomputed_logprob
```

在 actor 权重未更新、随机种子相同的情况下，两者误差必须低于约定 tolerance。

padding 的 4 个 arm dimensions 和其余 canonical dimensions不得进入：

- log-prob sum；
- entropy；
- PPO/GRPO ratio；
- SFT action loss；
- advantage aggregation。

否则不同 embodiment 的 padding 数量会改变 loss scale。

还需要单独验证 action chunk 的时间 mask。若 flow sampler 只能给出“整个 chunk 的联合 log-prob”，无法得到可正确屏蔽的逐时间/逐维 transition log-prob，则不能直接用前 5 步奖励更新完整 50 步 action。按以下顺序处理：

1. 优先让 sampler 返回可按 action time/dimension 聚合的 transition log-prob。
2. 若做不到，验证 LingBot-v2 是否支持在 RL 阶段把 `model_chunk_size` 改为与 `execution_horizon` 相同。
3. 两者都做不到时，暂不宣称 receding-horizon GRPO 正确，先完成 frozen-policy evaluation 和 SFT。

不得用“把完整 chunk 的 log-prob 除以 10”一类经验缩放掩盖 credit assignment 问题。

### 10.4 MoE 训练

阶段 1 SFT 和阶段 2 初始 RL 都采用相同的保守训练范围：

1. 冻结 vision-language backbone。
2. 训练 action/state projection 和 action expert。
3. 保留 LingBot-v2 的 MoE load-balance 观测指标。
4. 根据有效 batch size 决定是否启用 sequence-wise auxiliary loss 和 router z-loss。

需要监控：

- 每层 expert load；
- dead expert；
- max/min load ratio；
- router entropy；
- auxiliary loss；
- action expert gradient norm。

只有 action-expert-only 已稳定提升后，才解冻视觉或语言模块。

### 10.5 配置

新增：

```text
examples/embodiment/config/model/lingbotvla_v2.yaml
examples/embodiment/config/env/isaaclab_berkeley_fixed_hand.yaml
examples/embodiment/config/isaaclab_berkeley_reach_grpo_lingbotvla_v2.yaml
examples/embodiment/config/isaaclab_berkeley_push_grpo_lingbotvla_v2.yaml
```

Hook/Carry 和 Bimanual Pinch 在前两项通过后添加，不提前复制四份大配置。

配置中应显式区分：

- `model_chunk_size`
- `execution_horizon`
- `action_dim = 10`
- `canonical_arm_dim = 14`
- `control_hz`
- `robot_config_path`
- `norm_stats_path`
- `model_path`
- `qwen3_path`

除了配置文件，还需要在 `MultiStepRolloutWorker` 及其 async 对应实现中：

- 用 `execution_horizon` 计算 `n_train_chunk_steps` 和 `n_eval_chunk_steps`；
- 对模型输出切 prefix 后再调用 env；
- 将 `action_time_mask` 传给 rollout result 和 actor；
- 保持未配置时的旧语义。

## 11. SFT 与 RL 训练流程

### 11.1 阶段 1A：环境与数据

```text
Isaac task
  -> scripted expert / teleop
  -> LeRobot dataset
  -> validation
  -> normalization statistics
```

先用少量 episode 验证 schema，再大规模采集。

### 11.2 阶段 1B：4 × 4090 LingBot-v2 SFT

先在 LingBot-v2 原生训练入口完成 SFT，因为它是模型官方、最短的已验证路径。训练由 Berkeley 仓库中的 wrapper 和配置启动，但模型实现仍来自独立 LingBot-v2 源码目录。

步骤：

1. 加载官方 6B checkpoint。
2. 使用 Berkeley robot config。
3. 使用 Berkeley norm stats。
4. 4 rank FSDP2 action-expert-only SFT。
5. 20-step memory smoke 和 100-step checkpoint/resume smoke。
6. 32 个 episode overfit 测试。
7. held-out dataset open-loop evaluation。
8. 原生 LingBot wrapper + Isaac closed-loop evaluation。

SFT checkpoint 是 RLinf RL post-training 的初始策略。

### 11.3 阶段 2A：RLinf frozen-policy evaluation

在实现 RL loss 前先验证：

- RLinf model adapter 输出与 LingBot 原生 deploy wrapper 一致；
- 同一输入的 normalized action chunk 一致；
- unapply 后 10 维动作一致；
- RLinf -> Isaac loop 能完成 SFT baseline；
- action chunk 和 reset 没有错位。

### 11.4 阶段 2B：RLinf GRPO

阶段 2 首先选择 GRPO，不先加入 value head：

- 与当前 RLinf LingBot v1 路径最接近；
- 减少 critic 设计和额外显存；
- 可通过同一 reset state 的 group rollout 估计相对优势。

建议：

- group 内使用相同初始状态和任务指令；
- group 中随机 action sampling seed 不同；
- advantage 在 group 内归一化；
- 对 SFT reference 使用 KL 约束；
- reward 使用明确 success 加少量 shaped progress；
- 第一轮只训练 action expert。

PPO actor-critic 是后续选项，不属于阶段 2 首个闭环的必要条件。

## 12. 奖励、成功和防止 reward hacking

三类信号必须分开：

```text
reward:      优化用连续标量
success:     任务是否完成的 boolean
termination: episode 是否结束
```

不允许：

- `reward > 0` 等价 success；
- 末端靠近但未推动物体即判定 Push 成功；
- 物体跌落后仍因接近目标得到成功；
- Hook 任务靠高速撞击把物体弹入目标；
- Pinch 任务由单手推入目标却算双手夹持成功。

每个任务都应包含独立的 evaluation success predicate，RL reward 调整不能修改该 predicate。

## 13. 运行时与依赖设计

### 13.1 为什么不能直接写 `torch>=2.8`

无上限 `>=2.8` 会允许未来未经验证的：

- PyTorch 2.9、2.10 或 3.x；
- 不匹配的 torchvision/torchaudio；
- 不匹配的 Triton；
- 没有预编译 wheel 的 FlashAttention；
- FSDP 私有行为变化；
- MoE kernel ABI 变化。

因此使用两层策略：

```text
兼容声明：经过验证的窄范围
部署锁定：一个精确版本组合
```

初始组合：

```text
Python             3.11.x
PyTorch            2.8.0
torchvision        0.23.0
torchaudio         2.8.0
Triton             3.4.0
FlashAttention     2.8.3
Transformers       4.57.3
```

Python 3.11 是首选，因为 Berkeley/RLinf 已使用 3.11，而 LingBot package 本身声明 Python `>=3.8`。官方 LingBot Python 3.12 环境仍作为对照组。

通过 Python 3.11 测试后，可以声明：

```text
Python >=3.11,<3.13
```

PyTorch 初始仍锁定 2.8.0。只有兼容矩阵通过后才扩展，例如：

```text
PyTorch >=2.8,<2.9
```

不能从“2.8.0 能运行”直接推导出“所有 >=2.8 都支持”。

### 13.2 PyTorch 升级兼容矩阵

每个候选 PyTorch 版本必须通过：

1. LingBot import。
2. Qwen3-VL processor/model load。
3. FlashAttention import 和 forward。
4. 单样本 action inference。
5. batch action inference。
6. BF16 forward/backward。
7. MoE routing 和 auxiliary loss。
8. FSDP wrap、optimizer step 和 checkpoint save/load。
9. rollout/recomputed log-prob parity。
10. 100 个 RL update step smoke。

同时使用与该 PyTorch 版本匹配的 torchvision、torchaudio、Triton，并重新构建或安装匹配 ABI 的 FlashAttention。

### 13.3 Isaac 与模型依赖隔离

当前 Berkeley Isaac 容器：

```text
Python 3.11
PyTorch 2.7
Isaac Sim 5.1 generation
Isaac Lab 0.54.3
```

模型环境：

```text
Python 3.11
PyTorch 2.8.0
LingBot-VLA v2
RLinf 0.3
```

阶段 1 不需要把两个环境合并：

- 数据采集和 closed-loop simulator 使用 Isaac 环境。
- SFT 使用独立 LingBot-v2 PyTorch 2.8 环境。
- 数据集、checkpoint 和推理请求是两个环境的边界。
- 4 卡 SFT 时不启动 Isaac。

以下决策门只在阶段 2 的 RLinf online rollout 中出现：

#### 路径 1：统一 PyTorch 2.8，优先尝试

在一次性测试环境中验证 Isaac Sim 5.1 + Berkeley task + RLinf + LingBot-v2 是否能共同运行于 PyTorch 2.8。

如果通过：

- 使用 RLinf 原生 Isaac env worker；
- 不需要 sidecar；
- actor/rollout/env collective 使用相同 PyTorch/CUDA stack。

不得直接修改当前已验证训练容器来做试验。

#### 路径 2：Isaac sidecar，兼容失败时采用

如果 Isaac 不能稳定运行于 PyTorch 2.8：

- RLinf actor、rollout、env proxy worker 全部使用 PyTorch 2.8。
- Isaac sidecar 保留当前 PyTorch 2.7 环境。
- RLinf collective 内不出现 PyTorch 2.7 worker。
- proxy 与 sidecar 使用版本中立的 batched protocol。

协议只传：

- uint8 images；
- float32 states/actions/rewards；
- bool success/termination；
- int episode/reset IDs；
- UTF-8 task text；
- shape/dtype metadata。

禁止通过该边界 pickle 任意 Python 对象或传递 PyTorch CUDA storage。

同机优先使用 shared memory + control socket；跨机才使用明确版本的 RPC/stream protocol。第一版只实现一种部署形态，不同时维护 shared-memory 和网络两个后端。

#### 不推荐：混合 PyTorch 2.7/2.8 的 RLinf worker collective

RLinf 的 Channel 会使用 PyTorch distributed、GLOO/NCCL 和 tensor metadata。不同 PyTorch minor version 混在同一个 collective 中即使偶尔能启动，也不是可靠训练基线。

## 14. 验证与验收

### 14.1 资产和环境

- fixed-root reset 稳定。
- hand link pose 正确。
- hand collision 与 visual 对齐。
- 10 维 action 顺序测试通过。
- 零动作不会产生明显漂移。
- 关节限速/限位生效。
- 相机图像无黑帧且视角正确。
- vectorized reset 不串 episode。

### 14.2 数据

- 32 episode overfit dataset 可被 LingBot loader 读取。
- robot config、dataset、norm stats 的关节顺序一致。
- normalize -> unnormalize round-trip 误差在 tolerance 内。
- image/state/action timestamp 对齐。
- success 标签可复算。

### 14.3 模型

- 阶段 1 在 4 × RTX 4090 上通过 20-step memory smoke。
- 阶段 1 在 4 × RTX 4090 上通过 100-step checkpoint/resume smoke。
- 四个 rank 的 world size、loss 聚合和 global batch 正确。
- 冻结参数没有 gradient 和 optimizer state。
- depth/video teacher 在首个配置中没有占用训练显存。
- 阶段 1 原生 wrapper 完成 Berkeley closed-loop baseline。
- LingBot 原生 wrapper 与 RLinf wrapper 的 normalized action 接近。
- unapply 后恰好输出 10 维。
- padding 维度改变不会改变有效维度 loss scale。
- batch size 1 与 batch size N 的单样本输出一致。
- FSDP checkpoint 可恢复。
- actor 与 rollout 权重同步后输出一致。

### 14.4 RL

本节只属于阶段 2。阶段 1 的完成不要求存在 old/new log-prob 或 RLinf checkpoint。

Smoke：

- 少量 env；
- 2 个 rollout/update；
- checkpoint 写出；
- 没有 NaN；
- old/new log-prob parity。

正式验收使用独立随机种子和 held-out scene randomization。初始工程门槛：

| 任务 | SFT baseline 建议门槛 | RL 后训练目标 |
|---|---:|---:|
| Reach | ≥80% | 不下降，且动作更平滑 |
| Push | ≥60% | 提升至少 10 个百分点 |
| Hook/Carry | ≥40% | 提升至少 10 个百分点 |
| Bimanual Pinch | ≥30% | 提升至少 10 个百分点 |

这些数值是第一轮工程 gate，不是论文最终指标。如果 scripted expert 的可达上限低于门槛，应先修复任务/资产，而不是降低模型目标掩盖问题。

至少检查三个训练 seed，并同时报告：

- success rate；
- progress score；
- episode length；
- action clipping rate；
- collision impulse；
- inference latency；
- training throughput；
- KL；
- entropy；
- expert load balance。

## 15. 分阶段实施计划

### 阶段 1：Berkeley + LingBot-v2，4 × 4090

阶段 1 所有源码改动和入口都位于 Berkeley 仓库；LingBot-v2 作为外部模型源码依赖。RLinf 不参与阶段 1。

#### P1.0：契约和物理前置

- 固定 10 维 joint order。
- 补齐 hand collision。
- 建立 fixed-root manipulation config。
- 建立 Reach task。
- 建立 robot config 和 normalization round-trip test。

退出条件：Reach scripted expert 在 vectorized env 中稳定运行。

#### P1.1：LeRobot 数据

- Reach/Push scripted expert。
- LeRobot exporter 和 validator。
- 计算 Berkeley norm stats。

退出条件：32 episode 数据能完成 normalize/unapply round-trip，并可由 LingBot loader 读取。

#### P1.2：Python 3.11 + PyTorch 2.8 模型兼容性

- 建立独立 LingBot-v2 环境。
- 加载 6B checkpoint 和 Qwen3-VL。
- 完成单样本和 batch inference。
- 完成 BF16 action-expert backward。

退出条件：不依赖 RLinf 完成 forward/backward。

#### P1.3：4 × 4090 memory/checkpoint smoke

- FSDP2 full shard。
- action-expert-only。
- micro batch 1、global batch 4。
- 20-step memory smoke。
- 100-step save/resume smoke。

退出条件：四卡无 OOM、无显存持续增长、DCP checkpoint 可恢复。

#### P1.4：正式 SFT

- 32 episode overfit。
- Reach/Push 完整数据训练。
- held-out open-loop evaluation。
- 保存配置、版本、norm stats 和 checkpoint manifest。

退出条件：SFT Reach 和 Push 达到初始门槛。

#### P1.5：Berkeley 原生闭环

- 用 LingBot 原生 deploy/inference wrapper 加载 SFT checkpoint。
- 在 Isaac 中执行 action chunk prefix。
- 记录成功率、动作 clip、推理延迟和失败视频。

退出条件：形成可重复的 SFT baseline，且不需要 RLinf。

### 阶段 2：接入 RLinf

阶段 2 以 P1.5 的 checkpoint 和 golden batch 为不可变输入。

#### P2.0：安装和模型注册

- 增加独立 LingBot-v2 安装入口。
- 注册 `lingbotvla_v2`。
- 支持阶段 1 checkpoint overlay。

退出条件：RLinf 可加载模型并完成单 batch inference。

#### P2.1：Isaac env integration

- 注册 Berkeley Isaac wrapper。
- 显式 success/failure。
- action chunk `execution_horizon`。
- reset state IDs。

退出条件：无模型训练时 env wrapper 行为与阶段 1 一致。

#### P2.2：inference parity

- 对齐原生/RLinf inference。
- 对齐 FeatureTransform、norm stats、active mask 和 action prefix。

退出条件：RLinf frozen-policy evaluation 与原生 wrapper 结果一致。

#### P2.3：RLinf GRPO

- flow-SDE sampler。
- trajectory/log-prob 保存。
- actor recomputation。
- valid mask。
- action-expert-only GRPO。
- Reach/Push RL 实验。

退出条件：至少一个任务相对 SFT 提升 10 个百分点，且无 reward hacking。

#### P2.4：RL checkpoint/export

- 保存和恢复 actor/rollout checkpoint。
- 导出可被阶段 1 原生 wrapper 加载的权重。
- 在阶段 1 evaluation harness 中复测。

退出条件：RL 提升不是 RLinf wrapper 特有现象。

### 后续阶段：复杂接触和移动操作

#### P3：固定手爪复杂任务

- Hook/Carry。
- Bimanual Pinch。
- 多任务语言混训。
- 更强视觉和物理随机化。

退出条件：四类任务可在同一模型和统一 robot contract 下评估。

#### P4：移动操作

- VLA 新增 3 维 mobility command。
- 现有 locomotion policy 接收 `[vx, vy, wz]`。
- supervisor 负责 stand/idle/recovery。
- manipulation arm targets 与 locomotion arm posture 协调。

这一阶段不让 VLA 直接输出腿部 12 维关节动作。

## 16. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| hand link 无 collision | 接触任务不可训练 | M0 补 collision 并独立验收 |
| 固定手爪任务可操作性低 | expert 和 VLA 上限低 | 先 Reach/Push；物体设计匹配真实手爪 |
| 官方配置约需每卡约 49 GB | 4 × 4090 24 GB OOM | action-expert-only、full shard、gradient checkpoint、关闭 teacher |
| 4090 通常无 NVLink | FSDP2 通信降低吞吐 | 先测 PCIe/NCCL 拓扑；以可训练为首要目标 |
| 冻结参数仍创建 optimizer state | 显存异常增长 | 在 optimizer 构建后检查 trainable parameter/state 数 |
| teacher loss 设零但模型仍被构建 | 关闭辅助项仍 OOM | 进程模块清单和 peak memory 验证；必要时补显式 build gate |
| 10D 到 14D padding 计入 loss | loss scale 错误 | 全流程 valid mask 单测 |
| joint order 漂移 | 模型输出错误关节 | golden vector + 单一 robot config |
| 使用 RoboTwin norm stats | 动作饱和 | 每个 Berkeley dataset 重算 |
| RLinf v1 adapter 被强行复用 | Qwen/MoE/动作格式错误 | 独立 `lingbotvla_v2` model type |
| 原生 sampler 无 log-prob | 无法 GRPO/PPO | 实现并验证 flow-SDE parity |
| shaped reward 被当作 success | 指标虚高 | 独立 boolean success |
| action chunk 开环过长 | 推理延迟和控制失败 | chunk 50、只执行前 5 步 |
| Torch 2.7/2.8 collective | 分布式不稳定 | 统一 2.8 或 Isaac sidecar |
| 无上限 `torch>=2.8` | 依赖静默破坏 | 精确 lock + 版本兼容矩阵 |
| MoE expert collapse | 训练退化 | load/entropy/dead expert 监控 |
| 相机域差异 | sim-to-real 失败 | 后续对齐真实相机并随机化 |
| 用仿真吸附作弊 | 无法迁移 | 禁止自动 attach |

## 17. 面向其他 VLA 的扩展方式

第一阶段只稳定环境侧 `BerkeleyVLAContract`：

```text
images + language + 10D state
             |
             v
       model-specific adapter
             |
             v
       10D absolute q_target
```

未来接入 OpenPI、GR00T 或其他模型时：

- 复用 Isaac task；
- 复用 LeRobot dataset；
- 复用 10 维 joint order；
- 复用 success predicate；
- 复用 action safety layer；
- 新增各自的 model-specific transform/adapter。

不要求所有 VLA 共享 LingBot 的 55 维 representation，也不提前创建一个包含所有模型特殊参数的万能 YAML。

只有在第二个新 VLA 接入后出现真实重复代码，才提取公共 adapter helper。

## 18. 多轮设计反思记录

### 反思一：单个 VLA 是否应控制整个 humanoid

否。VLA 推理频率、错误模式和训练数据都不适合承担站立和平衡的硬实时闭环。最终设计保留 locomotion policy、低层 servo 和 supervisor，并把 VLA 限定在语义任务和上肢/移动命令层。

### 反思二：固定手爪是否阻止 LingBot-v2 对接

不阻止。LingBot 的 canonical action 支持部分 embodiment，Berkeley 只激活 10 维 arm action。真正限制的是任务物理可实现性，因此取消普通 pick-and-place，改用 Reach、Push、Hook/Carry 和 Bimanual Pinch。

### 反思三：固定手爪是否已经具备接触训练条件

没有。进一步检查 URDF 后发现 hand link 缺少 collision。只讨论“没有关节”会遗漏这个更直接的问题。因此把 hand collision 提升为 M0 前置条件。

### 反思四：是否直接复用 RLinf 现有 LingBot adapter

不应。v1/v2 在 Qwen backbone、action expert、canonical action、normalization、MoE 和数据格式上均不同。为了少改代码而堆叠分支，最终会让两条路径都难以验证。独立 v2 package 是更小的风险面。

### 反思五：是否使用一个统一 Python/PyTorch 环境

先验证，但不能假设。LingBot 官方固定 PyTorch 2.8，而当前 Berkeley Isaac 容器验证的是 2.7。RLinf collective 不应混合不同 PyTorch minor。由此形成“统一 2.8 优先、Isaac sidecar 兜底”的决策门。

### 反思六：是否把依赖声明直接放宽为 `torch>=2.8`

不应。LingBot 安装脚本会精确断言 2.8.0，且 FlashAttention、Triton 和 torchvision 都与 PyTorch ABI 相关。设计把 2.8.0 定为首个锁定基线，把更高版本放入兼容矩阵，而不是承诺未经验证的范围。

### 反思七：是否应先开发通用 VLA 抽象

不应。第一阶段只有 LingBot-v2 一个新增模型。先稳定 Berkeley env contract；第二个模型接入后再依据真实重复提取公共代码。这符合 YAGNI，也避免把 LingBot 的 55D 设计错误地强加给其他 VLA。

### 反思八：RL success 是否可能被 shaped reward 污染

会。RLinf 当前 Isaac base 以正奖励推断 success，不适用于持续正的距离奖励。设计要求任务输出独立 boolean success，并在 Berkeley wrapper 中单独记录。

### 反思九：action chunk 是否可能造成长时间开环

会。50 步 chunk 在 20 Hz 下是 2.5 秒。设计保留模型 chunk 结构，但只执行前 5 步再规划，并分别命名 model chunk 与 execution horizon。

### 反思十：MVP 是否仍然过大

若一次实现四个任务、SFT、RLinf 和 GRPO，故障定位会很困难。因此实施顺序缩减为 Reach 单任务贯通契约，再做 Push，最后才做有复杂接触的 Hook/Carry 和 Bimanual Pinch。

### 反思十一：是否应该在 Berkeley 环境尚未闭环时同时开发 RLinf

不应该。否则环境、数据、模型和 RL adapter 四个变量同时变化，无法判断失败来自哪里。最终方案把 Berkeley + LingBot-v2 原生 4 卡 SFT 和闭环作为阶段 1，把 RLinf inference parity 和 GRPO作为阶段 2。阶段 2 只能消费阶段 1 固化的契约和 checkpoint。

### 反思十二：官方 4 卡示例是否证明 4 × 4090 可训练

不能。官方示例使用每卡约 49 GB 的 A6000，4090 只有 24 GB。设计不能承诺完整 native-depth + future-video 配置直接运行。阶段 1 首先训练 action expert，启用 FSDP2 full shard 和 gradient checkpoint，关闭辅助 teacher，并用 20/100 step smoke 以实测显存决定是否继续。

### 反思十三：Scripted expert 数据是否等同于真实机器人能力

不等同。它是验证目标具身 action/observation 契约的高质量仿真监督，不是 sim-to-real 已解决的证据。
专家 success 只证明任务、碰撞和控制器有可达解；VLA 必须通过 held-out 随机化和闭环评估，真实部署前还要
加入真实相机、时延、标定和少量遥操作数据。32 episode 只能作为 overfit gate，不能通过重复采样同一种
DLS 轨迹替代正式数据多样性。

### 反思十四：20-step smoke 是否足以证明 checkpoint 和续训可靠

不足。20-step 只覆盖 FSDP/optimizer 的稳态显存；DCP 保存、HF 汇出、dataloader state、
optimizer state 和 scheduler state 只有经过独立进程重启才能验证。本设计因此保留 100-step
checkpoint，并要求新进程明确加载 step 100、从 progress 100 开始连续执行 101–105。日志和
memory report 在 resume 前自动留档，避免上游 `tee log.txt` 覆盖原始证据。

### 反思十五：训练数据里留几条 episode 是否等于 held-out

不等于。step 105 已经读取完整的 32-episode dataset，事后从同一目录挑 episode 只能测记忆，不能测
未见随机化。设计因此新增独立 seed namespace 和独立 LeRobot root；open-loop report 必须写明
`dataset_role`，并排除 episode 尾部 padding。

### 反思十六：只固定 torch seed 是否足以形成 RLinf golden parity

不足。LingBot flow sampler 的初始 action noise 是显式 `torch.randn`，调用顺序、batch size 或其他
CUDA 随机操作都会改变结果。golden batch 直接保存实际 55D noise，并通过原生 `sample_actions(noise=...)`
执行。阶段 2 比较 tokenizer、图像、state、mask、normalized chunk 和 10D unapply 时必须输入同一 noise。

### 反思十七：Reach 与 Push 是否应在同一个 Isaac App 中顺序采集

当前 Isaac Sim 5.1 实测不应。Reach 正常完成后创建 Push 场景出现高 CPU 占用、无 episode 输出的卡死，
而新的独立 Push 进程立即稳定完成 16/16。采集器因此以进程作为 task scene 生命周期边界；`both` 只是
顺序启动两个真实子进程，不在一个 App 中热切换场景。

### 反思十八：只限制 DLS 单步 `max_delta` 是否足以保证示教平滑

不足。formal smoke 中 Push 的物理 state jerk 合格，但 DLS 每帧从实际关节状态重算绝对目标，控制响应会
使 action target 来回修正，实测 action jerk 最高达到 `1557 rad/s³`。采集器因此新增三阶在线轨迹器，
显式限制 target velocity、acceleration 和 jerk；这不是离线美化数据，限速后的 target 真实送入 Isaac
控制器并重新执行任务。

### 反思十九：轨迹器的安全目标边界是否也应作为硬停止边界

不应。最初把 inset 后的关节范围同时用于 DLS 目标和轨迹硬裁剪，导致轨迹在安全边界急停；扩大 inset
仍不能解决根因。最终 DLS 目标保留距软限位 `0.05 rad` 的制动区，轨迹器只以机器人真实软限位作为硬
边界。最终包络为 `0.7 rad/s`、`5 rad/s²`、`50 rad/s³`，理论最大制动距离
`v²/(2a)=0.049 rad`，与安全区匹配。已知最坏 Push seeds 的 12 条复验和最终 128 条全量验证均通过。

### 反思二十：正式 held-out 是否只需换随机种子

不够。独立 seed 只能防止逐 episode 泄漏，不能测分布外泛化。正式训练 profile 使用初始关节
`±0.03 rad`，held-out 使用 `±0.05 rad`；Reach 目标从
`x[-0.08,0.01], |y|[0.22,0.28], z[0.45,0.53]` 扩到
`x[-0.10,0.03], |y|[0.20,0.30], z[0.43,0.55]`；Push 物体从
`x[-0.10,-0.04], |y|[0.235,0.265]` 扩到
`x[-0.11,-0.03], |y|[0.225,0.275]`。两者同时使用独立 role、root 和 seed namespace。

### 反思二十一：500 optimizer steps 是否等于完整遍历正式数据

不等于。正式 LeRobot 数据有 5032 frames，global batch 为 4，因此一个完整 epoch 是 1258 steps；
500 steps 消费约 2000 个随机 frame 起点，即约 39.7% epoch。不过每个起点监督一个重叠的
50-step action chunk，按 128 episodes 计算平均约 15.6 个起点/episode，所以本轮仍能覆盖两类任务
和绝大多数 episode。第一档严格保留用户确认的 500 steps，不把它误写成 one epoch。若 Task 12
失败，扩数据和步数时还应同时报告 `steps / steps_per_epoch`，避免只比较绝对 step 数。

### 反思二十二：产物存在是否足以证明 manifest 可复现

不够。实际生成 manifest 时发现 PyTorch 2.8 的 `torch.__version__` 是 `TorchVersion` 对象；
它虽然表现得像字符串，但 PyYAML `safe_dump` 会拒绝。入口现将 Python、PyTorch 和 CUDA 版本显式
转换为普通 YAML scalar，并增加回归测试。另一个过期测试仍断言“只注册 Reach”，但 Task 11 已有
真实 Push；测试边界已更新为 Reach + Push 必须注册，Hook/Pinch 仍不得注册。两处都由真实最终验证
暴露，没有通过手工写 manifest 或跳过失败测试绕过。

## 19. Task 11 正式数据与训练执行记录

### 19.1 正式数据规模

按已确认的第一档正式方案执行：

| 数据 | Reach | Push | profile | seed base | 用途 |
|---|---:|---:|---|---:|---|
| train | 64 | 64 | `formal` | 40000 | SFT 与 norm stats |
| held-out | 16 | 16 | `heldout` | 50000 | 只做 open-loop/后续闭环验收 |

最终采用的原始训练集为 `outputs/vla/datasets/raw_formal_v3`。`v1` 和 `v2` 分别记录未加入完整
jerk limiter、以及把安全目标边界误作硬停止边界的失败实验，只用于审计，不得导出训练。

### 19.2 数据质量和防泄漏证据

- `raw_formal_v3`：128/128 通过逐 episode validator，64 Reach + 64 Push；
- `raw_formal_heldout_v1`：32/32 通过，16 Reach + 16 Push；
- train raw manifest：
  `51627a0769ea6b2551a6c84a36a0674966444dde1d6188dea4b9cef24375cfcd`；
- held-out raw manifest：
  `9a504d84f0bf1bafb16b20b3a28691f4bcee669a4271d86f1a20171969a628af`；
- 两个 manifest 的 `episode_sources` 交集为空；
- validator 重算 3 帧连续物理成功，并检查 state/action 导数、真实软限位和三路相机方差；
- 不通过的尝试不落盘，没有从失败轨迹截取成功片段，也没有离线修改 action/state。

全量报告中的最坏值如下。这里的 state 导数来自仿真真实关节状态，action 导数来自写入数据集的
目标关节位置；数值均由 validator 逐相邻帧重算，而非采集器自行声明：

| 数据 | frames/episode | total frames | max state vel | max state acc | max state jerk | max action vel | max action acc | max action jerk | min camera variance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 3–126 | 5032 | 0.5008 | 6.5288 | 148.8118 | 0.5600 | 10.2400 | 198.3999 | 19.5603 |
| held-out | 3–105 | 1384 | 0.5273 | 6.6982 | 121.2495 | 0.5600 | 11.5365 | 211.8607 | 24.4465 |

速度、加速度和 jerk 的单位依次为 `rad/s`、`rad/s²`、`rad/s³`；相机方差为解码后 RGB 像素方差。
轨迹器的配置包络约束的是在线目标内部状态，不等价于离散 action 或带执行器动态的 state 的有限差分
必须逐项等于同一数值，因此正式验收使用 validator 中单独定义并在 Task 10 校准过的导数门槛。

### 19.3 LeRobot 与 normalization

官方 LeRobot v3 writer 的输出为：

- train：`outputs/vla/datasets/lerobot_v3_formal_v3`，128 episodes、5032 frames；
- held-out：`outputs/vla/datasets/lerobot_v3_formal_heldout_v1`，32 episodes、1384 frames；
- 三路相机均为 AV1、224×224、20 Hz；
- 正式 norm stats：
  `assets/norm_stats/berkeley_humanoid_lite_formal_v3.json`；
- norm stats SHA-256：
  `a8a46d0ba6b0afe6acc6180f79451602b0d5048d52db6f756ca8a18f39dec8df`；
- stats 只读取 128 条 train raw，使用 50-step relative-action chunk，共 251600 个 action 样本；
- mean/std normalize-unapply round trip 最大绝对误差为 0。

held-out 没有参与 normalization、训练数据 loader 或 checkpoint 选择。

### 19.4 正式 SFT 配置

正式输出目录为 `outputs/vla/lingbot_v2/formal_500step_01`，配置为：

- 4 × RTX 4090 24 GB；
- Python 3.12.13（满足 Python ≥ 3.11）；
- PyTorch 2.8.0+cu128；
- FSDP2 full shard、meta init、gradient checkpoint；
- action-expert-only，关闭 depth/future-video teacher；
- 500 optimizer steps，仅在 step 500 保存；
- 输入只使用 `lerobot_v3_formal_v3` 和 `berkeley_humanoid_lite_formal_v3.json`。

正式训练 Step 67 稳态采样时，四个 rank 的进程显存均为 `18338 MiB`，`nvidia-smi` 每卡总占用
`18348–18349 MiB`，剩余 `5733–5734 MiB`，四卡利用率均为 100%。这与 Task 10 的 memory report
一致，说明扩大 dataset episode 数不会增加模型/optimizer 的常驻显存。

训练于 500/500 正常退出，墙钟训练时间约 1 小时 51 分，HF 聚合完成后总作业约 1 小时 55 分。
最终 `memory_report.json` 状态为 `passed`，4 个 rank 最大 peak reserved 都是
`18,356,371,456 bytes`（17.094 GiB），低于 21.5 GiB gate 约 4.406 GiB；optimizer 的 875 个
parameter state 全部对应 trainable parameter，冻结参数 state 为 0。

TensorBoard 有且仅有 500 个真实 optimizer step，loss 均为有限值：

| 统计窗口 | 首窗口中位数 | 末窗口中位数 | 末/首 |
|---|---:|---:|---:|
| 20 steps | 0.703003 | 0.250610 | 0.3565 |
| 50 steps | 0.536377 | 0.253418 | 0.4725 |
| 100 steps | 0.465576 | 0.281372 | 0.6044 |

step 500 checkpoint 约 49 GiB，包含 64 个 model DCP shard + 非空 metadata、64 个 optimizer DCP
shard + 非空 metadata，以及 3 个 HF safetensors；HF 权重合计约 12.47 GB。上游退出摘要中的
`eval_failed: 2` 不代表本次独立评估失败：该计数器把 `hf_success && !eval_submitted &&
!eval_skipped` 计为 failed，而本作业没有配置训练内 eval；两次 HF 聚合均为 success，正式
held-out 由独立命令执行。

### 19.5 正式 held-out open-loop

原生 LingBot deploy wrapper 加载 step 500 HF checkpoint，以固定 noise 对 32/32 held-out episodes
执行 10-step flow denoise。padding 尾部明确排除：

| 数据 | 有效 action 标量 | MAE | MSE | RMSE | max abs error |
|---|---:|---:|---:|---:|---:|
| overall | 13,840 | 0.087566 | 0.015252 | 0.123500 | 0.632703 |
| Reach | 4,490 | 0.081097 | 0.012737 | 0.112857 | 0.482036 |
| Push | 9,350 | 0.090672 | 0.016460 | 0.128298 | 0.632703 |

这组 open-loop 误差证明 checkpoint 能通过官方 feature transform、native sampler 和 unapply 生成
正确的 10D action，但不替代 Task 12 的闭环门槛。当前不能据此触发或否决第二档训练。

### 19.6 固化产物

```text
outputs/vla/lingbot_v2/formal_500step_01/checkpoints/global_step_500/
outputs/vla/lingbot_v2/formal_500step_01/memory_report.json
outputs/vla/lingbot_v2/formal_500step_01/heldout_open_loop_metrics.json
outputs/vla/lingbot_v2/formal_500step_01/golden_batch.pt
outputs/vla/lingbot_v2/formal_500step_01/run_manifest.yaml
```

`golden_batch.pt` 已回读确认固定 `(50,55)` noise、sampled normalized `(50,55)` chunk、unapply 后
`(50,10)` action、三路 224×224 RGB 均存在且有限。文件 SHA-256 为
`8d112a1089e98c39452961390fff9da20d69347ed7f23d30f434a55adeba5a60`。manifest 中的主要 tree
hash 为：

- HF checkpoint：`c1bb46e558c9404f426b6f69847fdd7667e089643cb542443f8ffae00f2d7279`；
- held-out LeRobot dataset：`dd4dec60ec122378f7ca0a41d9ed0fb71832cb807ad8cad5ed5b075178f585f7`；
- LingBot source：`e2ae2867dea8205c65b9c35d320b9dd22c1a6f68c2b7cabc39c12440ff3ee3c4`。

这里的 tree hash 会把相对文件名和分隔符一起纳入哈希；因此 norm stats 的 manifest tree hash 与
19.3 中仅针对文件 bytes 的 SHA-256 不应相等，两者不是产物漂移。

如果 Task 12 闭环门槛不通过，下一档才扩到 128 Reach + 128 Push 和 1000 optimizer steps；不得在
看到 held-out 结果后把 held-out 合并进训练集。

## 20. Task 12 原生 LingBot + Isaac 闭环执行记录

### 20.1 执行边界与真实运行架构

Task 12 使用 Task 11 的真实 step 500 HF checkpoint、Berkeley robot config 和正式 norm stats：

```text
outputs/vla/lingbot_v2/formal_500step_01/checkpoints/global_step_500/hf_ckpt
configs/robot_configs/berkeley_humanoid_lite.yaml
assets/norm_stats/berkeley_humanoid_lite_formal_v3.json
```

Isaac Sim 5.1 的已验证容器使用 PyTorch 2.7，而 LingBot-v2 原生环境使用 PyTorch 2.8。没有为了把
两者强行放进一个进程而升级 Isaac 或降级 LingBot，也没有使用 mock policy。实际闭环由两个真实
进程组成：

```text
Isaac container / physical GPU 0 / PyTorch 2.7
  RGB × 3 + 10D state
        -> localhost WebSocket + numpy msgpack
LingBot native process / physical GPU 3 / PyTorch 2.8
  upstream FeatureTransform + deploy wrapper + step 500 checkpoint
        -> (50, 10) un-applied action chunk
Isaac safety filter
  finite check -> joint-limit brake zone -> 0.08 rad max-delta
        -> execute first 5 actions -> replan
```

容器采用 host network，sidecar 只绑定本机端口。协议传输的是实际 RGB、state、instruction 和动作
数组；服务端启动后回报 checkpoint、chunk size 和 action dimension，客户端据此拒绝错误模型。
这一隔离也可以直接复用于阶段 2，避免把 simulator 和模型 worker 的 PyTorch ABI 绑死。

模型固定输出 50 步，客户端每次只执行前 5 步。环境控制频率为 20 Hz，因此一次 replanning horizon
为 250 ms。每个请求使用 `capture_seed * 1000 + replan_index` 固定 LingBot flow sampler 的
PyTorch、CUDA 和 NumPy RNG；服务端不会接受客户端伪造的 action。

### 20.2 协议、确定性与安全检查

闭环入口为 `scripts/vla/eval_lingbot_v2.py`，增加了 `serve`、`closed-loop` 和
`closed-loop-report` 三个子命令。正式执行前用真实 Reach episode 完成了三轮受控 smoke：

1. 第一轮暴露 upstream deploy reset 使用相对 robot config 路径。根因不是 checkpoint，而是
   sidecar 加载结束后恢复了工作目录；修复为服务端生命周期内保持 LingBot runtime cwd，并增加
   回归测试。
2. 第二轮发现 numpy msgpack 解出的数组是只读 view，会让 `torch.from_numpy` 进入未定义写入行为。
   客户端共同解码边界对所有 ndarray 执行 `.copy()`；upstream WebSocket server 使用自己的
   decoder，因此原生 policy wrapper 还会在唯一入口复制只读数组。两处均有回归测试，图像和
   action consumer 不再各自打补丁。
3. 初始 `0.001 rad` joint-limit margin 在同一 Reach seed 的第 42 步发生 actuator overshoot。
   依据 11.3 已验证的 `0.05 rad` 制动区重跑同一 seed 后不再触发安全终止，并能运行至正常 timeout。
   正式评测因此固定 `joint_limit_margin_rad=0.05`，不是根据正式 held-out 结果调参。

每个 `(50, 10)` chunk 在执行前必须：

- shape 精确匹配且所有值有限；
- 只取前 5 步，不允许 action horizon 越界；
- 按实际关节上下限减去 `0.05 rad` margin 做 clip；
- 相对当前 command 做逐步 `0.08 rad` max-delta clip；
- 分别累计 joint-limit、max-delta、总 clipped value 和 non-finite chunk。

正式 32 个 episode 的 `non_finite_chunks` 都为 0。Reach 的 21,620 个已执行 action value 中有
2,234 个发生至少一种 clip（10.33%）；Push 的 32,000 个 value 中有 3,329 个发生 clip
（10.40%）。joint-limit 与 max-delta 计数可能在同一个 value 上重叠，因此不能相加作为总 clip。

flow sampler 请求已确定化，但 Isaac 的 GPU physics/rendering 仍不是 bitwise deterministic；同一
seed 的受控重跑最终距离出现约 0.2 mm 量级差异。结论是 seed 可以复现实验分布与请求序列，但不应
把浮点末位相等作为闭环验收条件。

### 20.3 正式 held-out 结果

正式评测只使用预先固化的 `heldout` profile，没有把 held-out episode 加入训练，也没有重试、挑选
或删除失败 episode：

| Task | capture seed | episodes | success | gate | 结果 |
|---|---|---:|---:|---:|---|
| Reach | 50000–50015 | 16 | 6/16 = 37.5% | ≥80% | 未通过 |
| Push | 1050000–1050015 | 16 | 0/16 = 0% | ≥60% | 未通过 |

Reach 结果为 6 success、10 timeout、0 environment failure；左手 4/10，右手 2/6。初始距离中位数
为 0.09727 m，最终距离中位数 0.05685 m，best distance 中位数 0.04531 m，progress 中位数
0.02100 m。2,162 个环境步对应 435 次真实模型推理。

Push 结果为 0 success、16 timeout、0 environment failure。初始距离中位数为 0.11450 m，最终和
best distance 中位数均为 0.09297 m，progress 中位数 0.01861 m。物体 contact force 峰值的
episode 中位数只有 0.309 N，说明模型有时能接近或轻触，但没有完成规定距离的持续推动。3,200 个
环境步对应 640 次真实模型推理。

单次 LingBot 推理约 1.16 s，远慢于 250 ms execution horizon：

| Task | inference median / p95 | round-trip median / p95 | env step median / p95 |
|---|---:|---:|---:|
| Reach | 1166.89 / 1200.55 ms | 1169.22 / 1202.62 ms | 39.65 / 58.03 ms |
| Push | 1162.96 / 1197.73 ms | 1165.14 / 1200.00 ms | 45.37 / 62.40 ms |

当前实现是同步 replanning，所以动作的 simulation age 中位数为 100 ms、最大 200 ms；推理期间
仿真暂停，不会向机器人持续发送一秒前的动作。该方式适合阶段 1 可重复基线，但真实机器人或异步
RL rollout 需要另行设计 action queue、deadline 和 stale-action rejection，不能直接把 1.16 s
同步暂停语义搬到硬件。

### 20.4 产物与失败样本

统一门槛报告：

```text
outputs/vla/lingbot_v2/formal_500step_01/task12/closed_loop_metrics.json
```

分任务报告：

```text
outputs/vla/lingbot_v2/formal_500step_01/task12/reach_closed_loop_metrics.json
outputs/vla/lingbot_v2/formal_500step_01/task12/push_closed_loop_metrics.json
```

所有失败 episode 均保存三相机合成 MP4，共 26 个、28,179,318 bytes：

```text
outputs/vla/lingbot_v2/formal_500step_01/task12/failure_videos/reach/
outputs/vla/lingbot_v2/formal_500step_01/task12/failure_videos/push/
```

总报告状态为 `failed`，明确列出 `failed_tasks: [reach, push]`，并保存 checkpoint、子报告、
clip、latency 和相对 failure-video 路径。失败是模型闭环能力未达到门槛，不是加载失败、NaN、
协议错误、关节安全终止或缺少产物。

### 20.5 多轮反思与下一步判定

**反思一：open-loop MAE 是否足以预测闭环。** 不足。Task 11 的 overall MAE 为 0.08757，但 Reach
只有 37.5%，Push 为 0%。chunk 内的小偏差会在状态分布漂移后累积，尤其 Push 需要接触建立和持续
作用，不能用 teacher-forced action error 代替闭环成功率。

**反思二：失败是否主要来自 joint clip。** 不能把 10% clip 简单视为唯一根因。采用 0.05 rad
制动区后没有 environment failure，且 Reach 仍有 6 次成功；Push 多数 episode 的接触峰值很低。
下一档应同时检查数据覆盖、目标可见性、语言/手侧平衡和 action trajectory，而不是放宽安全限制来
追求成功率。

**反思三：是否应立刻进入 RLinf。** 不应。设计的阶段 2 gate 要求阶段 1 原生闭环 baseline
通过；现在两个 task 均未过门槛。此时开发 RLinf adapter 会把模型能力问题与框架集成问题混合，
无法归因。

**反思四：是否重复使用 held-out 训练。** 不应。下一档仍保留本次 32 个 held-out episode 和固定
seed 作为验收集，新增训练样本必须来自独立 seed namespace。否则成功率提升可能只是数据泄漏。

**最终判定：** 按 19.6 预先约定，下一步回到数据/SFT，扩展到 128 Reach + 128 Push，并训练
1000 optimizer steps；随后必须原样重跑本节 16 + 16 held-out gate。Task 13 及之后的 RLinf
改动继续阻塞，直至 Reach ≥80% 且 Push ≥60%。

## 21. Task 12 第二档数据、1000-step SFT 与闭环复验

### 21.1 第二档数据来源与防泄漏边界

第二档严格执行 20.5 预先确定的扩量方案，没有根据 held-out 结果挑选训练 seed，也没有把任何
held-out episode 合并进训练集：

| 来源 | Reach | Push | profile | seed base | raw manifest SHA-256 |
|---|---:|---:|---|---:|---|
| 第一档 `raw_formal_v3` | 64 | 64 | `formal` | 40000 | `51627a0769ea6b2551a6c84a36a0674966444dde1d6188dea4b9cef24375cfcd` |
| 新采集 `raw_formal_tier2_additional` | 64 | 64 | `formal` | 60000 | `3f9cb565bc5c78d4c15977049ce0fb9c739cc730992b3d8b2b73ed97fd149933` |
| 合并后 `raw_formal_tier2` | 128 | 128 | `formal` | 两个独立 namespace | 由 `merge_sources.json` 固化 |

新增的 128 条轨迹全部由 Isaac Sim/PhysX 中的真实 scripted expert 在线执行并成功终止，不是复制、
插值、离线改 action 或 mock 生成。合并后 validator 对 256/256 条 episode 逐条重算成功条件、
state/action 导数、软限位和三路相机方差，全部通过。Reach 新采集期间少量 timeout 只增加 attempt
seed，不写入数据集；Push 同样只保留真实成功轨迹。

正式导出为 `outputs/vla/datasets/lerobot_v3_formal_tier2`：

- 256 episodes、10,080 frames，128 Reach + 128 Push；
- 三路 224×224、20 Hz、AV1 RGB；
- raw 约 765 MiB，LeRobot v3 约 32 MiB；
- train 的 256 个 `episode_source_id` 与原 16 + 16 held-out 的交集为 0；
- `assets/norm_stats/berkeley_humanoid_lite_formal_tier2.json` 只读取这 256 条 train，
  对 50-step relative-action chunk 统计 504,000 个 action 标量样本；
- normalize/unapply mean/std round trip 最大绝对误差为 0。

`outputs/vla/datasets/raw_formal_tier2/merge_sources.json` 同时固化两份输入 manifest、任务计数和
`held_out_included: false`，避免“目录看起来正确”代替可审计的数据来源。

### 21.2 四卡 1000-step 真实训练

第二档从 `/data/kk/models/lingbot-vla-v2-6b` 重新初始化，不从第一档 optimizer state 续训。输出为
`outputs/vla/lingbot_v2/formal_tier2_1000step_01`，配置保持：

- 4 × RTX 4090、FSDP2 full shard、BF16、gradient checkpoint；
- Python 3.12.13、PyTorch 2.8.0+cu128；
- global batch 4，冻结 Qwen，只训练 action expert/heads；
- 1000/1000 optimizer steps，step 1000 保存 DCP、optimizer 和 HF checkpoint。

LeRobot 数据共有 10,080 frames，所以一轮约为 2,520 optimizer steps；本次 1000 steps 仍是
`1000 / 2520 = 39.68%` epoch。它与第一档 `500 / 1258 = 39.75%` 几乎相同：数据和 step 同时
翻倍后，每条 episode 的平均采样密度基本没有增加。这是解释结果时必须保留的实验边界。

四个 rank 的 `max_peak_reserved_bytes` 都是 `18,356,371,456`（17.094 GiB），低于 21.5 GiB
gate 约 4.406 GiB；875 个 optimizer parameter state 全部属于可训练参数，冻结参数 state 为 0。
1000 个 TensorBoard loss 全部有限：

| 统计窗口 | 首窗口中位数 | 末窗口中位数 | 末/首 |
|---|---:|---:|---:|
| 20 steps | 0.747070 | 0.224487 | 0.3005 |
| 50 steps | 0.551025 | 0.249146 | 0.4521 |
| 100 steps | 0.498657 | 0.237122 | 0.4755 |
| 200 steps | 0.454956 | 0.230652 | 0.5070 |

全程最小 loss 为 0.082581，step 1000 单点为 0.629395；因此判断收敛趋势使用窗口统计，不用最后
一个高方差 batch。作业约 3 小时 44 分完成，checkpoint 约 49 GiB；HF checkpoint 的 3 个
safetensors 分别为 4,990,513,880、4,992,913,224 和 2,469,595,270 bytes。两次异步 HF 聚合均
成功，`hf_failed=0`；与第一档相同，未配置 train-time eval 时上游 `eval_failed=2` 不是权重导出
失败。

### 21.3 同一正式 held-out 的 open-loop 结果

最初误用了历史 `lerobot_v3_heldout`，该结果已明确改名为
`heldout_legacy_open_loop_metrics.json`，不得与第一档正式 baseline 比较。随后重新使用完全相同的
`lerobot_v3_formal_heldout_v1`、固定 noise seed `20260726`、50-step horizon，并排除 padding：

| 数据 | 第一档 step 500 MAE | 第二档 step 1000 MAE | 变化 |
|---|---:|---:|---:|
| overall（13,840 values） | 0.087566 | 0.095290 | +8.82% |
| Reach（4,490 values） | 0.081097 | 0.093666 | +15.50% |
| Push（9,350 values） | 0.090672 | 0.096069 | +5.95% |

第二档 open-loop 没有改善。该比较是真正相同的 episode、padding mask 和 sampler noise，因此可用于
判断监督误差；但它仍不能替代闭环门槛。

### 21.4 原生 LingBot + Isaac 闭环复验

step 1000 HF checkpoint 通过与 20.1 相同的 native sidecar 架构加载：Isaac 使用物理 GPU 0，
LingBot 使用物理 GPU 3；模型输出 `(50,10)`，每次执行前 5 步，20 Hz、`0.08 rad` max delta、
`0.05 rad` joint-limit margin。正式结果为：

| Task | capture seed | success | gate | 结果 |
|---|---|---:|---:|---|
| Reach | 50000–50015 | 4/16 = 25.0% | ≥80% | 未通过 |
| Push | 1050000–1050015 | 3/16 = 18.75% | ≥60% | 未通过 |

两项均为真实策略闭环，没有 environment failure、协议错误或 non-finite chunk。Reach 执行 2,463
步、494 次模型推理；24,630 个 action value 中 3,411 个被至少一种安全规则裁剪（13.85%），其中
joint-limit 1,464、max-delta 1,950。Push 执行 2,822 步、565 次模型推理；28,220 个 action value
中 3,753 个被裁剪（13.30%），其中 joint-limit 200、max-delta 3,553。两个规则可能命中同一 value，
所以子计数不能相加当作总 clip。

Push 的三个成功 seed 为 `1050005`、`1050008`、`1050015`，分别用 45、52、125 steps；这证明模型
偶尔能建立有效接触，但成功率仍不足以作为稳定策略。失败 episode 全部保存视频，共 25 个、
29,390,853 bytes。推理延迟仍约 1.15 s：

| Task | inference median / p95 | round-trip median / p95 | env step median / p95 |
|---|---:|---:|---:|
| Reach | 1155.57 / 1190.30 ms | 1157.79 / 1192.52 ms | 82.13 / 104.99 ms |
| Push | 1154.05 / 1192.54 ms | 1156.42 / 1194.85 ms | 104.65 / 127.43 ms |

统一报告为
`outputs/vla/lingbot_v2/formal_tier2_1000step_01/task12/closed_loop_metrics.json`，状态明确为
`failed`、`failed_tasks: [reach, push]`。`run_manifest.yaml` 固化的主要 tree hash 为：

- HF checkpoint：`c1ef14321f15df0b26c9c2f0f1c85d0a3f1922e8c091fadd6dc91b83b91aabd1`；
- LeRobot train dataset：`92f6ef107383971c3d911510cfad8cde3d1bc08ac0a26018e3c2d36d96ddac1a`；
- norm stats：`20267604674ba92b2f14522726de93900e0e2bc26a0b5357961400503075c0c5`；
- LingBot source：`e2ae2867dea8205c65b9c35d320b9dd22c1a6f68c2b7cabc39c12440ff3ee3c4`。

### 21.5 可复现性审计

审计两档闭环报告时发现，第一档与第二档虽然记录相同 capture seed，但 target hand 和初始距离并非
逐 seed 一致。进一步检查确认：

1. 第一档报告生成时间早于当前 evaluator 的最后修改时间，不能把旧报告当作当前代码下的逐 seed
   配对实验；
2. 当前 Isaac Lab `ManagerBasedEnv.reset(seed)` 的源码会先调用 `configure_seed`，再执行 reset
   events 和 command reset；
3. 用当前 evaluator 和同一 step 1000 checkpoint 对 seed 50000 启动两个独立 Isaac 进程复现，
   两次均为 left hand，初始距离分别 0.065759 m 和 0.065703 m；正式第二档为 0.065694 m。

因此第二档 4/16 与 3/16 的**绝对 gate 失败有效且可复现**，但不能把它与旧第一档 6/16 与 0/16
做严格逐 seed 因果比较。open-loop 使用完全相同固化数据和 noise，不受这个问题影响。诊断产物保留为：

```text
outputs/vla/lingbot_v2/formal_tier2_1000step_01/task12/repro_reach_a.json
outputs/vla/lingbot_v2/formal_tier2_1000step_01/task12/repro_reach_b.json
```

### 21.6 第二档多轮反思与后续判定

**反思一：扩数据和 steps 是否等于增加训练强度。** 不等于。两档都只训练约 0.397 epoch，第二档
只是让更多 episode 各得到近似相同的平均采样次数。下一轮若继续 SFT，应先比较至少 1 epoch 的固定
数据训练，而不是机械地把数据和 steps 再同比翻倍。

**反思二：loss 下降是否证明泛化改善。** 不证明。训练 loss 的窗口中位数明显下降，但相同正式
held-out 的 overall/Reach/Push MAE 全部变差，闭环也没有过门槛。当前主要问题更像监督覆盖、
condition/action 表示或状态分布漂移，而不是“四卡显存不足”或“优化器没有运行”。

**反思三：Push 从 0 次到 3 次成功是否足以进入 RL。** 不足，而且旧/新闭环不是严格配对场景。
即使只看第二档绝对结果，18.75% 也远低于 60%。同时 12.59% 的 Push action value 被 max-delta
裁剪，说明模型 action 分布与执行包络仍有明显错配；不能通过放宽机器人安全边界掩盖问题。

**反思四：是否应继续盲目扩成第三档。** 不应。下一最小实验应把变量拆开：固定当前 256 条数据，
训练到至少 1 epoch；同时报告 train/held-out 的 per-task error、action delta 分布和 safety clip
预测率。若 Reach/Push 仍无改善，再增加失败邻域数据或修改条件/action 表示。一次只改变一个变量，
才能区分数据覆盖、训练不足和表示错配。

**反思五：现在是否开始 Task 13。** 仍不开始。Task 13 artifact gate 要求阶段 1 的真实闭环门槛
通过；当前两个 task 都失败。直接接 RLinf 会把 SFT baseline 缺陷、异步 rollout 和 flow log-prob
实现混合在一起，失去归因能力。

**最终判定：** 第二档训练、open-loop 和 Task 12 闭环复验已完整执行，但阶段 1 gate 仍失败。
RLinf Task 13–18 保持阻塞。推荐下一步是“固定 256 条数据、训练到至少 2520 steps”的单变量实验，
而不是继续扩数据；开始前应由用户确认额外约 6–7 小时的四卡训练成本。

### 21.7 成功轨迹视频补录

原闭环评估器只在 episode 失败时编码 MP4，因此 21.4 的 7 个成功 episode 只有指标、没有视频。
现为 `closed-loop` 增加可选的 `--success-video-dir`：未传时保持原行为；传入时成功视频写到
`<root>/<task>/episode_<index>_seed_<seed>_success.mp4`，报告新增 `success_video` 字段，
`failure_video` 的路径和含义不变。成功与失败路径由同一个纯函数互斥选择，不会为同一 episode
同时生成两种视频。

使用同一 step 1000 checkpoint、held-out profile、16 + 16 seeds、chunk 50、execution horizon 5
和原安全参数进行完整真实复跑。复跑报告独立保存在
`outputs/vla/lingbot_v2/formal_tier2_1000step_01/task12/success_video_rerun/`，没有覆盖 21.4 的原始
gate 报告。结果仍为 Reach 4/16、Push 3/16，成功视频如下：

| Task | seed | steps | bytes |
|---|---:|---:|---:|
| Reach | 50000 | 9 | 73,890 |
| Reach | 50002 | 4 | 30,302 |
| Reach | 50005 | 4 | 36,298 |
| Reach | 50013 | 46 | 280,917 |
| Push | 1050005 | 45 | 295,095 |
| Push | 1050008 | 52 | 323,878 |
| Push | 1050015 | 125 | 774,319 |

7 个成功 MP4 共 1,814,699 bytes，位于：

```text
outputs/vla/lingbot_v2/formal_tier2_1000step_01/task12/success_videos/reach/
outputs/vla/lingbot_v2/formal_tier2_1000step_01/task12/success_videos/push/
```

复跑的 32/32 个视频均非空，并由系统 FFmpeg 真实解码首帧；成功文件均为 H.264、672×224，帧数
与对应 episode steps 一致。当前环境的 imageio 自动选择了版本不兼容的 PyAV reader，因此验收明确
使用系统 FFmpeg backend；这是验证工具兼容问题，不是 MP4 损坏。该复跑只补充可视化产物，不改变
第二档 gate 失败和 RLinf 继续阻塞的结论。

### 21.8 胸部单 RGB-D 契约的 C0–C5 执行结果

在发现两个腕部相机被手部资产遮挡、原 `camera_top` 又是不可部署的世界固定相机后，阶段 1
迁移到一台挂在 `base` 的胸部 RGB-D。最终冻结配置为：

```text
sensor:             camera_chest
logical model view: observation.images.camera_top
offset position:    (-0.08, 0.0, 0.82) m
offset quaternion:  (0.0, -0.6088, 0.0, 0.7934)
resolution:         224 × 224
data types:         rgb + distance_to_image_plane
clipping:           0.1–3.0 m
model images:       camera_top × 1
depth model input:  disabled
```

Reach/Push、formal/held-out 四组各 25 seed 的真实 Isaac inspection 为 100/100 通过，冻结相机
校准哈希为
`1142fec0655a4444d421081b1b5a1feaa39bb77740e7d05ce35620232bd70cab`。运行时源码、配置和
脚本中已没有 wrist-camera hardcoding；剩余字符串只存在于“必须拒绝旧三相机数据”和“scene
不得存在 wrist camera”的负向测试。

数据链路保存单路 RGB 和同步 `uint16_png_mm` Depth sidecar，LeRobot v3 只暴露一个
`observation.images.camera_top` video feature：

| 数据 | Reach | Push | Episodes | Frames |
|---|---:|---:|---:|---:|
| Pilot | 16 | 16 | 32 | 1,461 |
| Formal train | 128 | 128 | 256 | 10,165 |
| Held-out | 16 | 16 | 32 | 1,299 |

三份数据均由真实 Isaac/PhysX scripted expert 生成并经过物理成功、状态/动作导数、RGB/Depth
同步和官方 LeRobot reader 校验。Formal 与 held-out source-id 交集为 0；norm stats 只读取
formal train。

正式单相机训练从 `/data/kk/models/lingbot-vla-v2-6b` 重新初始化，使用 Python 3.12.13、
PyTorch 2.8.0+cu128、4 × RTX 4090 和 FSDP2。step 1000 闭环改善但未通过后，保持所有其它变量
不变，从 DCP model/optimizer 续训到 step 2520。最终 2520 个 loss 均有限，前/后 20-step 中位数
从 0.71777 降至 0.23486。四个 rank peak reserved 均为 17,284,726,784 bytes（约 16.10 GiB），
低于 21.5 GiB gate；HF 三分片共 12,452,772,206 bytes，DCP model/optimizer 完整。

同一 32 episode held-out 的 open-loop：

| Checkpoint | Overall MAE | Reach MAE | Push MAE |
|---|---:|---:|---:|
| step 1000 | 0.073414 | 0.090635 | 0.066293 |
| step 2520 | 0.061210 | 0.075418 | 0.055336 |

固定闭环 seed 的 Task 12：

| 模型 | Reach | Push | Gate |
|---|---:|---:|---|
| 三相机 step 1000 baseline | 4/16 = 25.0% | 3/16 = 18.75% | 失败 |
| 胸部单相机 step 1000 | 6/16 = 37.5% | 3/16 = 18.75% | 失败 |
| 胸部单相机 step 2520 | 8/16 = 50.0% | 13/16 = 81.25% | 失败 |
| 要求 | ≥80% | ≥60% | 两项同时满足 |

最终 21 个成功和 11 个失败 episode 均保存 H.264 224×224 视频并通过 FFprobe。Reach/Push
action clip ratio 分别为 9.89%/17.08%，non-finite chunk 都为 0。Reach 左手 5/10、右手 3/6，
两侧都为 50%；失败 best-distance 中位数约 6 cm，而成功阈值约 4 cm，瓶颈集中在最后约 2 cm
的终段收敛和越过最近点后的 recovery，并非明显的单侧手问题。

Depth shadow 在 Reach 423/423、Push 305/305 次推理上都会 `would_hold`，同时 stale frame 为 0；
p01 约 0.101–0.102 m，说明当前 ROI 看到了接近 near plane 的机器人自体。Depth 必须继续保持
shadow-only；主动制动前需要 robot self-mask 或重新标定的任务 ROI。

原生 sidecar inference 中位数仍约 1.14 s，远高于 250 ms execution horizon。它不阻塞当前
仿真 SFT 结论，但继续阻塞真实机器人部署。

**C5 最终决定：失败。** Push 已通过，Reach 未通过。因此没有开始 RLinf Task 13–18，也没有把
SFT baseline 缺陷带入 RL。下一最小实验应保持相机、optimizer、安全包络和闭环 seed 不变，只补充
Reach timeout 失败邻域的真实 terminal-correction/recovery 数据；Reach ≥80% 且 Push 仍 ≥60%
后才能解除 RLinf gate。详细设计、逐项计划和验证记录分别见：

```text
docs/plans/berkeley_chest_rgbd_vla_design.md
docs/plans/berkeley_chest_rgbd_vla_execution_plan.md
```

## 22. 尚待实验确认的事项

这些不是设计遗漏，而是必须用最小实验回答的兼容性问题：

1. Isaac Sim 5.1 是否能在隔离测试环境中稳定使用 PyTorch 2.8。
2. 固定手爪的真实尺寸、表面材料和摩擦系数。
3. LingBot-v2 flow sampler 中需要暴露的最小内部接口。
4. 现有 RLinf FSDP worker 对 Qwen3-VL MoE 的 wrap policy 是否需要新增分支。
5. 4 张 RTX 4090 的 PCIe 拓扑和 P2P 能力；显存容量、主机内存和 4 卡 FSDP2 已由
   100-step 实测关闭。

以上问题通过 M0/M1 smoke 逐项关闭，不需要在开始环境开发前全部猜定。

## 23. 参考资料

- LingBot-VLA v2 repository: <https://github.com/Robbyant/lingbot-vla-v2>
- LingBot-VLA v2 checkpoint: <https://huggingface.co/robbyant/lingbot-vla-v2-6b>
- LingBot-VLA v2 safetensors index: <https://huggingface.co/robbyant/lingbot-vla-v2-6b/blob/main/model.safetensors.index.json>
- Qwen3-VL 4B checkpoint: <https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct>
- LingBot-VLA v2 custom data guide: <https://github.com/Robbyant/lingbot-vla-v2/blob/main/lingbotvla/data/vla_data/README.md>
- LingBot-VLA v2 training configuration guide: <https://github.com/Robbyant/lingbot-vla-v2/blob/main/configs/vla/Training_Config.md>
- LingBot-VLA v2 training entry: <https://github.com/Robbyant/lingbot-vla-v2/blob/main/tasks/vla/train_lingbotvla.py>
- LingBot-VLA v2 FSDP implementation: <https://github.com/Robbyant/lingbot-vla-v2/blob/main/lingbotvla/distributed/torch_parallelize.py>
- PyTorch 2.8 FSDP2 documentation: <https://docs.pytorch.org/docs/2.8/distributed.fsdp.fully_shard.html>
- LingBot-VLA v2 paper: <https://arxiv.org/abs/2607.06403>
- RLinf repository: <https://github.com/RLinf/RLinf>
- RLinf LingBot-VLA example: <https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/lingbotvla.html>
- RLinf Isaac Lab example: <https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/isaaclab.html>
- Isaac Lab RLinf VLA post-training: <https://isaac-sim.github.io/IsaacLab/release/3.0.0-beta2/source/experimental-features/rlinf_vla_posttraining.html>
- Isaac Lab differential IK tutorial: <https://isaac-sim.github.io/IsaacLab/main/source/tutorials/05_controllers/run_diff_ik.html>
- Isaac Lab Mimic synthetic demonstration generation: <https://isaac-sim.github.io/IsaacLab/develop/source/overview/imitation-learning/teleop_imitation.html>
- Wampler, damped least-squares inverse kinematics: <https://doi.org/10.1109/TSMC.1986.289285>
- RLBench motion-planned demonstrations: <https://arxiv.org/abs/1909.12271>
- ManiSkill demonstration data collection: <https://maniskill.readthedocs.io/en/v3.0.0b21/user_guide/data_collection/index.html>
- RoboTwin 2.0 data generation: <https://arxiv.org/abs/2506.18088>
- Open X-Embodiment: <https://arxiv.org/abs/2310.08864>
- Octo: <https://octo-models.github.io/paper.pdf>
