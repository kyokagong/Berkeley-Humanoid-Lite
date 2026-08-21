# Berkeley Humanoid Lite：基于 Ego 数据的 π0.5 VLA 训练与部署设计

> 状态：设计已确认；human Ego annotation-first 阶段已实施，机器人 Ego/训练/部署待实施
>
> 日期：2026-08-14
>
> 适用范围：仿真优先、后续 sim-to-real；4 × RTX 4090 24GB；训练统一由 RLInf 编排
>
> 核心路线：路线 A——保持现有 WBC，π0.5 作为高层 VLA；公开人类 Ego 数据与 Isaac 机器人 Ego 数据双源使用

## 1. 结论

该方案可行，但不是“把 Ego 视频直接喂给 π0.5 就能控制机器人”。最稳妥的落地路径是：

1. 公开人类 Ego 数据仅用于任务发现、关键步骤、对象关系、语言指令和场景分布建模，不伪造 Berkeley Humanoid 的关节动作标签。
2. 将人类 Ego 中抽取的任务语义编译成 Isaac Lab 场景和任务规格，再由规则器、规划器、脚本专家或现有控制器生成带真实机器人动作的 Ego 轨迹。
3. 使用仓库已有的 `berkeley_fixed_arm_v1`、LeRobot 数据脚本、OpenPI actor 和 RLInf 运行时检查作为最小闭环，不另建一套并行基础设施。
4. 第一阶段只做固定基座的 Reach/Push，保持 10 维手臂动作合同不变；成功后再增加冻结 WBC 的移动操作合同。
5. π0.5 只输出低频高层动作，WBC 继续承担 50 Hz 全身稳定控制，底层控制器承担关节伺服与硬件安全。
6. 训练顺序为 RLInf LoRA SFT → 闭环评测 → 必要时 DAgger → RLInf PPO；不能用离线 loss 代替闭环成功率。

在 4 × 4090 上，π0.5 LoRA SFT 具有现实可行性；全参数微调不适合 24GB 显存。RLInf 的 π0.5 PPO 在该硬件上的吞吐和显存余量尚未被本项目验证，因此必须从少量并行环境和显存卸载开始，以 profiler 数据决定是否扩容。

## 2. 已冻结的设计决策

### 2.1 本阶段必须实现

- 模型：OpenPI π0.5，优先使用官方公开 checkpoint 和公开训练接口。
- 数据：公开人类 Ego + Isaac 机器人 Ego 双源，但只有机器人 Ego 提供动作监督。
- 任务：先 `FixedHand-Reach` 与 `FixedHand-Push`，后冻结 WBC 做移动操作。
- 训练：由 RLInf 统一实施 SFT、评测和后续 PPO。
- 视觉：MVP 给 π0.5 输入 RGB；深度保留为 sidecar，用于专家、奖励、质量检查和安全，不在 MVP 修改 π0.5 网络结构。
- 部署：VLA 是高层策略，WBC 是稳定控制层；VLA 不能直连电机。
- 数据格式：机器人训练数据以 LeRobot v3 为主格式，同时保留可复现的 manifest、contract 和 normalization sidecar。

### 2.2 明确不做

- 不把人类手部轨迹直接映射成 Berkeley Humanoid 的 10D/13D 动作标签。
- 不在第一版端到端联合训练 VLA 与 WBC。
- 不在第一版把深度加入 π0.5 token 或修改 OpenPI 模型结构。
- 不因移动任务需要而重写已有 WBC。
- 不把无纠正动作的失败轨迹混入行为克隆正样本。
- 不在没有硬件急停、限速、watchdog 和影子模式验证前执行真机闭环。

## 3. 当前仓库能力与差距

### 3.1 可直接复用的能力

仓库已经具备以下关键基础，实施时应原位扩展：

| 能力 | 当前入口 | 本设计用途 |
|---|---|---|
| 固定基座 Reach | `Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0` | 第一阶段数据、SFT、闭环评测 |
| 固定基座 Push | `Isaac-Berkeley-Humanoid-Lite-FixedHand-Push-v0` | 第一阶段第二任务与泛化评测 |
| 全身 WBC | `Tracking-Berkeley-Humanoid-Lite-WholeBody-v0` | 移动操作的冻结下层策略 |
| 固定臂合同 | `tasks/manipulation/contracts.py` | 10D 动作、224×224 RGB、20 Hz 控制 |
| LeRobot 采集 | `scripts/vla/collect_lerobot.py` | Isaac 机器人 Ego 数据落盘 |
| 数据校验 | `scripts/vla/validate_dataset.py` | schema、时序、数值与合同检查 |
| manifest | `scripts/vla/build_dataset_manifest.py` | 数据血缘、切分与哈希 |
| 归一化统计 | `scripts/vla/compute_norm_stats.py` | checkpoint sidecar |
| OpenPI actor | `vla/openpi_actor.py` | chunk 推理与动作裁剪 |
| RLInf 检查 | `scripts/vla/check_rlinf_openpi_runtime.py` | 版本、CUDA、checkpoint 和数据合同门禁 |
| RLInf 评测 | `scripts/vla/eval_rlinf_openpi.py` | 固定 acceptance seeds 上的闭环评测 |

现有固定臂合同 `berkeley_fixed_arm_v1` 已定义：10 维绝对关节目标、`float32`/rad、`camera_top` 的 `[224,224,3] uint8` RGB、200 Hz 物理、20 Hz 高层控制、单步最大关节目标变化 0.08 rad。第一阶段不改变这些字段。

现有 OpenPI actor 也已经定义 10D 有效动作、32D 原始模型动作、预测 horizon 10、执行 horizon 5，以及 `norm_stats.json`、`contract_manifest.json`、`openpi_config.json`、`artifact_manifest.json` sidecar。应扩展这些合同，而不是另建新 actor。

### 3.2 真实差距

1. 现有 fixed-base 数据闭环尚未覆盖“人类 Ego 任务语义 → 仿真场景 → 机器人专家轨迹”的编译链。
2. 现有 10D 合同不能表达移动底盘命令，需要显式版本化的 13D 移动操作合同。
3. 当前 WBC 是候选导出策略，不应被默认视为已经通过生产门禁。
4. RLInf 运行时检查固定在 `rlinf==0.4.0`；实际训练镜像必须与该合同一致，升级只能作为独立变更。
5. 真机低层路径仍以 12 关节为主：`N_JOINTS=12`、命令/状态 12D，22D 全身枚举和左右手臂 CAN 映射被注释；`scripts/sim2real/visualize.py` 也按 12 关节处理。
6. 当前 UDP 合同缺少协议版本、序号、时间戳、有效期和明确 watchdog 语义。

因此，本方案的“仿真可行”高于“当前即可真机部署”。sim-to-real 的主要阻塞项不是 π0.5 本身，而是全身底层接口、安全监督和 WBC 生产资格。

## 4. 总体系统架构

```mermaid
flowchart LR
    subgraph H["公开人类 Ego 数据"]
        H1["Ego4D FHO / GoalStep"]
        H2["Ego-Exo4D Keystep / TaskGraph"]
        H3["EPIC-KITCHENS，可选"]
    end

    H --> E["任务事件标准化"]
    E --> F["机器人可实现性过滤"]
    F --> S["Scenario Catalog JSONL"]
    S --> C["Isaac 场景编译器"]
    C --> X["规则器 / 规划器 / 脚本专家"]
    X --> D["机器人 Ego LeRobot v3"]

    D --> R["RLInf LoRA SFT"]
    R --> V["闭环 acceptance 评测"]
    V --> G["可选 DAgger"]
    G --> P["RLInf π0.5 PPO"]

    P --> A["π0.5 VLA，20 Hz 输入"]
    A --> B["命令桥与安全监督"]
    B --> W["冻结 WBC，50 Hz"]
    W --> L["低层伺服，仿真/真机"]
```

### 4.1 分层职责

| 层 | 输入 | 输出 | 明确不负责 |
|---|---|---|---|
| π0.5 VLA | RGB、语言、可部署本体状态 | 10D/13D 高层 action chunk | 平衡、接触稳定、电机控制 |
| 命令桥/监督器 | action chunk、时钟、合同、状态 | 限幅且有有效期的单步命令 | 学习任务策略 |
| WBC | 高层移动/姿态命令、本体观测 | 22D 全身关节动作 | 视觉语义理解 |
| 低层控制 | 关节目标、IMU、编码器 | 电机命令 | VLA 推理与任务规划 |

设计原则是让每层只承担其可验证的责任。高层策略异常时，监督器能把 base velocity 归零并保持安全手臂参考；WBC 失效时，低层 watchdog 仍能进入安全态。

## 5. 观测、动作和时钟合同

### 5.1 V1：固定基座合同

沿用 `berkeley_fixed_arm_v1`：

- 图像：`camera_top` RGB，`uint8 [224,224,3]`。
- 语言：规范化任务指令，例如 `reach the red cup`、`push the blue block to the marker`。
- 本体：固定臂当前关节状态，字段顺序由合同 manifest 固定。
- 动作：10D 手臂绝对关节目标，单位 rad。
- 控制频率：20 Hz。
- 动作安全：每个高层步最大变化 0.08 rad，并做合同范围裁剪。
- 模型 chunk：预测 10 步，最多执行前 5 步；新的观测到达或安全事件发生时可提前重规划。

### 5.2 V2：冻结 WBC 的移动操作合同

新增一个版本化合同，例如 `berkeley_mobile_manip_v1`，不得静默复用 V1 名称：

```text
action[13] = arm_absolute_target[10] + base_velocity_body[vx, vy, wz]
```

建议可部署状态为 29D：

```text
state[29] =
  arm_joint_position[10]
  + base_angular_velocity[3]
  + projected_gravity[3]
  + last_applied_high_level_command[13]
```

不把仿真中的特权 base linear velocity 放入 actor 观测。若未来真机能可靠估计该量，应通过新合同版本加入，而不是训练时偷用、部署时置零。

V1 checkpoint 可通过显式适配器迁移到 V2：补充 3D 零速度动作和新增状态默认值，用于初始化或 sanity check；它不能替代真实移动操作数据，也不能作为 V2 已训练的证据。

### 5.3 时钟与 chunk 语义

| 环节 | 频率 | 周期 | 语义 |
|---|---:|---:|---|
| Isaac 物理 | 200 Hz | 5 ms | 接触和动力学积分 |
| VLA 高层步 | 20 Hz | 50 ms | 消费一帧观测/下发一个高层动作 |
| π0.5 chunk | 10 步预测、最多执行 5 步 | 最多 250 ms | 正常情况下约 4 Hz 重新推理 |
| WBC | 50 Hz | 20 ms | 跟踪高层移动/全身命令 |
| 真机低层配置 | 250 Hz | 4 ms | 关节伺服；实施前需核实运行时抖动 |

必须记录各时钟的单调时间戳。训练数据的动作标签对应“实际应用的命令”，而不是排队但已过期或被监督器覆盖的预测命令。

## 6. 公开 Ego 数据获取策略

### 6.1 数据源优先级

| 优先级 | 数据源 | 选择内容 | 用途 | 注意事项 |
|---:|---|---|---|---|
| P0 | Ego4D | FHO、GoalStep、metadata、筛选 clips | 手物交互、目标/步骤、对象与动作词表 | 先接受许可；凭据有有效期；全量为 TB 级 |
| P0 | Ego-Exo4D | metadata、annotations、keystep、relations、taskgraph、ego view、448p | 程序步骤、任务图、视角/对象关系 | 先 annotations 后视频；按 UID 精确下载 |
| P2 | EPIC-KITCHENS | 仅与 Reach/Push/后续任务直接相关的片段 | 厨房对象与长尾语言补充 | CC BY-NC 4.0，不作为商业数据默认来源 |

不要先下载完整视频。先取 metadata 和 annotations，离线生成 UID 白名单，再下载过滤后的低分辨率 ego clips。这样同时减少存储、许可暴露面和无关视频处理成本。

### 6.2 推荐目录

数据体量不应直接放入源码目录。建议在独立数据盘设置：

```text
${BERKELEY_EGO_DATA_ROOT}/
├── raw/
│   ├── ego4d/
│   ├── egoexo4d/
│   └── epic_kitchens/
├── manifests/
│   ├── licenses/
│   ├── source_snapshots/
│   └── checksums/
├── derived/
│   ├── canonical_events/
│   ├── scenario_catalog/
│   └── clip_cache/
└── robot/
    ├── lerobot_v3/
    ├── rejects/
    └── reports/
```

源码仓库只保存下载说明、schema、转换脚本和小型 manifest；不保存受许可约束的原始媒体。

### 6.3 Ego4D 下载流程

以下命令是实施模板，不应在尚未接受数据许可和配置凭据时执行：

```bash
python -m pip install "ego4d>=1.7.1" awscli
aws configure --profile ego4d

# 第一步：只取元数据和任务相关标注
ego4d \
  --output_directory "${BERKELEY_EGO_DATA_ROOT}/raw/ego4d" \
  --datasets annotations \
  --metadata \
  --benchmarks FHO goalstep \
  --aws_profile_name ego4d

# 第二步：根据离线筛选生成的 UID 白名单取 clips
ego4d \
  --output_directory "${BERKELEY_EGO_DATA_ROOT}/raw/ego4d" \
  --datasets clips \
  --video_uid_file "${BERKELEY_EGO_DATA_ROOT}/derived/ego4d_video_uids.txt" \
  --aws_profile_name ego4d
```

流程要求：保存 CLI 版本、下载日期、benchmark、split、UID 列表、源许可证快照和文件校验和。凭据不得写入仓库或 manifest。

### 6.4 Ego-Exo4D 下载流程

```bash
python -m pip install "ego4d>=1.7.1" awscli

# 第一步：任务图与关键步骤，不取视频
egoexo \
  -o "${BERKELEY_EGO_DATA_ROOT}/raw/egoexo4d" \
  --parts metadata annotations \
  --benchmarks keystep relations taskgraph \
  --views ego \
  --splits train val \
  --s3_profile ego4d

# 第二步：仅对筛选出的 take UID 下载 448p ego 视频
egoexo \
  -o "${BERKELEY_EGO_DATA_ROOT}/raw/egoexo4d" \
  --parts downscaled_takes/448 \
  --views ego \
  --uids <selected_take_uid_1> <selected_take_uid_2> \
  --s3_profile ego4d
```

官方体量信息表明，metadata 很小、annotations 约 10GB，而全量 takes 可超过 10TB；即使 448p downscaled takes 仍为数百 GB。因此 UID 过滤是必选项，不是后续优化。

### 6.5 许可与血缘门禁

每个公开数据源必须生成一条 source record：

```json
{
  "source": "ego4d",
  "dataset_version": "recorded_exact_version",
  "license_snapshot": "manifests/licenses/ego4d-YYYY-MM-DD.html",
  "downloaded_at_utc": "ISO-8601",
  "benchmarks": ["FHO", "goalstep"],
  "splits": ["train", "val"],
  "uid_manifest_sha256": "...",
  "cli_version": "..."
}
```

训练 artifact 必须能反查所用 scenario 来自哪些 source UID，但最终机器人 LeRobot 数据中不复制无必要的原始人类视频。

原始媒体目录使用最小访问权限，不将人脸、声音或其他生物识别信息提取为训练特征，不把公开可下载误解为允许再分发。内部派生表只保留完成任务编译所需的对象、动作、步骤和 source UID；删除源数据时，manifest 仍保留许可证、版本和删除时间记录。

## 7. 人类 Ego 数据处理全流程

### 7.1 原则：语义迁移，不做动作伪标注

人类与机器人在形态、相机位姿、控制空间和动力学上都不同。人类 Ego 轨迹可以回答“做什么、按什么顺序、对象如何变化”，不能可靠回答“Berkeley Humanoid 的下一步关节目标是什么”。因此处理链只保留任务语义和场景先验：

```text
公开标注/视频
  → 许可与完整性检查
  → 时间片段标准化
  → 对象/动作/关键步骤抽取
  → 规范化 canonical event
  → 机器人可实现性过滤
  → 场景参数化
  → scenario catalog
```

### 7.2 Canonical Event Schema

不同数据集的标签首先转换成统一事件表。最小 schema：

```json
{
  "event_id": "ego4d:<video_uid>:<annotation_uid>",
  "source": "ego4d",
  "source_uid": "...",
  "split_group": "person_or_take_uid",
  "start_s": 12.40,
  "end_s": 14.85,
  "verb_raw": "move",
  "verb_canonical": "push",
  "object_raw": "cup",
  "object_canonical": "cylindrical_container",
  "goal_text": "push the cup to the marked area",
  "preconditions": ["object_on_table", "target_visible"],
  "postconditions": ["object_in_target_region"],
  "hand_object_contact": true,
  "confidence": 0.91,
  "license_ref": "ego4d-license-snapshot-id"
}
```

置信度必须来自可解释规则或模型输出校准；若没有可靠置信度，就记录 `null`，不能伪造高精度数值。

抽取优先级为：官方结构化 annotation → 确定性词表/规则映射 → 可选 VLM 候选。VLM 只能提出待审核的 object/verb/goal 候选，不能覆盖官方标注；每个数据源和任务 family 都要做分层人工抽检，并把修改记录固化为可重放的 mapping 版本。

### 7.3 机器人可实现性过滤

首期只保留能被现有 Reach/Push 环境表达的事件：

- 单一主要目标物；对象可用当前碰撞体/资产近似。
- 目标在手臂工作空间或通过移动底盘可达。
- 不要求精细抓取、工具使用、双手协作、柔性体、液体或开合机构。
- 成功条件能由仿真状态直接判定，如末端距离、物体位移、目标区域重叠。
- 场景不依赖隐含社会语境或视频外信息。

被过滤事件必须带 reason code，例如 `requires_grasp`、`out_of_workspace`、`unsupported_deformable`。这样后续增加能力时可以重新编译，不必重新下载和解析原始数据。

### 7.4 Scenario Catalog

每个可执行事件编译成 JSONL 场景规格：

```json
{
  "scenario_id": "push_cylinder_v000123",
  "task_family": "push",
  "instruction_templates": [
    "push the red cup to the marker",
    "move the red cylinder into the target region"
  ],
  "objects": [
    {
      "role": "target_object",
      "asset_family": "cylinder",
      "color": "red",
      "scale_range": [0.9, 1.1],
      "mass_range_kg": [0.10, 0.35],
      "friction_range": [0.4, 1.0]
    }
  ],
  "initialization": {
    "object_xy_region": [[0.35, -0.20], [0.60, 0.20]],
    "goal_xy_region": [[0.45, -0.25], [0.75, 0.25]],
    "minimum_separation_m": 0.15
  },
  "success": {
    "type": "object_in_region",
    "tolerance_m": 0.06,
    "hold_steps": 5
  },
  "provenance": {
    "source_event_ids": ["ego4d:..."],
    "compiler_version": "scenario_compiler_v1"
  }
}
```

同一 `source_event_id` 的派生变体必须处于同一数据 split，防止同源泄漏。

## 8. Isaac 机器人 Ego 数据生成

### 8.1 场景编译

Scenario Catalog 由薄编译层映射到现有 Isaac task 参数。首期只扩展配置与采集入口，不复制 Reach/Push 环境逻辑：

- 对象资产、颜色、尺度、质量、摩擦和初始位姿。
- 目标区域、相机扰动、光照、桌面纹理和背景 distractors。
- 语言模板及等价改写。
- 成功判据、超时和失败 reason code。
- train/validation/OOD seed 集。

规则随机化必须区分两类：训练覆盖随机化和专门的 OOD acceptance 随机化。后者的种子与范围在训练前冻结，不能被训练采样器消费。

### 8.2 专家轨迹

首期按简单性优先：

1. Reach：解析目标位姿，使用现有控制器或数值 IK 产生连续 10D 绝对关节目标。
2. Push：分为预接触、接触、沿目标方向推动、退出四个有限阶段；每阶段仍只输出同一 10D 合同。
3. 移动任务：高层专家输出 10D 手臂目标和 3D body-frame base velocity；冻结 WBC 消费底盘命令并维持稳定。
4. 专家命令必须经过与训练/部署相同的 command bridge、限幅和有效期逻辑，数据记录“实际应用值”。

规则专家不要求覆盖人类视频的精确动作轨迹，只需在由人类 Ego 提炼出的任务分布中可靠完成任务。

### 8.3 Recovery 与失败数据

为了减少行为克隆的分布偏移，应主动采集：

- 初始姿态偏移、目标靠近工作空间边缘。
- 视觉遮挡、相似色 distractor、相机轻微外参误差。
- 推动中滑移、未接触、过冲、短暂丢失目标。
- 移动操作中的 WBC 跟踪误差和 base command 延迟。

只有在专家对异常状态给出后续纠正动作时，recovery 轨迹才能进入 SFT。只有失败标记、没有纠正动作的 episode 放入评测集或 PPO rollout，不作为 BC 正样本。

### 8.4 数据采集记录

每个 20 Hz step 最少记录：

```text
observation.images.camera_top        uint8 [224,224,3]
observation.state                    float32 [contract_state_dim]
action                               float32 [10 or 13]
task                                 UTF-8 string
timestamp_ns                         int64 monotonic
episode_index / frame_index          int64
scenario_id / scene_seed             string/int
success / termination / reason       bool/string
expert_id / expert_version           string
contract_version                     string
```

Sidecar 记录 RGB 相机内外参、深度、对象真值、接触、WBC 跟踪误差和 reward terms。这些字段默认不进入 π0.5 actor，但用于数据质量、奖励计算和问题诊断。

## 9. LeRobot v3 数据集设计

### 9.1 数据生命周期

```text
采集临时分片
  → episode 完整性检查
  → 合同与数值校验
  → 质量过滤/拒收清单
  → 按 group 划分 train/val/acceptance
  → LeRobot v3 发布目录
  → manifest + norm stats + checksums
```

不要边采边发布最终数据集。临时分片先完成 episode 级原子写入；崩溃产生的不完整 episode 进入 rejects，不自动截断成成功轨迹。

### 9.2 切分规则

严禁按相邻帧随机切分。至少使用以下 group：

- 人类 Ego：person/video/kitchen/take/source UID。
- 机器人 Ego：scenario family、scene seed、对象实例、布局、纹理、相机参数、prompt template。
- 派生场景：所有来自同一 source event 的变体处于同一 split。

建议固定三层评测：

1. `val_id`：未见 seed，但对象与布局范围在训练域内。
2. `val_compositional`：见过属性元素、未见过组合。
3. `acceptance_ood`：冻结的对象实例、布局、纹理、相机和语言改写；训练完全不可见。

### 9.3 质量门禁

每个 episode 至少检查：

- RGB shape/dtype、帧数、解码完整性和黑帧/冻结帧。
- state/action 维度、joint order、单位和有限数值。
- 时间戳严格单调，20 Hz 抖动统计在门限内。
- 动作范围和单步变化满足合同；记录被 supervisor 裁剪的比例。
- episode 终止原因唯一且合法，成功状态与仿真真值一致。
- instruction 非空且与 scenario 对象/目标一致。
- artifact 中 contract、数据 manifest 和 norm stats 哈希一致。

建议拒收规则：任何 NaN/Inf、合同版本未知、关节顺序不匹配、图像连续损坏、时钟倒退、成功标记与真值矛盾。对于动作裁剪和时钟抖动，先报告分布，再依据基线测量冻结阈值。

### 9.4 渐进数据规模

先验证数据正确性，再扩大规模：

| 阶段 | 规模 | 目的 | 退出条件 |
|---|---:|---|---|
| D0 | 32 episodes | 数据管线和 overfit | 单 batch/小集可明显拟合，回放合同一致 |
| D1 | 每任务 256–512 | 首个 SFT 闭环 | Reach/Push 均高于规则化随机基线 |
| D2 | 每任务约 1k + recovery | 泛化与 DAgger | acceptance bucket 改善且无安全回归 |
| D3 | 只补失败桶 | 针对性扩展 | 新增数据能解释对应失败下降 |

不预先追求“大数据集”。每轮只针对可复现的失败桶追加场景或 recovery。

## 10. RLInf 训练设计

### 10.1 训练总流程

```mermaid
flowchart TD
    A["运行时/合同检查"] --> B["32 episodes overfit"]
    B --> C["π0.5 LoRA SFT"]
    C --> D["固定 acceptance seeds 闭环评测"]
    D -->|"分布偏移明显"| E["DAgger recovery 采集"]
    E --> C
    D -->|"SFT 基线合格"| F["RLInf π0.5 PPO"]
    F --> G["同一 acceptance seeds 对照"]
    G --> H["冻结候选 artifact"]
```

### 10.2 运行时门禁

使用现有 `check_rlinf_openpi_runtime.py` 检查：

- `rlinf==0.4.0` 与项目锁定环境一致。
- OpenPI、LeRobot、Isaac Lab、CUDA 和 NCCL 可导入并能看到 4 张 GPU。
- 基础 checkpoint、数据集 manifest、合同、norm stats 和 artifact SHA 一致。
- 训练进程使用的 action/state 维度与 task 合同相同。

不要在训练任务中顺手升级 RLInf/OpenPI。版本升级需要单独的兼容性验证和 artifact version bump。

### 10.3 自定义数据配置

RLInf 的 OpenPI SFT 支持自定义 LeRobot dataset config。适配层只负责：

- 将 `observation.images.camera_top` 映射到 π0.5 图像输入。
- 将 `task` 映射到语言提示。
- 按合同读取 10D 或 13D state/action，再按 OpenPI 所需尺寸显式 pad。
- 用训练集计算的 stats 归一化，绝不在 validation/acceptance 上重算。
- 保留 action mask，使 pad 维度不参与训练 loss 和部署输出。

动作维度转换必须有 round-trip 检查：`contract action → model tensor → contract action` 在未裁剪范围内数值一致。

### 10.4 LoRA SFT 配置

4 × RTX 4090 24GB 的首选配置：

- bf16。
- 4 GPU 分布式训练，每卡 micro-batch 1。
- LoRA rank 8 起步；只有在训练/验证欠拟合且显存测量允许时尝试 16/32。
- gradient accumulation 用于达到有效 batch；具体步数由 D0 profiler 和 loss 稳定性决定。
- 开启 gradient checkpointing；只在验证吞吐收益后启用额外 CPU offload。
- 不做 full fine-tuning；官方估计全参训练显存超过单卡/普通 4 卡 4090 的舒适范围。
- checkpoint 同时保存 base model ID/hash、LoRA 权重、optimizer state、contract、norm stats 和 dataset manifest hash。

训练超参不在设计阶段伪精确冻结。先跑 D0：记录每卡峰值显存、step time、tokens/images per second、NCCL 等待和 checkpoint 大小，再确定有效 batch 和保存间隔。

### 10.5 DAgger 触发条件

满足任一条件时，在 PPO 前优先做 DAgger：

- 离线 action error 低，但闭环成功率明显低。
- 失败主要来自未见状态，而不是奖励稀疏或专家质量差。
- VLA 动作把系统推入训练数据几乎未覆盖的关节/物体状态。

流程：冻结当前 VLA → 在仿真闭环运行 → 只选择失败前窗口和异常状态 → 专家给出纠正动作 → 质量门禁 → 与旧数据按比例重训。避免把所有 rollout 无差别加入数据集。

### 10.6 RLInf PPO

PPO 在 SFT 基线闭环合格后开启：

- 使用 RLInf 对 π0.5 的 flow-SDE/策略采样路径，不自行发明与模型不一致的 log-prob 近似。
- 第一版以稀疏任务成功奖励为主，可加入少量可解释 shaping：距离改善、目标位移、WBC 稳定性和动作平滑。
- 明确区分 `terminated` 与 `truncated`，terminal mask 必须与 RLInf advantage 计算一致。
- 初始可使用 `train_expert_only=True` 约束训练范围，稳定后再用消融决定是否扩大可训练参数。
- PPO rollout 的动作同样经过 command bridge；奖励基于实际应用动作后的环境结果。

奖励建议：

```text
r = success_bonus
  + progress_weight * clipped_task_progress
  - fall_penalty
  - unsafe_contact_penalty
  - action_rate_penalty
  - supervisor_clip_penalty
```

奖励项必须做逐项量纲统计。`success_bonus` 是主目标，shaping 不能让策略通过抖动、拖延或撞击获得比成功更高的回报。

### 10.7 四卡拓扑与扩容规则

官方 RLInf Isaac/π0.5 示例常使用更多 GPU；4 × 4090 不能照抄。建议初始拓扑：

- GPU 0–3：actor/rollout/Isaac 环境共置，由 RLInf 管理；先依赖参数/优化器卸载控制显存。
- PPO 从 8 个并行环境开始，确认峰值显存、仿真帧率和 rollout 等待，再试 16、32。
- 只有 profiler 显示共置导致持续 OOM 或严重互相阻塞，才尝试 GPU 0–1 actor、GPU 2–3 rollout/env 的拆分。
- 不同时运行大规模 WBC 训练和 VLA 训练；通过作业级 GPU 隔离避免抢显存。

每次扩容只改变一个变量，记录每卡显存、GPU 利用率、environment steps/s、policy latency、rollout freshness 和 checkpoint 恢复测试。

### 10.8 训练接受标准

PPO 候选必须在完全相同的 acceptance seeds 上优于冻结 SFT：

- 建议目标：总体成功率绝对提升至少 10 个百分点，或 Wilson 置信区间给出等价的显著证据。
- 任一安全/OOD bucket 不得回退超过 5 个百分点。
- NaN/Inf、合同错误、越界未拦截、仿真失稳等安全失败为 0。
- 若 PPO 只提高训练域而降低 OOD，保留 SFT 为部署候选。

阈值和 acceptance seeds 必须在看候选结果前冻结。

## 11. 从固定基座到移动操作

### 11.1 阶段一：固定基座 Reach/Push

该阶段验证的是完整 VLA 数据和训练闭环，而不是 WBC：

- 保持 10D 动作、20 Hz、现有相机与任务合同。
- 完成 D0/D1 数据、LoRA SFT、闭环评测、必要的 DAgger。
- Reach 与 Push 独立统计，不用简单任务掩盖 Push 失败。
- 只有两个任务均通过 acceptance，才引入移动动作维度。

### 11.2 阶段二：冻结 WBC 的移动操作

移动操作新增命令桥：

```text
π0.5 action[13]
  ├─ arm target[10] ───────────┐
  └─ base velocity[vx,vy,wz] ─→ command bridge
                                  ├─ 50 Hz hold/interpolate
                                  ├─ rate/position/velocity limits
                                  └─ WBC command/state assembly
                                             ↓
                                      frozen 50 Hz WBC
```

VLA 每 50 ms 提供高层动作，命令桥把有效 chunk 以确定性 zero-order hold 或经验证的限速插值喂给 50 Hz WBC。不得让 WBC 直接读取 π0.5 的未裁剪张量。

### 11.3 WBC 资格门禁

移动操作训练前，冻结 WBC 至少满足：

- 明确 checkpoint、ONNX/JIT artifact、观测/动作顺序、normalization 和 SHA。
- 在确定性和随机化 Isaac 环境中达到独立 locomotion/command tracking 门槛。
- MuJoCo sim-to-sim 无关节顺序、符号、尺度和时钟错误。
- 在附加上肢姿态/动作扰动下不出现显著稳定性退化。
- WBC 失败原因能被记录并与 VLA 任务失败区分。

如果 WBC 未通过，此时优化 VLA 会混淆故障归因，应停在 fixed-base 阶段。

## 12. 部署架构与安全

### 12.1 进程边界

建议保持少量明确组件：

```mermaid
sequenceDiagram
    participant S as Sensor Adapter
    participant V as π0.5 Sidecar
    participant C as Command Bridge/Supervisor
    participant W as WBC Runtime
    participant L as Low-level Servo

    S->>V: RGB + state + prompt + seq/timestamp
    V-->>C: action chunk + contract/model hash + valid_until
    loop 20 Hz high-level tick
        C->>C: validate, select, clamp, rate-limit
        C->>W: arm target + body velocity
    end
    loop 50 Hz WBC tick
        W->>L: 22D joint command
    end
    loop 250 Hz low-level tick
        L-->>W: joint/IMU state + monotonic timestamp
    end
```

- Sensor Adapter：相机预处理、状态拼接、时间同步和 episode/prompt 管理。
- π0.5 Sidecar：只做模型推理和 chunk cache，不拥有硬件安全状态机。
- Command Bridge/Supervisor：唯一可将高层动作交给 WBC 的入口。
- WBC Runtime：冻结策略推理和既有观测组装。
- Low-level Servo：硬件通信、关节限制、底层 watchdog 和 E-stop 接口。

部署 MVP 不需要引入通用消息总线。先沿用项目可支持的本地进程通信或明确的 UDP/共享内存协议，但必须补齐下述协议字段。

### 12.2 消息合同

每个推理请求至少包含：

```text
contract_version
episode_id
request_seq
observation_timestamp_ns
camera_frame_seq
rgb
state
prompt
```

每个响应至少包含：

```text
contract_version
episode_id
request_seq
source_observation_timestamp_ns
response_timestamp_ns
valid_until_ns
action_chunk[10, action_dim]
model_artifact_sha256
norm_stats_sha256
```

不要添加没有校准依据的“uncertainty”浮点数。第一版可信度来自可验证信号：消息新鲜度、合同匹配、数值有限、动作限幅量、相机/状态同步误差和 WBC 状态。

### 12.3 Chunk 调度

正常逻辑：

1. 新观测触发推理，返回 10 步 chunk。
2. Command Bridge 验证 episode、seq、合同、hash、时间戳和所有数值。
3. 最多依序消费 5 步；若新 chunk 到达，按策略规定原子替换剩余 cache。
4. 安全事件、episode reset、prompt/contract 变化立即清空 cache。
5. 记录 predicted、selected、applied 三种动作，不能只记录模型原始输出。

不在第一版实现 action chunk blending。它会模糊动作来源和有效期；先使用原子替换、rate limit 和闭环重规划。只有测量确认边界跳变造成性能问题时再加可测试的 blending。

### 12.4 超时和故障状态机

| 条件 | 立即动作 | 后续动作 |
|---|---|---|
| chunk 未过期 | 继续消费并限幅 | 正常运行 |
| chunk 用尽或过期 | base velocity 置 0；手臂保持最近安全参考 | 请求新推理并计时 |
| 推理持续超时 | 不恢复移动；进入 fault | 需要明确 reset/ack |
| 合同/hash 不匹配 | 丢弃整个响应 | fault，禁止自动降级到未知模型 |
| NaN/Inf/严重越界 | 丢弃响应并停止移动 | fault，保存诊断快照 |
| 相机/状态过旧或不同步 | 不发新动作 | hold → fault |
| WBC 不稳定/跌倒判定 | 忽略 VLA | WBC/低层安全态 |
| E-stop | 低层最高优先级停止 | 只能人工恢复 |

“保持手臂”指保持经过限位与速率约束的最近安全参考，不是保持未完成 chunk 的下一步；base velocity 总是先归零。故障后禁止因为下一帧恢复就自动继续旧 episode。

### 12.5 Artifact 与启动门禁

部署 artifact 是一个不可拆分集合：

```text
base model identity/hash
LoRA/checkpoint hash
OpenPI config
contract manifest
normalization stats
dataset manifest hash
training config and code revision identity
acceptance report
camera calibration version
WBC artifact/config hash
```

由于本任务明确禁止 Git 操作，实施阶段可用源码树内容清单和 SHA256 记录 code identity，不要求本次设计工作创建提交。运行时若任一必要 sidecar 缺失或 hash 不符，应拒绝启动。

### 12.6 可观测性

为每个动作建立单调因果链：

```text
camera_frame_seq
  → observation_timestamp
  → inference_request_seq
  → inference_response_timestamp
  → chunk_index
  → selected_action
  → supervisor_applied_action
  → WBC_command_seq
  → lowlevel_command_seq
  → resulting_state_timestamp
```

关键指标：端到端 P50/P95/P99 latency、过期 chunk 率、supervisor clip 率、WBC 跟踪误差、相机丢帧、时钟偏差、fault reason、episode 成功和每个 acceptance bucket 的失败分布。

## 13. Sim-to-Real 阶梯

每级通过后才能进入下一级：

| 级别 | 环境 | 核心问题 | 通过标准 |
|---|---|---|---|
| S0 | Isaac 确定性 | 合同、动作方向、任务闭环 | acceptance ID 达标，无合同错误 |
| S1 | Isaac 随机化 | 视觉、动力学、延迟鲁棒性 | OOD bucket 达标，无安全回归 |
| S2 | MuJoCo sim-to-sim | WBC/关节顺序/动力学差异 | 稳定、命令跟踪与动作语义一致 |
| S3 | 录制传感器 replay/SIL | 真相机预处理、时钟、协议 | 无过期误动作，输出可回放审计 |
| S4 | 真机 shadow mode | 真实延迟与动作分布 | 只记录不下发；限幅/超时统计合格 |
| S5 | tethered 低速 | 安全闭环 | 明确授权、清场、物理 E-stop、观察员 |
| S6 | 任务部署 | 可重复真实任务 | 分桶成功率与故障率达到预先阈值 |

S4–S6 涉及硬件，必须由用户另行明确授权，并确认机器人已支撑/清场、急停方案和观察员职责。本设计不授权执行 CAN、电机、校准、遥操作或真实控制命令。

### 13.1 感知与动力学随机化

S1 建议覆盖：

- 相机外参小偏差、曝光/白平衡、motion blur、帧延迟和丢帧。
- 对象纹理、颜色、尺度、质量、摩擦、桌面高度和目标区域。
- 关节延迟、WBC command delay、执行噪声和有限的传感器噪声。
- 移动任务的地面摩擦、轻微坡度和上肢负载变化。

随机化范围必须来自传感器标定、硬件测量或明确的压力测试等级；不能仅凭“越大越鲁棒”无限扩大。

### 13.2 真机前阻塞清单

当前代码事实要求以下工作先完成：

1. 将低层 12 关节命令/状态合同扩展并验证为全身 22 关节，固定顺序、方向、零位、单位和限位。
2. 恢复并台架验证左右手臂 CAN 与电机映射；任何电机上电测试需单独授权。
3. 更新 sim2real 可视化与所有消费者，不再假定 12 关节。
4. 给 UDP/IPC 增加 version、seq、monotonic timestamp、valid-until、heartbeat 和 watchdog。
5. 完成相机内外参与机器人基座/胸部坐标系标定，并版本化。
6. 完成 WBC 在上肢动作和附加载荷下的 Isaac、MuJoCo、shadow 验证。
7. 定义低层 safe hold、damping/stop 状态以及断网、进程崩溃、GPU OOM、相机失效的恢复流程。

这些不是后续“优化项”，而是真机闭环的硬门禁。

## 14. 评测与验收矩阵

### 14.1 建议初始门槛

以下为设计起始门槛，应在首个候选训练前由团队最终冻结：

| 阶段/任务 | ID 成功率 | OOD 成功率 | 其他硬门槛 |
|---|---:|---:|---|
| Fixed Reach | ≥ 80% | ≥ 60% | unsafe/non-finite = 0 |
| Fixed Push | ≥ 60% | ≥ 40% | unsafe/non-finite = 0 |
| Mobile manipulation | 另行基于 WBC 基线冻结 | 另行冻结 | 跌倒与 WBC failure 独立统计 |

每个 bucket 建议至少 64 episodes；同时报告样本量和 Wilson 区间，不只给点估计。视频抽检每 bucket 至少 5 个成功和 5 个失败，少于该数量时检查全部可用失败。

### 14.2 必须分桶的变量

- task：Reach / Push / mobile。
- 对象：训练实例、未见实例、相似色 distractor。
- 布局：中心、工作空间边缘、遮挡、目标靠近边界。
- 语言：训练模板、同义改写、组合改写。
- 感知：光照、纹理、相机扰动、延迟/丢帧。
- 控制：无扰动、动作延迟、WBC tracking error。
- 数据来源：scenario 是否由不同公开 Ego source family 派生。

### 14.3 对照实验

最小必要消融：

1. π0.5 base/no task fine-tune。
2. 仅机器人 Ego SFT。
3. 人类 Ego 场景挖掘 + 机器人 Ego SFT。
4. SFT + DAgger。
5. 冻结 SFT vs PPO。

不训练“人类 Ego 直接动作 SFT”作为正式路线，因为其动作标签不成立。若研究该方向，应作为单独研究假设，不进入主部署链。

## 15. 分阶段实施计划与退出条件

### Phase 0：合同与运行时复现

- 冻结 `berkeley_fixed_arm_v1`、基础 π0.5 checkpoint、RLInf/OpenPI 版本和 acceptance seeds。
- 跑现有运行时检查、单 episode 采集/回放、actor round-trip。
- 退出：同一 episode 的维度、顺序、时间戳、动作和 hash 全链一致。

### Phase 1：Ego 语义到场景

- 接受许可，只下载 Ego4D/Ego-Exo4D metadata 与 annotations。
- 建 canonical events、过滤 reason codes 和 scenario catalog。
- 编译少量 Reach/Push 场景并人工抽检。
- 退出：随机抽样场景能追溯 source，成功条件可执行且无 split 泄漏。

### Phase 2：机器人 Ego D0/D1

- 用规则专家采集 32 episode D0，完成 overfit。
- 扩到每任务 256–512 episode，包含有专家纠正的 recovery。
- 退出：LeRobot 校验通过，专家成功率和数据接受率达到记录门槛。

### Phase 3：RLInf LoRA SFT

- 4 卡 D0 profiler 后冻结 batch/accumulation。
- 训练 Reach/Push，按固定 acceptance 评测。
- 退出：两个任务分别达标；不能用 aggregate 掩盖单任务失败。

### Phase 4：DAgger 与 PPO

- 仅针对闭环失败桶采集 DAgger。
- SFT 稳定后启动小规模 RLInf PPO，并与冻结 SFT 对照。
- 退出：PPO 达到提升条件且无安全/OOD 回归，否则部署 SFT。

### Phase 5：冻结 WBC 移动操作

- 先完成 WBC 资格门禁。
- 引入 13D 合同、29D 可部署状态和移动场景数据。
- 重新走 D0 → SFT → acceptance → 必要的 DAgger/PPO。
- 退出：任务成功和 WBC 稳定指标同时达标。

### Phase 6：Sim-to-real

- 依次完成 MuJoCo、replay/SIL、shadow、tethered。
- 先解决 22D 低层、协议、标定和 watchdog 阻塞。
- 退出：仅在独立硬件验收计划通过后允许任务部署。

## 16. 最小代码归属建议

遵循现有结构，避免引入新框架。实施时建议只增加或扩展：

```text
scripts/vla/
├── fetch_ego_metadata.py          # 可选薄封装；官方 CLI 足够时不创建
├── build_scenario_catalog.py      # 标注 → canonical events/scenarios
├── collect_lerobot.py             # 扩展场景目录与 mobile 合同
└── validate_dataset.py            # 扩展 group split/sidecar 检查

source/.../tasks/manipulation/
├── contracts.py                   # 新增版本化 mobile 合同
└── ... existing Reach/Push task   # 参数化场景，不复制 task

source/.../vla/
├── openpi_actor.py                # 复用并扩展合同适配
└── command_bridge.py              # 仅当移动阶段需要时新增

configs/vla/
├── datasets/                      # LeRobot/RLInf 数据配置
├── training/                      # LoRA/PPO 小量配置
└── deployment/                    # artifact 引用与安全门槛
```

若官方 Ego CLI 加 JSON/UID 文件即可完成下载，就不写自定义 downloader。若现有 `collect_lerobot.py` 能接收场景参数，就扩展参数而非创建第二个 collector。

## 17. 主要风险与缓解

| 风险 | 表现 | 缓解/门禁 |
|---|---|---|
| 人类 Ego 与机器人动作域差异 | 伪动作标签、训练不稳定 | 人类数据仅用于语义/场景，动作由机器人专家生成 |
| 场景编译偏差 | 人类语义无法由当前任务表达 | feasibility filter + reason code + 人工抽检 |
| 视觉域差 | 仿真成功、真相机失败 | 真实测量驱动的随机化、replay、shadow |
| SFT 分布偏移 | 离线 loss 好、闭环失败 | acceptance 闭环 + 失败窗口 DAgger |
| PPO 奖励投机 | 抖动、撞击或拖延获利 | 稀疏成功主导、逐项统计、视频抽检 |
| 4×4090 OOM/吞吐不足 | PPO 无法扩容 | LoRA、micro-batch 1、offload、小 env 起步、profiler 决策 |
| WBC 不成熟 | VLA 失败原因混杂 | 独立 WBC 资格门禁，固定基座先行 |
| 12D/22D 低层不一致 | 真机关节错序/缺失 | 真机硬门禁、台架验证、全链 manifest |
| 异步/过期 chunk | 旧动作在新状态执行 | seq/timestamp/valid-until、cache reset、hold→fault |
| 数据泄漏 | acceptance 虚高 | source/group split、冻结 seeds、manifest hash |
| 许可不合规 | 数据无法发布/复现 | license snapshot、source record、原视频不入仓库 |
| 隐私或再分发越界 | 原始人脸/声音进入派生资产 | 最小权限、语义最小化、不提取生物特征、按源许可发布 |
| 自动语义标签漂移 | 场景目标与原视频含义不符 | 官方标注优先、VLM 仅提案、分层人工抽检、mapping 版本化 |

## 18. 多轮反思与遗漏审计

### 反思一：架构边界

初始直觉容易让 VLA 同时承担任务理解、步态和平衡。本设计改为 VLA 只出高层手臂/底盘命令，冻结 WBC 负责全身稳定。这与现有 WBC 投资一致，也使 fixed-base 阶段无需等待 locomotion。但进一步审视发现“已有 WBC”不等于“已具备移动操作能力”，因此增加了独立 WBC 资格门禁和上肢扰动测试。

### 反思二：Ego 数据到底训练什么

公开人类 Ego 数据规模很大，但人体动作不能直接成为机器人关节监督。如果简单做动作伪标注，会把视角、形态和动力学误差写入策略。最终限定为人类数据提供 task distribution，机器人仿真提供 action distribution，并强制保留 provenance 和 feasibility reason code。

### 反思三：深度是否进入 π0.5

仓库已有深度 sidecar，直接加入模型似乎有吸引力，但会产生 OpenPI 模型 fork、预训练不匹配和部署维护成本。第一版保留 RGB-only actor，深度用于专家、reward、质量与安全；只有 RGB 失败桶明确由深度歧义造成，且消融能证明收益时，才设计新模型版本。

### 反思四：固定臂 checkpoint 如何迁移

仅把 10D 动作 padding 为 13D 能让代码运行，却不会学会移动。文档明确该适配只用于权重初始化和 sanity check；移动阶段必须有 base command 的真实监督/rollout。

### 反思五：动作频率与 chunk

“20 Hz VLA、10 步 chunk、执行 5 步、50 Hz WBC”容易被误解为 π0.5 每 50 ms 推理。实际正常重规划约每 250 ms，但 command bridge 每 50 ms 消费动作、WBC 每 20 ms 更新。加入 `valid_until`、cache reset 和 predicted/selected/applied 三层记录后，延迟与故障才可审计。

### 反思六：失败数据

把所有失败 episode 混入 SFT 会教会策略执行失败动作。现在仅有专家纠正动作的 recovery 进入 BC；纯失败用于 acceptance、错误分析或 PPO。这样也避免用成功/失败标签冒充逐步动作标签。

### 反思七：训练资源

4×4090 足以支持 π0.5 LoRA SFT，但 PPO 同时包含模型、rollout 和 Isaac，不能根据官方 8 GPU 示例直接承诺规模。方案改为 8 env 起步、共置和 offload，按 profiler 单变量扩容，且允许 PPO 不优于 SFT 时停止。

### 反思八：评测统计

只报总体成功率会被简单 Reach 或重复场景掩盖。现在要求任务、对象、布局、语言、感知、控制逐桶报告，使用 source/group split、冻结 acceptance seeds，并报告 Wilson 区间。

### 反思九：真机安全

只依赖 VLA 或 WBC watchdog 不足。最终设计包含 command bridge 有效期、base 先归零、手臂安全保持、持续超时进入 fault、禁止自动恢复和低层 E-stop 优先级，并明确硬件阶段需要另行授权。

### 反思十：当前低层现实

架构图中的 22D WBC 到真机链路在概念上完整，但代码仍以 12 关节为主。若不写入设计，会产生“模型训练完成即可上机”的错误预期。因此把 12D→22D、手臂 CAN、可视化、协议和标定列为 S4 前硬阻塞。

### 反思十一：数据下载与许可

“允许下载公开数据”不代表应下载全量。Ego4D/Ego-Exo4D 体量和许可要求使 metadata-first、UID-filtered、license snapshot 成为必要流程。凭据不进入仓库，原媒体不复制到机器人数据集。

### 反思十二：是否过度建设

无需新建数据平台、消息总线或统一任务 DSL。Scenario Catalog 使用 JSONL，数据使用 LeRobot v3，下载使用官方 CLI，训练使用 RLInf，actor 与采集脚本复用现有实现。只在移动阶段确实需要时新增 command bridge。

### 反思十三：可部署观测

移动策略若用仿真 base linear velocity，真机可能没有等价低延迟测量，形成隐性 sim-to-real gap。最终 29D 候选状态仅使用可实际获得的关节位置、角速度、投影重力和上一高层命令；增加新估计量必须版本化。

### 反思十四：动作标签语义

模型预测、supervisor 选择和实际应用可能不同。训练若记录预测值，会学习到未执行命令。方案明确机器人 Ego 的 action 是实际应用值，并同时记录三层动作供诊断。

### 反思十五：奖励与终止

PPO 最常见隐患不是网络结构，而是 terminal mask 和 shaping 漏洞。文档明确区分 terminated/truncated、稀疏成功主导、逐项统计，并要求 PPO 与冻结 SFT 在同一 seeds 对照。

### 反思十六：未知“置信度”

π0.5 没有天然可直接用于安全的校准置信度。为了避免产生虚假的安全感，本方案不定义任意 uncertainty 字段，先采用消息新鲜度、合同、限幅、同步和 WBC 状态等确定性门禁。

### 反思十七：Artifact 可复现性

只有 LoRA 文件不足以复现部署。最终 artifact 绑定 base model、合同、stats、数据 manifest、训练配置、相机标定和 WBC hash；任一不一致拒绝启动。

### 反思十八：任务范围膨胀

Ego 数据很容易把任务扩展到抓取、双手、工具和柔性体，超出现有 fixed-hand task。Feasibility filter 明确首期只做 Reach/Push，其他事件保留 reason code，不进入当前训练范围。

### 反思十九：性能优化时机

预先设计复杂的 GPU 拆分、chunk blending 或自定义 downloader 会增加维护面。方案让 profiler、边界跳变证据和官方 CLI 能力分别决定是否增加它们，保持第一版最小。

### 反思二十：停止条件

本路线不是无限训练。若人类 Ego 场景挖掘相较“仅机器人 Ego”没有带来 acceptance 提升，停止扩大人类数据；若 PPO 不稳定或 OOD 回退，部署 SFT；若 WBC 门禁未过，移动操作不启动；若底层 22D 和安全协议未完成，真机闭环不启动。

### 反思二十一：隐私与再分发

公开数据的访问许可不等于可以把包含人脸、声音的原视频复制进机器人数据集或模型 artifact。最终采用语义最小化：训练链只传播任务编译所需字段和 source UID，原媒体单独控制访问，不提取生物识别特征，并按每个来源的许可约束派生资产发布。

### 反思二十二：自动标注可信度

用 VLM 自动理解全部 Ego 视频会快速扩大数据，却会把不可见的标签漂移传播到仿真场景。处理顺序因此改为官方 annotation 和确定性映射优先，VLM 只生成候选，分数据源/任务做人工抽检，所有修改通过 mapping 版本重放。

## 19. 外部依据

- [OpenPI 官方仓库](https://github.com/Physical-Intelligence/openpi)：π0/π0.5 checkpoint、推理、LoRA/全参训练显存参考和数据适配入口。
- [π0.5 论文](https://arxiv.org/abs/2504.16054)：异构数据共同训练与开放世界泛化背景。
- [RLInf OpenPI SFT](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/sft_openpi.html)：OpenPI SFT、LoRA 和自定义数据配置。
- [RLInf Isaac Lab](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/isaaclab.html)：Isaac Lab rollout/训练集成参考。
- [RLInf πRL](https://rlinf.readthedocs.io/en/latest/rst_source/resources/publications/pi_rl.html)：π0.5 强化学习与 flow-SDE 路径。
- [RLInf 数据采集](https://rlinf.readthedocs.io/en/latest/rst_source/guides/data_collection.html)：rollout 与数据采集配置参考。
- [LeRobot Dataset v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)：episode、媒体和 metadata 数据组织。
- [Ego4D Access](https://ego4d-data.org/docs/start-here/) 与 [Ego4D CLI](https://ego4d-data.org/docs/CLI/)：许可、凭据和筛选下载流程。
- [Ego4D FHO](https://ego4d-data.org/docs/benchmarks/hands-and-objects/)：手物交互标注定义。
- [Ego-Exo4D Getting Started](https://docs.ego-exo4d-data.org/getting-started/) 与 [Download](https://docs.ego-exo4d-data.org/download/)：parts、benchmarks、views、splits、UID 下载与体量。
- [EPIC-KITCHENS](https://epic-kitchens.github.io/2025)：可选厨房 Ego 数据及其许可信息。

## 20. 最终建议

立即实施时，以“现有 fixed-base 10D 合同 + 人类 Ego 场景挖掘 + Isaac 专家动作 + RLInf π0.5 LoRA SFT”为唯一主线。先用 Reach/Push 证明数据、合同、训练、闭环和 artifact 的端到端正确性，再决定是否做 DAgger/PPO。

移动操作只在 WBC 独立过门禁后增加 13D 高层合同；真机只在 22D 低层、安全协议、标定、shadow mode 全部完成后进入。这个顺序把最大不确定性逐级隔离，也保留了从 simulation 到 sim-to-real 的清晰升级路径。
