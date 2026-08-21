# VLA × WBC 移动操作：整体数据流与控制流

> 状态：架构设计，尚未实现  
> 日期：2026-08-08  
> 示例任务：“移动到指定位置，对准目标并抓取物体”  
> 适用契约：`berkeley_whole_body_v1`

## 1. 结论

当前设计通过一个**任务监督器 + 命令桥**把 VLA 和 WBC 组合起来：

- VLA 根据 RGB-D、语言和机器人状态输出未来一段时间的 `10D` 双臂关节目标；
- 导航器根据目标位置和机器人定位输出 `3D` 基座速度；
- 任务监督器根据当前阶段选择哪一路命令有效；
- 命令桥把二者合成当前时刻的 `13D` WBC command；
- WBC 每 20 ms 读取 85D observation，输出 22D 全身关节目标；
- IMU 和关节编码器持续闭环反馈，VLA 不直接控制电机，也不承担站立平衡。

核心表达式：

```text
VLA:        RGB-D + language + arm state
              -> arm_action_chunk[T, 10]

Navigation: goal pose + robot localization + local obstacles
              -> base_twist_ref[3] = [vx, vy, wz]

Bridge at time t:
    wbc_command[t] = concat(
        base_twist_ref[t],       # 3D
        arm_q_ref_abs[t],        # 10D
    )                            # 共 13D

WBC:
    observation[85] -> actor -> joint_target[22]
```

普通“抓取”目前有硬件边界：Berkeley Lite 当前 hand 是 fixed link，没有开合关节，10D 也不含 gripper。现有系统能做 Reach、Push、Hook/Carry 或经过物理验证的双臂 Pinch；普通 pick-and-place 只有在加入真实夹爪和独立 gripper command/feedback 后才成立。

## 2. 整体数据流图

```mermaid
flowchart LR
    subgraph TaskInput["任务与环境输入"]
        LANG["语言任务<br/>去桌前拿红色物体"]
        CAM["胸部 RGB-D<br/>图像 + 深度 + 时间戳"]
        MAP["定位 / 地图 / 障碍物<br/>T_map_base"]
        SENS["本体传感器<br/>IMU + 22D q/qd"]
    end

    subgraph SlowLayer["慢层：任务与动作决策"]
        PER["目标检测 / 场景状态<br/>目标可见性、目标位姿"]
        VLA["VLA / WAM<br/>异步推理"]
        NAV["局部导航器<br/>目标位姿 → 3D base twist"]
        SUP["任务监督器<br/>阶段、来源选择、有效性门"]
    end

    subgraph CommandLayer["命令桥与安全层"]
        ABUF["VLA action chunk buffer<br/>[T,10], 20 Hz knots"]
        NBUF["导航命令 buffer<br/>[vx,vy,wz]"]
        BRIDGE["时间对齐与重采样<br/>限位、限速、插值、stale 检查"]
        CMD["当前 13D WBC command<br/>3D base + 10D arms"]
        GRCMD["可选 gripper command<br/>独立通道；当前硬件不存在"]
    end

    subgraph FastLayer["快层：稳定控制"]
        OBS["Observation assembler<br/>13D command + 本体状态 → 85D"]
        WBC["冻结 WBC Actor<br/>85D → 22D, 50 Hz"]
        SERVO["关节 PD / 电机伺服<br/>200 Hz sim / 250 Hz real"]
        ROBOT["Berkeley Humanoid Lite"]
    end

    subgraph Feedback["任务反馈"]
        METRIC["稳定性与跟踪指标<br/>跌倒、误差、接触、deadline"]
        SUCCESS["任务判定<br/>到达 / Reach / Push / 可选 Grasp"]
    end

    LANG --> SUP
    LANG --> VLA
    CAM --> PER --> VLA
    PER --> NAV
    MAP --> NAV
    SENS --> VLA
    SENS --> OBS

    VLA -->|"10D arm chunk"| ABUF
    NAV -->|"3D base twist"| NBUF
    SUP -->|"phase + source mask"| BRIDGE
    ABUF --> BRIDGE
    NBUF --> BRIDGE
    BRIDGE --> CMD --> OBS --> WBC --> SERVO --> ROBOT
    VLA -. open/close；仅新增真实夹爪后 .-> GRCMD
    GRCMD -.-> ROBOT

    ROBOT -->|"IMU / encoder feedback"| SENS
    ROBOT --> CAM
    ROBOT --> METRIC --> SUP
    ROBOT --> SUCCESS --> SUP
    SUCCESS -->|"VLA task reward / replan"| VLA

    classDef measured fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef decision fill:#ffedd5,stroke:#ea580c,color:#431407;
    classDef safety fill:#ede9fe,stroke:#7c3aed,color:#2e1065;
    classDef control fill:#dcfce7,stroke:#16a34a,color:#052e16;
    classDef optional fill:#f3f4f6,stroke:#6b7280,color:#111827,stroke-dasharray:5 5;
    class CAM,MAP,SENS measured;
    class LANG,PER,VLA,NAV,SUP decision;
    class ABUF,NBUF,BRIDGE,CMD safety;
    class OBS,WBC,SERVO,ROBOT,METRIC,SUCCESS control;
    class GRCMD optional;
```

图例：

| 颜色/线型 | 含义 |
|---|---|
| 蓝色 | 真实或仿真传感器/定位输入 |
| 橙色 | 慢层感知、任务和动作决策 |
| 紫色 | 命令缓存、仲裁、时间对齐和安全处理 |
| 绿色 | WBC 快速反馈控制与任务反馈 |
| 灰色虚线 | 当前尚不存在的真实夹爪扩展 |

### 2.1 数据流中最重要的边界

1. VLA 的 10D 是“希望双臂去哪里”，不是电机命令。
2. 导航器的 3D 是“希望基座怎样运动”，不是腿部关节命令。
3. 只有 WBC 可以同时产生双臂和双腿的 22D 关节目标。
4. supervisor 可以拒绝、减速或保持命令，但不生成关节级动作。
5. WBC 不读取图像、语言和物体位姿；它只负责稳定性和命令跟踪。
6. VLA 不等待每个 WBC tick。VLA 异步更新 chunk，WBC 始终以 50 Hz 运行。

## 3. 当前 85D WBC 输入如何组合 VLA 输出

每个 50 Hz WBC tick，observation assembler 构造：

```text
obs_actor = [
    base_velocity_command,        # 3D，导航器/VLA 经 supervisor 选定
    base_angular_velocity,        # 3D，IMU
    projected_gravity,            # 3D，由 IMU 姿态派生
    joint_position_relative,      # 22D，编码器/仿真
    joint_velocity,               # 22D，编码器/仿真
    previous_action,              # 22D，WBC runtime 内存
    arm_joint_reference_relative, # 10D，来自 VLA chunk 当前插值点
]                               # 共 85D
```

其中：

```text
arm_joint_reference_relative[t]
    = interpolate(VLA_chunk, monotonic_time=t)
    - arm_q_default
```

VLA 输出 `[T,10]`，但 WBC 单次 observation 只接收当前时刻的一行 10D。未来 chunk 点留在 bridge buffer 中，不进入 actor，避免 WBC 变成开环 chunk controller。

### 3.1 推荐的消息契约

VLA 双臂 chunk：

```text
ArmReferenceChunk {
    contract_version
    sequence_id
    produced_at_monotonic
    knot_dt = 0.05 s
    valid_until
    q_arm_ref_abs[T, 10] float32 rad
}
```

导航命令：

```text
BaseTwistCommand {
    contract_version
    sequence_id
    produced_at_monotonic
    valid_until
    vx, vy       float32 m/s
    wz           float32 rad/s
}
```

WBC 当前命令：

```text
WholeBodyCommand {
    contract_version = berkeley_whole_body_v1
    sequence_id
    evaluated_at_monotonic
    phase
    source_mask
    base_twist_ref[3]
    arm_q_ref_abs[10]
}
```

`source_mask` 只用于审计和 supervisor，不能进入 actor 形成对某个 VLA 名称的依赖。

## 4. 控制流图：移动到目标并操作

```mermaid
flowchart TD
    INIT["INIT<br/>模型、传感器、契约、时间同步自检"]
    STAND["STAND<br/>base=0；双臂连续对齐安全姿态"]
    PERCEIVE["PERCEIVE / LOCALIZE<br/>确认目标、机器人位姿和路径有效"]
    NAVIGATE["NAVIGATE<br/>导航器控制 base；双臂保持 carry pose"]
    ALIGN["PREGRASP ALIGN<br/>低速对准；VLA 开始输出 pregrasp arm chunk"]
    REACH["REACH<br/>base=0 或严格限速；WBC 跟踪 10D 双臂参考"]
    CONTACT["CONTACT / TASK ACTION<br/>当前：Reach、Push、Hook、Pinch"]
    GRASP["GRASP<br/>仅新增真实夹爪 command + feedback 后启用"]
    VERIFY["VERIFY<br/>视觉/接触/物体运动验证，不以一次接触冒充成功"]
    RETRACT["RETRACT / CARRY<br/>双臂进入携带姿态；导航速度按伸臂程度限幅"]
    COMPLETE["TASK COMPLETE<br/>完成或进入后续 PLACE"]
    HOLD["HOLD / REPLAN<br/>base 平滑归零；双臂保持安全参考"]
    FAULT["FAULT<br/>WBC/状态 stale、跌倒或硬件错误 → damping/estop"]

    INIT -->|"self-check pass"| STAND
    STAND -->|"收到任务"| PERCEIVE
    PERCEIVE -->|"目标与路径有效"| NAVIGATE
    PERCEIVE -->|"目标不确定"| HOLD
    NAVIGATE -->|"进入 approach 区域且目标可见"| ALIGN
    NAVIGATE -->|"目标丢失/路径无效"| HOLD
    ALIGN -->|"基座位姿与手臂工作空间对齐"| REACH
    ALIGN -->|"对准超时"| HOLD
    REACH -->|"手到达接触前区域"| CONTACT
    REACH -->|"目标移动或不可达"| HOLD
    CONTACT -->|"固定手任务"| VERIFY
    CONTACT -. 存在真实夹爪 .-> GRASP
    GRASP --> VERIFY
    VERIFY -->|"任务物理条件成立"| RETRACT
    VERIFY -->|"可安全重试且未超限"| ALIGN
    VERIFY -->|"重试耗尽/目标丢失"| HOLD
    RETRACT -->|"物体/任务状态保持"| COMPLETE
    RETRACT -->|"物体丢失"| HOLD
    HOLD -->|"重新定位和规划成功"| PERCEIVE
    HOLD -->|"人工取消"| STAND

    INIT -->|"critical failure"| FAULT
    STAND -->|"critical failure"| FAULT
    PERCEIVE -->|"critical failure"| FAULT
    NAVIGATE -->|"critical failure"| FAULT
    ALIGN -->|"critical failure"| FAULT
    REACH -->|"critical failure"| FAULT
    CONTACT -->|"critical failure"| FAULT
    VERIFY -->|"critical failure"| FAULT
    RETRACT -->|"critical failure"| FAULT

    classDef normal fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef active fill:#dcfce7,stroke:#16a34a,color:#052e16;
    classDef recovery fill:#ffedd5,stroke:#ea580c,color:#431407;
    classDef fault fill:#fee2e2,stroke:#dc2626,color:#450a0a;
    classDef optional fill:#f3f4f6,stroke:#6b7280,color:#111827,stroke-dasharray:5 5;
    class INIT,STAND,PERCEIVE normal;
    class NAVIGATE,ALIGN,REACH,CONTACT,VERIFY,RETRACT,COMPLETE active;
    class HOLD recovery;
    class FAULT fault;
    class GRASP optional;
```

### 4.1 各阶段的命令来源

| 阶段 | 3D base command | 10D arm reference | 速度/安全策略 |
|---|---|---|---|
| `STAND` | `[0,0,0]` | 当前姿态连续过渡到 safe pose | 禁止 VLA 直接激活 |
| `PERCEIVE` | `[0,0,0]`，必要时仅允许受控扫描转向 | safe pose | 目标/定位不确定时不移动 |
| `NAVIGATE` | local planner | carry pose，不使用任意 VLA 挥臂 | 正常导航上限 |
| `ALIGN` | local planner 的低速模式 | VLA pregrasp chunk | 随伸臂程度降低 `vx/vy/wz` 上限 |
| `REACH` | 默认 0；确有训练覆盖时允许微速 | VLA reach chunk | 严格 joint/rate/collision envelope |
| `CONTACT` | 0 | VLA contact/push/hook chunk | 监控接触和 base stability |
| `GRASP` | 0 | VLA arm hold + 独立 gripper cmd | 当前硬件不支持 |
| `VERIFY` | 0 | 保持最后安全参考 | 不因单次接触直接成功 |
| `RETRACT/CARRY` | 先 0，物体稳定后由 planner 恢复 | carry pose | payload/伸臂条件化限速 |
| `HOLD` | 平滑衰减到 0 | 保持当前或回 safe pose | 等待 replan，不等待时停掉 WBC |
| `FAULT` | 不再采用普通 command | 不再采用 VLA reference | damping/estop 路径 |

## 5. 快慢控制环如何同时运行

```mermaid
sequenceDiagram
    participant Camera as RGB-D / Localization
    participant VLA as VLA + Navigation
    participant Supervisor as Supervisor + Bridge
    participant WBC as WBC Actor 50 Hz
    participant Servo as Servo 200/250 Hz
    participant Robot as Robot + Sensors

    Robot->>Camera: image, depth, robot pose
    Robot->>WBC: IMU, q, qd
    Camera->>VLA: timestamped task observation
    VLA-->>Supervisor: async arm chunk[T,10] + base command

    loop every 20 ms
        Supervisor->>Supervisor: validate timestamp, phase, limits; interpolate current 13D command
        Supervisor->>WBC: current 3D base + 10D arm reference
        Robot->>WBC: latest proprioception
        WBC->>Servo: 22D joint targets
    end

    loop every 4-5 ms
        Servo->>Robot: PD/motor update
        Robot-->>Servo: encoder/IMU feedback
    end

    alt VLA result late but old chunk still valid
        Supervisor->>WBC: continue valid interpolated reference
    else VLA/base command stale
        Supervisor->>WBC: base ramp to zero + arms hold/safe pose
    else WBC/proprioception stale
        Supervisor->>Servo: leave normal policy path; damping/fault
    end
```

稳定性的关键不是让 VLA 推理得和电机一样快，而是**任何 VLA 推理都不能阻塞 WBC tick**。现有约 1.14 s 的 VLA 推理延迟远大于 250 ms execution horizon，因此当前还不满足真机 active 操作的 freshness gate；仿真可以验证异步 buffer 和 HOLD，但不能由此宣称真机实时性已解决。

## 6. 示例：移动到桌前操作红色物体

### Step 1：任务解析和目标确认

输入：

```text
language = “移动到桌前，操作红色物体”
RGB-D = 当前胸部相机帧
T_map_base = 定位系统给出的机器人位姿
```

输出：

- 目标物体/操作区域位姿；
- 一个可导航的 approach pose，而不是直接把物体中心当 base goal；
- 任务阶段切换到 `NAVIGATE`。

### Step 2：导航

local planner 根据 `T_map_base`、approach pose 和障碍物产生：

```text
base_twist_ref = [0.40, 0.00, 0.15]
arm_q_ref_abs  = carry_pose[10]
```

bridge 合成 13D，WBC 用 22 个关节执行行走并维持 carry pose。此阶段不让 VLA 随意伸手，避免高速行走时改变质心和碰撞包络。

### Step 3：预抓取对准

进入 approach 区域后降低速度，例如：

```text
base_twist_ref = [0.08, -0.03, 0.05]
arm_q_ref_abs  = VLA pregrasp chunk 当前点
```

WBC 在移动基座的同时跟踪手臂参考。如果手臂伸展造成倾斜，WBC 可以用髋、膝和踝做平衡补偿；supervisor 同时根据 arm extension 限制基座速度。

### Step 4：Reach / Contact

对准完成后：

```text
base_twist_ref = [0,0,0]
arm_q_ref_abs  = VLA reach/contact chunk 当前点
```

WBC 继续稳定站立并移动手臂。目标移动、命令不可达、碰撞预测失败或 chunk stale 时，进入 `HOLD/REPLAN`，而不是盲目执行剩余 chunk。

### Step 5：任务动作和验证

当前硬件可定义：

- `Reach`：指定 hand 在目标半径内连续保持；
- `Push`：物体真实移动到目标区域；
- `Hook/Carry`：固定手与匹配把手形成有效几何约束并保持；
- `Bimanual Pinch`：双手真实接触和物体相对位姿稳定。

普通夹爪抓取需要新增：

```text
gripper_cmd       # open/close 或目标开度
gripper_position  # 编码器反馈
gripper_current/contact  # 至少一种可验证夹持状态
```

`grasp_success` 不能只用“发生一次接触”。至少应要求物体离开支撑面或按任务移动、物体相对手位姿在窗口内稳定、无非法碰撞，并持续若干控制步。

## 7. 稳定性由哪一层保证

| 风险 | 负责层 | 处理方式 |
|---|---|---|
| VLA 输出超限关节角 | bridge | hard joint limit + safe envelope |
| VLA chunk 跳变 | bridge | velocity/acceleration limit + time interpolation |
| 导航速度与伸臂冲突 | supervisor | 按 phase、arm extension、payload 条件化限速 |
| 机器人倾斜/受扰 | WBC | 50 Hz IMU/proprioceptive feedback，全身补偿 |
| VLA 推理延迟 | buffer/supervisor | 异步 chunk、valid-until、HOLD |
| WBC inference 漏 tick | runtime/servo | 短时 hold last target，连续超时进入 fault |
| 目标丢失或路径失效 | supervisor | 停止新动作，HOLD 后重新感知/规划 |
| 普通抓取无硬件支持 | task gate | 不注册/不宣称 grasp success |
| 跌倒、NaN、通信故障 | safety runtime | damping/estop，不由 task policy 恢复 |

WBC 的 RL reward 只保证训练分布内的稳定和 13D command tracking；supervisor 的硬限位、stale 处理、状态机和急停不能被 reward 替代。

## 8. WBC RL 与 VLA RL 的职责分离

### 8.1 WBC 训练

WBC 不使用图像和物体 reward。它使用合成/回放的 13D command，优化：

- 3D base velocity tracking；
- 10D arm joint reference tracking；
- upright、foot contact、smoothness、energy 和 safety。

具体公式见 `docs/design/berkeley_humanoid_lite_rlinf_wbc_design.md` 第 9 节。

### 8.2 VLA/WAM 训练

WBC 验收并冻结后，VLA 才通过完整任务获得 task-level reward，例如：

- approach pose 距离/朝向进展；
- pregrasp hand-object alignment；
- Reach/Push/Hook/Pinch 的真实物理成功；
- 新增夹爪后的 verified grasp/lift/carry；
- time、非法碰撞、supervisor reject 和 command clipping penalty。

VLA reward 不能修改 WBC 的 actor weights。一个 VLA execution horizon 内，环境聚合 WBC 50 Hz 物理结果后返回给 VLA；期间发生 terminal 必须立即 mask 后续 chunk 点。

## 9. 必需的新能力和当前缺口

| 能力 | 当前状态 | 实现前置条件 |
|---|---|---|
| 13D WBC command | 设计完成，未实现 | WBC task、bridge、contract test |
| 10D VLA arm chunk | 已有固定基座路径 | 接入移动 task、时间戳和 stale gate |
| 3D local navigation | 仓库内无完整导航栈 | 定位、地图/局部障碍物、local planner |
| 移动 RGB-D 感知 | 固定基座任务已有胸部 RGB-D | 运动模糊、标定、timestamp、遮挡验证 |
| 22D 真机 feedback/control | 当前低层只有 12D 腿 | 上肢 CAN/encoder、协议 v2、校准 |
| 固定手 Reach/Push | 已有任务基础 | 扩展为移动基座并重新做可达性 gate |
| 普通抓取 | 不支持 | 真实夹爪、碰撞、驱动、反馈和任务定义 |
| HOLD/FAULT supervisor | 设计存在，未实现 | 独立 runtime 与 fault injection tests |

不要用以下方式伪造缺失能力：

- 物体接触后自动 attach/weld；
- 隐藏吸附力；
- 将 hand 靠近物体直接判定普通 grasp；
- 在没有定位输入时假设全局 goal 已知；
- VLA stale 时暂停整个 simulator，从而掩盖实时性问题。

## 10. 最小实施顺序

1. 在纯仿真中实现 13D command bridge 和 phase/source mask，不接 VLA。
2. 用 scripted 3D base + 10D arm trace 验证数据流、50 Hz 插值和 HOLD。
3. 接入冻结 WBC，完成移动 + carry pose + pregrasp 的无物体测试。
4. 接入现有 VLA 10D chunk，只做移动 Reach；导航仍用确定性 local planner。
5. 加 Push/Hook/Pinch 中一种与 fixed hand 物理相符的任务。
6. 冻结完整数据流和控制流后，再用 RLInf 做 VLA task-level RL。
7. 只有新增并验证真实夹爪后，才注册普通 grasp/pick-and-place。
8. 最后独立推进 22D 真机协议和硬件 gate。

该顺序不要求第一版让 VLA 同时学习导航、双臂、抓取和平衡。先让确定性导航器和冻结 WBC 提供稳定环境，VLA 只解决它擅长的视觉语义与局部操作动作。

## 11. 验收与故障注入

至少覆盖：

- 13D command 每维 pulse 与 85D observation exact order；
- VLA chunk sequence id 重复、乱序、超时和非有限值；
- 20 Hz knot 到 50 Hz WBC reference 的离线 golden trace；
- 导航命令 stale、目标丢失和定位跳变；
- arm extension 下 base speed limit；
- `NAVIGATE → ALIGN → REACH → VERIFY` 正常路径；
- 每个 active state 到 `HOLD` 和 `FAULT` 的转换；
- VLA 推理阻塞时 WBC 仍维持 50 Hz；
- WBC miss 1 tick、连续 miss 和 proprioception stale；
- 失败原因区分为 perception、navigation、VLA、WBC、physics、supervisor reject；
- 当前 fixed hand 环境不能报告普通 gripper grasp success。

只有数据流 pulse、控制流状态转换、WBC 稳定性和任务物理成功四类 gate 同时通过，才能称为完整移动操作闭环。
