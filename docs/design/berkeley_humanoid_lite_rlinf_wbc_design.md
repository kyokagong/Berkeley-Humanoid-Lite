# Berkeley Humanoid Lite × RLInf 学习型 Whole-Body Control 设计方案

> 状态：v1 已实现并完成 RSL-RL reference 训练、选模和导出；当前候选未通过 production gate，实测记录见 `berkeley_humanoid_lite_wbc_training_report.md`  
> 日期：2026-08-07  
> 更新：2026-08-08，冻结 v1 reward 初始公式并按 50 Hz 修正 PPO 时间尺度  
> 目标平台：Berkeley Humanoid Lite，Isaac Lab 5.1 代际环境，RLInf 训练系统  
> 文档目录按任务要求使用 `docs/desgins/`；仓库现有历史资料仍位于 `docs/design/` 与 `docs/plans/`。

## 1. 结论先行

本项目应训练的不是“另一个仅走路的 22 关节策略”，而是一个**快速、可被上层动作块驱动、同时稳定基座并跟踪双臂参考的学习型 WBC**。

第一版建议冻结如下分层：

```text
慢层：VLA / WAM / 导航器
  - 视觉、语言、任务决策、物体交互规划
  - 20 Hz 语义动作序列
  - 输出：10D 双臂绝对关节参考 + 3D 基座速度参考
                       |
                       v
命令桥与安全监督器
  - 时间戳、关节限位、速率/加速度限制、插值、超时和状态机
  - 将 20 Hz 上层参考重采样为 50 Hz WBC 参考
                       |
                       v
快层：RL WBC（本文训练对象）
  - 50 Hz，小型 MLP，单步动作，不输出 action chunk
  - 输入：本体状态 + 13D 上层参考 + 上一动作
  - 输出：22D 全身关节位置目标偏移
                       |
                       v
关节伺服 / 电机环
  - 仿真 200 Hz；真机当前 C++ 控制循环配置为 250 Hz
  - 保持最新 WBC 目标并执行 PD/隐式执行器控制
```

核心选择如下：

1. **WBC v1 命令空间采用 13D**：`[vx, vy, wz] + 10D arm_joint_target`。它直接复用仓库已经冻结的 10D 双臂绝对关节动作契约，不在第一版引入双手 SE(3)、动作模式切换或复杂蒸馏。
2. **WBC actor 输入为 85D，输出为 22D**。85D 保留现有 humanoid locomotion 的 75D 顺序，在末尾追加 10D 双臂相对参考；critic 可用 88D，在末尾再增加仿真特权基座线速度。
3. **WBC 采用 PPO，不采用 GRPO，也不输出 action chunk**。动作块属于慢层 VLA；把 chunk 引入 50 Hz WBC 会增加延迟、终止掩码和安全复杂度，却没有明确收益。
4. **RLInf 是目标训练器，但现有 RSL-RL 训练路径必须作为数值和吞吐基线**。同一个 Isaac Lab 环境先验证 RSL-RL，再接 RLInf 的 MLP PPO；只有 RLInf 在语义、收敛和吞吐门槛上通过，才进行正式 RLInf WBC 训练。这不是维护两套环境，而是用已有可靠路径审计新增训练系统。
5. **第一版只训练 WBC，不与 VLA 联合更新**。先用合成/回放的平滑上肢参考训练 WBC，冻结并验收后，再让 RLInf 中的 VLA 通过 WBC 与环境交互。否则上下两层同时变化会造成非平稳性和无法归因的失败。
6. **当前真机链路不具备 22 关节 WBC 上机条件**。低层 C++ 常量、UDP 状态和命令仍是 12 关节，上肢 CAN 初始化被注释；仿真训练完成不代表真机部署完成。

推荐任务 ID：

```text
Tracking-Berkeley-Humanoid-Lite-WholeBody-v0
```

推荐分两阶段理解“结合 RLInf”：

- 当前阶段：用 RLInf 的 Isaac Lab + MLP PPO 能力训练和审计 WBC；
- 下一阶段：冻结该 WBC，在 RLInf 内对 VLA/OpenPI/LingBot 做任务级强化学习，形成真正的慢层—快层闭环。

## 2. 术语和边界

### 2.1 本文所说的 WBC

本文的 WBC 是 learned whole-body policy：策略读取全身本体状态和上层命令，直接生成 22 个关节位置目标。它与传统基于动力学模型、接触约束和 QP 的 WBC 不同。

为避免能力误读，第一版 WBC 保证的是：

- 跟踪基座平面速度；
- 在站立、行走和转向时跟踪双臂关节参考；
- 通过全身关节协同维持平衡；
- 对训练覆盖范围内的动力学变化、外力和命令变化具有鲁棒性；
- 所有电机命令只能经过快层策略和安全监督器。

它不自动保证：

- 任意手部笛卡尔位姿都运动学可达；
- 精确接触力、抓取力或双臂闭链约束；
- 未建模碰撞下的绝对安全；
- 在未补齐真机 22 关节协议前直接上机。

如果以后需要严格的手部位姿、接触和力约束，可以在 v2 增加 task-space command，或让经典优化控制器承担局部约束；第一版无需同时解决。

### 2.2 RLInf 的角色

RLInf 是训练、rollout、资源编排、轨迹和大模型强化学习基础设施，不是 50 Hz 真机运行时的必需依赖。部署时应导出轻量 actor，由独立 WBC runtime 加载；不把 Ray、训练 worker、critic 或 VLA 服务带进电机控制环。

### 2.3 WAM

本文把 WAM 视为与 VLA 同一层级的“慢层动作模型/决策模型”。无论上层模型具体采用 VLA、WAM、导航器还是规则规划器，WBC 只接受冻结的 13D 命令，不依赖图像、语言 token 或特定模型内部状态。

## 3. 现状审计：已有能力与真实缺口

### 3.1 现有 humanoid locomotion 策略

当前 `Velocity-Berkeley-Humanoid-Lite-v0` 已经具备很好的 WBC 起点：

- 使用完整 22 关节 Berkeley Humanoid Lite；
- 物理步长 `0.005 s`，即 200 Hz；
- `decimation=8`，策略频率 25 Hz；
- actor 观测 75D，critic 比 actor 多 3D 基座线速度；
- 动作为 22D `JointPositionActionCfg`，统一 scale 为 `0.25`；
- PPO MLP 为 `[256, 128, 128]`、ELU、标量高斯方差；
- 已有速度跟踪、足端腾空、足滑、姿态、力矩、加速度、动作变化和非法接触等奖励。

当前 actor 观测顺序为：

| 段 | 维度 | 累计范围 |
|---|---:|---:|
| 基座速度命令 `[vx, vy, wz]` | 3 | 0:3 |
| 基座角速度 | 3 | 3:6 |
| 投影重力 | 3 | 6:9 |
| 22D 相对关节位置 | 22 | 9:31 |
| 22D 相对关节速度 | 22 | 31:53 |
| 22D 上一动作 | 22 | 53:75 |

但它还不是本文需要的 WBC，原因是：

- 上肢没有可跟踪的任务命令；
- 肩、肘奖励把上肢压回默认姿态；
- 全部关节共用 `0.25` action scale；
- 25 Hz 尚未验证对上肢小动作和快速扰动是否足够；
- 22D 输出只表示“策略控制了所有关节”，不表示“策略能接受并完成全身动作参考”。

### 3.2 现有固定基座 VLA/机械臂链路

仓库已有可复用的上肢契约：

- 双臂共 10D，左右各 5 个关节；
- 动作为绝对关节位置，单位 rad；
- 固定顺序来自 `HUMANOID_LITE_ARM_JOINTS`；
- 仿真物理频率 200 Hz，控制和数据频率 20 Hz；
- 每个上层控制步最大关节变化 `0.08 rad`；
- LingBot 当前 model chunk 为 50 步，execution horizon 为 5 步；
- OpenPI 方案使用 10 步 model horizon、5 步 execution horizon。

10D 冻结顺序为：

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

现有 VLA 任务是固定基座 Reach/Push。历史验收显示 Reach 的旧 16 个目标中有 3 个在固定基座、5 自由度手臂条件下不可达，其理论上限恰好为 13/16。移动基座和全身协同确实可能扩大工作空间，但 WBC 不能替代目标可达性、路径碰撞和导航审计；未来移动 Reach 需要重新生成带安全裕量的评测目标，不能继续把旧固定基座 gate 当主验收集。

### 3.3 本地 RLInf 能力

本地 `/data/kk/RLinf` 已包含：

- Isaac Lab 环境桥接与子进程环境；
- PPO/GRPO、MLP policy、value head 和 action chunk 相关能力；
- Berkeley Reach wrapper、数据加载和 OpenPI/LingBot 相关接入；
- 处理 chunk terminal mask、success/info 语义的 Berkeley 工作；
- 可参考的 Franka MLP PPO 配置。

当前仍缺：

- Berkeley 13D WBC command 的环境 wrapper；
- 85D actor / 88D critic 与 22D action 的冻结契约；
- WBC 专用 MLP PPO 配置；
- 与现有 RSL-RL 完全对齐的 action distribution、GAE、done/bootstrap 和奖励聚合验收；
- RLInf 子进程桥在 4096 个小型并行环境上的吞吐基准。

RLInf 论文和公开性能数据主要证明其在异构、大模型、VLA 工作负载上的价值，不能外推为“小 MLP + 4096 Isaac 环境一定比进程内 RSL-RL 快”。因此必须实测。

### 3.4 Isaac Lab 可复用参考

本地 Isaac Lab 已包含 Digit loco-manipulation tracking 环境，组合了：

- 基座速度命令；
- 左右末端位姿命令；
- 全身关节动作；
- locomotion 奖励和末端跟踪奖励；
- 手部外力扰动。

它证明“速度 + 上肢命令 -> 单个全身 RL policy”是 Isaac Lab 原生支持的设计形态。但 Berkeley Lite 当前每臂只有 5 自由度，且 VLA 已冻结为 10D 关节空间动作；直接照搬双手 6D pose 命令会增加不可达姿态、IK 歧义和契约转换。因此 v1 只借鉴架构，不照搬命令空间。

Isaac Lab 当前没有可直接使用的通用“多关节参考 CommandTerm”。v1 只需增加一个小型 `ArmJointPositionCommand`，负责采样和发布平滑 10D 参考；不需要新控制器框架。

### 3.5 真机链路缺口

当前低层实现是明确的 12 关节 biped 路径：

- `N_JOINTS=12`、`N_DOF=12`；
- `N_LOWLEVEL_COMMANDS=12`；
- UDP 状态只包含 12D 位置和 12D 速度；
- 22 关节 enum 和 10 个上肢 MotorController 初始化被注释；
- Python `robot/humanoid.py` 中上肢总线/关节同样没有处于可运行状态；
- C++ 有 action delay 检测 TODO；
- 当前策略配置指向 biped，而非 full humanoid WBC。

所以项目必须把“Isaac 仿真 WBC”“MuJoCo sim2sim”“22 关节无动力台架”“真机承重运行”视为四个不同 gate，不能跨级宣布完成。

### 3.6 资产与碰撞缺口

当前 humanoid articulation 的 `enabled_self_collisions=False`。上肢开始大范围运动后，手臂—躯干、左右臂、手臂—腿部自碰撞不再是可以忽略的问题。第一版训练可以先限制在经审计的安全关节包络内，但进入移动操作和真机之前必须完成：

- 碰撞几何覆盖检查；
- 自碰撞 pair 检查和性能评估；
- 命令包络中的最小距离统计；
- Isaac 与 MuJoCo 碰撞体一致性检查。

## 4. 目标、非目标与成功定义

### 4.1 v1 目标

1. 新增一个无相机、无物体、纯本体感知的 Berkeley WholeBody tracking task。
2. 用一个 22D policy 同时完成平面速度和 10D 双臂关节参考跟踪。
3. 建立 RSL-RL 参考训练与 RLInf MLP PPO 目标训练的等价性门槛。
4. 形成可独立加载的 ONNX/JIT actor 和版本化 manifest。
5. 在 Isaac 与 MuJoCo 中验证同一观测、动作、时序和安全行为。
6. 给后续 VLA over WBC 的 RLInf task-level RL 提供稳定、冻结的快层环境。

### 4.2 v1 非目标

- 不训练视觉或语言编码器；
- 不把 VLA 和 WBC 从随机初始化开始端到端联合训练；
- 不做精细手部姿态、抓取力或触觉控制；
- 不加入多模式 HOVER 蒸馏、skill router 或 mixture-of-experts；
- 不在 WBC 中输出时间动作块；
- 不把当前固定基座 VLA 成功率直接当移动操作成功率；
- 不在本设计任务中启动训练、CAN、电机、IMU、遥操作或真机控制命令。

### 4.3 完成定义

只有同时满足以下条件，才能称为“RLInf WBC v1 训练完成”：

1. 冻结契约测试通过，所有 shape、顺序、单位和频率可从 manifest 审计；
2. RSL-RL 参考策略在匹配环境中通过学习和鲁棒性 gate；
3. RLInf 对相同环境的 step/done/reward/logprob/GAE 语义通过脉冲测试；
4. RLInf 训练至少 3 个 seed，并达到本文的相对性能门槛；
5. 独立进程加载导出 actor，在 Isaac 回放结果与训练 actor 一致；
6. 同一 actor 在 MuJoCo 中通过 sim2sim gate；
7. 未声称真机可用，除非第 15 节的硬件门全部独立完成。

## 5. 总体架构

```mermaid
flowchart TD
    V["VLA / WAM<br/>图像、语言、任务状态"] -->|"20 Hz, 10D 双臂 action chunk"| B["Command Bridge"]
    N["导航器 / 任务监督器"] -->|"3D 基座速度参考"| B
    B -->|"限位、平滑、时间戳、重采样"| S["Safety Supervisor"]
    S -->|"50 Hz, 13D command"| W["RL WBC actor<br/>85D -> MLP -> 22D"]
    P["IMU + 22D q/qd + 上一动作"] --> W
    W -->|"22D 关节目标"| L["PD / 低层伺服"]
    L --> R["Berkeley Humanoid Lite"]
    R --> P
    S -->|"stale / fall / fault"| F["hold / stand / damping / estop"]
```

上层输出不应绕过 WBC 直接写电机。固定基座 VLA 的 10D 动作只是“期望手臂关节参考”，不再被解释为最终执行器命令。

### 5.1 训练架构

```mermaid
flowchart LR
    E["唯一 Isaac Lab WBC env"] --> R["RSL-RL 参考训练"]
    E --> A["RLInf Isaac adapter"]
    A --> P["RLInf MLP PPO"]
    R --> C["语义/学习/吞吐对照"]
    P --> C
    C -->|"通过 gate"| X["冻结并导出 WBC actor"]
    X --> I["Isaac 独立回放"]
    X --> M["MuJoCo sim2sim"]
    X --> H["后续硬件门；默认禁止执行"]
```

只有一个任务环境和一个契约事实源。RSL-RL 与 RLInf 只是两个 trainer，不允许复制奖励、观测或关节顺序。

## 6. 冻结接口契约

### 6.1 版本

建议新增契约版本：

```text
berkeley_whole_body_v1
```

任何以下变化必须升级版本，而不是静默覆盖：

- 关节顺序；
- command/observation/action 维度或顺序；
- 绝对/相对定义；
- 单位；
- action scale/offset；
- 物理、WBC 或上层控制频率；
- 归一化统计；
- 传感器坐标系。

### 6.2 13D 上层命令

线上的 canonical command 为：

| 索引 | 字段 | 单位 | 语义 |
|---:|---|---|---|
| 0 | `base_vx` | m/s | yaw frame 前向速度 |
| 1 | `base_vy` | m/s | yaw frame 侧向速度 |
| 2 | `base_wz` | rad/s | 世界/当前 locomotion 契约一致的偏航角速度 |
| 3:13 | `arm_q_ref_abs` | rad | 10D 双臂绝对关节目标，顺序见 3.2 |

WBC actor 内部不直接消费 absolute arm command，而消费：

```text
arm_q_ref_rel = arm_q_ref_abs - arm_q_default
```

这样它与现有 `joint_pos_rel` 使用相同坐标原点，也使上下层 wire contract 和策略输入 contract 各自清楚。

命令必须同时携带元数据：

- `contract_version`；
- 单调递增 `sequence_id`；
- 单调时钟 `produced_at`；
- `valid_until`；
- source：VLA、导航器、回放、手动测试或 safe-state；
- 可选 action chunk 内各点的相对时间。

元数据不进入 actor 观测，但由 supervisor 校验。

### 6.3 85D actor 观测

v1 保留现有 75D locomotion 顺序，并在末尾追加 10D `arm_q_ref_rel`：

| 索引 | 内容 | 维度 | 实机可得 |
|---:|---|---:|---|
| 0:3 | `[vx_cmd, vy_cmd, wz_cmd]` | 3 | 是 |
| 3:6 | 基座角速度 | 3 | 是，IMU |
| 6:9 | 投影重力 | 3 | 是，IMU 姿态 |
| 9:31 | 22D `joint_pos - default_pos` | 22 | 补齐上肢后是 |
| 31:53 | 22D joint velocity | 22 | 补齐上肢后是 |
| 53:75 | 22D previous normalized action | 22 | 是，runtime 内存 |
| 75:85 | 10D `arm_q_ref_abs - arm_q_default` | 10 | 是，上层命令 |

不把仿真真值基座线速度放入 actor。真机目前没有同等可靠的直接测量，加入会制造 sim-to-real 特权泄漏。

投影重力的传感器来源、IMU frame 转换，以及 10D 目标和编码器实测值的区别，见 `docs/design/wbc_input_sources.md`。

所有 actor 输入必须定义：

- dtype `float32`；
- 逐段 scale；
- clip 范围；
- 噪声只在训练环境中启用；
- NaN/Inf 在 supervisor/runtime 处 fail closed，不能用零值悄悄掩盖。

### 6.4 88D critic 观测

critic 观测为 actor 85D 加末尾 3D 仿真基座线速度，共 88D。若 RLInf 当前 MLP PPO 数据路径不能可靠地携带非对称 critic state，第一轮允许 actor/critic 同用 85D，但必须记录为显式 ablation，不能把 88D 配置写在文件中却没有真正使用。

### 6.5 22D policy action

动作顺序唯一来自：

```python
HUMANOID_LITE_JOINTS = HUMANOID_LITE_ARM_JOINTS + HUMANOID_LITE_LEG_JOINTS
```

即前 10D 为双臂，后 12D 为双腿。策略输出为归一化关节位置目标偏移，不直接输出 torque。

v1 继续使用 Isaac Lab 原生 `JointPositionActionCfg`：

- 腿部复用当前 `scale=0.25`；
- 上肢使用逐关节 scale dict；
- `use_default_offset=True`；
- `preserve_order=True`；
- 归一化动作先 clip，再转换为关节目标；
- 转换后的关节目标再经过硬限位。

上肢 scale 不应拍脑袋统一设为 1.0。应从资产关节限位与经碰撞审计的安全包络计算：

```text
arm_action_scale[j] = min(
    safe_upper[j] - default[j],
    default[j] - safe_lower[j]
)
```

第一版接受以默认位姿为中心的对称安全子空间。只有 VLA 确实需要且碰撞审计通过时，才实现非对称 absolute mapping；这避免第一版新增自定义 action term。

### 6.6 频率和时钟

| 层 | 频率 | 周期 | 说明 |
|---|---:|---:|---|
| Isaac/MuJoCo 物理 | 200 Hz | 5 ms | 现有仿真基线 |
| VLA/WAM 语义动作 | 20 Hz | 50 ms | 现有上肢数据和动作契约 |
| WBC actor | 50 Hz | 20 ms | 推荐 v1；`decimation=4` |
| 真机 C++ 控制循环 | 250 Hz | 4 ms | 当前配置值，以运行配置为准 |

20 Hz 与 50 Hz 不是整数倍关系，不能用“每 N 个 WBC step 更新一次”的计数器模拟。bridge 必须使用单调时间戳，在两个 50 ms 上层 knot 之间按时间插值，并在每个 20 ms WBC tick 求值。仿真训练和真实 runtime 使用同一个数学定义。

推荐 v1 插值：

1. 先对上层 absolute target 做关节限位；
2. 以当前位置/速度为初始边界；
3. 使用限速的三次或 quintic 插值；
4. 逐关节限制速度、加速度，后续在硬件数据上校准 jerk；
5. 任何新 chunk 只能从当前已执行参考连续拼接，不能从旧 chunk 起点重算。

`0.08 rad / 50 ms` 是现有 20 Hz 的单步变化上限，不应直接变成每个 20 ms WBC tick 的变化上限。bridge 应按物理时间换算。

### 6.7 超时语义

初始建议，最终值必须通过延迟测量校准：

| 条件 | supervisor 行为 |
|---|---|
| VLA chunk 尚有效 | 正常插值执行 |
| 新 chunk 短暂迟到，但旧 chunk 仍有有效点 | 继续旧 chunk，记录 late |
| 上肢参考超过 `valid_until` | 双臂限速保持当前安全参考；基座命令线性降到 0 |
| 基座命令超时 | 速度命令降到 0；双臂按有效性独立处理 |
| WBC inference 漏 1 tick | 低层保持上一目标并记录 deadline miss |
| WBC 连续漏 tick 或状态 stale | 切到 stand/hold；达到硬阈值后 damping/fault |
| 非有限观测、版本错、shape 错 | fail closed，不调用 actor |

现有 LingBot 原生推理中位数约 1.14 s，而 execution horizon 5 在 20 Hz 下只有 250 ms。异步 action chunk 能让仿真继续，但该数据仍不满足真机 freshness gate；不能依赖 WBC 掩盖慢层长期陈旧动作。

## 7. Isaac Lab WBC 任务设计

### 7.1 最小文件布局

在 Berkeley 仓库中建议新增：

```text
source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/
└── locomanipulation/
    ├── __init__.py
    └── tracking/
        ├── __init__.py
        ├── mdp/
        │   ├── __init__.py
        │   ├── commands.py       # 唯一必要的新 CommandTerm
        │   └── rewards.py        # 上肢参考跟踪和条件化指标
        └── config/berkeley/
            ├── __init__.py       # Gym 注册
            ├── env_cfg.py        # 继承现有 humanoid env
            └── agents/
                ├── __init__.py
                └── rsl_rl_ppo_cfg.py
```

复用原则：

- scene、contact sensor、物理参数和 reset event 继承当前 locomotion；
- 速度命令、足端、姿态、接触和正则奖励复用当前 velocity MDP；
- 10D 上肢顺序导入现有 manipulation contract；
- 关节动作继续使用 Isaac Lab 原生 action term；
- 不复制机器人资产、关节列表或 VLA clip 函数。

如果 Python configclass 继承允许在一个 `env_cfg.py` 中清楚表达全部覆盖，就不再增加共享 base config。

### 7.2 `ArmJointPositionCommand`

该 command term 的职责只包括：

- 按课程难度采样 10D 安全目标；
- 保存当前参考、下一个目标和插值状态；
- 每个 env step 输出当前 10D absolute reference；
- reset 时从当前/默认姿态连续初始化；
- 暴露 joint error、range bucket、command speed 等日志指标；
- 支持 deterministic seed 和 replay 参考序列。

它不负责：

- 写机器人关节；
- 求 IK；
- 运行 VLA；
- 做图像或任务奖励；
- 管理低层电机故障。

训练初期使用同一 term 的 synthetic 模式；后续评估可使用 replay 模式注入真实 VLA 采集的 action chunks。无需为每个 source 新建 command class。

### 7.3 环境配置变更

从当前 humanoid env 派生时：

1. 将 `decimation` 从 8 改为 4，策略频率从 25 Hz 改为 50 Hz；
2. 保持 `sim.dt=0.005`；
3. observation 末尾追加 `arm_q_ref_rel`；
4. 将 action scale 改为 arms/legs 分组；
5. 删除 `joint_deviation_shoulder` 和 `joint_deviation_elbow`；
6. 增加上肢参考跟踪、静止基座漂移和条件化稳定性奖励；
7. 保留当前 locomotion safety/regularization 奖励；
8. 使用安全上肢 command envelope；
9. 对 50 Hz 重新审计 action-rate、acceleration 和每秒奖励量纲；
10. PLAY 配置关闭 observation corruption 和随机外力，固定少量环境。

不能只把 decimation 改成 4 就假设奖励语义完全不变。当前 Isaac Lab `RewardManager.compute(dt)` 会将每个 term 乘以 `weight * dt`，因此频率翻倍不会简单地让每秒累计奖励翻倍；但 `action_rate` 这类相邻 step 差分、阈值和 reference 变化速度仍会随控制周期改变。实现时必须逐项审计离散定义，并用每秒物理指标比较。

## 8. 命令分布与课程学习

课程目标不是让策略记住几条挥臂轨迹，而是覆盖未来 VLA reference 的速度、幅度、相关性和停顿结构。

### 8.1 W0：50 Hz locomotion parity

- `arm_q_ref_abs = default_arm_q`；
- 保留当前基座速度范围；
- 上肢跟踪奖励启用，但目标恒为默认姿态；
- 不加入 payload、command dropout 或大范围上肢动作。

Gate：在匹配 seed 和训练预算下，50 Hz 策略的速度误差、跌倒率和足滑不能显著差于当前 25 Hz locomotion 基线。该阶段用于隔离“频率变化”本身的影响。

### 8.2 W1：静站上肢跟踪

- 基座速度固定为 0；
- 从小幅单关节、小幅单臂开始；
- 再扩展到一臂多关节与双臂独立参考；
- 使用长 hold、短运动、回默认姿态三类段；
- 目标只来自无碰撞安全包络的中心区域。

Gate：站立 timeout 率、上肢 RMSE、最大过冲、基座漂移和足滑通过。

### 8.3 W2：行走与双臂同时动作

- 联合采样 `[vx, vy, wz]` 和双臂参考；
- 包含站立、直行、侧移、转向和混合速度；
- 包含单臂/双臂、同相/反相、近身/伸展、慢/快参考；
- 独立报告“手臂运动强度 × 步态速度”二维 bucket；
- 逐步扩大上肢和基座命令范围。

课程推进依据不能只看 mean reward。建议满足最近窗口：

- timeout 比例达到阈值；
- arm tracking p95 低于阈值；
- velocity error 没有随 arm speed bucket 急剧恶化；
- joint limit/undesired contact 为零或低于严格阈值。

### 8.4 W3：鲁棒性与 VLA 分布匹配

通过 W0-W2 后再加入：

- 质量、质心、摩擦、关节阻尼、motor strength/gain 随机化；
- IMU、关节位置/速度噪声和小延迟；
- 基座推力；
- 左右手/前臂外力与小 payload；
- 上层 chunk 的 late、短 hold、重复和受控 dropout；
- 从真实 VLA rollout 提取的参考速度、幅度、相关性直方图；
- command envelope 边缘样本，但仍保留碰撞裕量。

不要在策略尚未学会 nominal 联合跟踪前一次性打开全部 randomization。

### 8.5 W4：冻结策略后的移动操作评估

W4 不继续修改 WBC reward。冻结 WBC 后，建立不带学习的移动 Reach/Push 评估：

- 上层给出 10D arm chunk 和基座命令；
- 重新生成动态可达、带碰撞和基座路径裕量的 held-out seeds；
- 分离 WBC 跟踪失败、VLA 决策失败、目标不可达和 supervisor 拒绝；
- 只有该层稳定后才进入 VLA task-level RL。

## 9. 奖励设计

### 9.1 RL 训练目标

该 PPO 训练只优化一个快层能力：

> 给定 3D 基座速度命令和当前时刻的 10D 双臂关节参考，WBC 在不跌倒、不发生非法接触和不过度消耗执行器的前提下，用 22 个关节同时跟踪基座运动和双臂姿态。

策略参数 `θ` 最大化 50 Hz 控制步上的折扣回报：

```text
J(θ) = E[Σ_t γ^t r_t]

r_t = dt · Σ_i w_i ρ_i(t)
dt  = 0.02 s
```

当前 Isaac Lab `RewardManager.compute(dt)` 会自动把每个 raw term `ρ_i` 乘以 `weight × dt`。下文给出的数值都是 manager 中配置的 `weight`，不是已经乘过 `dt` 的单步 reward。

训练目标有明确优先级：

1. **硬安全约束**：非法 command 先被拒绝或裁剪；跌倒、非有限状态和 hard-limit 触发 termination。这些不能用正 reward 抵消。
2. **主任务**：基座线速度、yaw 角速度和 10D 双臂参考跟踪。
3. **稳定步态**：保持竖直、减少垂直弹跳、roll/pitch 晃动和足滑。
4. **执行质量**：动作连续、关节加速度和力矩不过大、远离 soft joint limits。

WBC reward 不包含物体是否被抓住、语言指令是否完成或视觉相似度；这些属于冻结 WBC 之后的上层 VLA/WAM task reward。

### 9.2 v1 总 reward

v1 的初始 reward 明确定义为：

```text
r_t / dt =
    + 2.00 · track_lin_vel_xy_exp
    + 1.00 · track_ang_vel_z_exp
    + 3.00 · arm_joint_tracking_exp
    - 0.25 · arm_joint_error_l1
    + 2.00 · feet_air_time
    - 0.10 · lin_vel_z_l2
    - 0.05 · ang_vel_xy_l2
    - 1.00 · flat_orientation_l2
    - 0.001 · action_rate_l2
    - 0.00002 · joint_torques_l2
    - 0.0000001 · joint_acc_l2
    - 1.00 · joint_pos_limits
    - 0.10 · feet_slide
    - 1.00 · undesired_contacts
    - 1.00 · joint_deviation_hip
    - 1.00 · joint_deviation_ankle_roll
    - 100.0 · termination_penalty
```

这些是第一轮可运行配置，不是永远不变的最终最优参数。只允许在 P1/P2 的固定 seed、逐项日志和物理指标证明某一项失衡后修改；禁止同时随机搜索全部权重。

一个非终止 step 的示意计算如下。假设各函数已经算出的 raw term 为：

```text
track_lin=0.923, track_yaw=0.961, arm_exp=0.850, arm_l1=0.100,
feet_air=0.200, lin_z=0.010, ang_xy=0.040, flat=0.020,
action_rate=0.500, torque_l2=80, joint_acc_l2=10000,
joint_limit=0, feet_slide=0.100, undesired_contact=0,
hip_deviation=0.100, ankle_roll_deviation=0.050
```

代入权重：

```text
Σ_i w_iρ_i ≈ 5.546 / s
r_t = 0.02 × 5.546 ≈ 0.111
```

该数字只用于说明“raw term → weight → dt → 单步 reward”的计算过程，不能作为期望训练曲线；真实 raw term 的量级必须从 rollout 日志读取。

### 9.3 三个主任务 reward

#### 9.3.1 基座平面线速度跟踪

复用当前 Berkeley reward：

```text
e_v = [vx_cmd, vy_cmd] - [vx_actual, vy_actual]
ρ_lin = exp(-||e_v||² / 0.5²)
weight = +2.0
```

实际速度先旋转到 gravity-aligned yaw frame，因此策略跟踪的是机器人面向方向下的前后/侧向速度。`ρ_lin` 范围为 `(0,1]`：完全跟踪时为 1，误差越大越接近 0。

例子：

```text
command = [0.60, 0.00] m/s
actual  = [0.50, 0.10] m/s
||e_v||² = 0.02
ρ_lin = exp(-0.02 / 0.25) ≈ 0.923
加权贡献/秒 = 2.0 × 0.923 ≈ 1.846
单个 20 ms step 的贡献 ≈ 0.0369
```

#### 9.3.2 yaw 角速度跟踪

复用当前 Berkeley reward：

```text
e_wz = wz_cmd - wz_actual
ρ_yaw = exp(-e_wz² / 0.5²)
weight = +1.0
```

完全跟踪时每秒最大贡献为 1.0。它与平面线速度分开记录，防止直行性能掩盖转向失败。

#### 9.3.3 10D 双臂目标跟踪

这是 WBC 相比现有 locomotion 新增的核心 reward。对每个上肢关节：

```text
s_j = 该关节安全命令包络的半宽，且设最小正值防止除零
e_j = (q_arm_measured[j] - q_arm_ref_abs[j]) / s_j

ρ_arm_exp = exp(-mean_j(e_j²) / 0.25²)
weight = +3.0

ρ_arm_l1 = mean_j(|e_j|)
weight = -0.25
```

使用归一化误差，是为了防止活动范围较大的肩关节支配活动范围较小的关节。指数项在接近目标时提供高奖励，L1 项在离目标较远、指数项接近饱和时仍提供方向明确的梯度。

沿用 `docs/design/wbc_input_sources.md` 的数值例子，如果 10D raw error 为：

```text
[+0.10,-0.15,-0.04,-0.20,+0.02,-0.08,+0.12,+0.05,+0.15,-0.01] rad
```

reward 实现不会直接对这些 rad 求平均，而是先除以每个关节各自的 `s_j`。日志必须同时保留 raw rad RMSE/p95，避免 normalized reward 看起来良好但实际误差过大。

主任务最大正贡献为：

```text
2.0（线速度）+ 1.0（yaw）+ 3.0（双臂）= 6.0 / s
```

这使双臂跟踪与基座速度跟踪总量大致平衡，避免出现“走得很好但忽略手臂”或“只追手臂而不走”的投机策略。

### 9.4 稳定性和步态 reward

| 名称 | raw term `ρ_i` | weight | 作用 |
|---|---|---:|---|
| `lin_vel_z_l2` | `vz_base²` | `-0.1` | 抑制机身上下弹跳 |
| `ang_vel_xy_l2` | `wx_base² + wy_base²` | `-0.05` | 抑制 roll/pitch 快速晃动 |
| `flat_orientation_l2` | `g_base_x² + g_base_y²` | `-1.0` | 用投影重力约束机身竖直 |
| `feet_air_time` | 单脚支撑时的 air/contact time，最大 threshold `0.5 s` | `+2.0` | 非零移动命令下鼓励交替迈步 |
| `feet_slide` | 接触脚的水平速度范数之和 | `-0.1` | 防止靠滑脚获得速度 |
| `undesired_contacts` | 接触力历史中超过 `1 N` 的非法 link 数量 | `-1.0` | 惩罚 base、髋、膝、肩、肘等触地/碰撞 |

`feet_air_time` 在平面速度命令范数 `≤0.1` 时由现有函数置零，因此站立阶段不会为了获得 air-time reward 主动抬脚。

不在 v1 默认加入 `zero_cmd_base_drift`，因为零速度命令下的 `track_lin_vel_xy_exp` 和 `track_ang_vel_z_exp` 已经奖励静止。只有固定 seed 明确出现站立漂移且现有两项无法修正时才增加，避免重复 shaping。

### 9.5 动作质量、能耗和关节安全

| 名称 | raw term `ρ_i` | weight | 作用 |
|---|---|---:|---|
| `action_rate_l2` | `Σ(a_t-a_{t-1})²` | `-0.001` | 避免归一化动作逐 tick 跳变 |
| `joint_torques_l2` | `Στ_j²` | `-2e-5` | 限制执行器负担 |
| `joint_acc_l2` | `Σqdd_j²` | `-1e-7` | 抑制关节高频抖动 |
| `joint_pos_limits` | 超出 soft limit 的角度总和 | `-1.0` | 在 hard limit 之前提供梯度 |
| `joint_deviation_hip` | hip yaw/roll 相对默认角的 L1 | `-1.0` | 保持自然步态基线 |
| `joint_deviation_ankle_roll` | ankle roll 相对默认角的 L1 | `-1.0` | 减少异常踝滚转 |

需要注意：

- `joint_torques_l2` 对当前 implicit actuator 的物理含义必须用 Isaac 实际字段验证；不能把一个始终为零或不等于实机 torque 的字段当成能耗证明。
- 50 Hz 下 `action_rate` 和 `joint_acc` 的离散数值分布与 25 Hz 不同。P1 保留上述初值，但必须按每秒 action variation、关节加速度 p95 和频谱审计，而不是只比较加权 reward。
- hip/ankle posture penalty 先继承当前 locomotion 基线。如果它们明显阻止上肢运动时必要的全身补偿，只针对被证实的项减权；不删除全部下肢姿态约束。

### 9.6 终止惩罚不是安全约束的替代品

```text
ρ_failure = 1  if 非 timeout 的 failure termination
            0  otherwise
weight = -100.0
```

在 `dt=0.02 s` 时，Isaac RewardManager 给终止 step 的直接贡献是 `-100 × 0.02 = -2.0`。真正的跌倒代价还包括 episode 提前结束后损失的所有未来回报。

failure 至少包括：

- base orientation 超过阈值；当前参考阈值为 `0.78 rad`；
- base/躯干或禁止 link 接触地面；
- 非有限状态；
- hard joint limit；
- 自碰撞 gate 启用后的严重违规。

timeout 是正常截断，不应用 failure penalty，并允许 value bootstrap。RLInf adapter 必须保留 `terminated` 与 `truncated` 的区别。

command joint limit、速率和 stale timeout 在进入 actor 前由 command bridge/supervisor 硬处理；不能仅依靠 reward 希望策略自己学会拒绝危险命令。

### 9.7 与旧 locomotion reward 的差异

必须删除：

- `joint_deviation_shoulder`；
- `joint_deviation_elbow`。

这两项要求肩、肘回默认位置，会与 `arm_joint_tracking_*` 直接冲突。WBC 中上肢的“目标姿态”由 10D reference 定义，不再由默认姿态正则定义。

新增且只有两项：

- `arm_joint_tracking_exp`；
- `arm_joint_error_l1`。

其余 active term 尽量复用现有 Berkeley locomotion reward。这样出现学习回归时，可以把问题定位到 50 Hz 时间尺度、上肢 command 或新增 tracking reward，而不是一整套同时重写的奖励。

### 9.8 课程阶段如何使用 reward

W0-W3 使用同一套 reward 和同一组权重，只改变 command/randomization 分布：

| 阶段 | 基座命令 | 双臂命令 | reward 解释 |
|---|---|---|---|
| W0 | 完整速度分布 | 默认双臂姿态 | `arm_tracking` 取代旧 shoulder/elbow default penalty |
| W1 | 固定为零 | 小范围、平滑单臂/双臂目标 | 速度 tracking 自然变成站稳 reward |
| W2 | 完整速度分布 | 完整安全包络 | 同时优化行走与双臂跟踪 |
| W3 | 与 W2 相同 | 加入回放、delay/dropout | reward 不变，只增加扰动和分布匹配 |

不随课程频繁改变 reward 权重，可以减少阶段切换引起的策略遗忘，也使不同训练 run 的回报可以比较。

### 9.9 reward 之外必须单独验收的指标

以下指标不并入总 reward，但必须作为训练 gate：

- base velocity RMSE，按站立/直行/侧移/转向分 bucket；
- 10 个 arm joint 的 raw RMSE、p95、最大误差和 settling time；
- timeout/fall/termination reason；
- foot slip distance，而不只是加权 `feet_slide`；
- roll/pitch RMS、base height 和 vertical velocity；
- torque/velocity/acceleration p95 与 saturation fraction；
- soft/hard joint-limit margin；
- undesired contact 和 self-collision 次数；
- arm tracking error 对 gait speed、arm command speed 的二维 bucket；
- inference latency、deadline miss 和 stale command 次数。

总 reward 只用于 PPO 优化，不能单独作为“WBC 已学会”的验收依据。

### 9.10 不加入 WBC reward 的内容

v1 不加入：

- 图像/语言相似度；
- object success、Reach/Push success；
- 手部目标真值位置或 VLA latent；
- 未来 action chunk 的全部点；
- 仿真不可测的 actor 特权状态；
- 为尚不存在的抓手、触觉或 recovery policy 预留 reward。

这些任务目标由上层 VLA/WAM 在冻结 WBC 后优化，避免快层控制与慢层任务决策互相污染。

## 10. 终止、reset 与安全事件

### 10.1 终止

保留：

- episode timeout；
- 严重 base orientation；
- base/躯干/非允许 link 触地；
- 非有限仿真状态。

新增或强化：

- 超出 hard joint limit；
- 经确认的自碰撞或小于安全距离；
- 持续 torque saturation；
- 命令契约非法不应进入 env step，直接由 adapter 报错。

训练中的 random push 导致跌倒应是 failure termination；timeout 才允许 bootstrap。RLInf adapter 必须明确区分 `terminated` 与 `truncated`，不能把二者合并成一个无语义 done。

### 10.2 Reset 分布

- W0/W1 从默认稳定姿态加小噪声开始；
- W2 增加步态相位、关节状态和上肢参考的一致 reset；
- command ref reset 必须从实际 `q_arm` 连续开始，不能在第一帧跳到远目标；
- W3 才加入更大状态扰动；
- 不在 v1 训练跌倒后自行起身，recovery policy 是独立能力。

### 10.3 事件随机化

沿用现有质量、外力、摩擦和执行器随机化时，必须分别记录 sampled values。手部 payload/外力从轻量开始，并以真实电机/结构能力为上界；没有硬件数据时不声称其范围真实。

## 11. PPO 与网络设计

### 11.1 为什么 PPO

WBC 每 20 ms 产生一个连续 22D 动作，奖励稠密且 Markov 性较强，当前仓库的 locomotion 已用 PPO 验证。PPO 是最小、可比较的选择。

GRPO 更适合无 critic 或大模型生成式策略的场景；在小型连续控制 MLP 中，它会引入额外 group sampling 和方差，缺少本项目收益证据。

### 11.2 网络

第一版直接复用现有规模：

```text
actor:  85 -> 256 -> 128 -> 128 -> 22, ELU
critic: 88 -> 256 -> 128 -> 128 -> 1,  ELU
action distribution: diagonal Gaussian, scalar learned std 起步
```

不在第一版加入：

- RNN/Transformer；
- vision encoder；
- separate arm/leg experts；
- attention fusion；
- action chunk decoder。

只有当观测延迟实验显示单帧状态确实不足，且 frame stack 也不能解决时，才考虑记忆网络。

### 11.3 PPO 初始参数

为了能够与现有 locomotion 对照，起始参数复用：

| 参数 | 初始值 |
|---|---:|
| rollout steps/env | `48` |
| gamma | `0.995` |
| GAE lambda | `0.975` |
| PPO clip | 0.2 |
| value loss coef | 1.0 |
| entropy coef | 0.008 |
| epochs | 5 |
| mini-batches | 4 |
| learning rate | `1e-3` |
| max grad norm | 1.0 |
| hidden dims | `[256, 128, 128]` |

现有 25 Hz locomotion 使用 `gamma=0.99`、`lambda=0.95`。WBC 改为 50 Hz 后，若直接复用会把物理时间上的折扣和 GAE 视野缩短约一半。按控制周期保持时间常数：

```text
gamma_50Hz = gamma_25Hz^(0.02/0.04)
           = sqrt(0.99)
           ≈ 0.99499 → 0.995

(gamma·lambda)_50Hz = (0.99·0.95)^(0.02/0.04)
lambda_50Hz ≈ 0.9747 → 0.975
```

RSL-RL reference 和 RLInf 必须同时使用 `0.995/0.975`。若要对照旧 `0.99/0.95`，只能作为显式 ablation，不能让两个 trainer 各用一套。

同理，rollout length 从当前 25 Hz 的 24 step 改为 50 Hz 的 48 step，二者都覆盖约 `0.96 s` 物理时间。该变化会让每次 update 的 transition 数翻倍，因此吞吐和显存比较必须按 environment transitions 而不是 iteration 数进行；若显存不足，优先增加 mini-batch 切分，不先缩短物理 rollout horizon。

RSL-RL 当前使用 adaptive KL schedule；RLInf 若使用固定 schedule，必须将差异记录在实验表中。目标是先对齐语义，再比较各自最佳配置，不能把超参数差异误判为框架优劣。

### 11.4 从零训练还是 warm start

默认从零训练，原因是：

- policy frequency 从 25 Hz 变为 50 Hz；
- observation 从 75D 变为 85D；
- 上肢奖励从“回默认位姿”变成“跟踪动态参考”；
- action scale 改成分组。

warm start 仅作为 P2 收敛困难时的对照：复制现有 locomotion actor 对 75D 的首层权重，新增 10D 列初始化为 0，输出层保持 22D；随后观察是否加快 W0。不要为了兼容 checkpoint 设计复杂迁移框架。

## 12. RLInf 接入方案

### 12.1 单一环境事实源

Berkeley 仓库拥有：

- task registration；
- 机器人资产与关节顺序；
- command/obs/action/reward/done；
- WBC contract manifest。

RLInf 只拥有：

- 环境进程和 rollout orchestration；
- MLP actor/critic 与 PPO；
- trajectory、GAE、优化、checkpoint；
- 分布式资源配置。

RLInf adapter 必须导入已安装 Berkeley package 的 contract，或读取由它生成的 manifest；禁止手写第二份关节顺序。

### 12.2 RLInf 最小新增项

在 `/data/kk/RLinf` 后续建议新增：

```text
rlinf/envs/isaaclab/tasks/berkeley_wbc.py
examples/embodiment/config/env/isaaclab_berkeley_wbc.yaml
examples/embodiment/config/berkeley_wbc_ppo_mlp.yaml
tests/embodiment/test_berkeley_wbc_contract.py
tests/embodiment/test_berkeley_wbc_done_bootstrap.py
```

先复用现有 Isaac Lab subprocess、MLP policy 和 PPO runner。不要在没有 profiling 证据时新写 in-process backend。

### 12.3 环境返回契约

每一步至少返回：

```text
observations: float32 [num_envs, 85]
critic_states: float32 [num_envs, 88]  # 若 runner 支持
rewards: float32 [num_envs]
terminated: bool [num_envs]
truncated: bool [num_envs]
infos:
  termination_reason
  command_buckets
  physical_metrics
  curriculum_level
  episode_id
```

RLInf 中需要逐项验证：

- actor action 是单步 `[B, 22]`，`num_action_chunks=1`；
- old action、old logprob、value 和 reward 在同一 policy version 下生成；
- terminal step reward 没有丢失；
- terminated 不 bootstrap，timeout truncated 可以 bootstrap；
- reset 后第一条 transition 不携带上一 episode 的 action/reference；
- subprocess queue 不重排 env id；
- 训练统计按 environment step，而不是 physics substep 计数。

### 12.4 RSL-RL 与 RLInf parity 测试

需要四层对照：

1. **静态契约**：同一 env reset 下 shape、order、dtype、scale、clip 一致；
2. **动作脉冲**：只令 action 某一维为非零，确认 Isaac 中恰好对应一个关节；22 维全部遍历；
3. **固定策略 rollout**：给两个 runner 同一 deterministic actor，在相同 seed 下比较 observation、reward、done 和指标；
4. **短学习趋势**：相同并行环境、transition budget 和 3 seeds，比学习曲线而非 wall-clock iteration。

固定策略 rollout 中的浮点差异阈值按同一进程/跨进程分别设定，任何关节错位、done 差异或 reward 项缺失都必须先修复，不能用统计平均掩盖。

### 12.5 吞吐 gate

RLInf 子进程桥可能对大模型有利，却对小 MLP + Isaac 4096 env 增加 queue/serialization 开销。按以下矩阵测量：

| trainer | env 数 | 指标 |
|---|---:|---|
| RSL-RL | 16 | wiring，不代表训练性能 |
| RLInf | 16 | wiring 与语义 |
| RSL-RL | 1024/2048/4096 | env steps/s、GPU util、显存、update time |
| RLInf | 1024/2048/4096 | 同上，并记录 queue wait/serialization |

Go 条件建议：

- RLInf 学习门全部通过；
- 正式规模无死锁、无 transition 丢失；
- env steps/s 不低于 RSL-RL 的 80%，或有明确的多节点/后续 VLA 集成收益抵消差距；
- GPU/CPU 内存长期稳定。

如果只因 subprocess 开销未过吞吐 gate，先 profiling，再决定是否增加 direct backend。不要预先写新后端。

### 12.6 checkpoint 与恢复

RLInf checkpoint 至少保存：

- actor、critic、optimizer、scheduler；
- global environment transitions；
- curriculum state；
- action std；
- normalization statistics；
- RNG state；
- contract manifest 和文件 SHA-256；
- resolved env/trainer config；
- Isaac/Berkeley/RLInf/PyTorch/CUDA 版本。

恢复测试必须证明 resume 后 observation normalization、curriculum 和 action std 未重置。

### 12.7 运行环境隔离

现有 `isaac-lab-template` 容器是 Berkeley RSL-RL/Isaac Lab 5.1 路径的权威环境，不能为了接入 RLInf 在其中直接执行 RLInf 全量 `uv sync` 或替换 PyTorch、Isaac Lab、RSL-RL 版本。

推荐保留两个可审计 runtime：

| runtime | 用途 | 约束 |
|---|---|---|
| `isaac-lab-template` | RSL-RL reference、任务 smoke、export 对照 | 保持当前验证版本，不安装 RLInf 全依赖 |
| RLInf-Berkeley 派生容器 | RLInf env worker、MLP PPO、checkpoint | 从兼容 Isaac 基础镜像构建，只安装已审计的 RLInf 必需依赖 |

派生容器建立后先执行：

1. 打印 Python、PyTorch、CUDA、Isaac Lab、Berkeley package 和 RLInf 版本；
2. 创建 CUDA tensor；
3. import Berkeley task registration；
4. 单 env reset/step；
5. Isaac subprocess spawn/close；
6. MLP forward/update；
7. 16 env RLInf smoke。

若 RLInf 依赖要求替换 Isaac 容器中已有的 torch/torchvision/torchaudio，停止安装并改用独立 image/node group；不能强装后把不兼容问题留到训练中。

## 13. 训练和实验计划

### Phase P0：契约与指标

交付：

- `berkeley_whole_body_v1` manifest；
- 10D arm command term；
- 85D/88D/22D shape tests；
- 22 维 action pulse；
- 物理指标 logger。

退出条件：全部契约测试通过，无训练。

### Phase P1：50 Hz locomotion 基线

交付：

- W0 环境；
- 25 Hz 当前策略的重新评测报告；
- 50 Hz RSL-RL 参考策略；
- matched transition budget、3 seeds 的对照。

退出条件：50 Hz velocity tracking 和稳定性通过相对 gate。

### Phase P2：静站上肢跟踪

交付：

- W1 command curriculum；
- 删除冲突上肢默认姿态奖励；
- 上肢跟踪和基座漂移曲线；
- 单臂、双臂和范围 bucket 评估。

退出条件：站立稳定与 arm RMSE gate 同时通过。

### Phase P3：联合移动 WBC

交付：

- W2 联合命令；
- 速度 × 手臂强度二维报告；
- 3-seed RSL-RL reference；
- failure videos 与 termination taxonomy。

退出条件：移动跟踪、手臂跟踪和安全 gate 同时通过。

### Phase P4：RLInf parity 与正式训练

交付：

- RLInf wrapper/config/tests；
- RSL-RL/RLInf 固定策略 parity；
- 规模吞吐矩阵；
- 3-seed RLInf PPO 训练；
- checkpoint resume 测试。

退出条件：RLInf 语义、学习、吞吐 gate 通过。

预期入口沿用 RLInf 已有 embodied runner，而不是另写训练主循环：

```bash
cd /data/kk/RLinf
python examples/embodiment/train_embodied_agent.py \
  --config-path examples/embodiment/config \
  --config-name berkeley_wbc_ppo_mlp
```

这里的 `berkeley_wbc_ppo_mlp` 是 P4 才新增的配置名；在文件存在并通过 Hydra resolve/import smoke 之前，此命令不能执行。Isaac/RSL-RL 参考 smoke 则沿用仓库权威容器：

```bash
docker exec \
  -w /workspace/isaaclab_extension_template \
  isaac-lab-template \
  bash -ic 'python scripts/rsl_rl/train.py \
    --task Tracking-Berkeley-Humanoid-Lite-WholeBody-v0 \
    --headless --device cuda:0 --num_envs 16 --max_iterations 2'
```

16 env、2 iteration 只验证 simulator、任务、训练循环和 checkpoint；正式学习仍按 1024/2048/4096 吞吐测试选择，不得把 smoke 结果当策略质量。

### Phase P5：鲁棒性、导出与 sim2sim

交付：

- W3 randomization；
- actor-only JIT/ONNX；
- versioned WBC manifest；
- Isaac cold-load 回放；
- MuJoCo sim2sim 报告。

退出条件：所有 nominal/robust/sim2sim gate 通过。

### Phase P6：VLA over frozen WBC

交付：

- 20 Hz chunk -> 50 Hz reference bridge；
- supervisor 和 stale-action tests；
- 移动 Reach/Push 新评测集；
- 冻结 WBC 下的 VLA SFT/DAgger/PPO 或 GRPO。

退出条件：能区分上层失败、WBC 失败、不可达和 supervisor 拒绝，且任务级 gate 通过。

### Phase P7：硬件准备

仅在获得显式真机授权、确认机器人支撑/净空和急停流程后进行。详见第 15 节。

## 14. 验收指标与建议门槛

### 14.1 报告原则

- 至少 3 个独立训练 seed；
- 训练 seed 与 held-out eval seed 分离；
- transition budget 一致；
- 同时报告 mean、p50、p95 和最差 bucket；
- nominal、randomized、sim2sim 分开；
- 失败按原因计数，不只给 success rate；
- smoke run 只证明 wiring，不算学习结论。

### 14.2 物理指标

| 维度 | 指标 |
|---|---|
| 生存 | timeout rate、fall rate、orientation termination |
| 基座 | `vx/vy/wz` RMSE、steady-state error、settling time |
| 上肢 | 每关节 RMSE/p95、最大过冲、settling time、reference lag |
| 干扰 | velocity error vs arm speed，arm error vs gait speed |
| 步态 | foot slip distance/time、air time、contact timing |
| 稳定 | roll/pitch RMS、base height、vertical velocity |
| 执行器 | torque RMS/p95、saturation fraction、joint speed/accel |
| 安全 | joint-limit margin、undesired contacts、self-collision distance |
| 系统 | policy latency p50/p95/p99、deadline miss、stale commands |
| 训练 | env steps/s、update time、GPU/CPU util、显存、KL、entropy、LR |

### 14.3 初始 acceptance gate

这些是实施初期的工程门槛，P1 实测基线后可在一份决策记录中校准一次，之后冻结：

1. **W0 locomotion parity**：50 Hz 策略的 held-out velocity RMSE 不劣于匹配 25 Hz 基线的 10%；fall rate 不增加超过 1 个百分点。
2. **静站**：nominal held-out episode timeout rate ≥99%，无非法接触/关节越界。
3. **上肢跟踪**：全关节 mean RMSE ≤0.08 rad，p95 ≤0.15 rad；任何单关节不能被平均值掩盖。
4. **联合移动**：所有主要速度 × arm-speed bucket 的 timeout rate ≥95%；基座 RMSE 相对 W0 回归 ≤15%。
5. **动作安全**：非有限值、hard joint-limit violation 和已启用的 self-collision violation 均为 0。
6. **鲁棒性**：每类随机化单独报告，不允许只报告混合平均；最差 bucket 需满足联合移动 gate 的放宽版，并在 P3 后冻结具体阈值。
7. **部署一致性**：训练 actor、JIT、ONNX 在同一固定 observation 序列上的动作 `max_abs_diff` 采用后端可达到的严格阈值，且 Isaac rollout 终止原因一致。
8. **RLInf 学习**：RLInf 3-seed 中位数达到 RSL-RL 参考门槛，且不存在只靠个别 seed 通过。

绝对阈值不应替代相对基线。例如 velocity RMSE 的合理绝对值需要由当前机器人任务和命令 bucket 实测决定。

## 15. 导出、MuJoCo 与真机部署

### 15.1 导出 manifest

不要复用并静默重写 `configs/policy_latest.yaml`。WBC 使用独立文件，例如：

```text
configs/wbc_policy_latest.yaml
```

至少包含：

```yaml
contract_version: berkeley_whole_body_v1
policy_hz: 50
physics_hz: 200
observation_dim: 85
action_dim: 22
command_dim: 13
joint_names: [...exact 22 names...]
arm_command_joint_names: [...exact 10 names...]
observation_terms: [...ordered segments...]
action_scale: [...22 floats...]
default_joint_pos: [...22 floats...]
observation_scale: {...}
observation_clip: {...}
action_clip: 1.0
model_sha256: ...
source_checkpoint_sha256: ...
```

当前 `scripts/rsl_rl/play.py` 的 deployment config 假设 velocity-only 命令和标量 action scale。实现 WBC 导出时应把现有 exporter 最小扩展为支持 scale vector 和 contract manifest；不复制一整套 play pipeline。RLInf checkpoint 转 actor 后必须经过相同 manifest writer。

### 15.2 MuJoCo sim2sim

`scripts/sim2sim/play_mujoco.py` 当前通过同一低层 `RlController` 构造旧 75D 观测。WBC 接入要求：

- 读取 WBC manifest，而不是硬编码 dimension；
- 加载 13D command；
- 使用 85D exact observation order；
- 采用 50 Hz policy tick、200 Hz MuJoCo physics；
- 应用 22D per-joint scale/offset；
- 执行与 Isaac 相同的 reference bridge；
- 记录同一套物理指标和 termination reason。

先用 synthetic command pulse，再跑完整命令分布。一个 ONNX 能加载只证明序列化成功，不证明 WBC 有效。

### 15.3 低层协议 v2

当前 raw float 数组从 12D 扩到 22D 时存在新旧程序误连风险。硬件阶段应定义显式 v2 packet：

- magic；
- protocol version；
- payload length；
- sequence id；
- monotonic timestamp；
- 22D joint position/velocity；
- IMU quaternion/angular velocity；
- 13D command 或独立 versioned command packet；
- status/fault flags；
- 完整性校验。

接收端必须在 version、length 或数值非法时拒绝执行。旧 12D 控制器与新 22D runtime 不允许自动兼容或靠数组长度猜版本。

### 15.4 真机代码前置工作

在任何有动力测试前完成：

1. 把 `N_JOINTS/N_DOF/N_LOWLEVEL_*` 系统性升级为 22D 契约；
2. 恢复并逐个验证左右上肢 CAN bus 和 motor id；
3. 校准方向、零点、限位、kp/kd、速度和 torque limit；
4. 验证 joint enum 与资产、manifest、ONNX 完全一致；
5. 实现 action/state deadline watchdog；
6. 实现 supervisor fault -> damping/disable 的确定路径；
7. 只做 build/static tests；
8. 在显式授权后按无负载单关节 -> 上肢台架 -> 吊装全身 -> 落地站立逐级推进。

任何 `make run`、CAN 配置、电机 enable、校准、IMU 实机读取或 teleop 都属于硬件影响操作，必须另行获得用户明确授权并确认支撑、净空和急停。

## 16. 上层 VLA/WAM 与 WBC 的协作

完整的数据流图、控制流图、异步时序和“移动到目标后操作物体”示例见 `docs/design/vla_wbc_task_data_control_flow.md`。

### 16.1 v1 上层输出

现有 VLA 只输出 10D arms 时：

- VLA 提供 `arm_q_ref_abs[10]`；
- 导航器、规则层或移动目标控制器提供 `[vx, vy, wz]`；
- command bridge 合并为 13D。

以后 VLA 能直接输出 13D 时，wire contract 不变，只更换 source。不要要求 WBC 知道 command 来自哪个大模型。

### 16.2 supervisor 状态机

建议保留小而明确的状态：

```text
INIT -> STAND -> ACTIVE -> HOLD -> FAULT
                 |          ^
                 +----------+
```

- `INIT`：模型、manifest、传感器和关节顺序自检；
- `STAND`：基座命令 0，手臂参考连续对齐当前姿态；
- `ACTIVE`：接受有效 13D command；
- `HOLD`：上层 stale 或任务暂停，平滑减速并保持安全姿态；
- `FAULT`：状态/WBC stale、跌倒、通信或执行器故障，进入预定安全行为。

是否存在独立 `RECOVERY` 应等 recovery policy 真正训练和验证后再增加；第一版不能用状态名冒充能力。

### 16.3 VLA RL 的正确顺序

冻结 WBC 后，把组合系统暴露给 RLInf VLA 环境：

```text
VLA action chunk
  -> bridge/supervisor
  -> frozen WBC 逐 50 Hz 执行
  -> 物理与任务 reward
  -> VLA trajectory
```

VLA PPO/GRPO 的 action/logprob 属于 VLA chunk；WBC actor action 不进入 VLA policy ratio。环境需要把一个 VLA execution horizon 内的 50 Hz reward 聚合规则冻结，并正确处理期间出现的 terminal。

第一版不得同时更新 WBC，因为：

- VLA 看到的 transition dynamics 会不断变化；
- success 提升无法归因于 VLA 还是 WBC；
- WBC 的安全回归可能被稀疏任务奖励掩盖；
- 两层 checkpoint 和恢复语义更复杂。

只有冻结层级闭环稳定后，才研究小学习率 fine-tune 或双层 curriculum。

## 17. 测试矩阵

| 层级 | 最小测试 | 失败时说明 |
|---|---|---|
| 静态 | contract manifest/shape/order/unit | 契约错误，不启动 Isaac |
| CommandTerm | seed、插值、reset 连续、limit、replay | 上层参考错误 |
| Observation | 每段脉冲、85D/88D、无 privileged leak | actor 输入错误 |
| Action | 22 维单脉冲与 joint id | 关节顺序或 scale 错误 |
| Reward | 每项方向、dt scaling、arm/default 冲突 | 优化目标错误 |
| Done | fall/timeout/NaN/contact | GAE/bootstrap 错误 |
| RSL smoke | 16 env、2 iterations | 只检查 simulator/loop/checkpoint |
| RLInf smoke | 16 env、短 rollout/update/resume | 只检查 adapter/runner |
| 正式学习 | 1024/2048/4096 env、3 seeds | 收敛/规模问题 |
| Export | fixed obs actor/JIT/ONNX 对照 | 序列化或前处理错误 |
| Isaac cold load | 新进程固定 seeds | 隐含训练状态依赖 |
| MuJoCo | 同命令、同指标 | sim2sim gap |
| Supervisor | late/stale/wrong version/NaN | 安全行为错误 |
| 低层 build | C++ build/static checks | 不启动电机 |
| 硬件 | 独立授权后的分级流程 | 不属于当前实施默认范围 |

还需要两种专门回归：

1. **action pulse artifact**：保存 22 个关节的脉冲结果 JSON，Isaac、MuJoCo、runtime 逐项比较；
2. **command trace artifact**：保存一段 20 Hz chunk 及其 50 Hz 重采样结果，所有环境读取相同 fixture。

## 18. 风险与缓解

| 风险 | 早期信号 | 缓解 |
|---|---|---|
| 22D locomotion 被误当 WBC | arms 始终接近 default | 冻结 10D arm command 和 tracking metrics |
| 上肢 reward 与旧姿态 reward 冲突 | arm error 不降、动作幅度小 | 删除 shoulder/elbow default deviation |
| 50 Hz 频率改变奖励量纲 | reward/秒突变 | P1 parity，逐项审计 dt scaling |
| arm motion 破坏步态 | 高 arm-speed bucket 跌倒 | W1->W2 课程，条件化指标 |
| 命令不可达/碰撞 | limit/contact 集中在 range edge | 安全包络、碰撞审计、重生成 seeds |
| RLInf adapter 语义错 | smoke 能跑但不学习 | fixed-policy parity、done/bootstrap tests |
| RLInf 小模型吞吐低 | queue wait 高、GPU 空闲 | 先 profiling；确有证据再做 direct backend |
| VLA latency 超过 horizon | stale/hold 频繁 | 异步 pipeline、模型加速、重新冻结 freshness gate |
| sim-to-real dynamics gap | MuJoCo 性能急降 | 分阶段 randomization、参数辨识、sim2sim gate |
| actor 使用不可得状态 | Isaac 好、真机不可复现 | actor 85D 不含 base linear velocity |
| joint order 漂移 | 单维 pulse 动错关节 | 单一 contract + version/hash + fail closed |
| 真机仍是 12D | 22D packet 无法接入 | 独立低层 v2 项目和硬件门 |
| self-collision 关闭 | 大幅挥臂穿过躯干 | 先限包络，再完善碰撞与距离 gate |
| 联合训练不可归因 | 两层策略同时抖动 | 首先冻结 WBC，再做 VLA RL |

## 19. 多轮反思与遗漏审查

### 反思一：22D 输出是否已经等于 WBC？

否。当前策略确实输出 22D，但上肢没有 command，并由默认姿态奖励约束。真正缺少的是“上层参考进入观测—全身策略执行—独立指标验收”的闭环。因此不新建另一套机器人或动作接口，只在现有 humanoid task 上增加最小命令与奖励差分。

### 反思二：是否应该直接复刻 HOVER/双手 SE(3) 多模式 WBC？

不应该作为 v1。HOVER 证明多模式统一 WBC 是有价值的长期方向，Isaac Lab Digit 示例也已有双手 pose tracking。但 Berkeley Lite 每臂 5 自由度，当前 VLA 契约又是 10D absolute joints。直接加入双手完整姿态会放大不可达和 IK 歧义。v1 先选择 13D，未来出现第二个明确需要 task-space 的 producer 时再升级。

### 反思三：用户希望结合 RLInf，是否应完全删除 RSL-RL？

不应该。RSL-RL 是当前仓库已经验证的 4096-env locomotion 基线，删除它会失去判断环境、奖励还是 RLInf adapter 出错的参照。设计仍把 RLInf 作为目标训练器，但只维护一个环境；RSL-RL 是审计工具和性能下界，不是第二套产品架构。

### 反思四：WBC 是否也应该输出 action chunk？

不应该。WBC 的职责是快速反馈，单步 50 Hz 动作更易处理扰动和超时。chunk 放在 VLA 层，bridge 负责连续参考；将 chunk 复制到 WBC 会放大模型误差持续时间，并增加 terminal mask 和部署缓存复杂度。

### 反思五：20 Hz VLA、50 Hz WBC、250 Hz 伺服是否遗漏时序问题？

最初只看控制频率会漏掉非整数比、时钟漂移、inference deadline 和旧 chunk 拼接。最终方案使用单调时间戳重采样，明确 `valid_until` 和分层 watchdog。现有约 1.14 s VLA 推理仍单列为硬件阻塞项，不能宣称异步就已解决。

### 反思六：移动基座是否自动解决旧 Reach 不可达？

只解决一部分。移动基座会改变工作空间，但同时引入落脚、导航、物体相对运动和碰撞约束。旧固定基座 13/16 gate 必须降级为历史审计，新任务重新生成带安全裕量的动态目标，并把不可达从成功率分母中显式分类。

### 反思七：是否遗漏 actor 的 sim-to-real 可观测性？

当前 critic 有特权 base linear velocity，actor 没有。v1 保持这一边界，只把线速度留给 critic。arm reference、IMU、joint q/qd 和 previous action 在补齐上肢硬件后可得；任何新增 actor 输入都必须通过同样的实机可得性检查。

### 反思八：是否可以边训练 VLA 边微调 WBC？

第一版不可以。它会让层级系统非平稳，并使任务成功和安全回归无法归因。正确顺序是 synthetic/replay command 训练 WBC、冻结、完成 Isaac/MuJoCo 验收，再让 RLInf VLA 与冻结 WBC 交互。

### 反思九：是否遗漏资产和真实低层？

是历史方案最容易遗漏的部分。当前 self-collision 关闭，真机低层仍是 12D，上肢 CAN 注释，watchdog 还有 TODO。最终方案把碰撞审计、低层 v2 协议和分级硬件测试设成独立 gate，防止把仿真策略成功错误外推到真机。

### 反思十：是否需要现在就增加复杂基础设施？

不需要。最小新增只有一个 WBC task、一个关节参考 CommandTerm、少量 tracking rewards、一个 RLInf adapter/config 和契约测试。新的 direct env backend、多模式控制器、RNN、distillation、联合训练和恢复策略都等真实瓶颈出现再做。

## 20. 需要冻结的决策与可延后决策

### 实现前必须冻结

1. WBC v1 是否接受本文推荐的 13D command；
2. 上肢安全关节包络和碰撞裕量；
3. WBC 频率 50 Hz 与统一时钟定义；
4. 85D/88D/22D 顺序；
5. RSL-RL/RLInf parity 和 acceptance gate；
6. VLA freshness/hold/fault 语义；
7. RLInf 训练所用容器和依赖隔离方案。

### 可在 P1/P2 实测后决定

- 上肢 tracking reward 的最终权重与 sigma；
- action-rate/acceleration 在 50 Hz 下的重标定；
- 1024、2048 或 4096 正式 env 数；
- 是否 warm-start；
- 是否需要 frame stack；
- RLInf 是否需要 direct Isaac backend。

### 推迟到 v2

- 双手 position/orientation command；
- 多模式 locomotion/manipulation policy；
- HOVER 式蒸馏；
- object/contact-aware WBC；
- VLA 与 WBC 联合 fine-tune；
- recovery/get-up policy；
- 多地形移动操作。

## 21. 推荐的首轮实施顺序

按最短可证伪路径推进：

1. 先冻结 manifest、joint/action pulse 和 20->50 Hz command trace；
2. 实现一个 Isaac Lab task 和最小 `ArmJointPositionCommand`；
3. 只跑 W0，证明 50 Hz locomotion parity；
4. 只跑 W1，证明静站时双臂参考真的被执行；
5. 进入 W2，证明联合移动不是两个单项能力的假组合；
6. 用同一环境接 RLInf，先固定策略 parity，再短训练，再正式规模；
7. 加 W3、导出、Isaac cold-load 与 MuJoCo；
8. 冻结 WBC 后接 VLA action chunks；
9. 最后单独启动 22D low-level/hardware 项目。

任何阶段失败都停在最近的可解释边界：

- W0 失败先查频率与奖励量纲；
- W1 失败先查 command/action scale/reward 冲突；
- W2 失败才调联合课程和稳定性；
- RSL 成功而 RLInf 失败查 adapter/PPO 语义；
- Isaac 成功而 MuJoCo 失败查模型/接触/执行器差异；
- 不用修改 VLA 来掩盖 WBC 跟踪问题。

## 22. 资料来源与可追溯性

### 仓库内事实来源

- `source/berkeley_humanoid_lite/.../tasks/locomotion/velocity/config/humanoid/env_cfg.py`
- `source/berkeley_humanoid_lite/.../tasks/locomotion/velocity/config/humanoid/agents/rsl_rl_ppo_cfg.py`
- `source/berkeley_humanoid_lite/.../tasks/manipulation/contracts.py`
- `source/berkeley_humanoid_lite/.../tasks/manipulation/fixed_hand_env_cfg.py`
- `source/berkeley_humanoid_lite_assets/.../robots/berkeley_humanoid_lite.py`
- `source/berkeley_humanoid_lite_lowlevel/csrc/{consts.h,real_humanoid.h,real_humanoid.cpp}`
- `scripts/rsl_rl/{train.py,play.py}`
- `scripts/sim2sim/play_mujoco.py`
- `docs/design/berkeley_humanoid_lite_vla_rlinf_design.md`
- `docs/design/rlinf_openpi_end_to_end_design.md`
- `docs/plans/berkeley_chest_rgbd_vla_design.md`
- `docs/plans/task12_reach_recovery_plan.md`

### 外部资料

- 用户参考文章：[具身机器人相关文章](https://zhuanlan.zhihu.com/p/2052496791988351977)。截至本文撰写时，公开访问返回反自动化页面，无法可靠读取正文；本文只采用用户明确给出的“慢层动作 chunk + 快层 WBC”架构描述，不对文章未读内容作引用或归纳。
- [Berkeley Humanoid Lite: An Open-source, Accessible, and Customizable 3D-printed Humanoid Robot](https://arxiv.org/abs/2504.17249)
- [HOVER: Versatile Neural Whole-Body Controller for Humanoid Robots](https://arxiv.org/abs/2410.21229)
- [RLInf: Reinforcement Learning Infrastructure for Embodied Intelligence](https://arxiv.org/abs/2509.15965)
- [RLInf-VLA: A Unified and Efficient Framework for VLA+RL Training](https://arxiv.org/abs/2510.06710)
- [RLInf repository](https://github.com/RLinf/RLinf)
- [Isaac Lab locomanipulation tracking reference](https://github.com/isaac-sim/IsaacLab/tree/main/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/tracking)

## 23. 最终建议

最值得立即做的不是把当前 VLA 直接接到 22 个电机，也不是复制一个大型通用 WBC 论文架构，而是先把一个小而严格的接口做实：

```text
13D slow command -> 85D proprioceptive actor input -> 22D fast action
```

围绕这个接口建立唯一 Isaac task、RSL-RL 参考、RLInf PPO 目标训练、时序 supervisor、导出 manifest 和 sim2sim gate。这样既满足“用 RL 训练 Berkeley Humanoid Lite WBC 并结合 RLInf”的目标，又为后续 VLA/WAM 动作 chunk、移动操作和真机部署保留清楚且可验证的边界。
