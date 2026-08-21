# WBC 输入来源：投影重力与双臂目标关节位置

> 本文补充说明 `berkeley_whole_body_v1` 设计中两个容易混淆的输入：3D 投影重力和 10D 双臂目标关节位置。

## 1. 结论

1. **投影重力不是一个传感器直接输出的字段。** 真机由机身 IMU 输出姿态四元数，再把世界坐标系的重力方向旋转到机器人 base 坐标系得到；当前 Isaac 仿真则直接从 articulation root orientation 计算。
2. **10 个双臂目标关节位置不是传感器测量值。** 它们是上层 VLA/WAM 或训练时 command generator 生成的“期望值”。电机编码器测到的是当前实际关节位置，属于另外的 22D `joint_position` 输入。

## 2. 数据来源图

```mermaid
flowchart LR
    subgraph Sensor["物理反馈：传感器测量"]
        IMU["机身 IMU<br/>姿态四元数 q_wi<br/>角速度 ω"]
        ENC["22 个关节编码器<br/>当前 q_measured / qd_measured"]
    end

    subgraph Derived["坐标转换与预处理"]
        EXT["IMU 安装外参<br/>IMU frame → base frame"]
        GRAV["逆旋转世界重力方向<br/>g_b = R(q_wb)^T · [0,0,-1]"]
        QREL["当前相对关节位置<br/>q_rel = q_measured - q_default"]
    end

    subgraph Command["期望命令：不是传感器"]
        VLA["VLA / WAM<br/>图像 + 语言 + 机器人状态"]
        GEN["训练 CommandTerm<br/>合成或回放参考"]
        TARGET["10D 双臂绝对目标<br/>q_arm_ref_abs"]
        SAFE["限位、限速、插值、超时"]
        TREL["10D 双臂相对目标<br/>q_arm_ref_rel = q_arm_ref_abs - q_default"]
    end

    IMU --> EXT --> GRAV
    ENC --> QREL
    VLA --> TARGET
    GEN --> TARGET
    TARGET --> SAFE --> TREL

    GRAV --> WBC["WBC Actor<br/>85D 输入 → 22D 动作"]
    QREL --> WBC
    TREL --> WBC
    WBC --> MOTOR["22D 关节位置目标<br/>低层 PD / 电机伺服"]
    MOTOR -. 机器人运动后重新测量 .-> IMU
    MOTOR -. 机器人运动后重新测量 .-> ENC

    classDef sensor fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef derived fill:#ede9fe,stroke:#7c3aed,color:#2e1065;
    classDef command fill:#ffedd5,stroke:#ea580c,color:#431407;
    classDef policy fill:#dcfce7,stroke:#16a34a,color:#052e16;
    class IMU,ENC sensor;
    class EXT,GRAV,QREL derived;
    class VLA,GEN,TARGET,SAFE,TREL command;
    class WBC,MOTOR policy;
```

图例：

| 颜色 | 含义 | 是否来自传感器 |
|---|---|---|
| 蓝色 | IMU、关节编码器的物理测量 | 是 |
| 紫色 | 由测量值计算得到的派生观测 | 间接来自传感器 |
| 橙色 | 上层模型或训练环境产生的期望命令 | 否 |
| 绿色 | WBC 与低层执行 | 不适用 |

## 3. 投影重力从哪里来

### 3.1 它表达什么

投影重力 `projected_gravity_b` 是世界重力方向在机器人 base 坐标系中的表示。当前策略使用归一化方向：

```text
g_world = [0, 0, -1]
g_base  = R(q_world_base)^T · g_world
```

机器人直立且坐标系对齐时，`g_base ≈ [0, 0, -1]`。机器人向前、向后或侧面倾斜时，`g_base.x` 或 `g_base.y` 会出现非零分量。WBC 用它判断机身相对竖直方向的倾斜，不需要知道世界 yaw。

### 3.2 Isaac Lab 中的来源

当前 humanoid task 调用 `ObsTerm(func=mdp.projected_gravity)`，该函数返回 `asset.data.projected_gravity_b`。Isaac Lab 内部使用仿真的 root link quaternion，将全局重力方向逆旋转到 root/base frame。

**当前任务不是从一个有噪声和安装外参的独立 IMU sensor object 读取该值**，而是从仿真 articulation root state 派生。训练已有 `[-0.05, 0.05]` observation noise，但 sim-to-real 前还应覆盖 IMU 安装角误差、姿态噪声、延迟、stale sample 和 frame convention。

### 3.3 MuJoCo 中的来源

当前 MuJoCo 环境先从 sensor data 读取 base quaternion，然后执行：

```python
projected_gravity = quat_rotate_inverse(base_quat, [0, 0, -1])
```

这与 Isaac 的数学定义一致，但仍需用固定姿态 pulse test 检查四元数顺序和坐标轴符号。

### 3.4 真机中的来源

当前真机 Python/C++ 链路已有机身串口 IMU：

- 输出四元数 `[w, x, y, z]`；
- 输出三轴角速度；
- Python 低层把 IMU 四元数写入 observation `0:4`；
- `RlController` 使用 `quat_rotate_inverse()` 计算投影重力。

真机完整数据链应为：

```text
机身 IMU 姿态四元数
  → 检查并归一化四元数
  → 应用 IMU 到 robot base 的固定安装外参
  → 逆旋转 [0,0,-1]
  → 3D projected_gravity
```

当前 `RlController` 直接把 IMU quaternion 当 base quaternion，等价于假设 IMU frame 与 base frame 已完全对齐。WBC 真机 gate 前必须测量并冻结安装外参；否则策略会把安装误差解释为机器人持续倾斜。

加速度计不能在动态运动中单独、无条件地提供可靠重力方向，因为测量中还包含机器人线性加速度。这里使用的是 IMU 的姿态融合结果，而不是直接把三轴加速度归一化。

## 4. 10 个双臂目标关节位置在哪里

### 4.1 对应的物理关节

10D 顺序已经由 `HUMANOID_LITE_ARM_JOINTS` 冻结：

| 索引 | 关节 | 身体位置与运动含义 |
|---:|---|---|
| 0 | `arm_left_shoulder_pitch_joint` | 左肩前后摆 |
| 1 | `arm_left_shoulder_roll_joint` | 左肩外展/内收 |
| 2 | `arm_left_shoulder_yaw_joint` | 左上臂绕纵轴旋转 |
| 3 | `arm_left_elbow_pitch_joint` | 左肘屈伸 |
| 4 | `arm_left_elbow_roll_joint` | 左前臂/肘滚转 |
| 5 | `arm_right_shoulder_pitch_joint` | 右肩前后摆 |
| 6 | `arm_right_shoulder_roll_joint` | 右肩外展/内收 |
| 7 | `arm_right_shoulder_yaw_joint` | 右上臂绕纵轴旋转 |
| 8 | `arm_right_elbow_pitch_joint` | 右肘屈伸 |
| 9 | `arm_right_elbow_roll_joint` | 右前臂/肘滚转 |

这些值的单位是 rad。线上 canonical command 是 `q_arm_ref_abs[10]`，进入 Actor 前转换为：

```text
q_arm_ref_rel = q_arm_ref_abs - q_arm_default
```

它占 Actor 85D 输入的最后 10 维，即 `75:85`。

### 4.2 一个具体的 10D 目标例子

10D 向量不是手部的 `[x,y,z]`，而是按冻结顺序同时指定 10 个关节的绝对角度。例如一个示意性的左右镜像屈臂姿态：

```text
q_arm_ref_abs = [
   -0.35, +0.45, +0.10, +0.75,  0.00,   # 左臂 5D
   +0.35, -0.45, -0.10, -0.75,  0.00,   # 右臂 5D
]
```

逐维展开如下：

| 索引 | 关节 | 目标 rad | 约合角度 |
|---:|---|---:|---:|
| 0 | 左肩 pitch | -0.35 | -20.1° |
| 1 | 左肩 roll | +0.45 | +25.8° |
| 2 | 左肩 yaw | +0.10 | +5.7° |
| 3 | 左肘 pitch | +0.75 | +43.0° |
| 4 | 左肘 roll | 0.00 | 0° |
| 5 | 右肩 pitch | +0.35 | +20.1° |
| 6 | 右肩 roll | -0.45 | -25.8° |
| 7 | 右肩 yaw | -0.10 | -5.7° |
| 8 | 右肘 pitch | -0.75 | -43.0° |
| 9 | 右肘 roll | 0.00 | 0° |

左右同一种物理动作的符号不一定相同，因为左右关节轴是镜像安装。以上数值位于当前 MJCF 对应关节限位内，但只是解释数据格式的示例，不是已经碰撞验证的生产姿态。

当前资产的双臂默认角均为 0，因此这个例子中：

```text
q_arm_ref_rel = q_arm_ref_abs - q_arm_default
              = q_arm_ref_abs
```

假设执行一段时间后，编码器/仿真测得：

```text
q_arm_measured = [
   -0.25, +0.30, +0.06, +0.55, +0.02,
   +0.27, -0.33, -0.05, -0.60, -0.01,
]
```

那么用于 reward 和日志的误差 `measured - target` 为：

```text
arm_error = [
   +0.10, -0.15, -0.04, -0.20, +0.02,
   -0.08, +0.12, +0.05, +0.15, -0.01,
]
```

这表示左肘 pitch 还差约 `0.20 rad`，右肘 pitch 还差约 `0.15 rad`。WBC 不只是把这 10 个数原样发给手臂，而是同时读取机身倾斜、全部 22 个关节状态和基座速度命令，再输出 22D 全身动作：手臂继续跟踪目标，腿和髋可以做维持平衡的补偿。

10D 只描述**某一时刻的双臂关节姿态**。它没有直接包含：

- 双手笛卡尔位置或方向；
- 关节速度、加速度或力矩；
- 接触力；
- 抓手动作；
- 基座速度。

双手空间位置是把 10D 关节角代入机器人正向运动学之后得到的结果。如果任务要求直接命令双手位姿，需要另一个 task-space contract，而不是改变这 10 个数的含义。

### 4.3 10D 如何构成 action chunk

VLA 每次通常不是只输出一个 10D 姿态，而是输出连续多个姿态：

```text
action_chunk.shape = [T, 10]

第 0 行：当前之后第一个 20 Hz 双臂目标
第 1 行：50 ms 后的双臂目标
第 2 行：100 ms 后的双臂目标
...
```

例如前三个点可以是：

```text
t=0.00s  [-0.10, 0.12, 0.02, 0.20, 0.00,  0.10,-0.12,-0.02,-0.20,0.00]
t=0.05s  [-0.20, 0.27, 0.06, 0.45, 0.00,  0.20,-0.27,-0.06,-0.45,0.00]
t=0.10s  [-0.35, 0.45, 0.10, 0.75, 0.00,  0.35,-0.45,-0.10,-0.75,0.00]
```

command bridge 对这些 20 Hz knot 做限位、限速和按时间插值，WBC 在每个 50 Hz tick 只接收“当前时刻”的一个 10D 参考。也就是说，VLA 持有 `[T,10]` chunk，WBC 的单次 observation 仍然只增加 10 维。

### 4.4 谁产生目标值

| 运行阶段 | 目标来源 | 是否传感器 |
|---|---|---|
| WBC W0/W1/W2 训练 | Isaac `ArmJointPositionCommand` 采样和平滑生成 | 否 |
| 分布匹配/回放评估 | 已保存的 VLA action chunk | 否 |
| VLA + WBC 闭环 | VLA/WAM 根据图像、语言和状态推理 | 否 |
| supervisor HOLD | 安全监督器保持或缓慢回到安全参考 | 否 |

VLA 的相机是产生这个目标的上层信息源，但相机不会直接测量“目标关节角”。VLA 将图像、语言、当前机器人状态映射为 10D 期望关节角。

### 4.5 哪些值才来自关节传感器

关节电机编码器测量的是 `q_arm_measured[10]` 和 `qd_arm_measured[10]`。它们分别包含在 Actor 的：

- 22D current relative joint position：`9:31`；
- 22D current joint velocity：`31:53`。

WBC 同时看到“当前测量位置”和“上层目标位置”，才能学习利用全身动作缩小二者误差：

```text
tracking_error = q_arm_measured - q_arm_ref_abs
```

该误差用于 reward 和日志；Actor v1 不额外增加 10D error，因为当前位置与目标已经在观测中，MLP 可以计算其关系。

### 4.6 当前真机的限制

设计上的传感器来源是上肢电机编码器/CAN feedback，但当前低层实现仍只启用了 12 个腿部关节：

- Python `Humanoid` 的上肢 transport/joints 被注释；
- C++ 上肢 `MotorController` 初始化被注释；
- `N_JOINTS` 和 low-level packet 仍为 12D。

所以当前代码**还不能从真机取得完整的 10D 上肢实际位置/速度并组成 22D WBC 观测**。必须先完成 22D low-level v2、上肢编码器方向/零位/限位校准和 action pulse 验证，才能进行有动力 WBC 测试。

## 5. 三个容易混淆的量

| 名称 | 含义 | 来源 | Actor 位置 |
|---|---|---|---:|
| `q_arm_ref_abs` | 上层希望手臂到达哪里 | VLA/command generator | 转换后进入 `75:85` |
| `q_arm_measured` | 手臂现在实际在哪里 | 仿真状态或电机编码器 | 22D joint position 的前 10 维 |
| `projected_gravity_b` | 机身相对竖直方向如何倾斜 | root orientation 或 IMU 姿态派生 | `6:9` |

简言之：

```text
IMU 告诉 WBC “身体歪了多少”；
编码器告诉 WBC “关节现在在哪里”；
VLA/WAM 告诉 WBC “双臂希望去哪里”。
```

## 6. 对实现的检查要求

1. 用已知 roll/pitch 姿态验证 `projected_gravity_b` 的轴和符号；直立必须接近 `[0,0,-1]`。
2. 检查 IMU quaternion 顺序为 `[w,x,y,z]`，输入前归一化，并处理异常/stale 数据。
3. 标定并保存 IMU frame 到 base frame 的固定外参。
4. 对 10 个 arm reference 逐维做 command pulse，确认目标维与物理关节一一对应。
5. 对 22 个 encoder feedback 逐维做 measurement pulse，确认实际位置维与 manifest 一致。
6. 将 `q_arm_ref_abs`、`q_arm_measured` 和 tracking error 分开记录，禁止都叫 `arm_position`。
7. 在 22D 真机反馈完成前，只允许 Isaac/MuJoCo 测试，不运行有动力 WBC。

## 7. 当前代码依据

- Isaac humanoid observation：`source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/locomotion/velocity/config/humanoid/env_cfg.py`
- Isaac Lab projected gravity：`isaaclab/envs/mdp/observations.py` 的 `projected_gravity()`
- 真机 observation 组装：`source/berkeley_humanoid_lite_lowlevel/berkeley_humanoid_lite_lowlevel/robot/humanoid.py`
- 真机 projected gravity 计算：`source/berkeley_humanoid_lite_lowlevel/berkeley_humanoid_lite_lowlevel/policy/rl_controller.py`
- MuJoCo projected gravity：`source/berkeley_humanoid_lite/berkeley_humanoid_lite/environments/mujoco.py`
- 双臂顺序：`source/berkeley_humanoid_lite_assets/berkeley_humanoid_lite_assets/robots/berkeley_humanoid_lite.py`
- 固定双臂契约：`source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/contracts.py`
