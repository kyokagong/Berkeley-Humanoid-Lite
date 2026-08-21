# Berkeley Humanoid Lite WBC 实现与训练执行计划

状态：已按顺序执行完毕；production gates 未全部通过  
日期：2026-08-08  
依据：`docs/design/berkeley_humanoid_lite_rlinf_wbc_design.md`

## 1. 目标与完成定义

本任务交付一个面向 Berkeley Humanoid Lite 全 22 关节的 WBC 策略。策略在 50 Hz 下接收
3D 底盘速度命令和 10D 双臂绝对关节参考，输出 22D 归一化关节位置动作；训练时 critic
额外使用 3D 机身线速度。先用仓库已经验证的 Isaac Lab + RSL-RL 路径证明环境、reward 和
可学习性，再把同一环境接到 RLInf PPO，避免同时调试环境和训练框架。

完成必须同时满足：

1. Gym 任务 `Tracking-Berkeley-Humanoid-Lite-WholeBody-v0` 可构造。
2. policy/critic/action 维度分别严格为 85/88/22，且关节顺序与资产定义一致。
3. 50 Hz 控制频率、13D 命令语义和设计文档一致。
4. 16 环境、2 iteration 的真实 Isaac 冒烟训练能够写出 checkpoint。
5. RSL-RL 参考训练的稳定性、底盘跟踪和双臂跟踪指标均呈改善趋势。
6. RLInf 使用 `num_action_chunks=1` 和 action-level PPO/GAE，能够完成真实 rollout、更新、保存和恢复。
7. 选定 checkpoint 能被冷加载并导出只含 actor 的部署模型。
8. 不运行 CAN、IMU、motor、teleop 或任何实机控制命令；不使用 Git。

## 2. 已确认的现状

- 权威 Isaac 容器：`isaac-lab-template`，Isaac Lab 0.54.3、IsaacLab-RL 0.5.0、RSL-RL 5.0.1。
- 4 张 RTX 4090 当前没有容器内计算进程；正式训练前仍需再次检查占用。
- 现有 locomotion 最佳历史基线是
  `logs/rsl_rl/humanoid/2026-07-22_09-12-13/model_5999.pt`：末 100 iteration
  平均 reward 约 11.17、episode length 约 386.6/500、timeout 约 64.3%。它只作为行为基线，
  不直接宣称为 WBC。
- 现有 RLInf 容器 `rlinf-berkeley-openpi` 已停止，退出码 137；无 Docker memory limit，恢复后
  必须先做小规模内存/吞吐测试，不能直接启动 4096 环境正式训练。
- RLInf `MLPPolicy` 的 actor backbone 与 value network 参数独立，但当前默认结构硬编码为
  3x256/Tanh，且 critic 默认读取与 actor 相同的 state。接入时需要用向后兼容的可配置项实现
  `[256,128,128] + ELU` 和 88D privileged critic state。

执行前基线文件 SHA-256：

| 文件 | SHA-256 |
|---|---|
| WBC 设计文档 | `6930f2ede6af2f611940d3b2dd0ec68c889aebcb01e0e2dfd4439b2fd928c196` |
| humanoid locomotion env | `2e60b2ab1e463a826369c8f4495601b289aeda2105a6a6752942bc3eba9feaf8` |
| manipulation contracts | `5d06cb429b50324b4039499a6cba9ba14fb0aea3f38a2efea7727c08280aecb2` |
| `train.py` | `b9ef4374905a5da2a53a35cbeefe3668d6ad8869fee810225a8b916adb871d5d` |
| `play.py` | `64574dcff984b095789f51ee63ade46d58b81870aebb88278b50b567af0d4aa4` |

## 3. 设计冻结与必要修正

### 3.1 接口冻结

```text
external command = [vx, vy, wz, qref_arm_0 ... qref_arm_9]  # 13D
policy = [base_command3, base_ang_vel3, gravity3,
          joint_pos_rel22, joint_vel_rel22, last_action22,
          arm_qref_rel10]                                    # 75D + 10D = 85D
critic = [policy85, base_lin_vel3]                           # 88D
action = normalized_joint_position[22]                       # 22D
```

10D 双臂顺序复用 `HUMANOID_LITE_ARM_JOINTS`，22D 顺序复用 `HUMANOID_LITE_JOINTS`；不得另写
第二份不同顺序。

### 3.2 原设计的动作中心修正

两个 elbow pitch 的 0 rad 位于单侧机械限位，因此“以全零默认位姿为中心的对称动作范围”会让
肘关节没有可用幅度。只在新 WBC 环境的 articulation 副本中使用各手臂安全范围的镜像中点：

```text
left : shoulder_pitch=-0.3927, shoulder_roll=+0.5236, shoulder_yaw=0,
       elbow_pitch=+0.7854, elbow_roll=0
right: shoulder_pitch=+0.3927, shoulder_roll=-0.5236, shoulder_yaw=0,
       elbow_pitch=-0.7854, elbow_roll=0
```

原始资产配置、现有 locomotion 和 manipulation 环境保持不变。动作复用 Isaac Lab 原生 term：
手臂使用按 soft limits 映射的关节位置动作并保留 20% 安全边界，腿部继续使用相对默认位姿的
0.25 rad scale。两个 action term 按手臂 10D、腿部 12D 的顺序拼接；命令采样范围不得超过动作
可达范围。

### 3.3 平滑命令与课程

- 双臂内部目标每 1.5--3.0 s 重采样。
- 输出参考使用每步速度受限的线性逼近；现有上层边界 `0.08 rad / 50 ms` 按物理时间换算为
  50 Hz 下每关节每步最大变化 `0.032 rad`，不能直接复用 0.08 rad。
- 这是第一版最小可验证平滑器；若导出后观测到 jerk 或力矩尖峰，再升级为五次插值，不在学习
  尚未证明前引入额外轨迹状态。
- 训练早期通过 arm command 的全局 step ramp 从中立位逐步扩展到完整采样范围；底盘命令保留
  standing 子集，使 standing+arm 和 locomotion+arm 同时出现。

### 3.4 Reward 冻结

按设计文档使用以下权重；Isaac RewardManager 自动乘 `dt=0.02 s`：

| 类别 | term | weight |
|---|---|---:|
| 底盘任务 | `track_lin_vel_xy_exp` | +2.0 |
| 底盘任务 | `track_ang_vel_z_exp` | +1.0 |
| 双臂任务 | `arm_joint_tracking_exp` | +3.0 |
| 双臂任务 | `arm_joint_tracking_l1` | -0.25 |
| 步态 | `feet_air_time` | +2.0 |
| 稳定 | `lin_vel_z_l2` | -0.1 |
| 稳定 | `ang_vel_xy_l2` | -0.05 |
| 稳定 | `flat_orientation_l2` | -1.0 |
| 平滑 | `action_rate_l2` | -0.001 |
| 能耗 | `joint_torques_l2` | -2e-5 |
| 平滑 | `joint_acc_l2` | -1e-7 |
| 安全 | `joint_pos_limits` | -1.0 |
| 接触 | `feet_slide` | -0.1 |
| 接触 | `undesired_contacts` | -1.0 |
| 腿姿态 | hip yaw/roll deviation | -1.0 |
| 腿姿态 | ankle roll deviation | -1.0 |
| 终止 | `is_terminated` | -100.0 |

必须删除 WBC 环境中的 shoulder/elbow default-deviation penalty，否则会与 10D arm reference 冲突。

## 4. 任务拆解与严格执行顺序

### 阶段 A：实现任务合同

1. 新建独立的 `locomanipulation/tracking` 任务包，不改现有 task ID 的行为。
2. 实现一个 10D arm joint command term、相对参考 observation 和两个 arm tracking rewards。
3. 继承现有 humanoid locomotion 配置，只覆盖命令、观测、动作、reward、50 Hz 和 WBC 中立位。
4. 注册新 Gym task 和 RSL-RL runner。
5. 为 `train.py` 增加显式的禁用 repository-state 记录开关，本任务所有训练命令都必须开启它。

阶段门槛：静态导入成功；配置打印出的频率和维度完全匹配；最小命令/奖励逻辑检查通过。

### 阶段 B：真实 Isaac 冒烟

1. 16 env、2 iterations、headless、指定空闲 GPU。
2. 检查 NaN/Inf、joint-order、command range、checkpoint 写入和终止原因。
3. 若失败，只修根因并从阶段 A 门槛重新开始。

阶段门槛：真实 checkpoint 存在，训练进程正常退出；不能用 config import 代替。

### 阶段 C：RSL-RL 50 Hz 参考训练

配置：48 steps/env、`gamma=0.995`、`lambda=0.975`、独立 actor/critic、
`[256,128,128]`、ELU。先以 4096 env 运行短吞吐检查，再启动最多 6000 iterations；可以在所有
验收指标已稳定后提前停止，但不能因 checkpoint 编号较大就宣称收敛。

每次审查至少读取：

- mean reward、mean episode length、orientation termination、timeout；
- base linear/yaw tracking reward；
- arm exp/L1 tracking reward；
- action rate、torque、joint limit、undesired contact；
- learning rate 和 wall-clock throughput。

### 阶段 D：RLInf 接入

1. 增加最小 Berkeley WBC Isaac adapter：`policy -> states`，`critic -> critic_states`。
2. 以向后兼容默认值扩展 `MLPPolicy`：可配置 hidden dims/activation，并让 value head读取
   `critic_states`；其他已有 RLInf 配置行为不变。
3. 增加 WBC PPO YAML：action-level reward/logprob/entropy、GAE、PPO、chunk=1。
4. 重启 RLInf 容器，先做模型纯张量检查，再做 16 env 小规模 rollout/update/save/resume。
5. 因历史 Exit 137，环境数按 16 -> 256 -> 1024 逐级提升；只有显存和吞吐通过后才考虑 2048/4096。

阶段门槛：一次真实 PPO update 后 actor 与 critic 参数均发生有限变化；保存后冷恢复能够继续一个
epoch，action shape 始终为 `[N,1,22]`，送入环境前为 `[N,22]`。

### 阶段 E：正式训练与选模

优先以通过吞吐门槛的最大稳定并行环境数训练。每 100 epochs 保存，定期用 deterministic actor
评估固定 seed 和命令集。选择 checkpoint 使用多指标门槛，不使用单一总 reward：

- episode timeout 比例持续上升、orientation failure 持续下降；
- 非零速度命令的底盘跟踪改善；
- standing 与 moving 子集的 arm RMSE 都改善；
- joint limit/contact/torque 没有以牺牲安全换取任务 reward；
- 不出现长时间最低学习率、NaN 或 policy std 爆炸。

若 RLInf 在合理修复后仍因基础设施阻塞，RSL-RL reference checkpoint 作为本次已训练 WBC 的保底
交付，同时明确 RLInf 未完成项，不能把 RSL 结果伪装为 RLInf 结果。

### 阶段 F：导出与验证

1. 用明确的 run 和 checkpoint 执行 `play.py`，导出 JIT/ONNX actor。
2. 记录 85D 输入字段顺序、归一化、22D 输出顺序、50 Hz 和动作 scale/offset manifest。
3. 在新的 Isaac 进程冷加载并执行确定性策略。
4. 只有现有 MuJoCo consumer 已支持 85D/13D WBC contract 时才运行 sim-to-sim；否则记录为部署
   阻塞，不临时伪造输入或修改真实低层控制。

## 5. 预计文件范围

Berkeley 仓库内优先限制为：

```text
source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/locomanipulation/
  __init__.py
  tracking/
    __init__.py
    mdp.py
    config/berkeley/
      __init__.py
      env_cfg.py
      agents/{__init__.py,rsl_rl_ppo_cfg.py}
scripts/rsl_rl/train.py
tests/test_wbc_contract.py
docs/design/berkeley_humanoid_lite_rlinf_wbc_design.md
```

RLInf 仓库只在阶段 D 修改最小的 adapter/registry/MLP 配置流，并在改动前另存目标文件 hash。不得
整理、格式化或覆盖无关 RLInf 用户改动。

## 6. 无 Git 与安全执行规则

- 不执行任何 `git` 命令，也不调用训练器的 repository-state 记录功能。
- 用修改前后 SHA-256、文件清单、聚焦编译/导入测试代替 Git 状态检查。
- 不删除或覆盖现有 logs/checkpoints；新 run 使用新的时间戳和明确 run name。
- 不执行真实机器人、CAN、teleop、IMU 或 motor 程序。
- 不结束或抢占未知进程；正式训练前若 GPU 不空闲，先停止并向用户确认。

## 7. 反思检查点

必须完成至少三轮并写入最终训练记录：

1. **实现前反思**：接口维度、关节顺序、动作中心、频率、reward 冲突、RLInf 数据语义。
2. **冒烟后反思**：运行时解析顺序、数值范围、reward 尺度、终止分布、显存与吞吐。
3. **训练后反思**：是否学到真正的双任务协同，是否 reward hacking，是否满足部署输入可获得性。

任何门槛不满足时返回上一阶段，不跨阶段掩盖失败。

## 8. 执行结果

- 阶段 A--D 已完成：WBC 任务合同、真实 Isaac 冒烟、RSL-RL reference、RLInf rollout/update/save/resume
  和 4096-env 扩容均通过。
- RLInf 4096-env throughput 约为 RSL-RL reference 的 36%，未达到 80% gate；按阶段 E 的预案切换到
  RSL-RL fallback，不启动正式 RLInf 3-seed 训练。
- RSL-RL seed 42 正式 run 完成到 iteration 5998；固定评估选择 `model_5000.pt`，而不是末尾模型。
- 阶段 F 的 JIT/ONNX 导出与数值一致性验证通过；MuJoCo/低层 consumer 因合同仍为旧 75D/12-joint
  路径而保持阻塞，没有伪造验证。
- 最终 candidate 的 nominal timeout 为 100%，randomized timeout 为 82.89%；因 randomized survival、
  worst-joint p95 和 joint-limit 零容忍门槛未通过，交付状态是 experimental simulator-only。
