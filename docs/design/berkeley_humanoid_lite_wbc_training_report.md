# Berkeley Humanoid Lite WBC 实现与训练报告

状态：正式训练、选模和导出已完成；交付物为 simulator-only experimental candidate  
任务：`Tracking-Berkeley-Humanoid-Lite-WholeBody-v0`  
设计依据：`docs/design/berkeley_humanoid_lite_rlinf_wbc_design.md`  
执行计划：`docs/plans/berkeley_wbc_training_execution_plan.md`

## 1. 当前结论

已经实现并真实训练一个 50 Hz、22 关节 Berkeley Humanoid Lite 学习型 WBC。它接收 3D 基座速度
命令和 10D 双臂绝对关节参考，在同一 actor 中同时控制双臂和双腿。Isaac 任务、RSL-RL 参考训练、
RLInf adapter/PPO 更新、保存恢复、4096 环境扩容和独立 actor 导出链路均已实际运行，不是配置导入
或 mock。

RLInf 在 4096 环境下约为 24k transitions/s，而同环境进程内 RSL-RL 约为 67k transitions/s，只有
约 36%，未达到设计冻结的 80% 正式训练 gate。因此本轮严格按计划使用 RSL-RL reference fallback
完成正式训练，不把该 checkpoint 标成 RLInf checkpoint。RLInf 已证明语义和学习链路可用，但其
subprocess bridge 吞吐仍是后续正式 3-seed RLInf 训练的阻塞项。

正式 run 已完成到 iteration 5998。使用 held-out seed 20260808 比较 `model_2200/3000/4000/5000/5998`
后，没有默认采用末尾模型，而是选择综合鲁棒性、手臂跟踪和限位侵入深度更好的 `model_5000.pt`。
该模型在 nominal 评估中 256/256 episode 均存活到 timeout，双臂 mean RMSE 为 0.0490 rad；在保留
domain randomization 的评估中 timeout 为 82.9%，mean RMSE 为 0.0501 rad。

randomized timeout 尚未达到 95%，worst-joint p95 为 0.164 rad，且仿真状态出现少量硬限位侵入。
因此本轮已经交付一个可复现实验的 WBC candidate，但没有通过 production/real-robot acceptance，
不得将其部署状态改成“可上机”。

## 2. 实际实现合同

### 2.1 输入、特权状态和输出

```text
external command[13] = [vx, vy, wz, arm_qref_absolute[10]]

actor observation[85] =
  velocity_commands[3]       # 0:3
  base_ang_vel[3]            # 3:6
  projected_gravity[3]       # 6:9
  joint_pos_rel[22]          # 9:31
  joint_vel_rel[22]          # 31:53
  previous_action[22]        # 53:75
  arm_qref_rel[10]           # 75:85

critic observation[88] = actor observation[85] + privileged base_lin_vel[3]

actor output[22] = arm_action[10] + leg_action[12]
```

actor 和 critic 是两个独立 MLP，并不共享前四层或其他 backbone 参数。两者均使用
`[256, 128, 128] + ELU`；actor 输入 85D、输出 22D，critic 输入 88D、输出标量 value。

### 2.2 动作语义

- 前 10D 按固定双臂关节顺序输入 `JointPositionToLimitsAction`：先乘 0.8，再裁剪到 `[-1, 1]`，
  最后映射到对应 soft joint limits。
- 后 12D 为腿部 `JointPositionAction`：`target = default_leg_pose + 0.25 * raw_action`。
- Isaac articulation 内部索引左右交错，部署关节数组则是双臂 0--9、双腿 10--21。导出 manifest
  分别记录 `articulation_joint_indices` 与 `deployment_joint_indices`，禁止混用。

### 2.3 时序与命令课程

- physics：200 Hz，`sim.dt=0.005 s`；
- actor：50 Hz，`decimation=4`；
- 双臂目标每 1.5--3.0 s 重采样；
- 参考每个 20 ms WBC tick 最大变化 0.032 rad；
- 训练环境先暖启动 24,000 policy steps，再用 48,000 policy steps 扩到完整手臂范围；
- 评估和部署入口强制使用完整命令范围，不重新进入训练课程。

恢复 RSL checkpoint 只恢复 PPO/网络/优化器状态，不恢复 Isaac 环境的 `common_step_counter`。本次从
消融 run 的 `model_399.pt` 恢复后，手臂课程重新从 0 开始，所以新 run 日志约在 iteration 899
开始 ramp、约在 iteration 1899 才达到完整范围。训练曲线和 checkpoint 选择均按这个实际边界解释，
不能误认为 iteration 1500 已经完成课程。

## 3. Reward 的实际配置

RewardManager 在 50 Hz 下自动乘 `dt=0.02 s`。本次正式 run 使用 17 项：

| 目标 | term | weight |
|---|---|---:|
| 基座 XY 速度 | `track_lin_vel_xy_exp` | +2.0 |
| 基座 yaw 速度 | `track_ang_vel_z_exp` | +1.0 |
| 双臂归一化跟踪 | `arm_joint_tracking_exp` | +3.0 |
| 双臂归一化 L1 | `arm_joint_error_l1` | -0.25 |
| 足端腾空 | `feet_air_time` | +2.0 |
| 垂直速度 | `lin_vel_z_l2` | -0.1 |
| roll/pitch 角速度 | `ang_vel_xy_l2` | -0.05 |
| 平躺偏差 | `flat_orientation_l2` | -1.0 |
| 动作变化 | `action_rate_l2` | -0.001 |
| 关节力矩 | `dof_torques_l2` | -2e-5 |
| 关节加速度 | `dof_acc_l2` | -1e-7 |
| 软限位 | `dof_pos_limits` | -1.0 |
| 足滑 | `feet_slide` | -0.1 |
| 非期望接触 | `undesired_contacts` | -1.0 |
| hip yaw/roll 偏差 | `joint_deviation_hip` | -1.0 |
| ankle roll 偏差 | `joint_deviation_ankle_roll` | -1.0 |
| 非 timeout 终止 | `termination_penalty` | -100.0 |

旧 locomotion 的 shoulder/elbow 默认姿态惩罚已在 WBC 任务中删除，否则它会直接抵消 10D 手臂目标。
物体抓取成功、语言指令完成和图像相似度不属于 WBC reward；这些只能在冻结 WBC 后由 VLA/WAM
上层任务处理。

## 4. 训练执行记录

### 4.1 RSL-RL 环境和吞吐门槛

- 16 env × 2 iterations：真实 Isaac simulator、PPO update 和 checkpoint 写入通过；
- 4096 env × 2 iterations：无 OOM，约 67k transitions/s；
- policy/critic/action 运行时维度：85/88/22；
- 4096 env 正式配置每 iteration 收集 `4096 * 48 = 196,608` transitions。

### 4.2 RLInf 语义和吞吐

RLInf 完成：

- 独立 actor/critic 参数和 85D/88D 输入检查；
- ELU 与 `[256,128,128]` 配置；
- 16 env 一次真实 rollout/PPO update/save；
- 冷恢复后从 step 1 继续 step 2；
- 256、1024、4096 环境逐级扩容；
- 11 个 episode/chunk/CPU-to-CUDA 语义测试通过。

4096 环境实测约 24k transitions/s，仅为 RSL-RL 的 36%。因此没有启动成本更高且违反既定 gate 的
RLInf 3-seed 正式训练。

### 4.3 探索参数消融

初始配置 `init_std=1.0, entropy_coef=0.008` 在 22D 连续动作上产生累计熵压力：policy std 从 1.0
单调增到约 3.36，reward 在约 200 iteration 后下降、姿态失败上升。该 run 在 iteration 426 主动
停止，其 `model_200.pt` 只保留为诊断 checkpoint。

随后固定 seed 42、4096 env、400 iterations 对比：

| 350--399 窗口 | entropy 0.001 | entropy 0.000 |
|---|---:|---:|
| mean reward | 49.75 | 47.28 |
| mean episode length | 655.4 | 611.0 |
| policy std | 0.411 | 0.270 |
| timeout | 62.9% | 59.9% |
| 旧日志 arm 指标 | 0.175 | 0.138 |
| base XY error | 0.628 | 0.588 |
| yaw error | 0.869 | 0.798 |

零熵的跟踪误差较低，但姿态安全和 timeout 更差。按安全优先级选用
`init_std=0.5, entropy_coef=0.001` 继续正式训练；到 iteration 5998，std 约 0.643，没有再次发散。

### 4.4 正式 run 完成情况

正式 run：

```text
logs/rsl_rl/wbc/2026-08-08_11-49-53_wbc_rsl_final_entropy001_seed42_resume399/
```

它从同 seed 消融 run 的 `model_399.pt` 恢复，完成到 `model_5998.pt`，总耗时约 4 h 40 min。
末段训练窗口的 mean reward 为 68.34、mean episode length 为 848.6 steps、timeout 为 82.67%、
orientation failure 为 17.33%，未出现 NaN/Inf。正式进程加载的是修正前的 arm metric 实现，因此
该进程 TensorBoard 中约 0.261 rad 的 arm 数值不用于选模；选模全部使用冷启动评估器直接累计的
per-joint squared error。

## 5. 最终固定 seed 评估与选模

评估使用 held-out seed 20260808、256 env、1100 deterministic actor steps。`play.py` 在评估时关闭
policy observation corruption，并把手臂课程固定在完整范围。nominal 模式还把摩擦、质量、默认
关节位、执行器增益、reset 速度和外力收敛到标称值；randomized 模式保留训练 domain randomization。

后期 checkpoint 的 randomized 结果如下。限位比例的分母是
`256 env * 1100 steps * 22 joints = 6,195,200` 个 joint-state samples；它衡量实际仿真关节状态，
不是网络原始动作是否超过 `[-1,1]`。

| checkpoint | timeout | mean RMSE | moving RMSE | worst p95 | hard limit | min hard margin |
|---|---:|---:|---:|---:|---:|---:|
| `model_3000` | 80.84% | 0.0519 | 0.0554 | 0.1737 | 0.1484% | -0.0283 rad |
| `model_4000` | 81.17% | 0.0528 | 0.0572 | 0.1860 | 0.1233% | -0.0325 rad |
| **`model_5000`** | **82.89%** | **0.0501** | **0.0538** | **0.1642** | **0.1376%** | **-0.0259 rad** |
| `model_5998` | 81.58% | 0.0498 | 0.0535 | 0.1546 | 0.2020% | -0.0302 rad |

`model_5998` 只有均值和 tail tracking 略好，但 survival 和 hard-limit violation 均明显回退；
`model_4000` 的越界计数最低，却具有最深单次侵入、较差 tracking 和较低 survival。按“先保证稳定，
再比较跟踪和限位侵入”的冻结优先级，最终选择 `model_5000.pt`。

选定模型的最终结果：

| 指标 | nominal | randomized | gate | 结果 |
|---|---:|---:|---:|---|
| timeout rate | 100.0% | 82.89% | nominal ≥99%，randomized ≥95% | randomized 未通过 |
| failure rate | 0.0% | 17.11% | 越低越好 | 仅 nominal 通过 |
| mean joint RMSE | 0.0490 rad | 0.0501 rad | ≤0.08 rad | 通过 |
| standing RMSE | 0.0481 rad | 0.0499 rad | ≤0.08 rad | 通过 |
| moving RMSE | 0.0530 rad | 0.0538 rad | ≤0.08 rad | 通过 |
| worst joint p95 | 0.1652 rad | 0.1642 rad | 每关节 ≤0.15 rad | 未通过 |
| hard-limit violation | 0.0294% | 0.1376% | 0 | 未通过 |
| non-finite action values | 0 | 0 | 0 | 通过 |

nominal 的最深硬限位侵入只有 0.00080 rad，randomized 为 0.02587 rad；这仍然不能按零容忍安全门槛
判为通过。nominal 与 randomized 初始化会消耗不同数量的随机数，因此相同 seed 不代表两种模式拥有
逐项完全相同的 command trace；表中两列用于各自 gate，不直接计算 domain-randomization 回归百分比。

### 5.1 RMSE 日志修正

第一版 `tracking_rmse_rad` 每步累加瞬时 RMS，却除以 3 秒最大 command resampling steps；指标直到
20 秒 episode 结束才 reset，因此 timeout episode 会被约放大 `20/3` 倍。它不进入 reward，不影响
已经训练的策略，但 iteration 0--当前正式进程的 TensorBoard arm metric 不能当物理 RMSE。

已把 CommandTerm 改为累计 squared error 和样本数，在 episode reset 时计算真正 RMS。固定 seed
评估还独立逐步计算每关节 RMSE/p95 与 standing/moving bucket。最终选模只采用修正后的独立评估
文件；选定模型的 randomized 直接 mean 为 0.0501 rad，episode 聚合指标为 0.0528 rad，量级一致。

## 6. 导出和部署边界

WBC 使用 `configs/wbc_policy_latest.yaml`，不会覆盖旧 `configs/policy_latest.yaml`。manifest 记录：

- source checkpoint、ONNX 和 JIT SHA-256；
- 13/85/22D、50 Hz policy 和 200 Hz training physics；
- 精确 observation slices、scale、clip；
- 手臂 limit mapping 与腿部 affine mapping；
- deployment 与 articulation 两套关节索引。

最终导出源是明确选定的 `model_5000.pt`：

| artifact | SHA-256 |
|---|---|
| source checkpoint | `3045690edefc7ce83410c96bbf312dd10f6ee2b927800ca509d048688fbafab8` |
| ONNX actor | `040dac86c702bf23ae3fb83da017284b9ac01018fd6d76288b9112a6bf1694fc` |
| TorchScript actor | `c295fe82267d0132325d0c8b8d547334cf37e896ee63e2f47028362611e3baf6` |
| validation observations | `8fd7c2141552573acfddf95aae70d1101d99655f9c46b0ef53d30bf73dad76da` |

同一批固定 85D observations 上，runner actor 与 TorchScript 的最大绝对差为 `2.8610e-6`，
TorchScript 与 ONNX Runtime 的最大绝对差为 `1.1921e-6`；ONNX signature 为 `[1,85] -> [1,22]`。
导出文件位于正式 run 的 `exported/` 子目录，最终合同位于 `configs/wbc_policy_latest.yaml`。

当前 MuJoCo/低层 consumer 仍按旧 75D velocity-only observation 和统一标量 action scale 工作，不能
正确执行新 WBC。manifest 显式写入
`deployment_status: simulator_export_only_lowlevel_consumer_update_required`。本任务不会为通过测试而伪造
85D 输入，也不会运行 CAN、IMU、电机或遥操作。

## 7. 多轮反思结论

### 反思 A：维度正确是否已经等于任务正确

不是。85/88/22D 冒烟只能证明 wiring。必须进一步检查 actor/critic 是否真正独立、前 10D 动作是否
按 limits 而非 0.25 affine 执行、手臂目标是否在评估新进程中绕过训练 warmup。本次三项都由运行时
检查或完整命令评估覆盖。

### 反思 B：为什么不能直接相信总 reward

22D entropy 会让总 reward 短期提高后崩溃；错误归一化的 arm 日志也会伪装成 0.3 rad 物理误差。
checkpoint 必须同时看 std、timeout/failure、直接 per-joint RMSE/p95、base tracking、限位、接触、
力矩和 learning rate。

### 反思 C：恢复训练是否真的延续了课程

网络和优化器延续了，环境课程没有。若没有重新推导 iteration 899/1899 的边界，会在手臂目标尚未
全范围时提前评估并误选模型。最终文档和评估入口均已修正这个遗漏。

### 反思 D：仿真模型是否可直接上机

不可以。actor 输入中的 IMU、关节位置/速度和上层 10D reference 在概念上可获得，但当前真实低层
协议仍是 12 关节，且 action transform、85D observation、watchdog 和上肢 CAN 尚未完成。训练成功
只交付仿真 WBC candidate，不构成真机授权或安全证明。

### 反思 E：最后一个 checkpoint 是否天然最好

不是。`model_5998` 的 mean RMSE 比 `model_5000` 低 0.0003 rad，但 randomized timeout 下降 1.31 个
百分点，hard-limit samples 增加约 47%。因此选模必须使用固定评估集和多指标 Pareto 比较，不能按
checkpoint 编号或单一 reward 自动选择。

## 8. 完成项、未通过项和下一步

已完成：正式训练、held-out 多 checkpoint 选模、nominal/randomized 冷评估、JIT/ONNX 导出、数值
一致性检查和 manifest 固化。

本轮有意没有做：

1. 没有把 RSL-RL checkpoint 标成 RLInf checkpoint；RLInf 4096-env throughput 只有 reference 的 36%。
2. 没有声称完成 3-seed production qualification；当前只有 seed 42 reference run。
3. 没有运行 MuJoCo sim-to-sim；现有 consumer 不支持 85D/13D/22D 合同。
4. 没有运行任何实机、CAN、IMU、电机或遥操作命令。

下一阶段的最小顺序是：先消除实际 joint-state 硬限位侵入并把 randomized timeout 提升到 95%，再做
至少 3 个 seed；随后升级 MuJoCo 和低层 consumer，完成 watchdog、输入时效和 22 关节安全状态机后，
才进入受控实机验证。
