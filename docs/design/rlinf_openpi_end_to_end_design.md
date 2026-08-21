# RLInf × Berkeley Humanoid Lite 全链路设计

> 状态：设计基线已确认，等待按阶段实施
>
> 日期：2026-08-04
>
> 首条验证路线：Reach + 固定基座 + 10D 双臂 + 胸部 RGB + OpenPI/π0.5
>
> 长期推荐路线：在同一环境和数据契约上接入 LingBot-VLA-v2
>
> 代码范围：`/data/kk/Berkeley-Humanoid-Lite` 与 `/data/kk/RLinf`
>
> 约束：本方案编写和后续执行均不依赖 Git；真实机器人只设计接口，不在 MVP 中运行

## 1. 执行结论

当前不应该继续围绕已有 LingBot-VLA-v2 checkpoint 调超参数。现有结果已经表明，训练不稳定并非单一的
模型或 loss 问题，而是至少混合了目标不可达、采样时序可能错位、训练输入与部署输入不一致、失败轨迹
处理不清晰，以及在线训练闭环尚未真正接通等问题。

最快、风险最低的验证路径是：

~~~text
Isaac Lab Reach 环境
  -> 可达目标生成与规划器资格测试
  -> RLInf 原生 LeRobot 数据
  -> OpenPI/π0.5 SFT
  -> 固定 seed 闭环评测
  -> RLInf DAgger（学生执行、规划器标注）
  -> RLInf PPO
  -> 独立仿真部署与验收
~~~

选择 OpenPI/π0.5 不是因为它一定比 LingBot-VLA-v2 更适合最终产品，而是因为 RLInf 已经存在
OpenPI 的 SFT、DAgger batch 接口，以及一条 Isaac Lab + π0.5 + PPO 的参考配置。它需要新增 Berkeley
适配，却不需要先发明整个 RL 接口。LingBot-VLA-v2 保留为长期推荐方案：复用本方案的数据和环境，
待其 RL-facing noise/log-probability、DAgger batch 和 RLInf model adapter 补齐后，再切换到 GRPO。

第一阶段只做 Reach。Push、Hook/Carry、双臂协作都不能用于判断这条基础链路是否打通。

## 2. 为什么先解决数据和闭环，而不是继续训练

### 2.1 已有实验给出的信号

已有 Berkeley 文档、采集脚本和评测记录显示：

- 单胸部相机的 held-out open-loop action MAE 曾达到约 `0.061`，但 Reach 闭环仅约 `8/16`；
- recovery、padding、平衡采样等尝试没有稳定改善 Reach，平衡采样甚至有负作用；
- 一版 recovery 数据存在状态与动作对齐问题，说明低 loss 不能证明控制样本正确；
- DLS 规划器在旧的 16 个 seed 上也只有 `8/16`，加入较好的 nullspace 处理后约 `9/16`；
- 工作空间审计显示旧 seed 中有 3 个目标的理论最小误差仍超过 4 cm 成功阈值；
- 因此旧的 `13/16` 理论上限本身没有安全余量，不适合作为新训练的主验收集。

这些事实共同说明：当前首先需要证明“同一个观察、同一个动作、同一个时间步”从环境一直流到
LeRobot、SFT、在线 rollout 和部署，而不是继续扩大数据或增加训练轮数。

上述数字的本地证据来自
`docs/design/berkeley_humanoid_lite_vla_rlinf_design.md`、
`docs/plans/task12_reach_recovery_plan.md`、
`outputs/vla/lingbot_v2/chest_rgbd_v1_formal_1000/task12_step2520/reach_closed_loop_metrics.json` 和
`outputs/vla/lingbot_v2/chest_rgbd_state_aligned_recovery_frame_1000_v2/diagnostics/global_workspace/reach_workspace.json`。
它们是旧分布的诊断证据，不作为新 acceptance 的成绩。

### 2.2 本方案要排除的四类混淆

| 混淆 | 典型表象 | 本方案的隔离方式 |
|---|---|---|
| 目标不可达 | 专家和模型都失败 | 先做工作空间审计，只从带余量的可达域采样 |
| 数据错位 | open-loop loss 下降，闭环不动或振荡 | 强制 `(obs_t, action_t, obs_{t+1})` 契约和单步回放 |
| 模型适配错误 | 相机/关节维度被填充或重排 | 单相机、10D 黄金向量、禁止隐式复制和字典序排序 |
| RL 指标错误 | shaped reward 为正就被记为成功 | success 只来自环境终止项或显式 info |

## 3. 数据来源能否适配 Berkeley/LingBot

用户提出的数据来源包括遥操、人类操作视频、运动规划器和仿真。它们不是互斥选项，但接入难度和
监督质量不同。

| 来源 | 能否直接适配当前 10D Reach | 适合的模型/用途 | 当前建议 |
|---|---:|---|---|
| 遥操 | 可以 | OpenPI、LingBot-v2 的 SFT/DAgger；真实分布 | 后续真实数据主来源，但不是最快仿真验证 |
| 运动规划器 | 可以，而且动作标签最直接 | OpenPI/π0.5 SFT、DAgger teacher | MVP 首选 |
| 仿真 | 可以，是环境和扰动来源 | 生成 planner/teleop rollout；PPO 在线交互 | MVP 必选 |
| 单目人类视频 | 不能直接产生可信 10D 动作 | 视觉表征预训练、任务分段、目标/关键点条件 | 暂不进入第一版动作 SFT |
| 多视角/带人体姿态视频 | 间接可以 | 经手臂 retarget、IK、时序优化后生成弱标签 | 作为第二阶段补充，不替代 planner ground truth |

人类视频直接适配 10D 的主要缺口不是模型名称，而是不可观测的机器人关节动作。至少需要相机标定、
人体/手部姿态恢复、左右手身份、机器人 retarget、碰撞和关节约束，以及时序重采样。由此得到的仍是
弱标签。最快全链路不应把它放在关键路径上。

模型选择建议：

1. 现在使用 OpenPI/π0.5 + planner/simulation，最短验证 RLInf 全链路。
2. 链路通过后，将相同 LeRobot 数据接入 LingBot-VLA-v2 做 SFT 对照。
3. 真机遥操数据成熟后，混合仿真 planner 数据与少量真实 correction data。
4. 人类视频只在需要扩大视觉/任务多样性时进入，不直接冒充 10D expert action。

## 4. 范围、非目标和完成定义

### 4.1 MVP 范围

- 任务：`Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0`；
- 机器人：全身 articulation 保留，但 root 固定，只有 10 个手臂关节受策略控制；
- 观察：一张胸部 `224×224 RGB uint8`、10D 当前关节位置、自然语言任务；
- 动作：10D 绝对关节位置目标；
- 物理/控制：200 Hz / 20 Hz；
- 模型：RLInf OpenPI PyTorch 路径中的 π0.5；
- 训练：planner demonstrations → SFT → DAgger → PPO；
- 部署：RLInf checkpoint 独立加载到 Isaac 固定 seed 评测 runner；
- 硬件：只定义接口和安全门，不执行电机、CAN、IMU 或遥操命令。

### 4.2 非目标

- 不在 MVP 中训练 Push 或双臂协作任务；
- 不将旧 16-seed 集作为唯一验收集；
- 不复制胸部图像伪装成腕部相机；
- 不把 depth、目标真值、Jacobian、planner 内部状态喂给学生；
- 不直接把失败 episode 删除后声称数据全成功；
- 不以 open-loop MAE、checkpoint 编号或两次 smoke iteration 声称策略收敛；
- 不在第一版实现 LingBot-VLA-v2 的 GRPO；
- 不做真实机器人部署。

### 4.3 全链路完成定义

只有同时满足以下条件，才称为“RLInf 全链路已验证”：

1. planner 在独立、可达、有余量的固定 seed 上成功率至少 95%，无安全违规；
2. LeRobot 数据通过 schema、时序、动作回放、episode/seed 切分检查；
3. SFT checkpoint 可独立加载，并在 64 个固定可达 seed 上达到至少 50%；
4. DAgger 相对同一 SFT 基线提高至少 10 个百分点，且干预率下降；
5. PPO 相对同一 DAgger checkpoint 再提高至少 10 个百分点；
6. 最终策略在独立 64-seed 验收集达到至少 80%，安全违规为 0；
7. 评测 runner 不依赖训练 worker 的内存状态，能够从 checkpoint、normalization 和 manifest 重建；
8. 每阶段都有指标 JSON、逐 episode manifest 和视频证据。

门槛是阶段准入条件，不是承诺模型必然一次达到。如果前一阶段未通过，后续训练必须停止。

## 5. 总体架构

~~~mermaid
flowchart LR
    E["Berkeley Reach<br/>Isaac Lab"] --> P["可达目标采样<br/>运动规划器"]
    P --> C["RLInf CollectEpisode<br/>LeRobot 数据"]
    C --> V["数据契约验证<br/>单步回放"]
    V --> S["OpenPI/π0.5<br/>SFT"]
    S --> B["固定 seed<br/>闭环基线"]
    B --> D["DAgger<br/>学生执行 / 规划器标注"]
    D --> R["PPO<br/>chunk-level rollout"]
    R --> X["独立仿真部署<br/>指标 + 视频"]
    X -. "复用环境与数据" .-> L["LingBot-VLA-v2<br/>SFT → DAgger → GRPO"]
~~~

### 5.1 代码责任边界

Berkeley 仓库负责“机器人和任务真相”：

- 关节/相机/动作/频率契约；
- 可达目标生成、固定 seed 和旧 seed 审计；
- planner 及其资格测试；
- 显式 success、failure、target distance 和 reset seed；
- joint limit、max delta、非有限值、终止后的动作屏蔽；
- 接受测试和最终仿真部署入口。

RLInf 仓库负责“训练系统和分布式闭环”：

- Berkeley Isaac wrapper 和 env registration；
- LeRobot writer/reader 与在线 episode buffer；
- OpenPI Berkeley data config、policy transform；
- SFT、DAgger、PPO worker；
- checkpoint、normalization、训练状态和 rollout 指标；
- 训练配置与 worker/GPU 布局。

不允许两边各自维护一份手写关节顺序。RLInf adapter 应从已安装 Berkeley package 导入契约，或者读取
由 Berkeley 导出的、带 hash 的 contract manifest；测试再与硬编码 golden vector交叉验证。

## 6. 不可漂移的环境和控制契约

### 6.1 10D 关节顺序

唯一允许的顺序是：

~~~text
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
~~~

该顺序必须贯穿：

- Isaac observation；
- Isaac action；
- planner output；
- LeRobot `state` 和 `actions`；
- normalization statistics；
- OpenPI input/output transforms；
- DAgger expert replacement；
- PPO rollout；
- deployment runner；
- 所有逐关节指标。

任何 `sorted(joint_names)`、字典迭代或 10D→14D→10D 的静默转换都应视为错误。

### 6.2 观察契约

| 逻辑字段 | 来源 | dtype/shape | 学生可见 |
|---|---|---|---:|
| `image` | `camera_chest` 的 RGB，逻辑名 `camera_top` | `uint8 [224,224,3]` | 是 |
| `state` | 上述 10 关节当前位置 | `float32 [10]` | 是 |
| `task` | Reach 自然语言指令 | UTF-8 string | 是 |
| `target_distance` | 被选手到目标距离 | `float32 scalar` | 否，仅指标 |
| `selected_hand` | 目标手 | enum/bool | 不直接输入，语言应表达 |
| depth | `distance_to_image_plane` | sidecar | 否，仅审计 |
| planner/Jacobian state | privileged | sidecar | 否 |

第一版只有一个图像特征。RLInf/OpenPI config 中腕部相机 mask 必须为 false；不得重复 `camera_top` 来满足
三相机模板。训练和部署都必须对相机数量、键名、尺寸、dtype fail fast。

语言模板应保持语义简单且可审计，例如：

- `Reach the red target with the left hand.`
- `Reach the blue target with the right hand.`

训练/验证可以对同义模板做不交叉的模板切分，但 MVP 不需要大量语言增强。

### 6.3 动作契约

策略输出是：

~~~text
action_t: float32 [10], absolute joint-position target in radians
~~~

环境执行前必须按相同顺序：

1. 检查 shape 正好为 10；
2. 检查全部 finite；
3. 按实际 soft joint limits 裁剪；
4. 相对当前关节位置执行每控制步最大变化限制；
5. 将“请求动作”和“最终执行动作”分开记录；
6. LeRobot `actions` 存最终实际发送给环境的动作，而不是裁剪前请求；
7. 一旦该 env done，后续 chunk action 不再影响仿真状态。

现有 Berkeley `clip_arm_targets` 已提供 joint limit 与 max delta 逻辑。max delta 初值保持现有评测使用的
`0.08 rad/control-step`；如果改变，应产生新的 contract version 和数据集版本。

### 6.4 时间契约

- simulation dt：`0.005 s`，即 200 Hz；
- decimation：10；
- observation/action 数据频率：20 Hz；
- OpenPI model action horizon：10 步；
- 每次部署只执行前 5 步后重规划；
- execution horizon：`5 / 20 = 0.25 s`。

“模型输出 10 步”和“环境实际执行 5 步”必须使用不同变量名。建议：

~~~text
model_action_horizon = 10
execution_horizon = 5
control_hz = 20
~~~

collector 永远先读 `obs_t`，再由 teacher/student 生成 `action_t`，执行后得到 `obs_{t+1}`。writer 只存
`(obs_t, executed_action_t)`；next observation 留在下一 frame 或 episode terminal metadata 中。

## 7. 可达目标、seed 和专家资格

### 7.1 为什么要重建 seed 集

旧 16-seed 适合做回归和失败审计，不适合做主验收。至少以下旧 seed 被工作空间分析标记为超过 4 cm
成功阈值：

| seed | 手 | 理论最小距离 |
|---:|---|---:|
| 50006 | left | 0.063778 m |
| 50010 | left | 0.050207 m |
| 50012 | left | 0.048067 m |

它们应放入 `legacy_unreachable_audit`，不能混入成功率分母，也不能静默删除。评测报告要同时列出：

- reachable acceptance success；
- legacy unreachable residual distance；
- 目标采样器拒绝率和拒绝原因。

### 7.2 可达域生成

不要只按手工 XYZ box 声称“可达”。每个候选目标应经过离线/在线资格判断：

1. 由 reset seed 生成候选目标和初始关节；
2. 使用 joint-limited IK/优化求可行姿态；
3. 要求最优末端距离小于 `success_threshold - reachability_margin`；
4. 要求所有关节距 soft limit 至少有设定余量；
5. 用真实 Isaac articulation 执行 planner rollout；
6. 要求连续 3 个控制步距离小于 4 cm；
7. 无 non-finite、joint-limit failure、异常 first jump；
8. 保存 seed、目标、IK residual、最小 joint margin、planner 结果。

初始建议 `reachability_margin = 0.015 m`，即资格 residual 至少小于 2.5 cm。该值必须通过 planner 分布
测量后固定，而不是为提高通过率任意缩小。

### 7.3 数据/验证/验收切分

切分单位必须是 episode 和 seed，不是 frame：

| split | 用途 | seed 与其他 split 重叠 |
|---|---|---:|
| train | planner demonstrations、DAgger rollout | 否 |
| validation | SFT loss、closed-loop 选 checkpoint | 否 |
| acceptance | 每阶段固定 64-seed 最终比较 | 否 |
| legacy audit | 旧 seed、不可达/边界诊断 | 可单独报告，不进入主分母 |

为了防止只记住目标外观，target position cell 和语言模板也应在 manifest 中记录。最终 acceptance 至少
覆盖 left/right、near/mid/far 三档，并报告每个 bucket，而不是只报告总平均。

### 7.4 planner 准入门槛

planner 在任何数据规模化之前必须：

- 在独立 reachable seed 上成功率 ≥95%；
- left/right 各自 ≥95%，不能由一侧掩盖另一侧；
- 0 次 joint-limit/non-finite/first-jump/终止后动作违规；
- 成功时 hold 3 steps；
- 输出是真正执行的 10D absolute target；
- 可用同一个 seed 完整重放。

若 planner 自身低于门槛，不能用更多 planner 数据补救模型。

## 8. LeRobot 数据设计

### 8.1 采用 RLInf 原生字段

每一 frame 的 canonical schema：

| 字段 | dtype/shape | 含义 |
|---|---|---|
| `image` | `uint8 [224,224,3]` | 当前胸部 RGB |
| `state` | `float32 [10]` | 当前 10D joint position |
| `actions` | `float32 [10]` | 当前实际执行 absolute target |
| `task` | string | 当前语言指令 |
| `done` | `bool [1]` | 该 action 后是否结束 |
| `is_success` | `bool [1]` | episode 最终是否成功 |
| `intervene_flag` | `bool [1]` | 当前 frame 是否由 expert 接管/标注 |
| `segment_id` | `uint8 [1]` | DAgger/intervention segment |

episode manifest 还要包含：

- dataset/contract/schema version；
- episode id、reset seed、split、task、selected hand、distance bucket；
- frame count、start/end timestamp、control_hz；
- success/failure/timeout；
- initial/final/min target distance；
- max action delta、min joint margin；
- planner version 或 policy checkpoint id；
- image/frame missing count，要求正式数据为 0；
- normalization stats id；
- Berkeley/RLInf package provenance，不能依赖 Git hash，可用文件清单 SHA-256。

depth、目标坐标、Jacobian、planner residual 和 reachability qualification 写入 sidecar/audit manifest，不进入
学生的 model input features。

### 8.2 严格对齐

一条 episode 的内存形式应是：

~~~text
observations = [obs_0, obs_1, ..., obs_T]
actions      = [act_0, act_1, ..., act_(T-1)]
infos        = [info_0, info_1, ..., info_T]
~~~

writer 取 leading T observations，并逐项验证：

~~~text
frame_i = {
  image: obs_i.image,
  state: obs_i.state,
  actions: executed_action_i,
  done: terminated_i or truncated_i
}
~~~

正式 Berkeley collection 不接受“缺字段就跳过 frame”。RLInf
`CollectEpisode._buffer_to_lerobot_ep` 当前会对缺失 state/action/image 或泄漏 final_info 的 frame 执行
continue。Berkeley strict mode 必须改成：

1. 任一必需字段缺失，整条 episode 标为 invalid；
2. 抛出包含 rank/env/episode/frame/key 的错误；
3. 不提交部分 episode；
4. manifest 记录 invalid reason；
5. smoke 模式可以继续跑其他 env，但进程最后必须非零退出。

这项改动应该做成通用 `strict_required_fields` 配置，默认保持其他 RLInf 环境兼容，Berkeley 设置为 true。

### 8.3 单步存储、训练时构造 chunk

collector 只写 20 Hz 单步 action。OpenPI loader 根据 anchor frame 在训练时构造 10-step action chunk：

- episode 内不足 10 步时使用最后有效动作 padding；
- 同时生成 `action_is_pad`；
- padded action 不参与 SFT loss；
- chunk 不跨 episode；
- chunk 不跨 terminal；
- DAgger intervention mask 与 action pad mask 分开；
- PPO execution mask 在首次 done 后为 0。

不要让 collector 直接写重复 chunk，否则同一未来动作被多次编码，容易制造泄漏和对齐错误。

### 8.4 成功、失败和数据选择

所有尝试都保留在 raw dataset；训练选择由 manifest 明确控制：

- initial SFT：只用 planner-qualified successful demonstrations；
- validation：独立 successful demonstrations，不与 train seed 重叠；
- DAgger：保留学生成功和失败 rollout，训练使用 expert 标注的有效帧；
- PPO：不从 LeRobot 随机重放代替 on-policy rollout；
- 失败 episode 不静默删除，它们用于 distribution shift、planner failure 和 reachability 审计。

`is_success` 是 episode 结果，不能替代 frame-level `done`。也不能通过 `reward > 0` 推断成功。

### 8.5 规模递增策略

| 阶段 | 数据量 | 目的 | 通过后才允许 |
|---|---:|---|---|
| schema smoke | 32 episodes | writer/reader、时序、单 batch、回放 | 256-episode SFT |
| first SFT | 256 train + 64 validation | 验证可学习和闭环 | DAgger |
| scale | 约 1000 episodes | 覆盖 near/mid/far 与视觉扰动 | 仅在 SFT/DAgger门槛通过后 |

数据量是初值，不是越大越好。32 条数据若不能 overfit 或回放，收集 1000 条只会扩大错误。

### 8.6 必须通过的数据检查

1. schema：字段、dtype、shape、fps、相机数完全匹配；
2. finite：state/action/reward/指标全部 finite；
3. bounds：action 在 joint limit 内，delta 不超过 contract；
4. timing：timestamp 精确为 0.05 s 网格；
5. alignment：随机 frame 在 Isaac 中从 `state_t` 执行 `action_t`，方向与记录一致；
6. terminal：只在最后有效 action 标 done，terminal 后无有效 action；
7. split：episode/seed 不重叠；
8. image：非空、非冻结、无缺帧；
9. task：语言与 selected hand 一致；
10. statistics：只在 train split 计算 normalization，validation/acceptance 只读取。

## 9. RLInf 代码审计和明确缺口

### 9.1 已可复用的部分

| RLInf 位置 | 可复用能力 |
|---|---|
| `rlinf/envs/wrappers/collect_episode.py` | 通用 episode buffer、pickle/LeRobot 写入、intervention 字段 |
| `rlinf/data/lerobot_writer.py` | state/action/done/success/intervene/segment/image schema |
| `rlinf/workers/sft/fsdp_vla_sft_worker.py` | OpenPI、LingBot 等 VLA SFT worker |
| `rlinf/models/embodiment/openpi/openpi_action_model.py` | OpenPI SFT、LeRobot、DAgger batch preparation |
| `rlinf/workers/actor/fsdp_dagger_policy_worker.py` | intervention trajectory 提取与在线 SFT update |
| `rlinf/envs/isaaclab/venv.py` | Isaac subprocess 环境桥 |
| `examples/embodiment/config/isaaclab_franka_stack_cube_ppo_openpi_pi05.yaml` | π0.5 + Isaac + PPO actor-critic/GAE/chunk 参考 |
| `rlinf/models/embodiment/openpi/dataconfig/isaaclab_dataconfig.py` | Isaac OpenPI transform 的参考结构 |

### 9.2 不能直接复用的部分

1. `requirements/install.sh` 接受 `berkeley_humanoid`，但只完成 Berkeley packages 安装，不代表已有
   Berkeley env wrapper、data config、policy transform 和全链路配置。
2. 现有 Isaac wrapper/transform 针对 Franka Stack Cube，动作是 7D，相机和 observation key 均不同。
3. `IsaaclabBaseEnv._record_metrics` 当前用 `step_reward > 0` 累积 `success_once`。Berkeley reward 含正
   progress，因而会把普通靠近误记为成功。
4. `IsaaclabBaseEnv.step` 把真实 env infos 丢弃后传入空字典，显式 success/failure 无法上送。
5. `IsaaclabBaseEnv.chunk_step` 即使某个 env 在 chunk 中间 done，仍会执行该 env 的剩余 action。
6. `CollectEpisode._buffer_to_lerobot_ep` 会静默跳过缺失 frame，不符合正式数据要求。
7. DAgger HuggingFace rollout 路径默认 expert 是另一个模型 checkpoint，并通过
   `forward_inputs["model_action"]` 取 expert action；Berkeley teacher 是环境内 privileged planner。
8. 现有 RLInf LingBot adapter 是旧版、RoboTwin 定制逻辑，包含 14D/75D 重排和多相机假设，不是
   `/data/kk/lingbot-vla-v2` 的 55D FlowMatchingV2。
9. LingBot-VLA-v2 的 flow ODE `sample_actions` 在未提供 noise 时会抽取高斯初始 noise，也允许调用方
   传入 noise；但当前没有向 RLInf 暴露可追踪的 sampled noise、old/new log-probability 和 RL batch
   接口。问题不是“完全没有随机性”，而是随机变量与 policy objective 尚未形成可验证契约。

这些不是配置改名可以解决的问题。必须先修正 env/info/chunk 语义，再进行在线训练。

## 10. Berkeley Isaac wrapper 设计

### 10.1 建议新增类

在 RLInf 新增：

~~~text
rlinf/envs/isaaclab/berkeley_humanoid_env.py
  BerkeleyHumanoidReachEnv(IsaaclabBaseEnv)
~~~

职责：

- 构造 `Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0`；
- 将 Isaac observation 包装为单相机、10D state、task；
- 原样保留 CUDA tensor，避免不必要 CPU 往返；
- 读取 environment termination manager 的 success/failure；
- 暴露 target distance、selected hand、seed、joint margin；
- 接受 `[B,10]` absolute targets；
- 支持部分 env reset 和可复现 seed；
- 为 planner teacher 提供 privileged action RPC，但不把 privileged data 放入 student observation。

对应环境配置建议新增：

~~~text
examples/embodiment/config/env/isaaclab_berkeley_reach.yaml
~~~

关键字段至少包括：

~~~yaml
env_type: isaaclab
init_params:
  id: Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0
  task_description: Reach the instructed target with the selected hand.
  num_envs: 4
max_episode_steps: 200
auto_reset: true
ignore_terminations: false
action_dim: 10
model_action_horizon: 10
execution_horizon: 5
control_hz: 20
strict_success_info: true
strict_done_mask: true
~~~

这里的 `num_envs: 4` 是在线 smoke 初值，不是正式训练规模。

### 10.2 修正 info/success

通用 Isaac base wrapper 应保留原始 infos：

~~~text
obs, reward, terminated, truncated, infos = env.step(action)
infos = record_metrics(reward, terminated, infos)
~~~

Berkeley success 的唯一权威来源是：

1. 环境 termination manager 的 `success` term，或
2. wrapper 明确构造的 `infos["success"]`。

`success_once` 应为历史 OR：

~~~text
success_once |= infos["success"].bool()
~~~

failure、timeout 也分别保存。若 `strict_success_info=true` 而 info 缺失 success，立即失败，禁止回退到
reward 符号。

### 10.3 修正 chunk terminal mask

对每个 env 维护 `alive[B]`。第 k 个 action 前：

- alive 为 false 的 env 不再执行新策略 action；
- 发送最后安全 target 或 no-op 只为保持 batch shape；
- reward、value bootstrap、logprob、advantage 对 done 后位置 mask 为 0；
- 保存首次 terminal step；
- auto-reset 只能在整段所需 terminal observation 已保留后发生。

返回值需要同时包含：

~~~text
raw_terminations[B,K]
raw_truncations[B,K]
valid_step_mask[B,K]
first_done_index[B]
terminal_observation
~~~

这不仅影响指标，也影响 PPO return 和 GAE。只在 chunk 最后一列搬运 done 会把 terminal 后的无效 reward
当成真实 rollout。

### 10.4 planner expert bridge

MVP teacher 不应被包装成另一个巨型 VLA checkpoint。建议定义最小接口：

~~~text
env.expert_action(obs, env_ids) -> {
  raw_action: float32[B,10],
  valid: bool[B],
  diagnostics: ...
}
~~~

DAgger rollout worker 在取得 student action 后：

1. 按 beta/intervention policy 决定哪些 env 需要 expert；
2. 向 env worker 请求 planner raw action；
3. 使用与 student 完全相同的 Berkeley/OpenPI output transform、joint clip 和 max delta；
4. 执行被选择的 action；
5. info 同时记录 student requested、expert requested、executed action；
6. `intervene_flag` 与 `segment_id` 标注实际接管范围。

不能直接把 planner action 填入现有 `model_action` 而绕过 normalization。应扩展 DAgger API，让
`prepare_dagger_sft_batch` 明确接收 raw robot action，再由 OpenPI data transform 归一化。

## 11. OpenPI/π0.5 Berkeley 适配

### 11.1 为什么是第一选择

RLInf 当前 OpenPI 路径具备：

- LeRobot SFT loader；
- `prepare_lerobot_sft_batch`；
- `prepare_dagger_sft_batch`；
- FSDP SFT worker；
- Isaac π0.5 PPO 参考；
- actor-critic、value head、GAE 和 chunk-level rollout。

本机 `/data/kk/models` 审计未发现 OpenPI checkpoint，只有 Qwen3/LingBot 相关权重。因此第一阶段的
前置条件包括：确定 π0.5 base checkpoint 来源、许可证和校验值。没有权重时不能拿随机初始化 smoke
冒充策略验证。

### 11.2 建议新增 data config

~~~text
rlinf/models/embodiment/openpi/dataconfig/berkeley_dataconfig.py
config name: pi05_berkeley_reach
~~~

与现有 `pi05_isaaclab_stack_cube` 分开，不能用条件分支不断扩展 Franka transform。

输入 transform：

- `image` → OpenPI base image slot；
- wrist/extra image slot 使用 absent mask，不复制图像；
- `state[10]` → Berkeley state；
- `task` → prompt；
- `actions[...,10]` → Berkeley action；
- normalizer 只从 train split statistics 加载；
- action horizon 固定 10；
- padded action 生成独立 mask。

输出 transform：

- 从模型 action tensor 只取 contract 指定 10D；
- 反归一化为 radians absolute targets；
- 验证 shape/finite；
- 不做 7D Franka translation/rotation/gripper conversion；
- 将 joint clip/max delta 留给共享 Berkeley safety adapter；
- 同时保留 pre-clip 和 executed action 供审计。

### 11.3 normalization

normalization statistics 应包含：

- 10D state 每维统计；
- 10D action 每维统计；
- 数据集 id、train episode ids、contract version、计算实现版本；
- 文件 SHA-256。

训练、DAgger、PPO 和 deployment 必须加载同一个 stats id。禁止 acceptance 数据参与 statistics。若
DAgger 数据显著改变分布，默认冻结初始 SFT stats；只有经过 A/B 验证才能发布新 stats version，避免
checkpoint 语义随在线数据漂移。

### 11.4 不能沿用的 Franka 假设

- action_dim 7；
- translation/rotation/gripper action；
- 两路相机；
- Franka proprio keys；
- Stack Cube prompt；
- 以终止或 reward 代表成功；
- 128 env 是通用资源配置。

## 12. SFT 方案

### 12.1 分阶段训练

#### S0：单 batch 与 32-episode overfit

目标不是泛化，而是证明数据和 loss 正确：

- 从 32 episode 构造一个固定 batch；
- 固定 random seed；
- 关闭随机增强；
- 训练至 masked action loss 显著接近 0；
- 反归一化第一个有效 action；
- 与原始 LeRobot 10D action 逐维比较；
- 在同一初始状态执行一小段，动作方向必须一致。

若不能 overfit，优先检查 pad mask、action normalization、相机 key、state/action shift 和关节顺序。

#### S1：256 train + 64 validation

- 所有 episode 来自 qualified planner；
- train/validation seed 不重叠；
- 训练监控 total loss、有效 action 数、每维 MAE、pad ratio；
- checkpoint selection 同时考虑 validation masked action loss 和固定 seed closed-loop success；
- 不按 training loss 最低自动选择。

### 12.2 loss 与 mask

SFT 只对真实未来时间步和真实 10 个关节计算 action loss：

~~~text
valid = not action_is_pad
loss = sum(per_action_loss * valid) / max(sum(valid) * 10, 1)
~~~

如果 OpenPI 内部使用 flow matching loss，mask 应作用到最终 per-token/per-dimension loss，而不能仅将
padded target 填 0。intervention mask 不用于初始纯 planner SFT。

需要额外记录：

- 每个 horizon offset 的 MAE；
- left 5D/right 5D MAE；
- selected arm 与 non-target arm MAE；
- 第一个执行 action 的 MAE；
- 最大 delta clip rate。

### 12.3 SFT 准入门槛

进入 DAgger 前必须：

- 32-episode overfit 通过；
- held-out LeRobot batch 能完整前向/反向；
- 反归一化 action 与原始 action 对齐；
- 64 reachable acceptance seed 成功率 ≥50%；
- left/right 分组结果均非退化；
- 0 次 non-finite、joint limit、terminal 后动作违规；
- checkpoint 在新进程独立加载结果一致。

open-loop MAE 只作为诊断，不单独构成准入。

## 13. DAgger 方案

### 13.1 DAgger 的目的

SFT 只见过 planner 自己访问的状态。闭环学生的一次小误差会产生训练集之外的新相机图像和关节状态，
后续误差会累积。DAgger 的职责是收集这些“学生导致的状态”，再由 qualified planner 给出正确动作。

MVP 使用：

~~~text
student controls rollout distribution
planner labels visited states
beta controls whether expert action is actually executed
~~~

`only_save_expert=False`。否则数据只剩 planner 接管后的干净片段，最需要学习的学生偏离状态反而丢失。

### 13.2 必须区分三个动作

每个 DAgger frame 可能存在：

| 字段 | 含义 |
|---|---|
| `student_requested_action` | 学生原始 10D 输出 |
| `expert_label_action` | planner 对同一个 `obs_t` 的 10D 标签 |
| `executed_action` | beta/intervention 决策和安全裁剪后实际执行的动作 |

canonical LeRobot `actions` 仍表示 `executed_action`，不能悄悄改成未执行的 expert label。在线 DAgger
training buffer 应另存 `expert_label_action` 和 `expert_label_valid`。如需归档到 LeRobot，则新增显式
feature，而不是复用 `actions`。

`intervene_flag=true` 仅表示这一帧实际由 expert action 控制；它不等于“存在 expert 标签”。在 planner
计算成本允许时，每个有效 visited state 都应有 expert label。这能让 beta 逐步下降时仍有监督信号。

### 13.3 对 RLInf DAgger worker 的修改

当前 `fsdp_dagger_policy_worker.py` 的 buffer 路径调用：

~~~text
traj.extract_intervene_traj(mode="all")
~~~

这只保留整个 action chunk 都被干预的片段。Berkeley 适配需要两种明确模式：

1. `execution_intervention`：现有行为，用于统计实际接管；
2. `expert_labeled`：选择 `expert_label_valid` 的帧/chunk，用 expert label 作为 SFT target。

推荐新增而不是改变其他任务默认语义：

~~~text
algorithm.dagger.training_target: expert_label
algorithm.dagger.require_full_chunk_label: true
algorithm.dagger.archive_executed_action: true
~~~

若 horizon 尾部没有完整 expert label，可使用 pad mask；不能把 student executed action 混入 expert target。
`prepare_dagger_sft_batch` 必须在 OpenPI normalization 前选择 `expert_label_action`。

### 13.4 beta 与回合设计

先使用简单、可解释的三轮计划：

| round | beta 初值建议 | rollout 重点 | 退出条件 |
|---|---:|---|---|
| D0 | 0.50 | 轻度偏离、验证标签/执行对齐 | 无错位、无安全错误 |
| D1 | 0.25 | 学生主导、覆盖 recovery states | 成功率上升、干预率下降 |
| D2 | 0.10 | 接近部署分布 | 对 SFT 至少 +10 pp |

beta 表示“实际执行 expert action”的概率/策略，不表示 expert 是否生成标签。具体数值只作为首轮配置，
若 student 初始成功率刚过 50%，可以按 safety intervention 触发而非纯随机，但所有触发规则必须写入
manifest。

每轮固定：

- 相同 acceptance seeds 只用于评测，不写入训练；
- 新 train seeds 用于 rollout；
- student checkpoint、planner version、beta 和 policy/expert action 全量可追踪；
- 每轮训练后从干净进程评测；
- 只在指标通过时进入下一轮。

### 13.5 DAgger 指标和门槛

至少记录：

- success rate 与 left/right、near/mid/far 分组；
- intervention frame rate；
- intervention segment count/length；
- expert label valid rate；
- student-expert L1/L2、按 horizon 和关节分组；
- recovery success：首次偏离后是否最终成功；
- planner invalid rate；
- clip rate、joint margin、first jump；
- 学生执行占比。

进入 PPO 前：

- 相对同一 acceptance set 的 SFT 成功率提高至少 10 个百分点；
- intervention rate 随轮次下降，而不是靠降低 beta 人为下降；同时报告 safety-triggered rate；
- planner label valid rate 接近 100%；
- 0 次数据错位、non-finite、joint-limit 和 done 后有效动作；
- DAgger checkpoint 可独立加载；
- 若 DAgger 退化，回到最优 SFT，不用退化 checkpoint 启动 PPO。

## 14. 为什么 OpenPI MVP 用 PPO，而不是 GRPO

第一轮设想可以沿 LingBot 路线使用 GRPO，但结合 RLInf 实际代码后，MVP 改为 PPO：

- RLInf 已有 `isaaclab_franka_stack_cube_ppo_openpi_pi05.yaml`；
- 该配置明确使用 `loss_type: actor_critic`、`adv_type: gae`、value head 和 chunk-level
  reward/logprob；
- 对 Berkeley 主要是 7D/相机/环境语义适配；
- 若现在选择 GRPO，还需要同时证明 group sampling、同初态复现、组内 reward 方差和大模型显存预算；
- 最短链路的目标是验证数据→训练→在线 RL→部署，不是比较 RL 算法。

LingBot-VLA-v2 长期路线仍建议 GRPO，因为它可围绕同初态多样 rollout 做 group-relative update；但必须
先实现随机 flow sampler 和可靠 log-probability。

## 15. PPO 方案

### 15.1 初始化和冻结基线

PPO 只允许从通过 DAgger 门槛的 checkpoint 启动。启动 artifact 必须同时含：

- OpenPI model weights；
- value head 初始化策略；
- SFT/DAgger normalization stats；
- OpenPI config name `pi05_berkeley_reach`；
- 10D contract manifest；
- environment/reward manifest；
- DAgger acceptance report。

第一次 PPO 不改变 Berkeley reward 权重、target distribution、action clip 和 episode length。否则无法区分
RL update 与环境重定义的贡献。

### 15.2 算法初值

沿用 RLInf 已验证参考结构，首轮建议：

~~~yaml
algorithm:
  loss_type: actor_critic
  adv_type: gae
  reward_type: chunk_level
  logprob_type: chunk_level
  normalize_advantages: true
  update_epoch: 3
  gamma: 0.99
  gae_lambda: 0.95
  clip_ratio_high: 0.2
  clip_ratio_low: 0.2
  value_clip: 0.2
  kl_beta: 0.0

actor:
  optim:
    lr: 5.0e-6
    value_lr: 1.0e-4
    clip_grad: 1.0
  model:
    action_dim: 10
    num_action_chunks: 5
    num_steps: 5
    add_value_head: true
    openpi:
      config_name: pi05_berkeley_reach
      num_images_in_input: 1
      value_after_vlm: true
      detach_critic_input: true
~~~

这是基于现有 Franka config 的最小差分，不是可直接运行的完整配置。正式文件应继承 RLInf Hydra defaults，
并通过 config composition test 检查所有解析值。

`num_action_chunks=5` 在参考配置中实际对应每次送给环境执行的动作数，应在 Berkeley config 中重命名或
注释为 execution horizon，避免与模型 10-step horizon 混淆。

`actor.model.num_steps=5` 是 OpenPI flow 的 denoising/integration steps，不是控制步数，也不是 action
horizon。配置解析测试必须同时断言：

~~~text
openpi action_horizon = 10
RLInf num_action_chunks / execution_horizon = 5
OpenPI num_steps / denoise_steps = 5
~~~

### 15.3 reward 语义

第一版沿用 Berkeley Reach 已定义的 reward 结构：

| term | 当前权重 | 目的 |
|---|---:|---|
| progress | 20.0 | 每步距离改善 |
| distance | -0.5 | 保持接近目标的压力 |
| success | 5.0 | 进入 4 cm 并满足 hold |
| action_change | -0.005 | 抑制振荡 |
| joint_limit | -1.0 | 保持关节余量 |
| non_target_motion | -0.002 | 抑制非目标手乱动 |

成功标签只来自 `reach_success` termination；reward 正负只用于 optimization。PPO report 必须将 shaped
return 与 binary success 分开。

训练前用脚本验证每个 reward term：

- 朝目标移动时 progress 为正；
- 远离时 progress 为负；
- 未达到 threshold 时 success 为 0；
- 达到但未 hold 3 steps 时不能终止成功；
- joint limit penalty 在边界增大；
- terminal 后 reward mask 为 0。

### 15.4 chunk-level return、GAE 和 bootstrap

一个策略 decision 执行最多 K=5 个 20 Hz action。对 env b 定义有效步数 `k_b ≤ 5`。chunk reward：

~~~text
R_b = sum over j in [0, k_b) of gamma^j * r_(b,j)
~~~

下一状态折扣为 `gamma^k_b`。如果是：

- success/failure termination：不 bootstrap；
- time limit truncation：从真实 terminal observation bootstrap；
- 正常完整 chunk：从 chunk 后 observation bootstrap。

必须使用 `valid_step_mask`；不能将 done 后 no-op reward、自动 reset 后新 episode reward，或错误的最后
observation 合并进前一 chunk。

### 15.5 policy stochasticity 与 logprob 一致性

PPO rollout 中记录的 action 必须是：

1. 从当前 policy distribution 采样；
2. 与计算 old logprob 的同一个 latent/noise 和 action 表示对应；
3. 经 output transform 反归一化；
4. 执行前安全裁剪另行记录。

如果 clip 后动作与 sampled action 不同，至少记录 clip mask/rate。若 clip 频繁发生，PPO objective 与
环境执行分布不一致，必须先修 action distribution/normalization，而不是忽略。

smoke test 必须验证：

- old/new logprob shape 和 finite；
- value shape 和 finite；
- ratio 在 update 前接近 1；
- KL、clip fraction、entropy 可解释；
- advantage 在 valid mask 上标准化；
- masked token/chunk 不贡献 loss；
- optimizer step 后权重确实改变；
- checkpoint resume 后下一批结果一致到合理容差。

### 15.6 PPO 规模和停止条件

不能直接复制 Franka 的 128 train env / 32 eval env，因为 OpenPI、Isaac 相机和 4×4090 的显存布局不同。

采用测量驱动：

1. 1 env 单 rollout；
2. 4 env、2 个 PPO update 的端到端 smoke；
3. 逐步增加 8/16/32 env，记录每 GPU peak memory、step latency、相机开销；
4. 选择保留至少 15% 显存余量的最大稳定配置；
5. 再决定 formal rollout batch 和 global batch。

PPO 达标：

- 相对 frozen DAgger checkpoint 同一 64-seed acceptance 提高至少 10 pp；
- 最终至少 80%；
- 95% Wilson interval 一并报告，避免 64 个样本被误读为精确值；
- safety violations 为 0；
- left/right 和 near/mid/far 没有明显塌缩；
- return、success、value error、KL、clip fraction 均无发散；
- 至少两个独立训练 seed 验证趋势；若资源只够一个，报告为 provisional，不称稳定结论。

若 success 连续多个 evaluation window 下降、KL/clip 激增或 safety violation >0，立即停止并回滚到
输入 DAgger checkpoint，不能靠继续跑掩盖崩溃。

## 16. 仿真部署设计

### 16.1 为什么不先做 checkpoint conversion

RLInf 的 `sft2deploy.py` 面向特定 OpenPI PyTorch SFT 到 legacy deploy 的转换，不足以证明包含 value/RL
状态的 PPO actor 能正确部署。MVP 最可靠的方式是：

- 只加载 PPO actor 所需 policy weights；
- 使用同一 `pi05_berkeley_reach` transform 和 normalization；
- 在独立 Python 进程创建 Isaac env；
- 不实例化 optimizer、value loss 或训练 channel；
- 禁用 teacher/planner；
- 从 manifest 重建相机、action 和 timing contract。

后续如果需要导出轻量格式，再单独设计 actor-only conversion 和数值一致性测试。

RLInf runner 的原生保存输入应指向
`.../checkpoints/global_step_<N>/actor`，而不是随手复制某个单独 weights 文件。部署 manifest 应从该
step directory 收集 actor config、policy weights 和对应 stats/contract；optimizer/value head 可以不在
inference 中实例化，但其存在与否不能影响 actor key 加载。

### 16.2 独立 runner

建议 Berkeley 仓库新增：

~~~text
scripts/vla/eval_rlinf_openpi.py
~~~

它只负责：

1. 读取 checkpoint directory；
2. 校验 contract/stats/config hash；
3. 构造单相机 OpenPI inference policy；
4. 构造 `Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0`；
5. 按 20 Hz、模型 horizon 10、执行 horizon 5 闭环；
6. 在固定 acceptance seed 上运行；
7. 写逐 episode JSONL、summary JSON 和 MP4；
8. 非零退出表示 schema、加载、安全或门槛失败。

它不得 import PPO runner 的全局单例或复用训练中的 env 对象。只有这样才能证明 deployment artifact
足够自包含。

### 16.3 输出目录

建议结构：

~~~text
outputs/vla/rlinf_openpi/<run_id>/
├── contract.json
├── checkpoint_manifest.json
├── evaluation_config.yaml
├── episodes.jsonl
├── summary.json
├── videos/
│   ├── seed_<id>.mp4
│   └── ...
└── checksums.sha256
~~~

summary 至少包含：

- total/reachable/legacy episode counts；
- success rate 与 Wilson interval；
- left/right、near/mid/far；
- mean/median/p90 final 和 minimum target distance；
- time-to-success；
- action clip rate、max first jump、min joint margin；
- timeout/failure/non-finite 数；
- per-episode video path；
- checkpoint、stats、contract、environment config identity。

### 16.4 固定 seed 使用规则

- train、validation 和 acceptance seed registry 作为带版本的数据文件；
- runner 默认只读 acceptance；
- CLI 明确选择 `--split acceptance`；
- 修改目标分布或成功阈值生成新 registry version；
- 不因为某个模型失败而临时替换 seed；
- legacy unreachable 独立运行并明确不计主成功率。

### 16.5 未来真机接口，不执行

仿真 actor 后续接真实控制器前，需要新增边界：

~~~text
VLA requested 10D target
  -> contract/order validation
  -> measured-state freshness
  -> joint soft/hard limit
  -> velocity/delta/acceleration limiter
  -> watchdog and inference timeout
  -> operator enable + e-stop
  -> low-level target transport
~~~

真机还必须确认：

- 仿真与硬件 joint name/sign/zero offset 一一对应；
- 胸部相机标定、曝光和延迟；
- inference 超时保持或回安全姿态的策略；
- 无命令/旧命令 watchdog；
- 急停、操作空间和旁观人员安全；
- 小幅单关节 dry-run，再低速双臂；
- 明确用户授权后才运行 CAN、电机、IMU 或遥操。

本 MVP 不执行这些步骤。

## 17. 运行环境与 4×4090 布局

### 17.1 不修改权威 Isaac 容器

Berkeley 当前验证的 `isaac-lab-template` 容器有固定 Isaac Lab、Python 和 RSL-RL 版本。RLInf
`pyproject.toml` 又可能通过 uv override 选择不同 PyTorch 版本。直接在权威容器内运行完整
`uv sync` 可能破坏 CUDA/Isaac ABI。

推荐先构建派生镜像：

~~~text
isaac-lab-template (保持不变)
  -> Dockerfile.rlinf-openpi
     安装 Berkeley packages
     安装 RLInf editable
     安装最小 OpenPI 依赖
     不覆盖 Isaac 已验证 torch/CUDA
~~~

构建前生成 dependency compatibility matrix，至少比较：

- Python；
- torch、torchvision、CUDA；
- Isaac Sim/Isaac Lab；
- transformers、tokenizers；
- JAX 是否真的需要；
- flash-attn/xformers；
- LeRobot、datasets、av；
- Ray/worker runtime。

先通过 import、CUDA tensor、Isaac subprocess、OpenPI forward smoke。若依赖确实冲突，再使用 RLInf
heterogeneous/node_groups 为 env worker 和 model worker 指定不同 interpreter；不要一开始就引入跨环境
复杂度。

### 17.2 GPU 初始布局

SFT：

~~~text
GPU 0-3: OpenPI FSDP（具体 shard strategy 经显存 smoke 决定）
Isaac: 不运行
~~~

在线 DAgger/PPO 首个 smoke：

~~~text
GPU 0-3: actor/rollout/env 按 RLInf 参考配置 collocate
env count: 1 -> 4 -> 8... 逐级 profile
~~~

只有出现可证明的 OOM、吞吐或 Isaac context 争用，才拆分：

~~~text
GPU 0-2: actor/rollout
GPU 3: Isaac env/render
~~~

固定写死“128 env”或“GPU3 永远做仿真”都不是可靠设计。正式配置由 profile artifact 决定。

### 17.3 权重前置条件

开始 SFT 前必须记录：

- π0.5 base model 的精确来源；
- 本地绝对路径；
- 许可证/使用限制；
- 文件 checksum；
- RLInf/OpenPI config 与权重架构匹配；
- 离线加载成功。

本地当前未发现 OpenPI 权重，因此这是明确的外部前置条件，而不是代码已经就绪。

## 18. 文件级实施清单

以下是建议变更，不表示本文档阶段已经实施。

### 18.1 Berkeley Humanoid Lite

| 文件 | 变更 |
|---|---|
| `source/.../tasks/manipulation/contracts.py` | 导出 contract version、10D manifest、统一 safety validation |
| `source/.../tasks/manipulation/fixed_hand_env_cfg.py` | 保持 20 Hz/10D；补齐可达 seed、显式 info 所需接口 |
| `source/.../tasks/manipulation/mdp/*` | success/failure/distance/seed 结构化暴露；不改变既有 reward 语义 |
| `scripts/vla/analyze_reach_workspace.py` | 生成 reachable/legacy registry 和 margin 报告 |
| `scripts/vla/scripted_expert.py` | 封装批量 planner teacher API、版本和 diagnostics |
| `scripts/vla/collect_lerobot.py` | 复用或迁移为 RLInf strict collector 的参考；保留 alignment validator |
| `scripts/vla/validate_dataset.py` | 增加 split、replay、manifest、checksum、frame fail-fast |
| `scripts/vla/eval_rlinf_openpi.py` | 新增 actor-only 独立部署评测 |
| `configs/vla/reach_seed_registry*.yaml` | 新增版本化 train/validation/acceptance/legacy seeds |
| `tests/vla/*` | contract、action order、alignment、success、done mask、checkpoint load tests |

`source/...` 只是表格中的缩写，实施时必须使用真实包路径
`source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/...`。

### 18.2 RLInf

| 文件 | 变更 |
|---|---|
| `rlinf/envs/isaaclab/isaaclab_env.py` | 保留 infos；显式 success；chunk valid mask；正确 terminal/reset |
| `rlinf/envs/isaaclab/berkeley_humanoid_env.py` | 新增 Berkeley wrapper 和 planner RPC |
| `rlinf/envs/__init__.py` 或实际 factory | 注册 Berkeley wrapper，不只安装 package |
| `rlinf/envs/wrappers/collect_episode.py` | strict required fields；expert label 与 executed action 分离 |
| `rlinf/data/lerobot_writer.py` | 可选 expert label feature、contract metadata、20 Hz 单相机 |
| `rlinf/data/embodied_io_struct.py` | expert-labeled trajectory selection 与 valid-step mask |
| `rlinf/workers/rollout/hf/huggingface_worker.py` | 支持 env-side raw expert action 和统一 transform |
| `rlinf/workers/actor/fsdp_dagger_policy_worker.py` | 按 expert label 训练，不限于全 intervention chunk |
| `rlinf/models/embodiment/openpi/dataconfig/berkeley_dataconfig.py` | 新增 10D/单相机 LeRobot transforms |
| `rlinf/models/embodiment/openpi/dataconfig/__init__.py` | 注册 `pi05_berkeley_reach` |
| `rlinf/models/embodiment/openpi/policies/berkeley_policy.py` | 新增 inference input/output transform |
| `examples/embodiment/config/env/isaaclab_berkeley_reach.yaml` | 新增环境配置 |
| `examples/embodiment/config/isaaclab_berkeley_reach_sft_openpi_pi05.yaml` | 新增 SFT 配置 |
| `examples/embodiment/config/isaaclab_berkeley_reach_dagger_openpi_pi05.yaml` | 新增 DAgger 配置 |
| `examples/embodiment/config/isaaclab_berkeley_reach_ppo_openpi_pi05.yaml` | 新增 PPO 配置 |
| `tests/...` | 通用 wrapper 回归 + Berkeley 集成测试 |

应尽量新增 Berkeley-specific transform，而不是修改 Franka transform 使其同时支持两个不相干的 contract。

## 19. 分阶段实施和停止门

### Phase 0：冻结 contract 与 runtime

交付：

- 10D/action/camera/timing contract JSON；
- reachable seed registry v1；
- planner qualification report；
- derived container dependency report；
- OpenPI checkpoint manifest。

停止门：planner <95%、依赖/权重无法离线加载、contract test 不通过，均不得收集正式数据。

### Phase 1：32-episode 数据闭环

交付：

- RLInf strict LeRobot dataset；
- writer→reader→OpenPI batch；
- 单步 Isaac action replay；
- 32-episode overfit；
- 数据 manifest/checksum。

停止门：任何 frame 缺失、错位、动作顺序错误、不能 overfit，不得扩数据。

### Phase 2：首个 SFT

交付：

- 256 train + 64 validation；
- SFT checkpoint 与 stats；
- open-loop 分解指标；
- 64 acceptance seed 闭环报告和视频。

停止门：success <50% 或任一安全错误，不得做 DAgger。

### Phase 3：DAgger

交付：

- env-side planner bridge；
- student/expert/executed 三动作审计；
- D0-D2 data/checkpoint；
- intervention/recovery 指标。

停止门：相对 SFT <+10 pp、干预/标签语义不清或数据错位，不得做 PPO。

### Phase 4：PPO

交付：

- 4-env 两 update smoke；
- GPU/env-count profile；
- formal PPO checkpoint；
- RL 指标、两训练 seed 趋势（资源不足时标 provisional）。

停止门：相对 DAgger <+10 pp、最终 <80%、安全违规、KL/value 发散均不得称完成。

### Phase 5：独立仿真部署

交付：

- actor-only runner；
- 新进程 checkpoint reload；
- 64 acceptance + legacy audit；
- JSONL/summary/video/checksum；
- 确认不依赖训练进程状态。

该阶段通过才称 RLInf data collection → SFT → RL → deployment 全链路打通。

### Phase 6：任务扩展

顺序保持：

~~~text
Reach
  -> hand collision validation
  -> Push
  -> Hook/Carry
  -> Bimanual Pinch
~~~

每个新任务都重做 planner qualification、数据/seed registry 和 acceptance，不能直接继承 Reach 成功率。

## 20. 验证矩阵

| 层 | 必须验证 | 失败最可能说明 |
|---|---|---|
| 1. contract unit | 10D golden order、single camera、dtype、clip、20 Hz | adapter 基础错误 |
| 2. overfit | 32 episodes / fixed batch 接近零 masked loss | data/loss/mask 错误 |
| 3. collection integration | 真实 Isaac reset/step/writer/reader/replay | obs-action 时序错误 |
| 4. SFT closed loop | independent process + 64 reachable seeds | distribution shift/模型能力 |
| 5. DAgger alignment | student/expert/executed 三动作和 label mask | teacher bridge/在线数据错误 |
| 6. PPO smoke | 2 updates、logprob/value/GAE/done mask/resume | RL objective 或 rollout 错误 |
| 7. deployment | actor-only load、固定 seed、视频、checksums | artifact 不完整/训练部署漂移 |

### 20.1 contract golden vector

测试使用人为可辨识向量：

~~~text
state  = [0,1,2,3,4,5,6,7,8,9] * small_scale
action = [10,11,12,13,14,15,16,17,18,19] * small_scale
~~~

经过 LeRobot、normalization、OpenPI batch、output transform 后，每一维必须回到原索引。不能只测 shape。

### 20.2 时序脉冲测试

构造一个 episode：

- `obs_t.state` 只有第 t 维/标记变化；
- `action_t` 只有对应标记；
- 运行 writer/reader/chunk loader；
- 检查 anchor t 的第 0 action 正好是 `action_t`，不是 `action_(t+1)`；
- episode 尾部 pad mask 正确；
- terminal 后全部无效。

这是比观察训练 loss 更直接的 off-by-one 检查。

### 20.3 success 语义回归

构造三种轨迹：

1. 有正 progress 但未进入 4 cm；
2. 进入 4 cm 但未 hold 3 steps；
3. 进入并 hold 3 steps。

只有第 3 条可设置 success。该测试直接防止 RLInf 现有 `step_reward > 0` 回归。

### 20.4 independent checkpoint load

保存后关闭所有 worker，启动新进程：

- 读取 config、weights、stats、contract；
- 对固定 observation 计算 action；
- 与保存前 eval mode action 比较；
- 执行一个固定 seed；
- 检查无 optimizer/Ray channel/teacher 依赖。

## 21. 观测、日志和可追溯性

每个阶段都应有机器可读 manifest。建议统一 run identity：

~~~text
<model>-<stage>-<task>-<contract_version>-<timestamp>
~~~

训练日志至少包含：

### 数据/SFT

- dataset id、episode/frame count、split overlap；
- masked loss、pad ratio、每 horizon/关节 MAE；
- image/state/action finite 与 bounds；
- normalization stats id。

### DAgger

- beta、student/expert execution ratio；
- expert label coverage；
- intervention rate/segments；
- student-expert distance；
- recovery success。

### PPO

- episodic return 与 binary success；
- reward term 分解；
- policy/value loss；
- old/new logprob、ratio、KL、entropy、clip fraction；
- value explained variance/error；
- advantage mean/std；
- valid action/chunk count；
- FPS、rollout/update time、GPU peak memory。

### 部署

- checkpoint/config/stats/contract checksum；
- seed、target、selected hand；
- per-step target distance、action delta、joint margin；
- success/failure/timeout；
- video 与 episode JSON 的一一对应。

不允许只保存 TensorBoard 曲线而没有 episode 级证据。

## 22. LingBot-VLA-v2 后续推荐路线

### 22.1 可复用资产

OpenPI MVP 通过后，下列内容全部复用：

- Berkeley Reach env；
- reachable seed registry；
- 20 Hz 单胸部相机 LeRobot 数据；
- 10D absolute action contract；
- planner qualification 和 DAgger teacher bridge；
- success/info/chunk done 修复；
- acceptance/deployment runner 的环境侧；
- 指标、manifest 和安全门。

因此先做 OpenPI 不是丢弃 LingBot 工作，而是在建立一个可比较的训练系统基准。

### 22.2 不能复用旧 RLInf LingBot adapter

RLInf 当前 `rlinf/models/embodiment/lingbotvla` 是旧版 RoboTwin 定制：

- hard-coded RobotwinDataset/stats；
- 14D/75D action reorder；
- 三相机复制/映射；
- 没有通用 LeRobot/DAgger batch；
- 与本地 LingBot-VLA-v2 的 Qwen3-VL + FlowMatchingV2 + 55D contract 不一致。

长期实现应新增 `lingbotvla_v2` adapter，不要在旧 adapter 里堆 Berkeley 特例。

### 22.3 55D 到 10D 映射

现有 Berkeley LingBot-v2 配置已经使用 `max_state_dim=55`、`max_action_dim=55`，native
`FeatureTransform` 的 active state/action 是 10D。数据配置里 `arm.position: 14` 是 v2 feature family
声明，但 robot config 的两个 origin slice 合计只有 10 维；不能把这个声明误解为给环境补 4 个动作。

长期 adapter 应直接复用并冻结 native v2 FeatureTransform 的已验证语义：

- 10 个 contract joints 映射到固定 slot；
- 其余 45 维填 0；
- `joint_mask` 只有前述固定 slot 为 true；
- `action_is_pad` 与 joint mask 同时进入 loss；
- 输出只按同一 slot 提取回 10D；
- canonical LeRobot action 保持 10D absolute target；
- `subtract_state: true` 只在 FeatureTransform 内把 absolute target 转为 model-internal relative action，
  `unapply` 必须恢复 10D absolute target；
- 不经过 RLInf v1 的 14D/75D RoboTwin reorder；
- 单胸部相机，其他 image masks 为 false。

映射文件必须版本化并用 55D golden vector round-trip 测试。

LingBot-v2 的首个对照实验保留当前 model chunk horizon 50、execution horizon 5、20 Hz；不要把
OpenPI 的 model horizon 10 误套给 LingBot。两者都每 0.25 s 重规划，因此部署比较仍然公平，但模型
内部预测长度要在 manifest 中分别记录。

### 22.4 LingBot-v2 SFT

建议步骤：

1. 在同一 32 episode 上做 fixed-batch overfit；
2. 接入 RLInf FSDP VLA SFT worker；
3. 实现 `prepare_lerobot_sft_batch`；
4. 复用 256+64 数据和相同 acceptance；
5. 与 OpenPI 按 success、计算量、延迟、clip rate 对照，而不是只比 loss。

如果 LingBot SFT 达不到 OpenPI 基线，先定位 transform/mask，再决定是否扩大数据。

### 22.5 LingBot-v2 DAgger

实现 `prepare_dagger_sft_batch`，复用 env-side planner raw action。与 OpenPI 相同地分开：

- student requested；
- expert label；
- executed；
- intervention flag；
- pad/joint/valid-step masks。

现有 `sample_actions` 可用随机高斯初始 noise，也允许显式传入 noise，因此可以用于 SFT 闭环、
DAgger student rollout 和 group 多样性原型；但它尚未把 noise identity、采样密度和 old/new
log-probability 串入 RLInf trajectory，所以不足以直接计算 PPO/GRPO policy ratio。

### 22.6 LingBot-v2 GRPO 必要改造

进入 GRPO 前必须增加：

- RL-facing stochastic flow sampling API；
- 可复现且写入 trajectory 的 noise seed/noise tensor；
- sampled action/latent 的 log-probability 或 RLInf 所需 surrogate；
- old/new policy 一致的 logprob 计算；
- 10D joint mask 与 action pad mask；
- group 内同一 reset state/target 的严格复现；
- 多样 rollout，不能 group 内全相同；
- KL/reference policy；
- chunk terminal valid mask；
- actor-only deployment path。

GRPO group 建议围绕同一个 reset seed，显式传入多个可追踪初始 noise 来采样 rollout。只有组内 reward
有方差时，group-relative advantage 才有意义。若 noise 未真正改变行为或组内 reward 无方差，GRPO
不应启动。

### 22.7 LingBot 路线准入

~~~text
OpenPI 全链路通过
  -> LingBot-v2 32-episode overfit
  -> LingBot-v2 SFT ≥ 可用闭环门槛
  -> LingBot-v2 DAgger ≥ SFT +10 pp
  -> stochastic/logprob numerical tests
  -> 4-env GRPO smoke
  -> formal RL
  -> actor-only sim deployment
~~~

## 23. 风险表与应对

| 风险 | 早期信号 | 应对/停止条件 |
|---|---|---|
| OpenPI 权重缺失或许可证不合适 | 本地无法加载 | 先解决 artifact；不以随机权重替代 |
| Torch/Isaac/OpenPI ABI 冲突 | import/CUDA/subprocess 失败 | derived image matrix；必要时 hetero interpreters |
| planner 标签质量不足 | expert <95%、valid rate 低 | 修 planner/目标域，不扩大数据 |
| 旧不可达 seed 污染 | expert 与模型同时失败 | reachable acceptance 与 legacy audit 分开 |
| obs/action off-by-one | overfit 可行但回放方向错误 | pulse test、strict writer、单步 replay |
| 单相机被模板复制 | image mask 看似 3 路 | Berkeley-specific transform、键数量断言 |
| success 被 reward 误判 | 一移动就 success_once | 显式 info + 三轨迹回归测试 |
| terminal 后继续动作 | episode 指标异常、GAE 偏差 | alive/valid-step mask、terminal observation |
| DAgger 只学接管片段 | intervention 降但成功不升 | 独立 expert label 字段，训练 visited states |
| PPO clip 与执行动作偏离 | clip rate 高、ratio 无意义 | 修 normalization/distribution，频繁 clip 时停止 |
| RL 破坏 SFT 能力 | success/KL 快速恶化 | early stop，保留 frozen DAgger baseline |
| 训练部署 transform 漂移 | 新进程结果不同 | stats/contract checksum、actor-only golden obs |
| 显存配置照搬 Franka | OOM/吞吐差 | 1→4→8... profile，保留 15% 余量 |
| 人类视频弱标签噪声 | retarget residual/碰撞高 | 不进入 MVP action SFT，独立弱数据权重 |

## 24. 多轮反思记录

### 反思一：模型可能不是第一问题

最初容易把“LingBot 没训练出来”归因于模型容量、采样平衡或训练步数。但旧 seed 的不可达分析、planner
自身成功率和 recovery 对齐问题说明，继续训练无法区分环境上限与模型失败。因此方案先冻结固定基座
10D contract，并增加 reachable margin、planner qualification、严格时序回放。

遗漏检查结果：

- 加入旧不可达 seed 独立审计；
- 加入 episode/seed split，防止 frame leakage；
- 加入 first action 与 joint order golden test；
- 不把 depth/target truth 泄漏给学生。

### 反思二：有 SFT 和 DAgger 代码不等于闭环正确

RLInf 确实支持 OpenPI SFT/DAgger，但现有 Isaac success 来自 `reward > 0`、infos 被丢弃、chunk terminal
后仍执行动作；现有 DAgger 又偏向模型 expert 和完整 intervention chunk。仅写 YAML 会产生“程序能跑、
语义错误”的假全链路。

遗漏检查结果：

- 将 planner 设计为 env-side privileged teacher；
- 分离 student/expert/executed 三动作；
- canonical action 始终表示实际执行动作；
- DAgger 用独立 expert label 训练 visited states；
- PPO/GAE 使用 valid-step mask 和真实 terminal observation；
- success 只来自显式 termination/info。

### 反思三：最快 RL 不应选择改造最多的算法

长期目标倾向 LingBot-VLA-v2 + GRPO。LingBot-v2 已能从高斯初始 noise 做 flow ODE sampling，但当前
没有 RLInf v2 adapter、trajectory-level noise identity 和 old/new logprob；OpenPI 则已有 Isaac PPO
actor-critic 参考。为了验证 RLInf 全链路，MVP 改为 OpenPI PPO，把 LingBot GRPO 作为复用同一
环境/数据的后续路线。

遗漏检查结果：

- 明确本机缺少 OpenPI checkpoint，是前置条件；
- 不直接复制 Franka 128-env 资源规模；
- 优先同一 derived Isaac container，只有实测冲突才用 heterogeneous workers；
- deployment 直接加载 RLInf actor checkpoint，避免未经验证的 SFT conversion；
- 增加 4-env 两 update 的 PPO smoke 和 independent-process load；
- 明确真实机器人不在 MVP 执行。

### 反思四：最终门槛不能只看总成功率

即使总成功率达到 80%，也可能全部来自 right/near bucket，或 evaluation seeds 泄漏。最后一次完整性
检查因此增加：

- left/right、near/mid/far 分组；
- Wilson interval；
- acceptance seed registry 版本化；
- safety 为硬约束；
- 至少两个 RL seed 才称稳定，否则标 provisional；
- 指标 JSON、逐 episode JSONL 和视频三者可互相定位。

## 25. 决策摘要

### 已决定

- 固定基座、10D 双臂设计保留；
- 第一任务只做 Reach；
- 第一条完整链路用 OpenPI/π0.5；
- expert 来源为 Isaac 内运动规划器；
- LeRobot 是 canonical 离线/归档格式；
- 20 Hz 单步采集，模型 horizon 10，执行前 5 步；
- 初始 SFT → DAgger → PPO；
- PPO 使用 actor-critic + GAE + chunk-level；
- 部署先做独立 Isaac 仿真；
- LingBot-VLA-v2 作为后续推荐路线并保留完整适配计划；
- 不执行硬件；
- 不使用 Git。

### 需要实施时再以测量确定

- π0.5 base checkpoint 的具体 artifact；
- compatible derived image 的精确依赖版本；
- SFT FSDP shard strategy；
- PPO formal env 数与 global batch；
- DAgger beta 是否需要 safety-triggered 调整；
- reachable margin 在 planner 分布验证后的最终值。

这些不是开放的架构问题，而是 Phase 0/性能 smoke 的测量结果。任何改变都要记录在 run manifest，不能
隐式漂移。

## 26. 参考代码索引

Berkeley 当前权威入口：

- `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/contracts.py`；
- `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/fixed_hand_env_cfg.py`；
- `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/config/berkeley/__init__.py`；
- `scripts/vla/collect_lerobot.py`；
- `scripts/vla/scripted_expert.py`；
- `scripts/vla/validate_dataset.py`；
- `scripts/vla/analyze_reach_workspace.py`；
- `scripts/vla/eval_lingbot_v2.py`；
- `scripts/vla/check_feature_transform.py`；
- `configs/vla/berkeley_humanoid_lite_lingbot_v2_4x4090.yaml`；
- `docs/design/berkeley_humanoid_lite_vla_rlinf_design.md`；
- `docs/plans/task12_reach_recovery_plan.md`。

RLInf 当前关键入口：

- `/data/kk/RLinf/requirements/install.sh`；
- `/data/kk/RLinf/rlinf/envs/isaaclab/isaaclab_env.py`；
- `/data/kk/RLinf/rlinf/envs/isaaclab/venv.py`；
- `/data/kk/RLinf/rlinf/envs/wrappers/collect_episode.py`；
- `/data/kk/RLinf/rlinf/data/lerobot_writer.py`；
- `/data/kk/RLinf/rlinf/data/embodied_io_struct.py`；
- `/data/kk/RLinf/rlinf/workers/sft/fsdp_vla_sft_worker.py`；
- `/data/kk/RLinf/rlinf/workers/rollout/hf/huggingface_worker.py`；
- `/data/kk/RLinf/rlinf/workers/actor/fsdp_dagger_policy_worker.py`；
- `/data/kk/RLinf/rlinf/models/embodiment/openpi/openpi_action_model.py`；
- `/data/kk/RLinf/rlinf/models/embodiment/openpi/dataconfig/isaaclab_dataconfig.py`；
- `/data/kk/RLinf/rlinf/models/embodiment/openpi/policies/isaaclab_policy.py`；
- `/data/kk/RLinf/examples/embodiment/config/isaaclab_franka_stack_cube_ppo_openpi_pi05.yaml`；
- `/data/kk/RLinf/rlinf/models/embodiment/lingbotvla`；
- `/data/kk/lingbot-vla-v2`。

## 27. 最终实施判据

本设计的核心不是“把四个脚本依次运行”，而是建立一条可以被反证的链路：

~~~text
环境能成功
  AND 数据描述了真实执行
  AND SFT 能闭环
  AND DAgger 修正学生访问分布
  AND PPO 使用正确 success/done/logprob
  AND 新进程能只靠 artifacts 重建策略
~~~

任何一个 AND 条件失败，都应停在对应阶段修复，而不是进入下一阶段。按此顺序完成后，OpenPI 结果会
成为 LingBot-VLA-v2 的可比较基线；届时模型差异才不会再与数据、环境、时序和部署差异混在一起。

## 28. Task 13 实测修订与反思（2026-08-05）

### 28.1 formal split 必须做动态资格筛选

第一次 formal collection 证明，仅让 `planner_qualification` 通过动态 rollout、再把同一静态 reachable contract
外推到 train/validation，并不能保证 D1 的 raw success ≥95%。失败不是 LeRobot successful view 能修饰掉的数据问题，
而是 seed target contract 缺少动态验证。因此 formal seed 的生成边界修订为：

~~~text
static kinematic reachability
  -> exact scripted planner in single-env Isaac rollout
  -> retain only real dynamic successes
  -> balance side × distance buckets
  -> freeze disjoint train/validation/acceptance registry
  -> collection and raw/view validation
~~~

train candidates 的动态通过率为 346/385（89.8701%），validation candidates 为 94/103（91.2621%）。这两个透明
通过率必须保留，不能只展示筛选后 100% 的 formal collection。筛选后的 train 256 和 validation 64 均 100% 成功，说明
采集 gate 通过，但不意味着 planner 对原始候选分布有 100% 泛化能力。

### 28.2 transition validator 的方向判定必须区分惯性串扰与 action shift

真实 episode 中存在 state delta 与 command delta 点积略为负、但夹角接近正交的跨关节惯性串扰。把任何负点积都定义为
“action/state 反向”会误报正确数据。全量扫描 256 条训练 episode 后，真实最小 cosine 为 -0.1276，而人工 swapped-action
fixture 为 -1。因此强反向阈值固定为 cosine ≤ -0.25，并同时要求 state motion norm ≥0.005 rad；弱负投影继续计入
`weakly_opposed_transitions` 审计，不作为 alignment failure。最关键的真实性门仍是独立 Isaac 首步重放，16/16 样本的
initial/executed/next state error 均为 0。

### 28.3 normalization provenance 需要两层 manifest

内部 `view_manifest.json` 只能证明 raw→view mapping，不能替代 Task 13 冻结的 dataset manifest。stats metadata 必须同时记录：

- 内部 view manifest path/SHA-256；
- frozen train dataset manifest path/SHA-256 与 `split=train`；
- dataset root 与 frozen manifest root 完全一致。

validation 和 acceptance 不参与统计。重复输出目录若任一 checksum 不一致则拒绝复用。

### 28.4 四卡是要实测的起点，不是可绕过 RAM 证据的目标

四张 4090 的显存足够并不代表四个 π0.5 worker 的 CPU 初始化副本能容纳在 125.63 GB 节点内存。真实四卡 profile 在
step 0 前达到 119.71 GB，被 Ray 的 95% 内存门终止；每个 worker 约 14.1–15.2 GB RSS，Isaac Kit 约 20.7 GB。
继续提高 Ray 阈值会把可诊断失败变成系统 OOM，不采用。两卡 FSDP 把初始化内存降到约 88 GB；通过梯度累积保持
global batch=16 和 5,000 个 optimizer steps 不变。该回退只改变并行布局，不改变数据、初始化模型、损失或优化目标。

### 28.5 本轮三次遗漏检查

1. 数据层：检查了 raw failure 是否被 view 隐藏、seed/initial-state checksum 是否跨 split、真实执行动作能否 replay；结果通过。
2. 训练入口：检查了 stats 是否错误绑定内部 view 而非 frozen train manifest；发现并修复 provenance 缺口后才启动 SFT。
3. 资源层：检查了“四卡可见”是否被误当作“四卡可训练”；保存真实失败 profile 后才回退两卡，未修改 global batch 或
   optimizer-step 数。

当前 formal artifact 采用 `v4` 后缀是不可覆盖原则的结果；早期 v1/v3 失败诊断保留，不作为训练输入。后续 checkpoint
selection 和 acceptance 必须使用同一 v4 registry、validation、stats 与 manifest，禁止回退到隐式 `latest`。
