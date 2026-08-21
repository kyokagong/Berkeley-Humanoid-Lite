# Task 12 Reach 修复计划

## 1. 目标和边界

目标是在不降低现有安全边界、不缩窄 held-out 分布、不修改 Task 12 成功判定的前提下，将
Berkeley Humanoid Lite + LingBot-VLA-v2 的固定 Task 12 闭环结果提升到：

- Reach：至少 13/16，即 ≥80%；
- Push：至少 10/16，即 ≥60%；
- 两项均无 environment failure、non-finite action chunk 或协议错误。

固定评测使用 Reach seed `50000–50015`、Push seed `1050000–1050015`。通过固定 seed 后，还要使用
一组未参与采集和调参的新 seed 复验，防止针对 16 条轨迹过拟合。C5 通过前，RLinf Task 13–18
继续阻塞。

本轮不做以下事情：

- 不放宽 0.04 m、连续保持 3 step 的 Reach 成功条件；
- 不放宽 joint-limit 或 max-delta safety clipping；
- 不把 held-out 范围改回 formal 范围；
- 不把 open-loop MAE 作为闭环通过条件；
- 不同时修改模型结构、采样策略、数据分布后仅运行一次训练；
- 不使用 mock 数据、mock LingBot、mock Isaac 或回放结果代替真实执行。

## 2. 修复前基线

当前权威 checkpoint 是胸部单 RGB-D 契约训练的 step 2520，动作模型仍只消费单路 224×224 RGB，
Depth 仅作为 shadow telemetry。

| 项目 | step 1000 | step 2520 | 门槛 |
|---|---:|---:|---:|
| Reach Task 12 | 6/16 = 37.5% | 8/16 = 50.0% | ≥80% |
| Push Task 12 | 3/16 = 18.75% | 13/16 = 81.25% | ≥60% |
| Reach held-out open-loop MAE | 0.090635 | 0.075418 | 仅诊断 |
| Push held-out open-loop MAE | 0.066293 | 0.055336 | 仅诊断 |
| Reach action clip ratio | 19.06% | 9.89% | 仅诊断 |

step 2520 的 8 个 Reach 失败全部是 200-step `time_out`，没有 environment failure，且
`non_finite_chunks=0`。左右手成功率均为 50%：左手 5/10、右手 3/6。

失败 episode 的中位数：

- 初始距离：0.1262 m；
- 最佳距离：0.0605 m；
- 最终距离：0.0696 m；
- 进展：0.0601 m。

这说明主失败模式不是完全不会 Reach，而是完成粗接近后在最后约 2–3 cm 停滞、振荡或离开最近点。

## 3. 已确认的原因和证据

### 3.1 formal 与 Task 12 的距离分布错配

Task 12 初始距离与成功率：

| 初始距离 | Episodes | 成功率 |
|---|---:|---:|
| `<0.08 m` | 5 | 4/5 = 80.0% |
| `0.08–0.12 m` | 5 | 3/5 = 60.0% |
| `≥0.12 m` | 6 | 1/6 = 16.7% |

formal Reach 中初始距离 `>0.12 m` 仅 4/128 = 3.1%，Task 12 中则为 6/16 = 37.5%。因此模型对
远距离目标的训练覆盖不足。held-out 范围扩大是预先冻结的泛化评测，不应通过缩窄评测来掩盖问题。

### 3.2 scripted expert 缺少闭环恢复状态

当前数据几乎全部是专家成功轨迹，没有包含模型偏离后的 overshoot、停滞、反向移动、动作限幅后恢复
和 0.04–0.08 m 终段纠偏状态。open-loop 改善而闭环仍失败，符合行为克隆 covariate shift。

### 3.3 frame-level 采样使 Push 占主导

formal 数据包含相同的 128 Reach 和 128 Push episodes，但帧数为：

- Reach：2775，27.3%；
- Push：7390，72.7%。

LingBot 当前使用普通 shuffled distributed sampler，按 frame index 采样，没有 task/episode balance。
因此相同 episode 数没有产生相同训练权重。

### 3.4 时间 padding 未进入训练 loss mask

训练 `chunk_size=50`。Reach 轨迹较短，约 65.2% action time slots 是 episode 尾部 padding；Push
约为 42.4%。数据管线传递 `action_is_pad`，但模型 loss 只使用 canonical joint mask，没有排除
padding time slots。这是明确的训练契约缺口，但其闭环影响必须通过单变量 A/B 训练确认。

### 3.5 单目视觉可能限制终段三维精度

当前动作模型只消费胸部单路 RGB 和手臂关节状态。失败视频显示手臂在接近目标时可能遮挡目标，且
Reach 场景缺少 Push 的桌面/物体平面参照。该项与“粗接近有效、终段失败”一致，但需要 oracle
target pose 或真实 RGB-D 输入对照才能确认因果。

## 4. 已排除或不是首要原因

- 左右手：两侧均为 50%，不是单侧映射错误；
- 非有限 action：最终评测为 0；
- safety clipping：成功/失败 clip ratio 都约 10%，不能通过放宽安全范围修复；
- Depth shadow：当前不参与 action，且 stale frame 为 0；
- 仿真推理延迟：同步推理时 simulator 暂停，不是当前 Task 12 失败主因；约 1.14 s 延迟仍是未来
  真机部署阻塞项；
- 单纯训练步数：1000→2520 已显著改善 open-loop 和 clipping，但没有解决远距离 Reach。

## 5. 分阶段实施

### R0：冻结基线和可复现性

1. 保存本计划中的基线指标和所有输入路径。
2. 固定 Task 12 seeds、held-out profile、success threshold、execution horizon、安全裁剪和模型初始化。
3. 每轮只改变一类变量，输出独立目录、训练配置、checkpoint、open-loop 与 closed-loop 报告。

退出条件：所有基线文件可读，基线聚合结果可从 JSON 重新计算。

### R1：修复时间 padding loss

1. 在 LingBot-VLA-v2 loss 入口把时间有效 mask `~action_is_pad` 与 `joint_mask` 合并。
2. 对 shape、dtype、device 和 repeat loss 模式做显式校验。
3. 用真实 transform batch 验证 padded slots 对 loss 的贡献为 0，有效 slots 保持原权重。
4. 从同一基础模型、同一 seed 做 padding-only A/B；不从已受旧 loss 影响的 step2520 checkpoint
   直接续训来宣称因果。

退出条件：测试证明 padded loss 为 0，且至少完成一轮可比较的小规模真实训练。

### R2：任务/episode 均衡采样

1. 使用最小实现保证每个全局 batch 的 Reach/Push 期望权重为 1:1。
2. 采样按 episode 平衡，不让长 Push episode 自动获得更高权重。
3. 分布式各 rank 使用确定性 seed，并支持 sampler state 恢复。
4. 输出首个 epoch/固定抽样窗口的 task、episode、frame 分布报告。

退出条件：Reach/Push 抽样比例在足够窗口内接近 50/50，每个 episode 的期望权重一致，分布式 rank
无重复或遗漏协议错误。

### R3：定向 Reach 与 recovery 数据

新增真实 Isaac 数据，不用插值或复制旧 episode：

- 远距离起点：初始手-目标距离主要覆盖 0.12–0.15 m；
- 终段纠偏：从 0.04–0.08 m 启动；
- overshoot recovery：先产生受控偏离，再由真实 IK expert 返回目标；
- action-clip recovery：在安全边界内制造会触发 max-delta clipping 的偏差，再记录恢复；
- 左右手和目标空间保持均衡。

所有 recovery episode 必须通过现有逐 episode validator，并增加：

- recovery 起始状态与注入偏差 metadata；
- 距离先恶化/停滞、随后收敛的真实性检查；
- 终态满足原始成功条件；
- RGB、Depth sidecar、state/action 时间戳同步检查。

退出条件：真实采集覆盖预定距离桶和恢复类型，没有失败轨迹被伪装成专家标签。

### R4：视觉瓶颈诊断

先做诊断，不立即改变最终模型：

1. oracle 对照：向一个诊断策略提供 simulator 中的目标相对三维坐标，保持 action、安全和评测不变；
2. RGB-D 对照：只在 oracle 证明视觉是主要瓶颈后，再实现可部署的 Depth 模型输入；
3. 对比相同 seeds 的终段距离曲线和成功率。

判定：

- oracle 明显超过 RGB：视觉/深度是主瓶颈；
- oracle 仍失败：动作数据、策略 horizon 或控制表示是主瓶颈；
- 不能将 oracle 结果当作最终 VLA 通过结果。

### R5：正式训练和 Task 12 回归

按单变量结果选择已经证明有效的改动组合，从相同基础模型重新训练：

1. 先跑 held-out open-loop、分任务 MAE 和 golden batch；
2. 再跑固定 16 Reach + 16 Push Task 12；
3. 若固定 gate 通过，再跑至少 32 Reach + 32 Push 新 seeds；
4. 保存每个 episode 的距离曲线、最近点 step、最近点后退化量、clip 分类、视频和终止原因。

只有 Reach ≥80%、Push ≥60%，且新 seed 复验没有显著回落，才解除 RLinf gate。

## 6. 验证矩阵

| 改动 | 最小验证 | 因果验证 |
|---|---|---|
| padding mask | tensor 级 loss mask 测试 | 同初始化 padding-only A/B |
| balanced sampler | 固定 seed 抽样分布测试 | 相同数据 sampler-only A/B |
| recovery 数据 | 真实 Isaac 采集 + validator | 原数据/增强数据 A/B |
| oracle/RGB-D | 相同 seed 闭环 | RGB、oracle、RGB-D 三组 |
| 最终组合 | open-loop + Task 12 | 固定 seed + 新 seed |

## 7. 多轮反思记录

### 反思一：是否可以一次合并所有建议

不可以。一次合并 padding、sampler、数据和视觉会更快得到一个新数字，但无法知道哪个改动有效，
也无法判断退化来源。按 R1–R4 保持单变量对照，最后才组合已验证改动。

### 反思二：是否应该直接从 step2520 续训

不适合用于 padding 修复的因果证明。step2520 已受旧 padding loss 和 frame-level sampling 影响，
继续训练只能证明“续训后的组合结果”，不能证明修复本身。正式 A/B 应从相同基础 checkpoint 开始。
step2520 可保留作为性能基线。

### 反思三：是否通过增加 Reach episode 数解决 frame imbalance

仅增加 episode 数不充分。只要按 frame 均匀采样，episode 长度仍决定任务和 episode 权重。应先修复
sampler，再决定需要采集多少远距离/recovery 数据。

### 反思四：是否应立即把 Depth 输入模型

暂不应。Depth 输入涉及模型结构、数据统计和预训练迁移，成本高且会混淆根因。先用 oracle
target-pose 对照判断视觉是否真是主瓶颈；只有证据成立才进入真实 RGB-D 模型改造。

### 反思五：是否可能通过调成功阈值或安全 clip 快速过门槛

不接受。修改阈值会破坏历史可比性，放宽 clip 会增加真机风险，而且成功与失败的 clip 比例接近，
没有证据表明它是主因。

## 8. 执行记录

本节随实施更新。任何未运行的真实训练、Isaac 采集或 Task 12 都必须明确标记为未运行，不能用
schema import、静态测试或 mock 结果替代。

### 8.1 R1 padding loss（已实现，正式 A/B 待运行）

- `action_is_pad` 已与 embodiment joint mask 合并后再计算全局和逐样本 loss；
- canonical action 维、repeat loss 和无 embodiment mask 三类测试均通过；
- 修改运行在 LingBot 的实际 Python 3.12.13、PyTorch 2.8.0+cu128 环境，未使用 mock；
- padding-only 四卡训练尚未运行，不能据此宣称闭环已改善。

### 8.2 R2 task/episode balanced sampler（已实现，正式 A/B 待运行）

- sampler 先等概率选择 task，再轮转 episode，最后从该 episode 的真实 frame 中取样；
- 支持 rank stride、epoch seed 和 state resume；
- 使用当前 10,165-frame 正式 LeRobot 数据集加载测试，验证四条语言任务均衡、所有真实 episode
  被覆盖且 resume 后序列完全一致；
- launcher 新增 `VLA_SAMPLING_STRATEGY`，允许 padding-only 使用旧 `frame` sampler 做严格对照。

### 8.3 R3 正式采集进度

截至本记录，四类数据均已完成并通过 validator：

| 数据类型 | 目录 | 状态 | 已验证分布 |
|---|---|---|---|
| far | `raw_task12_reach_far_v1` | 32/32，validator 通过 | 左右 16/16；初始 0.1203–0.1473 m |
| terminal correction | `raw_task12_reach_terminal_v1` | 32/32，validator 通过 | 左右 16/16；录制起点 0.0729–0.0799 m |
| overshoot recovery | `raw_task12_reach_overshoot_v2_{curated,left,right}` | 32/32，validator 通过 | 左右 16/16；真实越界后离开最近点至少 0.0212 m |
| action-clip recovery | `raw_task12_reach_action_clip_v1` | 32/32，validator 通过 | 左右 16/16；请求 0.20 rad、实际最大 0.08 rad |

action-clip 正式集每条均真实触发 clipping：每条 1–3 个控制步、至少 2 个 action 值触发，
请求最大 delta 均为 0.20 rad、应用最大 delta 不超过 0.080000013 rad；距离至少恶化
0.0050088 m 后才开始记录专家恢复。

### 8.4 实施反思六：R3 曾遗漏 action-clip recovery

初版实现只包含 far、terminal 和 overshoot，和本计划 R3 不一致。发现后没有把 overshoot 解释为
action clip，而是增加独立模式、独立 metadata、validator 和真实 smoke。增强配额从 96 调整为
128 条，即四类各 32、每类左右手各 16。

### 8.5 实施反思七：不能用多张 GPU 并发启动渲染采集

曾尝试保留 GPU0 far 的同时在 `cuda:1` 启动 terminal。Isaac 5.1 的 USD/RTX 场景图明确报错
`GPUs other than cuda:0 are not currently supported`，进程没有产生 episode。该失败进程经 PID
精确核对后终止，空输出未被纳入任何数据。后续含 camera 的 Isaac 采集严格串行使用 `cuda:0`；
四卡仍用于 LingBot FSDP2 训练。

### 8.6 统计链路补全

`compute_norm_stats.py` 已支持多个经过验证的 raw root，并在 far、terminal、overshoot 三条真实
smoke 上完成 3-episode 合并统计和 mean/std round-trip。正式 norm stats 必须等四类增强集全部
通过后，连同原始 256 条训练数据一起重算。

### 8.7 实施反思八：overshoot 不能用“形式上存在偏差”代替真实越界

前五轮 overshoot smoke 暴露了三个容易被误判为有效数据的问题：目标外偏置不等于末端实际越过
目标、固定步数结束不等于产生了可恢复偏差、只保存三帧成功尾部不包含恢复过程。最终实现要求：

1. 末端沿“起点到真实目标”方向实际越过目标至少 0.01 m；
2. 越界后使用关节空间 Jacobian 梯度把手主动推离，使真实距离至少达到 0.05 m；
3. 从该状态开始记录原有 jerk-limited DLS expert 返回真实目标的完整过程；
4. metadata 同时保存越界投影、录制起点投影、录制起点距离和控制方式。

前五轮不满足上述条件的输出均被标为 `rejected`，不会进入合并数据。最终 smoke 的越界投影为
0.06013 m、录制起点投影为 0.05823 m、录制起点距离为 0.06442 m，且真实恢复成功并通过
validator。正式 32 条采集沿用同一实现；低接受率是严格真实性门槛的结果，不能通过降低门槛
换取采集速度。

### 8.8 测试环境边界检查

LingBot Python 环境已运行 72 项非 Isaac VLA 测试并全部通过。4 个需要 `isaaclab` 的测试不能
与普通 `unittest` 批量导入，因为每个测试都需要独占一个 Isaac App；最终已在权威 Isaac 容器中
按 `test_contracts.py`、`test_depth_contract.py`、`test_push_config.py`、`test_reach_config.py`
顺序分别运行，整体退出码为 0。不能把依赖环境不匹配记成代码回归，也不能用静态 import 代替
真实 Isaac App 验证。

### 8.9 实施反思九：归一化统计必须匹配最终 sampler

R2 改成 task/episode balanced sampler 后，若继续按全局 frame 计算 mean/std，长 episode 虽然不再
提高 loss 抽样权重，却仍会提高归一化统计权重。这不是数据泄漏，但会造成训练概率分布与输入尺度
估计不一致。最终合并集因此使用与 sampler 相同的概率链计算统计：

`P(frame) = P(instruction) × P(episode | instruction) × P(frame | episode)`。

实现保留 `frame` 统计模式，用于 padding-only 的严格旧 sampler 对照；最终 balanced 训练显式使用
`task_episode_balanced` 统计。加权 mean/std 与权重合法性测试已通过，3 条真实 smoke episode 的
统计、10D normalize/unapply round-trip 也已通过。

### 8.10 实施反思十：online 接受条件必须与 offline validator 完全一致

首轮正式 overshoot 采集在线接受了 32 条，但离线 validator 发现其中 6 条虽然越过目标并从目标
移开，却没有满足“相对本 episode 历史最近点至少恶化 0.02 m”的严格定义。这不是可以放宽
validator 的格式问题，而是 online collector 当时只检查绝对录制距离达到 0.05 m，漏掉了相对
最近点恶化量。

修复采取可审计而不是覆盖原数据的方式：

1. 原 `raw_task12_reach_overshoot_v1` 完整保留，但不进入训练；
2. 26 条真正有效 episode 复制到 `raw_task12_reach_overshoot_v2_curated`；
3. 使用修复后的真实 collector 定向补采左手 5 条、右手 1 条；
4. online 记录条件改成同时满足绝对距离和相对最近点恶化，metadata 保存
   `overshoot_min_distance_before_recording_m`，offline validator 复核同一量；
5. 最终 32 条有效数据左右各 16 条，最小越界投影 0.01004 m，最小相对恶化量 0.02120 m。

因此训练集不包含那 6 条不合格轨迹，也没有删除原始审计材料或用复制数据填满配额。

### 8.11 R3 合并数据与统计（已完成）

最终训练数据位于 `outputs/vla/datasets/lerobot_v3_chest_rgbd_recovery_v1`，由原正式数据和四类
真实增强数据组成：

- 384 episodes、16,642 frames；
- Reach 256 episodes、Push 128 episodes；
- 四条语言指令；
- 单一胸前 `camera_top` RGB 视频，Depth 保留为逐帧 uint16 sidecar；
- 合并 manifest 明确记录 7 个 raw roots，未包含 rejected 或首轮不合格 overshoot root。

配套统计位于
`assets/norm_stats/berkeley_humanoid_lite_chest_rgbd_recovery_v1.json`，按
`task_episode_balanced` 的真实采样概率计算。四条 instruction 在训练 sampler 中各占相同期望
权重，episode 长度和同类 episode 数量不会暗中改变统计权重。

### 8.12 R4 Oracle 视觉诊断（已完成）

使用旧 step2520 模型和与 RGB 基线完全相同的 16 个 Reach seeds（50000–50015）运行真实 Isaac
闭环。Oracle 只在手进入 0.08 m 终段后持久切换到 simulator 真实目标坐标驱动的 DLS 控制器；
成功阈值、安全 action clip、环境和 seeds 均未改变。报告位于
`outputs/vla/lingbot_v2/chest_rgbd_v1_formal_1000/task12_oracle_step2520/`
`reach_closed_loop_metrics.json`。

结果仍为 8/16（50%），与 RGB step2520 基线相同。Oracle 救回 seed 50004，但失去 seed 50015；
seed 50008/50009 的最近距离由约 0.063/0.061 m 改善到约 0.042/0.041 m，仍未满足并保持原
0.04 m 成功条件。

判定是：视觉终段误差有次要影响，但不是当前主瓶颈；即便给出精确三维目标，现有 DLS/action
接口、可达性和闭环执行仍不足以显著提高成功率。因此严格按照 R4，不在本轮引入 Depth 模型输入，
先用 padding 修复、均衡采样和真实 recovery 数据改善策略。Oracle 报告只用于诊断，明确标记为
`gate_eligible=false`，不能作为 Task 12 通过结果。

### 8.13 实施反思十一：精确目标不等于精确到达

Oracle 不提升总成功率说明“看清目标”之后仍存在控制层问题：DLS 的局部线性近似、关节限位、
动作分块/限幅以及上身固定姿态共同决定目标是否可达。不能因两个 seed 的最近距离改善就得出
“加 Depth 即可通过”的结论；也不能直接放宽 0.04 m 阈值来掩盖剩余误差。当前最小且可部署的
下一步是让 VLA 学会真实终段纠偏和越界恢复，随后用同一 Task 12 gate 判断是否足够。只有最终
训练仍表现出明显的像素/深度歧义时，才单独设计可部署 RGB-D 编码对照。

### 8.14 R5 训练顺序（执行中）

为保留因果性，正式训练固定为以下顺序，所有训练都从同一个公开基础 checkpoint 开始：

1. `padding-only`：旧 256-episode 数据、旧 frame norm stats、`frame` sampler、1000 optimizer
   steps，仅启用时间 padding loss 修复；
2. `recovery-balanced`：新 384-episode 数据、balanced norm stats、
   `task_episode_balanced` sampler、1000 optimizer steps；
3. 两者先做 held-out open-loop，再分别做固定 seeds Task 12；最终组合只有在固定 gate
   Reach ≥80%、Push ≥60% 后，才进入 32+32 新 seeds 复验和 RLinf 阶段。

训练过程不从旧 step1000/step2520 续训，也不修改成功阈值、action clip 或评测 seeds。

### 8.15 R1 padding-only 单变量对照（已完成）

使用旧 256-episode 数据、旧 frame norm stats、`frame` sampler、公开基础 checkpoint 和 seed 42
完成四卡 1000 optimizer steps 真实训练。输出位于
`outputs/vla/lingbot_v2/chest_rgbd_padding_only_frame_1000_v1`：

- 1000/1000 steps，耗时 3:43:08；
- 最终 loss 0.3428，最后 50-step 平均 0.3681，全程没有 non-finite、OOM 或跳过 batch；
- DCP checkpoint 和 3 个 HF safetensors 分片均成功保存；
- 四卡 `memory_report.json` 为 `status=passed`，每卡最大 reserved 17.33 GB，低于配置的
  23.09 GB 上限；
- 训练时的真实 batch 直接包含 2/50、31/50、45/50 等不同有效 action horizon，证明新 mask
  确实作用于实际 padding 分布，而非仅通过合成单元测试。

相同 32-episode held-out、相同固定推理噪声的 open-loop 结果：

| 指标 | 旧 step1000 | padding-only step1000 | 相对变化 |
|---|---:|---:|---:|
| 总 MAE | 0.07341 | 0.06747 | -8.1% |
| Reach MAE | 0.09064 | 0.07898 | -12.9% |
| Push MAE | 0.06629 | 0.06271 | -5.4% |

相同固定 Task 12 seeds 的真实 Isaac 闭环结果：

| 任务 | 旧 step1000 | padding-only step1000 | gate |
|---|---:|---:|---:|
| Reach | 6/16 | 8/16 | 13/16，未通过 |
| Push | 3/16 | 4/16 | 10/16，未通过 |

闭环报告位于 `task12/closed_loop_metrics.json`，成功和失败视频均已保存。两项
`non_finite_chunks=0`。Reach/Push action clipped ratio 分别为 16.86%/16.93%，不能靠放宽
真机安全限幅解释或掩盖失败。

### 8.16 实施反思十二：正确的 loss 修复可能只带来有限闭环收益

padding-only 同时改善 held-out MAE 和相同步数闭环成功数，证明原缺口是真实根因之一；但 Reach
仍只有 50%，Push 只有 25%，所以不能把“padding 比例高”误写成唯一根因。另一个容易犯的错误是
拿 padding-only 1000-step Push 4/16 与旧续训到 2520-step 的 13/16 直接比较，然后回退正确的
mask；两者训练预算不同，不是单变量对照。

当前证据支持继续执行原计划组合，而不是撤销 R1：

1. balanced sampler 消除旧 frame sampler 对长 Push episode 的隐式加权；
2. 新数据显式加入远距离、终段纠偏、越界恢复和 action-clip 恢复；
3. 匹配 sampler 的 norm stats 避免归一化仍被长 episode 主导；
4. 最终组合仍从同一基础 checkpoint 训练 1000 steps，不能从本轮或旧 step2520 续训。

### 8.17 recovery-balanced 组合训练与 Task 12（已完成，未通过）

使用新 384-episode 数据、匹配的 balanced norm stats、
`task_episode_balanced` sampler、公开基础 checkpoint 和 seed 42 完成四卡 1000 optimizer
steps 真实训练。输出位于
`outputs/vla/lingbot_v2/chest_rgbd_recovery_balanced_1000_v1`：

- 1000/1000 steps，耗时 3:42:50；
- 最终 loss 0.5220，最后 50-step 平均 0.3902，全程没有 non-finite、OOM 或跳过 batch；
- DCP checkpoint 和 3 个 HF safetensors 分片均成功保存；
- 四卡 `memory_report.json` 为 `status=passed`，每卡最大 reserved 17.33 GB。

相同 held-out open-loop 的总 MAE 为 0.07333，Reach 为 0.08873，Push 为 0.06696；均劣于
padding-only 的 0.06747、0.07898 和 0.06271。相同固定 Task 12 seeds 的真实 Isaac 闭环结果为：

| 任务 | recovery-balanced step1000 | gate |
|---|---:|---:|
| Reach | 6/16（37.5%） | 13/16，未通过 |
| Push | 3/16（18.75%） | 10/16，未通过 |

两项均无 non-finite chunk；Reach/Push action clipped ratio 分别为 14.69%/15.23%。成功和失败
视频均已保存。由于固定 gate 未通过，未运行 32+32 新 seeds，也未进入 RLinf。

### 8.18 实施反思十三：组合退化不能直接归因于某个组件

组合模型的 Reach 平均最近距离为 0.0537 m，失败 episode 平均最近距离为 0.0655 m，均劣于
padding-only 的 0.0460 m 和 0.0572 m；终点相对最近点的平均回退量也从 0.0067 m 增至
0.0125 m。退化不只是 0.04 m 阈值附近的随机翻转：seed 50008、50015 的最近距离分别恶化到
0.113 m、0.078 m，同时也有 seed 50011 被新模型救回。这说明模型行为分布确实发生了变化。

但该次训练同时改变了三个因素：

1. 从 256 条原数据扩展到 384 条，并增加四种 Reach recovery 分布；
2. 从 frame sampler 改成四条 instruction 等概率的 task/episode balanced sampler；
3. 从 frame-weighted norm stats 改成与 balanced sampler 匹配的统计。

因此，当前证据只能判定“三项组合在 1000-step 预算下退化”，不能武断地删除 recovery 数据、
回退 balanced sampler 或继续增加训练步数。尤其是新数据让每条 instruction 在 1000
optimizer steps 内期望仅被抽到约 1000 次，却要求 Reach 同时覆盖正常、远距离、终段、越界和
限幅恢复；这可能是预算不足，也可能是 recovery 分布或统计造成干扰，两者尚未区分。

### 8.19 实施反思十四：发现执行顺序遗漏，回到单变量真实 A/B

计划的验证矩阵要求 sampler-only 和 recovery-only 单变量真实训练；此前虽然 sampler、
数据和统计分别通过代码测试及真实数据校验，但在 padding-only 后直接运行了三项组合，遗漏了
两个训练级因果对照。单元测试只能证明 sampler 按设计抽样，不能证明该抽样权重对模型有益。

后续修复顺序改为：

1. **sampler-only**：旧 256-episode 数据、旧 frame norm stats，仅把 sampler 改成
   `task_episode_balanced`，其余与 padding-only 完全一致，训练 1000 steps；
2. 若 sampler-only 不退化，再运行 **recovery-only**：新 384-episode 数据、frame sampler
   和按 frame 重算的新统计，区分 recovery 数据本身与 balanced 权重；
3. 若 sampler-only 明显退化，先根据四条 instruction 的真实表现设计有依据的权重，而不是
   继续跑已知不利的等概率组合；
4. 只有单变量证据确定后才形成下一版组合。固定 Task 12 gate 未通过前，仍禁止新 seeds
   复验和 RLinf 接入。

这不是增加 speculative 分支，而是补齐原设计已经要求、且组合失败后不可跳过的最小归因路径。

### 8.20 sampler-only 单变量真实 A/B（已完成，确认等概率 sampler 有害）

使用旧 256-episode 数据、旧 frame norm stats、公开基础 checkpoint、seed 42 和相同 1000-step
预算完成四卡训练；相对 padding-only 唯一训练配置差异是把 `frame` sampler 改成
`task_episode_balanced`。输出位于
`outputs/vla/lingbot_v2/chest_rgbd_sampler_only_balanced_1000_v1`：

- 1000/1000 steps，耗时约 3:41；
- 最终 loss 0.4414，最后 50-step 平均 0.3590，全程没有 non-finite、OOM、跳过 batch；
- DCP checkpoint、3 个 HF safetensors 分片和四卡 memory report 均完整；
- 最大 peak reserved 为 17.33 GB，`memory_report.status=passed`。

相同 32-episode held-out、相同固定推理 noise 的 open-loop 单变量结果：

| 指标 | padding-only frame | sampler-only balanced | 变化 |
|---|---:|---:|---:|
| 总 MAE | 0.06747 | 0.07914 | +17.3% |
| Reach MAE | 0.07898 | 0.08192 | +3.7% |
| Push MAE | 0.06271 | 0.07799 | +24.4% |

相同固定 Task 12 seeds 的真实 Isaac 闭环：

| 任务 | padding-only frame | sampler-only balanced | gate |
|---|---:|---:|---:|
| Reach | 8/16 | 5/16 | 13/16，未通过 |
| Push | 4/16 | 4/16 | 10/16，未通过 |

sampler-only 的 Reach/Push action clipped ratio 为 14.48%/12.04%，均无 non-finite chunk；
成功和失败视频完整保存。open-loop 和 Reach 闭环都在同方向退化，Push 闭环也没有因等概率抽样
获得收益。因此本轮不能继续使用四条 instruction 等概率 sampler；R2 的实现可保留为实验能力，
但不进入 Berkeley 当前默认训练配方。

### 8.21 执行审计：Push `seed-base` 是未加任务偏移的基数

首次启动 sampler-only Push 评测时误传 `--seed-base 1050000`，而 evaluator 会对 Push 再加
1,000,000，首条实际 seed 因此变成 2050000。发现第一条日志后立即停止；`docker exec` 客户端
中止没有自动结束容器内 Isaac 子进程，因此又按 `ps` 核对的精确 PID 发送 SIGINT，确认进程退出。

该次只产生一条错误 seed 失败视频，已移入：

`task12/rejected_wrong_seed/episode_000_seed_2050000_time_out.mp4`

它不在正式 success/failure 目录，也没有产生或进入最终报告。随后使用正确
`--seed-base 50000` 完整运行，正式 Push 报告明确记录实际 seeds 1050000–1050015。这个事件说明
不能仅凭目录名假设 seeds 正确，正式报告必须复核 `episode_results[*].capture_seed`。

### 8.22 实施反思十五：balanced 的“公平”不是当前优化目标

旧 frame sampler 确实让长 Push episode 获得更多抽样，但这可能正是接触和持续推动所需的有效
优化权重，而不是应机械消除的偏差。四条 instruction 等概率后，Push 每个 1000-step run 的
训练样本明显减少；结果是 Push open-loop MAE 恶化 24.4%，闭环没有提高，同时 Reach 也因全局
优化轨迹改变而下降。统计学上的 task 均衡不能替代闭环目标定义的任务权重。

下一步不猜测 40/60、50/50 等新比例，也不继续三项组合。采用已有最强且经过单变量验证的
`frame` sampler 作为控制，只测试 recovery 数据：

1. 用同一 7 个经过 validator 的 raw roots 按 frame 概率重算 norm stats；
2. 新 384-episode 数据、frame sampler、frame stats 从同一基础 checkpoint 训练 1000 steps；
3. 与 padding-only 的唯一本质差异是加入 128 条真实 Reach recovery episode（匹配该数据分布的
   stats 是必要伴随项）；
4. 若 recovery-only 仍退化，停止扩大训练，不再用更长训练掩盖错误数据分布，回到 recovery
   类型/动作质量的分组离线诊断；
5. 若 recovery-only 改善，才考虑是否需要从 frame 权重做最小、可度量的调整。

### 8.23 recovery-only 单变量真实 A/B（已完成，确认当前恢复数据有害）

使用新 384-episode 数据、按该数据逐 frame 重算的
`assets/norm_stats/berkeley_humanoid_lite_chest_rgbd_recovery_frame_v1.json`、`frame`
sampler、公开基础 checkpoint、seed 42 和相同 1000-step 预算完成四卡训练。输出位于
`outputs/vla/lingbot_v2/chest_rgbd_recovery_only_frame_1000_v1`：

- 1000/1000 steps，耗时约 3:41；
- 最终 loss 0.3684，最后 50-step 平均 0.4097，全程没有 non-finite、OOM 或跳过 batch；
- DCP checkpoint、3 个 HF safetensors 分片和四卡 memory report 均完整；
- 最大 peak reserved 为 17.33 GB，`memory_report.status=passed`。

相同 held-out open-loop 单变量结果：

| 指标 | padding-only 原 256 条 | recovery-only 新 384 条 | 变化 |
|---|---:|---:|---:|
| 总 MAE | 0.06747 | 0.07711 | +14.3% |
| Reach MAE | 0.07898 | 0.07914 | +0.2% |
| Push MAE | 0.06271 | 0.07628 | +21.6% |

相同固定 Task 12 seeds 的真实 Isaac 闭环：

| 任务 | padding-only 原 256 条 | recovery-only 新 384 条 | gate |
|---|---:|---:|---:|
| Reach | 8/16 | 6/16 | 13/16，未通过 |
| Push | 4/16 | 3/16 | 10/16，未通过 |

recovery-only 的 Reach/Push action clipped ratio 为 13.17%/15.81%，均无 non-finite chunk；
成功和失败视频完整保存。新数据没有改善 Reach，并明显损害未新增数据的 Push，说明问题不是
balanced sampler 单独造成，也不能靠增加相同数据或直接延长到 1000 steps 以上解决。

### 8.24 修复前根因总结：延迟录制存在隐藏控制状态

对 256 条 Reach 原始/增强 episode 逐组检查首帧 `max(abs(action - state))` 后得到：

| 数据组 | episodes | 首帧超过 0.08 rad | 首帧 max-delta 中位数 | 首帧 max-delta 最大值 |
|---|---:|---:|---:|---:|
| 原正式 standard | 128 | 0 | 0.0032 | 0.0032 |
| far | 32 | 0 | 0.0032 | 0.0032 |
| terminal correction | 32 | 25 | 0.0970 | 0.1484 |
| action-clip recovery | 32 | 9 | 0.0722 | 0.1224 |
| overshoot recovery | 32 | 0 | 约 0.061 | 约 0.061 |

这不是正常的恢复难度差异，而是 collector 的状态契约错误：

1. terminal、overshoot 和 action-clip 模式先执行一段不写入数据的 pre-roll；
2. pre-roll 期间 `command_position`、`command_velocity` 和 `command_acceleration` 持续演化；
3. 控制器切换到 `recording=True` 时，没有把这些隐藏状态重新对齐首条可见
   `observation.state`；
4. 第一条训练 action 因此依赖模型输入中不存在的历史 command；
5. 部署 client 从当前关节 state 初始化 command，并按每关节 0.08 rad 安全限幅，所以这类首帧
   示范既不可复现，部分还必然被 clipping 改写；
6. 现有 validator 只检查记录序列内部的 action 导数，未检查首帧 action 相对首帧 state，
   因而没有拦截该错误。

这也解释了为何 recovery-only 的 Reach open-loop MAE看似几乎不变，闭环却从 8/16 降到 6/16：
平均 MAE会稀释少量但关键的 episode 起始不连续，而闭环会直接受到错误初始 action chunk 和后续
分布漂移影响。

### 8.25 修复边界与执行计划

本轮只修复已被数据证明的采集/校验契约，不改变 VLA 网络、成功阈值、Task 12 seeds、动作空间、
相机、物理参数或真机安全限幅：

1. 在 Reach 延迟录制从 false 切换到 true 的同一步，将 command position 对齐当前关节 state，
   并将 command velocity/acceleration 清零；
2. 该步仍通过现有真实 jerk-limited controller 生成第一条 action，不插值或伪造帧；
3. metadata 保存是否发生对齐、首帧 action-state 最大差值和对齐后的控制契约版本；
4. validator 对所有 episode 检查部署安全上限 `max(abs(action[0]-state[0])) <= 0.08 rad`；
5. 对三种有 pre-roll 的恢复模式额外要求显式对齐元数据，并采用当前 jerk limiter 可验证的
   `<=0.01 rad` 首帧门槛；
6. 先增加失败/通过测试，再真实 smoke 采集每类 1 条，核对首帧与完整 validator；
7. 旧 terminal、overshoot、action-clip 数据保留作审计但不再进入新训练集；重新真实采集
   32+32+32 条；
8. 重新导出、重算 frame stats，从同一公开基础 checkpoint 四卡训练 1000 steps；
9. 依次运行同一 held-out open-loop 和固定 Task 12。只有 Reach ≥13/16 且 Push ≥10/16，
   才运行 32+32 新 seeds 和进入 RLinf；否则继续做单变量诊断，不移动 gate。

第三轮反思确认两个容易遗漏的边界：一是不能只在离线数据中把首 action 数值改小，因为那会让
action 与真实 Isaac 转移/图像不一致；二是不能只增加 0.08 rad validator，因为 overshoot 的
0.061 rad 虽满足部署 clipping，却仍隐含了未观测 command 速度和加速度。必须从真实采集状态机
源头重新对齐，并重新采集。

### 8.26 状态对齐修复与真实 smoke（已完成）

collector 现在检测 `recording=False -> True` 的唯一边沿，在生成首条被记录 action 前执行：

```text
command_position = current_joint_position
command_velocity = 0
command_acceleration = 0
```

随后仍由原 `jerk_limited_targets` 生成并执行真实 action。没有改写离线数组、补插值帧或绕过
Isaac。metadata 新增 `state_aligned_jerk_limited_v1` 契约、是否重置及实测首帧差值。

validator 新增两层门槛：

- 所有任务首帧 `max(abs(action-state)) <= 0.08 rad`，与部署 client 安全边界一致；
- 三种 delayed Reach 模式必须声明重置契约，metadata 必须与数组实测一致，且首帧差值
  `<=0.01 rad`。

76 项非 Isaac VLA 测试全部通过，其中新增测试明确拒绝缺少重置证据、0.061 rad 隐藏 pre-roll
command 和超过 0.08 rad 部署边界的首 action。

三类模式各完成 1 条真实 Isaac smoke，并由完整 dataset validator 通过：

| 模式 | frames | 首帧 max-delta | RGB/Depth/导数/物理成功 |
|---|---:|---:|---|
| terminal correction | 26 | 0.003200002 rad | 全部通过 |
| overshoot recovery | 13 | 0.003200000 rad | 全部通过 |
| action-clip recovery | 26 | 0.003200002 rad | 全部通过 |

三个 episode 的 metadata 报告值、`data.npz` 数组实测值和 validator 输出完全一致，证明修复作用于
真实执行边界而不只是静态代码路径。

### 8.27 正式重采执行审计（已完成）

terminal 和 action-clip 已各完成 32 条真实重采并全量通过 validator：

| 模式 | 左/右 | frames | 长度 min/p50/p95/max | 首帧 max-delta 范围 |
|---|---:|---:|---:|---:|
| terminal | 16/16 | 1,803 | 11/27/222.05/263 | 0.003200000–0.003200002 |
| action-clip | 16/16 | 2,040 | 9/27.5/230.35/251 | 0.003200000–0.003200054 |

两组每条轨迹都满足物理成功、RGB、Depth、关节限位和导数门槛。长轨迹不是本次修复新产生：
旧 terminal/action-clip 的最大长度已经达到 245/228 帧；但它会影响 frame sampler，所以在导出前
必须单列统计，不能只看 episode 数量。

并行采集首次直接传 `--device cuda:1/2` 时，RTX scenegraph 明确报告非零进程内 GPU ordinal
不支持。两条进程在写入 episode 前被停止；随后用 `CUDA_VISIBLE_DEVICES=<physical GPU>` 隔离，
每个 Isaac 进程内部统一使用 `cuda:0`，三路真实采集恢复正常。这是相机/渲染进程的运行约束，
不同于 LingBot 的四卡 torchrun 配置。

overshoot 的有效 seed 命中率明显低于另两类。为缩短串行等待，使用相互不重叠的 seed namespace
运行左右手独立 worker；最终合并规则在观察结果前固定为：每侧按 root 和 episode 文件名顺序取
前 16 条，全部必须通过 validator、source id 不重复，不按轨迹长度或最终距离挑选。

### 8.28 修复后正式数据、统计与四卡训练（已完成）

overshoot 最终合并为 32 条、742 帧，左右 16/16，长度 min/p50/p95/max 为
6/11/60.9/74，首帧 max-delta 全部为约 0.0032 rad。最终五个 raw roots 共 384 条，
`episode_source_id` 384/384 唯一。

真实 LeRobot v3 输出位于
`outputs/vla/datasets/lerobot_v3_chest_rgbd_state_aligned_recovery_v2`：

- 384 episodes、16,433 frames、20 Hz；
- 10D float32 state/action；
- 单一 `observation.images.camera_top`，224×224、AV1/yuv420p；
- uint16-mm Depth 仍作为 raw sidecar，不伪装成 LingBot 当前未消费的输入；
- 实际视频和 parquet 文件均存在且非空。

frame sampler 对应统计位于
`assets/norm_stats/berkeley_humanoid_lite_chest_rgbd_state_aligned_recovery_frame_v2.json`，
动作统计包含 821,650 个真实 chunk 值，normalize/unapply round-trip 最大误差为 0。

384 条均重新经过完整 validator，10D mean/std round-trip 误差为 0。

修复后 frame 分布为：

| 组 | frames |
|---|---:|
| 正常 Reach | 2,775 |
| Push | 7,390 |
| far Reach | 1,683 |
| terminal Reach | 1,803 |
| overshoot Reach | 742 |
| action-clip Reach | 2,040 |

总体 Reach 9,043 帧（55.03%）、Push 7,390 帧（44.97%），与旧 recovery-only 集合的总量和
task 权重接近。因此新旧 recovery-only 的主要可解释差异是采集 command 契约与重采轨迹，而不是
切换成 balanced sampler。

正式训练输出为
`outputs/vla/lingbot_v2/chest_rgbd_state_aligned_recovery_frame_1000_v2`。完整 preflight 已通过：
Python 3.12.13、PyTorch 2.8.0、精确依赖版本、4×RTX 4090、FSDP2、公开 6B checkpoint、
seed 42、frame sampler、1000 optimizer steps。前 3 step loss 为
1.1670/0.7656/0.8350，无 OOM、non-finite 或 ignored batch；真实 batch 已覆盖不同 padding
horizon。

第五轮反思确认：旧 recovery-only 失败后，不能只把新首帧门槛写入 validator 就宣称修复完成；
必须用相同训练起点、预算、sampler 和固定 Task 12 seeds 闭环验证。也不能因当前数据 task 权重
接近旧集合就提前预测成功；它只保证本轮结果具有更清晰的因果解释。

### 8.29 状态对齐数据四卡正式训练（已完成）

使用修复后的 384-episode / 16,433-frame 数据、对应 frame norm stats、公开
`/data/kk/models/lingbot-vla-v2-6b` 基础 checkpoint、seed 42 和 4 × RTX 4090 完成
1000 optimizer steps。输出位于：

`outputs/vla/lingbot_v2/chest_rgbd_state_aligned_recovery_frame_1000_v2`

真实运行证据：

- Python 3.12.13、PyTorch 2.8.0+cu128、FSDP2、world size 4；
- 1000/1000 steps，耗时约 3:43；
- 1000 条 loss 完整，均值 0.47694，前 50-step 均值 0.72215，后 50-step 均值 0.43360；
- `Ignore_Batch_Num` 始终为 0，无 OOM、NaN、Traceback 或 ERROR；
- 四卡最大 peak reserved 为 17,330,864,128 bytes，低于 23,085,449,216 bytes 门槛；
- DCP model/optimizer 的 `.metadata` 均存在；
- HF checkpoint 包含 3 个非空 safetensors 分片，约 4.99/4.99/2.47 GB；
- `preflight_report.json` 和 `memory_report.json` 均为 `status=passed`。

训练结束时 native 代码重复提交了同一个 global-step 的 HF 异步保存两次；两次均成功，最终
`hf_ckpt` 是完整原子目录，没有残留临时分片。这是上游保存调度的冗余，不是权重损坏。

### 8.30 修复后 open-loop 与固定 Task 12（已完成，仍未过门槛）

使用与所有 A/B 相同的 32-episode
`outputs/vla/datasets/lerobot_v3_chest_rgbd_v1_heldout` 和固定 noise seed 运行 native open-loop：

| 指标 | recovery-only 错误数据 | state-aligned 数据 | 变化 |
|---|---:|---:|---:|
| 总 MAE | 0.07711 | 0.06851 | -11.2% |
| Reach MAE | 0.07914 | 0.07951 | +0.5% |
| Push MAE | 0.07628 | 0.06396 | -16.1% |

修复明显恢复了总体和 Push open-loop，但 Reach open-loop 基本持平；它只能证明数据契约修复没有
继续污染离线预测，不能替代闭环。

固定 Task 12 使用 Reach seed 50000–50015、Push seed 1050000–1050015、heldout profile、
execution horizon 5、0.08 rad max-delta 和 0.05 rad joint-limit margin：

| 任务 | 成功 | 门槛 | clipped ratio | non-finite |
|---|---:|---:|---:|---:|
| Reach | 7/16 = 43.75% | 13/16 | 13.58% | 0 |
| Push | 4/16 = 25.00% | 10/16 | 15.16% | 0 |

所有 11 条成功视频和 21 条失败视频均已保存；聚合报告位于
`outputs/vla/lingbot_v2/chest_rgbd_state_aligned_recovery_frame_1000_v2/task12/`
`closed_loop_report.json`，明确为 `status=failed`。因此没有运行 32+32 新 seed 复验，也没有解锁
RLinf。

### 8.31 第四轮根因隔离：当前 Oracle/IK 上限低于 Task 12 门槛

状态对齐训练仍失败后，使用同一 16 Reach seeds 做 full-start Oracle：从 episode 第一步开始，
直接使用 simulator 精确目标三维坐标和真实 articulation Jacobian 生成 action；成功阈值、
hold steps、heldout 范围、关节边界和 0.08 rad 安全约束均不变。Oracle 报告全部标记
`gate_eligible=false`。

基准 DLS 结果为 8/16，且 `clipped_ratio=0`。它不是“模型看错目标”，也不是部署 client 把 Oracle
动作剪坏；控制器自身在这些构型中停在工作空间/局部 IK 边界。为避免只凭单组超参数下结论，
增加了可审计但默认不改变行为的 DLS 参数和 joint-centering null-space 诊断：

| damping | gain | null-space gain | 成功 |
|---:|---:|---:|---:|
| 0.05 | 0.8 | 0.00 | 8/16 |
| 0.01 | 1.0 | 0.00 | 7/16 |
| 0.02 | 0.8 | 0.00 | 6/16 |
| 0.05 | 0.8 | 0.05 | 9/16 |
| 0.05 | 0.8 | 0.10 | 9/16 |
| 0.05 | 0.8 | 0.20 | 9/16 |

最佳 Oracle 仍只有 9/16。失败 seed 中 50008、50009 和 50015 可到约 0.042、0.043、0.044 m，
但不能跨过并保持 0.04 m；50003、50006、50010、50012 分别停在更明显的不可达/局部构型。
真实 URDF 中每侧只有 5 个手臂关节，肩部位于约 `z=0.764 m`，heldout Cartesian box 最低达到
`z=0.43 m` 且横向/前后同时扩展；其角点已接近固定根手臂的几何工作空间边界。

这使下一步出现必须显式选择的架构边界：继续重复采集和四卡 SFT 不能让 10D VLA 超过一个只有
9/16 的精确目标控制上限。至少需要以下两条路线之一：

1. 保持第一阶段固定根、10D arm-only 动作空间，把 heldout command 生成改成“在原 Cartesian
   envelope 内按真实运动学可达性条件采样”，并重新冻结 seeds/基线；
2. 保持现有完整 heldout Cartesian envelope，扩展为可移动根/全身 reach（VLA 高层目标 +
   locomotion/whole-body controller），重新定义动作桥接和 Task 12。

第一条会改变既有固定 seed 的实际目标分布，第二条会显著扩大第一阶段动作空间；两者都不是可以
在不确认产品目标时偷偷做的局部修补。

### 8.32 多轮反思结论

**反思十七：状态对齐修复是否无效？** 不是。它消除了不可复现的隐藏 command state，validator
也能稳定拒绝旧错误；open-loop 总体恢复。它是数据正确性的必要修复，但对原本不可达的 heldout
目标不是充分修复。

**反思十八：是否应继续再训练 1000/2520 steps？** 不应。精确三维目标 Oracle 的最佳结果仍
低于门槛，说明模型容量或训练时长不是当前最先要解决的上限。未经控制可达性修复再次训练会消耗
约四小时且不能形成有效因果证据。

**反思十九：Push 退化是否推翻 Reach 根因？** 不推翻，但暴露第二个问题。新增 Reach 占
55.0% frames，并重算共享 10D action stats；与 formal stats 相比，state mean 最大变化约
0.1055 rad、state std 最大变化约 0.0575 rad、action mean 最大变化约 0.0325 rad。虽然 Push
原始 episode 未改，模型优化权重和共享归一化仍被 Reach 改写。Reach 可达性修复后，下一轮应
单独验证“保留 formal stats”或 task-conditioned stats，不能再把 shared stats 变化作为无关伴随项。

**反思二十：是否可以靠放宽 0.04 m 阈值过门槛？** 不可以。三个 Oracle seed 虽只差 2–4 mm，
但另四个失败明显更远；改阈值既破坏历史可比性，也掩盖 arm-only 工作空间定义错误。正确修复点
是动作/任务可达性契约，而不是成功判定。

### 8.33 第五轮根因确认：固定 Reach gate 含 3 个运动学不可达目标

局部 DLS 失败仍不能证明目标本身不可达，因此新增
`scripts/vla/analyze_reach_workspace.py` 做真实工作空间审计：

1. 在权威 Isaac 容器中用原 heldout profile 和 seed 50000–50015 读取实际 target、目标手、
   当前关节状态和 Isaac soft joint limits；
2. 用真实 Berkeley URDF 实现 5-DOF 左/右臂 forward kinematics；
3. 对每个 seed 在 `soft limit ± 0.05 rad` 的原部署安全域内运行 SciPy differential evolution
   全局多起点 IK，最小化手中心到原 target 的三维距离；
4. 每个 seed 的 URDF FK 与 Isaac 实际 hand pose 交叉核对，最大误差小于 `5.1e-7 m`；
5. 400 iteration、population 20、`tol=1e-10`；三个不可达 seed 的 optimizer 均正常收敛，
   不是达到迭代上限的假阴性。

报告位于
`outputs/vla/lingbot_v2/chest_rgbd_state_aligned_recovery_frame_1000_v2/diagnostics/`
`global_workspace/reach_workspace.json`。结果为 13/16 目标在原 0.04 m 成功半径内可达，以下三个
在原 10D arm-only + 安全关节域内不可达：

| seed | hand | 全局最小距离 |
|---:|---|---:|
| 50006 | left | 0.063778 m |
| 50010 | left | 0.050207 m |
| 50012 | left | 0.048067 m |

因此当前固定 gate 的运动学理论上限恰好是 13/16，和通过门槛完全相同。也就是说，模型必须把其余
13 个可达目标全部成功，才可能通过；任何一个视觉、扩散采样、BC 分布偏移或低层跟踪误差都会使
gate 失败。当前 Oracle 9/16 和 VLA 7/16 不再能解释为“只需多训练”，而是评测集缺少最基本的
可达性余量。

**反思二十一：是否应通过移除三个固定 seed 来提高分数？** 不能直接删除或挑结果。正确做法是
在采样协议层冻结“原 Cartesian envelope + 原 joint margin + 原 success radius + 运动学可达”
条件，再从独立 namespace 一次性生成完整 fixed gate 和训练/heldout 数据；旧 16 seeds 保留为
`legacy_unreachable_audit`，不覆盖、不冒充新基线。

**当前推荐：** 第一阶段仍保持用户已确认的固定根、10D arm-only、单胸部 RGB 输入和原安全限幅，
采用可达性条件采样修复 Task 12；第二阶段接入 RLinf/全身控制时，再恢复更大的 Cartesian 空间。
这比第一阶段直接扩成全身 VLA 动作更小、更可验证，也与当前“先完成 LingBot-VLA-v2，再接
RLinf”的阶段边界一致。
