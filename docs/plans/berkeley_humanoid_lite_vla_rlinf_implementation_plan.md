# Berkeley Humanoid Lite VLA 与 RLinf Implementation Plan

> **执行方式：** 在当前任务中按顺序执行；每项使用真实代码、真实 Isaac、真实 LeRobot、真实 LingBot checkpoint 和真实 RLinf，不使用 mock。步骤使用 checkbox 跟踪。

**Goal:** 先在 4 × RTX 4090 上完成 Berkeley Humanoid Lite + LingBot-VLA v2 的真实 SFT 与闭环基线，再将该 checkpoint 接入 RLinf 完成 frozen-policy parity 和 GRPO。

**Architecture:** 阶段 1 在 Berkeley 仓库实现 fixed-root manipulation 环境、10 维机器人契约、LeRobot 数据、LingBot 原生训练和闭环评估。阶段 2 只消费阶段 1 固化的 checkpoint、norm stats、golden batch 和 baseline，在 `/data/kk/RLinf` 新增独立 LingBot-v2 adapter 和 Berkeley wrapper。

**Tech Stack:** Python ≥ 3.11、Isaac Sim 5.1、Isaac Lab 0.54.3 容器训练栈、LeRobot v2.1/v3.0、LingBot-VLA v2、Qwen3-VL 4B、PyTorch 2.8.0、FSDP2、RLinf。

## Global Constraints

- 不使用 git 命令。
- 不使用 mock、占位模型、假图像、假 checkpoint、假 reward 或假环境结果。
- 不运行真实机器人 CAN、motor、IMU、teleop 或低层控制。
- 阶段 1 不修改 RLinf；阶段 2 必须等待 P1.5 的真实产物。
- Berkeley 原生 action 始终是按固定顺序排列的 10 维绝对关节目标，单位为 radians。
- LingBot 内部 canonical arm 维度为 14，padding 维度不得进入 loss、log-prob 或 entropy。
- 第一轮不做普通 pick-and-place，不增加虚拟夹爪关节或自动 attach。
- 第一轮 LingBot 训练使用 PyTorch 2.8.0；更高版本只通过兼容矩阵后使用。
- 每个实现任务遵循 RED → GREEN → 真实集成验证。
- 生成日志、数据、checkpoint、视频写入 `outputs/`，不作为源码编辑。

---

## Stage Gate

```text
P1.0 真实 Reach 环境
  -> P1.1 真实 LeRobot 数据
  -> P1.2 LingBot 单机兼容
  -> P1.3 4×4090 FSDP2
  -> P1.4 正式 SFT
  -> P1.5 原生闭环
  -> P2.0/P2.1 RLinf inference
  -> P2.2 parity
  -> P2.3 GRPO
  -> P2.4 export/re-eval
```

任一 gate 未通过时，只修复该 gate，不提前实现下游。

## Phase 1A：机器人契约、物理环境与数据

### Task 1: 固化 10 维机器人契约

**Files:**

- Create: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/contracts.py`
- Create: `tests/vla/test_contracts.py`
- Modify: `source/berkeley_humanoid_lite_assets/berkeley_humanoid_lite_assets/robots/berkeley_humanoid_lite.py`

**Interfaces:**

- Produces: `ARM_JOINT_NAMES: tuple[str, ...]`
- Produces: `validate_arm_vector(values, *, name) -> None`
- Produces: `clip_arm_targets(targets, current, lower, upper, max_delta) -> torch.Tensor`
- Consumes: existing `HUMANOID_LITE_ARM_JOINTS`

- [x] Write a failing test asserting the exact left-five/right-five order, uniqueness, length 10, NaN rejection, joint-limit clipping and per-step delta clipping.
- [x] Run:

```bash
python -m unittest -v tests.vla.test_contracts
```

Expected: fail because `tasks.manipulation.contracts` does not exist.

- [x] Implement the constants and validation with standard Python and torch only; import the existing asset joint list instead of duplicating it.
- [x] Re-run the focused test and `python -m compileall -q scripts source tests`.
- [x] Record the joint-order SHA-256 in `outputs/vla/contracts/joint_order.json`.

### Task 2: 为真实 hand links 增加碰撞体

**Files:**

- Modify: `source/berkeley_humanoid_lite_assets/data/robots/berkeley_humanoid/berkeley_humanoid_lite/urdf/berkeley_humanoid_lite.urdf`
- Regenerate: `source/berkeley_humanoid_lite_assets/data/robots/berkeley_humanoid/berkeley_humanoid_lite/usd/berkeley_humanoid_lite.usd`
- Create: `tests/vla/test_hand_collision.py`
- Create: `scripts/vla/validate_hand_collision.py`

**Interfaces:**

- Consumes: `arm_left_hand_link`, `arm_right_hand_link`
- Produces: mirrored, fixed collision geometry without new joints

- [x] Write a failing XML test requiring both hand links to contain collision geometry and forbidding new revolute/prismatic hand joints.
- [x] Run the test and confirm it fails on the current URDF.
- [x] Inspect the real STL bounds and choose the minimum mirrored box/capsule approximation that encloses the visible hand without covering unrelated links.
- [x] Add the collision elements to both hand links.
- [x] Run the XML test.
- [x] Regenerate USD with the repository converter in the validated Isaac environment:

```bash
docker exec -w /workspace/isaaclab_extension_template isaac-lab-template \
  bash -ic 'python source/berkeley_humanoid_lite_assets/scripts/convert_urdf_to_usd.py \
  source/berkeley_humanoid_lite_assets/data/robots/berkeley_humanoid/berkeley_humanoid_lite/urdf/berkeley_humanoid_lite.urdf'
```

- [x] Run `validate_hand_collision.py` in Isaac with a real rigid cube, both hands, gravity and contact sensors; fail on penetration, explosive velocity or asymmetric normals.
- [x] Save overlay/contact evidence under `outputs/vla/asset_validation/`.

### Task 3: 实现 fixed-root 双臂 Reach 环境

**Files:**

- Create: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/__init__.py`
- Create: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/fixed_hand_env_cfg.py`
- Create: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/mdp/__init__.py`
- Create: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/mdp/observations.py`
- Create: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/mdp/rewards.py`
- Create: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/mdp/events.py`
- Create: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/mdp/terminations.py`
- Create: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/config/berkeley/__init__.py`
- Create: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/config/berkeley/env_cfg.py`
- Modify: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/__init__.py`
- Create: `tests/vla/test_reach_config.py`

**Interfaces:**

- Produces Gym task: `Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0`
- Produces action: absolute `float32[B, 10]`
- Produces explicit `success` and `failure` booleans in episode metrics
- Uses hand frames `arm_left_hand_link`, `arm_right_hand_link`

- [x] Write a failing config test for fixed root, 200 Hz physics, 20 Hz control, exact 10-joint action order, two hand frames and explicit success/failure terms.
- [x] Implement the environment by adapting Isaac Lab's real bimanual OpenArm Reach pattern; keep Berkeley-specific code local.
- [x] Register only Reach at this gate; do not register Push/Hook/Pinch before their physics exists.
- [x] Run the config test.
- [x] Run the real container task-list command and assert the Gym task is registered.
- [x] Run a 16-env, 200-step random-action reset smoke in Isaac; assert action shape, finite observations and isolated resets.

### Task 4: 添加三相机 VLA observation

**Files:**

- Modify: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/fixed_hand_env_cfg.py`
- Modify: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/mdp/observations.py`
- Modify: `tests/vla/test_reach_config.py`
- Create: `scripts/vla/inspect_cameras.py`

**Interfaces:**

- Produces `camera_top`, `camera_wrist_left`, `camera_wrist_right` RGB `uint8`
- Produces arm state `float32[B, 10]`
- Keeps privileged target and contact state out of policy observation

- [x] Extend the failing config test with camera names, 224×224 resolution and wrist-parent link assertions.
- [x] Add one fixed scene camera and two link-attached wrist cameras using real `CameraCfg`.
- [x] Run a real one-env render and save all three RGB frames.
- [x] Reject black frames using per-channel variance and nonzero-pixel checks.
- [x] Manually inspect the saved frames before accepting their poses.

### Task 5: 实现真实 scripted Reach expert

**Files:**

- Create: `scripts/vla/scripted_expert.py`
- Create: `tests/vla/test_scripted_expert_contract.py`

**Interfaces:**

- Consumes real Isaac hand pose, Jacobian, target pose and joint state
- Produces absolute `float32[B, 10]` joint targets
- Uses damped least-squares differential IK; no oracle joint labels

- [x] Write a failing pure contract test for shape, finite values and limit enforcement using real recorded kinematic tensors.
- [x] Implement vectorized DLS IK for the selected left or right 5-joint chain.
- [x] Run the contract test.
- [x] Run the expert in the real 16-env Reach task for at least 100 episodes.
- [x] Gate: success ≥95%, no joint-limit failure and no vectorized reset contamination.

### Task 6: 实现 Push 环境与 scripted expert

**Files:**

- Modify: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/fixed_hand_env_cfg.py`
- Modify: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/mdp/rewards.py`
- Modify: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/mdp/events.py`
- Modify: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/mdp/terminations.py`
- Modify: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/config/berkeley/__init__.py`
- Modify: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/config/berkeley/env_cfg.py`
- Modify: `scripts/vla/scripted_expert.py`
- Create: `tests/vla/test_push_config.py`

**Interfaces:**

- Produces Gym task: `Isaac-Berkeley-Humanoid-Lite-FixedHand-Push-v0`
- Success comes from object-in-target and object-on-table booleans, never `reward > 0`

- [x] Write failing tests for object/target assets, contact sensor, success/failure definitions and task registration.
- [x] Implement the real table, rigid object, target region, randomization, reward and termination.
- [x] Run hand-contact validation before running the expert.
- [x] Extend the DLS expert with approach and push phases using real object pose.
- [x] Run 100 real episodes; gate scripted success ≥90% before data collection.

### Task 7: 导出并验证真实 LeRobot 数据

**Files:**

- Create: `scripts/vla/collect_lerobot.py`
- Create: `scripts/vla/validate_dataset.py`
- Create: `scripts/vla/compute_norm_stats.py`
- Create: `configs/vla/robot_configs/berkeley_humanoid_lite.yaml`
- Create: `tests/vla/test_robot_config.py`
- Create: `tests/vla/test_dataset_validator.py`

**Interfaces:**

- Produces real LeRobot v2.1/v3.0 episodes with three RGB streams, state/action[10], task, timestamps and explicit done/success
- Produces `assets/norm_stats/berkeley_humanoid_lite.json`

- [x] Write a failing robot-config test for exact slices, `subtract_state: true`, image names and 14D canonical arm padding.
- [x] Write validator tests against a small real captured episode; no synthetic dataset is accepted.
- [x] Implement collection directly from the Isaac scripted expert.
- [x] Implement validation for dimensions, timestamps, NaN/Inf, limits, velocity/acceleration/jerk, black frames and recomputed success.
- [x] Collect 16 Reach + 16 Push episodes, validate them and compute norm stats.
- [x] Gate normalize→unnormalize round-trip and LingBot `FeatureTransform` unapply produce exactly 10 finite values.

## Phase 1B：LingBot 原生训练

### Task 8: 增加 LingBot-v2 4×4090 配置和启动前检查

**Files:**

- Create: `configs/vla/berkeley_humanoid_lite_lingbot_v2_4x4090.yaml`
- Create: `scripts/vla/train_lingbot_v2_4x4090.sh`
- Create: `scripts/vla/check_lingbot_training.py`
- Create: `tests/vla/test_lingbot_training_config.py`

**Interfaces:**

- Consumes `LINGBOT_VLA_V2_PATH`, real checkpoint, Qwen3 path, dataset, robot config and norm stats
- Produces a four-rank FSDP2 launch

- [x] Write a failing config test for `fsdp2`, full shard, expert-only, gradient checkpointing, BF16 compute, micro batch 1, global batch 4, empty `align_params`, disabled compile and enabled meta initialization.
- [x] Implement config and preflight checks for Python, exact PyTorch 2.8.0 baseline, four 24 GB GPUs, paths and output isolation.
- [x] Implement the shortest wrapper around upstream `train.sh`; do not copy LingBot source.
- [x] Gate: preflight must fail clearly until `LINGBOT_VLA_V2_PATH` and all real assets exist.

### Task 9: 单机真实 LingBot compatibility

**Files:**

- Modify only if required: Berkeley wrapper/config files from Task 8
- Produce: `outputs/vla/lingbot_v2/compatibility_report.json`

- [x] Load the official 6B checkpoint and Qwen3-VL in the real LingBot environment.
- [x] Run one real sample and a batch of at least two samples.
- [x] Run BF16 action-expert backward with Qwen frozen.
- [x] Assert frozen Qwen parameters have no gradients and optimizer groups contain only expert/heads.
- [x] Record exact total/trainable parameter counts and output action shape.

### Task 10: 4×4090 FSDP2 memory and checkpoint smoke

**Files:**

- Modify: `scripts/vla/check_lingbot_training.py`
- Produce: `outputs/vla/lingbot_v2/<run_id>/memory_report.json`
- Produce: DCP checkpoint under the run directory

- [x] Add per-rank allocated/reserved/peak measurements at model load, FSDP wrap, forward, backward and first two optimizer steps.
- [x] Run 20 real steps; gate each rank at `max_memory_reserved <= 21.5 GiB`.
- [x] Run 100 real steps and save DCP.
- [x] Restart from the saved DCP and continue at least five steps.
- [x] Reject runs that load any depth/video teacher or allocate optimizer state for frozen Qwen.

### Task 11: 32-episode overfit 与正式 SFT

**Files:**

- Create: `scripts/vla/eval_lingbot_v2.py`
- Produce: run manifest, checkpoint, TensorBoard, open-loop metrics and golden batch

- [x] Train on the real 32-episode dataset until action loss clearly overfits.
- [x] Evaluate held-out action error and normalize/unapply parity.
- [x] Train on the full Reach/Push dataset.
- [x] Export a golden batch containing raw observations, normalized inputs, sampled chunk and un-applied 10D actions.
- [x] Record checkpoint, dependency versions, dataset hash, norm-stats hash and joint-order hash.

## Phase 1C：原生闭环

### Task 12: LingBot 原生 Isaac 闭环

**Files:**

- Modify: `scripts/vla/eval_lingbot_v2.py`
- Produce: `closed_loop_metrics.json` and videos

**Interfaces:**

- Model chunk size 50
- Execution horizon 5
- Control rate 20 Hz

- [x] Load the real SFT checkpoint through the upstream LingBot deploy path.
- [x] Execute only the first five actions of every sampled chunk, then replan.
- [x] Apply finite checks, joint limits, max delta and action clip accounting.
- [x] Evaluate held-out Reach and Push randomizations.
- [x] Gate Reach ≥80% and Push ≥60%; result: Reach 37.5%, Push 0%, so return to data/SFT and keep RLinf blocked.
- [x] Execute the pre-approved second tier with 128 Reach + 128 Push and 1000 optimizer steps.
- [x] Re-run the original held-out gate; result: Reach 25.0%, Push 18.75%, so keep RLinf blocked.
- [x] Audit seed comparability; the second-tier absolute gate is reproducible, while the older first-tier report is not
      a strict paired-seed comparison under the current evaluator.

## Phase 2：RLinf

### Task 13: 阶段 2 artifact gate

**Files:**

- Create: `/data/kk/RLinf/tests/e2e_tests/embodied/berkeley_artifact_gate.py`

- [ ] Make the gate require the real P1 checkpoint, robot config, norm stats, dataset manifest, joint-order manifest, golden batch, closed-loop metrics and memory/resume report.
- [ ] Run it against P1 outputs.
- [ ] Do not modify any RLinf model/env code until it passes.

### Task 14: 独立注册 LingBot-VLA v2

**Files:**

- Create: `/data/kk/RLinf/rlinf/models/embodiment/lingbotvla_v2/`
- Modify: `/data/kk/RLinf/rlinf/config.py`
- Modify: `/data/kk/RLinf/rlinf/models/__init__.py`
- Modify: relevant RLinf model installer and FSDP dispatch files identified by repository search
- Create: focused real-checkpoint tests under `/data/kk/RLinf/tests/models/`

- [ ] Write failing registration and checkpoint-load tests using the P1 checkpoint.
- [ ] Register explicit `model_type: lingbotvla_v2`; preserve v1.
- [ ] Reuse upstream LingBot-v2 processor, FeatureTransform, model and checkpoint logic without copying the source tree.
- [ ] Load the P1 checkpoint and reproduce the golden batch action.

### Task 15: Berkeley Isaac wrapper 与 execution horizon

**Files:**

- Create: `/data/kk/RLinf/rlinf/envs/isaaclab/tasks/berkeley_fixed_hand.py`
- Modify: `/data/kk/RLinf/rlinf/envs/isaaclab/__init__.py`
- Modify: RLinf sync and async `MultiStepRolloutWorker` implementations
- Create: focused tests under `/data/kk/RLinf/tests/envs/`

- [ ] Write failing tests for explicit success/failure, reset IDs, `model_chunk_size=50`, `execution_horizon=5` and legacy fallback.
- [ ] Implement the Berkeley wrapper against the real Isaac Gym task.
- [ ] Change rollout chunk counting and env stepping to use execution horizon.
- [ ] Carry `action_time_mask` through rollout storage.
- [ ] Run real frozen-policy rollouts and compare wrapper metrics to P1.

### Task 16: Native/RLinf inference parity

**Files:**

- Modify only the adapter/preprocessing code necessary to pass parity
- Produce: `/data/kk/RLinf/outputs/berkeley/parity_report.json`

- [ ] Compare tokenizer inputs, image tensors, normalized state, active mask, sampled normalized chunk and un-applied 10D prefix against the P1 golden batch.
- [ ] Gate deterministic tensors at declared tolerances and sampled tensors under identical seed/noise.
- [ ] Run real closed-loop frozen-policy evaluation.

### Task 17: Flow-SDE log-prob 与 GRPO

**Files:**

- Create/modify LingBot-v2 `flow_sampler.py`, policy forward and RLinf actor dispatch
- Create focused numeric tests under `/data/kk/RLinf/tests/models/`

- [ ] Write a failing real-model test requiring rollout old log-prob to match actor recomputation before weight updates.
- [ ] Return per-time/per-active-dimension transition log-probs and masks.
- [ ] Exclude canonical padding and unexecuted action times from log-prob, entropy, ratio and loss.
- [ ] Run two real rollout/update steps with no NaN and a restorable checkpoint.
- [ ] Train three seeds and gate at least one task at +10 percentage points over the P1 SFT baseline without reward-hacking indicators.

### Task 18: RL checkpoint export 与原生复测

**Files:**

- Modify RLinf checkpoint/export path only as needed
- Produce exported upstream-compatible LingBot checkpoint and evaluation report

- [ ] Save and restore actor/rollout state.
- [ ] Export weights loadable by the P1 native wrapper.
- [ ] Re-run the P1 closed-loop evaluator.
- [ ] Accept the RL result only if the native evaluator preserves the measured improvement.

## Final Verification Matrix

- [ ] `python -m compileall -q scripts source tests`
- [ ] All focused unit/contract tests pass.
- [ ] Real Isaac Reach/Push vectorized reset, camera and collision reports pass.
- [ ] Real LeRobot dataset validator and LingBot loader pass.
- [ ] Real 4×4090 20-step memory and 100-step resume reports pass.
- [ ] Real P1 native closed-loop baseline passes.
- [ ] Real RLinf golden-batch parity passes.
- [ ] Real GRPO smoke, checkpoint and native re-evaluation pass.
- [ ] No mock packages, fake checkpoints or generated-success shortcuts exist in source.
- [ ] Report every unrun command and its concrete external blocker.
