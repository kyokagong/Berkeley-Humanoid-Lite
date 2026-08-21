# RLInf × Berkeley Humanoid Lite OpenPI End-to-End Implementation Plan（全链路执行计划）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. If the user explicitly requests subagents, superpowers:subagent-driven-development may be used instead. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在固定基座、10D 双臂 Reach 任务上，使用 RLInf 完成可审计的运动规划器数据采集、OpenPI/π0.5 SFT、DAgger、PPO 和独立 Isaac 仿真部署。

**Architecture:** Berkeley 仓库继续作为机器人、任务、规划器、可达性和安全契约的唯一事实来源；RLInf 新增 Berkeley Isaac wrapper、严格 LeRobot 数据路径和 OpenPI 训练配置。执行严格按 contract/runtime → planner/data → SFT → DAgger → PPO → actor-only deployment 推进，每一阶段未过门时不得启动下一阶段。

**Tech Stack:** Python 3.11、Isaac Sim 5.1、Isaac Lab 0.54.3、PyTorch、RLInf 0.4.0、OpenPI/π0.5、LeRobot、Hydra、Ray、FSDP、4 × RTX 4090、JSON/JSONL、TensorBoard。

**Source Design:** `docs/design/rlinf_openpi_end_to_end_design.md`。若两者冲突，先停止执行并更新 design decision；不得由实现者
静默选择其中一版。

## Global Constraints

- 不使用任何 Git 命令；本计划不包含 add、commit、checkout、worktree、diff、status、push 或 PR 步骤。
- 每个任务以测试、机器可读 artifact 和人工 gate 作为非 Git 检查点。
- 不覆盖现有数据集、checkpoint、视频、manifest、normalization statistics 或日志；每次运行使用新目录。
- 不使用 mock simulator、假图像、假 checkpoint、假 reward，不以随机初始化 policy 替代正式 checkpoint，也不伪造成功结果；
  PPO 新增 value head 允许按 Task 18 的固定 seed 初始化并记录 checksum。
- 不运行 CAN、电机、IMU、低层控制、遥操或任何真实机器人命令。
- MVP 只做 `Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0`，不把 Push、Hook/Carry 或双臂 Pinch 混入 gate。
- Berkeley action 始终为固定顺序的 10D absolute joint-position target，单位 radians。
- 唯一模型图像是胸部相机 RGB，逻辑键为 `camera_top`，shape 为 `uint8[224,224,3]`。
- depth、目标坐标、Jacobian、工作空间求解和 planner diagnostics 只用于 sidecar/audit，不进入学生 observation。
- 物理频率 200 Hz，控制和数据频率 20 Hz，OpenPI model horizon 10，execution horizon 5，OpenPI denoise steps 5。
- 每控制步 action delta 上限初值为 0.08 rad；改变它必须升级 contract version 并重新生成数据。
- 初始 SFT statistics 只从 train split 计算；validation、acceptance 和 legacy audit 不得参与。
- 旧 seed 50000–50015 只作为 `legacy_unreachable_audit`，不计入新 acceptance 成功率。
- OpenPI base 权重必须来自用户批准的正式 artifact，放置于 `/data/kk/models/pi05_base` 并记录 SHA-256；缺失时 Phase 0 停止。
- 不在权威 `isaac-lab-template` 容器中执行 RLInf `uv sync`，也不运行会另装 Isaac 的
  `requirements/install.sh embodied --model openpi --env berkeley_humanoid`。
- 训练代码变更遵循 RED → GREEN → real integration smoke；真实训练趋势不能由 unit test 或两次 update 替代。
- Markdown/config-only 检查使用 `rg`、`awk`、parser 和 checksum；不得以 Git 检查替代。
- 本计划取代 `docs/plans/berkeley_humanoid_lite_vla_rlinf_implementation_plan.md` 中当前
  LingBot-first/GRPO 的执行顺序；旧文件保留为历史，不覆盖。

### Command execution context

- Task 1–3 中标注为真实 Isaac/URDF 的 `python` 命令，均在 `isaac-lab-template` 容器的
  `/workspace/isaaclab_extension_template` 内通过 `bash -ic` 执行；代码块展示的是该 shell 内的完整命令。
- Task 1–3 的纯标准库 test 也优先在同一容器运行，避免 host `uv` 与 Isaac/RSL-RL 版本线混用。
- Task 4 建好后，Task 5–22 的 RLInf/OpenPI/Isaac 命令一律在 `rlinf-berkeley-openpi` 内运行；工作目录在命令中显式给出。
- 只读报告、JSON parser 和不 import Isaac 的 Berkeley unit test 可在 host 根目录运行；若 test import task config，则仍使用容器。
- Phase 7 的 native LingBot test 使用其已验证独立环境；不得把 LingBot 依赖强装进权威 Isaac base。需要与 Isaac 闭环时使用
  已有 sidecar/derived runtime 边界。

---

## 0. 阶段图和硬停止门

~~~text
P0 contract + reachable seeds + runtime + π0.5 artifact
  -> P1 RLInf Isaac success/info/done semantics
  -> P2 Berkeley wrapper + strict RLInf collection
  -> P3 32-episode round-trip + overfit
  -> P4 256+64 SFT + closed-loop ≥50%
  -> P5 DAgger ≥ SFT +10 percentage points
  -> P6 PPO ≥ DAgger +10 percentage points and final ≥80%
  -> P7 independent actor-only deployment
  -> P8 optional LingBot-v2 adapter/SFT/DAgger/GRPO
~~~

| Gate | 必须满足 | 未满足时 |
|---|---|---|
| P0 | planner ≥95%，runtime import/CUDA/Isaac/OpenPI smoke，正式 π0.5 权重存在 | 不采集数据 |
| P1 | 正 progress 不再误报 success，真实 infos 保留，chunk done mask 正确 | 不注册 Berkeley RLInf env |
| P2 | RLInf 严格 writer 无缺帧，10D/单相机/20 Hz 对齐 | 不扩至 256 episode |
| P3 | 32 episode 能 overfit，首 action round-trip 正确 | 不做正式 SFT |
| P4 | 64 acceptance seeds success ≥50%，安全错误 0 | 不做 DAgger |
| P5 | 相对 SFT ≥+10 pp，label coverage 合格，干预趋势下降 | 不做 PPO |
| P6 | 相对 DAgger ≥+10 pp，最终 ≥80%，安全错误 0 | 不称全链路完成 |
| P7 | 新进程仅靠 checkpoint/stats/contract 重建，结果可复现 | 不进入 LingBot 后续 |

## 1. 文件责任图

### Berkeley 仓库

| 文件 | 单一责任 |
|---|---|
| `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/contracts.py` | 10D、相机、控制频率、安全常量和 manifest |
| `scripts/vla/analyze_reach_workspace.py` | 真实 URDF/Isaac 工作空间资格计算 |
| `scripts/vla/build_reach_seed_registry.py` | 生成不重叠、带余量的 seed registry |
| `scripts/vla/scripted_expert.py` | DLS planner 和真实资格报告 |
| `scripts/vla/validate_dataset.py` | LeRobot schema、时序、split、动作和图像 gate |
| `scripts/vla/eval_rlinf_openpi.py` | actor-only 独立 Isaac 部署评测 |
| `configs/vla/reach_seed_registry_v1.json` | train/validation/acceptance/legacy seed 真相 |
| `tests/vla/test_rlinf_contract_manifest.py` | contract JSON 单元测试 |
| `tests/vla/test_reach_seed_registry.py` | seed 分割、余量和数量测试 |

### RLInf 仓库

| 文件 | 单一责任 |
|---|---|
| `rlinf/envs/isaaclab/isaaclab_env.py` | 通用 Isaac infos、success 和 chunk terminal 语义 |
| `rlinf/envs/isaaclab/tasks/berkeley_reach.py` | Berkeley env construction、observation、planner label |
| `rlinf/envs/isaaclab/__init__.py` | task id → env class 注册 |
| `rlinf/data/embodied_io_struct.py` | `valid_step_mask` 和 expert label 的传输 |
| `rlinf/envs/wrappers/collect_episode.py` | strict episode 对齐和 executed/expert action 归档 |
| `rlinf/data/lerobot_writer.py` | 10D single-camera 与可选 expert label schema |
| `rlinf/models/embodiment/openpi/dataconfig/berkeley_reach_dataconfig.py` | Berkeley LeRobot → OpenPI data transform |
| `rlinf/models/embodiment/openpi/policy/berkeley_reach_policy.py` | Berkeley inference input/output transform |
| `rlinf/models/embodiment/openpi/openpi_action_model.py` | expert label batch target 与 pad mask |
| `rlinf/workers/actor/fsdp_dagger_policy_worker.py` | online LeRobot DAgger 更新 |
| `examples/embodiment/collect_berkeley_reach.py` | 单进程 deterministic planner collection |
| `examples/sft/config/berkeley_reach_sft_openpi_pi05.yaml` | SFT |
| `examples/embodiment/config/env/isaaclab_berkeley_reach.yaml` | RLInf env defaults |
| `examples/embodiment/config/isaaclab_berkeley_reach_dagger_openpi_pi05.yaml` | DAgger |
| `examples/embodiment/config/isaaclab_berkeley_reach_ppo_openpi_pi05.yaml` | PPO |
| `tests/unit_tests/test_isaaclab_episode_semantics.py` | success/info/done pure tensor regression |
| `tests/unit_tests/test_berkeley_openpi_transforms.py` | 10D/single camera/pad/round-trip |
| `tests/e2e_tests/embodied/test_berkeley_ppo_two_updates.py` | 两 update smoke |

### Cross-boundary field mapping

| 语义 | Berkeley / RLInf runtime | LeRobot archive | OpenPI batch | Shape |
|---|---|---|---|---|
| chest RGB | `camera_top` → `main_images` | `image` | `observation/image` | single step `[224,224,3]` |
| arm state | `states` | `state` | `observation/state` | single step `[10]` |
| actual action | `executed_actions` | canonical `actions` | initial SFT target `actions` | frame `[10]`; sampled window `[10,10]` |
| student request | `student_requested_actions` | `student_requested_actions` | DAgger diagnostic only | chunk `[5,10]` |
| planner label | `expert_label_actions` | `expert_actions` | DAgger target `actions` | runtime `[5,10]`; sampled window `[10,10]` |
| label valid | `expert_label_valid` | `expert_label_valid` | `valid_action_mask` component | runtime `[5]`; window `[10]` |
| actual expert control | `intervene_flags` | `intervene_flag` | metric, not target selector | runtime `[5]`; frame `[1]` |
| terminal validity | `valid_step_mask` | implied by terminal + pad metadata | `valid_action_mask` / PPO loss mask | runtime `[5]` |

runtime 统一使用 chunk plural 字段，LeRobot 使用 frame feature 名；Task 8/14/15 只在这张表定义的边界改名。任何代码不得把
`expert_label_valid` 等同 `intervene_flag`，也不得把 `expert_actions` 覆盖 canonical `actions`。

---

## Phase 0：冻结契约、可达集、权重和运行环境

### Task 1: 导出单一 10D 机器人契约

**Files:**

- Modify: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/contracts.py:7-48`
- Create: `scripts/vla/export_rlinf_contract.py`
- Create: `tests/vla/test_rlinf_contract_manifest.py`
- Output: `outputs/vla/contracts/berkeley_fixed_arm_v1.json`

**Interfaces:**

- Produces: `ARM_CONTRACT_VERSION = "berkeley_fixed_arm_v1"`
- Produces: `PHYSICS_HZ = 200`
- Produces: `CONTROL_HZ = 20`
- Produces: `MAX_ACTION_DELTA_RAD = 0.08`
- Produces: `arm_contract_manifest() -> dict[str, object]`
- Consumes: existing `ARM_JOINT_NAMES`、`ARM_ACTION_DIM`、`CAMERA_NAMES`

- [ ] **Step 1: 写失败测试**

~~~python
from berkeley_humanoid_lite.tasks.manipulation.contracts import arm_contract_manifest


def test_rlinf_contract_is_exact():
    contract = arm_contract_manifest()
    assert contract["version"] == "berkeley_fixed_arm_v1"
    assert contract["action"]["type"] == "absolute_joint_position"
    assert contract["action"]["unit"] == "rad"
    assert contract["action"]["shape"] == [10]
    assert contract["camera_names"] == ["camera_top"]
    assert contract["camera_shape"] == [224, 224, 3]
    assert contract["camera_dtype"] == "uint8"
    assert contract["physics_hz"] == 200
    assert contract["control_hz"] == 20
    assert contract["max_action_delta_rad"] == 0.08
    assert contract["joint_names"] == [
        "arm_left_shoulder_pitch_joint",
        "arm_left_shoulder_roll_joint",
        "arm_left_shoulder_yaw_joint",
        "arm_left_elbow_pitch_joint",
        "arm_left_elbow_roll_joint",
        "arm_right_shoulder_pitch_joint",
        "arm_right_shoulder_roll_joint",
        "arm_right_shoulder_yaw_joint",
        "arm_right_elbow_pitch_joint",
        "arm_right_elbow_roll_joint",
    ]
~~~

- [ ] **Step 2: 运行 RED**

Run inside `isaac-lab-template`:

~~~bash
python -m unittest tests.vla.test_rlinf_contract_manifest -v
~~~

Expected: FAIL because `arm_contract_manifest` does not exist.

- [ ] **Step 3: 实现最小 manifest**

~~~python
ARM_CONTRACT_VERSION = "berkeley_fixed_arm_v1"
PHYSICS_HZ = 200
CONTROL_HZ = 20
MAX_ACTION_DELTA_RAD = 0.08


def arm_contract_manifest() -> dict[str, object]:
    return {
        "version": ARM_CONTRACT_VERSION,
        "joint_names": list(ARM_JOINT_NAMES),
        "state": {"shape": [ARM_ACTION_DIM], "dtype": "float32"},
        "action": {
            "shape": [ARM_ACTION_DIM],
            "dtype": "float32",
            "type": "absolute_joint_position",
            "unit": "rad",
        },
        "camera_names": list(CAMERA_NAMES),
        "camera_shape": [224, 224, 3],
        "camera_dtype": "uint8",
        "physics_hz": PHYSICS_HZ,
        "control_hz": CONTROL_HZ,
        "max_action_delta_rad": MAX_ACTION_DELTA_RAD,
    }
~~~

- [ ] **Step 4: 实现 exporter**

`export_rlinf_contract.py` 使用标准库 `json` 和 `hashlib`，写 JSON 后打印 SHA-256。若目标文件已经存在且
内容不同，除非显式传入 `--output` 指向新文件，否则失败，不覆盖。

- [ ] **Step 5: 运行 GREEN 和 checksum**

~~~bash
python -m unittest tests.vla.test_rlinf_contract_manifest tests.vla.test_contracts -v
python scripts/vla/export_rlinf_contract.py \
  --output outputs/vla/contracts/berkeley_fixed_arm_v1.json
sha256sum outputs/vla/contracts/berkeley_fixed_arm_v1.json
~~~

Expected: tests PASS；JSON 中 10 个关节顺序与 asset 完全一致。

- [ ] **Step 6: 非 Git 检查点**

记录 contract JSON 的绝对路径、SHA-256 和生成命令。任何后续 dataset/checkpoint manifest 均引用该
checksum。

### Task 2: 生成带 1.5 cm 余量的 Reach seed registry

**Files:**

- Modify: `scripts/vla/analyze_reach_workspace.py:49-218`
- Create: `scripts/vla/build_reach_seed_registry.py`
- Create: `tests/vla/test_reach_seed_registry.py`
- Create after real qualification: `configs/vla/reach_seed_registry_v1.json`
- Output: `outputs/vla/diagnostics/reach_seed_qualification_v1.json`

**Interfaces:**

- Consumes: `solve_target(target_position, selected_hand, joint_limits) -> dict`
- Produces: `qualify_seed(seed: int, profile: str) -> dict[str, object]`
- Produces registry candidate splits:
  `planner_qualification=100`、`schema_smoke=40`、`train=320`、
  `validation=80`、`acceptance=64`、`dagger_d0/d1/d2=256 each`、`ppo_train=256`、`ppo_validation=64`、
  `legacy_unreachable_audit=16`
- Qualification: `minimum_distance_m <= 0.025`，success threshold 保持 `0.04`

- [ ] **Step 1: 写失败的 registry 纯测试**

~~~python
import json
from pathlib import Path


def test_registry_has_disjoint_reachable_splits():
    registry = json.loads(Path("configs/vla/reach_seed_registry_v1.json").read_text())
    expected = {
        "planner_qualification": 100,
        "schema_smoke": 40,
        "train": 320,
        "validation": 80,
        "acceptance": 64,
        "dagger_d0": 256,
        "dagger_d1": 256,
        "dagger_d2": 256,
        "ppo_train": 256,
        "ppo_validation": 64,
        "legacy_unreachable_audit": 16,
    }
    seen = set()
    for name, count in expected.items():
        rows = registry["splits"][name]
        assert len(rows) == count
        seeds = {row["seed"] for row in rows}
        if name != "legacy_unreachable_audit":
            assert seen.isdisjoint(seeds)
            seen |= seeds
            assert all(row["minimum_distance_m"] <= 0.025 for row in rows)
~~~

- [ ] **Step 2: 运行 RED**

~~~bash
python -m unittest tests.vla.test_reach_seed_registry -v
~~~

Expected: FAIL because registry file does not exist.

- [ ] **Step 3: 抽取单 seed qualification**

将现有 `main()` 内对 Isaac reset、URDF/Isaac FK cross-check 和 `solve_target` 的调用抽为
`qualify_seed`。保留 differential evolution 的 `maxiter=400`、`popsize=20`、`tol=1e-10` 和
joint-limit margin `0.05 rad`。

- [ ] **Step 4: 固定候选 namespace**

`build_reach_seed_registry.py` 按升序扫描下列 namespace，并分别选取前述数量的合格候选：

~~~text
planner_qualification: 70000-70999
schema_smoke:          71000-71999
train:                 72000-75999
validation:            76000-76999
acceptance:            77000-77999
dagger_d0:             78000-79999
dagger_d1:             80000-81999
dagger_d2:             82000-83999
ppo_validation:        84000-84999
ppo_train:             85000-86999
legacy audit:           50000-50015
~~~

对非 legacy split 只接受 residual ≤0.025 m、optimizer success、FK error ≤1e-5 m、joint margin
合格的记录。按 selected hand 和 initial-distance near/mid/far 分层取样；不能为凑数量重复 seed。

- [ ] **Step 5: 运行真实 Isaac/URDF qualification**

~~~bash
python scripts/vla/build_reach_seed_registry.py \
  --output configs/vla/reach_seed_registry_v1.json \
  --report outputs/vla/diagnostics/reach_seed_qualification_v1.json \
  --device cuda:0
~~~

Expected: registry 数量完整；left/right 与 near/mid/far 均非空；旧 50006、50010、50012 保留并标记
unreachable。

- [ ] **Step 6: 运行 GREEN**

~~~bash
python -m unittest tests.vla.test_reach_seed_registry -v
python -m json.tool configs/vla/reach_seed_registry_v1.json >/dev/null
sha256sum configs/vla/reach_seed_registry_v1.json
~~~

- [ ] **Step 7: 非 Git 检查点**

保存 registry 和 qualification report 的 SHA-256。若候选范围不足以凑齐某 split，任务失败并扩大一个
新的、不重叠的 namespace version；不得降低 0.015 m reachability margin。

### Task 3: 修复并重新资格认证 Reach planner

**Files:**

- Modify: `scripts/vla/scripted_expert.py:57-329`
- Modify: `tests/vla/test_scripted_expert_contract.py`
- Output: `outputs/vla/expert/reach_planner_qualification_v1.json`

**Interfaces:**

- Consumes: `damped_least_squares_targets(env, target, damping, gain, max_delta) -> torch.Tensor[B,10]`
- Consumes: `configs/vla/reach_seed_registry_v1.json` split `planner_qualification`
- Produces: planner report with per-seed success、final/min distance、first jump、joint margin、non-finite

- [ ] **Step 1: 加入 task id 回归测试**

当前 `scripted_expert.py` 的 Reach task id 分支包含相邻重复字符串风险。测试要求：

~~~python
from scripts.vla.scripted_expert import task_id_for


def test_reach_task_id_is_registered_id_once():
    assert task_id_for("reach") == "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0"
~~~

- [ ] **Step 2: 运行 RED**

~~~bash
python -m unittest tests.vla.test_scripted_expert_contract -v
~~~

Expected: FAIL because `task_id_for` is not defined.

- [ ] **Step 3: 实现最小 helper 并增加 registry CLI**

~~~python
def task_id_for(task: str) -> str:
    ids = {
        "reach": "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0",
        "push": "Isaac-Berkeley-Humanoid-Lite-FixedHand-Push-v0",
    }
    return ids[task]
~~~

新增 `--seed-registry` 和 `--split`；qualification 使用单 env 顺序 reset，确保每条记录对应确切 seed。

- [ ] **Step 4: 运行纯测试**

~~~bash
python -m unittest tests.vla.test_scripted_expert_contract -v
~~~

- [ ] **Step 5: 运行真实 planner gate**

~~~bash
python scripts/vla/scripted_expert.py \
  --task reach \
  --num-envs 1 \
  --episodes 100 \
  --seed-registry configs/vla/reach_seed_registry_v1.json \
  --split planner_qualification \
  --damping 0.05 \
  --gain 0.8 \
  --max-delta 0.08 \
  --device cuda:0 \
  --headless \
  --output outputs/vla/expert/reach_planner_qualification_v1.json
~~~

Expected:

- success ≥95/100；
- left/right 各自 ≥95%；
- non-finite、joint-limit failure、first action >0.08 rad、reset contamination 均为 0；
- success 均 hold 3 control steps。

- [ ] **Step 6: 停止门**

若 planner 未过 95%，只调整 planner 或 reachable target contract；不得启动 Task 6 的 RLInf collection。

### Task 4: 建立不污染权威 Isaac 栈的 RLInf/OpenPI runtime

**Files:**

- Create: `/data/kk/RLinf/docker/Dockerfile.berkeley-openpi`
- Create: `/data/kk/RLinf/docker/compose.berkeley-openpi.yaml`
- Create: `scripts/vla/check_rlinf_openpi_runtime.py`
- Create: `tests/vla/test_rlinf_runtime_report.py`
- Output: `outputs/vla/runtime/rlinf_openpi_runtime_v1.json`
- Required external artifact: `/data/kk/models/pi05_base`

**Interfaces:**

- Base image: existing `isaac-lab-template`
- Container name: `rlinf-berkeley-openpi`
- Mounts:
  `/data/kk/RLinf -> /opt/RLinf`、
  `/data/kk/Berkeley-Humanoid-Lite -> /workspace/isaaclab_extension_template`、
  `/data/kk/Berkeley-Humanoid-Lite -> /workspace/berkeley`、
  `/data/kk/models -> /data/kk/models:ro`
- Canonical working directory: `/workspace/berkeley`；`/workspace/isaaclab_extension_template` 仅保留 base image/Isaac
  extension 兼容，两者绑定同一个 host directory
- Produces verified interpreter path used by all later RLInf commands

- [ ] **Step 1: 写 runtime report 测试**

测试要求 report 包含并满足：

~~~python
assert report["python"].startswith("3.11.")
assert report["cuda_available"] is True
assert report["berkeley_task_registered"] is True
assert report["rlinf_version"] == "0.4.0"
assert report["openpi_import"] is True
assert report["pi05_checkpoint_exists"] is True
assert report["torch_changed_from_base"] is False
~~~

- [ ] **Step 2: 记录 base versions**

在授权可访问 Docker 后运行：

~~~bash
docker exec -w /workspace/isaaclab_extension_template isaac-lab-template \
  bash -ic 'python -c "import json,sys,torch; print(json.dumps({\"python\":sys.version,\"torch\":torch.__version__,\"cuda\":torch.version.cuda}))"'
~~~

将输出作为 Docker build arg 或 runtime report 的 `base_versions`，不修改 base container。

- [ ] **Step 3: 编写派生 Dockerfile**

Dockerfile 必须：

1. `FROM isaac-lab-template`；
2. 不执行 RLInf `uv sync`；
3. 不调用 `install_isaaclab_env`；
4. 先安装 RLInf editable package `--no-deps`；
5. 只安装 runtime checker 报告为缺失、且不改变 torch/torchvision/torchaudio 的 OpenPI/RLInf embodied
   依赖；
6. build 后再次断言 torch/CUDA 与 base 相同。

如果 OpenPI 必需依赖要求替换 torch，立即停止此任务，改用 RLInf heterogeneous node_groups；不得强装。

- [ ] **Step 4: 构建并启动派生服务**

~~~bash
cd /data/kk/RLinf
docker compose -f docker/compose.berkeley-openpi.yaml build
docker compose -f docker/compose.berkeley-openpi.yaml up -d
~~~

- [ ] **Step 5: 运行 import/CUDA/Isaac/OpenPI smoke**

~~~bash
docker exec -w /workspace/isaaclab_extension_template rlinf-berkeley-openpi \
  bash -ic 'python scripts/vla/check_rlinf_openpi_runtime.py \
  --rlinf-root /opt/RLinf \
  --model /data/kk/models/pi05_base \
  --output outputs/vla/runtime/rlinf_openpi_runtime_v1.json'
~~~

Expected: Berkeley task registration、RLInf、OpenPI、LeRobot、CUDA tensor 和一 env Isaac subprocess 均成功。

- [ ] **Step 6: 正式权重 gate**

若 `/data/kk/models/pi05_base` 不存在或 checksum 未由用户确认，记录 blocker 并停止。不得下载未知
checkpoint，也不得用随机初始化跳过。

- [ ] **Step 7: 非 Git 检查点**

~~~bash
python -m json.tool outputs/vla/runtime/rlinf_openpi_runtime_v1.json >/dev/null
sha256sum outputs/vla/runtime/rlinf_openpi_runtime_v1.json
~~~

---

## Phase 1：修正 RLInf Isaac 通用语义

### Task 5: 保留真实 infos，并禁止 Berkeley 用正 reward 伪造 success

**Files:**

- Modify: `/data/kk/RLinf/rlinf/envs/isaaclab/isaaclab_env.py:73-150`
- Create: `/data/kk/RLinf/tests/unit_tests/test_isaaclab_episode_semantics.py`

**Interfaces:**

- Consumes: `infos["success"]` and optional `infos["failure"]`
- Produces: `episode.success_once`、`episode.failure_once`、`episode.return`、`episode.episode_len`
- Config: `strict_success_info: bool`，Berkeley 为 true，其他现有 Isaac task 默认 false

- [ ] **Step 1: 写正 progress 但未 success 的失败测试**

~~~python
def test_positive_progress_is_not_success_in_strict_mode():
    env = make_metric_harness(strict_success_info=True, num_envs=2)
    info = {"success": torch.tensor([False, False]), "failure": torch.tensor([False, False])}
    result = env._record_metrics(torch.tensor([1.0, 0.2]), torch.tensor([False, False]), info)
    assert result["episode"]["success_once"].tolist() == [False, False]
~~~

再覆盖：显式 success、failure、缺失 success 时 strict mode 抛错、legacy mode 保持兼容。
`make_metric_harness` 只构造类状态和真实 torch tensor，不模拟 Isaac 结果。

- [ ] **Step 2: 运行 RED**

~~~bash
cd /opt/RLinf
python -m pytest tests/unit_tests/test_isaaclab_episode_semantics.py -q
~~~

Expected: positive reward 被当前代码错误记为 success，测试 FAIL。

- [ ] **Step 3: 修改 `step` 保留原始 infos**

将当前传空字典改为：

~~~python
infos = self._record_metrics(step_reward, terminations, infos)
~~~

不丢失 task wrapper 写入的 success、failure、target distance 和 seed。

- [ ] **Step 4: 修改 `_record_metrics`**

严格模式使用：

~~~python
success = infos.get("success")
if success is None and self.cfg.get("strict_success_info", False):
    raise KeyError("strict_success_info requires infos['success']")
if success is None:
    success = step_reward > 0
self.success_once |= success.bool()
self.fail_once |= infos.get("failure", torch.zeros_like(success)).bool()
~~~

episode reward 的除数使用 `clamp_min(1)`，防止 step 0 除零。

- [ ] **Step 5: 运行 GREEN 和现有 Isaac e2e config parse**

~~~bash
python -m pytest tests/unit_tests/test_isaaclab_episode_semantics.py -q
python examples/embodiment/train_embodied_agent.py \
  --config-path /opt/RLinf/tests/e2e_tests/embodied \
  --config-name isaaclab_ppo_openpi_pi05 \
  --cfg job >/tmp/isaaclab_ppo_openpi_pi05_resolved.yaml
~~~

Expected: unit tests PASS；现有 Stack Cube 配置仍能解析。

- [ ] **Step 6: 非 Git 检查点**

运行 `ruff check` 仅针对修改文件和新测试。记录测试 stdout；不运行 Git。

### Task 6: 在 chunk 中保留首次 done，并传播 valid-step mask

**Files:**

- Modify: `/data/kk/RLinf/rlinf/envs/isaaclab/isaaclab_env.py:153-210`
- Modify: `/data/kk/RLinf/rlinf/data/embodied_io_struct.py:51-315`
- Modify: `/data/kk/RLinf/rlinf/workers/env/env_worker.py:430-580`
- Modify: `/data/kk/RLinf/rlinf/workers/actor/fsdp_actor_worker.py:1200-1340`
- Modify: `/data/kk/RLinf/tests/unit_tests/test_isaaclab_episode_semantics.py`

**Interfaces:**

- Produces: `valid_step_mask: bool[B,K]`
- Produces: `first_done_index: int64[B]`，无 done 时为 K
- Extends: `EnvOutput.valid_step_mask`
- Guarantees: first done 之后 reward/logprob/value/advantage/loss 均无贡献

- [ ] **Step 1: 写中途 done 的失败测试**

输入两 env、K=5：

~~~text
env0 done pattern: [F, T, F, F, F]
env1 done pattern: [F, F, F, F, F]
expected valid:   [[T, T, F, F, F],
                   [T, T, T, T, T]]
expected first:  [1, 5]
~~~

断言 env0 后 3 个 action 被替换为最后安全 target，原始 done 不被移动到第 5 列。

- [ ] **Step 2: 运行 RED**

~~~bash
python -m pytest tests/unit_tests/test_isaaclab_episode_semantics.py -q
~~~

Expected: current `chunk_step` 仍执行全部 action，并在 auto-reset/ignore 模式只保留最后一列 done。

- [ ] **Step 3: 修改 chunk loop**

为每个 env 维护 `alive` 和 `hold_target`。必须先用 e2e probe 确认当前 Isaac `ManagerBasedRLEnv.step` 返回的是 terminal observation
还是内部 auto-reset observation，并从 infos 中提取真实 terminal observation。第 k 步前：

~~~python
step_valid = alive.clone()
actions = torch.where(alive[:, None], chunk_actions[:, k], hold_target)
obs, reward, terminated, truncated, info = self.step(actions, auto_reset=False)
done = terminated | truncated
alive &= ~done
valid_step_mask.append(step_valid)
~~~

首次 done 后仍可为 batch 形状调用 env step，但只发送当前 simulator state 对应的 hold target；如果 Isaac 已内部 reset，该 target 必须
来自 reset 后 state，不能沿用上一 episode 的 last action。所有隐藏 sub-step 输出由 mask 排除；chunk 结束时用 registry 指定的下一
seed 显式 reset，防止内部 auto-reset 消耗 RNG 或推进的状态泄漏到下一正式 episode。

- [ ] **Step 4: 扩展 `EnvOutput`**

新增 optional tensor `valid_step_mask`，并在 `__post_init__`、`merge_env_outputs`、`to_dict` 中与
rewards/dones 相同地处理。`env_worker.env_interact_step` 从 chunk info 取该字段并放入
`chunk_step_payload` 与 `EnvOutput`。

- [ ] **Step 5: 让 actor loss 使用显式 mask**

`_process_received_rollout_batch` 将现有 `compute_loss_mask(dones)` 与 `valid_step_mask` 做 AND。
chunk-level reward/logprob 使用 `valid_step_mask.any(-1)`；step-level reward 在 mask 外清零。
time-limit truncation 的 terminal observation 保留用于 bootstrap，success/failure termination 不 bootstrap。

- [ ] **Step 6: 运行 GREEN**

~~~bash
python -m pytest \
  tests/unit_tests/test_isaaclab_episode_semantics.py \
  tests/unit_tests/test_overlap_env_bootstrap.py -q
python -m compileall -q rlinf
~~~

- [ ] **Step 7: 现有 Isaac 两步回归**

在派生容器用现有 RLInf Stack Cube e2e config 运行最小步数：

~~~bash
cd /opt/RLinf
STEPS=2 SAVE_INTER=1 bash examples/embodiment/run_embodiment.sh \
  isaaclab_franka_stack_cube_ppo_openpi_pi05
~~~

Expected: runner 完成 2 steps，mask shape 与 checkpoint 写入正常。该 smoke 不代表学习质量。

另检查同一 registry seed 在“前一 episode 恰好 chunk 中途 done”和“episode 边界恰好位于 chunk 末尾”两种运行中的下一 reset
target/state checksum 相同；不相同表示存在 double-reset/RNG contamination，Task 6 不通过。

### Task 7: 新增 Berkeley Isaac wrapper 和 task registration

**Files:**

- Create: `/data/kk/RLinf/rlinf/envs/isaaclab/tasks/berkeley_reach.py`
- Modify: `/data/kk/RLinf/rlinf/envs/isaaclab/__init__.py`
- Create: `/data/kk/RLinf/examples/embodiment/config/env/isaaclab_berkeley_reach.yaml`
- Create: `/data/kk/RLinf/tests/e2e_tests/embodied/isaaclab_berkeley_reach_env_smoke.yaml`
- Create: `/data/kk/RLinf/tests/unit_tests/test_berkeley_isaac_registration.py`

**Interfaces:**

- Produces class:
  `IsaaclabBerkeleyReachEnv(IsaaclabBaseEnv)`
- Registers task:
  `Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0`
- `_wrap_obs(obs) -> {"main_images", "states", "task_descriptions"}`
- `expert_action() -> {"action", "valid", "target_distance", "joint_margin"}`
- Strict config:
  `strict_success_info=true`、`strict_done_mask=true`

- [ ] **Step 1: 写注册和 observation 失败测试**

~~~python
def test_berkeley_task_is_registered():
    env_cfg = OmegaConf.create({
        "init_params": {"id": "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0"}
    })
    cls = get_env_cls("isaaclab", env_cfg)
    assert cls.__name__ == "IsaaclabBerkeleyReachEnv"
~~~

另用真实 captured observation tensor 检查：

~~~python
assert wrapped["main_images"].shape == (2, 224, 224, 3)
assert wrapped["main_images"].dtype == torch.uint8
assert wrapped["states"].shape == (2, 10)
assert "wrist_images" not in wrapped
~~~

- [ ] **Step 2: 运行 RED**

~~~bash
python -m pytest tests/unit_tests/test_berkeley_isaac_registration.py -q
~~~

Expected: task id 不在 `REGISTER_ISAACLAB_ENVS`。

- [ ] **Step 3: 实现 env construction**

沿用 `tasks/stack_cube.py` 的 subprocess/AppLauncher pattern，但：

- import `berkeley_humanoid_lite.tasks`；
- 用 Berkeley registry 加载 env config；
- 强制 headless + cameras；
- 设置 `scene.num_envs`、seed 和 224×224 chest camera；
- 不创建 wrist/table cameras；
- 从 termination manager 的 `success`、`failure` 构造显式 infos；
- 将 target distance、selected hand、seed、joint margin 写 info；
- action 只接受 finite `float32[B,10]` absolute targets。

- [ ] **Step 4: 注册**

`rlinf/envs/isaaclab/__init__.py` 的 mapping 增加：

~~~python
"Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0": IsaaclabBerkeleyReachEnv
~~~

- [ ] **Step 5: 运行 GREEN**

~~~bash
python -m pytest tests/unit_tests/test_berkeley_isaac_registration.py -q
python examples/embodiment/train_embodied_agent.py \
  --config-path /opt/RLinf/tests/e2e_tests/embodied \
  --config-name isaaclab_berkeley_reach_env_smoke \
  --cfg job >/tmp/berkeley_reach_config.yaml
~~~

该 smoke config 只组合 Berkeley env、RLInf 现有 OpenPI model schema 和 runner 必需字段，用于 Hydra validation；不实例化
模型或启动 PPO，也不伪造 simulator output。

- [ ] **Step 6: 真实 1-env/4-env smoke**

~~~bash
python -m pytest tests/e2e_tests/embodied/test_berkeley_reach_env.py -q
~~~

该 e2e test 在真实 Isaac 中分别创建 1 和 4 env，执行 20 个 zero/hold actions，检查 image/state/action、
显式 success key、部分 reset 和 finite。

- [ ] **Step 7: 非 Git 检查点**

保存 smoke JSON 于
`outputs/vla/rlinf_openpi/env_smoke_v1.json`，包括 exact task id、contract checksum、shape、fps 和 seed。

---

## Phase 2：RLInf 严格 LeRobot 数据采集

### Task 8: 让 CollectEpisode 对 Berkeley fail fast 并保留三种动作

**Files:**

- Modify: `/data/kk/RLinf/rlinf/envs/wrappers/collect_episode.py:74-820`
- Modify: `/data/kk/RLinf/rlinf/data/lerobot_writer.py:34-205`
- Create: `/data/kk/RLinf/tests/unit_tests/test_collect_episode_strict.py`

**Interfaces:**

- New args:
  `strict_required_fields: bool = False`、
  `store_expert_labels: bool = False`
- Canonical `actions`: actual `executed_action`
- Optional `expert_actions: float32[10]`
- Optional `expert_label_valid: bool[1]`
- `intervene_flag`: expert action was actually executed

- [ ] **Step 1: 写缺图像/状态/动作失败测试**

严格模式分别构造缺少 image、state、action 的真实 numpy/tensor frame buffer，要求：

~~~python
with pytest.raises(ValueError, match="rank=0 env=0 episode=0 frame=1 missing=image"):
    wrapper._buffer_to_lerobot_ep(buffer, env_idx=0, is_success=False)
~~~

再检查任何单 frame invalid 时整条 episode 未提交，而不是跳过该 frame 后保存短 episode。

- [ ] **Step 2: 写动作语义测试**

给同一 frame：

~~~text
requested student = [0.1] * 10
expert label      = [0.2] * 10
executed action   = [0.3] * 10
intervene_flag    = false
~~~

要求 LeRobot `actions=[0.3]*10`、`expert_actions=[0.2]*10`、flag false。expert 接管时 executed 才等于
expert 的安全裁剪结果。

- [ ] **Step 3: 运行 RED**

~~~bash
python -m pytest tests/unit_tests/test_collect_episode_strict.py -q
~~~

Expected: current code 静默 `continue`，且没有 expert label schema。

- [ ] **Step 4: 实现严格转换**

`_buffer_to_lerobot_ep` 在 strict mode：

1. 先验证 observations/actions/infos 长度；
2. 每 frame 必须有 image/state/executed action；
3. shape 必须为 image 224×224×3、state/action 10；
4. 任何 non-finite 或缺失字段抛含 rank/env/episode/frame/key 的异常；
5. 不向 writer 提交部分 episode。

- [ ] **Step 5: 扩展 writer auto schema**

`LeRobotDatasetWriter.create` 增加 `has_expert_labels`。true 时创建：

~~~python
"expert_actions": {"dtype": "float32", "shape": (action_dim,), "names": ["expert_actions"]},
"expert_label_valid": {"dtype": "bool", "shape": (1,), "names": ["expert_label_valid"]},
~~~

默认 false，保持现有环境兼容。

- [ ] **Step 6: 运行 GREEN 和 writer/reader round-trip**

~~~bash
python -m pytest tests/unit_tests/test_collect_episode_strict.py -q
python -m compileall -q rlinf
~~~

使用真实 LeRobot reader 回读临时目录；assert frame count 不变、fps=20、single image、10D state/action。

- [ ] **Step 7: 非 Git 检查点**

运行现有 online LeRobot DAgger unit/e2e 相关测试，确认默认
`strict_required_fields=false`、`has_expert_labels=false` 不改变其他任务。

### Task 9: 增加确定性 Berkeley 数据采集入口和跨仓数据验证器

**Files:**

- Create: `/data/kk/RLinf/examples/embodiment/collect_berkeley_reach.py`
- Create: `/data/kk/RLinf/examples/embodiment/config/collect_berkeley_reach.yaml`
- Create: `/data/kk/RLinf/tests/unit_tests/test_berkeley_collection_config.py`
- Modify: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/validate_dataset.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/tests/vla/test_rlinf_lerobot_dataset.py`

**Interfaces:**

~~~python
def collect_split(
    *,
    seed_registry: pathlib.Path,
    split: str,
    raw_save_dir: pathlib.Path,
    successful_view_dir: pathlib.Path,
    required_successes: int,
    max_attempts: int,
) -> CollectionSummary
~~~

命令只接受 seed registry 中已有的 `schema_smoke`、`train`、`validation` split；明确拒绝 `acceptance`，防止验收 seed 被
planner 数据触碰。禁止在命令行临时生成随机 seed。raw dataset 保留全部尝试；successful view 分别精确物化
schema=32、train=256、validation=64 条 planner-qualified successful demonstrations。

- [ ] **Step 1: 写配置解析 RED test**

加载 YAML 后断言：task id、`num_envs=1`、fps=20、camera=`camera_top`、10D absolute action、
`strict_required_fields=true`、`only_save_success=false`。后一个设置很重要：采集器要保留失败 episode 以发现 planner/data
问题，正式 SFT validator 再只选择成功且合格的数据。

~~~bash
cd /opt/RLinf
python -m pytest tests/unit_tests/test_berkeley_collection_config.py -q
~~~

Expected: 配置和入口尚不存在。

- [ ] **Step 2: 实现单一采集入口**

入口按 registry 顺序逐 seed reset，不允许 vector env 改变 episode 与 seed 的一一对应。每条 episode 写入：

~~~text
image, state, actions, task, done, is_success, intervene_flag, segment_id
~~~

其中 `actions` 来自 env info 的 actual `executed_action`。episode 完成后立即读回 frame count 和 metadata；schema、写入或
回读失败时整个命令以非零状态退出，并在 summary 中留下 `episode_index/seed/error`。任务未成功是正常 raw 结果，仍完整保留；
采集器继续下一个候选 seed，直到达到 `required_successes` 或耗尽 `max_attempts`。后者发生时非零退出。
语言首版只允许 `Reach the red target with the left hand.` 和
`Reach the blue target with the right hand.`；模板 id、selected hand 和 target color 写入 manifest，三者不一致时 fail fast。

- [ ] **Step 3: 扩展 Berkeley validator 的 RLInf LeRobot 模式**

增加参数：

~~~bash
--format rlinf_lerobot --expected-fps 20 --expected-action-dim 10 \
--expected-camera image --strict-transition-alignment
~~~

验证器检查：

1. `meta/info.json`、episode/parquet/video 索引均可读；
2. 每条 episode 的 frame index 连续，长度与 video frame 数相同；
3. image 是 uint8 224×224×3，state/action 是 finite float32[10]；
4. action 在 joint limit 内且逐步 delta ≤0.08 rad，state/action order checksum 等于 contract；
5. timestamp 严格落在 0.05 s 网格，`done` 仅最后一帧为 true；
6. `is_success` 与 final env success 一致；
7. 逐帧满足 `(obs_t, executed_action_t, obs_{t+1})`，没有重复或跳过时间戳；
8. image 非空、非冻结、无重复/缺帧；
9. seed、split、contract checksum 可从 dataset metadata 追溯；
10. `task` UTF-8 string 与 selected hand/target color 一致，空字符串或错误手侧为 invalid episode。

- [ ] **Step 4: 用三帧脉冲夹具写 validator RED test**

夹具在第 1 帧的 joint 3 写入唯一脉冲，下一 observation 写入相应状态变化。分别制造 missing frame、swapped action、
错误 fps，要求 validator 给出明确错误。测试使用临时真实 LeRobot dataset，不使用自定义假 reader。

- [ ] **Step 5: 运行 GREEN**

~~~bash
cd /opt/RLinf
python -m pytest tests/unit_tests/test_berkeley_collection_config.py -q

cd /workspace/berkeley
python -m pytest tests/vla/test_rlinf_lerobot_dataset.py -q
python -m compileall -q scripts/vla tests/vla
~~~

- [ ] **Step 6: 在衍生容器采集 raw smoke 并物化 32 条成功 view**

~~~bash
docker exec -w /opt/RLinf rlinf-berkeley-openpi bash -ic '
python examples/embodiment/collect_berkeley_reach.py \
  --config-path /opt/RLinf/examples/embodiment/config \
  --config-name collect_berkeley_reach \
  runner.seed_registry=/workspace/berkeley/configs/vla/reach_seed_registry_v1.json \
  runner.split=schema_smoke \
  runner.required_successes=32 \
  runner.max_attempts=40 \
  env.data_collection.raw_save_dir=/workspace/berkeley/outputs/vla/rlinf_openpi/data/schema_smoke_raw_v1 \
  env.data_collection.successful_view_dir=/workspace/berkeley/outputs/vla/rlinf_openpi/data/schema_smoke_v1'
~~~

- [ ] **Step 7: 验证 32 条并写数据清单**

~~~bash
docker exec -w /workspace/berkeley rlinf-berkeley-openpi bash -ic '
python scripts/vla/validate_dataset.py \
  outputs/vla/rlinf_openpi/data/schema_smoke_v1 \
  --format rlinf_lerobot \
  --expected-fps 20 \
  --expected-action-dim 10 \
  --expected-camera image \
  --strict-transition-alignment \
  --replay-env Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0 \
  --replay-samples 16 \
  --output outputs/vla/rlinf_openpi/reports/schema_smoke_v1.json'
~~~

先对 `schema_smoke_raw_v1` 运行相同 validator，再验证 successful view。Gate D0：raw 全部尝试和 view 32/32 可读、0
missing/NaN/shape error、0 transition misalignment；raw manifest 保留所有失败和选择原因，view 只引用 32 条成功 episode，
不复制或重编号出无法追溯的数据。16 个真实 Isaac replay sample 的动作方向/next-state delta 必须与数据一致。未通过时停止，不
启动 OpenPI。

---

## Phase 3：OpenPI π0.5 数据适配与 SFT

### Task 10: 增加 Berkeley OpenPI data config、单相机变换和 padding-aware SFT loss

**Files:**

- Create: `/data/kk/RLinf/rlinf/models/embodiment/openpi/dataconfig/berkeley_reach_dataconfig.py`
- Create: `/data/kk/RLinf/rlinf/models/embodiment/openpi/policy/berkeley_reach_policy.py`
- Modify: `/data/kk/RLinf/rlinf/models/embodiment/openpi/dataconfig/__init__.py:510-565`
- Modify: `/data/kk/RLinf/rlinf/models/embodiment/openpi/openpi_action_model.py:379-735`
- Modify: `/data/kk/RLinf/rlinf/models/embodiment/openpi/openpi_action_model.py:664-735`
- Modify: `/data/kk/RLinf/toolkits/lerobot/calculate_norm_stats.py`
- Create: `/data/kk/RLinf/tests/unit_tests/test_berkeley_openpi_transforms.py`
- Create: `/data/kk/RLinf/tests/unit_tests/test_openpi_masked_sft_loss.py`
- Create: `/data/kk/RLinf/tests/unit_tests/test_calculate_norm_stats_output.py`

**Contract:**

~~~text
LeRobot image/state/actions/task
  -> observation/image, observation/state, actions, prompt
  -> base image slot valid, two unused image slots zero + mask false
  -> state padded 10 -> model state dimension
  -> action chunk [10,10] padded only in model feature dimension
  -> OpenPI prediction sliced back to [10,10]
~~~

- [ ] **Step 1: 写 transform shape/round-trip RED test**

构造带非对称 joint 值和非方形像素图案的 sample，断言：

~~~python
assert model_input.images["base_0_rgb"].shape == (224, 224, 3)
assert model_input.image_masks["base_0_rgb"]
assert not model_input.image_masks["left_wrist_0_rgb"]
assert not model_input.image_masks["right_wrist_0_rgb"]
assert env_action.shape == (10, 10)
np.testing.assert_allclose(env_action, original_action, atol=1e-6)
~~~

同时检查没有 BGR/RGB 互换、没有左右镜像、joint 0/5 未交换。

- [ ] **Step 2: 写 masked loss RED test**

提取纯函数：

~~~python
def masked_action_loss(
    per_element_loss: torch.Tensor,
    valid_action_mask: torch.Tensor,
) -> torch.Tensor
~~~

两个 batch 只改变 padded horizon 的 target 为极大值，loss 必须完全相同；mask 全 false 时必须抛
`ValueError("valid_action_mask contains no valid elements")`，不能静默返回 0 或 NaN。

- [ ] **Step 3: 运行 RED**

~~~bash
cd /opt/RLinf
python -m pytest \
  tests/unit_tests/test_berkeley_openpi_transforms.py \
  tests/unit_tests/test_openpi_masked_sft_loss.py \
  tests/unit_tests/test_calculate_norm_stats_output.py -q
~~~

Expected: Berkeley config/policy 和 masked helper 尚不存在，当前 `loss.mean()` 会计算 padding。

- [ ] **Step 4: 实现 `pi05_berkeley_reach` config**

`RepackTransform` 固定映射：

~~~python
{
    "observation/image": "image",
    "observation/state": "state",
    "actions": "actions",
    "prompt": "task",
}
~~~

`action_horizon=10`、`action_dim=10`、single valid image。禁止为了复用 Isaac Stack 的双视角 7D config 而复制/补造第二
相机。

- [ ] **Step 5: 将 LeRobot pad mask 传到 loss**

`prepare_lerobot_sft_batch` 将 `action_is_pad[B,10]` 转为
`valid_action_mask[B,10,10]`。`sft_forward` 先按 environment action dimension 切片，再计算：

~~~python
loss = (per_element_loss * valid_action_mask).sum() / valid_action_mask.sum()
~~~

如果 dataset 不含 `action_is_pad`，仅允许在所有 episode 都至少 10 个剩余 action 的 fixed-window test 中缺省全 true；正式
Berkeley 配置必须提供该字段。

- [ ] **Step 6: 实现显式 stats output**

给 `calculate_norm_stats.py` 增加 required `output_dir`；禁止再隐式使用 `assets_dirs / repo_id` 推导本地输出。输出目录存在且
manifest checksum 不同则失败，不覆盖。unit test 使用绝对 dataset path，断言 dataset 目录未新增 `norm_stats.json`，文件只出现在
explicit output。

- [ ] **Step 7: 运行 GREEN 和现有 OpenPI 回归**

~~~bash
python -m pytest \
  tests/unit_tests/test_berkeley_openpi_transforms.py \
  tests/unit_tests/test_openpi_masked_sft_loss.py \
  tests/unit_tests/test_calculate_norm_stats_output.py -q
python -m pytest tests/unit_tests -k 'openpi and not gpu' -q
python -m compileall -q rlinf/models/embodiment/openpi toolkits/lerobot
~~~

- [ ] **Step 8: 只基于 schema-smoke train 数据计算 stats**

~~~bash
docker exec -w /opt/RLinf rlinf-berkeley-openpi bash -ic '
python toolkits/lerobot/calculate_norm_stats.py \
  --config-name pi05_berkeley_reach \
  --repo-id /workspace/berkeley/outputs/vla/rlinf_openpi/data/schema_smoke_v1 \
  --output-dir /workspace/berkeley/outputs/vla/rlinf_openpi/assets/schema_smoke_v1'
~~~

输出固定为 `/workspace/berkeley/outputs/vla/rlinf_openpi/assets/schema_smoke_v1/norm_stats.json`，同时记录 dataset manifest
checksum；validation/acceptance 数据绝不参与统计。

- [ ] **Step 9: 非 Git 检查点**

写 `outputs/vla/rlinf_openpi/reports/openpi_transform_v1.json`，包含输入/模型/输出 shape、joint-order checksum、camera
checksum、mask valid count 和 normalization source manifest。

### Task 11: 用 32 条 fixed batch 做 π0.5 可过拟合性和动作闭环验证

**Files:**

- Create: `/data/kk/RLinf/examples/sft/config/berkeley_reach_sft_openpi_pi05.yaml`
- Create: `/data/kk/RLinf/tests/unit_tests/test_berkeley_sft_config.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/evaluate_openpi_batch.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/tests/vla/test_evaluate_openpi_batch.py`

**Fixed run:**

~~~text
base model: /data/kk/models/pi05_base
dataset: outputs/vla/rlinf_openpi/data/schema_smoke_v1
stats: outputs/vla/rlinf_openpi/assets/schema_smoke_v1/norm_stats.json
max_steps: 500
save_interval: 100
seed: 0
action_horizon: 10
~~~

- [ ] **Step 1: 写 config RED test**

断言 config 使用 `pi05_berkeley_reach`、一个图像、10D action、horizon 10、bf16 参数、fp32 reduce、gradient
checkpointing，以及 `/data/kk/models/pi05_base`。模型目录不存在时配置加载必须 fail fast，不允许自动下载另一个 checkpoint。

- [ ] **Step 2: 实现固定 overfit config**

使用 RLInf `train_vla_sft.py` 和已有 FSDP actor，不另写训练循环。把路径、batch、step 全部设为 Hydra 可覆盖字段；默认
`micro_batch_size=4`、`global_batch_size=16`、`lr=2.5e-5`、warmup=50、total=500，日志路径由命令显式覆盖。

- [ ] **Step 3: 实现离线 batch evaluator**

`evaluate_openpi_batch.py` 从数据集固定抽取 128 个有效 window，执行与 rollout 相同的 normalize → predict → unnormalize →
10D slice，输出：masked first-5-step MAE、first-action MAE、每 joint MAE、pad fraction 和 non-finite count。

- [ ] **Step 4: 运行 unit GREEN**

~~~bash
cd /opt/RLinf
python -m pytest tests/unit_tests/test_berkeley_sft_config.py -q

cd /workspace/berkeley
python -m pytest tests/vla/test_evaluate_openpi_batch.py -q
~~~

- [ ] **Step 5: 启动 500-step overfit**

~~~bash
docker exec -w /opt/RLinf rlinf-berkeley-openpi bash -ic '
python examples/sft/train_vla_sft.py \
  --config-path /opt/RLinf/examples/sft/config \
  --config-name berkeley_reach_sft_openpi_pi05 \
  runner.max_steps=500 \
  runner.save_interval=100 \
  runner.logger.log_path=/workspace/berkeley/outputs/vla/rlinf_openpi/runs/sft_overfit_v1 \
  data.train_data_paths=/workspace/berkeley/outputs/vla/rlinf_openpi/data/schema_smoke_v1 \
  actor.model.openpi.assets_dir=/workspace/berkeley/outputs/vla/rlinf_openpi/assets \
  actor.model.openpi.asset_id=schema_smoke_v1'
~~~

- [ ] **Step 6: 对 base 和 step-500 做同一离线评估**

~~~bash
docker exec -w /workspace/berkeley rlinf-berkeley-openpi bash -ic '
python scripts/vla/evaluate_openpi_batch.py \
  --dataset outputs/vla/rlinf_openpi/data/schema_smoke_v1 \
  --base-model /data/kk/models/pi05_base \
  --trained-actor outputs/vla/rlinf_openpi/runs/sft_overfit_v1/checkpoints/global_step_500/actor \
  --config-name pi05_berkeley_reach \
  --samples 128 \
  --seed 0 \
  --output outputs/vla/rlinf_openpi/reports/sft_overfit_v1.json'
~~~

Gate S0：train loss 相对首 20 step 中位数下降至少 90%，step-500 的 raw first-action MAE ≤0.02 rad，
first-5-step MAE ≤0.03 rad，0 non-finite，且 joint 0/5 误差没有异常交换。未通过先定位数据/变换/loss，禁止扩大数据或启动
DAgger。

### Task 12: 建立不依赖 RLInf rollout worker 的 actor-only Isaac 评估入口

**Files:**

- Create: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/eval_rlinf_openpi.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/source/berkeley_humanoid_lite/berkeley_humanoid_lite/vla/openpi_actor.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/tests/vla/test_openpi_actor.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/tests/vla/test_eval_rlinf_openpi_cli.py`

**CLI contract:**

~~~bash
python scripts/vla/eval_rlinf_openpi.py \
  --task Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0 \
  --actor-dir /workspace/berkeley/outputs/vla/rlinf_openpi/runs/sft_overfit_v1/checkpoints/global_step_500/actor \
  --openpi-config pi05_berkeley_reach \
  --seed-registry configs/vla/reach_seed_registry_v1.json \
  --split acceptance \
  --num-episodes 64 \
  --num-envs 1 \
  --denoise-steps 5 \
  --action-horizon 10 \
  --execute-steps 5 \
  --output /workspace/berkeley/outputs/vla/rlinf_openpi/reports/sft_overfit_actor_eval_v1.json
~~~

`--actor-dir` 和 `--output` 必须解析为绝对路径；相对路径仅允许在本文后续从固定 `/workspace/berkeley` working directory
运行的命令中使用。

- [ ] **Step 1: 写 actor pre/postprocess parity RED test**

同一 observation 同时送给 RLInf OpenPI action model helper 和 Berkeley actor，固定随机 seed/denoise steps，要求 raw chunk、
unnormalized 10D chunk、first-5 commands 在 `atol=1e-5` 内一致。

- [ ] **Step 2: 写 receding-horizon 与 reset RED test**

验证每次推理产生 10 步、只执行前 5 步；episode done 后清空缓存，下一 seed 必须立即重新推理，不能执行上个 episode 的第
6 步。每一步仍通过 env 0.08 rad limiter，报告 requested 与 executed delta。

- [ ] **Step 3: 实现最小 actor loader**

只复用 RLInf/OpenPI 的模型和 transforms，不实例化 Ray placement group、rollout worker、critic、optimizer 或 dataset writer。
loader 必须加载 actor weights、OpenPI config、随 checkpoint 打包的 normalization stats 和 contract manifest；任一缺失 fail
fast。

- [ ] **Step 4: 实现 evaluator**

按 registry 顺序评估，输出 per-seed：success、final error、episode steps、max requested/executed delta、termination reason、
inference p50/p95、seed split、model checksum。汇总使用 Wilson 95% CI，不只输出均值。

- [ ] **Step 5: 运行 unit GREEN 和 2-seed real Isaac smoke**

~~~bash
cd /workspace/berkeley
python -m pytest \
  tests/vla/test_openpi_actor.py \
  tests/vla/test_eval_rlinf_openpi_cli.py -q

docker exec -w /workspace/berkeley rlinf-berkeley-openpi bash -ic '
python scripts/vla/eval_rlinf_openpi.py \
  --task Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0 \
  --actor-dir outputs/vla/rlinf_openpi/runs/sft_overfit_v1/checkpoints/global_step_500/actor \
  --openpi-config pi05_berkeley_reach \
  --seed-registry configs/vla/reach_seed_registry_v1.json \
  --split schema_smoke \
  --num-episodes 2 \
  --num-envs 1 \
  --denoise-steps 5 \
  --action-horizon 10 \
  --execute-steps 5 \
  --output outputs/vla/rlinf_openpi/reports/sft_overfit_closed_loop_smoke_v1.json'
~~~

Expected: 两条都完整结束、0 stale action、0 shape/non-finite/safety error。这里不以成功率判定泛化。

### Task 13: 采集 256+64 条正式数据并完成首轮 SFT 闭环门槛

**Files:**

- Modify: `/data/kk/RLinf/examples/sft/config/berkeley_reach_sft_openpi_pi05.yaml`
- Create: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/build_dataset_manifest.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/select_rlinf_checkpoint.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/tests/vla/test_dataset_split_leakage.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/tests/vla/test_select_rlinf_checkpoint.py`

- [x] **Step 1: 写 split 泄漏 RED test**

读取 registry 和多个 dataset manifest，断言 train/validation/acceptance seed 两两无交集，normalization source 只能是 train，
同一初始状态 checksum 不得跨 split 重复。旧 seeds 50000–50015 只标为 legacy diagnostics，不进入三组正式 split。

- [x] **Step 2: 采集 raw candidates 并物化 train 256 和 validation 64**

~~~bash
docker exec -w /opt/RLinf rlinf-berkeley-openpi bash -ic '
python examples/embodiment/collect_berkeley_reach.py \
  --config-path /opt/RLinf/examples/embodiment/config \
  --config-name collect_berkeley_reach \
  runner.seed_registry=/workspace/berkeley/configs/vla/reach_seed_registry_v1.json \
  runner.split=train runner.required_successes=256 runner.max_attempts=320 \
  env.data_collection.raw_save_dir=/workspace/berkeley/outputs/vla/rlinf_openpi/data/train_raw_v1 \
  env.data_collection.successful_view_dir=/workspace/berkeley/outputs/vla/rlinf_openpi/data/train_v1'

docker exec -w /opt/RLinf rlinf-berkeley-openpi bash -ic '
python examples/embodiment/collect_berkeley_reach.py \
  --config-path /opt/RLinf/examples/embodiment/config \
  --config-name collect_berkeley_reach \
  runner.seed_registry=/workspace/berkeley/configs/vla/reach_seed_registry_v1.json \
  runner.split=validation runner.required_successes=64 runner.max_attempts=80 \
  env.data_collection.raw_save_dir=/workspace/berkeley/outputs/vla/rlinf_openpi/data/validation_raw_v1 \
  env.data_collection.successful_view_dir=/workspace/berkeley/outputs/vla/rlinf_openpi/data/validation_v1'
~~~

- [x] **Step 3: 分别验证并冻结 manifest**

四个 raw/view dataset 都运行 Task 9 validator。`build_dataset_manifest.py` 写 episode 数、frame 数、成功/失败数、seed list、
planner residual quantiles、所有 meta/parquet/video checksum、contract checksum 和 raw→view episode mapping。Gate D1：raw
train 和 validation 的 planner 成功率各自 ≥95%，view 精确为 256/64 条成功示范，任何 transition alignment error 均为 0。
若 planner 不足，返回 Task 3；successful view 不能用来掩盖 raw planner 低于 95%。

- [x] **Step 4: 只用 train_v1 重算 stats**

~~~bash
docker exec -w /opt/RLinf rlinf-berkeley-openpi bash -ic '
python toolkits/lerobot/calculate_norm_stats.py \
  --config-name pi05_berkeley_reach \
  --repo-id /workspace/berkeley/outputs/vla/rlinf_openpi/data/train_v1 \
  --output-dir /workspace/berkeley/outputs/vla/rlinf_openpi/assets/train_v1'
~~~

稳定输出固定为
`outputs/vla/rlinf_openpi/assets/train_v1/norm_stats.json`，并将 train manifest checksum 写入 stats metadata。

- [ ] **Step 5: 运行正式 SFT v1**

~~~bash
docker exec -w /opt/RLinf rlinf-berkeley-openpi bash -ic '
python examples/sft/train_vla_sft.py \
  --config-path /opt/RLinf/examples/sft/config \
  --config-name berkeley_reach_sft_openpi_pi05 \
  runner.max_steps=5000 \
  runner.save_interval=500 \
  runner.logger.log_path=/workspace/berkeley/outputs/vla/rlinf_openpi/runs/sft_v1 \
  data.train_data_paths=/workspace/berkeley/outputs/vla/rlinf_openpi/data/train_v1 \
  actor.model.openpi.assets_dir=/workspace/berkeley/outputs/vla/rlinf_openpi/assets \
  actor.model.openpi.asset_id=train_v1'
~~~

先用 4 GPU（actor placement `0-3`）；若显存或吞吐不合格，记录 profile 后才允许改 micro/global batch，global batch 和有效
optimizer step 数保持不变。不要把 schema-smoke overfit checkpoint 当正式初始化；正式 SFT 从 `/data/kk/models/pi05_base` 启动。

- [ ] **Step 6: 每 500 step 做离线 validation 并选择 checkpoint**

使用固定 validation 128 windows。选择规则预先固定为：0 non-finite 前提下 first-action MAE 最低；不按 acceptance 成功率挑
checkpoint，避免泄漏。`select_rlinf_checkpoint.py` 枚举明确 step、调用 Task 11 evaluator、复制 actor 并写 source checksum：

~~~bash
docker exec -w /workspace/berkeley rlinf-berkeley-openpi bash -ic '
python scripts/vla/select_rlinf_checkpoint.py \
  --mode sft_open_loop \
  --run outputs/vla/rlinf_openpi/runs/sft_v1 \
  --steps 500 1000 1500 2000 2500 3000 3500 4000 4500 5000 \
  --validation-dataset outputs/vla/rlinf_openpi/data/validation_v1 \
  --samples 128 \
  --metric first_action_mae \
  --direction min \
  --output-actor outputs/vla/rlinf_openpi/runs/sft_v1/selected_actor \
  --report outputs/vla/rlinf_openpi/reports/sft_v1_selection.json'
~~~

unit test 覆盖 tie-break：metric 相同选择较早 step；任一 non-finite candidate 排除；source actor 缺失或 checksum 改变则失败。

- [ ] **Step 7: 用独立 runner 做 64-seed acceptance**

~~~bash
docker exec -w /workspace/berkeley rlinf-berkeley-openpi bash -ic '
python scripts/vla/eval_rlinf_openpi.py \
  --task Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0 \
  --actor-dir outputs/vla/rlinf_openpi/runs/sft_v1/selected_actor \
  --openpi-config pi05_berkeley_reach \
  --seed-registry configs/vla/reach_seed_registry_v1.json \
  --split acceptance \
  --num-episodes 64 \
  --num-envs 1 \
  --denoise-steps 5 \
  --action-horizon 10 \
  --execute-steps 5 \
  --output outputs/vla/rlinf_openpi/reports/sft_v1_acceptance.json'
~~~

`selected_actor` 由 checkpoint selection 脚本复制生成并附 manifest，不允许手工软链接到后来变化的 latest checkpoint。

Gate S1：acceptance 64 seeds 成功率 ≥50%，0 contract/shape/non-finite/safety violation，requested-action limit violation=0，
executed-action limit violation=0。未达标时按失败 seed 回放，优先审计视觉、目标可见性、动作时序和数据覆盖；不得直接进入 PPO
掩盖 SFT 问题。

#### Task 13 执行决策记录（2026-08-05）

原命令中的 `v1` 是首次运行标识，不是允许覆盖的固定目录。首次 formal raw collection 暴露出
`planner_qualification` 动态通过但 train/validation 仅做静态可达筛选的问题；该次数据保留为失败诊断。按 Step 3 的
“planner 不足则返回 Task 3”执行真实候选 rollout 后，权威 formal artifact 使用新的、不可覆盖的 `v4` 名称：

- train candidate audit：385 条中 346 条动态成功，成功率 89.8701%；
- validation candidate audit：103 条中 94 条动态成功，成功率 91.2621%；
- `reach_seed_registry_v4.json` 从真实成功集合平衡抽取 train 320、validation 80，并保留既有
  planner/schema/acceptance/legacy splits；registry SHA-256 为
  `d5bed340615f7094f88cb73a17573e026543e46dd880d83bf2359027975a9d85`；
- `train_raw_v4`/`train_v4` 为 256/256 成功、6,845 frames；
- `validation_raw_v4`/`validation_v4` 为 64/64 成功、1,840 frames；
- 四份 validator 均通过，并各做 16 条真实 Isaac 首步 replay；所有 state/action replay error 为 0；
- 四份 frozen manifest 的 split isolation 通过，共 320 个跨 train/validation 唯一 initial-state checksum，validation
  normalization source 明确指向 `manifests/train_v4.json`；
- stats 只从 `train_v4` 计算，`assets/train_v4/source_manifest.json` 同时绑定内部 view manifest 与 frozen train
  manifest；train manifest SHA-256 为
  `21b28bbf2ca253db6da073c741ad16c579b721d554d0e338a0422a2038639b72`。

四卡 SFT 按 Step 5 原样先 profile，在 optimizer step 0 前因节点 RAM 达到 119.71/125.63 GB（95.2884%）被 Ray
终止；失败 run 和结构化报告保存在 `runs/sft_v4_4gpu_memory_profile` 与
`reports/sft_v4_4gpu_memory_profile.json`。因此 formal `sft_v4` 改用 placement `0-1`、每卡 micro batch 4、梯度累积
2，global batch 仍为 16、optimizer steps 仍为 5,000、save interval 仍为 500；初始化时节点内存约 88/125 GiB。
Step 6/7 的所有 `sft_v1`/`validation_v1`/registry v1 参数在本次不可覆盖执行中对应替换为
`sft_v4`/`validation_v4`/registry v4，选择规则和门槛不变。

---

## Phase 4：env-side planner DAgger

### Task 14: 实现同一 `obs_t` 的 planner 标签与三动作执行协议

**Files:**

- Create: `/data/kk/Berkeley-Humanoid-Lite/source/berkeley_humanoid_lite/berkeley_humanoid_lite/vla/dagger_teacher.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/tests/vla/test_dagger_teacher.py`
- Modify: `/data/kk/RLinf/rlinf/envs/isaaclab/tasks/berkeley_reach.py`
- Modify: `/data/kk/RLinf/rlinf/envs/isaaclab/isaaclab_env.py:119-220`
- Modify: `/data/kk/RLinf/rlinf/data/embodied_io_struct.py:51-560`
- Modify: `/data/kk/RLinf/rlinf/workers/env/env_worker.py:430-580`
- Create: `/data/kk/RLinf/tests/unit_tests/test_berkeley_dagger_protocol.py`

**Per-step result:**

~~~python
@dataclass(frozen=True)
class DaggerActionDecision:
    student_requested_action: torch.Tensor  # [B, 10]
    expert_label_action: torch.Tensor       # [B, 10]
    expert_label_valid: torch.Tensor        # [B]
    executed_action: torch.Tensor           # [B, 10]
    intervene_flag: torch.Tensor            # [B]
    safety_triggered: torch.Tensor           # [B]
~~~

- [ ] **Step 1: 写 observation/action alignment RED test**

构造三步确定性状态，让 teacher 标签编码 observation sequence id；断言 frame t 的 expert label 只由 `obs_t` 计算，而非
step 后的 `obs_{t+1}`。再对 student、expert、executed 写三个不同脉冲，检查输出不互相覆盖。

- [ ] **Step 2: 写 beta 语义和确定性 RED test**

固定 `(base_seed, episode_seed, control_step)` 生成 Bernoulli decision。同一三元组重跑完全一致；beta=0 时 student 执行，
beta=1 且 label valid 时 expert 执行。无效 expert 不得因 beta 被执行；此时 student 经过 safety limiter 后执行，并增加
`planner_invalid`。

- [ ] **Step 3: 写 limiter 后动作测试**

`student_requested_action` 和 `expert_label_action` 保存 limiter 前的 10D absolute target；canonical
`executed_action` 必须是选择后再经过 joint limit 和 0.08 rad delta limit 的实际 target。`intervene_flag` 仅表示 expert 被
选中执行，不表示“存在标签”；`safety_triggered` 单独记录。

- [ ] **Step 4: 运行 RED**

~~~bash
cd /workspace/berkeley
python -m pytest tests/vla/test_dagger_teacher.py -q

cd /opt/RLinf
python -m pytest tests/unit_tests/test_berkeley_dagger_protocol.py -q
~~~

- [ ] **Step 5: 复用 qualified DLS planner 实现 teacher**

把 Task 3 qualification 的 solver 参数和关节顺序导入 `DaggerTeacherConfig`，其 checksum 必须等于 planner report。teacher
对每个 visited state 计算 label；不能用另一个 VLA checkpoint 冒充 expert，也不能在 rollout worker 里对变换后的 observation
重新估计目标。

- [ ] **Step 6: 在 chunk 输出 label/execution tensors**

对 K=5 输出：

~~~text
student_requested_actions [B,5,10]
expert_label_actions      [B,5,10]
expert_label_valid        [B,5]
executed_actions          [B,5,10]
intervene_flags           [B,5]
safety_triggered          [B,5]
valid_step_mask           [B,5]
~~~

首次 done 后所有 label/intervention/safety flag 置 false，动作由 Task 6 hold 逻辑填充但 `valid_step_mask=false`。将字段放入
`EnvOutput` 和 `Trajectory` 的显式成员，不能藏在会被丢弃的临时 info dict。

- [ ] **Step 7: 运行 GREEN 和 1-env real Isaac 脉冲 smoke**

~~~bash
python -m pytest tests/unit_tests/test_berkeley_dagger_protocol.py -q

cd /workspace/berkeley
python -m pytest tests/vla/test_dagger_teacher.py -q

docker exec -w /opt/RLinf rlinf-berkeley-openpi bash -ic '
python -m pytest tests/e2e_tests/embodied/test_berkeley_dagger_alignment.py -q'
~~~

e2e test 必须使用真实 Berkeley env、固定 student pulse、beta 序列 `[0,1,0,1,0]`，回读 next state 和 LeRobot frame，
证明 saved canonical action 等于 actual executed action。

- [ ] **Step 8: 非 Git 检查点**

写 `outputs/vla/rlinf_openpi/reports/dagger_alignment_smoke_v1.json`。Gate A0：0 frame misalignment、0 action field
collision、0 terminal 后 valid label/action；否则不进入 online DAgger。

### Task 15: 让 RLInf online LeRobot DAgger 学 expert labels，而不是 executed/student action

**Files:**

- Modify: `/data/kk/RLinf/rlinf/data/embodied_io_struct.py:425-560`
- Modify: `/data/kk/RLinf/rlinf/workers/actor/fsdp_dagger_policy_worker.py`
- Modify: `/data/kk/RLinf/rlinf/models/embodiment/openpi/openpi_action_model.py:617-735`
- Modify: `/data/kk/RLinf/rlinf/envs/wrappers/collect_episode.py:239-560`
- Modify: `/data/kk/RLinf/rlinf/data/lerobot_writer.py:34-205`
- Create: `/data/kk/RLinf/examples/embodiment/config/isaaclab_berkeley_reach_dagger_openpi_pi05.yaml`
- Create: `/data/kk/RLinf/tests/unit_tests/test_dagger_expert_label_batch.py`
- Create: `/data/kk/RLinf/tests/unit_tests/test_berkeley_dagger_config.py`

**New config contract:**

~~~yaml
algorithm:
  dagger:
    training_target: expert_label
    require_full_chunk_label: false
    archive_executed_action: true
    only_save_expert: false
    beta: 0.50
    online_lerobot:
      enabled: true
      only_success: false
      fps: 20
~~~

- [ ] **Step 1: 写 target-selection RED test**

batch 中 `actions=executed`、`expert_actions=expert` 且数值刻意不同。`training_target=expert_label` 时 model target 必须等于
expert；archive 仍保留 executed。默认/其他任务未设置时继续使用当前 action 字段，避免改变 Libero 行为。

- [ ] **Step 2: 写 label/pad/terminal 联合 mask RED test**

有效 mask 定义为：

~~~python
train_mask = expert_label_valid & ~action_is_pad & valid_step_mask
~~~

要求 partial chunk 只训练有效位置；无有效 label 的 window 从 sampler 排除并计数，不能把 student/executed action 回填成
target。mask 外 target 改为任意值不影响 loss。

- [ ] **Step 3: 运行 RED**

~~~bash
cd /opt/RLinf
python -m pytest \
  tests/unit_tests/test_dagger_expert_label_batch.py \
  tests/unit_tests/test_berkeley_dagger_config.py -q
~~~

- [ ] **Step 4: 扩展 trajectory selection**

保留现有 `extract_intervene_traj(mode="all")` 给旧任务；新增
`extract_expert_labeled_traj(require_full_chunk_label: bool)`，选择 `expert_label_valid & valid_step_mask`。不要把“实际
干预片段”和“有专家标签的 visited state”复用同一 selector。

- [ ] **Step 5: 扩展 online LeRobot archive**

每 frame 保存 canonical `actions=executed_action`，另存 `student_requested_actions`、`expert_actions`、
`expert_label_valid`、`intervene_flag`、`safety_triggered`。DAgger 默认保留成功和失败 episode，因为 recovery/error states
正是目标分布；report 分开统计，不以 `only_success=true` 过滤。

- [ ] **Step 6: 修改 OpenPI batch preparation**

`prepare_lerobot_sft_batch` 接受 `target_field` 和 mask fields。在任何 input normalization 前选定 expert target；input state
仍来自同一 frame，output transform 只处理 target。返回 `valid_action_mask` 给 Task 10 masked loss。

- [ ] **Step 7: 编写 Berkeley DAgger config composition**

actor/rollout 都先按 `/data/kk/models/pi05_base` 和 `pi05_berkeley_reach` 构造；actor 再从
`sft_v1/selected_actor/model_state_dict/full_weights.pt` strict load，随后由 RLInf weight sync 在首次 rollout 前同步给 rollout。
不能把 RLInf FSDP actor directory 误当 OpenPI base `model_path`。不配置 `runner.expert_ckpt_path` 和
`rollout.expert_model`；expert 只来自 env-side planner。固定 action horizon=10、execution horizon=5、denoise steps=5、one
image、action dim=10、episode=200 control steps。
`env.eval.seed_split=validation` 用于 checkpoint selection；`acceptance` 不出现在 training config。
normalization 固定读取 `assets/train_v1/norm_stats.json`；DAgger archive 即使分布改变也不自动重算或替换 stats。

- [ ] **Step 8: 运行 GREEN 和现有 DAgger 回归**

~~~bash
python -m pytest \
  tests/unit_tests/test_dagger_expert_label_batch.py \
  tests/unit_tests/test_berkeley_dagger_config.py -q
python -m pytest tests/unit_tests -k 'dagger or collect_episode' -q
python -m compileall -q rlinf
~~~

- [ ] **Step 9: config dump 审计**

~~~bash
python examples/embodiment/train_embodied_agent.py \
  --config-path /opt/RLinf/examples/embodiment/config \
  --config-name isaaclab_berkeley_reach_dagger_openpi_pi05 \
  --cfg job >/tmp/berkeley_reach_dagger_resolved.yaml
rg -n 'expert_ckpt_path|expert_model|training_target|only_success|beta|action_dim|num_action_chunks|num_steps' \
  /tmp/berkeley_reach_dagger_resolved.yaml
~~~

Expected: 无非空 model expert；`training_target=expert_label`、`only_success=false`，三种 horizon 数字为 10/5/5。

### Task 16: 顺序运行 D0/D1/D2 并以独立 acceptance 选择 checkpoint

**Files:**

- Reuse: `/data/kk/RLinf/examples/embodiment/config/isaaclab_berkeley_reach_dagger_openpi_pi05.yaml`
- Reuse: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/select_rlinf_checkpoint.py`
- Reuse: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/eval_rlinf_openpi.py`
- Output: `/data/kk/Berkeley-Humanoid-Lite/outputs/vla/rlinf_openpi/runs/dagger_d0_v1`
- Output: `/data/kk/Berkeley-Humanoid-Lite/outputs/vla/rlinf_openpi/runs/dagger_d1_v1`
- Output: `/data/kk/Berkeley-Humanoid-Lite/outputs/vla/rlinf_openpi/runs/dagger_d2_v1`
- Output: `/data/kk/Berkeley-Humanoid-Lite/outputs/vla/rlinf_openpi/artifacts/dagger_v1`

**Round constants:**

| Round | beta | Init actor | Train env | Optimizer updates | 训练 seed source |
|---|---:|---|---:|---:|---|
| D0 | 0.50 | `sft_v1/selected_actor` | 8 | 200 | registry `dagger_d0` |
| D1 | 0.25 | D0 selected | 8 | 200 | registry `dagger_d1` |
| D2 | 0.10 | D1 selected | 8 | 200 | registry `dagger_d2` |

每个 DAgger split 固定 256 个新 seed，且与 train/validation/acceptance 以及其他 DAgger round 无交集。`beta` 只控制
expert 是否实际执行；每个 planner-valid visited state 都生成 label。

- [ ] **Step 1: 扩展 split leakage test**

~~~bash
cd /workspace/berkeley
python -m pytest tests/vla/test_dataset_split_leakage.py -q
~~~

断言 D0/D1/D2 seeds 独立，round manifest 中 actor parent checksum 正确。

- [ ] **Step 2: 运行 D0 alignment round**

~~~bash
docker exec -w /opt/RLinf rlinf-berkeley-openpi bash -ic '
python examples/embodiment/train_embodied_agent.py \
  --config-path /opt/RLinf/examples/embodiment/config \
  --config-name isaaclab_berkeley_reach_dagger_openpi_pi05 \
  runner.max_steps=200 \
  runner.save_interval=25 \
  runner.val_check_interval=25 \
  runner.logger.log_path=/workspace/berkeley/outputs/vla/rlinf_openpi/runs/dagger_d0_v1 \
  runner.ckpt_path=/workspace/berkeley/outputs/vla/rlinf_openpi/runs/sft_v1/selected_actor/model_state_dict/full_weights.pt \
  algorithm.dagger.beta=0.50 \
  env.train.total_num_envs=8 \
  env.train.seed_split=dagger_d0 \
  env.eval.seed_split=validation'
~~~

从 step 25–200 只选择满足 0 alignment/safety error 的最高 validation success checkpoint，再用 acceptance 64 seeds
评估。选择命令固定为：

~~~bash
docker exec -w /workspace/berkeley rlinf-berkeley-openpi bash -ic '
python scripts/vla/select_rlinf_checkpoint.py \
  --mode embodied_closed_loop \
  --run outputs/vla/rlinf_openpi/runs/dagger_d0_v1 \
  --steps 25 50 75 100 125 150 175 200 \
  --validation-split validation \
  --metric success_rate \
  --direction max \
  --require-zero-violations \
  --output-actor outputs/vla/rlinf_openpi/runs/dagger_d0_v1/selected_actor \
  --report outputs/vla/rlinf_openpi/reports/dagger_d0_v1_selection.json'
~~~

D0 Gate：label valid rate ≥99%、三动作审计 0 错位、planner invalid ≤1%、0 safety violation；成功率不得比 SFT 低 5 pp
以上。D1/D2 使用同一 selection 命令，仅替换 round directory/report；step 列表和 validation split 不变。

- [ ] **Step 3: 运行 D1 recovery round**

使用相同命令，将 log path 改为 `dagger_d1_v1`、`runner.ckpt_path` 改为 D0 selected actor 的
`model_state_dict/full_weights.pt`、beta=0.25、split=`dagger_d1`。每轮重新初始化 optimizer，避免把不同 round 的 global
step/resume state 混在一起；parent policy checksum 仍完整记录。报告首次 student-expert L1 超过 0.08 后最终 success 的
recovery rate。D1 Gate：validation/acceptance success 不低于 D0，按 `beta-normalized intervention opportunity` 计算的
safety intervention rate 不上升。

- [ ] **Step 4: 运行 D2 deployment-distribution round**

使用相同命令，将 log path 改为 `dagger_d2_v1`、`runner.ckpt_path` 改为 D1 selected actor 的
`model_state_dict/full_weights.pt`、beta=0.10、split=`dagger_d2`。D2 仍训练所有 expert-labeled visited states，不只训练
10% 实际接管帧。

- [ ] **Step 5: 对三个 round 做同一 acceptance 评估**

每个 selected actor 都运行 Task 12 的 64-seed 命令，输出：

~~~text
reports/dagger_d0_v1_acceptance.json
reports/dagger_d1_v1_acceptance.json
reports/dagger_d2_v1_acceptance.json
~~~

统一汇总 success、Wilson CI、left/right、near/mid/far、intervention、safety-triggered、planner invalid、clip、joint
margin、first jump、recovery success 和 p95 inference latency。

- [ ] **Step 6: 发布唯一 DAgger handoff artifact**

选择 validation success 最优且无 safety/alignment violation 的 checkpoint；acceptance 只用于验证阶段门槛，不用于在多个
checkpoint 间择优。复制为：

~~~text
outputs/vla/rlinf_openpi/artifacts/dagger_v1/actor
outputs/vla/rlinf_openpi/artifacts/dagger_v1/norm_stats.json
outputs/vla/rlinf_openpi/artifacts/dagger_v1/contract_manifest.json
outputs/vla/rlinf_openpi/artifacts/dagger_v1/training_manifest.json
outputs/vla/rlinf_openpi/artifacts/dagger_v1/acceptance.json
~~~

Gate D2：相对冻结的 SFT v1 在同一 acceptance seeds 提升 ≥10 percentage points；label valid ≥99%；0
alignment/non-finite/joint-limit/done-after-action/safety violation；checkpoint 可由 Task 12 新进程独立加载。未过门槛时 PPO
禁止启动，保留最优 SFT/DAgger artifact，不用退化 round 继续。

---

## Phase 5：OpenPI PPO

### Task 17: 修正 variable-length chunk reward、bootstrap、GAE 和 PPO action mask

**Files:**

- Modify: `/data/kk/RLinf/rlinf/algorithms/utils.py:67-178`
- Modify: `/data/kk/RLinf/rlinf/algorithms/advantages.py:25-88`
- Modify: `/data/kk/RLinf/rlinf/utils/utils.py:782-825`
- Modify: `/data/kk/RLinf/rlinf/workers/env/env_worker.py:1367-1490`
- Modify: `/data/kk/RLinf/rlinf/workers/actor/fsdp_actor_worker.py:1200-1600`
- Create: `/data/kk/RLinf/tests/unit_tests/test_variable_chunk_gae.py`
- Create: `/data/kk/RLinf/tests/unit_tests/test_ppo_executed_action_semantics.py`

**Math contract:** 对每个 env decision 的有效步数 `k∈[1,5]`：

~~~text
R = Σ(j=0..k-1) gamma^j * reward_j
bootstrap_discount = gamma^k
trace_discount = (gamma * gae_lambda)^k
~~~

true termination 不 bootstrap；time-limit truncation 从真实 terminal observation bootstrap；正常完整 chunk 从 chunk 后
observation bootstrap。done 后 mask 外 reward/action/logprob/value/loss 都不贡献。

- [ ] **Step 1: 写手算 chunk return RED test**

使用 `gamma=0.9`、K=5：env0 在第 2 个 sub-step termination，reward `[1,2,100,100,100]`；env1 完整 reward
`[1,2,3,4,5]`。断言 env0 `R=1+0.9*2`、`k=2`，后三项完全不贡献；env1 使用五项折扣和、discount=`0.9**5`。

- [ ] **Step 2: 写 termination/truncation bootstrap RED test**

相同 terminal value=7：

- success/failure termination 的 bootstrap contribution=0；
- time-limit truncation contribution=`gamma**k * 7`；
- truncation 后的 observation 必须是 terminal observation，不是 auto-reset observation。

- [ ] **Step 3: 写 GAE 与 mask RED test**

用两 decision 的小 tensor 手算 delta 和 advantage，断言 optional per-decision `bootstrap_discounts`、
`trace_discounts` 被使用。valid mask 外放 NaN 前应由入口拒绝，放极大 finite 值则不改变 valid advantage normalization。

- [ ] **Step 4: 写 sampled/executed/clip RED test**

PPO trajectory 同时保存：

~~~text
sampled_model_action, sampled_env_action, executed_action,
old_logprob, action_clip_mask, policy_valid_mask
~~~

未 clip 时 sampled env action 等于 executed action，old/new ratio 在 update 前为 1±1e-4。发生 limiter clip 时该 decision 的
`policy_valid_mask=false`，仍保留 reward 用于 episode metrics，但不能把与 executed action 不匹配的 old logprob 用于 policy
loss。formal rollout clip decision rate 必须 <1%，否则停止而不是依赖大量 mask。

- [ ] **Step 5: 运行 RED**

~~~bash
cd /opt/RLinf
python -m pytest \
  tests/unit_tests/test_variable_chunk_gae.py \
  tests/unit_tests/test_ppo_executed_action_semantics.py -q
~~~

Expected: 当前 chunk reward 直接 `.sum()`，GAE 使用固定 gamma，且没有完整 executed/clip policy mask。

- [ ] **Step 6: 实现显式 chunk aggregation result**

新增纯函数返回 `chunk_rewards`、`bootstrap_discounts`、`trace_discounts`、`chunk_valid_mask`、
`bootstrap_mask`。`preprocess_embodied_advantages_inputs` 只有在 `reward_type=chunk_level` 且收到
`valid_step_mask` 时使用新语义；缺失 mask 的旧任务保持原行为并产生一次 warning。

- [ ] **Step 7: 扩展 GAE optional discounts**

`compute_gae_advantages_and_returns` 接受 optional tensor discounts；未传时保持当前 scalar gamma 兼容。Berkeley PPO config
设置 `require_variable_chunk_discounts=true`，缺失时 fail fast。advantages 只在 `policy_valid_mask` 上标准化。

- [ ] **Step 8: 传播 terminal observation 与 action identity**

Env worker 在 auto reset 前保存 terminal observation，并区分 termination/truncation。actor rollout 保存产生 old logprob 的同一
flow noise/latent identity、sampled action 和 output transform 结果；clip mask 在 env 返回 executed action 后计算。

- [ ] **Step 9: 运行 GREEN 和现有 GAE/PPO 回归**

~~~bash
python -m pytest \
  tests/unit_tests/test_variable_chunk_gae.py \
  tests/unit_tests/test_ppo_executed_action_semantics.py \
  tests/unit_tests/test_overlap_env_bootstrap.py -q
python -m pytest tests/unit_tests -k 'advantage or ppo' -q
python -m compileall -q rlinf
~~~

- [ ] **Step 10: 非 Git 检查点**

保存 hand-calculation tensor、actual output 和容差到
`outputs/vla/rlinf_openpi/reports/ppo_math_contract_v1.json`。Gate R0：所有人工可计算 case 精确通过，才创建 PPO config。

### Task 18: 新增 Berkeley π0.5 PPO config、reward test 和两 update correctness smoke

**Files:**

- Create: `/data/kk/RLinf/examples/embodiment/config/isaaclab_berkeley_reach_ppo_openpi_pi05.yaml`
- Modify: `/data/kk/RLinf/rlinf/workers/actor/fsdp_actor_worker.py:1120-1140`
- Create: `/data/kk/RLinf/tests/unit_tests/test_berkeley_ppo_config.py`
- Create: `/data/kk/RLinf/tests/unit_tests/test_policy_init_checkpoint.py`
- Create: `/data/kk/RLinf/tests/e2e_tests/embodied/test_berkeley_ppo_two_updates.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/tests/vla/test_reach_reward_contract.py`

**Fixed PPO initial values:**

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
  model:
    action_dim: 10
    num_action_chunks: 5
    num_steps: 5
    add_value_head: true
  optim:
    lr: 5.0e-6
    value_lr: 1.0e-4
    clip_grad: 1.0
~~~

- [ ] **Step 1: 写 config composition RED test**

断言 OpenPI model action horizon=10、RLInf execution horizon=5、flow denoise steps=5，不能把三个“step/chunk”字段混为一谈。
另断言 one image、10D、strict success、variable discount required、actor/rollout base model 均为
`/data/kk/models/pi05_base`、`runner.policy_init_ckpt` 等于
`artifacts/dagger_v1/actor/model_state_dict/full_weights.pt`、`group_size=1`、`loss_type=actor_critic`。
`env.train.seed_split` 使用 PPO train namespace，`env.eval.seed_split=ppo_validation`，两者都不是 acceptance。

- [ ] **Step 2: 写 reward 语义 test**

对 Berkeley 当前 reward term 做方向性断言：向目标移动 progress >0，远离 <0，未到 4 cm 时 success=0，到达但未 hold
3 control steps 不 terminate，joint margin 变小时 penalty 增大。测试读取 env config 的实际权重，不复制另一套常量。

- [ ] **Step 3: 实现 policy-only checkpoint 初始化器**

新增 `runner.policy_init_ckpt`，复用 RLInf consolidated `full_weights.pt` resolver。加载报告必须满足：所有 DAgger policy key
存在且 shape/dtype 兼容；只允许新建 value-head prefix 的 missing keys；任何其他 missing/unexpected key 都抛错。value head 用固定
seed 初始化并报告参数 checksum。现有 `runner.ckpt_path` strict 全模型语义保持不变。

- [ ] **Step 4: 实现最小差分 PPO config**

继承 `env/isaaclab_berkeley_reach`、`model/pi0_5`、FSDP 和 weight syncer。首轮不改变 Reach reward、target distribution、
action limiter、camera 或 10 s episode。actor 由 base model 构造后用 policy-only loader 载入 frozen DAgger；rollout 由 base
model 构造并在首次交互前由 actor weight sync 覆盖。value head 新建，载入后的 policy weights checksum 必须与 DAgger 一致。

- [ ] **Step 5: 运行 unit GREEN 和 resolved config 审计**

~~~bash
cd /opt/RLinf
python -m pytest \
  tests/unit_tests/test_berkeley_ppo_config.py \
  tests/unit_tests/test_policy_init_checkpoint.py -q
python examples/embodiment/train_embodied_agent.py \
  --config-path /opt/RLinf/examples/embodiment/config \
  --config-name isaaclab_berkeley_reach_ppo_openpi_pi05 \
  --cfg job >/tmp/berkeley_reach_ppo_resolved.yaml

cd /workspace/berkeley
python -m pytest tests/vla/test_reach_reward_contract.py -q
~~~

- [ ] **Step 6: 运行 1 env rollout-only smoke**

配置 `total_num_envs=1`、不 optimizer step，执行至少一个完整或 terminal episode。断言 observation/action/value/logprob、reward
term、valid mask、terminal observation 全 finite；planner/teacher 完全禁用。

- [ ] **Step 7: 运行 4 env、2 PPO update smoke**

~~~bash
docker exec -w /opt/RLinf rlinf-berkeley-openpi bash -ic '
python examples/embodiment/train_embodied_agent.py \
  --config-path /opt/RLinf/examples/embodiment/config \
  --config-name isaaclab_berkeley_reach_ppo_openpi_pi05 \
  runner.max_steps=2 \
  runner.save_interval=1 \
  runner.val_check_interval=-1 \
  runner.logger.log_path=/workspace/berkeley/outputs/vla/rlinf_openpi/runs/ppo_smoke_v1 \
  env.train.total_num_envs=4 \
  env.train.rollout_epoch=1 \
  actor.global_batch_size=4 \
  actor.micro_batch_size=1'
~~~

- [ ] **Step 8: 检查 smoke 数值不变量**

e2e checker 必须断言：

1. update 前 ratio mean 在 `[0.9999,1.0001]`；
2. old/new logprob、value、advantage、return、policy/value loss、KL、entropy finite；
3. optimizer step 后至少一个 policy 参数和 value 参数变化；
4. valid mask 外 loss contribution=0；
5. success/failure 不 bootstrap，truncation 使用 terminal value；
6. action clip decision rate <1%；
7. `global_step_1` 恢复后对固定 batch 的 actor/value 输出在 bf16 合理容差内一致；
8. step 2 checkpoint 可由独立 actor-only loader 加载。

~~~bash
docker exec -w /opt/RLinf rlinf-berkeley-openpi bash -ic '
python -m pytest tests/e2e_tests/embodied/test_berkeley_ppo_two_updates.py -q'
~~~

Gate R1：八项全过，0 safety/terminal action error。2-update smoke 只证明数学和工程链路，不能宣称 PPO 有学习效果。

### Task 19: 测量 8/16/32 env 容量并生成 formal PPO capacity config

**Files:**

- Create: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/profile_rlinf_ppo_capacity.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/tests/vla/test_ppo_capacity_selection.py`
- Output: `outputs/vla/rlinf_openpi/reports/ppo_capacity_v1.json`
- Output: `outputs/vla/rlinf_openpi/configs/ppo_formal_v1.yaml`

- [ ] **Step 1: 写确定性选择规则 test**

输入 8/16/32 env 的 synthetic profile，选择满足以下全部条件的最大 env 数：每张 GPU peak allocated ≤总显存 85%、连续
20 rollout 无 OOM/non-finite、p95 step latency 没有比前一档恶化超过 2.5 倍。若 8 env 也不满足，返回 blocker，不回退到
未经测量的 4 env formal run。

- [ ] **Step 2: 实现 profile collector**

每档从同一 DAgger actor、相同 seeds 运行 20 rollout decisions，不做 optimizer update；记录四张 GPU 的 allocated/reserved、
Isaac camera memory、model inference p50/p95、env step p50/p95、samples/s、clip/non-finite 和 GPU placement。

- [ ] **Step 3: 顺序运行三档 profile**

~~~bash
docker exec -w /workspace/berkeley rlinf-berkeley-openpi bash -ic '
python scripts/vla/profile_rlinf_ppo_capacity.py \
  --rlinf-root /opt/RLinf \
  --config isaaclab_berkeley_reach_ppo_openpi_pi05 \
  --actor outputs/vla/rlinf_openpi/artifacts/dagger_v1/actor \
  --env-counts 8 16 32 \
  --rollout-decisions 20 \
  --gpu-ids 0 1 2 3 \
  --min-free-memory-fraction 0.15 \
  --output outputs/vla/rlinf_openpi/reports/ppo_capacity_v1.json \
  --resolved-config outputs/vla/rlinf_openpi/configs/ppo_formal_v1.yaml'
~~~

- [ ] **Step 4: 人工审计 placement 后冻结 config**

检查 actor/env/rollout 的 GPU placement 没有把 Isaac render 和 FSDP shard 全压在同一张卡；工具先完整 compose
`isaaclab_berkeley_reach_ppo_openpi_pi05`，再用 OmegaConf resolve 后写出 self-contained formal YAML，其中包含具体
`total_num_envs`、micro/global batch、placement 和测量 report checksum。后续 formal run 以该目录和 config name 直接加载，
不能靠一个未被代码读取的路径字段，也不能在命令行偷偷改 env 数。

Gate R2：至少 8 env 满足 15% 显存余量和稳定性；否则先优化相机/placement/offload，不启动 formal PPO。

### Task 20: 运行两个独立 seed 的 formal PPO，并冻结唯一 actor artifact

**Files:**

- Reuse: `/data/kk/Berkeley-Humanoid-Lite/outputs/vla/rlinf_openpi/configs/ppo_formal_v1.yaml`
- Reuse: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/select_rlinf_checkpoint.py`
- Reuse: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/eval_rlinf_openpi.py`
- Output: `/data/kk/Berkeley-Humanoid-Lite/outputs/vla/rlinf_openpi/runs/ppo_seed0_v1`
- Output: `/data/kk/Berkeley-Humanoid-Lite/outputs/vla/rlinf_openpi/runs/ppo_seed1_v1`
- Output: `/data/kk/Berkeley-Humanoid-Lite/outputs/vla/rlinf_openpi/artifacts/ppo_v1`

**Formal constants:**

- 两个训练 seed：0、1；
- 每个最多 1000 PPO updates；
- 每 25 updates 在固定 `ppo_validation` 64 seeds 上评估；
- 每 100 updates 保存 checkpoint；
- acceptance seeds 不参与 checkpoint 选择；
- normalization stats 固定为 `train_v1`，不随 PPO 更新。

- [ ] **Step 1: 确认 PPO validation split 无泄漏**

`ppo_train` 和 `ppo_validation` 必须彼此无交集，也与 train/validation/acceptance/DAgger 全部 seed 无交集。PPO online
rollout 只使用 `ppo_train`；`ppo_validation` 只用于 early stopping 和 checkpoint selection，不写入 rollout replay 或
normalization stats。

- [ ] **Step 2: 启动 seed 0 formal run**

~~~bash
docker exec -w /opt/RLinf rlinf-berkeley-openpi bash -ic '
python examples/embodiment/train_embodied_agent.py \
  --config-path /workspace/berkeley/outputs/vla/rlinf_openpi/configs \
  --config-name ppo_formal_v1 \
  runner.max_steps=1000 \
  runner.save_interval=100 \
  runner.val_check_interval=25 \
  runner.logger.log_path=/workspace/berkeley/outputs/vla/rlinf_openpi/runs/ppo_seed0_v1 \
  actor.seed=0 env.train.seed=0'
~~~

- [ ] **Step 3: 启动 seed 1 formal run**

使用相同命令，将 log path 改为 `ppo_seed1_v1`，并设置 `actor.seed=1 env.train.seed=1`。两次运行可在资源允许时并行，但必须
各自独占配置声明的 GPU；4×4090 无法同时满足余量时顺序执行。

- [ ] **Step 4: 应用预注册停止规则**

任一条件立即停止对应 run 并标为 failed：

- 任一 safety/joint-limit/non-finite/terminal-after-action violation；
- action clip decision rate ≥1%；
- KL >0.20 或 clip fraction >0.50 连续 3 个 evaluation window；
- success 相对输入 DAgger baseline 下降 ≥10 pp 且连续 3 个 window 未恢复；
- value loss/entropy/gradient norm non-finite；
- contract/stats checksum 改变。

- [ ] **Step 5: 只按 `ppo_validation` 选择每个 seed 的 checkpoint**

选择顺序：0 violation → validation success 最高 → recovery success 最高 → KL 较低 → update 较早。为每个 seed 生成
`selected_actor` 目录和 selection manifest；不使用 TensorBoard 最后一个点或 `latest` 文件。两个 run 分别执行：

~~~bash
docker exec -w /workspace/berkeley rlinf-berkeley-openpi bash -ic '
python scripts/vla/select_rlinf_checkpoint.py \
  --mode embodied_closed_loop \
  --run outputs/vla/rlinf_openpi/runs/ppo_seed0_v1 \
  --steps 100 200 300 400 500 600 700 800 900 1000 \
  --validation-split ppo_validation \
  --metric success_rate \
  --direction max \
  --secondary-metric recovery_success_rate \
  --require-zero-violations \
  --output-actor outputs/vla/rlinf_openpi/runs/ppo_seed0_v1/selected_actor \
  --report outputs/vla/rlinf_openpi/reports/ppo_seed0_v1_selection.json'
~~~

seed 1 使用完全相同参数，只将目录/report 中的 `seed0` 改为 `seed1`。如果 early stop 早于某个 listed step，selector 只允许忽略
manifest 明确标为 `not_reached` 的 step；其他缺失 checkpoint 是错误。

- [ ] **Step 6: 对两个 selected actor 做 64-seed acceptance**

分别用 Task 12 actor-only runner，输出 `ppo_seed0_v1_acceptance.json` 和 `ppo_seed1_v1_acceptance.json`。报告与 frozen DAgger
baseline 的 paired per-seed delta、Wilson CI、left/right、near/mid/far、p95 latency、clip/joint margin 和 failure reason。

- [ ] **Step 7: 冻结 PPO handoff artifact**

只有两个 seed 都显示同方向提升时，选择 validation success 更高的一个复制为：

~~~text
outputs/vla/rlinf_openpi/artifacts/ppo_v1/actor
outputs/vla/rlinf_openpi/artifacts/ppo_v1/norm_stats.json
outputs/vla/rlinf_openpi/artifacts/ppo_v1/openpi_config.json
outputs/vla/rlinf_openpi/artifacts/ppo_v1/contract_manifest.json
outputs/vla/rlinf_openpi/artifacts/ppo_v1/reward_manifest.json
outputs/vla/rlinf_openpi/artifacts/ppo_v1/training_manifest.json
outputs/vla/rlinf_openpi/artifacts/ppo_v1/acceptance.json
~~~

Gate R3：相对 frozen DAgger 在同一 acceptance seeds 提升 ≥10 pp，最终 success ≥80%，0 safety violation，各 bucket
没有低于 DAgger 10 pp 以上的塌缩，两 seed 趋势一致。只跑一个 seed 时报告只能标 `provisional`，不能完成全链路验收。

---

## Phase 6：actor-only 仿真部署和全链路验收

### Task 21: 打包自描述 PPO actor，并做离线冷启动一致性验证

**Files:**

- Create: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/package_rlinf_openpi_actor.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/tests/vla/test_rlinf_openpi_actor_artifact.py`
- Modify: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/eval_rlinf_openpi.py`
- Output: `outputs/vla/rlinf_openpi/deployment/ppo_v1`

**Deployment directory:**

~~~text
ppo_v1/
├── actor/
├── norm_stats.json
├── openpi_config.json
├── contract_manifest.json
├── environment_manifest.json
├── source_manifest.json
├── SHA256SUMS
└── README.md
~~~

这里保留 RLInf 原生 actor directory，不先做不透明的单文件 checkpoint conversion。inference loader 只构造 policy 所需模块，
忽略 value-head inference 输出，但加载 policy key 时必须 strict；缺失/多余 policy key 都失败。

- [ ] **Step 1: 写 artifact completeness/tamper RED test**

分别删除 stats、改变 contract joint order、破坏一个 weight byte、改变 action horizon，要求 loader 在创建 Isaac 前 fail fast，并
给出具体文件/checksum/key。`SHA256SUMS` 覆盖目录内除自身外所有文件。

- [ ] **Step 2: 实现幂等 packager**

输入固定为 `outputs/vla/rlinf_openpi/artifacts/ppo_v1`，输出目录若存在且内容不同则拒绝覆盖；相同 manifest 可返回 success。
`source_manifest` 记录 PPO/Dagger/SFT parent、selected global step、两个训练 seed acceptance、runtime versions 和 capacity report。

~~~bash
docker exec -w /workspace/berkeley rlinf-berkeley-openpi bash -ic '
python scripts/vla/package_rlinf_openpi_actor.py \
  --source outputs/vla/rlinf_openpi/artifacts/ppo_v1 \
  --output outputs/vla/rlinf_openpi/deployment/ppo_v1 \
  --runtime-report outputs/vla/runtime/rlinf_openpi_runtime_v1.json \
  --capacity-report outputs/vla/rlinf_openpi/reports/ppo_capacity_v1.json'
~~~

- [ ] **Step 3: 运行 unit GREEN**

~~~bash
cd /workspace/berkeley
python -m pytest tests/vla/test_rlinf_openpi_actor_artifact.py -q
python -m compileall -q scripts/vla source/berkeley_humanoid_lite
~~~

- [ ] **Step 4: 禁网冷进程加载**

~~~bash
docker exec \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -w /workspace/berkeley \
  rlinf-berkeley-openpi bash -ic '
python scripts/vla/eval_rlinf_openpi.py \
  --task Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0 \
  --actor-dir outputs/vla/rlinf_openpi/deployment/ppo_v1/actor \
  --artifact-root outputs/vla/rlinf_openpi/deployment/ppo_v1 \
  --openpi-config pi05_berkeley_reach \
  --seed-registry configs/vla/reach_seed_registry_v1.json \
  --split acceptance \
  --num-episodes 64 \
  --num-envs 1 \
  --denoise-steps 5 \
  --action-horizon 10 \
  --execute-steps 5 \
  --save-video-buckets \
  --output outputs/vla/rlinf_openpi/reports/deployment_ppo_v1_acceptance.json'
~~~

- [ ] **Step 5: 与训练后 actor-only 评估逐 seed 比对**

固定 inference noise seed 后，deployment 和 Task 20 selected actor 的 per-seed success/termination 必须完全相同，first-5 action
chunk `atol≤1e-5`，final distance `atol≤1e-5 m`。保存每 episode JSONL；left/right × near/mid/far 每 bucket 至少一个视频，
并额外保存全部失败 episode 视频。

Gate P7：离线 cold load 成功、无网络下载、success ≥80%、相对 DAgger ≥10 pp、0 safety/contract error、部署前后数值一致。

### Task 22: 生成最终全链路证据报告和可重复命令索引

**Files:**

- Create: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/summarize_rlinf_openpi_pipeline.py`
- Create: `/data/kk/Berkeley-Humanoid-Lite/tests/vla/test_rlinf_openpi_pipeline_report.py`
- Output: `outputs/vla/rlinf_openpi/reports/end_to_end_v1.json`
- Output: `outputs/vla/rlinf_openpi/reports/end_to_end_v1.md`

- [ ] **Step 1: 写 missing/stale evidence RED test**

report builder 必须验证所有 parent checksum 和 seed split。缺任一 gate report、artifact 被改、acceptance seed 不一致、stats 来自非
train split、PPO 不是 DAgger 子代时，以非零状态退出；不能生成带绿色结论的不完整报告。

- [ ] **Step 2: 实现纯汇总器**

汇总器只读已有 JSON/manifest，不重跑或修改训练。按固定顺序列出：runtime、contract、planner、data schema、SFT、DAgger、
PPO、deployment。每段包含 command、input/output checksum、gate threshold、actual、pass/fail、known limitations。

- [ ] **Step 3: 运行 report tests 和生成报告**

~~~bash
cd /workspace/berkeley
python -m pytest tests/vla/test_rlinf_openpi_pipeline_report.py -q
python scripts/vla/summarize_rlinf_openpi_pipeline.py \
  --root outputs/vla/rlinf_openpi \
  --json-output outputs/vla/rlinf_openpi/reports/end_to_end_v1.json \
  --markdown-output outputs/vla/rlinf_openpi/reports/end_to_end_v1.md
python -m json.tool outputs/vla/rlinf_openpi/reports/end_to_end_v1.json >/dev/null
~~~

- [ ] **Step 4: 最终交叉检查**

~~~bash
rg -n '"status": "fail"|missing|non-finite|safety_violation' \
  outputs/vla/rlinf_openpi/reports/end_to_end_v1.json \
  outputs/vla/rlinf_openpi/reports/end_to_end_v1.md
sha256sum outputs/vla/rlinf_openpi/reports/end_to_end_v1.json
sha256sum outputs/vla/rlinf_openpi/deployment/ppo_v1/SHA256SUMS
~~~

`rg` 无命中时退出码为 1 是预期；脚本需单独检查 report 的 `overall_status == "pass"`，不能把 `rg` 的退出码当 gate。

- [ ] **Step 5: 明确完成定义**

只有 `end_to_end_v1.json` 为 pass 且 Task 21 cold deployment 通过，才可报告“RLInf data collection → SFT → DAgger → PPO →
deployment 全链路完成”。不新增 monolithic pipeline orchestrator；在各阶段被真实运行并稳定前，单脚本自动串联会隐藏失败上下文，
收益小于风险。

---

## Phase 7：后续推荐路线——LingBot-VLA-v2

本 Phase 只在 OpenPI P7 通过后执行。它复用同一环境、seed、LeRobot data、planner teacher、success/done mask、acceptance 和
deployment gate；不回用 RLInf 当前 RoboTwin 定制的旧 `lingbotvla` adapter。

### Task 23: 新建 RLInf `lingbotvla_v2` adapter，并完成同数据 SFT 对照

**Files:**

- Create: `/data/kk/RLinf/rlinf/models/embodiment/lingbotvla_v2/__init__.py`
- Create: `/data/kk/RLinf/rlinf/models/embodiment/lingbotvla_v2/action_model.py`
- Create: `/data/kk/RLinf/rlinf/models/embodiment/lingbotvla_v2/sft_builder.py`
- Create: `/data/kk/RLinf/examples/sft/config/model/lingbotvla_v2.yaml`
- Create: `/data/kk/RLinf/examples/sft/config/berkeley_reach_sft_lingbotvla_v2.yaml`
- Create: `/data/kk/RLinf/tests/unit_tests/test_lingbotvla_v2_berkeley_adapter.py`
- Modify: `/data/kk/Berkeley-Humanoid-Lite/configs/vla/robot_configs/berkeley_humanoid_lite.yaml`
- Reuse: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/check_feature_transform.py`
- Reuse: `/data/kk/Berkeley-Humanoid-Lite/scripts/vla/eval_lingbot_v2.py`

**Frozen model/data:**

- model: `/data/kk/models/lingbot-vla-v2-6b`；
- native source: `/data/kk/lingbot-vla-v2`；
- train/validation: OpenPI Task 13 的 `train_v1`/`validation_v1`；
- model state/action width: 55；active Berkeley joints: 10；
- model horizon: 50；execution horizon: 5；control: 20 Hz。

- [ ] **Step 1: 写 55D golden-vector RED test**

将 10 个不对称 absolute joint targets 映到版本化 fixed slots，其余 45 维为 0，`joint_mask` 只标 active slots。native
`FeatureTransform(subtract_state=true)` 后为 internal relative action，`unapply` 必须恢复原始 10D absolute target，
`atol≤1e-6`。同时组合 `joint_mask & ~action_is_pad` 验证 loss mask。

- [ ] **Step 2: 新增 v2 adapter，不修改旧 v1 adapter 语义**

adapter 直接调用 native Qwen3-VL + FlowMatchingV2 和 native FeatureTransform；单胸部图像进入唯一 valid slot，其他 image mask
false。禁止 14D/75D reorder、三相机复制和 RoboTwin stats hard-code。

- [ ] **Step 3: 实现 LeRobot SFT batch 和 masked loss**

canonical state/action 保持 10D；padding 到 55D 只发生在 model transform 内。target 使用 executed planner demonstrations，
action time pad 和 joint pad 都不进入 loss。先复用现有 `tests/vla/test_lingbot_action_loss.py`，再运行 RLInf adapter test。

- [ ] **Step 4: 运行 32-episode overfit**

使用 `schema_smoke_v1`、固定 batch、500 optimizer steps、seed 0。Gate L0：loss 下降 ≥90%、raw first-action MAE ≤0.02 rad、
10D→55D→10D round-trip 通过、0 non-finite。未过时只查 transform/mask，不扩数据。

- [ ] **Step 5: 用 256 train 做正式 SFT**

从 `/data/kk/models/lingbot-vla-v2-6b` 启动，复用现有 4×4090 memory gate；validation 选 checkpoint，acceptance 只验收。
输出到 `outputs/vla/rlinf_lingbot_v2/runs/sft_v1`，并用 `eval_lingbot_v2.py` 在同一 64 seeds 评估。

Gate L1：success ≥50%、0 safety/contract error、left/right 和 near/mid/far 非退化。另出 OpenPI SFT vs LingBot-v2 SFT
对照表：success、Wilson CI、first-action MAE、GPU-hours、peak memory、inference p95、clip rate；不能只比 training loss。

### Task 24: 复用 env-side teacher 做 LingBot-v2 DAgger

**Files:**

- Modify: `/data/kk/RLinf/rlinf/models/embodiment/lingbotvla_v2/action_model.py`
- Create: `/data/kk/RLinf/examples/embodiment/config/isaaclab_berkeley_reach_dagger_lingbotvla_v2.yaml`
- Create: `/data/kk/RLinf/tests/unit_tests/test_lingbotvla_v2_dagger_batch.py`

- [ ] **Step 1: 复用三动作和 label mask contract**

`prepare_dagger_sft_batch` 只以 `expert_label_action` 为 target，保留 student requested/executed/intervention；10D expert label 经
native FeatureTransform 映为 55D，joint/time/terminal 三 mask 同时应用。

- [ ] **Step 2: 运行 D0/D1/D2**

复用 OpenPI 的 beta=0.50/0.25/0.10 和独立 DAgger seeds，LingBot model horizon 保持 50、execution horizon=5。每轮只按
validation 选 checkpoint，用同一 acceptance 做阶段比较。

- [ ] **Step 3: DAgger gate**

Gate L2：相对 LingBot SFT ≥10 pp、expert label valid ≥99%、intervention opportunity-normalized rate 下降、0
alignment/non-finite/safety error、actor-only clean process 可加载。未过时不启动 GRPO。

### Task 25: 为 LingBot-v2 增加可验证的 stochastic-flow GRPO 接口

**Files:**

- Modify: `/data/kk/lingbot-vla-v2/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py:921-1005`
- Create: `/data/kk/RLinf/rlinf/models/embodiment/lingbotvla_v2/rl_sampler.py`
- Create: `/data/kk/RLinf/examples/embodiment/config/isaaclab_berkeley_reach_grpo_lingbotvla_v2.yaml`
- Create: `/data/kk/RLinf/tests/unit_tests/test_lingbotvla_v2_rl_sampler.py`
- Create: `/data/kk/RLinf/tests/e2e_tests/embodied/test_berkeley_lingbot_grpo_smoke.py`

**RL-only stochastic transition:**

~~~text
x_(i+1) = x_i + delta_t * v_theta(x_i, t_i, observation)
          + sigma_i * sqrt(abs(delta_t)) * epsilon_i
~~~

`sigma_i` 使用版本化、全程非零的 schedule；每个 transition 的 Gaussian log-density 相加形成 augmented path logprob。SFT 和
普通 deployment 默认的 deterministic `sample_actions` 不改变；GRPO rollout/deployment 必须显式选择相同 stochastic sampler
version。

- [ ] **Step 1: 写 sampler identity RED tests**

固定 `noise_seed/noise_tensor/epsilon_trace` 时 action 和 path logprob 可复现；old/new weights 相同的 ratio=1±1e-4；微扰 policy
weights 后 ratio 有限且改变；joint/time/terminal mask 外不贡献 logprob。trace 必须写入 trajectory，不能只保存 seed 后依赖全局
RNG 重放。

- [ ] **Step 2: 写同初态 group diversity test**

group_size=4，四个 rollout 使用同一 reset seed/target、四个明确不同的 noise trace。先断言 sampled 10D chunks 不全相同，再在
4-env real Isaac smoke 中要求至少一批 group reward variance >0；若所有 group 行为/奖励相同，GRPO 不启动。

- [ ] **Step 3: 实现 RLInf v2 sampler 和 trajectory fields**

保存 sampler version、initial noise、每步 epsilon、denoise state 或可重算的充分 trace、old path logprob、sampled 55D、extracted
10D 和 masks。new logprob 必须用同一 trace 重算，不能对最终 action 另拟一个独立 Gaussian。

- [ ] **Step 4: 4-env、2-update GRPO smoke**

检查 same-seed group、reward variance、group-relative advantage 均值≈0、ratio/KL/gradient finite、optimizer 后权重变化、resume
一致、valid-step mask 和 actor-only load。任一 logprob numerical identity 失败都禁止 formal GRPO。

- [ ] **Step 5: formal GRPO 和部署门槛**

先按 Task 19 的 8/16/32 env profile 重新量测 LingBot 显存，不能复用 OpenPI capacity。formal 使用两个训练 seed；相对 LingBot
DAgger ≥10 pp、最终 ≥80%、0 safety、bucket 不塌缩，才发布 `outputs/vla/rlinf_lingbot_v2/deployment/grpo_v1`。若只证明
SFT/DAgger，应如实记录，不能把未验证的 stochastic surrogate 称为完成 GRPO。

### 后续数据来源启用顺序

| 来源 | 对 LingBot-v2 的可用方式 | 启用时机 | 必须先解决的问题 |
|---|---|---|---|
| 运动规划器 | 直接产生 10D action label；用于 SFT/DAgger | 本计划已优先采用 | planner ≥95%、实际执行动作对齐 |
| 仿真 | 产生视觉/状态分布、扰动、DAgger/PPO interaction | 本计划已优先采用 | sim task、相机和部署 contract 一致 |
| 人类操作视频 | 先做语言/视觉目标表示，或经 3D pose + retarget + inverse-dynamics 生成候选轨迹 | OpenPI P7 后单独 pilot | 普通视频没有 Berkeley 10D action，不能直接当 SFT label |
| 遥操 | 真实 10D executed action 和真实视觉分布 | 仿真全链路稳定后 | 硬件安全、时钟同步、标定、急停、operator metadata |

首个可执行模型仍是 OpenPI/π0.5；首个 LingBot-v2 对照使用同一 planner+simulation 数据。人类视频若做 pilot，先选 20 条短
Reach 视频，要求目标/手部 3D track、retarget residual、碰撞和 20 Hz action replay 全部通过，再决定是否扩充；没有动作可验证
链时，只用于 representation/prompt co-training，不并入 canonical action loss。真实遥操不在本计划授权范围内。

---

## 8. 全局执行顺序、审查点和故障回退

### 8.1 推荐执行批次

| Batch | Tasks | 预计产生的可信结论 | 必须暂停人工审查 |
|---|---|---|---|
| A | 1–4 | contract、reachable seeds、planner、runtime 可用 | π0.5 权重和 runtime 版本 |
| B | 5–10 | RLInf success/done/data/OpenPI transform 正确 | 32 条 schema 与 action pulse |
| C | 11–13 | SFT 可学并达到闭环 50% | SFT failure buckets |
| D | 14–16 | DAgger 标签/执行对齐并提升 ≥10 pp | 三动作 sample 和 D0–D2 趋势 |
| E | 17–20 | PPO 数学正确并提升到 ≥80% | two-update tensor、capacity、两 seed |
| F | 21–22 | actor-only cold deployment 和完整证据 | 离线 checksum、视频、per-seed pair |
| G | 23–25 | 可选 LingBot-v2 对照与 GRPO | 每个 L gate 单独批准 |

每个 Batch 完成后停止自动推进，阅读 report、随机抽查至少 3 个 episode 的图像/动作/终止对齐，再明确进入下一 Batch。执行时使用
`superpowers:executing-plans`；只有用户明确要求 subagents 时才切换为 subagent-driven 执行。

### 8.2 失败归因顺序

~~~text
planner <95%
  -> reachable seed / IK / action limiter
dataset schema or pulse fail
  -> infos / CollectEpisode / writer / fps
32 overfit fail
  -> OpenPI transform / normalization / pad mask / target action
SFT open-loop pass but closed-loop <50%
  -> observation visibility / horizon / covariate shift / bucket coverage
DAgger no +10 pp
  -> obs-label alignment / expert valid coverage / recovery sampling
PPO smoke fail
  -> sampled-executed identity / chunk discount / bootstrap / logprob-value
PPO smoke pass but formal regresses
  -> KL / clip / value fit / rollout scale; restore frozen DAgger
deployment differs
  -> artifact/config/stats/contract or stale action cache
~~~

不得跨层“调学习率碰碰运气”。先修最早失败 gate，再重跑所有受其影响的后续 artifact。

### 8.3 三轮强制反思

- [ ] **反思 A：数据真实性**

在 Task 10 后核对：saved action 是否真是 actuator 收到的 target；frame 是否严格对应 `obs_t/action_t/obs_(t+1)`；planner 失败
是否被保留并解释；train/validation/acceptance 是否没有 seed/target cell 泄漏。任何“不确定”都视为未通过。

- [ ] **反思 B：训练目标与在线数学**

在 Task 18 后核对：SFT 学 executed demonstration，DAgger 学同状态 expert label，PPO 学由同一 sampled latent/logprob 导致的
on-policy return；pad、terminal、expert-label 和 policy-valid 四种 mask 没有混用；variable chunk 的 reward/discount/bootstrap 已手算。

- [ ] **反思 C：部署是否真的独立**

在 Task 22 后从空 Python 进程、禁网、无 planner、无 optimizer/runner 状态加载 packaged actor；对相同 seeds 比较动作和终止。
若依赖训练目录之外的隐式 latest 文件、cache 或全局 RNG，部署 gate 失败。

---

## 9. 完成前验证矩阵

| 变更区域 | 最低验证 | 真实系统验证 | 通过证据 |
|---|---|---|---|
| contract/seed | unittest + JSON parser + checksum | Isaac/URDF qualification | contract/registry reports |
| planner | DLS unit/golden tests | 100-seed single-env rollout | ≥95% planner report |
| RLInf env | success/done/mask unit | 1/4-env Isaac smoke | env smoke JSON |
| LeRobot | writer-reader round-trip | 32 episode + pulse | schema report |
| OpenPI transform | golden-vector + masked loss | base model batch forward | transform report |
| SFT | config/loader tests | 32 overfit + 256/64 train/eval | SFT selection/acceptance |
| DAgger | three-action/mask tests | D0/D1/D2 | alignment + acceptance |
| PPO | hand GAE/logprob/value tests | 4-env 2 updates + formal two seeds | math/capacity/acceptance |
| deployment | tamper/cold-load tests | 64 acceptance + videos | deployment report |
| LingBot optional | 55D round-trip/logprob tests | L0–L2/GRPO smoke | separate comparison report |

### 文档作者自检

- [x] 每个设计要求都有对应 Task、命令、artifact 和停止门。
- [x] 所有新接口的 action/state/image/horizon shape 一致。
- [x] train、validation、acceptance、DAgger、PPO validation split 命名一致且不重叠。
- [x] 没有以 reward 正值代替 success，没有以 executed action 代替 DAgger expert label。
- [x] 没有让 done 后 sub-step、action padding 或无效 expert label 进入 loss。
- [x] OpenPI 和 LingBot 的 model horizon 没有混用。
- [x] 没有 Git、真实机器人或随机 policy 替代正式 checkpoint 的步骤；新 value head 的固定初始化已显式审计。
- [x] 文档中不存在未完成标记、示例占位路径或隐式 latest checkpoint。

---

## 10. 执行入口

实施时从 Task 1 开始，按 checkbox 顺序运行。推荐在当前任务中调用 `superpowers:executing-plans`，每个 Batch 结束提交测试输出、
report 路径和 gate 结论给用户审查后继续。若用户以后明确要求并行子代理，再按文件无冲突边界拆分；本计划本身不假定 Git、分支、
worktree 或 commit 存在。
