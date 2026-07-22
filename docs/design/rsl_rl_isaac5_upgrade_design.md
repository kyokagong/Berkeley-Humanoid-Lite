# Berkeley-Humanoid-Lite 升级到 Isaac Sim 5（容器开发版栈）基础设计

> 状态：设计草案（待评审）
> 范围：仅 RL 训练链路（`scripts/rsl_rl/train.py`、`play.py` 及其 agent / env 配置）
> 运行环境：Docker 容器 `isaac-lab-template`（基于 `isaac-lab-base` 镜像）

---

## 1. 背景与目标

### 1.1 目标
让 Berkeley-Humanoid-Lite 的 RL 训练/评估链路能在**容器当前的开发版 Isaac Lab 栈**上正常运行（训练 + play 导出）。

### 1.2 触发问题
在容器内运行 `python scripts/rsl_rl/train.py --task Velocity-Berkeley-Humanoid-Lite-v0 --headless`，环境成功创建（4096 envs、GPU 物理、Vulkan 正常），但在构造 RL Runner 时崩溃：

```
File ".../rsl_rl/algorithms/ppo.py", line 477, in construct_algorithm
    actor_class = resolve_callable(cfg["actor"].pop("class_name"))
KeyError: 'class_name'
```

### 1.3 根因
容器镜像里的 Isaac Lab / rsl-rl-lib 版本**远新于仓库声明的版本**，两者的 RL 配置 schema 不兼容：

| 组件 | 仓库声明（`pyproject.toml`）/ 宿主 `.venv` | 容器 `isaac-lab-base` 镜像 |
|---|---|---|
| Isaac Sim | 5.1.0 | 5.1（系统 `/isaac-sim`） |
| Isaac Lab（pip 元版本） | 2.3.2.post1 | — |
| `isaaclab`（内部包版本） | — | **0.54.3** |
| `isaaclab_rl` | 2.3.2 | **0.5.0** |
| `isaaclab_tasks` | — | 0.11.14 |
| **rsl-rl-lib** | **3.0.1** | **5.0.1** |
| torch | 2.7.0 | 2.7.0+cu128 |

- rsl-rl-lib **3.0.1**（宿主）仍是经典 `ActorCritic` 单体策略 API：Runner 配置里只需要一个 `policy`（`RslRlPpoActorCriticCfg`）。Berkeley 现有配置与之**完全兼容**——宿主机当初跑不起来纯属驱动 Vulkan 问题，与 RL 代码无关。
- rsl-rl-lib **5.0.1**（容器）改成了 **actor/critic 分离 + obs_groups + 模块化 MLPModel** 的新范式，PPO 构造时要求 `cfg["actor"]`/`cfg["critic"]`/`cfg["obs_groups"]`。Berkeley 旧配置只提供 `policy`，因此报 `KeyError: 'class_name'`。

---

## 2. 目标技术栈的关键范式（rsl-rl-lib 5.0.1 / isaaclab_rl 0.5.0）

### 2.1 配置结构变化
`RslRlOnPolicyRunnerCfg`（`isaaclab_rl/rsl_rl/rl_cfg.py`）新增/变更字段：

- `obs_groups: dict[str, list[str]]`（**必填**）——把算法侧的观测集合（`actor`/`critic`）映射到环境提供的观测组（如 `policy`、`critic`、`privileged`）。例：
  ```python
  obs_groups = {"actor": ["policy"], "critic": ["critic"]}
  ```
- `actor: RslRlMLPModelCfg`、`critic: RslRlMLPModelCfg`——取代旧的单体 `policy`。
- `policy: RslRlPpoActorCriticCfg`——**保留但标记为废弃**（`rsl-rl >= 4.0.0`）。
- `clip_actions: float | None`、`check_for_nan: bool` 等新字段（均有默认值）。

### 2.2 模型配置 `RslRlMLPModelCfg`
```python
class_name = "MLPModel"
hidden_dims: list[int]
activation: str
obs_normalization: bool = False          # 取代旧的 empirical_normalization
stochastic: bool                         # actor=True / critic=False
init_noise_std / noise_std_type / state_dependent_std  # rsl-rl 4.x 参数
distribution_cfg                         # rsl-rl 5.x 用它描述输出分布（GaussianDistributionCfg 等）
```
- `empirical_normalization`（runner 级）**废弃** → 改为每个模型的 `obs_normalization`。
- rsl-rl **5.0.0** 起，随机策略的分布用 `distribution_cfg`（`GaussianDistributionCfg(init_std=...)`）描述；旧的 `stochastic/init_noise_std/...` 由兼容层自动迁移。

### 2.3 官方兼容层 `handle_deprecated_rsl_rl_cfg`
`isaaclab_rl/rsl_rl/utils.py` 提供了跨版本迁移函数：
- 对 `rsl-rl >= 4.0.0`：若配置里仍有废弃的 `policy`，则据此**自动推导** `actor`/`critic`（`RslRlMLPModelCfg`），随后把 `policy` 置为 `MISSING`。
- 对 `rsl-rl >= 5.0.0`：进一步把 `stochastic/init_noise_std` 等迁移为 `distribution_cfg`。
- 该函数**需要被显式调用**（官方 `train.py`/`play.py` 在 `to_dict()` 之前调用它）。Berkeley 现有 `train.py` 没有调用它，这是崩溃的直接原因之一。

> ⚠️ 兼容层能推导 `actor`/`critic`，但**不会**替你填 `obs_groups`——`obs_groups` 仍必须由 agent 配置显式提供。

### 2.4 环境包装器 `RslRlVecEnvWrapper`
- 新签名：`RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)`。
- `reset()` 返回 `(TensorDict, extras)`；`get_observations()` 返回**单个 `TensorDict`**（不再是 `(obs, extras)` 元组）。
- 观测以**分组 TensorDict**（`{"policy": tensor, "critic": tensor}`）传入，由 rsl-rl 依据 `obs_groups` 选取。

### 2.5 策略导出（play）
- `rsl-rl >= 4.0.0`：使用 Runner 内建方法
  ```python
  runner.export_policy_to_jit(path=..., filename="policy.pt")
  runner.export_policy_to_onnx(path=..., filename="policy.onnx")
  ```
  归一化已内置于模型，无需再手动传 `obs_normalizer`。
- 旧的 `export_policy_as_jit(alg.policy, obs_normalizer, ...)` 仅用于 `rsl-rl < 4.0.0`。

---

## 3. 旧 → 新 组件映射

| 关注点 | 旧（rsl-rl 3.0.1，仓库现状） | 新（rsl-rl 5.0.1，目标） |
|---|---|---|
| 策略网络配置 | `policy = RslRlPpoActorCriticCfg(actor_hidden_dims, critic_hidden_dims, init_noise_std, activation)` | `actor = RslRlMLPModelCfg(...)` + `critic = RslRlMLPModelCfg(...)` |
| 观测归一化 | `empirical_normalization`（runner 级） | 每模型 `obs_normalization` |
| 观测组映射 | 隐式（policy/critic 内部约定） | 显式 `obs_groups={"actor":["policy"],"critic":["critic"]}` |
| 随机分布 | `init_noise_std` | `distribution_cfg=GaussianDistributionCfg(init_std=...)` |
| Runner 构造 | `OnPolicyRunner(env, cfg.to_dict(), ...)` | 同左，但 `to_dict()` 前需 `handle_deprecated_rsl_rl_cfg` |
| Env 包装 | `RslRlVecEnvWrapper(env)` | `RslRlVecEnvWrapper(env, clip_actions=...)` |
| 取观测 | `obs, _ = env.get_observations()` | `obs = env.get_observations()` |
| 策略导出 | `export_policy_as_jit(alg.policy, obs_normalizer, ...)` | `runner.export_policy_to_jit(...)` / `export_policy_to_onnx(...)` |
| 日志目录 | 自定义 `env_cfg.sim.log_dir` hack | `env_cfg.log_dir = log_dir`（新 API 原生支持） |

---

## 4. 影响范围

### 4.1 需要修改的文件（RL 训练链路）
1. `scripts/rsl_rl/train.py`
2. `scripts/rsl_rl/play.py`
3. `scripts/rsl_rl/cli_args.py`（次要）
4. `source/berkeley_humanoid_lite/.../config/humanoid/agents/rsl_rl_ppo_cfg.py`
5. `source/berkeley_humanoid_lite/.../config/biped/agents/rsl_rl_ppo_cfg.py`

### 4.2 基本无需修改的部分
- **环境配置**（`velocity_env_cfg.py`、`config/*/env_cfg.py`）：环境在容器里已成功构建，`ManagerBasedRLEnv` API 兼容。观测已定义 `policy` 与 `critic` 两个组（`ObservationsCfg.PolicyCfg` / `CriticCfg`），正好对应 `obs_groups` 所需，无需改动。
- MDP terms（rewards/events/terminations/curriculums）：本次不在范围内且未见破坏性变更。

### 4.3 明确排除（scope=rl_only）
- `scripts/sim2sim`、`scripts/sim2real`、`scripts/teleop`、资产转换脚本等**不在本次范围**。
  - 注意：`play.py` 末尾会导出一份 `configs/policy_latest.yaml` 部署配置，供 sim2sim/sim2real 使用。本次仅保证该导出所依赖的**观测/导出 API 调用**被正确适配，不保证下游部署链路整体验证。

---

## 5. 迁移策略选择

### 策略 A（推荐）：显式采用新 schema
把 agent 配置改写为 `actor` / `critic`（`RslRlMLPModelCfg`）+ `obs_groups`，并在 `train.py`/`play.py` 保留 `handle_deprecated_rsl_rl_cfg` 调用作为兜底。
- 优点：语义清晰、无废弃告警、与官方新范式一致、面向未来。
- 缺点：与仓库上游（仍是旧 schema）产生差异；与宿主 `uv`（rsl-rl 3.0.1）路径不再兼容。

### 策略 B（备选）：保留旧 `policy` + 补 `obs_groups`，依赖兼容层
保留现有 `policy=RslRlPpoActorCriticCfg(...)`，仅新增 `obs_groups`，由 `handle_deprecated_rsl_rl_cfg` 在运行时推导 `actor/critic`。
- 优点：改动最小。
- 缺点：仍会打印废弃告警；`obs_groups` 字段在旧 `isaaclab_rl`（2.3.2）中可能不存在，导致宿主路径不兼容——即无法真正做到双栈兼容。

> **决策已定：采用策略 A**，且随机分布**显式**写 `distribution_cfg=GaussianDistributionCfg(init_std=1.0, std_type="scalar")`（不依赖兼容层隐式迁移，彻底消除废弃告警）。两条路都无法同时兼容宿主 rsl-rl 3.0.1 与容器 rsl-rl 5.0.1（`obs_groups`/`actor`/`policy` 取舍互斥），鉴于已确认"仅 Docker + 升级到开发版"，接受与宿主 uv 路径解耦。策略 B 仅作为实施遇阻时的临时回滚手段。

---

## 6. 运行与可复现性

- 运行载体：容器 `isaac-lab-template`（`docker compose --env-file .env.base up -d`）。容器内测试的完整操作步骤见规划文档 `docs/plans/rsl_rl_isaac5_upgrade_plan.md` 第 **0.A 节「使用 Docker 容器测试（操作手册）」**。
- 版本锁定建议：在容器构建层（`docker/Dockerfile`）显式 `pip install rsl-rl-lib==5.0.1`，并记录 `isaac-lab-base` 镜像的构建来源/摘要，避免镜像漂移导致 API 再次变化。
- `pyproject.toml`（面向宿主 uv 的 isaaclab 2.3.2 / rsl-rl 3.0.1 声明）本次**不改**；docker 与 uv 两条路径的版本差异在文档中显式记录。

---

## 7. 已确认决策

- ✅ 迁移策略 = A（显式新 schema）；分布 = 显式 `distribution_cfg`。
- ✅ 运行载体 = Docker；范围 = 仅 RL（train/play）。
- ✅ 接受与宿主 uv 路径解耦。
- ✅ 本轮只交付文档，暂不改代码。

## 8. 风险与待实施确认项（详见 plan 文档反思章节）

- `RslRlPpoAlgorithmCfg` 在新版是否有 Berkeley 未设置的必填字段（如 `optimizer`）。经核对现有算法字段已覆盖所有 `MISSING` 必填项，`optimizer` 有默认，风险低但需实跑确认。
- `to_dict()` 是否会把兼容层置空的 `policy=MISSING` 干净移除（官方参考脚本依赖此行为，判断为可行，需实跑确认）。
- `play.py` 中部署配置导出对 `env_cfg.observations.policy.actions.history_length` 等的引用是否仍成立。
