# Berkeley-Humanoid-Lite 升级到 Isaac Sim 5（容器开发版栈）实施规划

> 配套设计：`docs/design/rsl_rl_isaac5_upgrade_design.md`
> 范围：仅 RL 训练链路（train / play + agent/env 配置）；运行于 Docker 容器
> 目标栈：Isaac Lab `isaaclab 0.54.3` / `isaaclab_rl 0.5.0` / **rsl-rl-lib 5.0.1**

---

## 0. 前置条件

- 容器已可正常启动且 Vulkan 正常（已验证：4 张 RTX 4090 均 `Active`，环境成功创建）。
- 进入容器：`docker exec -it isaac-lab-template bash`，工作目录 `/workspace/isaaclab_extension_template`。
- 代码通过 bind mount 挂载，宿主机改动即时反映到容器，便于迭代。
- 建议先创建工作分支：`git checkout -b feat/upgrade-rsl-rl-5`。

---

## 0.A 使用 Docker 容器测试（操作手册）

> 本节是"如何在容器里测试本次升级"的完整操作步骤，验证阶段（第 3 节）的命令均在此环境下执行。

### 关键事实
- 容器名：`isaac-lab-template`；镜像：`isaac-lab-template`（基于 `isaac-lab-base:latest`）。
- 仓库通过 **bind mount** 挂载：宿主 `Berkeley-Humanoid-Lite/` → 容器 `/workspace/isaaclab_extension_template`。
  因此**在宿主机改代码，容器内立即生效**，无需重建镜像即可迭代测试。
- 训练日志 / 导出产物写在挂载目录下（如 `logs/`、`configs/`、`exported/`），在宿主机同样可见。
- 容器内已装：`rsl-rl-lib 5.0.1`、`isaaclab 0.54.3`、`isaaclab_rl 0.5.0`（即本次升级目标栈）。

### 步骤 1：确认 / 启动容器
```bash
cd /data/kk/Berkeley-Humanoid-Lite/docker

# 查看容器是否在运行
docker ps --filter name=isaac-lab-template

# 若未运行则启动（buildx 需用 default builder，否则可能误拉远端镜像）
docker buildx use default
docker compose --env-file .env.base up -d
```

### 步骤 2：进入容器并切到挂载的仓库目录
```bash
docker exec -it isaac-lab-template bash
cd /workspace/isaaclab_extension_template

# 确认目标栈版本
python -c "import importlib.metadata as m; print('rsl-rl-lib', m.version('rsl-rl-lib'))"   # 期望 5.0.1
```

### 步骤 3：可用任务清单（可选自检）
```bash
python scripts/list_envs.py            # 确认 Velocity-Berkeley-Humanoid-Lite-v0 已注册
```

### 步骤 4：运行测试命令（headless）
> 容器为无显示环境，**必须带 `--headless`**；调试期用小 `--num_envs` 与小 `--max_iterations` 加快反馈。

```bash
# M2 冒烟：能进入 learn 循环即说明配置 schema 已修好（不再 KeyError: 'class_name'）
python scripts/rsl_rl/train.py --task Velocity-Berkeley-Humanoid-Lite-v0 \
    --headless --num_envs 16 --max_iterations 2

# M3 短训练：确认 reward 更新、checkpoint 落盘
python scripts/rsl_rl/train.py --task Velocity-Berkeley-Humanoid-Lite-v0 \
    --headless --num_envs 256 --max_iterations 20

# M4 回放 + 导出（--load_run 用上一步日志目录时间戳）
python scripts/rsl_rl/play.py --task Velocity-Berkeley-Humanoid-Lite-v0 \
    --headless --num_envs 16 --load_run <YYYY-MM-DD_HH-MM-SS>
```

产物位置（宿主机同样可见）：
- Checkpoint：`logs/rsl_rl/humanoid/<时间戳>/model_*.pt`
- 导出模型：`logs/rsl_rl/humanoid/<时间戳>/exported/policy.pt|policy.onnx`
- 部署配置：`configs/policy_latest.yaml`

### 步骤 5（可选）：录制训练视频
```bash
python scripts/rsl_rl/train.py --task Velocity-Berkeley-Humanoid-Lite-v0 \
    --headless --video --video_length 200 --video_interval 2000 \
    --num_envs 256 --max_iterations 50
# 视频输出：logs/rsl_rl/humanoid/<时间戳>/videos/train/
```

### 一次性（非交互）执行方式
适合脚本化 / CI，不进入交互 shell：
```bash
docker exec -w /workspace/isaaclab_extension_template isaac-lab-template \
    bash -ic 'python scripts/rsl_rl/train.py --task Velocity-Berkeley-Humanoid-Lite-v0 --headless --num_envs 16 --max_iterations 2'
```

### 常见问题
- **`KeyError: 'class_name'`**：说明 agent 配置仍是旧 schema 或 `train.py` 未调用 `handle_deprecated_rsl_rl_cfg`——即本次升级尚未生效。
- **误拉远端 `isaac-lab-base` 镜像 / 构建超时**：`docker buildx use default` 切回默认 builder（共享本地镜像库）后重试。
- **改了代码但容器没生效**：确认在挂载目录 `/workspace/isaaclab_extension_template` 下运行，而非镜像内旧副本；Python 包为 `pip install -e` 可编辑安装，源码改动即时生效。
- **`biped` 任务**：把 `--task` 换成对应的 biped 任务名（见 `python scripts/list_envs.py` 输出）再各跑一遍冒烟训练。

---

## 1. 里程碑

| 阶段 | 目标 | 产出 |
|---|---|---|
| M1 | agent 配置迁移到新 schema | 两个 `rsl_rl_ppo_cfg.py` 更新 |
| M2 | `train.py` 适配新 API | 训练可启动并进入 learn 循环 |
| M3 | 冒烟训练（少量迭代）跑通 | 有 reward 曲线、checkpoint 落盘 |
| M4 | `play.py` 适配新导出 API | JIT/ONNX 导出成功、可回放 |
| M5 | 版本锁定 + 文档收尾 | Dockerfile 固定 rsl-rl 版本、更新 README |

---

## 2. 逐文件改动清单

### 2.1 `config/humanoid/agents/rsl_rl_ppo_cfg.py`（M1）

**现状**（旧 schema）：
```python
policy = RslRlPpoActorCriticCfg(
    init_noise_std=1.0,
    actor_hidden_dims=[256, 128, 128],
    critic_hidden_dims=[256, 128, 128],
    activation="elu",
)
```

**目标**（策略 A，显式新 schema）：
```python
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlMLPModelCfg,
)

@configclass
class BerkeleyHumanoidLitePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 6000
    save_interval = 100
    experiment_name = "humanoid"

    # 观测组映射：环境提供 policy / critic 两组
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
        stochastic=True,
        # 显式声明输出分布（rsl-rl 5.x），彻底消除废弃告警
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=1.0, std_type="scalar",
        ),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
        stochastic=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
```

要点：
- 删除 `empirical_normalization`（由 `obs_normalization` 取代）。
- **已决定采用显式 `distribution_cfg`**：actor 直接写 `GaussianDistributionCfg(init_std=1.0, std_type="scalar")`，配合 `stochastic=True`，兼容层会保留该分布配置并清掉旧的 `init_noise_std/noise_std_type/state_dependent_std`，最终产物干净且无告警。
- 保留 `algorithm` 各字段（已核对覆盖所有必填项）。

> 决策已定：采用**策略 A（显式新 schema）**，不再走策略 B。策略 B 仅作为实施遇阻时的临时回滚手段（见第 4 节）。

### 2.2 `config/biped/agents/rsl_rl_ppo_cfg.py`（M1）
与 2.1 同法迁移。注意保留 biped 自身的 `experiment_name` 与超参差异（迁移前先 diff 两个文件确认差异项）。

### 2.3 `scripts/rsl_rl/train.py`（M2）
以官方新版 `train.py` 为基准，做**最小必要**改动（保留 Berkeley 的 hydra entry point 名 `"rsl_rl_cfg_entry_point"` 与 pickle dump 等既有行为）：

1. 顶部新增 rsl-rl 版本探测（可选但推荐）：
   ```python
   import importlib.metadata as metadata
   installed_version = metadata.version("rsl-rl-lib")
   ```
2. 导入调整：
   ```python
   from isaaclab_rl.rsl_rl import (
       RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg,
   )
   ```
3. 在 `agent_cfg = cli_args.update_rsl_rl_cfg(...)` 与设置 `max_iterations` 之后、创建环境之前，新增：
   ```python
   agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
   ```
4. 日志目录：用新 API 原生字段替换旧 hack：
   ```python
   env_cfg.log_dir = log_dir
   ```
   （移除 `env_cfg.sim.log_dir` 相关的兼容代码；若担心 `/tmp` 权限问题，可保留把日志指向项目目录的逻辑，但用 `env_cfg.log_dir`。）
5. 环境包装加 `clip_actions`：
   ```python
   env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
   ```
6. `OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)` 保持不变。
7. 其余（video、dump_yaml/pickle、resume/load、learn）保持不变。

### 2.4 `scripts/rsl_rl/play.py`（M4）
1. 导入新增 `handle_deprecated_rsl_rl_cfg`；导入保留 `RslRlVecEnvWrapper`。
2. 解析 agent_cfg 后调用兼容层（与 train 一致）。
3. 包装器加 `clip_actions=agent_cfg.clip_actions`。
4. **导出改为 Runner 内建方法**（rsl-rl≥4）：
   ```python
   export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
   ppo_runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
   ppo_runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
   ```
   移除旧的 `export_policy_as_jit(ppo_runner.alg.policy, ppo_runner.obs_normalizer, ...)`。
5. 取观测改为单返回值：
   ```python
   obs = env.get_observations()   # 原为 obs, _ = env.get_observations()
   ```
6. 推理循环末尾（保持对递归策略的兼容）：
   ```python
   obs, _, dones, _ = env.step(actions)
   policy.reset(dones)
   ```
7. 末尾 `deploy_config` 导出（`configs/policy_latest.yaml`）：
   - `env.observation_space["policy"].shape[-1]`、`env.action_space.shape[-1]` 等保持。
   - 确认 `env_cfg.observations.policy.actions.history_length` 仍可访问（若该 ObsTerm 无 history，此处需按实际调整或去掉该字段）。
   - 该部分服务下游部署，本次仅保证 API 调用不报错。

### 2.5 `scripts/rsl_rl/cli_args.py`（次要）
- 现有实现可用。可选：把 `--resume` 从 `type=bool` 改为 `action="store_true"`（与官方一致，避免 `--resume False` 之类歧义）。若改，需同步确认 `update_rsl_rl_cfg` 里 `if args_cli.resume is not None` 的逻辑。

### 2.6 版本锁定（M5）
- 在 `docker/Dockerfile` 的依赖安装步骤后追加：
  ```dockerfile
  RUN bash -i -c "source ${HOME}/.bashrc && pip install rsl-rl-lib==5.0.1"
  ```
  或在 pip 安装 Berkeley 包时一并约束，确保重建镜像时 rsl-rl 版本不漂移。
- 记录 `isaac-lab-base` 镜像 ID（当前 `2e6d4f035f04`）用于追溯。

---

## 3. 验证步骤

> 以下命令均在 Docker 容器内、挂载目录 `/workspace/isaaclab_extension_template` 下执行；容器启动与进入方式见 **第 0.A 节操作手册**。

### 3.1 配置层静态验证（快速）
在容器内通过 Isaac 启动器跑一个极短脚本，确认 `handle_deprecated_rsl_rl_cfg` 后 `to_dict()` 产出含 `actor`/`critic`/`obs_groups`、且不含残留 `policy`：
```bash
python scripts/rsl_rl/train.py --task Velocity-Berkeley-Humanoid-Lite-v0 --headless --max_iterations 0 --num_envs 16
```
（能进入 learn 且不再 `KeyError` 即通过 M2。）

### 3.2 冒烟训练（M3）
```bash
python scripts/rsl_rl/train.py --task Velocity-Berkeley-Humanoid-Lite-v0 --headless \
    --num_envs 256 --max_iterations 20
```
预期：出现 `Actor Model` / `Critic Model` 打印、reward 数值更新、`logs/rsl_rl/humanoid/<ts>/` 下有 `model_*.pt`。

### 3.3 play 导出与回放（M4）
```bash
python scripts/rsl_rl/play.py --task Velocity-Berkeley-Humanoid-Lite-v0 --headless \
    --num_envs 16 --load_run <ts>
```
预期：`exported/policy.pt` 与 `exported/policy.onnx` 生成；回放无异常；`configs/policy_latest.yaml` 生成。

### 3.4 biped 任务同样过一遍冒烟训练。

---

## 4. 回滚方案

- 所有改动在 `feat/upgrade-rsl-rl-5` 分支上进行，随时 `git checkout main` 回退。
- 若新 schema 出问题，可临时切到**策略 B**（保留 `policy` + 仅加 `obs_groups`），改动面更小。
- 容器镜像不动；升级只涉及仓库内 Python 文件与（可选）Dockerfile 的一行 pip 约束。

---

## 5. 多轮反思记录

### 反思轮次 1 —— 破坏点是否找全？
- ✅ agent 配置 schema（actor/critic/obs_groups/distribution）
- ✅ train.py 缺 `handle_deprecated_rsl_rl_cfg` 与 `clip_actions`
- ✅ play.py 导出 API、`get_observations()` 返回值、`policy.reset(dones)`
- ✅ 日志目录字段（`env_cfg.log_dir`）
- ✅ 环境观测组已是 `policy`/`critic`，无需改环境

### 反思轮次 2 —— 边界与易漏点
- `RslRlPpoAlgorithmCfg` 是否有新的必填字段？已核对：Berkeley 现有字段覆盖全部 `MISSING` 必填项；`optimizer`/`normalize_advantage_per_mini_batch` 等有默认值。**仍需实跑确认**。
- `to_dict()` 是否干净移除兼容层置空的 `policy=MISSING`？官方 `train.py` 依赖此行为，判断可行，**实跑确认**。
- `obs_normalization`：Berkeley 原 `empirical_normalization=False`，等价映射为 actor/critic 的 `obs_normalization=False`，行为一致（不做经验归一化）。
- biped 与 humanoid 两份配置需**分别**迁移，注意超参差异。
- `play.py` 的 `deploy_config` 里对具体观测项属性（`history_length` 等）的引用，属于 Berkeley 自定义，需逐项核对存在性。

### 反思轮次 3 —— 与其它路径的相互影响
- 与宿主 uv 路径（rsl-rl 3.0.1）**不可同时兼容**：新 schema 要求 `obs_groups`/`actor`，旧栈不认；这是本次"仅 Docker + 升级开发版"选择下接受的解耦。
- sim2sim / sim2real 消费 `play.py` 导出的 ONNX 与 `policy_latest.yaml`：ONNX 的输入是 actor 观测（`policy` 组），归一化已内置到导出模型；需在部署阶段确认输入维度与归一化行为与旧版一致（**超出本次范围，标记为后续验证**）。
- 观测顺序/维度：新旧网络结构（MLP [256,128,128]）与激活（elu）保持一致，权重语义未变；从零训练无迁移负担。

### 反思轮次 4 —— 可复现性与漂移
- 镜像里 rsl-rl 未固定版本存在再次漂移风险 → M5 固定 `rsl-rl-lib==5.0.1`。
- 记录镜像来源，避免下次 `docker compose build` 拉到不同基础镜像。

---

## 6. 决策记录与开放问题

### 已确认（本轮）
1. ✅ **迁移策略 = A**（显式 `actor`/`critic` 新 schema）。
2. ✅ **分布配置 = 显式 `distribution_cfg`**（`GaussianDistributionCfg`）。
3. ✅ **运行载体 = Docker 容器**；范围 = 仅 RL 训练链路（train/play）。
4. ✅ **接受与宿主 uv 路径（rsl-rl 3.0.1）解耦**（新 schema 不再兼容旧栈）。
5. ✅ **本轮只交付文档**，暂不改代码（待评审后再实施）。

### 待实施阶段确认
1. **play.py 的部署配置导出**（`configs/policy_latest.yaml`）本次是否需验证到可用，还是仅保证 API 不报错即可（sim2real 不在范围内）。
2. **版本锁定位置**：是否可修改 `docker/Dockerfile` 固定 `rsl-rl-lib==5.0.1`（防镜像漂移）。
3. 实施时需实跑确认的两点：`RslRlPpoAlgorithmCfg` 无遗漏必填字段；`to_dict()` 干净移除兼容层置空的 `policy`。
