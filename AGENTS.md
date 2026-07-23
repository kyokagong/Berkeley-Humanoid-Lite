# Berkeley Humanoid Lite Agent Guide

## Purpose and scope

This repository is the Berkeley Humanoid Lite workspace. It contains the Isaac Lab reinforcement-learning task, robot assets, MuJoCo validation, policy export, low-level real-robot control, and teleoperation utilities.

Run commands from the repository root unless a section explicitly changes directories. Preserve existing user changes, logs, checkpoints, exported policies, and deployment configuration. Do not substitute mocked behavior for Isaac Sim, MuJoCo, ONNX Runtime, CAN, or robot validation.

## Authoritative environments

### RL training and playback

Use the Docker container for `scripts/rsl_rl/train.py` and `scripts/rsl_rl/play.py`. The currently validated container is:

- container: `isaac-lab-template`
- bind-mounted repository: `/workspace/isaaclab_extension_template`
- Python: 3.11.13
- Isaac Sim: 5.1 generation
- `isaaclab`: 0.54.3
- `isaaclab-rl`: 0.5.0
- `rsl-rl-lib`: 5.0.1

The actor/critic configuration uses the rsl-rl 5 schema. The root `pyproject.toml` describes a separate host `uv` workspace and currently resolves a different Isaac Lab/RSL-RL dependency line. Do not use the host environment to validate the rsl-rl 5 training path unless the dependency stacks are intentionally reconciled.

### Host utilities

Use the root `uv` workspace for non-Isaac utilities such as MuJoCo sim-to-sim work, asset tools, and Python low-level modules:

```bash
git submodule update --init --recursive
uv sync --frozen
```

Both commands can require network access. Do not change the lockfile merely to make an unrelated task run.

### Real robot

Anything that opens CAN devices, configures motors, calibrates joints, starts a controller, drives actuators, reads a physical IMU, or runs teleoperation is hardware-affecting. Never execute such commands without explicit user authorization, confirmation that the robot is supported and clear, and an agreed emergency-stop procedure.

## Repository layout

```text
.
├── scripts/
│   ├── rsl_rl/                 # Isaac Lab PPO train/play and CLI arguments
│   ├── sim2sim/                # Exported-policy playback in MuJoCo
│   ├── sim2real/               # Real-state visualization utilities
│   ├── teleop/                 # Bimanual teleoperation and hardware checks
│   └── list_envs.py            # Isaac task listing helper
├── source/
│   ├── berkeley_humanoid_lite/ # Isaac task definitions and MuJoCo environment
│   ├── berkeley_humanoid_lite_assets/
│   │                            # URDF/MJCF/USD assets and conversion tools
│   └── berkeley_humanoid_lite_lowlevel/
│                                # Python/C++ real-robot control
├── docker/                     # Training image and Compose configuration
├── configs/                    # Deployment and sim2sim policy YAML files
├── checkpoints/                # Checked-in reference ONNX policies
├── logs/rsl_rl/                # Generated runs, checkpoints, TensorBoard, videos
├── outputs/                    # Hydra/generated runtime output
└── docs/
    ├── design/                 # Upgrade architecture and design decisions
    └── plans/                  # Upgrade execution plan and container workflow
```

The assets and low-level directories are Git submodules. Check `git submodule status` before changing them, and avoid mixing unrelated submodule pointer updates into a task.

## RL architecture

### Task registration

The supported Gym task IDs are:

- `Velocity-Berkeley-Humanoid-Lite-v0`: full 22-joint humanoid; logs under `logs/rsl_rl/humanoid/`
- `Velocity-Berkeley-Humanoid-Lite-Biped-v0`: 12-joint lower-body model; logs under `logs/rsl_rl/biped/`

They are registered in:

- `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/locomotion/velocity/config/humanoid/__init__.py`
- `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/locomotion/velocity/config/biped/__init__.py`

Both use Isaac Lab's `ManagerBasedRLEnv` and expose an environment config plus an `rsl_rl_cfg_entry_point`.

### Configuration boundaries

- `velocity_env_cfg.py` defines the shared flat scene, contact sensor, simulation timing, 20-second episodes, and default `num_envs=4096`.
- `config/humanoid/env_cfg.py` and `config/biped/env_cfg.py` define commands, policy/critic observations, joint-position actions, rewards, terminations, domain randomization, and the selected articulation asset.
- `mdp/` contains reusable reward, event, termination, and curriculum functions.
- `config/*/agents/rsl_rl_ppo_cfg.py` defines PPO rollout length, checkpoint interval, actor/critic networks, observation-group mapping, and optimizer settings.
- `berkeley_humanoid_lite_assets/robots/berkeley_humanoid_lite.py` defines joint ordering, initial poses, USD paths, and implicit actuator properties.

The humanoid config uses `sim.dt=0.005` and `decimation=8`, producing a 25 Hz policy step. The actor consumes the `policy` observation group; the critic consumes the `critic` group, which adds privileged base linear velocity. Both use MLPs with hidden sizes `256, 128, 128` and ELU activation. The actor has a scalar Gaussian action distribution.

### Training and export flow

```text
Gym registration + Hydra config
        -> ManagerBasedRLEnv
        -> RslRlVecEnvWrapper
        -> OnPolicyRunner / PPO
        -> logs/rsl_rl/<experiment>/<timestamp>/model_*.pt

checkpoint + play.py
        -> inference policy
        -> exported/policy.pt
        -> exported/policy.onnx
        -> configs/policy_latest.yaml
```

`train.py` saves resolved `env.yaml`, `agent.yaml`, pickle equivalents, TensorBoard events, and checkpoints in each run directory. `play.py` loads a selected checkpoint, exports JIT and ONNX policies beside it, and rewrites the tracked file `configs/policy_latest.yaml`; always inspect that diff and never discard pre-existing user changes.

## Docker setup and build

From the repository root:

```bash
cd docker
docker buildx use default
docker compose --env-file .env.base up -d --build
docker ps --filter name=isaac-lab-template
```

The Compose file bind-mounts the repository into the container, so ordinary Python source edits are visible immediately. Rebuild the image when `docker/Dockerfile`, the base image, or installed dependencies change.

Enter an interactive shell:

```bash
docker exec -it \
  -w /workspace/isaaclab_extension_template \
  isaac-lab-template bash
```

Verify the active RL versions inside the container:

```bash
python -c "import importlib.metadata as m; \
print('rsl-rl-lib', m.version('rsl-rl-lib')); \
print('isaaclab', m.version('isaaclab')); \
print('isaaclab-rl', m.version('isaaclab-rl'))"
```

For non-interactive `docker exec`, use `bash -ic` because the image exposes `python` through interactive-shell initialization:

```bash
docker exec \
  -w /workspace/isaaclab_extension_template \
  isaac-lab-template \
  bash -ic 'python scripts/rsl_rl/train.py --help'
```

## RL training

All commands in this section run inside `/workspace/isaaclab_extension_template` in the container.

### Smoke test

Use 16 environments only to prove that the simulator, task, rsl-rl schema, learning loop, and checkpoint writing work:

```bash
python scripts/rsl_rl/train.py \
  --task Velocity-Berkeley-Humanoid-Lite-v0 \
  --headless \
  --device cuda:0 \
  --num_envs 16 \
  --max_iterations 2
```

For the lower-body task, replace the task ID with `Velocity-Berkeley-Humanoid-Lite-Biped-v0`.

### Formal training

The normal humanoid configuration is 4096 parallel environments:

```bash
python scripts/rsl_rl/train.py \
  --task Velocity-Berkeley-Humanoid-Lite-v0 \
  --headless \
  --device cuda:0 \
  --num_envs 4096 \
  --max_iterations 6000
```

`max_iterations` is the number of PPO learning iterations, not simulation steps. Each iteration collects `24 * num_envs` transitions. A 16-environment run collects only 384 transitions per iteration and must not be treated as representative training; with four mini-batches it has only 96 samples per mini-batch and can drive the adaptive learning rate to its minimum.

If GPU memory requires reducing `num_envs`, prefer 2048 or 1024 and validate learning statistics. Do not silently replace the formal setting with 16.

### Training video

```bash
python scripts/rsl_rl/train.py \
  --task Velocity-Berkeley-Humanoid-Lite-v0 \
  --headless \
  --device cuda:0 \
  --num_envs 4096 \
  --max_iterations 6000 \
  --video \
  --video_length 200 \
  --video_interval 2000
```

`video_length` and `video_interval` are policy/environment loop steps, not PPO iterations. At 25 Hz, 200 recorded steps are about eight seconds. Training videos are written to:

```text
logs/rsl_rl/humanoid/<run>/videos/train/
```

Video capture enables cameras and adds rendering overhead. Do not enable it in performance comparisons unless both runs use the same recording settings.

### Resume training

```bash
python scripts/rsl_rl/train.py \
  --task Velocity-Berkeley-Humanoid-Lite-v0 \
  --headless \
  --device cuda:0 \
  --num_envs 4096 \
  --resume \
  --load_run 2026-07-22_04-09-25 \
  --checkpoint model_5999.pt \
  --max_iterations 6000
```

Use the exact run directory and checkpoint filename. Do not resume a known collapsed or tiny-batch policy for formal training merely because it is the newest checkpoint.

### Background training

Use one quoted shell command so line wrapping cannot split the task ID, load the Python environment explicitly, and detach stdin:

```bash
nohup bash -ic 'cd /workspace/isaaclab_extension_template && \
python scripts/rsl_rl/train.py \
  --task Velocity-Berkeley-Humanoid-Lite-v0 \
  --headless --device cuda:0 --num_envs 4096 --max_iterations 6000' \
  </dev/null > train.log 2>&1 &

tail -f train.log
```

`< /dev/null` detaches standard input; it does not select a Linux user. Do not write `python python ...`.

## Playback, video, and policy export

Run a specific checkpoint and record 200 steps:

```bash
python scripts/rsl_rl/play.py \
  --task Velocity-Berkeley-Humanoid-Lite-v0 \
  --headless \
  --device cuda:0 \
  --num_envs 1 \
  --load_run 2026-07-22_04-09-25 \
  --checkpoint model_5999.pt \
  --video \
  --video_length 200
```

Outputs are:

```text
logs/rsl_rl/humanoid/<run>/videos/play/rl-video-step-0.mp4
logs/rsl_rl/humanoid/<run>/exported/policy.pt
logs/rsl_rl/humanoid/<run>/exported/policy.onnx
configs/policy_latest.yaml
```

Without `--video`, playback continues until interrupted. Headless video still needs a functioning Vulkan/CUDA graphics stack. A successful export proves serialization, not locomotion quality.

Use the exported deployment configuration for MuJoCo sim-to-sim validation from the host `uv` environment:

```bash
uv run python scripts/sim2sim/play_mujoco.py \
  --config configs/policy_latest.yaml
```

This opens MuJoCo and executes the real exported ONNX policy; it is not a mock test.

## Monitoring and acceptance

TensorBoard data lives under the run directory. Start TensorBoard in an environment where it is installed:

```bash
tensorboard --logdir logs/rsl_rl --bind_all --port 6006
```

For locomotion, inspect at least:

- `Train/mean_reward`
- `Train/mean_episode_length`
- `Episode_Termination/base_orientation`
- `Episode_Termination/time_out`
- `Episode_Reward/track_lin_vel_xy_exp`
- `Episode_Reward/feet_air_time`
- `Loss/learning_rate`

Do not infer convergence from the checkpoint number alone. Confirm that episode length and command tracking improve, orientation failures decrease, timeouts eventually appear, and the adaptive learning rate is not permanently pinned at `1e-5`.

The log hierarchy is:

```text
logs/rsl_rl/<humanoid|biped>/<YYYY-MM-DD_HH-MM-SS[_run_name]>/
├── events.out.tfevents.*
├── model_*.pt
├── params/{env,agent}.{yaml,pkl}
├── videos/{train,play}/
└── exported/{policy.pt,policy.onnx}
```

## Asset generation

Run asset commands from the assets submodule:

```bash
cd source/berkeley_humanoid_lite_assets

uv run ./scripts/export_onshape_to_urdf.py \
  --config ./data/robots/berkeley_humanoid/berkeley_humanoid_lite/urdf/config.json

uv run ./scripts/export_onshape_to_mjcf.py \
  --config ./data/robots/berkeley_humanoid/berkeley_humanoid_lite/mjcf/config.json

uv run ./scripts/convert_urdf_to_usd.py \
  ./data/robots/berkeley_humanoid/berkeley_humanoid_lite/urdf/berkeley_humanoid_lite.urdf
```

These operations may require Onshape credentials, network access, OpenSCAD, and MeshLab. They update real description files and meshes; inspect all generated diffs before accepting them.

## Low-level C++ build

Build the low-level controller without running it:

```bash
cd source/berkeley_humanoid_lite_lowlevel
cmake -S . -B build
cmake --build build --target main
```

Equivalent Make targets are:

```bash
make build
make rebuild
make clean
```

The first configure can fetch `yaml-cpp` from GitHub. The controller is C++17 and builds as `build/main`.

`make run` builds and starts `build/main`, which is a real-robot controller. Never run it as an ordinary compilation check. The same restriction applies to scripts under `source/berkeley_humanoid_lite_lowlevel/scripts/`, root `scripts/teleop/`, and CAN/IMU/motor utilities.

## Safe validation matrix

There is no single comprehensive test suite. Validate in proportion to the changed subsystem:

| Changed area | Minimum safe validation |
|---|---|
| Markdown/config-only | `git diff --check` and verify referenced paths/keys with `rg` |
| Pure Python logic | `python -m compileall -q scripts source` plus focused non-hardware tests |
| RL agent/env/train/play | Real container smoke training with `--num_envs 16 --max_iterations 2` |
| RL learning behavior | Fresh large-environment training and TensorBoard trend review |
| Policy export | Real `play.py` load plus JIT/ONNX output checks |
| MuJoCo/sim2sim | Run the exported ONNX policy through `play_mujoco.py` |
| C++ low-level code | `cmake --build build --target main`; do not start the binary |
| Hardware code | Build/static checks first; physical execution only with explicit authorization |

Before claiming completion, run:

```bash
git diff --check
git status --short
```

Report exactly which commands ran, which were not run, and why. A schema/config import check is not a substitute for real simulator execution when runtime behavior changed.

## Coding and repository conventions

- Target Python 3.11 for the workspace; preserve the existing Isaac Lab `@configclass` style.
- Keep task registration, environment configuration, MDP functions, agent configuration, and executable scripts in their existing layers.
- Preserve the actor mapping `actor -> policy` and critic mapping `critic -> critic` unless intentionally redesigning observations.
- Use `rg`/`rg --files` for repository search and `apply_patch` for manual edits.
- Follow the root 120-column formatting convention and existing isort/flake8 configuration.
- Do not edit generated logs, TensorBoard event files, checkpoints, videos, `egg-info`, `__pycache__`, or build output as source code.
- Check `git status --short` before and after work. Existing changes belong to the user; do not reset, clean, overwrite, or reformat unrelated files.
- Keep runtime changes narrow. Do not change rewards, randomization, physics, observation order, joint order, action scale, or deployment timing as incidental cleanup.
- When changing observation or action order, update and validate training, ONNX export, `configs/policy_latest.yaml`, MuJoCo, and low-level consumers together.
- Do not add mocks to satisfy simulator, export, or hardware-facing requirements. Use small real smoke runs where safe.

## Common failure modes

- **`python: No such file or directory` under `docker exec`/`nohup`:** use `bash -ic 'python ...'`; do not assume a non-interactive shell loaded `.bashrc`.
- **Task name split across lines:** quote the whole background command or place `\` only at valid shell continuation points.
- **Policy does not walk after 6000 iterations with 16 environments:** this is tiny-batch training, not the formal 4096-environment setting.
- **Learning rate remains `1e-5`:** inspect KL-driven adaptive scheduling and batch size before changing reward functions.
- **Wrong GPU:** pass `--device cuda:0`; remember CUDA ordinals are relative to `CUDA_VISIBLE_DEVICES`, which may differ from physical `nvidia-smi` numbering.
- **Headless Vulkan errors:** RL physics and video rendering still require a valid NVIDIA/Vulkan setup; verify the selected GPU is free and graphics-capable.
- **`effort_limit` deprecation warning:** current Isaac Lab copies it to `effort_limit_sim`; migrate deliberately, but do not treat the warning alone as evidence that torque limits are disabled.
- **`velocity_limit` warning:** implicit actuators intentionally retain the prior behavior where this legacy field is not applied; changing to `velocity_limit_sim` changes physics and requires retraining validation.
- **Playback loads the wrong model:** always pass both `--load_run` and `--checkpoint`, then confirm the printed absolute checkpoint path.
- **Container changes not visible:** ensure the working directory is the bind mount `/workspace/isaaclab_extension_template`, not a stale copy elsewhere in the image.
