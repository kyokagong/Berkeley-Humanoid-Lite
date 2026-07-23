# AGENTS Project Guide Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create a root `AGENTS.md` that gives coding agents an accurate, self-contained guide to the repository architecture, setup, build, training, playback, export, validation, and safety boundaries.

**Architecture:** Keep one root-level guide because commands are expected to run from the repository root and the three Python workspace packages are tightly connected. Separate the Docker-authoritative Isaac/RSL-RL workflow from the host `uv` workspace and the low-level real-robot/C++ workflow so agents do not mix incompatible environments or execute hardware commands as routine tests.

**Tech Stack:** Python 3.11, Isaac Sim 5.1, Isaac Lab, rsl-rl-lib 5.0.1, Gymnasium, Hydra, PyTorch, MuJoCo, ONNX Runtime, Docker Compose, uv, CMake/C++17.

## Global Constraints

- Derive every path, task ID, CLI flag, version, and output directory from current repository files or the running `isaac-lab-template` container.
- Treat Docker as the authoritative RL training/playback environment; do not imply that the host `uv` stack is compatible with the rsl-rl 5 agent schema.
- Use 16 environments only for short smoke tests; formal humanoid PPO training defaults to 4096 environments.
- Do not run CAN, motor, teleoperation, calibration, sim-to-real, or real-robot controller commands without explicit user authorization and hardware safety confirmation.
- Do not overwrite user checkpoints, logs, exported policies, or deployment configuration.
- Modify only `AGENTS.md` plus this required implementation-plan record; do not change runtime code.
- Do not create a Git commit unless the user explicitly requests one.

---

### Task 1: Create the root project guide

**Files:**
- Create: `AGENTS.md`
- Verify against: `README.md`
- Verify against: `pyproject.toml`
- Verify against: `docker/Dockerfile`
- Verify against: `docker/docker-compose.yaml`
- Verify against: `scripts/rsl_rl/train.py`
- Verify against: `scripts/rsl_rl/play.py`
- Verify against: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/locomotion/velocity/`
- Verify against: `source/berkeley_humanoid_lite_lowlevel/CMakeLists.txt`
- Verify against: `source/berkeley_humanoid_lite_lowlevel/Makefile`

**Interfaces:**
- Consumes: repository layout, registered Gym task IDs, CLI arguments, Docker bind mount, package metadata, CMake targets, and generated artifact paths.
- Produces: agent-facing operational instructions in root `AGENTS.md`; no runtime interfaces change.

- [x] **Step 1: Write the repository purpose, authoritative environment, and directory map**

Document the three workspace packages, entry-point scripts, assets/config/checkpoint/log directories, documentation directories, Docker files, and the distinction between training, simulation validation, and hardware deployment.

- [x] **Step 2: Document the RL architecture and configuration flow**

Describe Gym registration, ManagerBasedRLEnv configuration, scene/MDP/agent boundaries, actor/critic observation mapping, RSL-RL runner flow, checkpoint loading, and ONNX/JIT/deployment YAML export.

- [x] **Step 3: Document setup and build commands**

Include exact Docker Compose build/start/enter commands, container version checks, optional host `uv sync`, asset conversion entry points, and low-level CMake/Make commands. Label network-dependent and hardware-dependent operations.

- [x] **Step 4: Document training, playback, video, resume, and artifact commands**

Include a 16-environment two-iteration smoke test, a formal 4096-environment training command, explicit checkpoint playback, video recording, resume syntax, and all output paths. Explain that `video_length` and `video_interval` are environment steps and that 6000 is PPO iterations.

- [x] **Step 5: Add validation, troubleshooting, and agent safety rules**

Include repository-safe checks, expected learning indicators, the 16-environment sampling pitfall, non-interactive shell PATH behavior, GPU selection, deprecated actuator warnings, dirty-worktree handling, generated-artifact handling, and explicit prohibition on unsupervised hardware execution.

- [x] **Step 6: Validate document references mechanically**

Run:

```bash
test -f AGENTS.md
rg -n "Velocity-Berkeley-Humanoid-Lite-v0|Velocity-Berkeley-Humanoid-Lite-Biped-v0|num_envs 4096|rsl-rl-lib 5.0.1|cmake -S" AGENTS.md
```

Expected: `test` exits 0 and `rg` finds every required topic.

- [x] **Step 7: Check formatting and scope**

Run:

```bash
git diff --check
git status --short
```

Expected: no whitespace errors; only `AGENTS.md` and this plan are new or modified by this task.
