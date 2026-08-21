# Berkeley Chest RGB-D VLA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the unusable three-camera Berkeley VLA observation with one chest-mounted RGB-D sensor, retrain LingBot-VLA-v2 on 4 × RTX 4090, and execute the native Task 12 closed-loop gate through C5.

**Architecture:** One Isaac `CameraCfg` is parented to the robot `base` and produces RGB plus `distance_to_image_plane`. Only RGB is exposed as LingBot's single canonical `camera_top`; depth is encoded as synchronized uint16-mm sidecar data and produces read-only safety telemetry. Existing 10D control, action-only LingBot training, sidecar inference, and Task 12 gates remain unchanged.

**Tech Stack:** Python ≥3.11, PyTorch 2.8 for LingBot, Isaac Sim 5.1/Isaac Lab 0.54.3 container, LeRobot 0.4.2, LingBot-VLA-v2, FSDP2, Pillow, NumPy.

## Global Constraints

- Do not use Git.
- Do not overwrite existing datasets, checkpoints, videos, manifests, or logs.
- Do not use mock simulator, model, dataset, or policy behavior.
- C0–C5 uses one RGB input; depth does not enter the LingBot action model.
- Do not duplicate the chest image or pad wrist views.
- Do not enable depth/future-video teachers.
- Start formal training from `/data/kk/models/lingbot-vla-v2-6b`.
- Formal training uses 4 × RTX 4090 and PyTorch 2.8.
- RLinf remains blocked until C5 reaches Reach ≥80% and Push ≥60%.
- Real robot/CAN/hardware commands are outside scope and must not run.

---

### Task 1: Freeze the Single-Camera and Depth Contracts

**Files:**
- Modify: `tests/vla/test_reach_config.py`
- Modify: `tests/vla/test_robot_config.py`
- Modify: `tests/vla/test_lingbot_training_config.py`
- Create: `tests/vla/test_depth_contract.py`
- Modify: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/contracts.py`
- Modify: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/mdp/observations.py`

**Interfaces:**
- Produces: `CAMERA_NAMES == ("camera_top",)`, `CHEST_CAMERA_SENSOR = "camera_chest"`.
- Produces: `encode_depth_mm(depth_m, min_m, max_m) -> torch.Tensor[uint16]`.
- Produces: `depth_quality(depth_m, min_m, max_m) -> dict[str, torch.Tensor]`.

- [x] **Step 1: Write failing tests for one chest RGB-D camera and one LingBot camera**

Assert that:

```python
self.cfg.scene.camera_chest.data_types == ["rgb", "distance_to_image_plane"]
"/Robot/base/CameraChest" in self.cfg.scene.camera_chest.prim_path
set(self.cfg.observations.policy.__dict__) >= {"state", "camera_top"}
not {"camera_wrist_left", "camera_wrist_right"} & set(self.cfg.observations.policy.__dict__)
config["images"] == ["observation.images.camera_top"]
training["data"]["cameras"] == ["camera_top"]
```

- [x] **Step 2: Write failing real-tensor depth contract tests**

Cover finite metres, `inf`, `nan`, zero, below-min and above-max values. Require uint16 millimetres, invalid value zero, valid fraction, and finite p01/p05/p50.

- [x] **Step 3: Run RED tests**

Run inside the Isaac container for config imports:

```bash
docker exec -w /workspace/isaaclab_extension_template isaac-lab-template \
  bash -ic 'python -m unittest tests.vla.test_reach_config tests.vla.test_robot_config \
  tests.vla.test_lingbot_training_config tests.vla.test_depth_contract -v'
```

Expected: failures because the three-camera contract still exists and depth helpers do not exist.

- [x] **Step 4: Implement the minimal shared constants and depth helpers**

Keep depth conversion and metrics as pure torch operations. Do not add a sensor abstraction or device driver.

- [x] **Step 5: Run GREEN tests**

Run the same unittest command and require exit code 0.

### Task 2: Replace the Scene Cameras with One Chest RGB-D Sensor

**Files:**
- Modify: `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/manipulation/fixed_hand_env_cfg.py`
- Modify: `scripts/vla/inspect_cameras.py`
- Modify: `tests/vla/test_reach_config.py`

**Interfaces:**
- Consumes: `CHEST_CAMERA_SENSOR`.
- Produces: policy observation `camera_top: uint8[B,224,224,3]`.
- Produces: sensor output `distance_to_image_plane: float32[B,224,224,1]`.

- [x] **Step 1: Run the new scene contract test and confirm RED**

The failure must identify missing `camera_chest` or remaining wrist cameras.

- [x] **Step 2: Define one `CameraCfg`**

Use:

```text
prim_path={ENV_REGEX_NS}/Robot/base/CameraChest
update_period=0.05
height=224
width=224
data_types=["rgb", "distance_to_image_plane"]
clipping_range=(0.1, 3.0)
```

Set an initial local offset outside the torso and an initial look direction toward the table. Delete both wrist configs and the world camera.

- [x] **Step 3: Expose only `state` and logical `camera_top` in policy observations**

Map `camera_top` to the RGB output of `scene.camera_chest`. Do not expose depth in the policy group.

- [x] **Step 4: Update the camera inspector**

Write RGB, uint16 depth, a human-readable depth preview, intrinsics/extrinsics and quality metrics under a new non-overwriting output directory.

- [x] **Step 5: Run config tests**

Require the scene contract tests to pass in the real Isaac environment.

### Task 3: Calibrate and Freeze the Chest Pose

**Files:**
- Modify if calibration requires it: `fixed_hand_env_cfg.py`
- Modify: `scripts/vla/inspect_cameras.py`
- Output: `outputs/vla/cameras/chest_rgbd_v3/calibration/*/inspection.json`

**Interfaces:**
- Produces: frozen `camera_chest.offset`, intrinsics, clipping range, 100-seed evidence.

- [x] **Step 1: Render an initial real Isaac RGB-D preview**

Run in `isaac-lab-template` with cameras enabled and one environment.

- [x] **Step 2: Inspect RGB and depth preview**

Reject poses with torso mesh occlusion, missing left/right workspaces, invalid depth, or object/target points near image borders.

- [x] **Step 3: Iterate only camera offset/focal parameters**

Do not change task geometry, object randomization, rewards, expert, or action contract while calibrating.

- [x] **Step 4: Run 100-seed inspection**

Cover Reach/Push and formal/heldout profiles. Require all task keypoints inside the image with 8 px margin.
Push requires workspace depth valid fraction ≥95%. Reach has no table/background plane and requires ≥20% plus
valid projections for both hands and both targets.

- [x] **Step 5: Freeze the inspection manifest**

Record exact config values, seed ranges, intrinsics/extrinsics and measured failures. Do not proceed if any acceptance requirement is unmet.

### Task 4: Convert the Capture and Dataset Pipeline to Single RGB plus Depth Sidecar

**Files:**
- Modify: `tests/vla/test_dataset_validator.py`
- Modify: `scripts/vla/collect_lerobot.py`
- Modify: `scripts/vla/validate_dataset.py`
- Modify: `scripts/vla/capture_kinematics.py`
- Modify: `scripts/vla/scripted_expert.py`

**Interfaces:**
- Consumes: one `camera_top` RGB and `camera_chest` depth.
- Produces: contiguous RGB PNG and uint16 depth PNG per frame.
- Produces: LeRobot v3 with one video feature.

- [x] **Step 1: Write failing dataset tests**

Require:

```text
camera_names == ["camera_top"]
depth_encoding == "uint16_png_mm"
one depth PNG per frame
RGB/depth indices contiguous and equal
depth decode uses scale 0.001 m
```

- [x] **Step 2: Run RED dataset tests**

Use the existing real Isaac fixture only for legacy evidence; create the new fixture by the real smoke capture after code compiles. Unit tests for encoding use real arrays and file IO, not mocks.

- [x] **Step 3: Update raw capture**

Read RGB from policy observation and depth from the chest sensor. Save synchronized files and calibration metadata. Reject invalid RGB shape, depth shape/dtype, stale indexing, and low workspace valid ratio.

- [x] **Step 4: Update LeRobot export**

Export exactly one video feature:

```text
observation.images.camera_top
```

Depth stays outside the LeRobot model dataset and is referenced by the manifest.

- [x] **Step 5: Update validator**

Validate RGB, uint16 depth, scale, valid fraction, index alignment, state/action derivatives and terminal physical success.

- [x] **Step 6: Run pure tests and compile checks**

```bash
python -m unittest tests.vla.test_dataset_validator -v
python -m compileall -q scripts source tests
```

### Task 5: Update LingBot Training and Native Evaluation Contracts

**Files:**
- Modify: `configs/vla/robot_configs/berkeley_humanoid_lite.yaml`
- Modify: `configs/vla/berkeley_humanoid_lite_lingbot_v2_4x4090.yaml`
- Modify: `scripts/vla/check_feature_transform.py`
- Modify: `scripts/vla/eval_lingbot_v2.py`
- Modify: `tests/vla/test_robot_config.py`
- Modify: `tests/vla/test_lingbot_training_config.py`
- Modify: `tests/vla/test_lingbot_evaluation.py`

**Interfaces:**
- Produces: `data.cameras == ["camera_top"]`.
- Produces: WebSocket payload with one RGB image.
- Produces: Task 12 video with the single camera frame, not a three-panel montage.
- Produces: depth telemetry in closed-loop report without sending depth to LingBot.

- [x] **Step 1: Write failing single-camera evaluation tests**

Require one camera payload and report fields for depth quality/shadow telemetry. Ensure no wrist key is accepted as a required input.

- [x] **Step 2: Run RED tests**

Run robot config, training config and evaluation tests.

- [x] **Step 3: Update robot/training configs**

Remove both wrist names. Keep action/state mappings, FSDP2, 224 image size and empty `align_params` unchanged.

- [x] **Step 4: Update FeatureTransform check and native sidecar**

Build `FeatureTransform` with one camera and verify the model derives `num_images=1`. Do not modify upstream LingBot source unless a real one-camera failure proves it necessary.

- [x] **Step 5: Update closed loop**

Send one RGB image, keep state/language/action protocols unchanged, record depth telemetry locally, and render a one-panel video.

- [x] **Step 6: Run GREEN tests**

Require all focused tests to pass.

### Task 6: Execute Real C1–C2 Pilot Capture and Readback

**Outputs:**
- Create: `outputs/vla/datasets/raw_chest_rgbd_v1_pilot_v3`
- Create: `outputs/vla/datasets/lerobot_v3_chest_rgbd_v1_pilot`
- Create: `assets/norm_stats/berkeley_humanoid_lite_chest_rgbd_v1_pilot.json`

- [x] **Step 1: Capture 16 Reach and 16 Push successful episodes in real Isaac**

Use scripted expert, one environment and unique seed base. Run tasks in separate processes.

- [x] **Step 2: Validate all raw episodes**

Require 32 episodes, synchronized RGB/depth, valid state/action derivatives and physical success.

- [x] **Step 3: Export through official LeRobot writer**

Require one RGB video feature, 32 episodes and successful official reader readback.

- [x] **Step 4: Compute norm stats and manifests**

Record joint order, camera contract, sensor calibration and source tree hashes.

- [x] **Step 5: Run native FeatureTransform round trip**

Use `/data/kk/lingbot-vla-v2` and the new one-camera robot config.

### Task 7: Execute Real 4×4090 One-Camera Smoke Training

**Outputs:**
- Create: `outputs/vla/lingbot_v2/chest_rgbd_v1_smoke_20`
- Create: `outputs/vla/lingbot_v2/chest_rgbd_v1_smoke_100`

- [x] **Step 1: Verify GPUs are free and environment versions are correct**

Require four 24 GB GPUs, PyTorch 2.8 and required packages. Do not terminate unrelated processes.

- [x] **Step 2: Run preflight against official 6B base**

Require official checkpoint, Qwen tokenizer, one-camera dataset, robot config and norm stats.

- [x] **Step 3: Run 20 optimizer steps**

Require real forward/backward/AdamW/FSDP2 and checkpoint output.

- [x] **Step 4: Verify memory report**

Require each rank peak reserved ≤21.5 GiB and no depth/video teacher parameters in the active model.

- [x] **Step 5: Run to 100 steps and resume to 105**

Require checkpoint restoration and optimizer/scheduler continuity evidence.

- [x] **Step 6: Run held-out/open-loop and overfit checks**

Do not treat open-loop MAE as the C5 acceptance gate.

### Task 8: Collect Formal and Held-Out Chest RGB-D Data

**Outputs:**
- Create: `outputs/vla/datasets/raw_chest_rgbd_v1_formal_v2`
- Create: `outputs/vla/datasets/raw_chest_rgbd_v1_heldout_v2`
- Create: `outputs/vla/datasets/lerobot_v3_chest_rgbd_v1_formal`
- Create: `outputs/vla/datasets/lerobot_v3_chest_rgbd_v1_heldout`
- Create: `assets/norm_stats/berkeley_humanoid_lite_chest_rgbd_v1_formal.json`

- [x] **Step 1: Capture 128 Reach + 128 Push formal episodes**

Use the existing formal randomization envelope and a unique seed namespace.

- [x] **Step 2: Capture 16 Reach + 16 Push held-out episodes**

Use wider heldout randomization and a disjoint seed namespace.

- [x] **Step 3: Validate train and held-out**

Require exact episode counts, no source-id overlap and a frozen camera calibration hash.

- [x] **Step 4: Export both LeRobot datasets and read them back**

Require one-camera schema and exact counts.

- [x] **Step 5: Compute formal norm stats**

Use training data only; never include held-out frames.

### Task 9: Train the Formal 1000-Step One-Camera Model

**Output:**
- Create: `outputs/vla/lingbot_v2/chest_rgbd_v1_formal_1000`

- [x] **Step 1: Run immutable preflight**

Verify official base origin, 256 train episodes, formal norm stats, one camera, four GPUs and empty output.

- [x] **Step 2: Train 1000 optimizer steps**

Use the same optimizer, batch, action-only and FSDP settings as tier-2.

- [x] **Step 3: Validate checkpoint and memory**

Require global step 1000 HF checkpoint, DCP state, run manifest and per-rank memory evidence.

- [x] **Step 4: Run held-out open-loop metrics and golden batch**

Save one-camera golden inputs for later RLinf parity.

### Task 10: Execute C5 Task 12 Closed-Loop Gate

**Output:**
- Create: `outputs/vla/lingbot_v2/chest_rgbd_v1_formal_1000/task12`

- [x] **Step 1: Start the real LingBot native policy sidecar**

Use PyTorch 2.8, the step-1000 checkpoint, one-camera robot config and formal norm stats.

- [x] **Step 2: Run 16 held-out Reach episodes**

Use `--seed-base 50000`, producing seeds `50000–50015`. Save metrics plus all success/failure videos.

- [x] **Step 3: Run 16 held-out Push episodes**

Use the same `--seed-base 50000`, producing seeds `1050000–1050015`. Save metrics plus all
success/failure videos.

- [x] **Step 4: Aggregate the unchanged C5 gates**

Require Reach ≥80% and Push ≥60%. Include action clips, latency and depth telemetry.

- [x] **Step 5: If the gate fails but improves, extend only training to 2520 steps**

Resume the same formal run and data; do not change camera, dataset, optimizer or held-out seeds. Re-run Steps 1–4 using the step-2520 checkpoint.

- [x] **Step 6: Record the C5 decision**

If both tasks pass, mark RLinf unblocked. Otherwise record exact evidence and keep RLinf blocked.

Decision: step 2520 reached Reach 8/16 (50.0%) and Push 13/16 (81.25%). Push passed; Reach failed the
80% gate. C5 is failed and RLinf remains blocked.

### Task 11: Final Verification Through C5

**Files:**
- Modify: `docs/plans/berkeley_chest_rgbd_vla_execution_plan.md` checkbox states
- Modify: `docs/design/berkeley_humanoid_lite_vla_rlinf_design.md` with the camera-contract execution record

- [x] **Step 1: Run the full VLA unit suite**

```bash
python -m unittest discover -s tests/vla -v
```

- [x] **Step 2: Compile Python**

```bash
python -m compileall -q scripts source tests
```

- [x] **Step 3: Verify no runtime wrist-camera hardcoding remains**

Search source/config/tests while excluding historical documents and immutable outputs.

- [x] **Step 4: Verify every required real artifact**

Check camera inspection, pilot/formal/heldout manifests, norm stats, memory reports, checkpoint, Task 12 metrics and videos.

- [x] **Step 5: Report exact commands, results and omissions**

Do not claim C5 success unless fresh Task 12 metrics satisfy both thresholds.

## Verification Record

- Pure Python/LingBot tests: 57 passed under Python 3.12.13/PyTorch 2.8.0.
- Isaac-dependent tests: 17 passed in four independent real Isaac Sim 5.1 processes. A single
  `unittest discover` process cannot safely create and tear down four module-level `SimulationApp` instances, so the
  same modules were run separately rather than treating an Isaac lifecycle hang as a functional result.
- `python -m compileall -q scripts source tests`: passed in the validated Python 3.11 Isaac container.
- Runtime wrist-camera search: no source/script/config reference remains; the only matches are negative/rejection tests.
- Calibration: four profiles × 25 seeds, 100/100 passed.
- Datasets: pilot 32, formal 256, held-out 32; one RGB feature and synchronized depth sidecar.
- Step-2520 checkpoint: DCP model/optimizer present; HF checkpoint has three non-empty shards totaling
  12,452,772,206 bytes.
- Memory gate: four ranks, each peak reserved 17,284,726,784 bytes, status passed.
- Open-loop: 32 held-out episodes and non-empty golden batch at steps 1000 and 2520.
- Final Task 12: 32 episode reports and 32 non-empty H.264 224×224 videos verified with FFprobe.
- Omitted by gate: RLinf integration and training were not started because Reach did not satisfy C5.
- Git was not used.
