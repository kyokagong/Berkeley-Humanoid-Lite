# Task 12 Success Videos Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Save MP4 files for successful Task 12 closed-loop episodes and generate them through a real 16 + 16 LingBot/Isaac rerun.

**Architecture:** Extend the existing `closed-loop` command with one optional success-video root. A small pure path-selection function keeps success and failure paths mutually exclusive; the existing in-memory frame capture and imageio writer remain the only encoding path.

**Tech Stack:** Python 3.11+, `argparse`, `pathlib`, `unittest`, imageio/FFmpeg, Isaac Sim 5.1, native LingBot-VLA-v2 with PyTorch 2.8.

## Global Constraints

- Do not alter checkpoint loading, sampler seeding, task randomization, success predicates, action safety, chunk size 50, execution horizon 5, or 20 Hz control.
- Preserve existing behavior when `--success-video-dir` is omitted.
- Do not overwrite the original Task 12 reports.
- Use real LingBot and Isaac execution; no mock policy or simulator.
- Do not modify RLinf and do not use git.

---

### Task 1: Add optional success-video output

**Files:**
- Modify: `tests/vla/test_lingbot_evaluation.py`
- Modify: `scripts/vla/eval_lingbot_v2.py`

**Interfaces:**
- Produces: `episode_video_paths(success, success_video_dir, failure_video_dir, task, episode_index, seed, outcome) -> tuple[Path | None, Path | None]`
- Produces: optional CLI argument `--success-video-dir PATH`
- Produces: per-episode report keys `success_video` and existing `failure_video`

- [x] **Step 1: Write the failing unit test**

Add `episode_video_paths` to the import list and add:

```python
def test_episode_video_paths_keep_success_and_failure_outputs_separate(self):
    success_path, failure_path = episode_video_paths(
        success=True,
        success_video_dir=Path("success"),
        failure_video_dir=Path("failure"),
        task="push",
        episode_index=5,
        seed=1050005,
        outcome="success",
    )
    self.assertEqual(
        success_path,
        Path("success/push/episode_005_seed_1050005_success.mp4"),
    )
    self.assertIsNone(failure_path)

    success_path, failure_path = episode_video_paths(
        success=False,
        success_video_dir=Path("success"),
        failure_video_dir=Path("failure"),
        task="reach",
        episode_index=1,
        seed=50001,
        outcome="time_out",
    )
    self.assertIsNone(success_path)
    self.assertEqual(
        failure_path,
        Path("failure/reach/episode_001_seed_50001_time_out.mp4"),
    )

    success_path, failure_path = episode_video_paths(
        success=True,
        success_video_dir=None,
        failure_video_dir=Path("failure"),
        task="reach",
        episode_index=0,
        seed=50000,
        outcome="success",
    )
    self.assertIsNone(success_path)
    self.assertIsNone(failure_path)
```

- [x] **Step 2: Run the focused test and verify RED**

Run:

```bash
/data/miniconda3/envs/lingbotvla/bin/python -m unittest -v \
  tests.vla.test_lingbot_evaluation.LingBotEvaluationTest.test_episode_video_paths_keep_success_and_failure_outputs_separate
```

Expected: import failure because `episode_video_paths` does not exist.

- [x] **Step 3: Implement the minimal path selection and writer reuse**

Add the exact pure function next to the existing video writer:

```python
def episode_video_paths(
    *,
    success: bool,
    success_video_dir: Path | None,
    failure_video_dir: Path,
    task: str,
    episode_index: int,
    seed: int,
    outcome: str,
) -> tuple[Path | None, Path | None]:
    if success:
        path = None if success_video_dir is None else (
            success_video_dir / task / f"episode_{episode_index:03d}_seed_{seed}_success.mp4"
        )
        return path, None
    return None, failure_video_dir / task / f"episode_{episode_index:03d}_seed_{seed}_{outcome}.mp4"
```

Rename `_write_failure_video` to `_write_video` and change only the empty-frame error text to
`"cannot write an empty video"`. In `evaluate_closed_loop_task`, select the two paths with
`episode_video_paths`, write whichever one is non-null, and record both `success_video` and
`failure_video`. Add:

```python
closed_loop.add_argument("--success-video-dir", type=Path)
```

- [x] **Step 4: Run focused and full pure-Python tests**

Run:

```bash
/data/miniconda3/envs/lingbotvla/bin/python -m unittest -v tests.vla.test_lingbot_evaluation
/data/miniconda3/envs/lingbotvla/bin/python -m unittest -v \
  tests.vla.test_dataset_validator \
  tests.vla.test_hand_collision \
  tests.vla.test_lingbot_compatibility \
  tests.vla.test_lingbot_evaluation \
  tests.vla.test_lingbot_memory_report \
  tests.vla.test_lingbot_preflight \
  tests.vla.test_lingbot_training_config \
  tests.vla.test_robot_config \
  tests.vla.test_scripted_expert_contract
/data/miniconda3/envs/lingbotvla/bin/python -m compileall -q scripts source tests
```

Expected: all tests and compileall exit 0.

### Task 2: Generate real success videos

**Files:**
- Produce: `outputs/vla/lingbot_v2/formal_tier2_1000step_01/task12/success_videos/`
- Produce: `outputs/vla/lingbot_v2/formal_tier2_1000step_01/task12/success_video_rerun/reach_closed_loop_metrics.json`
- Produce: `outputs/vla/lingbot_v2/formal_tier2_1000step_01/task12/success_video_rerun/push_closed_loop_metrics.json`

**Interfaces:**
- Consumes: Task 1 `--success-video-dir`
- Consumes: step 1000 HF checkpoint and tier2 robot/norm configuration
- Produces: non-empty MP4 for every success in the rerun

- [x] **Step 1: Start the real native LingBot sidecar**

Use physical GPU 3, localhost port 8015, the step 1000 HF checkpoint, Qwen3-VL-4B, and
`berkeley_humanoid_lite_formal_tier2.json`. Wait for the `model_loaded` metadata.

- [x] **Step 2: Run Reach 16/16 in the Isaac container**

Run `closed-loop` with task `reach`, seed base 50000, heldout profile, the unchanged safety/control arguments,
`--success-video-dir .../task12/success_videos`, and a new failure/report root under
`task12/success_video_rerun/`.

- [x] **Step 3: Run Push 16/16 in the Isaac container**

Repeat Step 2 with task `push`; `capture_seed` must produce 1050000–1050015.

- [x] **Step 4: Stop the sidecar and audit every video**

Assert for both reports:

```python
for episode in report["episode_results"]:
    assert bool(episode["success_video"]) == episode["success"]
    assert bool(episode["failure_video"]) != episode["success"]
```

For every non-null path, assert the file exists, is non-empty, and imageio can decode the first frame. Assert
all `success_video` files are below `task12/success_videos/` and count them against the rerun success totals.

### Task 3: Record the execution result

**Files:**
- Modify: `docs/design/berkeley_humanoid_lite_vla_rlinf_design.md`
- Modify: `docs/superpowers/plans/2026-07-29-task12-success-videos.md`

**Interfaces:**
- Consumes: Task 2 reports and video audit
- Produces: exact success counts, seeds, paths, byte totals, and verification evidence

- [x] **Step 1: Append a concise success-video subsection**

Document the new optional CLI behavior, exact rerun seeds, resulting success-video paths/count/bytes, and state
that this rerun exists for visualization and does not replace the original gate report.

- [x] **Step 2: Mark all plan checkboxes complete**

Change completed `- [ ]` entries in this plan to `- [x]` only after the corresponding command exits 0.

- [x] **Step 3: Run final verification**

Run the focused/full tests and compileall again, verify all MP4 files decode, verify no sidecar/closed-loop process
remains, and scan both documents for placeholders or contradictory paths. Report the invalid combined-unittest
invocation only if it is run; do not count it as evidence.
