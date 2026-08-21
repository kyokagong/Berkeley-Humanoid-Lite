"""Real LeRobot corruption fixtures for the RLInf dataset validator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.vla.validate_dataset import validate_rlinf_lerobot_dataset

JOINT_NAMES = [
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


def _write_dataset(
    root: Path,
    *,
    fps: int = 20,
    swapped_action: bool = False,
    subthreshold_opposed_motion: bool = False,
    cross_joint_inertial_motion: bool = False,
) -> Path:
    from rlinf.data.lerobot_writer import LeRobotDatasetWriter

    shard = root / "rank_0" / "id_0"
    writer = LeRobotDatasetWriter()
    writer.create(
        repo_id=str(shard),
        robot_type="berkeley_humanoid_lite",
        fps=fps,
        image_shape=(224, 224, 3),
        state_dim=10,
        action_dim=10,
        image_writer_threads=1,
        image_writer_processes=0,
        has_intervene_flag=True,
        has_segment_id=True,
        image_dtype="video",
    )
    states = np.zeros((3, 10), dtype=np.float32)
    states[1:, 3] = 0.05
    if subthreshold_opposed_motion:
        states[1:, 3] = -0.002
    actions = states.copy()
    actions[0, 3] = 0.05
    if swapped_action:
        actions[0, 3] = -0.20
    if cross_joint_inertial_motion:
        states[1:, 0] = 0.001
        states[1:, 3] = -0.006
        actions[0, 0] = 0.08
        actions[0, 3] = 0.02
    frames = []
    for index in range(3):
        frames.append(
            {
                "image": np.full((224, 224, 3), 32 + 16 * index, dtype=np.uint8),
                "state": states[index],
                "actions": actions[index],
                "done": np.array([index == 2], dtype=bool),
                "is_success": np.array([index == 2], dtype=bool),
                "intervene_flag": np.array([False], dtype=bool),
                "segment_id": np.array([0], dtype=np.uint8),
                "task": "Reach the red target with the left hand.",
            }
        )
    writer.add_episode(frames)
    writer.finalize()
    registry = {
        "profile": "heldout",
        "splits": {"schema_smoke": [{"seed": 71000, "qualified": True}]},
    }
    registry_bytes = (json.dumps(registry, sort_keys=True) + "\n").encode()
    registry_path = root / "reach_seed_registry_v1.json"
    registry_path.write_bytes(registry_bytes)
    summary = {
        "passed": True,
        "split": "schema_smoke",
        "seed_registry": str(registry_path),
        "seed_registry_sha256": hashlib.sha256(registry_bytes).hexdigest(),
        "contract_sha256": "075b21d35ca1fa1e1da8f39bae0f6637c70a5daf4b8bd179dc953b458f6f5b00",
        "joint_order_sha256": hashlib.sha256(
            json.dumps(JOINT_NAMES, separators=(",", ":")).encode()
        ).hexdigest(),
        "joint_names": JOINT_NAMES,
        "episodes": [
            {
                "raw_episode_index": 0,
                "seed": 71000,
                "split": "schema_smoke",
                "side": "left",
                "target_color": "red",
                "template_id": "reach_selected_hand_v1",
                "task": "Reach the red target with the left hand.",
                "success": True,
                "failure": False,
                "timeout": False,
                "frame_count": 3,
                "fps": fps,
                "raw_shard": str(shard),
                "selected_for_successful_view": True,
                "joint_lower_rad": [-1.0] * 10,
                "joint_upper_rad": [1.0] * 10,
            }
        ],
        "errors": [],
    }
    (root / "collection_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return shard


def test_valid_three_frame_pulse_round_trip(tmp_path):
    root = tmp_path / "valid"
    _write_dataset(root)

    report = validate_rlinf_lerobot_dataset(
        root,
        expected_fps=20,
        expected_action_dim=10,
        expected_camera="image",
        strict_transition_alignment=True,
    )

    assert report["passed"] is True
    assert report["episode_count"] == 1
    assert report["total_frames"] == 3


def test_missing_video_fails_with_explicit_error(tmp_path):
    root = tmp_path / "missing"
    shard = _write_dataset(root)
    video = next(shard.glob("videos/**/*.mp4"))
    video.unlink()

    with pytest.raises(ValueError, match="video"):
        validate_rlinf_lerobot_dataset(root, strict_transition_alignment=True)


def test_swapped_action_fails_transition_alignment(tmp_path):
    root = tmp_path / "swapped"
    _write_dataset(root, swapped_action=True)

    with pytest.raises(ValueError, match="transition alignment"):
        validate_rlinf_lerobot_dataset(root, strict_transition_alignment=True)


def test_subthreshold_pd_settling_is_not_a_transition_misalignment(tmp_path):
    root = tmp_path / "subthreshold_settling"
    _write_dataset(root, subthreshold_opposed_motion=True)

    report = validate_rlinf_lerobot_dataset(root, strict_transition_alignment=True)

    assert report["episodes"][0]["subthreshold_opposed_transitions"] == 1


def test_weak_cross_joint_inertia_is_audited_without_false_misalignment(tmp_path):
    root = tmp_path / "cross_joint_inertia"
    _write_dataset(root, cross_joint_inertial_motion=True)

    report = validate_rlinf_lerobot_dataset(root, strict_transition_alignment=True)

    assert report["episodes"][0]["weakly_opposed_transitions"] == 1


def test_wrong_fps_fails(tmp_path):
    root = tmp_path / "wrong_fps"
    _write_dataset(root, fps=10)

    with pytest.raises(ValueError, match="fps"):
        validate_rlinf_lerobot_dataset(root, expected_fps=20)


def test_missing_real_joint_limits_fails(tmp_path):
    root = tmp_path / "missing_limits"
    _write_dataset(root)
    summary_path = root / "collection_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    del summary["episodes"][0]["joint_lower_rad"]
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="joint limits"):
        validate_rlinf_lerobot_dataset(root)
