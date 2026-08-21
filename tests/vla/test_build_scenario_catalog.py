from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

import scripts.vla.build_scenario_catalog as scenario_catalog
from scripts.vla.build_scenario_catalog import (
    classify_event,
    compile_scenario,
    load_mapping,
    parse_ego4d_fho,
    parse_ego4d_goalstep,
    parse_egoexo_keystep,
    partition_events,
    run_pipeline,
)

parse_taco_root = getattr(
    scenario_catalog,
    "parse_taco_root",
    lambda *_args, **_kwargs: pytest.fail("parse_taco_root is not implemented"),
)


MAPPING = Path("configs/vla/ego_semantic_mapping_v1.json")
FIXTURES = Path("tests/vla/fixtures")


def _write_npy_shape(path, shape):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = repr({"descr": "<f4", "fortran_order": False, "shape": shape})
    padding = 16 - ((10 + len(header) + 1) % 16)
    payload = (header + " " * padding + "\n").encode("latin1")
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(payload)) + payload)


def _write_taco_root(tmp_path):
    fixture = json.loads((FIXTURES / "taco_sequences_minimal.json").read_text())
    root = tmp_path / "taco"
    lists = root / "instructions" / "data_lists"
    lists.mkdir(parents=True)
    for name in (
        "v1_overall_data_sequences.txt",
        "v1_egocentric_data_available_sequences.txt",
        "v1_overall_data_train_test_split.txt",
    ):
        (lists / name).write_text("\n".join(fixture[name]) + "\n", encoding="utf-8")
    for source_uid, frames in fixture["object_pose_frames"].items():
        sequence = root / "object_poses" / source_uid
        _write_npy_shape(sequence / "tool_001.npy", (frames, 4, 4))
        _write_npy_shape(sequence / "target_002.npy", (frames, 4, 4))
    return root


def test_checked_in_mapping_is_v1_and_unknown_version_is_rejected(tmp_path):
    mapping = load_mapping(MAPPING)
    assert mapping["version"] == "berkeley_ego_semantics_v1"
    assert set(mapping["supported_verbs"]) == {"reach", "push"}

    invalid = dict(mapping)
    invalid["version"] = "berkeley_ego_semantics_v2"
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps(invalid), encoding="utf-8")
    with pytest.raises(ValueError, match="mapping version"):
        load_mapping(path)


def test_official_ego4d_fho_shape_becomes_canonical_push_event():
    document = {
        "version": "v2.0",
        "videos": [
            {
                "video_uid": "video-1",
                "annotated_intervals": [
                    {
                        "clip_id": "clip-1",
                        "narrated_actions": [
                            {
                                "uid": "action-1",
                                "narration_annotation_uid": "annotation-1",
                                "start_sec": 12.4,
                                "end_sec": 14.85,
                                "structured_verb": "push",
                                "narration_text": "#C pushes the red cup to the marker",
                                "is_valid_action": True,
                                "is_rejected": False,
                                "is_invalid_annotation": False,
                            }
                        ],
                    }
                ],
            }
        ],
    }
    source = {"source": "ego4d", "dataset_version": "v2.0", "license_ref": "license:ego4d:v2"}

    events = parse_ego4d_fho(document, source, load_mapping(MAPPING))

    assert events == [
        {
            "event_id": "ego4d:video-1:action-1",
            "source": "ego4d",
            "source_uid": "video-1",
            "split_group": "video-1",
            "start_s": 12.4,
            "end_s": 14.85,
            "verb_raw": "push",
            "verb_canonical": "push",
            "object_raw": "cup",
            "object_canonical": "cylindrical_container",
            "goal_text": "push the cup to the target region",
            "preconditions": ["object_on_table", "target_visible"],
            "postconditions": ["object_in_target_region"],
            "hand_object_contact": True,
            "confidence": None,
            "license_ref": "license:ego4d:v2",
            "source_valid": True,
        }
    ]


def test_ego4d_fho_uses_action_uid_and_position_instead_of_shared_narration_uid():
    actions = [
        {"uid": "action-1", "narration_annotation_uid": "narration-1"},
        {"uid": "action-2", "narration_annotation_uid": "narration-1"},
        {"narration_annotation_uid": "narration-1"},
        {"narration_annotation_uid": "narration-1"},
    ]
    for index, action in enumerate(actions):
        action.update(
            start_sec=float(index),
            end_sec=float(index + 1),
            narration_text="#C reaches for the cup",
            is_valid_action=True,
        )
    document = {
        "videos": [
            {
                "video_uid": "video-1",
                "annotated_intervals": [{"narrated_actions": actions}],
            }
        ]
    }
    source = {"source": "ego4d", "dataset_version": "v2.0", "license_ref": "license:ego4d:v2"}

    events = parse_ego4d_fho(document, source, load_mapping(MAPPING))

    assert [event["event_id"] for event in events] == [
        "ego4d:video-1:action-1",
        "ego4d:video-1:action-2",
        "ego4d:video-1:0:2",
        "ego4d:video-1:0:3",
    ]


def test_official_egoexo_keystep_shape_becomes_canonical_reach_event():
    document = {
        "annotations": {
            "take-1": {
                "take_uid": "take-1",
                "take_name": "lab_take_1",
                "scenario": "Move objects",
                "annotation_meta": {"annotation_uid": "annotation-take-1"},
                "segments": [
                    {
                        "start_time": 1.0,
                        "end_time": 2.5,
                        "step_id": 3,
                        "step_unique_id": 900,
                        "step_name": "Reach for wooden block",
                        "step_description": "Reach for the blue wooden block",
                        "is_essential": True,
                    }
                ],
            }
        },
        "taxonomy": {},
        "vocabulary": {"900": "Reach for wooden block"},
    }
    source = {
        "source": "egoexo4d",
        "dataset_version": "2026-release",
        "license_ref": "license:egoexo4d:2026",
    }

    events = parse_egoexo_keystep(document, source, load_mapping(MAPPING))

    assert events[0]["event_id"] == "egoexo4d:take-1:annotation-take-1:900:0"
    assert events[0]["source_uid"] == "take-1"
    assert events[0]["split_group"] == "take-1"
    assert events[0]["start_s"] == 1.0
    assert events[0]["end_s"] == 2.5
    assert events[0]["verb_canonical"] == "reach"
    assert events[0]["object_raw"] == "wooden block"
    assert events[0]["object_canonical"] == "rigid_block"
    assert events[0]["confidence"] is None
    assert events[0]["license_ref"] == "license:egoexo4d:2026"


def test_official_ego4d_goalstep_shape_uses_leaf_substeps_only():
    document = [
        {
            "video_uid": "goal-video-1",
            "start_time": 0.0,
            "end_time": 20.0,
            "goal_description": "Move the block",
            "is_procedural": True,
            "segments": [
                {
                    "start_time": 1.0,
                    "end_time": 10.0,
                    "step_description": "Move object",
                    "is_procedural": True,
                    "is_relevant": "essential",
                    "segments": [
                        {
                            "start_time": 2.0,
                            "end_time": 4.0,
                            "step_description": "Push wooden block",
                            "step_category": "Move object: Push block",
                            "is_procedural": True,
                            "is_relevant": "essential",
                        }
                    ],
                }
            ],
        }
    ]
    source = {"source": "ego4d", "dataset_version": "v2.1", "license_ref": "license:goalstep"}

    events = parse_ego4d_goalstep(document, source, load_mapping(MAPPING))

    assert len(events) == 1
    assert events[0]["event_id"] == "ego4d:goal-video-1:goalstep:0.0.0"
    assert events[0]["start_s"] == 2.0
    assert events[0]["end_s"] == 4.0
    assert events[0]["verb_canonical"] == "push"
    assert events[0]["object_canonical"] == "rigid_block"
    assert events[0]["split_group"] == "goal-video-1"


def test_ego4d_goalstep_v2_1_accepts_official_videos_wrapper():
    document = {
        "version": "1.0",
        "split": "train",
        "videos": [
            {
                "video_uid": "goal-video-1",
                "goal_description": "Move the block",
                "is_procedural": True,
                "segments": [
                    {
                        "start_time": 2.0,
                        "end_time": 4.0,
                        "step_description": "Push wooden block",
                        "step_category": "Move object: Push block",
                        "is_procedural": True,
                        "is_relevant": "essential",
                    }
                ],
            }
        ],
    }
    source = {"source": "ego4d", "dataset_version": "v2.1", "license_ref": "license:goalstep"}

    events = parse_ego4d_goalstep(document, source, load_mapping(MAPPING))

    assert len(events) == 1
    assert events[0]["event_id"] == "ego4d:goal-video-1:goalstep:0.0"
    assert events[0]["verb_canonical"] == "push"


@pytest.mark.parametrize(
    "parser,document",
    [(parse_ego4d_fho, {"videos": {}}), (parse_egoexo_keystep, {"annotations": []})],
)
def test_parsers_reject_unknown_container_shapes(parser, document):
    source_name = "ego4d" if parser is parse_ego4d_fho else "egoexo4d"
    source = {"source": source_name, "dataset_version": "v1", "license_ref": f"license:{source_name}"}
    with pytest.raises(ValueError, match="must be"):
        parser(document, source, load_mapping(MAPPING))


def test_parsers_reject_non_finite_or_reversed_time_ranges():
    document = {
        "annotations": {
            "take-1": {
                "take_uid": "take-1",
                "annotation_meta": {"annotation_uid": "ann"},
                "segments": [
                    {
                        "start_time": 2.0,
                        "end_time": 1.0,
                        "step_unique_id": 1,
                        "step_name": "Reach for cup",
                    }
                ],
            }
        }
    }
    source = {"source": "egoexo4d", "dataset_version": "v1", "license_ref": "license:egoexo"}
    with pytest.raises(ValueError, match="time range"):
        parse_egoexo_keystep(document, source, load_mapping(MAPPING))


def test_taco_root_preserves_real_triplet_order_split_and_pose_duration(tmp_path):
    root = _write_taco_root(tmp_path)
    source = {"source": "taco", "dataset_version": "v1", "license_ref": "license:taco:v1"}

    events = parse_taco_root(root, source, load_mapping(MAPPING))

    assert [(event["verb_raw"], event["tool_raw"], event["target_raw"]) for event in events] == [
        ("cut", "knife", "cutting board"),
        ("stir", "spoon", "bowl"),
    ]
    assert events[0]["source_uid"] == "(cut, knife, cutting board)/20231006_001"
    assert events[0]["split_group"] == events[0]["source_uid"]
    assert events[0]["official_split"] == "train"
    assert events[0]["start_s"] == 0.0
    assert events[0]["end_s"] == 3.0
    assert events[0]["event_id"].startswith("taco:")
    assert events[0]["event_id"].endswith(":sequence")


def test_taco_root_fails_closed_on_missing_split_or_pose_mismatch(tmp_path):
    root = _write_taco_root(tmp_path)
    split_path = root / "instructions/data_lists/v1_overall_data_train_test_split.txt"
    split_path.write_text("20231006_001,train\n", encoding="utf-8")
    source = {"source": "taco", "dataset_version": "v1", "license_ref": "license:taco:v1"}
    with pytest.raises(ValueError, match="split"):
        parse_taco_root(root, source, load_mapping(MAPPING))

    root = _write_taco_root(tmp_path / "second")
    _write_npy_shape(
        root / "object_poses/(cut, knife, cutting board)/20231006_001/target_002.npy",
        (91, 4, 4),
    )
    with pytest.raises(ValueError, match="frame count"):
        parse_taco_root(root, source, load_mapping(MAPPING))


def _event(**overrides):
    value = {
        "event_id": "ego4d:video-1:ann-1",
        "source": "ego4d",
        "source_uid": "video-1",
        "split_group": "video-1",
        "start_s": 1.0,
        "end_s": 2.0,
        "verb_raw": "push",
        "verb_canonical": "push",
        "object_raw": "cup",
        "object_canonical": "cylindrical_container",
        "goal_text": "push the cup to the target region",
        "preconditions": ["object_on_table", "target_visible"],
        "postconditions": ["object_in_target_region"],
        "hand_object_contact": True,
        "confidence": None,
        "license_ref": "license:ego4d:v2",
        "source_valid": True,
    }
    value.update(overrides)
    return value


def test_feasibility_accepts_only_supported_reach_and_push_events():
    mapping = load_mapping(MAPPING)
    assert classify_event(_event(), mapping) == (True, None)
    assert classify_event(
        _event(
            verb_raw="reach",
            verb_canonical="reach",
            object_raw="block",
            object_canonical="rigid_block",
        ),
        mapping,
    ) == (True, None)


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"source_valid": False}, "source_invalid"),
        ({"verb_raw": "pick up", "verb_canonical": None}, "requires_grasp"),
        ({"verb_raw": "cut", "verb_canonical": None}, "requires_tool"),
        ({"verb_raw": "pour", "verb_canonical": None}, "unsupported_liquid"),
        ({"verb_raw": "open", "verb_canonical": None}, "unsupported_articulation"),
        (
            {"object_raw": "cloth", "object_canonical": None, "goal_text": "push the cloth"},
            "unsupported_deformable",
        ),
        ({"verb_raw": "look", "verb_canonical": None}, "unknown_verb"),
        ({"object_raw": None, "object_canonical": None}, "unknown_object"),
    ],
)
def test_feasibility_rejects_unsupported_or_unknown_events(changes, reason):
    assert classify_event(_event(**changes), load_mapping(MAPPING)) == (False, reason)


def test_scenario_compiler_is_deterministic_and_preserves_group_provenance():
    event = _event()
    mapping = load_mapping(MAPPING)
    first = compile_scenario(event, mapping)
    second = compile_scenario(event, mapping)

    assert first == second
    assert first["scenario_id"].startswith("push_cylinder_")
    assert first["task_family"] == "push"
    assert first["objects"][0]["asset_family"] == "cylinder"
    assert first["success"] == {"type": "object_in_region", "tolerance_m": 0.06, "hold_steps": 5}
    assert first["provenance"]["source_event_ids"] == [event["event_id"]]
    assert first["provenance"]["split_group"] == "video-1"


def test_partition_records_rejection_reason_and_rejects_duplicate_event_ids():
    accepted, rejected, scenarios = partition_events(
        [
            _event(),
            _event(
                event_id="ego4d:video-2:ann-2",
                source_uid="video-2",
                split_group="video-2",
                verb_raw="pick up",
                verb_canonical=None,
            ),
        ],
        load_mapping(MAPPING),
    )
    assert len(accepted) == 1
    assert len(scenarios) == 1
    assert rejected[0]["rejection_reason"] == "requires_grasp"

    with pytest.raises(ValueError, match="duplicate event_id"):
        partition_events([_event(), _event()], load_mapping(MAPPING))


def _write_source_record(tmp_path, source, *, missing=None, dataset_version="v2.0", benchmarks=None):
    license_dir = tmp_path / "licenses"
    license_dir.mkdir(exist_ok=True)
    license_path = license_dir / f"{source}-2026-08-16.html"
    license_path.write_text(f"approved test license snapshot for {source}", encoding="utf-8")
    value = {
        "source": source,
        "dataset_version": dataset_version,
        "license_snapshot": str(license_path.relative_to(tmp_path)),
        "downloaded_at_utc": "2026-08-16T00:00:00Z",
        "benchmarks": benchmarks
        or (["FHO", "goalstep"] if source == "ego4d" else ["keystep", "relations", "taskgraph"]),
        "splits": ["train", "val"],
        "cli_version": "ego4d 1.7.1",
    }
    if missing:
        value.pop(missing)
    path = tmp_path / f"{source}_source_record.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _write_pipeline_inputs(tmp_path):
    ego4d = tmp_path / "fho_main.json"
    ego4d.write_text(
        json.dumps(
            {
                "version": "v2.0",
                "videos": [
                    {
                        "video_uid": "video-push",
                        "annotated_intervals": [
                            {
                                "narrated_actions": [
                                    {
                                        "narration_annotation_uid": "push-1",
                                        "start_sec": 1.0,
                                        "end_sec": 2.0,
                                        "structured_verb": "push",
                                        "narration_text": "push the cup",
                                        "is_valid_action": True,
                                    },
                                    {
                                        "narration_annotation_uid": "grasp-1",
                                        "start_sec": 3.0,
                                        "end_sec": 4.0,
                                        "structured_verb": "pick up",
                                        "narration_text": "pick up the cup",
                                        "is_valid_action": True,
                                    },
                                ]
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    egoexo = tmp_path / "keystep.json"
    egoexo.write_text(
        json.dumps(
            {
                "annotations": {
                    "take-reach": {
                        "take_uid": "take-reach",
                        "annotation_meta": {"annotation_uid": "take-ann"},
                        "segments": [
                            {
                                "start_time": 5.0,
                                "end_time": 6.0,
                                "step_unique_id": 42,
                                "step_name": "Reach for wooden block",
                            }
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return ego4d, egoexo


def _write_goalstep_input(tmp_path):
    path = tmp_path / "goalstep_train.json"
    path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "split": "train",
                "videos": [
                    {
                        "video_uid": "goal-video",
                        "is_procedural": True,
                        "goal_description": "Move a block",
                        "segments": [
                            {
                                "start_time": 1.0,
                                "end_time": 2.0,
                                "step_description": "Push wooden block",
                                "is_procedural": True,
                                "is_relevant": "essential",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_pipeline_atomically_writes_sorted_outputs_uids_and_hash_report(tmp_path):
    ego4d, egoexo = _write_pipeline_inputs(tmp_path)
    output = tmp_path / "derived"

    report = run_pipeline(
        ego4d_fho=ego4d,
        egoexo_keystep=egoexo,
        source_record_paths=[
            _write_source_record(tmp_path, "ego4d"),
            _write_source_record(tmp_path, "egoexo4d"),
        ],
        mapping_path=MAPPING,
        output_dir=output,
    )

    assert report["counts"] == {
        "canonical_events": 3,
        "accepted_events": 2,
        "rejected_events": 1,
        "scenarios": 2,
        "by_source": {"ego4d": 2, "egoexo4d": 1},
        "by_task": {"push": 1, "reach": 1},
        "by_rejection_reason": {"requires_grasp": 1},
    }
    assert (output / "ego4d_video_uids.txt").read_text() == "video-push\n"
    assert (output / "egoexo_take_uids.txt").read_text() == "take-reach\n"
    scenarios = [json.loads(line) for line in (output / "scenario_catalog.jsonl").read_text().splitlines()]
    assert [row["task_family"] for row in scenarios] == ["push", "reach"]
    for name, expected_hash in report["output_sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == expected_hash
    assert json.loads((output / "processing_report.json").read_text()) == report


def test_pipeline_accepts_goalstep_as_a_first_class_ego4d_input(tmp_path):
    output = tmp_path / "goalstep-output"
    goalstep = _write_goalstep_input(tmp_path)
    report = run_pipeline(
        ego4d_fho=None,
        egoexo_keystep=None,
        ego4d_goalstep=goalstep,
        source_record_paths=[_write_source_record(tmp_path, "ego4d")],
        mapping_path=MAPPING,
        output_dir=output,
    )

    assert report["counts"]["canonical_events"] == 1
    assert report["counts"]["scenarios"] == 1
    assert report["input_metadata"][str(goalstep.resolve())] == {
        "kind": "ego4d_goalstep",
        "annotation_version": "1.0",
        "official_split": "train",
    }
    assert (output / "ego4d_video_uids.txt").read_text() == "goal-video\n"


def test_pipeline_processes_taco_root_and_writes_taco_uid_output(tmp_path):
    output = tmp_path / "taco-output"
    report = run_pipeline(
        ego4d_fho=None,
        ego4d_goalstep=None,
        egoexo_keystep=None,
        taco_root=_write_taco_root(tmp_path),
        source_record_paths=[
            _write_source_record(
                tmp_path,
                "taco",
                dataset_version="v1",
                benchmarks=["sequence_lists", "object_poses"],
            )
        ],
        mapping_path=MAPPING,
        output_dir=output,
    )

    assert report["counts"] == {
        "canonical_events": 2,
        "accepted_events": 0,
        "rejected_events": 2,
        "scenarios": 0,
        "by_source": {"taco": 2},
        "by_task": {},
        "by_rejection_reason": {"requires_tool": 1, "unknown_verb": 1},
    }
    assert (output / "taco_sequence_uids.txt").read_text() == ""
    assert report["input_metadata"][str((tmp_path / "taco").resolve())] == {
        "kind": "taco_v1_root",
        "egocentric_sequences": 2,
    }


def test_ego4d_release_and_component_versions_may_differ(tmp_path):
    ego4d, _ = _write_pipeline_inputs(tmp_path)
    report = run_pipeline(
        ego4d_fho=ego4d,
        egoexo_keystep=None,
        source_record_paths=[_write_source_record(tmp_path, "ego4d", dataset_version="v2.1")],
        mapping_path=MAPPING,
        output_dir=tmp_path / "mixed-version-output",
    )
    assert report["source_records"]["ego4d"]["dataset_version"] == "v2.1"
    assert report["input_metadata"][str(ego4d.resolve())] == {
        "kind": "ego4d_fho",
        "annotation_version": "v2.0",
    }


def test_source_record_must_declare_each_processed_benchmark(tmp_path):
    with pytest.raises(ValueError, match="goalstep"):
        run_pipeline(
            ego4d_fho=None,
            ego4d_goalstep=_write_goalstep_input(tmp_path),
            egoexo_keystep=None,
            source_record_paths=[_write_source_record(tmp_path, "ego4d", benchmarks=["FHO"])],
            mapping_path=MAPPING,
            output_dir=tmp_path / "missing-benchmark-output",
        )


def test_pipeline_requires_complete_matching_source_records_and_new_output(tmp_path):
    ego4d, _ = _write_pipeline_inputs(tmp_path)
    with pytest.raises(ValueError, match="downloaded_at_utc"):
        run_pipeline(
            ego4d_fho=ego4d,
            egoexo_keystep=None,
            source_record_paths=[_write_source_record(tmp_path, "ego4d", missing="downloaded_at_utc")],
            mapping_path=MAPPING,
            output_dir=tmp_path / "missing-record-output",
        )

    output = tmp_path / "existing"
    output.mkdir()
    (output / "keep.txt").write_text("user data", encoding="utf-8")
    with pytest.raises(FileExistsError, match="output directory"):
        run_pipeline(
            ego4d_fho=ego4d,
            egoexo_keystep=None,
            source_record_paths=[_write_source_record(tmp_path, "ego4d")],
            mapping_path=MAPPING,
            output_dir=output,
        )
    assert (output / "keep.txt").read_text() == "user data"


def test_pipeline_rejects_credentials_in_source_records(tmp_path):
    ego4d, _ = _write_pipeline_inputs(tmp_path)
    source_path = _write_source_record(tmp_path, "ego4d")
    source = json.loads(source_path.read_text())
    source["aws_secret_access_key"] = "must-not-enter-a-manifest"
    source_path.write_text(json.dumps(source), encoding="utf-8")

    with pytest.raises(ValueError, match="credential"):
        run_pipeline(
            ego4d_fho=ego4d,
            egoexo_keystep=None,
            source_record_paths=[source_path],
            mapping_path=MAPPING,
            output_dir=tmp_path / "credential-output",
        )


def test_cli_processes_official_schema_inputs(tmp_path):
    ego4d, egoexo = _write_pipeline_inputs(tmp_path)
    output = tmp_path / "cli-output"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/vla/build_scenario_catalog.py",
            "--ego4d-fho",
            str(ego4d),
            "--ego4d-goalstep",
            str(_write_goalstep_input(tmp_path)),
            "--egoexo-keystep",
            str(egoexo),
            "--source-record",
            str(_write_source_record(tmp_path, "ego4d")),
            "--source-record",
            str(_write_source_record(tmp_path, "egoexo4d")),
            "--mapping",
            str(MAPPING),
            "--output-dir",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["scenarios"] == 3
    assert (output / "processing_report.json").is_file()


def test_cli_processes_taco_root(tmp_path):
    output = tmp_path / "taco-cli-output"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/vla/build_scenario_catalog.py",
            "--taco-root",
            str(_write_taco_root(tmp_path)),
            "--source-record",
            str(
                _write_source_record(
                    tmp_path,
                    "taco",
                    dataset_version="v1",
                    benchmarks=["sequence_lists", "object_poses"],
                )
            ),
            "--mapping",
            str(MAPPING),
            "--output-dir",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["canonical_events"] == 2
    assert (output / "taco_sequence_uids.txt").is_file()
