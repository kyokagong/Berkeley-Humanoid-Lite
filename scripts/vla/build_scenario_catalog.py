#!/usr/bin/env python3
"""Build Berkeley Reach/Push scenarios from public human Ego annotations."""

import argparse
import ast
import hashlib
import json
import math
import re
import shutil
import struct
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path


MAPPING_VERSION = "berkeley_ego_semantics_v1"
SOURCE_RECORD_FIELDS = (
    "source",
    "dataset_version",
    "license_snapshot",
    "downloaded_at_utc",
    "benchmarks",
    "splits",
    "cli_version",
)
OUTPUT_NAMES = (
    "canonical_events.jsonl",
    "rejected_events.jsonl",
    "scenario_catalog.jsonl",
    "ego4d_video_uids.txt",
    "egoexo_take_uids.txt",
    "taco_sequence_uids.txt",
)
CREDENTIAL_KEY_PARTS = ("access_key", "credential", "password", "secret", "token")


def load_mapping(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("version") != MAPPING_VERSION:
        raise ValueError(f"mapping version must be {MAPPING_VERSION!r}")
    for key in ("supported_verbs", "rejection_verbs", "objects", "rejection_objects"):
        section = value.get(key)
        if not isinstance(section, dict) or not section:
            raise ValueError(f"mapping section {key!r} must be a non-empty object")
    return value


def _source_record(source_record: dict, expected_source: str) -> tuple[str, str]:
    if source_record.get("source") != expected_source:
        raise ValueError(f"source record must identify {expected_source!r}")
    for key in ("dataset_version", "license_ref"):
        if not isinstance(source_record.get(key), str) or not source_record[key].strip():
            raise ValueError(f"source record {key!r} must be a non-empty string")
    return source_record["dataset_version"], source_record["license_ref"]


def _clean_text(value: object) -> str:
    text = str(value or "").replace("#C", " ").replace("#c", " ").lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def _match(text: str, choices: dict, *, nested_aliases: bool) -> tuple[str | None, str | None]:
    candidates = []
    for name, config in choices.items():
        aliases = config.get("aliases", []) if nested_aliases else config
        candidates.extend((str(alias), str(name)) for alias in aliases)
    for alias, name in sorted(candidates, key=lambda row: (-len(row[0]), row[0], row[1])):
        normalized = _clean_text(alias)
        if re.search(rf"(?<![a-z0-9]){re.escape(normalized)}(?![a-z0-9])", text):
            return name, normalized
    return None, None


def _semantic_fields(verb_hint: object, text: object, mapping: dict) -> dict[str, object]:
    cleaned_hint = _clean_text(verb_hint)
    cleaned_text = _clean_text(text)
    verb_canonical, verb_raw = _match(cleaned_hint, mapping["supported_verbs"], nested_aliases=True)
    if verb_canonical is None:
        verb_canonical, verb_raw = _match(cleaned_text, mapping["supported_verbs"], nested_aliases=True)
    object_canonical, object_raw = _match(cleaned_text, mapping["objects"], nested_aliases=True)
    if verb_canonical == "push" and object_raw:
        goal_text = f"push the {object_raw} to the target region"
        preconditions = ["object_on_table", "target_visible"]
        postconditions = ["object_in_target_region"]
        hand_object_contact = True
    elif verb_canonical == "reach" and object_raw:
        goal_text = f"reach the {object_raw}"
        preconditions = ["target_visible"]
        postconditions = ["end_effector_near_object"]
        hand_object_contact = False
    else:
        goal_text = cleaned_text
        preconditions = []
        postconditions = []
        hand_object_contact = None
    return {
        "verb_raw": cleaned_hint or verb_raw or cleaned_text,
        "verb_canonical": verb_canonical,
        "object_raw": object_raw,
        "object_canonical": object_canonical,
        "goal_text": goal_text,
        "preconditions": preconditions,
        "postconditions": postconditions,
        "hand_object_contact": hand_object_contact,
    }


def _time_range(start: object, end: object, event_id: str) -> tuple[float, float]:
    try:
        start_s = float(start)
        end_s = float(end)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"event {event_id!r} time range must contain numbers") from exc
    if not math.isfinite(start_s) or not math.isfinite(end_s) or start_s < 0.0 or end_s <= start_s:
        raise ValueError(f"event {event_id!r} has invalid time range [{start_s}, {end_s}]")
    return start_s, end_s


def _canonical_event(
    *,
    event_id: str,
    source: str,
    source_uid: str,
    start: object,
    end: object,
    verb_hint: object,
    text: object,
    license_ref: str,
    source_valid: bool,
    mapping: dict,
) -> dict[str, object]:
    start_s, end_s = _time_range(start, end, event_id)
    return {
        "event_id": event_id,
        "source": source,
        "source_uid": source_uid,
        "split_group": source_uid,
        "start_s": start_s,
        "end_s": end_s,
        **_semantic_fields(verb_hint, text, mapping),
        "confidence": None,
        "license_ref": license_ref,
        "source_valid": source_valid,
    }


def parse_ego4d_fho(document: dict, source_record: dict, mapping: dict) -> list[dict]:
    _source_record(source_record, "ego4d")
    videos = document.get("videos")
    if not isinstance(videos, list):
        raise ValueError("Ego4D FHO 'videos' must be a list")
    events = []
    for video in videos:
        if not isinstance(video, dict) or not isinstance(video.get("annotated_intervals"), list):
            raise ValueError("each Ego4D video and its annotated_intervals must be objects/lists")
        video_uid = str(video.get("video_uid") or "")
        if not video_uid:
            raise ValueError("each Ego4D video_uid must be non-empty")
        for interval_index, interval in enumerate(video["annotated_intervals"]):
            actions = interval.get("narrated_actions") if isinstance(interval, dict) else None
            if not isinstance(actions, list):
                raise ValueError("each Ego4D narrated_actions value must be a list")
            for action_index, action in enumerate(actions):
                if not isinstance(action, dict):
                    raise ValueError("each Ego4D narrated action must be an object")
                action_uid = action.get("uid") or f"{interval_index}:{action_index}"
                event_id = f"ego4d:{video_uid}:{action_uid}"
                source_valid = bool(action.get("is_valid_action", True))
                source_valid &= not bool(action.get("is_rejected", False))
                source_valid &= not bool(action.get("is_invalid_annotation", False))
                events.append(
                    _canonical_event(
                        event_id=event_id,
                        source="ego4d",
                        source_uid=video_uid,
                        start=action.get("start_sec"),
                        end=action.get("end_sec"),
                        verb_hint=action.get("structured_verb") or action.get("freeform_verb"),
                        text=action.get("narration_text"),
                        license_ref=source_record["license_ref"],
                        source_valid=source_valid,
                        mapping=mapping,
                    )
                )
    return events


def parse_ego4d_goalstep(document: object, source_record: dict, mapping: dict) -> list[dict]:
    _source_record(source_record, "ego4d")
    goals = document.get("videos", document.get("annotations")) if isinstance(document, dict) else document
    if not isinstance(goals, list):
        raise ValueError("Ego4D GoalStep document must be a list or contain a videos/annotations list")
    events = []

    def visit(goal: dict, node: dict, path: tuple[int, ...], video_uid: str) -> None:
        children = node.get("segments", [])
        if not isinstance(children, list):
            raise ValueError("each Ego4D GoalStep segments value must be a list")
        if children:
            for child_index, child in enumerate(children):
                if not isinstance(child, dict):
                    raise ValueError("each Ego4D GoalStep segment must be an object")
                visit(goal, child, (*path, child_index), video_uid)
            return
        text = " ".join(
            str(value)
            for value in (
                node.get("step_description"),
                node.get("step_category"),
                goal.get("goal_description"),
            )
            if value
        )
        event_id = f"ego4d:{video_uid}:goalstep:{'.'.join(map(str, path))}"
        source_valid = bool(goal.get("is_procedural", True)) and bool(node.get("is_procedural", True))
        source_valid &= str(node.get("is_relevant", "essential")).lower() != "irrelevant"
        events.append(
            _canonical_event(
                event_id=event_id,
                source="ego4d",
                source_uid=video_uid,
                start=node.get("start_time"),
                end=node.get("end_time"),
                verb_hint=node.get("step_description") or node.get("step_category"),
                text=text,
                license_ref=source_record["license_ref"],
                source_valid=source_valid,
                mapping=mapping,
            )
        )

    for goal_index, goal in enumerate(goals):
        if not isinstance(goal, dict):
            raise ValueError("each Ego4D GoalStep goal must be an object")
        video_uid = str(goal.get("video_uid") or "")
        if not video_uid:
            raise ValueError("each Ego4D GoalStep video_uid must be non-empty")
        segments = goal.get("segments")
        if not isinstance(segments, list):
            raise ValueError("each Ego4D GoalStep goal segments value must be a list")
        for segment_index, segment in enumerate(segments):
            if not isinstance(segment, dict):
                raise ValueError("each Ego4D GoalStep segment must be an object")
            visit(goal, segment, (goal_index, segment_index), video_uid)
    return events


def parse_egoexo_keystep(document: dict, source_record: dict, mapping: dict) -> list[dict]:
    _source_record(source_record, "egoexo4d")
    annotations = document.get("annotations")
    if not isinstance(annotations, dict):
        raise ValueError("Ego-Exo4D keystep 'annotations' must be an object")
    events = []
    for annotation_key, annotation in annotations.items():
        if not isinstance(annotation, dict) or not isinstance(annotation.get("segments"), list):
            raise ValueError("each Ego-Exo4D annotation and its segments must be objects/lists")
        take_uid = str(annotation.get("take_uid") or annotation_key)
        annotation_meta = annotation.get("annotation_meta", {})
        if not isinstance(annotation_meta, dict):
            raise ValueError("Ego-Exo4D annotation_meta must be an object")
        annotation_uid = str(annotation_meta.get("annotation_uid") or annotation_key)
        for index, segment in enumerate(annotation["segments"]):
            if not isinstance(segment, dict):
                raise ValueError("each Ego-Exo4D segment must be an object")
            step_uid = segment.get("step_unique_id", segment.get("step_id", index))
            event_id = f"egoexo4d:{take_uid}:{annotation_uid}:{step_uid}:{index}"
            step_name = segment.get("step_name") or document.get("vocabulary", {}).get(str(step_uid), "")
            text = " ".join(str(value) for value in (step_name, segment.get("step_description")) if value)
            events.append(
                _canonical_event(
                    event_id=event_id,
                    source="egoexo4d",
                    source_uid=take_uid,
                    start=segment.get("start_time"),
                    end=segment.get("end_time"),
                    verb_hint=step_name,
                    text=text,
                    license_ref=source_record["license_ref"],
                    source_valid=True,
                    mapping=mapping,
                )
            )
    return events


def _npy_shape(path: Path) -> tuple[int, ...]:
    with path.open("rb") as stream:
        if stream.read(6) != b"\x93NUMPY":
            raise ValueError(f"invalid NPY magic: {path}")
        major, minor = stream.read(2)
        if (major, minor) == (1, 0):
            header_size = struct.unpack("<H", stream.read(2))[0]
            encoding = "latin1"
        elif major in {2, 3} and minor == 0:
            header_size = struct.unpack("<I", stream.read(4))[0]
            encoding = "utf-8" if major == 3 else "latin1"
        else:
            raise ValueError(f"unsupported NPY version {major}.{minor}: {path}")
        try:
            header = ast.literal_eval(stream.read(header_size).decode(encoding).strip())
        except (SyntaxError, UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"invalid NPY header: {path}") from exc
    shape = header.get("shape") if isinstance(header, dict) else None
    if not isinstance(shape, tuple) or not shape or any(not isinstance(value, int) or value <= 0 for value in shape):
        raise ValueError(f"invalid NPY shape: {path}")
    return shape


def _taco_sequence_rows(path: Path) -> list[tuple[str, str, str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"TACO sequence list is missing: {path}")
    pattern = re.compile(r"^\(([^,]+), ([^,]+), ([^)]+)\) (\S+)$")
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        match = pattern.fullmatch(line)
        if not match or any(not value.strip() for value in match.groups()):
            raise ValueError(f"invalid TACO sequence row at {path}:{line_number}")
        rows.append(tuple(value.strip() for value in match.groups()))
    if not rows or len(rows) != len(set(rows)):
        raise ValueError(f"TACO sequence list must be non-empty and duplicate-free: {path}")
    return rows


def parse_taco_root(root: Path, source_record: dict, mapping: dict) -> list[dict]:
    _source_record(source_record, "taco")
    root = Path(root).expanduser().resolve()
    lists = root / "instructions" / "data_lists"
    overall = _taco_sequence_rows(lists / "v1_overall_data_sequences.txt")
    egocentric = _taco_sequence_rows(lists / "v1_egocentric_data_available_sequences.txt")
    overall_by_sequence = {row[3]: row for row in overall}
    if len(overall_by_sequence) != len(overall):
        raise ValueError("TACO sequence names must be globally unique")
    if any(overall_by_sequence.get(row[3]) != row for row in egocentric):
        raise ValueError("TACO egocentric list must be an exact subset of the overall list")

    split_path = lists / "v1_overall_data_train_test_split.txt"
    if not split_path.is_file():
        raise FileNotFoundError(f"TACO split list is missing: {split_path}")
    splits = {}
    allowed_splits = {"train", "test_1", "test_2", "test_3", "test_4"}
    for line_number, line in enumerate(split_path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split(",")
        if len(parts) != 2 or not parts[0] or parts[1] not in allowed_splits or parts[0] in splits:
            raise ValueError(f"invalid or duplicate TACO split row at {split_path}:{line_number}")
        splits[parts[0]] = parts[1]
    if set(splits) != set(overall_by_sequence):
        raise ValueError("TACO split membership must match the overall sequence list exactly")

    events = []
    for action, tool, target, sequence_name in egocentric:
        triplet = f"({action}, {tool}, {target})"
        source_uid = f"{triplet}/{sequence_name}"
        pose_dir = root / "object_poses" / triplet / sequence_name
        tool_poses = sorted(pose_dir.glob("tool_*.npy"))
        target_poses = sorted(pose_dir.glob("target_*.npy"))
        if len(tool_poses) != 1 or len(target_poses) != 1:
            raise ValueError(f"TACO sequence must have one tool and target pose file: {source_uid}")
        tool_shape = _npy_shape(tool_poses[0])
        target_shape = _npy_shape(target_poses[0])
        if tool_shape != target_shape or len(tool_shape) != 3 or tool_shape[1:] != (4, 4):
            raise ValueError(f"TACO tool/target frame count or pose shape differs: {source_uid}")
        event_id = f"taco:{hashlib.sha256(source_uid.encode()).hexdigest()[:16]}:sequence"
        event = _canonical_event(
            event_id=event_id,
            source="taco",
            source_uid=source_uid,
            start=0.0,
            end=tool_shape[0] / 30.0,
            verb_hint=action,
            text=target,
            license_ref=source_record["license_ref"],
            source_valid=True,
            mapping=mapping,
        )
        event.update({"official_split": splits[sequence_name], "tool_raw": tool, "target_raw": target})
        events.append(event)
    return sorted(events, key=lambda event: event["source_uid"])


def classify_event(event: dict, mapping: dict) -> tuple[bool, str | None]:
    if event.get("source_valid") is not True:
        return False, "source_invalid"
    text = _clean_text(" ".join(str(event.get(key) or "") for key in ("verb_raw", "goal_text", "object_raw")))
    reason, _ = _match(text, mapping["rejection_verbs"], nested_aliases=False)
    if reason:
        return False, reason
    if event.get("verb_canonical") not in mapping["supported_verbs"]:
        return False, "unknown_verb"
    if event.get("object_canonical") not in mapping["objects"]:
        reason, _ = _match(text, mapping["rejection_objects"], nested_aliases=False)
        return False, reason or "unknown_object"
    return True, None


def compile_scenario(event: dict, mapping: dict) -> dict:
    accepted, reason = classify_event(event, mapping)
    if not accepted:
        raise ValueError(f"cannot compile rejected event {event.get('event_id')!r}: {reason}")
    task_family = str(event["verb_canonical"])
    object_config = mapping["objects"][event["object_canonical"]]
    asset_family = str(object_config["asset_family"])
    color = str(object_config["color"])
    suffix = hashlib.sha256(str(event["event_id"]).encode()).hexdigest()[:12]
    if task_family == "push":
        alternative = f"move the {color} {asset_family} into the target region"
        success = {"type": "object_in_region", "tolerance_m": 0.06, "hold_steps": 5}
    else:
        alternative = f"move the hand near the {color} {asset_family}"
        success = {"type": "end_effector_near_object", "tolerance_m": 0.04, "hold_steps": 3}
    return {
        "scenario_id": f"{task_family}_{asset_family}_{suffix}",
        "task_family": task_family,
        "instruction_templates": [event["goal_text"], alternative],
        "objects": [
            {
                "role": "target_object",
                "asset_family": asset_family,
                "color": color,
                "scale_range": object_config["scale_range"],
                "mass_range_kg": object_config["mass_range_kg"],
                "friction_range": object_config["friction_range"],
            }
        ],
        "initialization": {
            "object_xy_region": [[0.35, -0.2], [0.6, 0.2]],
            "goal_xy_region": [[0.45, -0.25], [0.75, 0.25]],
            "minimum_separation_m": 0.15,
        },
        "success": success,
        "provenance": {
            "source_event_ids": [event["event_id"]],
            "split_group": event["split_group"],
            "compiler_version": MAPPING_VERSION,
        },
    }


def partition_events(events: list[dict], mapping: dict) -> tuple[list[dict], list[dict], list[dict]]:
    ordered = sorted(events, key=lambda event: str(event.get("event_id", "")))
    event_ids = [event.get("event_id") for event in ordered]
    if any(not isinstance(event_id, str) or not event_id for event_id in event_ids):
        raise ValueError("every canonical event must have a non-empty event_id")
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("duplicate event_id in canonical events")
    accepted = []
    rejected = []
    scenarios = []
    for event in ordered:
        if not isinstance(event.get("split_group"), str) or not event["split_group"]:
            raise ValueError(f"event {event['event_id']!r} has no split_group")
        is_accepted, reason = classify_event(event, mapping)
        if is_accepted:
            accepted.append(event)
            scenarios.append(compile_scenario(event, mapping))
        else:
            rejected.append({**event, "rejection_reason": reason})
    for event, scenario in zip(accepted, scenarios, strict=True):
        if scenario["provenance"]["split_group"] != event["split_group"]:
            raise ValueError(f"scenario split_group differs from source event {event['event_id']!r}")
    return accepted, rejected, scenarios


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json_object(path: Path, label: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain one JSON object: {path}")
    return value


def _read_json(path: Path, label: str) -> object:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_source_records(paths: list[Path]) -> dict[str, dict]:
    records = {}
    for path_value in paths:
        path = Path(path_value).expanduser().resolve()
        record = _read_json_object(path, "source record")
        credential_keys = sorted(
            key for key in record if any(part in str(key).lower() for part in CREDENTIAL_KEY_PARTS)
        )
        if credential_keys:
            raise ValueError(f"source record must not contain credential fields: {credential_keys}")
        for key in SOURCE_RECORD_FIELDS:
            value = record.get(key)
            if key in {"benchmarks", "splits"}:
                invalid_items = isinstance(value, list) and any(
                    not isinstance(item, str) or not item for item in value
                )
                if not isinstance(value, list) or not value or invalid_items:
                    raise ValueError(f"source record {key!r} must be a non-empty string list: {path}")
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f"source record {key!r} must be a non-empty string: {path}")
        try:
            downloaded = datetime.fromisoformat(record["downloaded_at_utc"].replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"source record downloaded_at_utc must be ISO-8601: {path}") from exc
        if downloaded.tzinfo is None:
            raise ValueError(f"source record downloaded_at_utc must include a timezone: {path}")
        source = record["source"]
        if source not in {"ego4d", "egoexo4d", "taco"}:
            raise ValueError(f"unsupported source record {source!r}: {path}")
        if source in records:
            raise ValueError(f"duplicate source record for {source!r}")
        license_path = Path(record["license_snapshot"])
        if not license_path.is_absolute():
            license_path = path.parent / license_path
        license_path = license_path.resolve()
        if not license_path.is_file():
            raise FileNotFoundError(f"license snapshot is missing: {license_path}")
        records[source] = {
            **record,
            "license_ref": record["license_snapshot"],
            "source_record_path": str(path),
            "source_record_sha256": _sha256(path),
            "license_snapshot_sha256": _sha256(license_path),
        }
    return records


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    payload = "".join(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    path.write_text(payload, encoding="utf-8")


def _counter(values) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def run_pipeline(
    *,
    ego4d_fho: Path | None,
    egoexo_keystep: Path | None,
    source_record_paths: list[Path],
    mapping_path: Path,
    output_dir: Path,
    ego4d_goalstep: Path | None = None,
    taco_root: Path | None = None,
) -> dict[str, object]:
    ego4d_fho = None if ego4d_fho is None else Path(ego4d_fho).expanduser().resolve()
    egoexo_keystep = None if egoexo_keystep is None else Path(egoexo_keystep).expanduser().resolve()
    ego4d_goalstep = None if ego4d_goalstep is None else Path(ego4d_goalstep).expanduser().resolve()
    taco_root = None if taco_root is None else Path(taco_root).expanduser().resolve()
    if ego4d_fho is None and ego4d_goalstep is None and egoexo_keystep is None and taco_root is None:
        raise ValueError("at least one Ego annotation input is required")
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists; refusing overwrite: {output_dir}")
    mapping_path = Path(mapping_path).expanduser().resolve()
    mapping = load_mapping(mapping_path)
    records = _load_source_records(source_record_paths)
    required_sources = set()
    if ego4d_fho or ego4d_goalstep:
        required_sources.add("ego4d")
    if egoexo_keystep:
        required_sources.add("egoexo4d")
    if taco_root:
        required_sources.add("taco")
    missing = required_sources - records.keys()
    if missing:
        raise ValueError(f"missing source records for: {sorted(missing)}")
    unused = records.keys() - required_sources
    if unused:
        raise ValueError(f"source records have no matching input: {sorted(unused)}")
    required_benchmarks = {
        "ego4d": [name for name, path in (("fho", ego4d_fho), ("goalstep", ego4d_goalstep)) if path],
        "egoexo4d": ["keystep"] if egoexo_keystep else [],
        "taco": ["sequence_lists", "object_poses"] if taco_root else [],
    }
    for source, required in required_benchmarks.items():
        if not required:
            continue
        declared = {name.lower() for name in records[source]["benchmarks"]}
        missing_benchmarks = set(required) - declared
        if missing_benchmarks:
            raise ValueError(f"source record for {source!r} does not declare benchmarks: {sorted(missing_benchmarks)}")

    events = []
    input_sha256 = {}
    input_metadata = {}
    if ego4d_fho:
        document = _read_json_object(ego4d_fho, "Ego4D FHO annotation")
        events.extend(parse_ego4d_fho(document, records["ego4d"], mapping))
        input_sha256[str(ego4d_fho)] = _sha256(ego4d_fho)
        input_metadata[str(ego4d_fho)] = {
            "kind": "ego4d_fho",
            "annotation_version": document.get("version"),
        }
    if ego4d_goalstep:
        document = _read_json(ego4d_goalstep, "Ego4D GoalStep annotation")
        events.extend(parse_ego4d_goalstep(document, records["ego4d"], mapping))
        input_sha256[str(ego4d_goalstep)] = _sha256(ego4d_goalstep)
        input_metadata[str(ego4d_goalstep)] = {
            "kind": "ego4d_goalstep",
            "annotation_version": document.get("version") if isinstance(document, dict) else None,
            "official_split": document.get("split") if isinstance(document, dict) else None,
        }
    if egoexo_keystep:
        document = _read_json_object(egoexo_keystep, "Ego-Exo4D keystep annotation")
        events.extend(parse_egoexo_keystep(document, records["egoexo4d"], mapping))
        input_sha256[str(egoexo_keystep)] = _sha256(egoexo_keystep)
        input_metadata[str(egoexo_keystep)] = {
            "kind": "egoexo4d_keystep",
            "annotation_version": document.get("version"),
        }
    if taco_root:
        taco_events = parse_taco_root(taco_root, records["taco"], mapping)
        events.extend(taco_events)
        digest = hashlib.sha256()
        taco_inputs = sorted((taco_root / "instructions/data_lists").glob("v1_*.txt"))
        taco_inputs.extend(sorted((taco_root / "object_poses").glob("*/*/*.npy")))
        for path in taco_inputs:
            digest.update(str(path.relative_to(taco_root)).encode())
            digest.update(bytes.fromhex(_sha256(path)))
        input_sha256[str(taco_root)] = digest.hexdigest()
        input_metadata[str(taco_root)] = {
            "kind": "taco_v1_root",
            "egocentric_sequences": len(taco_events),
        }
    events = sorted(events, key=lambda event: event["event_id"])
    accepted, rejected, scenarios = partition_events(events, mapping)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    try:
        _write_jsonl(temporary / "canonical_events.jsonl", events)
        _write_jsonl(temporary / "rejected_events.jsonl", rejected)
        _write_jsonl(temporary / "scenario_catalog.jsonl", scenarios)
        ego4d_uids = sorted({event["source_uid"] for event in accepted if event["source"] == "ego4d"})
        egoexo_uids = sorted({event["source_uid"] for event in accepted if event["source"] == "egoexo4d"})
        taco_uids = sorted({event["source_uid"] for event in accepted if event["source"] == "taco"})
        (temporary / "ego4d_video_uids.txt").write_text("".join(f"{uid}\n" for uid in ego4d_uids), encoding="utf-8")
        (temporary / "egoexo_take_uids.txt").write_text("".join(f"{uid}\n" for uid in egoexo_uids), encoding="utf-8")
        (temporary / "taco_sequence_uids.txt").write_text("".join(f"{uid}\n" for uid in taco_uids), encoding="utf-8")
        output_sha256 = {name: _sha256(temporary / name) for name in OUTPUT_NAMES}
        report = {
            "version": "berkeley_human_ego_processing_v1",
            "mapping_version": mapping["version"],
            "mapping_sha256": _sha256(mapping_path),
            "input_sha256": dict(sorted(input_sha256.items())),
            "input_metadata": {path: input_metadata[path] for path in sorted(input_metadata)},
            "source_records": {source: records[source] for source in sorted(records)},
            "counts": {
                "canonical_events": len(events),
                "accepted_events": len(accepted),
                "rejected_events": len(rejected),
                "scenarios": len(scenarios),
                "by_source": _counter(event["source"] for event in events),
                "by_task": _counter(event["verb_canonical"] for event in accepted),
                "by_rejection_reason": _counter(event["rejection_reason"] for event in rejected),
            },
            "output_sha256": output_sha256,
        }
        (temporary / "processing_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.rename(output_dir)
        return report
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ego4d-fho", type=Path)
    parser.add_argument("--ego4d-goalstep", type=Path)
    parser.add_argument("--egoexo-keystep", type=Path)
    parser.add_argument("--taco-root", type=Path)
    parser.add_argument("--source-record", action="append", required=True, type=Path)
    parser.add_argument("--mapping", type=Path, default=Path("configs/vla/ego_semantic_mapping_v1.json"))
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_pipeline(
        ego4d_fho=args.ego4d_fho,
        ego4d_goalstep=args.ego4d_goalstep,
        egoexo_keystep=args.egoexo_keystep,
        taco_root=args.taco_root,
        source_record_paths=args.source_record,
        mapping_path=args.mapping,
        output_dir=args.output_dir,
    )
    print(json.dumps(report["counts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
