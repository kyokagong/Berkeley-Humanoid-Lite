#!/usr/bin/env python3
"""Crop accepted Ego4D FHO events and normalize their short side to 540 px."""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path


def _time(value: object, name: str, event_id: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"event {event_id!r} {name} must be numeric") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"event {event_id!r} has invalid {name}: {number}")
    return number


def build_selection(document: dict, scenarios: list[dict]) -> list[dict]:
    """Join accepted scenarios to FHO actions using canonical event IDs."""
    wanted = {}
    for scenario in scenarios:
        event_ids = scenario.get("provenance", {}).get("source_event_ids", [])
        if len(event_ids) != 1:
            raise ValueError("each scenario must have exactly one source event")
        event_id = event_ids[0]
        if event_id in wanted:
            raise ValueError(f"duplicate scenario event: {event_id}")
        wanted[event_id] = scenario

    selected = []
    for video in document.get("videos", []):
        video_uid = str(video.get("video_uid") or "")
        for interval_index, interval in enumerate(video.get("annotated_intervals", [])):
            clip_uid = str(interval.get("clip_uid") or interval.get("clip_id") or "")
            for action_index, action in enumerate(interval.get("narrated_actions", [])):
                action_uid = action.get("uid") or f"{interval_index}:{action_index}"
                event_id = f"ego4d:{video_uid}:{action_uid}"
                scenario = wanted.get(event_id)
                if scenario is None:
                    continue
                if not clip_uid:
                    raise ValueError(f"event {event_id!r} has no clip UID")
                start = _time(action.get("clip_start_sec"), "clip_start_sec", event_id)
                end = _time(action.get("clip_end_sec"), "clip_end_sec", event_id)
                if end <= start:
                    raise ValueError(f"event {event_id!r} ends before it starts")
                scenario_id = str(scenario.get("scenario_id") or "")
                if not scenario_id:
                    raise ValueError(f"event {event_id!r} has no scenario ID")
                selected.append(
                    {
                        "event_id": event_id,
                        "scenario_id": scenario_id,
                        "task_family": scenario.get("task_family"),
                        "video_uid": video_uid,
                        "clip_uid": clip_uid,
                        "clip_start_s": start,
                        "clip_end_s": end,
                        "duration_s": end - start,
                        "output_file": f"clips/{scenario_id}.mp4",
                    }
                )

    found = {row["event_id"] for row in selected}
    missing = sorted(set(wanted) - found)
    if missing:
        raise ValueError(f"{len(missing)} scenario events were not found; first: {missing[0]}")
    if len(found) != len(selected):
        raise ValueError("FHO actions contain duplicate selected event IDs")
    output_files = [row["output_file"] for row in selected]
    if len(set(output_files)) != len(output_files):
        raise ValueError("scenario IDs produce duplicate output filenames")
    return sorted(selected, key=lambda row: row["scenario_id"])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _probe(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    value = json.loads(result.stdout)
    videos = [stream for stream in value["streams"] if stream["codec_type"] == "video"]
    if len(videos) != 1:
        raise ValueError(f"{path} must contain exactly one video stream")
    return {**videos[0], "duration": float(value["format"]["duration"])}


def _jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def run(args: argparse.Namespace) -> dict:
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        selection = build_selection(json.loads(args.fho.read_text(encoding="utf-8")), _jsonl(args.scenarios))
        (temporary / "clips").mkdir()
        manifest = []
        source_clips = {}
        for index, row in enumerate(selection, 1):
            source = args.clips_root / f"{row['clip_uid']}.mp4"
            if not source.is_file():
                raise FileNotFoundError(source)
            source_probe = _probe(source)
            if row["clip_end_s"] > source_probe["duration"] + 0.1:
                raise ValueError(f"{row['event_id']} exceeds source duration")
            destination = temporary / row["output_file"]
            scale = "-2:540" if source_probe["width"] >= source_probe["height"] else "540:-2"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-ss",
                    str(row["clip_start_s"]),
                    "-i",
                    str(source),
                    "-t",
                    str(row["duration_s"]),
                    "-map",
                    "0:v:0",
                    "-an",
                    "-vf",
                    f"scale={scale}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    "1",
                    "-map_metadata",
                    "-1",
                    "-movflags",
                    "+faststart",
                    str(destination),
                ],
                check=True,
            )
            probe = _probe(destination)
            if min(probe["width"], probe["height"]) != 540:
                raise ValueError(f"wrong output resolution for {destination}")
            if abs(probe["duration"] - row["duration_s"]) > 0.2:
                raise ValueError(f"wrong output duration for {destination}")
            item = {
                **row,
                "width": probe["width"],
                "height": probe["height"],
                "fps": probe["avg_frame_rate"],
                "actual_duration_s": probe["duration"],
                "bytes": destination.stat().st_size,
                "sha256": _sha256(destination),
            }
            manifest.append(item)
            source_clips[row["clip_uid"]] = {
                "file": str(source),
                "bytes": source.stat().st_size,
                "sha256": _sha256(source),
            }
            print(f"[{index}/{len(selection)}] {row['scenario_id']}", flush=True)

        manifest_path = temporary / "event_clip_manifest.jsonl"
        manifest_path.write_text(
            "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in manifest),
            encoding="utf-8",
        )
        report = {
            "version": "ego4d_fho_event_clips_540_v1",
            "transform": {
                "time_basis": "FHO clip-relative clip_start_sec/clip_end_sec",
                "short_side_px": 540,
                "video_codec": "libx264",
                "crf": 18,
                "preset": "medium",
                "pixel_format": "yuv420p",
                "audio": "removed",
                "metadata": "removed",
            },
            "inputs": {
                "fho": {"file": str(args.fho), "sha256": _sha256(args.fho)},
                "scenarios": {"file": str(args.scenarios), "sha256": _sha256(args.scenarios)},
                "source_record": {
                    "file": str(args.source_record),
                    "sha256": _sha256(args.source_record),
                },
                "source_clips": dict(sorted(source_clips.items())),
            },
            "counts": {
                "events": len(manifest),
                "source_clips": len(source_clips),
                "tasks": dict(sorted(Counter(row["task_family"] for row in manifest).items())),
            },
            "totals": {
                "requested_duration_s": sum(row["duration_s"] for row in manifest),
                "actual_duration_s": sum(row["actual_duration_s"] for row in manifest),
                "output_bytes": sum(row["bytes"] for row in manifest),
            },
            "output_manifest_sha256": _sha256(manifest_path),
        }
        (temporary / "processing_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.rename(output)
        return report
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fho", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--clips-root", type=Path, required=True)
    parser.add_argument("--source-record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args)
    print(json.dumps(report["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
