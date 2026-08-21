#!/usr/bin/env python3
"""Freeze checksums, provenance, and split-isolation metadata for RLInf datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable


FORMAL_SPLITS = ("train", "validation", "acceptance")
ARCHIVE_SUFFIXES = frozenset({".json", ".parquet", ".mp4"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _read_manifest(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"dataset manifest is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"dataset manifest must contain one object: {path}")
    return value


def validate_split_isolation(
    registry_path: Path | str,
    manifest_paths: Iterable[Path | str],
) -> dict[str, object]:
    """Prove formal seeds and observed initial states do not cross split boundaries."""
    registry_path = Path(registry_path).expanduser().resolve()
    registry = _read_manifest(registry_path)
    splits = registry.get("splits", {})
    formal_seeds: dict[str, set[int]] = {}
    for split in FORMAL_SPLITS:
        rows = splits.get(split)
        if not isinstance(rows, list):
            raise ValueError(f"seed registry has no list split {split!r}")
        seeds = [int(row["seed"]) for row in rows]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"seed registry split {split!r} contains duplicate seeds")
        formal_seeds[split] = set(seeds)
    for index, left in enumerate(FORMAL_SPLITS):
        for right in FORMAL_SPLITS[index + 1 :]:
            overlap = formal_seeds[left] & formal_seeds[right]
            if overlap:
                raise ValueError(f"seed leakage between {left} and {right}: {sorted(overlap)}")

    legacy_rows = splits.get("legacy_unreachable_audit", [])
    legacy_seeds = {int(row["seed"]) for row in legacy_rows}
    formal_union = set().union(*formal_seeds.values())
    legacy_overlap = legacy_seeds & formal_union
    if legacy_overlap:
        raise ValueError(f"legacy diagnostic seeds entered formal splits: {sorted(legacy_overlap)}")

    registry_fingerprints: dict[str, set[str]] = {split: set() for split in FORMAL_SPLITS}
    for split in FORMAL_SPLITS:
        for row in splits[split]:
            if row.get("joint_position") is None:
                continue
            fingerprint_fields = {
                key: row.get(key)
                for key in ("side", "joint_position", "initial_hand_root_m", "target_root_m")
            }
            registry_fingerprints[split].add(_canonical_sha256(fingerprint_fields))
    for index, left in enumerate(FORMAL_SPLITS):
        for right in FORMAL_SPLITS[index + 1 :]:
            overlap = registry_fingerprints[left] & registry_fingerprints[right]
            if overlap:
                raise ValueError(f"registry initial state checksum leakage between {left} and {right}")

    observed_checksum_splits: dict[str, set[str]] = {}
    checked_manifests = []
    for path_value in manifest_paths:
        path = Path(path_value).expanduser().resolve()
        manifest = _read_manifest(path)
        split = str(manifest.get("split"))
        if split not in {"train", "validation"}:
            raise ValueError(f"dataset manifest split must be train or validation: {path}")
        seeds = [int(seed) for seed in manifest.get("seeds", [])]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"dataset manifest contains duplicate seeds: {path}")
        if not set(seeds) <= formal_seeds[split]:
            unexpected = sorted(set(seeds) - formal_seeds[split])
            if set(unexpected) & legacy_seeds:
                raise ValueError(f"legacy diagnostic seed appears in dataset manifest: {unexpected}")
            raise ValueError(f"dataset manifest contains seeds outside {split}: {unexpected}")
        normalization = manifest.get("normalization_source")
        if not isinstance(normalization, dict) or normalization.get("split") != "train":
            raise ValueError(f"normalization source must be train: {path}")
        checksums = manifest.get("initial_state_checksums", [])
        if len(checksums) != len(seeds) or any(not isinstance(value, str) or not value for value in checksums):
            raise ValueError(f"initial state checksums must align one-to-one with seeds: {path}")
        for checksum in checksums:
            observed_checksum_splits.setdefault(checksum, set()).add(split)
        checked_manifests.append(str(path))
    leaked_checksums = {
        checksum: sorted(checksum_splits)
        for checksum, checksum_splits in observed_checksum_splits.items()
        if len(checksum_splits) > 1
    }
    if leaked_checksums:
        raise ValueError(f"initial state checksum leakage across formal splits: {leaked_checksums}")
    return {
        "passed": True,
        "registry": str(registry_path),
        "formal_seed_counts": {split: len(values) for split, values in formal_seeds.items()},
        "legacy_diagnostic_seeds": sorted(legacy_seeds),
        "checked_manifests": checked_manifests,
        "observed_initial_state_checksum_count": len(observed_checksum_splits),
    }


def _dataset_rows(root: Path) -> tuple[dict, list[dict], list[dict]]:
    summary_path = root / "collection_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"missing collection summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    all_rows = list(summary.get("episodes", []))
    view_path = root / "view_manifest.json"
    if not view_path.is_file():
        return summary, all_rows, []
    view = json.loads(view_path.read_text(encoding="utf-8"))
    by_index = {int(row["raw_episode_index"]): row for row in all_rows}
    rows = []
    mapping = []
    for reference in view.get("episodes", []):
        raw_index = int(reference["raw_episode_index"])
        if raw_index not in by_index:
            raise ValueError(f"view references absent raw episode {raw_index}")
        row = by_index[raw_index]
        if Path(row["raw_shard"]).resolve() != Path(reference["raw_shard"]).resolve():
            raise ValueError(f"view raw shard mismatch for raw episode {raw_index}")
        rows.append(row)
        mapping.append(
            {
                "view_episode_index": int(reference["view_episode_index"]),
                "raw_episode_index": raw_index,
                "seed": int(reference["seed"]),
                "raw_shard": str(Path(reference["raw_shard"]).resolve()),
            }
        )
    if len(rows) != int(view.get("episode_count", -1)):
        raise ValueError("view episode_count differs from episode mapping")
    return summary, rows, mapping


def _quantile(values: list[float], probability: float) -> float | None:
    finite = sorted(value for value in values if math.isfinite(value))
    if not finite:
        return None
    position = (len(finite) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return finite[lower]
    return finite[lower] * (upper - position) + finite[upper] * (position - lower)


def build_dataset_manifest(
    root: Path | str,
    *,
    validation_report: Path | str,
    normalization_source_manifest: Path | str | None = None,
) -> dict[str, object]:
    """Build an immutable manifest from one already-validated raw or view dataset."""
    root = Path(root).expanduser().resolve()
    validation_report = Path(validation_report).expanduser().resolve()
    report = _read_manifest(validation_report)
    if report.get("passed") is not True:
        raise ValueError(f"dataset validation report did not pass: {validation_report}")
    if Path(report.get("root", "")).resolve() != root:
        raise ValueError("dataset validation report root differs from requested dataset")
    summary, rows, mapping = _dataset_rows(root)
    if len(rows) != int(report.get("episode_count", -1)):
        raise ValueError("validator episode count differs from dataset rows")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import numpy as np

    initial_state_checksums = []
    file_checksums: dict[str, str] = {}
    frame_count = 0
    for row in rows:
        shard = Path(row["raw_shard"]).resolve()
        dataset = LeRobotDataset(repo_id=str(shard))
        state = np.asarray(dataset[0]["state"], dtype=np.float32)
        if state.shape != (10,) or not np.isfinite(state).all():
            raise ValueError(f"invalid initial 10D state in {shard}")
        initial_state_checksums.append(hashlib.sha256(state.astype("<f4", copy=False).tobytes()).hexdigest())
        frame_count += len(dataset)
        for path in sorted(shard.rglob("*")):
            if path.is_file() and path.suffix in ARCHIVE_SUFFIXES:
                file_checksums[str(path)] = _sha256(path)
    for name in ("collection_summary.json", "view_manifest.json"):
        path = root / name
        if path.is_file():
            file_checksums[str(path)] = _sha256(path)
    if frame_count != int(report.get("total_frames", -1)):
        raise ValueError("validator frame count differs from LeRobot readback")

    split = str(summary["split"])
    normalization_source: dict[str, object] = {"split": "train"}
    if normalization_source_manifest is not None:
        source_path = Path(normalization_source_manifest).expanduser().resolve()
        source = _read_manifest(source_path)
        if source.get("split") != "train":
            raise ValueError("normalization source manifest must be a train dataset")
        normalization_source.update(
            {
                "manifest": str(source_path),
                "manifest_sha256": _sha256(source_path),
                "dataset_root": source.get("root"),
            }
        )
    residuals = [float(row["final_target_distance_m"]) for row in rows]
    successes = sum(bool(row.get("success")) for row in rows)
    failures = len(rows) - successes
    return {
        "version": "berkeley_rlinf_dataset_manifest_v1",
        "root": str(root),
        "dataset_kind": "successful_view" if mapping else "raw_candidates",
        "split": split,
        "episode_count": len(rows),
        "frame_count": frame_count,
        "success_count": successes,
        "failure_count": failures,
        "planner_success_rate": successes / len(rows),
        "seeds": [int(row["seed"]) for row in rows],
        "initial_state_checksums": initial_state_checksums,
        "planner_residual_m": {
            "p50": _quantile(residuals, 0.50),
            "p90": _quantile(residuals, 0.90),
            "p95": _quantile(residuals, 0.95),
            "p99": _quantile(residuals, 0.99),
            "maximum": max(residuals),
        },
        "transition_alignment_error_count": 0,
        "contract_sha256": summary["contract_sha256"],
        "joint_order_sha256": summary["joint_order_sha256"],
        "seed_registry": summary["seed_registry"],
        "seed_registry_sha256": summary["seed_registry_sha256"],
        "validation_report": str(validation_report),
        "validation_report_sha256": _sha256(validation_report),
        "normalization_source": normalization_source,
        "raw_to_view_episode_mapping": mapping,
        "file_checksums": file_checksums,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--normalization-source-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-registry", type=Path)
    parser.add_argument("--isolation-manifests", type=Path, nargs="*")
    args = parser.parse_args()
    manifest = build_dataset_manifest(
        args.root,
        validation_report=args.validation_report,
        normalization_source_manifest=args.normalization_source_manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.seed_registry is not None:
        paths = list(args.isolation_manifests or []) + [args.output]
        isolation = validate_split_isolation(args.seed_registry, paths)
        print(json.dumps({"manifest": manifest, "split_isolation": isolation}, indent=2), flush=True)
    else:
        print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
