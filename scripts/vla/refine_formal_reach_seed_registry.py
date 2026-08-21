"""Refine formal Reach splits with real single-environment planner audits."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def dynamically_successful(row: dict, *, hold_steps: int, max_delta: float) -> bool:
    return bool(
        row["success"]
        and not row["failure"]
        and not row["timeout"]
        and not row["non_finite"]
        and not row["joint_limit_failure"]
        and row["first_action_jump_rad"] <= max_delta + 1.0e-6
        and row["success_hold_steps"] == hold_steps
        and row["seed_contract_match"]
    )


def select_balanced_successes(
    candidates: list[dict],
    audit_rows: list[dict],
    *,
    required_count: int,
    hold_steps: int,
    max_delta: float,
) -> list[dict]:
    """Round-robin real successes across available side/distance buckets."""
    if required_count <= 0:
        raise ValueError("required_count must be positive")
    audit_by_seed = {int(row["seed"]): row for row in audit_rows}
    buckets: dict[tuple[str, str], deque[dict]] = defaultdict(deque)
    successful_count = 0
    seen = set()
    for row in candidates:
        seed = int(row["seed"])
        dynamic = audit_by_seed.get(seed)
        if seed in seen or row.get("qualified") is not True or dynamic is None:
            continue
        seen.add(seed)
        if not dynamically_successful(dynamic, hold_steps=hold_steps, max_delta=max_delta):
            continue
        successful_count += 1
        buckets[(str(row["side"]), str(row["initial_distance_stratum"]))].append(row)
    if successful_count < required_count:
        raise RuntimeError(
            f"candidate audit contains only {successful_count} dynamically successful seeds; "
            f"need {required_count}"
        )

    selected = []
    ordered_buckets = list(buckets)
    while len(selected) < required_count:
        made_progress = False
        for bucket in ordered_buckets:
            if buckets[bucket] and len(selected) < required_count:
                selected.append(buckets[bucket].popleft())
                made_progress = True
        if not made_progress:
            raise RuntimeError("balanced selection exhausted unexpectedly")
    return selected


def parse_audits(values: list[str]) -> dict[str, Path]:
    audits = {}
    for value in values:
        split, separator, path = value.partition("=")
        if not separator or not split or not path:
            raise ValueError("--audit must use SPLIT=PATH")
        if split in audits:
            raise ValueError(f"duplicate audit split: {split}")
        audits[split] = Path(path)
    return audits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--qualification-report", type=Path, required=True)
    parser.add_argument("--audit", action="append", default=[], metavar="SPLIT=PATH")
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite refined registry: {args.output}")
    if not args.version.startswith("reach_seed_registry_v"):
        raise ValueError("--version must be an explicit reach_seed_registry_v* identifier")

    audit_paths = parse_audits(args.audit)
    if set(audit_paths) != {"train", "validation"}:
        raise ValueError("formal refinement requires exactly train and validation audits")
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    qualification = json.loads(args.qualification_report.read_text(encoding="utf-8"))
    registry["version"] = args.version
    split_metadata = {}
    planner_contract = None

    for split, audit_path in audit_paths.items():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        candidates = [
            row
            for row in qualification["candidate_results"][split]
            if row.get("qualified") is True
        ]
        required_count = len(registry["splits"][split])
        selected = select_balanced_successes(
            candidates,
            audit["per_seed"],
            required_count=required_count,
            hold_steps=int(audit["required_success_hold_steps"]),
            max_delta=float(audit["max_delta"]),
        )
        current_contract = audit["planner_contract"]
        if planner_contract is None:
            planner_contract = current_contract
        elif current_contract != planner_contract:
            raise ValueError("train and validation audits used different planner contracts")
        registry["splits"][split] = selected
        successful_count = sum(
            dynamically_successful(
                row,
                hold_steps=int(audit["required_success_hold_steps"]),
                max_delta=float(audit["max_delta"]),
            )
            for row in audit["per_seed"]
        )
        split_metadata[split] = {
            "candidate_audit": str(audit_path),
            "candidate_audit_sha256": sha256(audit_path),
            "candidate_count": len(candidates),
            "candidate_success_count": successful_count,
            "candidate_success_rate": successful_count / len(candidates),
            "selected_count": len(selected),
            "selected_seed_sha256": canonical_sha256([int(row["seed"]) for row in selected]),
        }

    registry["formal_dynamic_qualification"] = {
        "kind": "real_isaac_single_env_formal_split_filter",
        "source_registry": str(args.registry),
        "source_registry_sha256": sha256(args.registry),
        "qualification_report": str(args.qualification_report),
        "qualification_report_sha256": sha256(args.qualification_report),
        "planner_contract": planner_contract,
        "planner_contract_sha256": canonical_sha256(planner_contract),
        "splits": split_metadata,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "splits": split_metadata}, indent=2))


if __name__ == "__main__":
    main()
