"""Refine the Reach planner split with real single-environment dynamic qualification."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


PLANNER_QUOTAS = {
    ("left", "near"): 17,
    ("left", "mid"): 18,
    ("left", "far"): 17,
    ("right", "near"): 17,
    ("right", "mid"): 16,
    ("right", "far"): 15,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--qualification-report", type=Path, required=True)
    parser.add_argument("--candidate-audit", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite refined registry: {args.output}")

    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    if not args.version.startswith("reach_seed_registry_v"):
        raise ValueError("--version must be an explicit reach_seed_registry_v* identifier")
    registry["version"] = args.version
    qualification = json.loads(args.qualification_report.read_text(encoding="utf-8"))
    audit = json.loads(args.candidate_audit.read_text(encoding="utf-8"))
    candidates = qualification["candidate_results"]["planner_qualification"]
    audit_by_seed = {int(row["seed"]): row for row in audit["per_seed"]}
    hold_steps = int(audit["required_success_hold_steps"])
    max_delta = float(audit["max_delta"])
    selected_by_bucket = {bucket: [] for bucket in PLANNER_QUOTAS}

    for row in candidates:
        bucket = (row["side"], row["initial_distance_stratum"])
        if bucket not in PLANNER_QUOTAS or len(selected_by_bucket[bucket]) >= PLANNER_QUOTAS[bucket]:
            continue
        dynamic = audit_by_seed.get(int(row["seed"]))
        if row.get("qualified") is True and dynamic is not None and dynamically_successful(
            dynamic, hold_steps=hold_steps, max_delta=max_delta
        ):
            selected_by_bucket[bucket].append(row)

    missing = {
        f"{side}_{stratum}": PLANNER_QUOTAS[(side, stratum)] - len(rows)
        for (side, stratum), rows in selected_by_bucket.items()
        if len(rows) != PLANNER_QUOTAS[(side, stratum)]
    }
    if missing:
        raise RuntimeError(f"dynamic candidate pool cannot satisfy planner quotas: {missing}")

    selected = []
    selected_seeds = set()
    for row in candidates:
        bucket = (row["side"], row["initial_distance_stratum"])
        if bucket in selected_by_bucket and row in selected_by_bucket[bucket]:
            seed = int(row["seed"])
            if seed not in selected_seeds:
                selected.append(row)
                selected_seeds.add(seed)
    if len(selected) != 100:
        raise RuntimeError(f"expected 100 dynamically qualified planner seeds, got {len(selected)}")

    registry["splits"]["planner_qualification"] = selected
    registry["planner_dynamic_qualification"] = {
        "kind": "real_isaac_single_env_planner_candidate_filter",
        "candidate_audit": str(args.candidate_audit),
        "candidate_audit_sha256": sha256(args.candidate_audit),
        "qualification_report": str(args.qualification_report),
        "qualification_report_sha256": sha256(args.qualification_report),
        "source_registry": str(args.registry),
        "source_registry_sha256": sha256(args.registry),
        "candidate_count": len(candidates),
        "candidate_success_count": sum(
            dynamically_successful(row, hold_steps=hold_steps, max_delta=max_delta)
            for row in audit["per_seed"]
        ),
        "selected_count": len(selected),
        "bucket_quotas": {f"{side}_{stratum}": count for (side, stratum), count in PLANNER_QUOTAS.items()},
        "planner": {
            "damping": audit["damping"],
            "gain": audit["gain"],
            "max_delta": audit["max_delta"],
            "nullspace_gain": audit["nullspace_gain"],
            "ik_guide_gain": audit["ik_guide_gain"],
            "ik_guide_blend": audit["ik_guide_blend"],
            "ik_guide_steps": audit["ik_guide_steps"],
            "ik_servo_gain": audit["ik_servo_gain"],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "selected_count": len(selected),
                "selected_by_bucket": {
                    f"{side}_{stratum}": len(rows) for (side, stratum), rows in selected_by_bucket.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
