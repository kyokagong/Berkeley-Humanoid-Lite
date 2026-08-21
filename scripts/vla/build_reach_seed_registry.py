"""Build the versioned Reach seed registry from real Isaac resets and URDF IK."""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


REGISTRY_VERSION = "reach_seed_registry_v1"
PROFILE = "heldout"
REACHABILITY_LIMIT_M = 0.025
SUCCESS_THRESHOLD_M = 0.04
JOINT_LIMIT_MARGIN_RAD = 0.05
SPLIT_SPECS = {
    "planner_qualification": (70000, 70999, 100),
    "schema_smoke": (71000, 71999, 40),
    "train": (72000, 75999, 320),
    "validation": (76000, 76999, 80),
    "acceptance": (77000, 77999, 64),
    "dagger_d0": (78000, 79999, 256),
    "dagger_d1": (80000, 81999, 256),
    "dagger_d2": (82000, 83999, 256),
    "ppo_validation": (84000, 84999, 64),
    "ppo_train": (85000, 86999, 256),
    "legacy_unreachable_audit": (50000, 50015, 16),
}
BUCKETS = tuple((side, stratum) for side in ("left", "right") for stratum in ("near", "mid", "far"))


def bucket_quotas(count: int) -> dict[tuple[str, str], int]:
    base, remainder = divmod(count, len(BUCKETS))
    return {bucket: base + (index < remainder) for index, bucket in enumerate(BUCKETS)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--urdf",
        type=Path,
        default=Path(
            "source/berkeley_humanoid_lite_assets/data/robots/berkeley_humanoid/"
            "berkeley_humanoid_lite/urdf/berkeley_humanoid_lite.urdf"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--solver-processes", type=int, default=min(24, os.cpu_count() or 1))
    return parser.parse_args()


def write_new_json(path: Path, value: object) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing qualification artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.solver_processes < 1:
        raise ValueError("solver-processes must be positive")
    if args.output.exists() or args.report.exists():
        existing = args.output if args.output.exists() else args.report
        raise FileExistsError(f"refusing to overwrite existing qualification artifact: {existing}")

    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(headless=True, enable_cameras=False, device=args.device).app
    env = None
    qualification_rows: dict[str, list[dict[str, object]]] = {}
    selected_splits: dict[str, list[dict[str, object]]] = {}
    failures: dict[str, dict[str, int]] = {}
    try:
        import gymnasium as gym

        import berkeley_humanoid_lite.tasks  # noqa: F401
        from berkeley_humanoid_lite.tasks.manipulation.config.berkeley.env_cfg import (
            BerkeleyFixedHandReachEnvCfg,
        )
        from berkeley_humanoid_lite.tasks.manipulation.contracts import ARM_JOINT_NAMES
        from scripts.vla.analyze_reach_workspace import (
            ReachQualificationContext,
            UrdfArmKinematics,
            capture_seed_candidate,
            solve_seed_candidate_from_urdf,
        )
        from scripts.vla.collect_lerobot import TASK_IDS, apply_capture_profile

        cfg = BerkeleyFixedHandReachEnvCfg()
        apply_capture_profile(cfg, task="reach", profile=PROFILE)
        cfg.scene.num_envs = 1
        cfg.sim.device = args.device
        cfg.scene.camera_chest = None
        cfg.observations.policy.camera_top = None
        env = gym.make(TASK_IDS["reach"], cfg=cfg)
        robot = env.unwrapped.scene["robot"]
        joint_names = list(ARM_JOINT_NAMES)
        context = ReachQualificationContext(
            env=env,
            profile=PROFILE,
            kinematics=UrdfArmKinematics(args.urdf),
            joint_names=joint_names,
            joint_ids=robot.find_joints(joint_names, preserve_order=True)[0],
            body_ids=[
                robot.find_bodies(name)[0][0]
                for name in ("arm_left_hand_link", "arm_right_hand_link")
            ],
            joint_limit_margin=JOINT_LIMIT_MARGIN_RAD,
        )

        solver_batch_size = args.solver_processes * 2
        with ProcessPoolExecutor(
            max_workers=args.solver_processes,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            for split, (first_seed, last_seed, required_count) in SPLIT_SPECS.items():
                rows = []
                selected = []
                qualification_rows[split] = rows
                selected_splits[split] = selected
                quotas = None if split == "legacy_unreachable_audit" else bucket_quotas(required_count)
                selected_by_bucket = None if quotas is None else {bucket: [] for bucket in BUCKETS}
                next_seed = first_seed

                while next_seed <= last_seed:
                    batch_last = min(next_seed + solver_batch_size - 1, last_seed)
                    candidates = [
                        capture_seed_candidate(seed, PROFILE, context)
                        for seed in range(next_seed, batch_last + 1)
                    ]
                    results = executor.map(
                        solve_seed_candidate_from_urdf,
                        candidates,
                        itertools.repeat(str(args.urdf)),
                        itertools.repeat(joint_names),
                        itertools.repeat(JOINT_LIMIT_MARGIN_RAD),
                        chunksize=1,
                    )
                    split_complete = False
                    for row in results:
                        rows.append(row)
                        if split == "legacy_unreachable_audit":
                            selected.append(row)
                        elif row["qualified"]:
                            bucket = (str(row["side"]), str(row["initial_distance_stratum"]))
                            if len(selected_by_bucket[bucket]) < quotas[bucket]:
                                selected_by_bucket[bucket].append(row)
                                selected.append(row)
                        print(
                            f"[seed-registry] split={split} seed={row['seed']} side={row['side']} "
                            f"stratum={row['initial_distance_stratum']} residual={row['minimum_distance_m']:.6f} "
                            f"qualified={row['qualified']} selected={len(selected)}/{required_count}",
                            flush=True,
                        )
                        if split != "legacy_unreachable_audit" and all(
                            len(selected_by_bucket[bucket]) == quotas[bucket] for bucket in BUCKETS
                        ):
                            split_complete = True
                            break
                    if split_complete:
                        break
                    next_seed = batch_last + 1

                if split != "legacy_unreachable_audit":
                    missing = {
                        f"{side}_{stratum}": quotas[(side, stratum)] - len(selected_by_bucket[(side, stratum)])
                        for side, stratum in BUCKETS
                        if len(selected_by_bucket[(side, stratum)]) < quotas[(side, stratum)]
                    }
                    if missing:
                        failures[split] = missing

        report = {
            "kind": "real_isaac_urdf_reach_seed_qualification",
            "version": REGISTRY_VERSION,
            "profile": PROFILE,
            "success_threshold_m": SUCCESS_THRESHOLD_M,
            "reachability_limit_m": REACHABILITY_LIMIT_M,
            "reachability_margin_m": SUCCESS_THRESHOLD_M - REACHABILITY_LIMIT_M,
            "joint_limit_margin_rad": JOINT_LIMIT_MARGIN_RAD,
            "urdf": str(args.urdf.resolve()),
            "solver": {
                "name": "scipy.optimize.differential_evolution",
                "maxiter": 400,
                "popsize": 20,
                "tol": 1.0e-10,
                "workers": 1,
                "parallel_seed_processes": args.solver_processes,
            },
            "split_specs": {
                name: {"first_seed": first, "last_seed": last, "required_count": count}
                for name, (first, last, count) in SPLIT_SPECS.items()
            },
            "failures": failures,
            "candidate_results": qualification_rows,
        }
        write_new_json(args.report, report)
        if failures:
            raise RuntimeError(f"candidate namespaces did not satisfy stratified quotas: {failures}")

        registry = {
            "version": REGISTRY_VERSION,
            "qualification_report": str(args.report.resolve()),
            "profile": PROFILE,
            "success_threshold_m": SUCCESS_THRESHOLD_M,
            "reachability_limit_m": REACHABILITY_LIMIT_M,
            "reachability_margin_m": SUCCESS_THRESHOLD_M - REACHABILITY_LIMIT_M,
            "joint_limit_margin_rad": JOINT_LIMIT_MARGIN_RAD,
            "splits": selected_splits,
        }
        write_new_json(args.output, registry)
        print(
            json.dumps(
                {
                    "version": REGISTRY_VERSION,
                    "output": str(args.output.resolve()),
                    "report": str(args.report.resolve()),
                    "selected_counts": {name: len(rows) for name, rows in selected_splits.items()},
                },
                indent=2,
            )
        )
    finally:
        if env is not None:
            env.close()
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
