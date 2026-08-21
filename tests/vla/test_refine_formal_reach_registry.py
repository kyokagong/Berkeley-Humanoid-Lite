"""Deterministic formal-split refinement from real planner audit records."""

import json
import unittest
from pathlib import Path

from scripts.vla.refine_formal_reach_seed_registry import select_balanced_successes


def candidate(seed: int, side: str, stratum: str) -> dict:
    return {
        "seed": seed,
        "side": side,
        "initial_distance_stratum": stratum,
        "qualified": True,
    }


def success(seed: int, *, passed: bool = True) -> dict:
    return {
        "seed": seed,
        "success": passed,
        "failure": False,
        "timeout": not passed,
        "non_finite": False,
        "joint_limit_failure": False,
        "first_action_jump_rad": 0.08,
        "success_hold_steps": 3 if passed else 0,
        "seed_contract_match": True,
    }


class FormalReachRegistryRefinementTest(unittest.TestCase):
    def test_balances_available_real_successes_and_fills_exhausted_bucket(self) -> None:
        candidates = [
            candidate(1, "left", "near"),
            candidate(2, "left", "near"),
            candidate(3, "right", "far"),
            candidate(4, "right", "far"),
            candidate(5, "right", "far"),
        ]
        selected = select_balanced_successes(
            candidates,
            [success(seed) for seed in range(1, 6)],
            required_count=4,
            hold_steps=3,
            max_delta=0.08,
        )
        self.assertEqual([row["seed"] for row in selected], [1, 3, 2, 4])

    def test_rejects_candidate_pool_without_enough_real_successes(self) -> None:
        candidates = [candidate(1, "left", "near"), candidate(2, "right", "far")]
        with self.assertRaisesRegex(RuntimeError, "1 dynamically successful"):
            select_balanced_successes(
                candidates,
                [success(1), success(2, passed=False)],
                required_count=2,
                hold_steps=3,
                max_delta=0.08,
            )

    def test_v4_planner_and_formal_splits_are_real_audited_disjoint_seeds(self) -> None:
        registry = json.loads(Path("configs/vla/reach_seed_registry_v4.json").read_text())
        self.assertEqual(registry["version"], "reach_seed_registry_v4")
        self.assertEqual(
            registry["planner_dynamic_qualification"]["candidate_audit"],
            "outputs/vla/expert/reach_planner_candidate_audit_v2.json",
        )
        planner_report = json.loads(
            Path("outputs/vla/expert/reach_planner_qualification_v3.json").read_text()
        )
        self.assertEqual(
            registry["formal_dynamic_qualification"]["planner_contract"],
            planner_report["planner_contract"],
        )
        selected_sets = {}
        for split, expected_count in (("train", 320), ("validation", 80)):
            rows = registry["splits"][split]
            self.assertEqual(len(rows), expected_count)
            selected_sets[split] = {int(row["seed"]) for row in rows}
            audit_path = Path(
                registry["formal_dynamic_qualification"]["splits"][split]["candidate_audit"]
            )
            audit = json.loads(audit_path.read_text())
            successful = {
                int(row["seed"])
                for row in audit["per_seed"]
                if row["success"]
                and not row["failure"]
                and not row["timeout"]
                and not row["non_finite"]
                and not row["joint_limit_failure"]
                and row["success_hold_steps"] == 3
                and row["seed_contract_match"]
            }
            self.assertTrue(selected_sets[split] <= successful)
            buckets = {(row["side"], row["initial_distance_stratum"]) for row in rows}
            self.assertEqual(len(buckets), 6)
        self.assertTrue(selected_sets["train"].isdisjoint(selected_sets["validation"]))
        acceptance = {int(row["seed"]) for row in registry["splits"]["acceptance"]}
        self.assertTrue(acceptance.isdisjoint(selected_sets["train"] | selected_sets["validation"]))


if __name__ == "__main__":
    unittest.main()
