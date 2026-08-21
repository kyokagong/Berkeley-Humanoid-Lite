import json
import unittest
from pathlib import Path


REGISTRY = Path("configs/vla/reach_seed_registry_v2.json")
PLANNER_AUDIT = Path("outputs/vla/expert/reach_planner_candidate_audit_v2.json")
EXPECTED_COUNTS = {
    "planner_qualification": 100,
    "schema_smoke": 40,
    "train": 320,
    "validation": 80,
    "acceptance": 64,
    "dagger_d0": 256,
    "dagger_d1": 256,
    "dagger_d2": 256,
    "ppo_train": 256,
    "ppo_validation": 64,
    "legacy_unreachable_audit": 16,
}


class ReachSeedRegistryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = json.loads(REGISTRY.read_text(encoding="utf-8"))

    def test_registry_version_matches_v2_artifact(self):
        self.assertEqual(self.registry["version"], "reach_seed_registry_v2")

    def test_registry_has_disjoint_reachable_splits(self):
        seen = set()
        for name, count in EXPECTED_COUNTS.items():
            rows = self.registry["splits"][name]
            self.assertEqual(len(rows), count, name)
            seeds = {row["seed"] for row in rows}
            self.assertEqual(len(seeds), count, name)
            if name != "legacy_unreachable_audit":
                self.assertTrue(seen.isdisjoint(seeds), name)
                seen |= seeds
                self.assertTrue(all(row["minimum_distance_m"] <= 0.025 for row in rows), name)
                self.assertTrue(all(row["optimizer_success"] for row in rows), name)
                self.assertTrue(all(row["urdf_isaac_fk_error_m"] <= 1.0e-5 for row in rows), name)
                self.assertTrue(all(row["joint_margin_qualified"] for row in rows), name)

    def test_each_formal_split_covers_hand_and_distance_strata(self):
        for name in EXPECTED_COUNTS.keys() - {"legacy_unreachable_audit"}:
            rows = self.registry["splits"][name]
            self.assertEqual({row["side"] for row in rows}, {"left", "right"}, name)
            self.assertEqual({row["initial_distance_stratum"] for row in rows}, {"near", "mid", "far"}, name)

    def test_planner_split_only_contains_dynamically_successful_seeds(self):
        audit = json.loads(PLANNER_AUDIT.read_text(encoding="utf-8"))
        successful = {
            row["seed"]
            for row in audit["per_seed"]
            if row["success"]
            and not row["failure"]
            and not row["timeout"]
            and not row["non_finite"]
            and not row["joint_limit_failure"]
            and row["first_action_jump_rad"] <= 0.080001
            and row["success_hold_steps"] == 3
        }
        selected = {row["seed"] for row in self.registry["splits"]["planner_qualification"]}
        self.assertTrue(selected <= successful)
        self.assertEqual(self.registry["planner_dynamic_qualification"]["candidate_audit"], str(PLANNER_AUDIT))

    def test_legacy_audit_preserves_known_unreachable_seeds(self):
        rows = self.registry["splits"]["legacy_unreachable_audit"]
        by_seed = {row["seed"]: row for row in rows}
        for seed in (50006, 50010, 50012):
            self.assertIn(seed, by_seed)
            self.assertFalse(by_seed[seed]["qualified"])


if __name__ == "__main__":
    unittest.main()
