"""LingBot-v2 robot mapping contract for Berkeley Humanoid Lite."""

import unittest
from pathlib import Path

import yaml


CONFIG_PATH = Path("configs/vla/robot_configs/berkeley_humanoid_lite.yaml")


class RobotConfigTest(unittest.TestCase):
    def test_exact_state_action_images_and_canonical_padding(self) -> None:
        config = yaml.safe_load(CONFIG_PATH.read_text())
        state = config["states"][0]["observation.state.arm.position"]
        action = config["actions"][0]["action.arm.position"]
        self.assertEqual(
            state["origin_keys"],
            [
                {"observation.state": {"start": 0, "end": 5}},
                {"observation.state": {"start": 5, "end": 10}},
            ],
        )
        self.assertEqual(
            action["origin_keys"],
            [
                {"action": {"start": 0, "end": 5}},
                {"action": {"start": 5, "end": 10}},
            ],
        )
        self.assertTrue(action["subtract_state"])
        self.assertEqual(action["relative_type"], "world")
        self.assertEqual(
            config["images"],
            ["observation.images.camera_top"],
        )
        raw_state_dim = sum(
            item["observation.state"]["end"] - item["observation.state"]["start"]
            for item in state["origin_keys"]
        )
        raw_action_dim = sum(
            item["action"]["end"] - item["action"]["start"] for item in action["origin_keys"]
        )
        self.assertEqual(raw_state_dim, 10)
        self.assertEqual(raw_action_dim, 10)
        self.assertLessEqual(raw_action_dim, 14)
        self.assertEqual(set(config), {"states", "actions", "images", "norm_stats"})


if __name__ == "__main__":
    unittest.main()
