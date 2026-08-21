import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

from berkeley_humanoid_lite.tasks.manipulation.contracts import arm_contract_manifest
from scripts.vla.export_rlinf_contract import write_contract


EXPECTED_ARM_JOINT_NAMES = [
    "arm_left_shoulder_pitch_joint",
    "arm_left_shoulder_roll_joint",
    "arm_left_shoulder_yaw_joint",
    "arm_left_elbow_pitch_joint",
    "arm_left_elbow_roll_joint",
    "arm_right_shoulder_pitch_joint",
    "arm_right_shoulder_roll_joint",
    "arm_right_shoulder_yaw_joint",
    "arm_right_elbow_pitch_joint",
    "arm_right_elbow_roll_joint",
]


def tearDownModule():
    simulation_app.close()


class RlInfContractManifestTest(unittest.TestCase):
    def test_manifest_freezes_the_runtime_contract(self):
        contract = arm_contract_manifest()

        self.assertEqual(contract["version"], "berkeley_fixed_arm_v1")
        self.assertEqual(contract["joint_names"], EXPECTED_ARM_JOINT_NAMES)
        self.assertEqual(contract["state"], {"shape": [10], "dtype": "float32"})
        self.assertEqual(
            contract["action"],
            {
                "shape": [10],
                "dtype": "float32",
                "type": "absolute_joint_position",
                "unit": "rad",
            },
        )
        self.assertEqual(contract["camera_names"], ["camera_top"])
        self.assertEqual(contract["camera_shape"], [224, 224, 3])
        self.assertEqual(contract["camera_dtype"], "uint8")
        self.assertEqual(contract["physics_hz"], 200)
        self.assertEqual(contract["control_hz"], 20)
        self.assertEqual(contract["max_action_delta_rad"], 0.08)

    def test_export_writes_canonical_json_and_sha256(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "contract.json"

            digest = write_contract(output)

            payload = output.read_bytes()
            self.assertEqual(json.loads(payload), arm_contract_manifest())
            self.assertEqual(digest, hashlib.sha256(payload).hexdigest())

    def test_export_is_idempotent_for_identical_content(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "contract.json"

            first_digest = write_contract(output)
            second_digest = write_contract(output)

            self.assertEqual(first_digest, second_digest)

    def test_export_refuses_to_overwrite_different_content(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "contract.json"
            output.write_text("user-owned content\n", encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                write_contract(output)

            self.assertEqual(output.read_text(encoding="utf-8"), "user-owned content\n")


if __name__ == "__main__":
    unittest.main()
