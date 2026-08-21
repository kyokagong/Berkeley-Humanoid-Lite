"""Static invariants for the fixed Berkeley hand collision geometry."""

from pathlib import Path
import unittest
import xml.etree.ElementTree as ET


URDF_PATH = (
    Path(__file__).parents[2]
    / "source/berkeley_humanoid_lite_assets/data/robots/berkeley_humanoid/"
    "berkeley_humanoid_lite/urdf/berkeley_humanoid_lite.urdf"
)
HAND_LINKS = ("arm_left_hand_link", "arm_right_hand_link")


class HandCollisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = ET.parse(URDF_PATH).getroot()

    def test_both_fixed_hands_have_collision_geometry(self) -> None:
        for link_name in HAND_LINKS:
            with self.subTest(link=link_name):
                link = self.root.find(f"./link[@name='{link_name}']")
                self.assertIsNotNone(link)
                collisions = link.findall("collision")
                self.assertGreater(len(collisions), 0, f"{link_name} has no collision geometry")
                for collision in collisions:
                    geometry = collision.find("geometry")
                    self.assertIsNotNone(geometry)
                    self.assertTrue(list(geometry), f"{link_name} has an empty collision geometry")

    def test_hand_links_are_not_connected_by_active_joints(self) -> None:
        for joint in self.root.findall("joint"):
            child = joint.find("child")
            if child is not None and child.attrib.get("link") in HAND_LINKS:
                self.assertEqual(joint.attrib.get("type"), "fixed")

    def test_collision_boxes_are_mirrored_and_match_measured_mesh_sections(self) -> None:
        collisions = []
        for link_name in HAND_LINKS:
            link = self.root.find(f"./link[@name='{link_name}']")
            boxes = []
            for collision in link.findall("collision"):
                box = collision.find("geometry/box")
                self.assertIsNotNone(box, f"{link_name} collisions must use measured bounding boxes")
                size = tuple(float(value) for value in box.attrib["size"].split())
                origin = tuple(float(value) for value in collision.find("origin").attrib["xyz"].split())
                boxes.append((size, origin))
            collisions.append(boxes)

        self.assertEqual(collisions[0], collisions[1])
        expected = (
            ((0.035, 0.03, 0.057), (-0.0025, -0.002, -0.1045)),
            ((0.034, 0.01, 0.019), (-0.00025, 0.001, -0.0665)),
            ((0.059, 0.07448, 0.057), (-0.0035, 0.01576, -0.0285)),
        )
        self.assertEqual(len(collisions[0]), len(expected))
        for actual_box, expected_box in zip(collisions[0], expected):
            for actual_values, measured_values in zip(actual_box, expected_box):
                for actual, measured in zip(actual_values, measured_values):
                    self.assertAlmostEqual(actual, measured, places=5)


if __name__ == "__main__":
    unittest.main()
