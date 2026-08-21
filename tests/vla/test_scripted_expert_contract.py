"""Pure contract tests using Jacobians captured from the real Isaac articulation."""

import json
import unittest
from pathlib import Path

import torch

from scripts.vla.scripted_expert import (
    QUALIFIED_DLS_DAMPING,
    QUALIFIED_DLS_GAIN,
    QUALIFIED_DLS_NULLSPACE_GAIN,
    QUALIFIED_DLS_ONLY_DISTANCE_M,
    QUALIFIED_DLS_PHASE_STEPS,
    QUALIFIED_POSTURE_SERVO_GAIN,
    QUALIFIED_POSTURE_MAX_DELTA_RAD,
    QUALIFIED_POSTURE_GUIDE_STEPS,
    QUALIFIED_JOINT_SAFETY_MARGIN_RAD,
    blend_qualified_posture_action,
    damped_least_squares_targets,
    integrate_dls_action,
    jerk_limited_targets,
    inset_joint_limits,
    qualified_posture_blend_for_step,
    qualified_planner_contract,
    task_id_for,
)


FIXTURE = Path("outputs/vla/expert/kinematics_sample.json")


class ScriptedExpertContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not FIXTURE.exists():
            raise RuntimeError("real kinematics fixture is missing: run scripts/vla/capture_kinematics.py")
        cls.data = json.loads(FIXTURE.read_text())

    def test_real_jacobians_produce_safe_absolute_targets(self) -> None:
        current = torch.tensor(self.data["joint_position"], dtype=torch.float32)
        hands = torch.tensor(self.data["hand_position_world"], dtype=torch.float32)
        target = torch.tensor(self.data["target_position_world"], dtype=torch.float32)
        jacobian = torch.tensor(self.data["position_jacobian"], dtype=torch.float32)
        selected = torch.tensor(self.data["selected_hand"], dtype=torch.long)
        lower = torch.tensor(self.data["lower"], dtype=torch.float32)
        upper = torch.tensor(self.data["upper"], dtype=torch.float32)

        result = damped_least_squares_targets(
            current,
            hands,
            target,
            jacobian,
            selected,
            lower,
            upper,
            damping=0.05,
            gain=0.8,
            max_delta=0.08,
        )

        self.assertEqual(result.shape, (2, 10))
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.all(result >= lower))
        self.assertTrue(torch.all(result <= upper))
        self.assertLessEqual(float(torch.max(torch.abs(result - current))), 0.080001)
        self.assertTrue(torch.equal(result[0, 5:], current[0, 5:]))
        self.assertTrue(torch.equal(result[1, :5], current[1, :5]))

        for batch, hand in enumerate(selected.tolist()):
            arm_slice = slice(0, 5) if hand == 0 else slice(5, 10)
            error = target[batch] - hands[batch, hand]
            predicted_error = error - jacobian[batch, hand, :, arm_slice] @ (
                result[batch, arm_slice] - current[batch, arm_slice]
            )
            self.assertLess(torch.linalg.vector_norm(predicted_error), torch.linalg.vector_norm(error))

    def test_reach_task_id_is_registered_id_once(self) -> None:
        self.assertEqual(task_id_for("reach"), "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0")

    def test_real_jacobians_support_joint_centering_nullspace(self) -> None:
        current = torch.tensor(self.data["joint_position"], dtype=torch.float32)
        hands = torch.tensor(self.data["hand_position_world"], dtype=torch.float32)
        target = torch.tensor(self.data["target_position_world"], dtype=torch.float32)
        jacobian = torch.tensor(self.data["position_jacobian"], dtype=torch.float32)
        selected = torch.tensor(self.data["selected_hand"], dtype=torch.long)
        lower = torch.tensor(self.data["lower"], dtype=torch.float32)
        upper = torch.tensor(self.data["upper"], dtype=torch.float32)

        result = damped_least_squares_targets(
            current,
            hands,
            target,
            jacobian,
            selected,
            lower,
            upper,
            damping=0.02,
            gain=0.8,
            max_delta=0.08,
            nullspace_gain=0.05,
        )

        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.all(result >= lower))
        self.assertTrue(torch.all(result <= upper))
        self.assertLessEqual(float(torch.max(torch.abs(result - current))), 0.080001)
        self.assertTrue(torch.equal(result[0, 5:], current[0, 5:]))
        self.assertTrue(torch.equal(result[1, :5], current[1, :5]))

    def test_nullspace_can_follow_a_qualified_posture_guide(self) -> None:
        current = torch.zeros(1, 10)
        hands = torch.zeros(1, 2, 3)
        target = torch.zeros(1, 3)
        jacobian = torch.zeros(1, 2, 3, 10)
        jacobian[0, 0, :, :3] = torch.eye(3)
        guide = current.clone()
        guide[0, 4] = 0.5

        result = damped_least_squares_targets(
            current,
            hands,
            target,
            jacobian,
            torch.tensor([0]),
            -torch.ones(1, 10),
            torch.ones(1, 10),
            nullspace_gain=0.1,
            posture_target=guide,
        )

        self.assertGreater(float(result[0, 4]), 0.0)
        self.assertTrue(torch.equal(result[0, 5:], current[0, 5:]))

    def test_qualified_posture_guide_can_escape_a_local_dls_solution(self) -> None:
        current = torch.zeros(1, 10)
        guide = current.clone()
        guide[0, :3] = 0.5
        result = damped_least_squares_targets(
            current,
            torch.zeros(1, 2, 3),
            torch.zeros(1, 3),
            torch.zeros(1, 2, 3, 10),
            torch.tensor([0]),
            -torch.ones(1, 10),
            torch.ones(1, 10),
            posture_target=guide,
            posture_gain=0.5,
        )

        self.assertTrue(torch.all(result[0, :3] > 0.0))
        self.assertLessEqual(float(torch.max(torch.abs(result - current))), 0.080001)

    def test_qualified_posture_blend_preserves_action_and_joint_limits(self) -> None:
        current = torch.zeros(1, 10)
        action = blend_qualified_posture_action(
            current,
            -torch.full_like(current, 0.08),
            torch.ones_like(current),
            -torch.ones_like(current),
            torch.ones_like(current),
            max_delta=0.08,
            posture_blend=0.95,
        )
        self.assertTrue(torch.all(action > 0.0))
        self.assertLessEqual(float(action.abs().max()), 0.080001)

    def test_qualified_posture_servo_does_not_overshoot_ik_target(self) -> None:
        self.assertEqual(QUALIFIED_DLS_DAMPING, 0.05)
        self.assertEqual(QUALIFIED_DLS_GAIN, 1.2)
        self.assertEqual(QUALIFIED_DLS_NULLSPACE_GAIN, 0.0)
        self.assertEqual(QUALIFIED_DLS_ONLY_DISTANCE_M, 0.04)
        self.assertEqual(QUALIFIED_DLS_PHASE_STEPS, 80)
        self.assertEqual(QUALIFIED_POSTURE_SERVO_GAIN, 1.0)
        self.assertEqual(QUALIFIED_POSTURE_MAX_DELTA_RAD, 0.08)
        self.assertEqual(QUALIFIED_POSTURE_GUIDE_STEPS, 10)
        self.assertEqual(QUALIFIED_JOINT_SAFETY_MARGIN_RAD, 0.05)
        current = torch.full((1, 10), 0.04)
        target = torch.full((1, 10), 0.05)
        action = blend_qualified_posture_action(
            current,
            target,
            target,
            -torch.ones_like(current),
            torch.ones_like(current),
            max_delta=0.08,
            posture_blend=1.0,
            posture_servo_gain=QUALIFIED_POSTURE_SERVO_GAIN,
        )
        self.assertTrue(torch.all(action >= current))
        self.assertTrue(torch.all(action <= target))

    def test_planner_joint_limits_are_strictly_inset(self) -> None:
        lower, upper = inset_joint_limits(
            -torch.ones(1, 10),
            torch.ones(1, 10),
            margin=QUALIFIED_JOINT_SAFETY_MARGIN_RAD,
        )
        self.assertTrue(torch.allclose(lower, torch.full_like(lower, -0.95)))
        self.assertTrue(torch.allclose(upper, torch.full_like(upper, 0.95)))

    def test_qualified_planner_periodically_reseeds_the_ik_branch(self) -> None:
        blends = [qualified_posture_blend_for_step(step) for step in range(82)]
        self.assertEqual(blends[:10], [1.0] * 10)
        self.assertEqual(blends[10:], [0.0] * 72)
        self.assertEqual(qualified_posture_blend_for_step(90), 1.0)
        self.assertEqual(qualified_posture_blend_for_step(100), 0.0)
        self.assertEqual(qualified_posture_blend_for_step(90, target_distance_m=0.04), 0.0)
        self.assertEqual(qualified_posture_blend_for_step(90, target_distance_m=0.039), 0.0)
        self.assertEqual(qualified_posture_blend_for_step(90, target_distance_m=0.041), 1.0)

    def test_dls_integrator_preserves_tracking_error_without_breaking_safety_bounds(self) -> None:
        current = torch.zeros(1, 10)
        previous = torch.full((1, 10), 0.01)
        instantaneous = torch.full((1, 10), 0.02)
        integrated = integrate_dls_action(
            previous,
            instantaneous,
            current,
            -torch.full((1, 10), 0.06),
            torch.full((1, 10), 0.06),
            max_delta=0.08,
        )
        self.assertTrue(torch.allclose(integrated, torch.full((1, 10), 0.03)))
        saturated = integrate_dls_action(
            integrated,
            torch.full((1, 10), 0.08),
            current,
            -torch.full((1, 10), 0.06),
            torch.full((1, 10), 0.06),
            max_delta=0.08,
        )
        self.assertTrue(torch.allclose(saturated, torch.full((1, 10), 0.06)))

    def test_shared_planner_contract_matches_real_p0_report(self) -> None:
        report = json.loads(Path("outputs/vla/expert/reach_planner_qualification_v3.json").read_text())
        self.assertEqual(
            qualified_planner_contract(report["planner_contract"]["joint_names"], device="cuda:0"),
            report["planner_contract"],
        )

    def test_rejects_wrong_contract_shape(self) -> None:
        with self.assertRaises(ValueError):
            damped_least_squares_targets(
                torch.zeros(1, 9),
                torch.zeros(1, 2, 3),
                torch.zeros(1, 3),
                torch.zeros(1, 2, 3, 10),
                torch.zeros(1, dtype=torch.long),
                torch.zeros(1, 10),
                torch.ones(1, 10),
            )
        with self.assertRaises(ValueError):
            damped_least_squares_targets(
                torch.zeros(1, 10),
                torch.zeros(1, 2, 3),
                torch.zeros(1, 3),
                torch.zeros(1, 2, 3, 10),
                torch.zeros(1, dtype=torch.long),
                -torch.ones(1, 10),
                torch.ones(1, 10),
                nullspace_gain=-0.01,
            )

    def test_jerk_limiter_bounds_command_derivatives(self) -> None:
        position = torch.zeros(1, 2)
        velocity = torch.zeros_like(position)
        acceleration = torch.zeros_like(position)
        history = []

        for _ in range(20):
            position, velocity, acceleration = jerk_limited_targets(
                position,
                velocity,
                acceleration,
                torch.tensor([[1.0, -1.0]]),
                dt=0.04,
                max_velocity=1.5,
                max_acceleration=20.0,
                max_jerk=300.0,
            )
            history.append(position.clone())

        actions = torch.cat(history)
        action_velocity = torch.diff(actions, dim=0) / 0.04
        action_acceleration = torch.diff(action_velocity, dim=0) / 0.04
        action_jerk = torch.diff(action_acceleration, dim=0) / 0.04
        self.assertLessEqual(float(action_velocity.abs().max()), 1.50001)
        self.assertLessEqual(float(action_acceleration.abs().max()), 20.0001)
        self.assertLessEqual(float(action_jerk.abs().max()), 300.01)

    def test_jerk_limiter_keeps_internal_state_at_joint_limit(self) -> None:
        position = torch.tensor([[0.99]])
        velocity = torch.tensor([[1.0]])
        acceleration = torch.tensor([[10.0]])
        position, velocity, acceleration = jerk_limited_targets(
            position,
            velocity,
            acceleration,
            torch.tensor([[1.0]]),
            dt=0.04,
            max_velocity=1.5,
            max_acceleration=20.0,
            max_jerk=300.0,
            lower=torch.tensor([[-1.0]]),
            upper=torch.tensor([[1.0]]),
        )
        self.assertEqual(float(position[0, 0]), 1.0)
        self.assertEqual(float(velocity[0, 0]), 0.0)
        self.assertEqual(float(acceleration[0, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()
