"""Validate both fixed-hand collision boxes with real Isaac PhysX contacts."""

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--side", choices=("left", "right", "both"), default="both")
parser.add_argument("--gap", type=float, default=0.001)
parser.add_argument(
    "--output",
    type=Path,
    default=Path("outputs/vla/asset_validation/hand_collision_validation.json"),
)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args = parser.parse_args()
app = AppLauncher(args).app


import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse  # noqa: E402
from pxr import PhysxSchema  # noqa: E402

from berkeley_humanoid_lite_assets.robots.berkeley_humanoid_lite import HUMANOID_LITE_CFG  # noqa: E402


HAND_LINKS = ("arm_left_hand_link", "arm_right_hand_link")
HAND_BOX_CENTER = (-0.0025, -0.002, -0.1045)
HAND_BOX_HALF_SIZE = (0.0175, 0.015, 0.0285)
CUBE_SIZE = 0.02


def _cube_cfg(prim_path: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=1.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0,
                dynamic_friction=0.8,
            ),
            activate_contact_sensors=True,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 2.0)),
    )


def _place_cube_on_hand(
    cube: RigidObject,
    hand_position: torch.Tensor,
    hand_quaternion: torch.Tensor,
) -> None:
    center_l = torch.tensor(HAND_BOX_CENTER, device=hand_position.device)
    half_size = torch.tensor(HAND_BOX_HALF_SIZE, device=hand_position.device)
    center_w = hand_position + quat_apply(hand_quaternion, center_l)
    rotation = matrix_from_quat(hand_quaternion)
    face_normal_w = rotation[:, 2]
    if face_normal_w[2] < 0:
        face_normal_w = -face_normal_w
    face_center_w = center_w + face_normal_w * half_size[2]
    cube_position = face_center_w.clone()
    cube_position[2] += CUBE_SIZE / 2 + args.gap
    pose = torch.cat((cube_position, torch.tensor([1.0, 0.0, 0.0, 0.0], device=hand_position.device)))
    cube.write_root_pose_to_sim(pose.unsqueeze(0))
    cube.write_root_velocity_to_sim(torch.zeros((1, 6), device=hand_position.device))


def main() -> None:
    if args.steps < 4:
        raise ValueError("--steps must be at least 4 to include impact and contact")
    selected_sides = ("left", "right") if args.side == "both" else (args.side,)
    hand_links = tuple(f"arm_{side}_hand_link" for side in selected_sides)
    cube_paths = tuple(f"/World/Cube{side.title()}" for side in selected_sides)

    print("[validation] creating simulation", flush=True)
    sim = SimulationContext(SimulationCfg(dt=0.005, device=args.device))
    light_cfg = sim_utils.DomeLightCfg(intensity=2500.0)
    light_cfg.func("/World/Light", light_cfg)

    print("[validation] spawning robot", flush=True)
    robot_cfg = HUMANOID_LITE_CFG.replace(prim_path="/World/Robot")
    robot_cfg.spawn.articulation_props.fix_root_link = True
    robot_cfg.spawn.activate_contact_sensors = True
    robot = Articulation(robot_cfg)

    print("[validation] spawning cubes", flush=True)
    cubes = (
        tuple(RigidObject(_cube_cfg(cube_path)) for cube_path in cube_paths)
    )
    relevant_prims = [
        str(prim.GetPath())
        for prim in sim.stage.Traverse()
        if "hand" in str(prim.GetPath()).lower() or "Cube" in str(prim.GetPath())
    ]
    print(f"[validation] relevant prims: {relevant_prims}", flush=True)
    contact_reporters = [
        sim.stage.GetPrimAtPath(path).HasAPI(PhysxSchema.PhysxContactReportAPI)
        for path in cube_paths
    ]
    print(f"[validation] contact reporter APIs: {contact_reporters}", flush=True)

    print("[validation] resetting simulation", flush=True)
    sim.reset()
    print("[validation] simulation reset complete", flush=True)
    robot.reset()
    for cube in cubes:
        cube.reset()
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    robot.set_joint_position_target(robot.data.default_joint_pos)
    robot.write_data_to_sim()
    sim.step(render=False)
    robot.update(sim.get_physics_dt())
    for cube in cubes:
        cube.update(sim.get_physics_dt())

    hand_ids = [robot.find_bodies(hand_link)[0][0] for hand_link in hand_links]
    hand_positions = [robot.data.body_pos_w[0, body_id].clone() for body_id in hand_ids]
    hand_quaternions = [robot.data.body_quat_w[0, body_id].clone() for body_id in hand_ids]
    for cube, hand_position, hand_quaternion in zip(cubes, hand_positions, hand_quaternions):
        _place_cube_on_hand(cube, hand_position, hand_quaternion)
    robot.set_joint_position_target(robot.data.default_joint_pos)
    robot.write_data_to_sim()
    print(
        "[validation] hand poses: "
        + str(
            [
                {
                    "position": robot.data.body_pos_w[0, body_id].detach().cpu().tolist(),
                    "quaternion": robot.data.body_quat_w[0, body_id].detach().cpu().tolist(),
                }
                for body_id in hand_ids
            ]
        ),
        flush=True,
    )

    gravity = torch.tensor((0.0, 0.0, -9.81), device=robot.device)
    for step in range(args.steps):
        if step % 2 == 0:
            print(f"[validation] physics step {step}/{args.steps}", flush=True)
        sim.step(render=False)
    print("[validation] physics steps complete", flush=True)
    for cube in cubes:
        cube.update(sim.get_physics_dt())
    print("[validation] final cube state synchronized", flush=True)
    final_velocities = [cube.data.root_lin_vel_w[0].clone() for cube in cubes]
    print("[validation] final velocities read", flush=True)
    force_window_seconds = args.steps * sim.get_physics_dt()
    mean_forces = [
        0.05 * (final / force_window_seconds - gravity)
        for final in final_velocities
    ]
    final_cube_speed = [float(torch.linalg.vector_norm(velocity).item()) for velocity in final_velocities]
    force_magnitudes = [float(torch.linalg.vector_norm(force).item()) for force in mean_forces]
    force_directions = [force / torch.linalg.vector_norm(force) for force in mean_forces]
    if len(force_directions) == 2:
        mirrored_right_direction = force_directions[1].clone()
        mirrored_right_direction[1] *= -1
        normal_similarity = float(torch.dot(force_directions[0], mirrored_right_direction).item())
    else:
        normal_similarity = 1.0
    print("[validation] force metrics computed", flush=True)
    final_cube_positions = [cube.data.root_pos_w[0].detach().cpu().tolist() for cube in cubes]
    hand_half_size = torch.tensor(HAND_BOX_HALF_SIZE, device=robot.device)
    cube_half_size = torch.full((3,), CUBE_SIZE / 2, device=robot.device)
    overlap_axes = []
    penetrations = []
    for cube, hand_position, hand_quaternion in zip(cubes, hand_positions, hand_quaternions):
        cube_center_l = quat_apply_inverse(hand_quaternion, cube.data.root_pos_w[0] - hand_position)
        cube_half_size_l = torch.abs(matrix_from_quat(hand_quaternion).T) @ cube_half_size
        overlaps = hand_half_size + cube_half_size_l - torch.abs(
            cube_center_l - torch.tensor(HAND_BOX_CENTER, device=robot.device)
        )
        overlap_axes.append(overlaps.detach().cpu().tolist())
        penetrations.append(float(torch.min(overlaps).item()) if torch.all(overlaps > 0) else 0.0)
    print("[validation] final positions read", flush=True)

    metrics = {
        "steps": args.steps,
        "state_sync_count": 1,
        "normal_force_window_steps": args.steps,
        "dt_seconds": sim.get_physics_dt(),
        "hand_links": list(hand_links),
        "hand_box_center_m": list(HAND_BOX_CENTER),
        "hand_box_size_m": [2 * value for value in HAND_BOX_HALF_SIZE],
        "cube_size_m": CUBE_SIZE,
        "contact_reporter_api_present": contact_reporters,
        "normal_force_source": "cube finite-difference acceleration minus gravity",
        "mean_normal_force_n": [force.detach().cpu().tolist() for force in mean_forces],
        "mean_normal_force_magnitude_n": force_magnitudes,
        "mirrored_normal_direction_similarity": normal_similarity,
        "final_cube_position_m": final_cube_positions,
        "final_cube_speed_m_s": final_cube_speed,
        "final_local_overlap_axes_m": overlap_axes,
        "final_penetration_m": penetrations,
    }

    failures = []
    if not all(contact_reporters):
        failures.append("one or both cubes are missing the real PhysX contact reporter API")
    if any(not torch.isfinite(force).all() for force in mean_forces):
        failures.append("non-finite contact force")
    if any(magnitude < 0.2 for magnitude in force_magnitudes):
        failures.append("one or both hands did not produce a final cube contact")
    if len(force_directions) == 2 and normal_similarity < 0.98:
        failures.append(f"asymmetric contact normals: cosine={normal_similarity:.6f}")
    if any(direction[2].item() < 0.8 for direction in force_directions):
        failures.append("cube support normals are not aligned with world gravity")
    if any(speed > 2.0 for speed in final_cube_speed):
        failures.append(f"explosive cube velocity: {max(final_cube_speed):.6f} m/s")
    if any(penetration > 0.003 for penetration in penetrations):
        failures.append(f"excessive final penetration: {max(penetrations):.6f} m")
    if any(not torch.isfinite(torch.tensor(position)).all() for position in final_cube_positions):
        failures.append("non-finite cube position")

    metrics["passed"] = not failures
    metrics["failures"] = failures
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    if failures:
        raise RuntimeError("; ".join(failures))


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)
