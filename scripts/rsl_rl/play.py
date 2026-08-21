"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Environment seed for deterministic evaluation.")
parser.add_argument("--nominal", action="store_true", help="Disable domain randomization for nominal evaluation.")
parser.add_argument("--export_only", action="store_true", help="Export the checkpoint and exit without playback.")
parser.add_argument("--deployment_config", type=str, default=None, help="Deployment YAML output path.")
parser.add_argument("--num_steps", type=int, default=None, help="Stop after this many deterministic policy steps.")
parser.add_argument("--metrics_output", type=str, default=None, help="Write episode metrics as JSON.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.num_steps is not None and args_cli.num_steps <= 0:
    parser.error("--num_steps must be positive")
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for installed RSL-RL version."""

import importlib.metadata as metadata

installed_version = metadata.version("rsl-rl-lib")

"""Rest everything follows."""

import hashlib
import json
import os

import gymnasium as gym
import torch

from rsl_rl.runners import OnPolicyRunner
from omegaconf import OmegaConf

import isaaclab.utils.string as string_utils
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg

# Import extensions to set up environment tasks
import berkeley_humanoid_lite.tasks  # noqa: F401


def _tensor_value(value):
    """Convert a scalar or per-environment tensor to YAML-safe values."""
    if isinstance(value, torch.Tensor):
        value = value[0] if value.ndim > 1 else value
        return value.detach().cpu().tolist()
    return value


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _export_interface(env, task_name, deployment_joint_names):
    """Describe the exact policy observation and action slices used by Isaac Lab."""
    unwrapped = env.unwrapped
    observation_terms = []
    start = 0
    names = unwrapped.observation_manager.active_terms["policy"]
    dims = unwrapped.observation_manager.group_obs_term_dim["policy"]
    cfgs = unwrapped.observation_manager._group_obs_term_cfgs["policy"]
    for name, shape, cfg in zip(names, dims, cfgs, strict=True):
        size = int(torch.tensor(shape).prod())
        observation_terms.append(
            {
                "name": name,
                "slice": [start, start + size],
                "scale": _tensor_value(cfg.scale),
                "clip": _tensor_value(cfg.clip),
            }
        )
        start += size

    action_terms = []
    start = 0
    for name, term in unwrapped.action_manager._terms.items():
        joint_ids = term._joint_ids
        if isinstance(joint_ids, slice):
            joint_ids = list(range(unwrapped.scene[term.cfg.asset_name].num_joints))[joint_ids]
        articulation_joint_ids = list(joint_ids)
        deployment_joint_ids = [deployment_joint_names.index(name) for name in term._joint_names]
        entry = {
            "name": name,
            "class": term.__class__.__name__,
            "raw_slice": [start, start + term.action_dim],
            "joint_names": list(term._joint_names),
            "deployment_joint_indices": deployment_joint_ids,
            "articulation_joint_indices": articulation_joint_ids,
            "scale": _tensor_value(term._scale),
        }
        if term.__class__.__name__ == "JointPositionToLimitsAction":
            limits = term._asset.data.soft_joint_pos_limits[0, articulation_joint_ids].detach().cpu()
            entry.update(
                transform="scale_then_clip_to_unit_then_unscale_to_soft_joint_limits",
                soft_joint_limits=limits.tolist(),
            )
        else:
            entry.update(transform="affine", offset=_tensor_value(term._offset))
        action_terms.append(entry)
        start += term.action_dim

    return {
        "interface_version": "berkeley_wbc_v1" if "WholeBody" in task_name else "berkeley_locomotion_v1",
        "observation_terms": observation_terms,
        "action_terms": action_terms,
    }


def main():
    """Play with RSL-RL agent."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
    env_cfg.observations.policy.enable_corruption = False
    if hasattr(env_cfg.commands, "arm_joint_reference"):
        env_cfg.commands.arm_joint_reference.warmup_steps = -1
        env_cfg.commands.arm_joint_reference.ramp_steps = 0
    if args_cli.nominal:
        env_cfg.events.physics_material.params.update(
            static_friction_range=(1.0, 1.0), dynamic_friction_range=(1.0, 1.0)
        )
        env_cfg.events.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
        env_cfg.events.add_all_joint_default_pos.params["pos_distribution_params"] = (0.0, 0.0)
        gains = env_cfg.events.scale_all_actuator_torque_constant.params
        gains.update(stiffness_distribution_params=(1.0, 1.0), damping_distribution_params=(1.0, 1.0))
        env_cfg.events.reset_base.params.update(
            pose_range={"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
            velocity_range={axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
        )
        env_cfg.events.reset_robot_joints.params.update(position_range=(1.0, 1.0), velocity_range=(0.0, 0.0))
        env_cfg.events.base_external_force_torque.params.update(force_range=(0.0, 0.0), torque_range=(0.0, 0.0))
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    ppo_runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
    ppo_runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
    validation_obs = env.get_observations()
    validation_tensor = validation_obs["policy"][: min(64, env.num_envs)].detach().cpu()
    with torch.inference_mode():
        actor_output = policy(validation_obs)[: validation_tensor.shape[0]].detach().cpu()
        jit_output = torch.jit.load(os.path.join(export_model_dir, "policy.pt"))(validation_tensor)
    actor_jit_max_abs_diff = float(torch.max(torch.abs(actor_output - jit_output)))
    torch.save(validation_tensor, os.path.join(export_model_dir, "validation_observations.pt"))

    # === export the yaml config for deployment ===
    num_joints = len(env_cfg.scene.robot.init_state.joint_pos)

    # we take the joint order defined from the init joint state entry
    joint_names = [name for name in env_cfg.scene.robot.init_state.joint_pos.keys()]
    init_joint_pos = [v for v in env_cfg.scene.robot.init_state.joint_pos.values()]

    joint_kp = torch.zeros(num_joints, device=env.unwrapped.device)
    joint_kd = torch.zeros(num_joints, device=env.unwrapped.device)
    effort_limits = torch.zeros(num_joints, device=env.unwrapped.device)
    
    # extract the configurations from the actuator groups
    for group in env_cfg.scene.robot.actuators.values():
        # string util method expects a dict
        match_expr_list = [expr for expr in group.joint_names_expr]
        match_expr_dict = {expr: None for expr in match_expr_list}

        indicies, _, _ = string_utils.resolve_matching_names_values(match_expr_dict, joint_names, preserve_order=True)
        joint_kp[indicies] = group.stiffness
        joint_kd[indicies] = group.damping
        effort_limits[indicies] = group.effort_limit

    interface = _export_interface(env, args_cli.task, joint_names)
    is_wbc = len(interface["action_terms"]) > 1

    deploy_config = {
        # === Policy configurations ===
        "policy_checkpoint_path": f"{export_model_dir}/policy.onnx",
        "source_checkpoint_sha256": _sha256(resume_path),
        "model_sha256": _sha256(os.path.join(export_model_dir, "policy.onnx")),
        "jit_model_sha256": _sha256(os.path.join(export_model_dir, "policy.pt")),
        "actor_jit_max_abs_diff": actor_jit_max_abs_diff,
        "validation_observations_sha256": _sha256(
            os.path.join(export_model_dir, "validation_observations.pt")
        ),

        # === Networking configurations ===
        "ip_robot_addr": "127.0.0.1",
        "ip_policy_obs_port": 10000,
        "ip_host_addr": "127.0.0.1",
        "ip_policy_acs_port": 10001,

        # === Physics configurations ===
        "control_dt": 0.004,   # 250 Hz
        "policy_dt": env_cfg.sim.dt * env_cfg.decimation,      # 25 Hz
        "physics_dt": 0.0005,    # 2000 Hz
        "cutoff_freq": 1000,
        "policy_hz": round(1.0 / (env_cfg.sim.dt * env_cfg.decimation)),
        "training_physics_hz": round(1.0 / env_cfg.sim.dt),

        # === Articulation configurations ===
        "num_joints": num_joints,
        "joints": joint_names,
        "joint_kp": joint_kp.tolist(),
        "joint_kd": joint_kd.tolist(),
        "effort_limits": effort_limits.tolist(),
        "default_base_position": env_cfg.scene.robot.init_state.pos,
        "default_joint_positions": init_joint_pos,

        # === Observation configurations ===
        "num_observations": env.observation_space["policy"].shape[-1],
        "observation_dim": env.observation_space["policy"].shape[-1],
        "history_length": env_cfg.observations.policy.actions.history_length,
        "observation_terms": interface["observation_terms"],

        # === Command configurations ===
        # sample a command
        "command_velocity": env_cfg.observations.policy.velocity_commands.func(
            env.unwrapped, env_cfg.observations.policy.velocity_commands.params["command_name"]
            )[0].tolist(),

        # === Action configurations ===
        "num_actions": env.action_space.shape[-1],
        "action_dim": env.action_space.shape[-1],
        "command_dim": 13 if is_wbc else 3,
        "action_terms": interface["action_terms"],
        "action_limit_lower": -10000,
        "action_limit_upper": 10000,
        "interface_version": interface["interface_version"],
    }
    if not is_wbc:
        term = interface["action_terms"][0]
        deploy_config.update(action_scale=term["scale"], action_indices=term["deployment_joint_indices"])
    else:
        deploy_config["contract_version"] = "berkeley_whole_body_v1"
        deploy_config["arm_command_joint_names"] = interface["action_terms"][0]["joint_names"]
        deploy_config["command_arm_joint_reference"] = env.unwrapped.command_manager.get_command(
            "arm_joint_reference"
        )[0].tolist()
        deploy_config["deployment_status"] = "simulator_export_only_lowlevel_consumer_update_required"
    if not os.path.exists("configs"):
        os.makedirs("configs")
    deployment_config = args_cli.deployment_config
    if deployment_config is None:
        deployment_config = (
            "configs/wbc_policy_latest.yaml" if is_wbc else "configs/policy_latest.yaml"
        )
    OmegaConf.save(deploy_config, deployment_config)

    if args_cli.export_only:
        env.close()
        return

    # reset environment
    obs = env.get_observations()
    timestep = 0
    episode_count = 0
    timeout_count = 0
    failure_count = 0
    metric_sums = {}
    arm_command = env.unwrapped.command_manager._terms.get("arm_joint_reference")
    arm_errors = []
    moving_masks = []
    nonfinite_action_values = 0
    soft_limit_violation_values = 0
    hard_limit_violation_values = 0
    max_abs_raw_action = 0.0
    min_soft_limit_margin_rad = float("inf")
    min_hard_limit_margin_rad = float("inf")
    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            if args_cli.metrics_output:
                nonfinite_action_values += int((~torch.isfinite(actions)).sum())
                max_abs_raw_action = max(max_abs_raw_action, float(actions.abs().max()))
            # env stepping
            obs, _, dones, extras = env.step(actions)
            policy.reset(dones)
        if args_cli.metrics_output and arm_command is not None:
            robot = env.unwrapped.scene[arm_command.cfg.asset_name]
            limits = robot.data.soft_joint_pos_limits
            margin = torch.minimum(robot.data.joint_pos - limits[..., 0], limits[..., 1] - robot.data.joint_pos)
            soft_limit_violation_values += int((margin < 0.0).sum())
            min_soft_limit_margin_rad = min(min_soft_limit_margin_rad, float(margin.min()))
            hard_limits = robot.data.joint_pos_limits
            hard_margin = torch.minimum(
                robot.data.joint_pos - hard_limits[..., 0], hard_limits[..., 1] - robot.data.joint_pos
            )
            hard_limit_violation_values += int((hard_margin < 0.0).sum())
            min_hard_limit_margin_rad = min(min_hard_limit_margin_rad, float(hard_margin.min()))
            error = robot.data.joint_pos[:, arm_command.joint_ids] - arm_command.command
            base_command = env.unwrapped.command_manager.get_command("base_velocity")
            moving = (torch.linalg.vector_norm(base_command[:, :2], dim=1) > 0.05) | (base_command[:, 2].abs() > 0.05)
            arm_errors.append(error.detach().cpu())
            moving_masks.append(moving.detach().cpu())
        timestep += 1
        done_count = int(dones.sum())
        if done_count:
            episode_count += done_count
            time_outs = extras["time_outs"].bool()
            timeout_count += int((dones.bool() & time_outs).sum())
            failure_count += int((dones.bool() & ~time_outs).sum())
            for name, value in extras.get("log", {}).items():
                if name.startswith("Episode_Termination/"):
                    continue
                value = float(torch.as_tensor(value).mean())
                metric_sums[name] = metric_sums.get(name, 0.0) + done_count * value
        if (args_cli.video and timestep == args_cli.video_length) or (
            args_cli.num_steps is not None and timestep == args_cli.num_steps
        ):
            break

    if args_cli.metrics_output:
        if episode_count == 0:
            raise RuntimeError("No completed episodes; increase --num_steps before writing metrics")
        metrics = {
            "steps": timestep,
            "num_envs": env.num_envs,
            "episodes": episode_count,
            "timeout_rate": timeout_count / episode_count,
            "failure_rate": failure_count / episode_count,
            "safety": {
                "nonfinite_action_values": nonfinite_action_values,
                "soft_limit_violation_values": soft_limit_violation_values,
                "hard_limit_violation_values": hard_limit_violation_values,
                "max_abs_raw_action": max_abs_raw_action,
                "min_soft_limit_margin_rad": (
                    None if min_soft_limit_margin_rad == float("inf") else min_soft_limit_margin_rad
                ),
                "min_hard_limit_margin_rad": (
                    None if min_hard_limit_margin_rad == float("inf") else min_hard_limit_margin_rad
                ),
            },
            "metrics": {name: value / episode_count for name, value in metric_sums.items()},
        }
        if arm_errors:
            errors = torch.cat(arm_errors)
            moving = torch.cat(moving_masks)
            per_joint_rmse = torch.sqrt(torch.mean(errors.square(), dim=0))
            metrics["arm_tracking"] = {
                "joint_names": list(arm_command.joint_names),
                "per_joint_rmse_rad": per_joint_rmse.tolist(),
                "per_joint_p95_abs_rad": torch.quantile(errors.abs(), 0.95, dim=0).tolist(),
                "mean_joint_rmse_rad": float(per_joint_rmse.mean()),
                "standing_rmse_rad": float(torch.sqrt(torch.mean(errors[~moving].square()))),
                "moving_rmse_rad": float(torch.sqrt(torch.mean(errors[moving].square()))),
            }
        os.makedirs(os.path.dirname(os.path.abspath(args_cli.metrics_output)), exist_ok=True)
        with open(args_cli.metrics_output, "w", encoding="utf-8") as output_file:
            json.dump(metrics, output_file, indent=2, sort_keys=True)
        print(f"[INFO] Evaluation metrics written to: {args_cli.metrics_output}")

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
