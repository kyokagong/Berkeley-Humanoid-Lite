"""Approved randomization envelopes shared by capture and RLInf runtimes."""


def apply_capture_profile(cfg, *, task: str, profile: str) -> None:
    """Apply the approved first formal-data randomization envelope."""
    if profile == "baseline":
        return
    if profile not in {"formal", "heldout"}:
        raise ValueError(f"unknown randomization profile: {profile}")

    heldout = profile == "heldout"
    cfg.events.reset_robot_joints.params["position_range"] = (
        (-0.05, 0.05) if heldout else (-0.03, 0.03)
    )
    cfg.commands.left_ee_pose.ranges.pos_x = (-0.10, 0.03) if heldout else (-0.08, 0.01)
    cfg.commands.left_ee_pose.ranges.pos_y = (0.20, 0.30) if heldout else (0.22, 0.28)
    cfg.commands.left_ee_pose.ranges.pos_z = (0.43, 0.55) if heldout else (0.45, 0.53)
    cfg.commands.right_ee_pose.ranges.pos_x = cfg.commands.left_ee_pose.ranges.pos_x
    cfg.commands.right_ee_pose.ranges.pos_y = (-0.30, -0.20) if heldout else (-0.28, -0.22)
    cfg.commands.right_ee_pose.ranges.pos_z = cfg.commands.left_ee_pose.ranges.pos_z
    if task == "push":
        cfg.events.reset_object.params["x_range"] = (-0.11, -0.03) if heldout else (-0.10, -0.04)
        cfg.events.reset_object.params["y_abs_range"] = (0.225, 0.275) if heldout else (0.235, 0.265)
