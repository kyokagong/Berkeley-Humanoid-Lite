"""Small Isaac-runtime contract check for the WBC schedule and joint order."""

from isaaclab.app import AppLauncher


def test_wbc_contract():
    from berkeley_humanoid_lite.tasks.locomanipulation.tracking import mdp
    from berkeley_humanoid_lite.tasks.manipulation.contracts import ARM_JOINT_NAMES
    from berkeley_humanoid_lite_assets.robots.berkeley_humanoid_lite import HUMANOID_LITE_JOINTS

    assert tuple(HUMANOID_LITE_JOINTS[:10]) == tuple(ARM_JOINT_NAMES)
    assert tuple(mdp.ARM_NEUTRAL_POSITIONS) == tuple(ARM_JOINT_NAMES)
    assert mdp.command_curriculum_scale(24_000, 24_000, 48_000) == 0.0
    assert mdp.command_curriculum_scale(48_000, 24_000, 48_000) == 0.5
    assert mdp.command_curriculum_scale(72_000, 24_000, 48_000) == 1.0
    assert mdp.command_curriculum_scale(0, -1, 0) == 1.0
    neutral = tuple(mdp.ARM_NEUTRAL_POSITIONS.values())
    for left, right in zip(neutral[:5], neutral[5:]):
        assert abs(left + right) < 1.0e-6


if __name__ == "__main__":
    simulation_app = AppLauncher(headless=True).app
    try:
        test_wbc_contract()
    finally:
        simulation_app.close()
