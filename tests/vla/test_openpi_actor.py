from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from berkeley_humanoid_lite.vla.openpi_actor import (
    OpenPIActor,
    limit_action_delta,
    materialize_actor_sidecars,
    validate_actor_artifact,
)


class DeterministicRLInfModel:
    def __init__(self):
        self.calls = 0

    def predict_action_batch(self, observation, *, mode, compute_values):
        self.calls += 1
        batch = observation["states"].shape[0]
        raw = torch.randn(batch, 10, 32)
        actions = raw[..., :10] * 0.01 + observation["states"][:, None, :]
        return actions, {"model_actions": raw}


def observation():
    return {
        "main_images": torch.zeros((1, 224, 224, 3), dtype=torch.uint8),
        "states": torch.arange(10, dtype=torch.float32).reshape(1, 10) / 10,
        "task_descriptions": ["Reach the instructed target with the selected hand."],
        "wrist_images": None,
        "extra_view_images": None,
    }


def test_actor_prediction_matches_rlinf_helper_exactly():
    model = DeterministicRLInfModel()
    obs = observation()
    torch.manual_seed(17)
    expected_actions, expected_info = model.predict_action_batch(
        obs, mode="eval", compute_values=False
    )
    actor = OpenPIActor(model, action_horizon=10, execute_steps=5)

    prediction = actor.predict_chunk(obs, seed=17)

    torch.testing.assert_close(prediction.raw_chunk, expected_info["model_actions"], atol=1e-5, rtol=0)
    torch.testing.assert_close(prediction.action_chunk, expected_actions, atol=1e-5, rtol=0)
    torch.testing.assert_close(prediction.commands, expected_actions[:, :5], atol=1e-5, rtol=0)


def test_receding_horizon_cache_and_reset_never_reuse_step_six():
    model = DeterministicRLInfModel()
    actor = OpenPIActor(model, action_horizon=10, execute_steps=5)
    obs = observation()

    first = [actor.next_action(obs, seed=3) for _ in range(5)]
    assert model.calls == 1
    assert [item.replanned for item in first] == [True, False, False, False, False]
    assert actor.pending_steps == 0

    actor.reset()
    next_episode = actor.next_action(obs, seed=4)
    assert next_episode.replanned is True
    assert model.calls == 2
    assert actor.stale_action_count == 0


def test_delta_limiter_reports_requested_and_executed_change():
    current = torch.zeros((1, 10), dtype=torch.float32)
    requested = torch.tensor([[0.2, -0.2] + [0.01] * 8], dtype=torch.float32)

    limited, requested_delta, executed_delta = limit_action_delta(
        requested, current, max_delta=0.08
    )

    torch.testing.assert_close(limited[0, :2], torch.tensor([0.08, -0.08]))
    assert np.isclose(requested_delta, 0.2)
    assert np.isclose(executed_delta, 0.08)


def test_actor_artifact_sidecars_are_required_and_tamper_checked(tmp_path):
    actor_dir = tmp_path / "actor"
    weight = actor_dir / "model_state_dict" / "full_weights.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"real-checkpoint-placeholder-for-unit-test")
    stats = tmp_path / "norm_stats.json"
    stats.write_text(json.dumps({"norm_stats": {"state": {}, "actions": {}}}))
    contract = {"version": "berkeley_fixed_arm_v1", "action": {"shape": [10]}, "joint_names": list(range(10))}
    openpi_config = {"config_name": "pi05_berkeley_reach", "action_horizon": 10, "execute_steps": 5}

    with pytest.raises(FileNotFoundError, match="norm_stats.json"):
        validate_actor_artifact(actor_dir)

    materialize_actor_sidecars(
        actor_dir,
        norm_stats_path=stats,
        contract_manifest=contract,
        openpi_config=openpi_config,
    )
    manifest = validate_actor_artifact(actor_dir)

    assert manifest["model_sha256"]
    assert manifest["contract_version"] == "berkeley_fixed_arm_v1"
    (actor_dir / "contract_manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="contract"):
        validate_actor_artifact(actor_dir)
