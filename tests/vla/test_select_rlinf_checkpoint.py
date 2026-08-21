from __future__ import annotations

import hashlib

import pytest

from scripts.vla.select_rlinf_checkpoint import choose_candidate, verify_candidate_source


def _candidate(tmp_path, step, metric, non_finite=0):
    actor = tmp_path / f"step_{step}" / "actor"
    weight = actor / "model_state_dict" / "full_weights.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(f"real-weight-{step}".encode())
    checksum = hashlib.sha256(weight.read_bytes()).hexdigest()
    return {
        "step": step,
        "actor_dir": str(actor),
        "source_weight_sha256": checksum,
        "metrics": {"first_action_mae_rad": metric, "non_finite_count": non_finite},
    }


def test_selection_excludes_nonfinite_and_tie_breaks_to_earlier_step(tmp_path):
    candidates = [
        _candidate(tmp_path, 500, 0.02),
        _candidate(tmp_path, 1000, 0.01, non_finite=1),
        _candidate(tmp_path, 1500, 0.02),
    ]

    selected = choose_candidate(
        candidates, metric_key="first_action_mae_rad", direction="min"
    )

    assert selected["step"] == 500


def test_selection_rejects_missing_or_changed_source_weight(tmp_path):
    candidate = _candidate(tmp_path, 500, 0.02)
    verify_candidate_source(candidate)
    weight = (
        tmp_path / "step_500" / "actor" / "model_state_dict" / "full_weights.pt"
    )
    weight.write_bytes(b"changed-after-evaluation")
    with pytest.raises(ValueError, match="checksum changed"):
        verify_candidate_source(candidate)
    weight.unlink()
    with pytest.raises(FileNotFoundError, match="source actor weight"):
        verify_candidate_source(candidate)


def test_selection_fails_when_every_candidate_is_nonfinite(tmp_path):
    with pytest.raises(ValueError, match="no finite candidate"):
        choose_candidate(
            [_candidate(tmp_path, 500, 0.01, non_finite=2)],
            metric_key="first_action_mae_rad",
            direction="min",
        )
