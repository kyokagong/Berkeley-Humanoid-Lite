from __future__ import annotations

import json

import pytest

from scripts.vla.build_dataset_manifest import validate_split_isolation


def _registry(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text(
        json.dumps(
            {
                "splits": {
                    "train": [{"seed": 72001}, {"seed": 72002}],
                    "validation": [{"seed": 76001}],
                    "acceptance": [{"seed": 77001}],
                    "legacy_unreachable_audit": [{"seed": 50000}, {"seed": 50015}],
                }
            }
        )
    )
    return path


def _manifest(tmp_path, name, split, seeds, checksums, normalization_split="train"):
    path = tmp_path / f"{name}.json"
    path.write_text(
        json.dumps(
            {
                "split": split,
                "seeds": seeds,
                "initial_state_checksums": checksums,
                "normalization_source": {"split": normalization_split},
            }
        )
    )
    return path


def test_formal_splits_allow_raw_and_view_duplicates_only_within_same_split(tmp_path):
    registry = _registry(tmp_path)
    manifests = [
        _manifest(tmp_path, "train_raw", "train", [72001, 72002], ["a", "b"]),
        _manifest(tmp_path, "train_view", "train", [72001], ["a"]),
        _manifest(tmp_path, "validation_raw", "validation", [76001], ["c"]),
        _manifest(tmp_path, "validation_view", "validation", [76001], ["c"]),
    ]

    result = validate_split_isolation(registry, manifests)

    assert result["passed"] is True
    assert result["legacy_diagnostic_seeds"] == [50000, 50015]


def test_seed_or_initial_state_checksum_cannot_cross_formal_splits(tmp_path):
    registry = _registry(tmp_path)
    train = _manifest(tmp_path, "train", "train", [72001], ["same"])
    validation = _manifest(tmp_path, "validation", "validation", [76001], ["same"])
    with pytest.raises(ValueError, match="initial state checksum"):
        validate_split_isolation(registry, [train, validation])

    bad_registry = json.loads(registry.read_text())
    bad_registry["splits"]["validation"][0]["seed"] = 72001
    registry.write_text(json.dumps(bad_registry))
    validation.write_text(
        json.dumps(
            {
                "split": "validation",
                "seeds": [72001],
                "initial_state_checksums": ["different"],
                "normalization_source": {"split": "train"},
            }
        )
    )
    with pytest.raises(ValueError, match="seed leakage"):
        validate_split_isolation(registry, [train, validation])


def test_normalization_must_come_from_train_and_legacy_seeds_are_forbidden(tmp_path):
    registry = _registry(tmp_path)
    wrong_stats = _manifest(
        tmp_path, "validation", "validation", [76001], ["c"], normalization_split="validation"
    )
    with pytest.raises(ValueError, match="normalization source"):
        validate_split_isolation(registry, [wrong_stats])

    legacy = _manifest(tmp_path, "legacy", "train", [50000], ["legacy"])
    with pytest.raises(ValueError, match="legacy diagnostic"):
        validate_split_isolation(registry, [legacy])
