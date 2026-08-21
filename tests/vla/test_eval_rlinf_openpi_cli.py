from __future__ import annotations

import pytest

from scripts.vla.eval_rlinf_openpi import _env_cfg, build_parser, resolve_cli_args, wilson_interval


def test_cli_resolves_paths_and_freezes_actor_only_dimensions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(
        [
            "--task",
            "Isaac-Berkeley-Humanoid-Lite-FixedHand-Reach-v0",
            "--actor-dir",
            "actor",
            "--openpi-config",
            "pi05_berkeley_reach",
            "--seed-registry",
            "registry.json",
            "--split",
            "schema_smoke",
            "--num-episodes",
            "2",
            "--num-envs",
            "1",
            "--denoise-steps",
            "5",
            "--action-horizon",
            "10",
            "--execute-steps",
            "5",
            "--output",
            "report.json",
        ]
    )

    resolved = resolve_cli_args(args)

    assert resolved.actor_dir.is_absolute()
    assert resolved.seed_registry.is_absolute()
    assert resolved.output.is_absolute()
    assert resolved.action_horizon == 10
    assert resolved.execute_steps == 5


def test_cli_rejects_non_single_env_or_wrong_horizon(tmp_path):
    parser = build_parser()
    common = [
        "--actor-dir",
        str(tmp_path / "actor"),
        "--seed-registry",
        str(tmp_path / "registry.json"),
        "--output",
        str(tmp_path / "report.json"),
    ]
    with pytest.raises(ValueError, match="num-envs"):
        resolve_cli_args(parser.parse_args([*common, "--num-envs", "2"]))
    with pytest.raises(ValueError, match="action-horizon"):
        resolve_cli_args(parser.parse_args([*common, "--action-horizon", "9"]))


def test_wilson_interval_contains_observed_rate():
    low, high = wilson_interval(successes=1, total=2)

    assert 0.0 < low < 0.5 < high < 1.0


def test_video_dir_enables_existing_record_video_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = resolve_cli_args(
        build_parser().parse_args(
            [
                "--actor-dir",
                "actor",
                "--seed-registry",
                "registry.json",
                "--video-dir",
                "videos",
                "--output",
                "report.json",
            ]
        )
    )

    cfg = _env_cfg(seed=1, profile="formal", max_episode_steps=200, video_dir=args.video_dir)

    assert args.video_dir == (tmp_path / "videos").resolve()
    assert cfg.video_cfg.save_video is True
    assert cfg.video_cfg.video_base_dir == str(args.video_dir)
