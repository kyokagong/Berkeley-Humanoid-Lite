"""Acceptance test for the authoritative RLInf/OpenPI/Isaac runtime."""

from __future__ import annotations

import json
from pathlib import Path


REPORT_PATH = Path("outputs/vla/runtime/rlinf_openpi_runtime_v1.json")


def test_rlinf_openpi_runtime_report() -> None:
    """The report is written only by the real container runtime smoke check."""
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    assert report["python"].startswith("3.11.")
    assert report["cuda_available"] is True
    assert report["berkeley_task_registered"] is True
    assert report["rlinf_version"] == "0.4.0"
    assert report["openpi_import"] is True
    assert report["lerobot_pi05_import"] is True
    assert report["pi05_checkpoint_exists"] is True
    assert report["torch_changed_from_base"] is False
    assert report["cuda_tensor_smoke"] is True
    assert report["isaac_one_env_smoke"] is True
    assert report["passed"] is True
