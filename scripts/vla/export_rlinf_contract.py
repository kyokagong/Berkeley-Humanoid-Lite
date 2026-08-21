"""Export the frozen Berkeley fixed-arm contract for RLInf consumers."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

def contract_bytes() -> bytes:
    """Return the canonical, human-readable contract representation."""
    from berkeley_humanoid_lite.tasks.manipulation.contracts import arm_contract_manifest

    return (json.dumps(arm_contract_manifest(), indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_contract(output: Path) -> str:
    """Write a new contract, refusing to replace different existing content."""
    output = Path(output)
    payload = contract_bytes()
    if output.exists():
        if output.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite different contract: {output}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file, or an identical existing export")
    args = parser.parse_args()

    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(headless=True).app
    try:
        digest = write_contract(args.output)
        print(f"{digest}  {args.output.resolve()}")
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
