#!/usr/bin/env python3
"""Create a minimal MServerSim adapter module without overwriting source files."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def class_name(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_"))


def module_source(name: str, kind: str) -> str:
    request_name = f"{class_name(name)}SimulationRequest"
    return f'''from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class {request_name}:
    """Normalized input for the {name} {kind} simulator."""

    op_name: str
    op_class: str
    params: dict[str, Any]
    runtime_kwargs: dict[str, Any]


def build_{name}_simulation_request(
    *,
    op_name: str,
    op_class: str,
    params: dict[str, Any],
    runtime_kwargs: dict[str, Any],
) -> {request_name}:
    return {request_name}(
        op_name=op_name,
        op_class=op_class,
        params=dict(params),
        runtime_kwargs=dict(runtime_kwargs),
    )


def run_{name}_simulation(request: {request_name}) -> dict[str, Any]:
    """Invoke {name} and return MServerSim's adapter result contract."""
    raise NotImplementedError(
        "Implement backend request conversion, execution, and result parsing before registration."
    )
'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Lowercase backend name, e.g. foosim")
    parser.add_argument("--kind", required=True, choices=("compute", "communication"))
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()

    name = args.name.lower()
    if not NAME_RE.fullmatch(name):
        parser.error("--name must use lowercase letters, digits, and underscores and start with a letter")
    repo = args.repo.resolve()
    target_dir = repo / "src" / "adapters"
    launcher = repo / "MServerSim"
    cli = repo / "src" / "cli.py"
    if not launcher.is_file() or not cli.is_file() or not target_dir.is_dir():
        parser.error(f"--repo is not an MServerSim repository: {repo}")
    target = target_dir / f"{name}_adapter.py"
    if target.exists():
        print(f"Refusing to overwrite existing adapter: {target}", file=sys.stderr)
        return 2
    target.write_text(module_source(name, args.kind), encoding="utf-8")
    print(target)
    print("Next: implement the adapter, register it in workload_adapter.py, then add tests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
