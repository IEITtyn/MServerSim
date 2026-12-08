#!/usr/bin/env python3
"""Build the full Gem5 stack from source; optionally clean the runtime cache.

This script automates the "从头构建 Gem5" workflow documented in README.md:

  1. Pull the base Docker image, pinned to an immutable digest.
  2. Initialise the platform submodule and verify it is at the gitlink-pinned
     commit (a non-empty directory is no longer assumed to be correct).
  3. Build ``build/VEGA_X86/gem5.opt`` inside the container via scons.
  4. Build the m5 C library ``util/m5/build/x86/out/libm5.a`` that the
     kernels link against.
  5. Build the kernel binaries ``kernel/GEMM/bin/GEMM`` and
     ``kernel/AllReduce_cc/bin/AllReduce_cc`` (the adapter's ``-c`` payloads).
  6. By default, keeps all cached data. Two opt-in actions are available:
     - ``--clean-runtime-cache`` removes only the git-ignored runtime cache
       directory ``pre_result/.run_cache/``.
     - ``--invalidate-reference --yes`` moves the optional local table
       ``pre_result/GEMM`` into a timestamped ``.invalidated/`` subdirectory.

Usage::

    python3 sim_projects/supernode_gem5/scripts/gem5_build.py
    python3 sim_projects/supernode_gem5/scripts/gem5_build.py --skip-pull
    python3 sim_projects/supernode_gem5/scripts/gem5_build.py --skip-submodule
    python3 sim_projects/supernode_gem5/scripts/gem5_build.py --jobs 16
    python3 sim_projects/supernode_gem5/scripts/gem5_build.py --clean-runtime-cache
    python3 sim_projects/supernode_gem5/scripts/gem5_build.py --invalidate-reference --yes

After the build completes, run the simulation batch::

    MSERVER_SIM_PARALLELISM=4 \\
        ./MServerSim sim_projects/supernode_gem5/scripts/run_generated_serving_configs_supernode_dsv3.sh
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CYCLE_SIM_DIR = _REPO_ROOT / "simulators" / "Gem5" / "cycle_sim"
_PLATFORM_DIR = _CYCLE_SIM_DIR / "platform"
_PRE_RESULT_DIR = _CYCLE_SIM_DIR / "pre_result"
_RUN_CACHE_DIR = _PRE_RESULT_DIR / ".run_cache"
_QUARANTINE_DIR = _PRE_RESULT_DIR / ".invalidated"
_KERNEL_GEMM_DIR = _CYCLE_SIM_DIR / "kernel" / "GEMM"
_KERNEL_GEMM_BIN = _KERNEL_GEMM_DIR / "bin" / "GEMM"
_KERNEL_ALLREDUCE_DIR = _CYCLE_SIM_DIR / "kernel" / "AllReduce_cc"
_KERNEL_ALLREDUCE_BIN = _KERNEL_ALLREDUCE_DIR / "bin" / "AllReduce_cc"
_M5_DIR = _PLATFORM_DIR / "util" / "m5"
_M5_TARGET = "build/x86/out/libm5.a"
_SUBMODULE_REL = "simulators/Gem5/cycle_sim/platform"
_DOCKER_IMAGE = (
    "ghcr.io/gem5/gcn-gpu:v24-0@"
    "sha256:9c1c322bf4571a9f9d0b3f20c742ebf4b1e16e6193d7d5224ed97579923c2daf"
)
_GEM5_TARGET = "build/VEGA_X86/gem5.opt"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    """Run *cmd* and stream output to the current terminal."""
    print(f"[gem5_build] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _run_optional(cmd: list[str], *, cwd: Path | None = None) -> bool:
    """Run *cmd*, return True on success, False on non-zero exit."""
    print(f"[gem5_build] $ {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    return result.returncode == 0


def _docker_run(workdir: Path, args: list[str]) -> None:
    """Run *args* inside the gcn-gpu container.

    Mounts ``cycle_sim/`` (the common parent of ``platform/`` and ``kernel/``)
    so the kernel Makefiles' relative ``GEM5_PATH?= ../../platform`` resolves
    inside the container.
    """
    pwd = str(_CYCLE_SIM_DIR)
    cmd = [
        "docker", "run", "--rm",
        "-v", f"{pwd}:{pwd}",
        "-w", str(workdir),
        "-u", f"{os.getuid()}:{os.getgid()}",
        _DOCKER_IMAGE,
        *args,
    ]
    _run(cmd)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def step_pull_image(image: str) -> None:
    """Pull the gcn-gpu Docker image."""
    print("\n=== Step 1: Pull Docker image ===", flush=True)
    _run(["docker", "pull", image])


def _submodule_expected_commit(repo_root: Path) -> str:
    """Return the gitlink SHA recorded in the superproject index."""
    out = subprocess.check_output(
        ["git", "ls-tree", "HEAD", _SUBMODULE_REL],
        cwd=repo_root,
        text=True,
    )
    # "<mode> commit <sha>\t<path>"
    return out.split()[2]


def _submodule_actual_commit() -> str | None:
    """Return the platform submodule's checked-out HEAD, or None if absent."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=_PLATFORM_DIR,
        text=True,
        capture_output=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def step_init_submodule(repo_root: Path, *, skip: bool) -> None:
    """Initialise the platform submodule and verify it is at the pinned commit."""
    print("\n=== Step 2: Initialise and verify gem5 submodule ===", flush=True)

    expected = _submodule_expected_commit(repo_root)
    print(f"[gem5_build] Pinned platform commit: {expected}")

    if skip:
        print("[gem5_build] --skip-submodule: skipping update/init.")
    else:
        _run(
            ["git", "submodule", "update", "--init", _SUBMODULE_REL],
            cwd=repo_root,
        )

    actual = _submodule_actual_commit()
    if actual != expected:
        print(
            f"[gem5_build] ERROR: platform submodule is at {actual}, expected "
            f"{expected}. A non-empty directory does not guarantee a "
            "reproducible environment; refusing to build.",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"[gem5_build] Platform submodule verified at {expected}")


def _require_submodule() -> None:
    """Fail early if the platform submodule has not been initialised."""
    if not (_PLATFORM_DIR / "SConstruct").exists():
        print(
            f"[gem5_build] ERROR: {_PLATFORM_DIR} is not an initialised "
            "submodule (missing SConstruct). Run with submodule init, or "
            "execute:\n"
            f"  git submodule update --init {_SUBMODULE_REL}",
            file=sys.stderr,
        )
        sys.exit(1)


def step_build_gem5(jobs: int) -> None:
    """Build VEGA_X86/gem5.opt inside the gcn-gpu container."""
    print("\n=== Step 3: Build VEGA_X86/gem5.opt ===", flush=True)
    _require_submodule()
    _docker_run(_PLATFORM_DIR, ["scons", "-sQ", f"-j{jobs}", _GEM5_TARGET])
    built = _PLATFORM_DIR / _GEM5_TARGET
    if built.exists():
        print(f"[gem5_build] Build artefact ready: {built}")
    else:
        print(f"[gem5_build] WARNING: {built} not found after build.", file=sys.stderr)
        sys.exit(1)


def step_build_m5() -> None:
    """Build the m5 C library (libm5.a) that the kernels link against."""
    print("\n=== Step 4: Build util/m5 library (libm5.a) ===", flush=True)
    _require_submodule()
    if not (_M5_DIR / "SConstruct").exists():
        print(f"[gem5_build] ERROR: {_M5_DIR}/SConstruct not found.", file=sys.stderr)
        sys.exit(1)
    _docker_run(_M5_DIR, ["scons", "-sQ", _M5_TARGET])
    built = _M5_DIR / _M5_TARGET
    if built.exists():
        print(f"[gem5_build] m5 library ready: {built}")
    else:
        print(f"[gem5_build] WARNING: {built} not found after build.", file=sys.stderr)
        sys.exit(1)


def _build_kernel(kernel_dir: Path, bin_path: Path) -> None:
    """Build one HIP kernel binary inside the container."""
    if not (kernel_dir / "Makefile").exists():
        print(f"[gem5_build] ERROR: {kernel_dir}/Makefile not found.", file=sys.stderr)
        sys.exit(1)
    _docker_run(kernel_dir, ["make"])
    if bin_path.exists():
        print(f"[gem5_build] Kernel ready: {bin_path}")
    else:
        print(f"[gem5_build] WARNING: {bin_path} not found after build.", file=sys.stderr)
        sys.exit(1)


def step_build_kernels() -> None:
    """Build the GEMM and AllReduce kernel binaries used by the adapter."""
    print("\n=== Step 5: Build GEMM and AllReduce kernels ===", flush=True)
    _build_kernel(_KERNEL_GEMM_DIR, _KERNEL_GEMM_BIN)
    _build_kernel(_KERNEL_ALLREDUCE_DIR, _KERNEL_ALLREDUCE_BIN)


def step_clean_runtime_cache() -> None:
    """Remove only the git-ignored runtime cache directory (.run_cache/).

    The optional local GEMM table is kept.
    """
    print("\n=== Step 6: Clean runtime performance cache ===", flush=True)
    if not _RUN_CACHE_DIR.exists():
        print(f"[gem5_build] {_RUN_CACHE_DIR} does not exist, nothing to clean.")
        return
    shutil.rmtree(_RUN_CACHE_DIR)
    print(f"[gem5_build] Removed runtime cache directory: {_RUN_CACHE_DIR}")


def _reference_files() -> list[Path]:
    """Select the optional local GEMM reference table."""
    table = _PRE_RESULT_DIR / "GEMM"
    return [table] if not table.is_symlink() and table.is_file() else []


def step_invalidate_reference(assume_yes: bool) -> None:
    """Quarantine (never delete) the optional local pre_result/GEMM table.

    Prints the exact files that would be affected, then — only with --yes —
    moves them into a timestamped subdirectory of .invalidated/ so they remain
    traceable instead of being deleted.
    """
    print("\n=== Step 6: Invalidate reference performance data ===", flush=True)
    targets = _reference_files()
    if not targets:
        print(
            f"[gem5_build] No reference files found under {_PRE_RESULT_DIR}; "
            "nothing to invalidate."
        )
        return

    print("[gem5_build] Reference data that would be invalidated:")
    for target in targets:
        print(f"  - {target}")

    if not assume_yes:
        print(
            "[gem5_build] Not moving anything. Re-run with --yes to move these "
            "files into the quarantine directory (they are never deleted)."
        )
        return

    dest = _QUARANTINE_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest.mkdir(parents=True, exist_ok=False)
    for target in targets:
        shutil.move(str(target), str(dest / target.name))
        print(f"[gem5_build] Quarantined {target} -> {dest / target.name}")
    print(
        f"[gem5_build] {len(targets)} reference file(s) moved to {dest}. "
        "Restore by moving them back to pre_result/."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build the full Gem5 stack (gem5.opt, m5 lib, kernels); optionally "
            "clean the runtime cache or invalidate reference data."
        ),
    )
    parser.add_argument(
        "--jobs", "-j", type=int, default=os.cpu_count() or 4,
        help="Number of parallel scons jobs (default: CPU count).",
    )
    parser.add_argument(
        "--skip-pull", action="store_true",
        help="Skip pulling the Docker image.",
    )
    parser.add_argument(
        "--skip-submodule", action="store_true",
        help="Skip git submodule update/init, but still verify the pinned commit.",
    )
    parser.add_argument(
        "--clean-runtime-cache", action="store_true",
        help="Remove only the git-ignored runtime cache directory "
             "(pre_result/.run_cache/); the local GEMM table is kept.",
    )
    parser.add_argument(
        "--invalidate-reference", action="store_true",
        help="Quarantine the optional local pre_result/GEMM table "
             "(never delete); requires --yes.",
    )
    parser.add_argument(
        "--yes", "-y", action="store_true",
        help="Confirm the --invalidate-reference move.",
    )
    args = parser.parse_args()

    if not args.skip_pull:
        step_pull_image(_DOCKER_IMAGE)

    step_init_submodule(_REPO_ROOT, skip=args.skip_submodule)

    step_build_gem5(args.jobs)
    step_build_m5()
    step_build_kernels()

    if args.clean_runtime_cache:
        step_clean_runtime_cache()

    if args.invalidate_reference:
        step_invalidate_reference(args.yes)

    if not args.clean_runtime_cache and not args.invalidate_reference:
        print("\n=== Step 6: Cache handling ===", flush=True)
        print(
            "[gem5_build] Keeping all cached data. Pass --clean-runtime-cache to "
            "remove only the git-ignored runtime cache (pre_result/.run_cache/), "
            "or --invalidate-reference to quarantine the local GEMM table."
        )

    print("\n=== Done ===", flush=True)
    print("Build artefacts ready:")
    print(f"  gem5.opt : {_PLATFORM_DIR / _GEM5_TARGET}")
    print(f"  libm5.a  : {_M5_DIR / _M5_TARGET}")
    print(f"  GEMM     : {_KERNEL_GEMM_BIN}")
    print(f"  AllReduce: {_KERNEL_ALLREDUCE_BIN}")
    print("To run the simulation batch:")
    print(
        "  MSERVER_SIM_PARALLELISM=4 "
        "./MServerSim sim_projects/supernode_gem5/scripts/"
        "run_generated_serving_configs_supernode_dsv3.sh"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
