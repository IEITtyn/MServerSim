#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline provenance check for the vendored ``simulators/aiconfigurator/`` tree.

This script is deliberately self-contained: it needs no network access, no
GitHub token and no checkout of the upstream repository.  It compares the
frozen upstream blob list in ``upstream_tree.tsv`` against the files that
actually exist in this checkout, classifying every path into one of four
categories:

    identical  - same path, same Git blob SHA-1 (byte-for-byte upstream file)
    modified   - same path, different SHA (MServerSim change; listed in the
                 manifest and marked inside the file per Apache-2.0 4(b))
    omitted    - upstream file deliberately not vendored (tests / rust tests)
    added      - local file with no upstream counterpart (expected: zero)

Usage, from the repository root or anywhere else::

    python3 src/verify_provenance.py              # verify
    python3 src/verify_provenance.py --write-csv  # regenerate

The frozen manifest files (``upstream_tree.tsv`` and ``provenance.csv``) stay
in ``docs/third_party/``; this script only reads and regenerates them.

``--write-csv`` is needed only after a vendored file is intentionally changed;
run it, review the diff, and commit the updated ``provenance.csv`` together
with the source change.

Blob SHA-1 values are computed from the working-tree bytes (Git's
``blob <size>\\0<content>`` rule), not from the index, so the check is correct
even when a change has not been staged yet.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path

UPSTREAM_REPO = "ai-dynamo/aiconfigurator"
UPSTREAM_COMMIT = "3ca9506cc26e473a8faa5e63af068180e8f221f2"
UPSTREAM_COMMIT_DATE = "2026-06-03T17:26:13Z"
VENDOR_PREFIX = "simulators/aiconfigurator/"
EXPECTED = {"identical": 1056, "modified": 15, "omitted": 112, "added": 1}
STATUS_ORDER = {"modified": 0, "added": 1, "omitted": 2, "identical": 3}

# Short, human-readable reason for each MServerSim change.  These are the only
# files that carry an in-file "Modified by the MServerSim project" notice or an
# equivalent description in THIRD_PARTY_LICENSES.md.
MODIFIED_NOTES = {
    "pyproject.toml": "Updated NumPy requirement for PyArrow 26.0.1.",
    "src/aiconfigurator/sdk/common.py": "Added W4A4 MXFP4 GEMM/MoE mappings including block scales and legacy supplement INT8 graph labels.",
    "src/aiconfigurator/sdk/config.py": "Added named operator quantization and independent dispatch/combine/Attention precision fields.",
    "src/aiconfigurator/sdk/models/__init__.py": "Applied explicit precision overrides after model construction.",
    "src/aiconfigurator/sdk/models/deepseek.py": "Corrected MLA decode output-projection input width and built configured Dense/MoE layer counts with TP/MTP scaling.",
    "rust/aiconfigurator-core/Cargo.lock": "Updated anyhow to 1.0.103 and rustix to 1.1.6 and serde_json to 1.0.157 after OSV review; same versions mirrored in the added workspace lockfile.",
    ".github/workflows/copyright-check.ps1": "Added REUSE ignore markers around SPDX template strings; runtime unchanged.",
    "tools/perf_database/audit_kernel_source.py": "Added REUSE ignore markers around SPDX template strings; runtime unchanged.",
    ".gitattributes": (
        "Removed upstream Git LFS smudge/clean filters; kept the parquet -text "
        "rule. ATTRIBUTIONS.md is stored as a regular blob in this tree."
    ),
    "ATTRIBUTIONS.md": (
        "Upstream LFS pointer replaced with the full upstream LFS payload "
        "(SHA-256 c738fb502dd5ca0afdb72bca0e53924b8aeac3246177e47c5ad68230328e0625, "
        "203847 bytes). Attribution text is unchanged."
    ),
    "src/aiconfigurator/sdk/backends/base_backend.py": (
        "Functional change: context-phase timing is dispatched through "
        "MServerSim WorkloadAdapter (run_dependency_phase / "
        "summarize_phase_results) instead of the upstream per-operator query "
        "loop, to carry backend dispatch, dependency context and provenance."
    ),
    "src/aiconfigurator/sdk/models/helpers.py": (
        "Added QWEN3VL_MOE to _MOE_MODEL_FAMILIES so Qwen3-VL MoE "
        "architectures resolve as MoE models; applied named precision overrides and independent communication/Attention dtypes."
    ),
    "src/aiconfigurator/sdk/operations/elementwise.py": (
        "Removed two unused instance attributes that leaked into generated "
        "workload JSON; deprecated positional parameters kept for callers. "
        "No timing or numerical behavior changed."
    ),
    "src/aiconfigurator/sdk/operations/embedding.py": (
        "Removed two unused instance attributes that leaked into generated "
        "workload JSON; deprecated positional parameters kept for callers. "
        "No timing or numerical behavior changed."
    ),
    "src/aiconfigurator/sdk/utils.py": (
        "Added a warning branch for Qwen3VL configs missing vision_config "
        "instead of silently omitting vision-encoder parameters; retained DeepSeek dense-layer and MoE-frequency metadata."
    ),
}

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".pyd", ".so", ".egg-info"}


def here() -> Path:
    return Path(__file__).resolve().parent


def repo_root() -> Path:
    # src/ -> repository root
    return here().parent


def manifest_dir() -> Path:
    """Frozen upstream manifest files live with the provenance documentation."""
    return repo_root() / "docs" / "third_party"


def load_upstream(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2 or len(parts[1]) != 40:
                raise ValueError(f"{path}:{lineno}: malformed 'path<TAB>sha' row")
            if parts[0] in result:
                raise ValueError(f"{path}:{lineno}: duplicate path {parts[0]}")
            result[parts[0]] = parts[1]
    return result


def blob_sha(path: Path) -> str:
    data = path.read_bytes()
    digest = hashlib.sha1()
    digest.update(b"blob %d\0" % len(data))
    digest.update(data)
    return digest.hexdigest()


def local_paths(root: Path) -> list[str]:
    """Return vendored-relative paths of tracked files, in a stable order."""
    vendor = root / VENDOR_PREFIX
    try:
        raw = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "-z", "--", VENDOR_PREFIX],
            stderr=subprocess.DEVNULL,
        )
        paths = [p.decode("utf-8") for p in raw.split(b"\0") if p]
    except (OSError, subprocess.CalledProcessError):
        print(
            "warning: git unavailable; falling back to directory walk "
            "(untracked files may be included)",
            file=sys.stderr,
        )
        paths = []
        for dirpath, dirnames, filenames in os.walk(vendor):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                if Path(name).suffix in SKIP_SUFFIXES or name == ".DS_Store":
                    continue
                full = Path(dirpath) / name
                paths.append(full.relative_to(root).as_posix())
    prefix_len = len(VENDOR_PREFIX)
    return sorted(
        p[prefix_len:] for p in paths if p.startswith(VENDOR_PREFIX)
    )


def classify(root: Path) -> list[dict[str, str]]:
    upstream = load_upstream(manifest_dir() / "upstream_tree.tsv")
    vendor = root / VENDOR_PREFIX
    local: dict[str, str] = {}
    for rel in local_paths(root):
        full = vendor / rel
        if not full.is_file():
            raise FileNotFoundError(f"tracked file missing on disk: {full}")
        local[rel] = blob_sha(full)

    rows: list[dict[str, str]] = []
    for path in set(upstream) | set(local):
        up_sha = upstream.get(path, "")
        loc_sha = local.get(path, "")
        if up_sha and loc_sha:
            status = "identical" if up_sha == loc_sha else "modified"
        elif up_sha:
            status = "omitted"
        else:
            status = "added"
        note = MODIFIED_NOTES.get(path, "") if status == "modified" else ""
        rows.append(
            {
                "status": status,
                "path": path,
                "upstream_blob_sha": up_sha,
                "local_blob_sha": loc_sha,
                "note": note,
            }
        )
    rows.sort(key=lambda r: (STATUS_ORDER[r["status"]], r["path"]))
    return rows


FIELDS = ["status", "path", "upstream_blob_sha", "local_blob_sha", "note"]


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["path"]: row for row in csv.DictReader(fh)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=repo_root(),
        help="repository root containing simulators/aiconfigurator/ "
        "(default: inferred from this script's location)",
    )
    parser.add_argument(
        "--write-csv",
        action="store_true",
        help="regenerate provenance.csv from the current working tree",
    )
    args = parser.parse_args()

    root = args.repo_root.resolve()
    if not (root / VENDOR_PREFIX).is_dir():
        parser.error(f"no {VENDOR_PREFIX} under {root}")

    rows = classify(root)
    counts = {k: sum(1 for r in rows if r["status"] == k) for k in EXPECTED}

    print(f"Upstream          : {UPSTREAM_REPO} @ {UPSTREAM_COMMIT} ({UPSTREAM_COMMIT_DATE})")
    print(f"Repository root   : {root}")
    print(f"Upstream blobs    : {sum(1 for r in rows if r['upstream_blob_sha'])}")
    print(f"Local blobs       : {sum(1 for r in rows if r['local_blob_sha'])}")
    for status in ("identical", "modified", "omitted", "added"):
        flag = "OK" if counts[status] == EXPECTED[status] else "MISMATCH"
        print(f"  {status:<10}: {counts[status]:5d}  (expected {EXPECTED[status]:5d})  {flag}")

    csv_path = manifest_dir() / "provenance.csv"
    if args.write_csv:
        write_csv(rows, csv_path)
        print(f"\nWrote {csv_path.relative_to(root)} ({len(rows)} rows).")
        return 0 if counts == EXPECTED else 1

    if counts != EXPECTED:
        print("\nRESULT: FAIL - classification counts differ from the recorded baseline.",
              file=sys.stderr)
        return 1
    if not csv_path.is_file():
        print("\nRESULT: FAIL - required provenance.csv is missing.", file=sys.stderr)
        return 1

    recorded = read_csv(csv_path)
    diffs = []
    for row in rows:
        old = recorded.get(row["path"])
        if old is None:
            diffs.append(f"  NEW     {row['path']}")
        elif any(old.get(k, "") != row[k] for k in FIELDS):
            diffs.append(f"  CHANGED {row['path']} ({old['status']} -> {row['status']})")
    for path in set(recorded) - {r["path"] for r in rows}:
        diffs.append(f"  GONE    {path}")

    if diffs:
        print("\nRESULT: FAIL - working tree differs from provenance.csv:", file=sys.stderr)
        for line in diffs[:30]:
            print(line, file=sys.stderr)
        if len(diffs) > 30:
            print(f"  ... and {len(diffs) - 30} more", file=sys.stderr)
        return 1
    print(f"\nRESULT: PASS - working tree matches {csv_path.name} "
          f"({len(rows)} rows, all four categories verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
