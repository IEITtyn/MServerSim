# Third-Party Licenses

MServerSim itself is distributed under the **MIT License** (see [`LICENSE`](LICENSE)).
This file records the third-party components vendored into this repository and
their own licenses. Their original license texts and copyright notices are kept
in place and take precedence within the respective directories.

## `simulators/aiconfigurator/` — Apache License 2.0

- **Upstream:** [ai-dynamo/aiconfigurator](https://github.com/ai-dynamo/aiconfigurator)
- **Exact source commit:** `3ca9506cc26e473a8faa5e63af068180e8f221f2`
  (`main` branch, 2026-06-03 17:26 UTC, PR #1194). This is a **commit, not a
  release tag**; see the note below.
- **Copyright:** Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
- **License:** Apache License, Version 2.0 — full text at [`simulators/aiconfigurator/LICENSE`](simulators/aiconfigurator/LICENSE)
- **SPDX:** `Apache-2.0` (declared in its `pyproject.toml` and `README.md`)
- **Usage here:** vendored as a source tree and imported via `PYTHONPATH`; it is
  also installed in editable mode from `requirements.txt` to bring in its Python
  dependencies. It is not a dependency published by this project.

### Version label clarification

`simulators/aiconfigurator/pyproject.toml` declares `version = "0.9.0"` and
uses a `setuptools` build backend. Both are **byte-for-byte upstream content
at the commit above** (identical Git blob SHA-1). The version string is an
upstream value that does **not** correspond to the `v0.9.0` release tag
(`2103aa286a822d112ea83781ad14e3e022b603d9`, 2026-05-19). MServerSim leaves
that file unmodified on purpose: its upstream version label and build backend are retained. The `maturin` / Rust
build backend appeared upstream only after `v0.10.0`; it was not removed or
reverted here.

Comparing this tree against the `v0.9.0` or `v0.10.0` tags therefore yields
many apparent differences that are upstream evolution, not MServerSim changes.
The exact blob-level comparison, the frozen upstream tree snapshot, and the
full 1,184-row manifest are in [`docs/third_party/provenance.csv`](docs/third_party/provenance.csv)
and can be re-verified offline with `src/verify_provenance.py`:

```bash
python3 src/verify_provenance.py
```

### Modifications and notices

Apache-2.0 §4 requires that redistribution retain the license, copyright
notices, and prominent notices of any modifications. Relative to the source
commit above, the vendored tree contains **1,056 byte-for-byte identical
files, 15 modified files, 112 upstream test files deliberately not vendored,
and 1 added file**. All local changes are listed here.
The copyright-check PowerShell workflow and perf-database audit tool also carry
REUSE ignore markers around SPDX template strings, with local modification notices. The ten Python
files, nested Cargo lockfile and `.gitattributes` carry an in-file
`# Modified by the MServerSim project: ...` notice immediately after their
SPDX header; `ATTRIBUTIONS.md` is described here because inserting text into
it would alter the upstream attribution wording.

Paths below are relative to the repository root.

- `simulators/aiconfigurator/src/aiconfigurator/sdk/common.py` — added W4A4
  MXFP4 GEMM/MoE mappings, including block scale storage.
- `simulators/aiconfigurator/src/aiconfigurator/sdk/config.py` — added named
  operator quantization and independent dispatch/combine/Attention precision.
- `simulators/aiconfigurator/src/aiconfigurator/sdk/models/__init__.py` —
  applies the explicit precision overrides after construction; the traversal
  and cached-weight updates are in the modified `models/helpers.py`.
- `simulators/aiconfigurator/src/aiconfigurator/sdk/models/deepseek.py` —
  corrected MLA decode output-projection dimensions and configured Dense/MoE
  counts. The modified `sdk/utils.py` retains the required layer metadata.
- `simulators/aiconfigurator/.gitattributes` — removed the upstream Git LFS
  smudge/clean filters and kept the `*.parquet -text` rule. In this tree
  `ATTRIBUTIONS.md` is a regular blob, so the filters are unnecessary and
  would make `git clone` abort on machines without `git-lfs`. The change and
  its reason are recorded inline in that file.
- `simulators/aiconfigurator/ATTRIBUTIONS.md` — upstream stores this as a Git
  LFS **pointer**; this tree stores the complete LFS payload
  (SHA-256 `c738fb502dd5ca0afdb72bca0e53924b8aeac3246177e47c5ad68230328e0625`,
  203,847 bytes). The attribution text itself is unchanged, so the notice is
  given here rather than inserted into the upstream text.
- `simulators/aiconfigurator/src/aiconfigurator/sdk/backends/base_backend.py` —
  **functional change**: context-phase timing is dispatched through
  MServerSim's `WorkloadAdapter` (`run_dependency_phase` /
  `summarize_phase_results`) instead of the upstream per-operator `op.query()`
  loop, so backend dispatch, dependency context and result provenance flow
  through the timing path.
- `simulators/aiconfigurator/src/aiconfigurator/sdk/models/helpers.py` — added
  `QWEN3VL_MOE` to `_MOE_MODEL_FAMILIES` so Qwen3-VL MoE architectures resolve
  as MoE models.
- `simulators/aiconfigurator/src/aiconfigurator/sdk/utils.py` — added a warning
  branch for Qwen3VL configs lacking `vision_config`, instead of silently
  omitting vision-encoder parameters.
- `simulators/aiconfigurator/src/aiconfigurator/sdk/operations/embedding.py`
  and `elementwise.py` — removed two unused instance attributes that were being
  serialised into generated workload JSON. The deprecated positional
  parameters are retained for callers. No timing or numerical behavior changed.

- `simulators/aiconfigurator/rust/aiconfigurator-core/Cargo.lock` — updated anyhow to 1.0.103 and rustix to 1.1.6 after the 2026-11-18 security review; updated serde_json to 1.0.157 on 2026-12-07.
- `simulators/aiconfigurator/Cargo.lock` — added the same reviewed lock at the Cargo workspace root so workspace builds actually use the pinned versions. Rust source code is unchanged.

The 112 omitted upstream files are all tests (111 under `tests/`, plus
`rust/aiconfigurator-core/tests/engine_step.rs`); each is listed individually
in [`docs/third_party/provenance.csv`](docs/third_party/provenance.csv). No
upstream non-test file was dropped; the added workspace lock is independent of the omitted tests. The
upstream `LICENSE` and all upstream copyright / SPDX headers are preserved
unmodified.

Please keep the license and these notices when copying or redistributing.

## `simulators/Gem5/cycle_sim/kernel/` — AMD MIT (kernel sources)

Two HIP kernel source files are vendored into this repository. They are
adapted from the AMD gem5 "square" example and retain the original AMD
copyright and MIT license headers.

- **Upstream:** [gem5/gem5-resources](https://github.com/gem5/gem5-resources)
  `stable` branch, `src/gpu/square/` example (adapted for GEMM and AllReduce
  benchmarks). The official example lives in the gem5-resources repository,
  not in the gem5/gem5 simulator repository.
- **Pinned reference:** the square example was last modified upstream in
  commit `b9976264fcf6624a40a9b758ae19b6d6b64e9dda` (2021-07-22, "resources:
  Update square for ROCm 4 and dGPU support") and is unchanged on the
  `stable` branch since; it is included in the `v22.0.0.2` through
  `v24.0.0.1` release tags. Blob SHAs at the current `stable` HEAD
  (`672d04917020934d452b2e767e97875c34693dee`): `square.cpp`
  `cd1ce72b42dadae4c8af84ffe8cc5dbd8242f15b`, `Makefile`
  `0e0cf02b146e74b41b39b8d35e6c8ea5cf3d9cf0`, `Makefile.default`
  `75c09672e48ba4e67586671cfdab24e41216af9f`, `README.md`
  `d5ec1c0f2552182783c8e76e2d1cd4f37b675059`, `.gitignore`
  `ba077a4031add5b3a04384f8b9cfc414efbf47dd`.
  The exact commit/tag the adaptor copied from is inferred from comparing
  file content against this official example; the adaptor should confirm the
  repository, commit/tag, path and local modifications rather than relying on
  the matching headers alone.
- **Copyright:** Copyright (c) 2015-2016 Advanced Micro Devices, Inc. All
  rights reserved.
- **License:** MIT — full text embedded in each `.cpp` file header.
- **SPDX:** `MIT`
- **Files and their individual provenance:**

  | File | Provenance | Copyright | License |
  | --- | --- | --- | --- |
  | `GEMM/GEMM.cpp` | Adapted from `square.cpp`: the AMD MIT header and `CHECK` macro are kept; the kernel body is replaced with GEMM logic; `gem5/m5ops.h` and `m5_work_begin/end` markers are added. | AMD 2015-2016 | MIT |
  | `AllReduce_cc/AllReduce_cc.cpp` | Adapted from `square.cpp`: the AMD MIT header and `CHECK` macro are kept; the kernel body is replaced with a tree-reduction AllReduce kernel; `gem5/m5ops.h` and `m5_work_begin/end` are added. | AMD 2015-2016 | MIT |
  | `GEMM/Makefile`, `AllReduce_cc/Makefile` | Adapted from the square `Makefile`: `GEM5_PATH`, `CFLAGS`/`LDFLAGS` and m5 library linking are added; the target name is changed to match the `.cpp` file. | AMD 2015-2016 | MIT |
  | `GEMM/Makefile.default`, `AllReduce_cc/Makefile.default` | Adapted from the square `Makefile.default`; `EXECUTABLE`/`CPPSRC` are left as `matmul.default`/`MatMul.cpp` and do not match the local `.cpp` files (an unfinished rename). | AMD 2015-2016 | MIT |
  | `GEMM/.gitignore`, `AllReduce_cc/.gitignore` | Verbatim copy of the square `.gitignore` (contents: `bin`). | AMD 2015-2016 | MIT |
  | `GEMM/README.md`, `AllReduce_cc/README.md` | Rewritten to describe the GEMM/AllReduce build and run steps (no longer the verbatim square README); the in-file SPDX header keeps both the project copyright and the retained AMD copyright. | IEIT 2026 + AMD 2015-2016 | MIT |

  The `REUSE.toml` file maps the `.cpp`, `Makefile`, `Makefile.default` and
  `.gitignore` files to AMD MIT with `precedence = "closest"`; the rewritten
  READMEs carry their own in-file SPDX headers.
- **Modifications:** the kernel `.cpp` files are adapted from the upstream
  square example: the compute kernel body is replaced with GEMM / AllReduce
  logic while the AMD MIT copyright header is preserved. No license text was
  modified.
- **Notices to keep:** retain the AMD `Copyright (c) 2015-2016 Advanced Micro
  Devices, Inc.` MIT header in the `.cpp` files (and the equivalent SPDX
  attribution for the companion files) when copying or redistributing.
- **Usage here:** compiled inside the `ghcr.io/gem5/gcn-gpu:v24-0` Docker
  image via `hipcc`; the resulting binary is executed by Gem5 in simulation
  mode. Source is redistributed with this repository.

Please keep the copyright notice and license text when copying or
redistributing these files.

## `simulators/Gem5/cycle_sim/platform/` — Git submodule (gem5)

The Gem5 simulator itself is referenced as a **git submodule** (gitlink), not
vendored as source blobs in this repository. The parent Git tree pins the commit; `.gitmodules` supplies the repository
URL. The submodule content is fetched on demand via
`git submodule update --init`.

- **Upstream:** [gaokai0810/gem5_msim](https://github.com/gaokai0810/gem5_msim)
  (a mirror of [gem5/gem5](https://github.com/gem5/gem5) `stable` branch).
- **Pinned commit:** `ddd4ae35adb0a3df1f1ba11e9a973a5c2f8c2944`
- **License:** the gem5 project uses **per-file licensing**. The top-level
  `LICENSE` file is BSD-style; `COPYING` states that "All files in this
  distribution (other than in the ext directory) have licenses based on the BSD
  or MIT licenses." Files under `ext/` carry their own separate licenses
  (including, but not limited to, BSD-3-Clause, MIT, MPL, Apache-2.0 and
  others). No single SPDX identifier covers the entire tree.
- **SPDX:** not applicable as a single identifier; per-file SPDX headers in the
  upstream tree are authoritative.
- **Local modifications:** the parent repository carries **no extra patches**
  on top of the submodule: the parent tree records a gitlink to the
  pinned commit `ddd4ae35adb0a3df1f1ba11e9a973a5c2f8c2944`, and no files under
  `simulators/Gem5/cycle_sim/platform/` are tracked as blobs in this
  repository. "Mirror, no local modification" therefore means only that the
  parent repository adds no patches. Whether the `gaokai0810/gem5_msim`
  mirror is byte-for-byte identical to the official `gem5/gem5` `stable`
  baseline at that commit has **not** been verified in this round; confirming
  it requires a diff against a pinned official baseline. The path constants
  in `src/adapters/gem5_adapter.py` (`_GEM5_BINARY`, `_GEM5_CONFIG`) point
  into this submodule after it is initialized and built.
- **Scope note:** the submodule was **not initialized or comprehensively
  scanned** in this round, so its contents are **not** endorsed by this
  repository's REUSE.toml annotations or SBOM. Users must run
  `git submodule update --init` to fetch the content, at which point the
  upstream per-file licenses apply. If initialized source, binaries or images
  are ever distributed, the license and dependency inventory must be extended
  to cover the submodule contents.

## Python dependencies

Runtime Python dependencies are pinned in [`requirements.txt`](requirements.txt).
Each is installed from PyPI / the vendored project and remains under its own
license (for example NumPy, pandas, SciPy, Bokeh and Plotly). Their license
texts ship with the installed packages; this repository does not redistribute
their source.

## Hardware data

The `simulators/*/data/` and `simulators/Analytics/systems/` directories contain
performance and hardware specification data used by the simulators. Refer to
the accompanying documentation in `skills/mserversim-development/references/`
for how these values are used and their limitations.

The project owner confirmed on 2026-11-18 that the six supplement perf CSVs,
calibration data, hardware YAMLs and formula caches were internally tested and
verified and approved for public release under the project's MIT licensing map.
This confirmation does not specify each sample's acquisition method. The
per-file inventory, hashes, known generation methods and remaining evidence
fields are recorded in `docs/RELEASE.md#项目数据来源台账` and `docs/data/inventory.csv`.
The 12 project data files distributed in this release are listed in
[`docs/data/inventory.csv`](docs/data/inventory.csv). The release excludes
the historical communication formula caches.

CSV lookup results carry `internal_test_verified` provenance and a conservative
estimate label until hardware measurement evidence is recorded.

## AIConfigurator provenance and modification manifest

The following sections record the exact upstream commit, local modifications, omitted files and offline verification procedure.

### 1. Upstream commit mapping

| Role | Commit | Date (UTC) | Notes |
| --- | --- | --- | --- |
| **Source of this vendored tree** | `3ca9506cc26e473a8faa5e63af068180e8f221f2` | 2026-06-03 17:26 | `main` branch, PR #1194, *"docs: refresh cli_user_guide.md to match the current CLI"*; parent `a6b5bc367133` |
| Release tag `v0.9.0` | `2103aa286a822d112ea83781ad14e3e022b603d9` | 2026-05-19 | **Not** the source. Earlier snapshot. |
| Release tag `v0.10.0` | `c5f139662be28b177ca9f62f83543bbf10f133a0` | 2026-07 | **Not** the source. Later snapshot. |

The vendored tree is a **pruned subset of that single main-branch commit**, not
a copy of any release tag. Comparing it against `v0.9.0` therefore produces a
large number of apparent "differences" that are upstream evolution between
2026-05-19 and 2026-06-03, not MServerSim changes.

`simulators/aiconfigurator/pyproject.toml` contains
`version = "0.9.0"` and a `setuptools` build backend. Both are **byte-for-byte
upstream content at `3ca9506c`** (identical Git blob SHA-1); the version string
is an upstream value that does not correspond to the `v0.9.0` release tag.
MServerSim deliberately leaves that file unmodified. Changing the version
string would create an additional modified file and a new Apache-2.0 §4(b)
notice obligation, so the clarification belongs here and in the license
summary instead.

The `maturin` / Rust build backend appeared upstream only after `v0.10.0`; it
is not something this project removed or reverted. The Rust source under `rust/` is unchanged. MServerSim updates its nested lockfile and adds a workspace-root lockfile for reproducible Cargo builds; see §5.

### 2. Classification of this checkout

`docs/third_party/provenance.csv` lists every path in the union of the upstream tree and the
vendored tree. `docs/third_party/upstream_tree.tsv` is a frozen `path <TAB> blob-sha` snapshot of
all 1,183 blobs in the upstream commit. Classifications:

| Status | Count | Meaning |
| --- | --- | --- |
| `identical` | 1,056 | Same path, same Git blob SHA-1 — byte-for-byte upstream file. |
| `modified` | 15 | Same path, different SHA — an MServerSim change (§5). |
| `omitted` | 112 | Upstream file deliberately not vendored (§4). |
| `added` | 1 | Local file with no upstream counterpart. |

There is intentionally **no "format-converted" category**: MServerSim did not
convert any data format. The upstream commit already shipped Parquet
performance data. Counts of `src/aiconfigurator/sdk/operations/` files and
performance data by baseline:

| Baseline | `.txt` perf data | `.parquet` perf data | `sdk/operations/` files |
| --- | --- | --- | --- |
| `v0.9.0` | 556 | 0 | 0 |
| `3ca9506c` (source) | 4 | 545 | 14 |
| This vendored tree | 4 | 545 | 14 |

Directories such as `src/aiconfigurator/sdk/operations/` and `collector/cases/`
were added upstream between 2026-05-19 and 2026-06-03. They are not local
additions.

#### Why tag-based comparisons report many differences

Exact Git blob SHA-1 comparisons against the two release tags:

| Compared with | Identical | Modified (same name) | Only upstream | Only local | Total differences |
| --- | --- | --- | --- | --- | --- |
| `v0.9.0` | 276 | 97 | 684 | 698 | 1,479 |
| `v0.10.0` | 831 | 227 | 406 | 13 | 646 |
| **`3ca9506c` (source)** | **1,056** | **15** | **112** | **1** | **128** |

A directory-level audit that compares against `v0.9.0` will report a similar
large number of differing entries; those are baseline drift, not evidence of a
mixed or unverifiable source tree. The last row is the authoritative one.

### 3. Apache-2.0 §4 compliance

- **§4(a)** — the upstream `LICENSE` is retained unmodified at
  `simulators/aiconfigurator/LICENSE`.
- **§4(b)** — 14 of the 15 modified files carry an in-file
  `# Modified by the MServerSim project: ...` notice (the ten Python files, the PowerShell workflow
  and `.gitattributes`, plus `pyproject.toml` and the nested Cargo lockfile). `ATTRIBUTIONS.md` is the single exception: inserting
  text into it would alter the upstream attribution wording, so its prominent
  notice is given in §5 below and in `THIRD_PARTY_LICENSES.md` instead.
- **§4(c)** — upstream copyright and SPDX headers are preserved in every
  vendored source file; `ATTRIBUTIONS.md` retains the upstream attribution
  text verbatim (see §5).
- **§4(d)** — the upstream `NOTICE` content, where present, is untouched.

### 4. Omitted upstream files (112)

All 112 omitted paths are tests and are individually listed in
`docs/third_party/provenance.csv`:

- 111 files under `tests/` (unit, e2e, and CLI tests, plus `tests/README.md`,
  `tests/__init__.py`, `tests/conftest.py`)
- 1 file: `rust/aiconfigurator-core/tests/engine_step.rs`

They were excluded because this repository vendors the library and its
performance data, not the upstream test harness, which requires upstream-only
test fixtures. No upstream non-test file was dropped. A workspace-root Cargo lockfile is added independently of the omitted tests.

### 5. MServerSim modifications (15 modified, 1 added)

Two tooling changes add REUSE ignore markers around SPDX template strings in
`.github/workflows/copyright-check.ps1` and `tools/perf_database/audit_kernel_source.py`.
Both carry local modification notices and preserve executable behavior.

Paths are relative to `simulators/aiconfigurator/`.

| File | Kind | Change |
| --- | --- | --- |
| `pyproject.toml` | Runtime dependency update | Require NumPy 2.x for PyArrow 26.0.1. |
| `rust/aiconfigurator-core/Cargo.lock` | Security dependency update | Updated anyhow 1.0.102 → 1.0.103 and rustix 1.1.4 → 1.1.6 after the 2026-11-18 OSV review; updated serde_json to 1.0.157 on 2026-12-07. |
| `Cargo.lock` | Added build lock | Same reviewed lock at the workspace root, where Cargo actually reads it. |
| `.gitattributes` | Build/tooling | Removed upstream Git LFS smudge/clean filters; kept the `*.parquet -text` rule. `ATTRIBUTIONS.md` is stored as a regular blob in this tree, so the filters are unnecessary and would make `git clone` abort on machines without `git-lfs`. |
| `ATTRIBUTIONS.md` | LFS materialisation | Upstream stored this as an LFS **pointer**. This tree stores the complete LFS payload (SHA-256 `c738fb502dd5ca0afdb72bca0e53924b8aeac3246177e47c5ad68230328e0625`, 203,847 bytes). The attribution text itself is unchanged. |
| `src/aiconfigurator/sdk/backends/base_backend.py` | **Functional** | Context-phase timing is dispatched through MServerSim's `WorkloadAdapter` (`run_dependency_phase` / `summarize_phase_results`) instead of the upstream per-operator `op.query()` loop, so backend dispatch, dependency context and result provenance flow through the timing path. |
| `src/aiconfigurator/sdk/models/helpers.py` | Functional, additive | Added `QWEN3VL_MOE`; apply named precision overrides and independent dispatch/combine/Attention dtypes. |
| `src/aiconfigurator/sdk/utils.py` | Metadata, logging | Added the Qwen3VL warning and retained DeepSeek Dense/MoE layout metadata. |
| `src/aiconfigurator/sdk/common.py` | Quantization | Added W4A4 MXFP4 GEMM/MoE mappings with block scale storage. |
| `src/aiconfigurator/sdk/config.py` | Configuration | Added named operator quantization and independent communication/Attention precision fields. |
| `src/aiconfigurator/sdk/models/__init__.py` | Functional | Apply explicit precision overrides after model construction. |
| `src/aiconfigurator/sdk/models/deepseek.py` | Model correctness | Fix MLA decode output-projection K; construct configured Dense/MoE counts while retaining TP/MTP scaling. |
| `src/aiconfigurator/sdk/operations/elementwise.py` | Cleanup | Removed two unused instance attributes that were being serialised into generated workload JSON. Deprecated positional parameters are retained for callers. No timing or numerical behaviour changed. |
| `src/aiconfigurator/sdk/operations/embedding.py` | Cleanup | Same change as `elementwise.py`. No timing or numerical behaviour changed. |

The ten Python files, PowerShell workflow and nested Cargo lockfile carry in-file modification notices. `.gitattributes` carries its explanation inline; `ATTRIBUTIONS.md` is
described above and in `THIRD_PARTY_LICENSES.md` because modifying that file
would alter the upstream attribution text.

#### Reproducing the patch series

`docs/third_party/upstream_tree.tsv` records the exact upstream blob SHA-1 for every path, so
any reviewer with an upstream clone can regenerate each patch without this
repository shipping a second copy of upstream source:

```bash
git -C /path/to/aiconfigurator cat-file blob <upstream_blob_sha> > /tmp/upstream_file
diff -u /tmp/upstream_file simulators/aiconfigurator/<path>
```

The 15 `modified` rows in `docs/third_party/provenance.csv` give the required SHA/path pairs.

### 6. Reproducing the verification

`src/verify_provenance.py` is fully offline: no network, no GitHub token,
no upstream checkout. It reads `docs/third_party/upstream_tree.tsv` in docs/third_party/, enumerates
the vendored files tracked in this repository, and computes each file's Git blob
SHA-1 from the working-tree bytes (so unstaged changes are detected too).

```bash
## From the repository root — verify counts and compare against provenance.csv
python3 src/verify_provenance.py

## Regenerate the manifest after an intentional change to a vendored file
python3 src/verify_provenance.py --write-csv

## Verify a different checkout (e.g. a release snapshot)
python3 src/verify_provenance.py --repo-root /path/to/checkout
```

The check fails if any of the four counts changes, if a path appears or
disappears, or if any recorded SHA no longer matches the working tree. Keep
`docs/third_party/provenance.csv` in the same commit as any change under
`simulators/aiconfigurator/`.

### 7. Files in docs/third_party/

| File | Purpose |
| --- | --- |
| `docs/third_party/upstream_tree.tsv` | Frozen snapshot of all 1,183 blob paths/SHAs in upstream commit `3ca9506c`. |
| `docs/third_party/provenance.csv` | Full 1,184-row upstream-to-local manifest with four-way status and change notes. |

The verifier lives at `src/verify_provenance.py` (see §6). It reads both manifests and regenerates `docs/third_party/provenance.csv` after intentional changes.
