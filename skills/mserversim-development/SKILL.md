---
name: mserversim-development
description: Build, configure, run, and analyze MServerSim workloads with the existing AIConfigurator, MComm, analytical, or Gem5 backends. Use when working in an MServerSim repository to create workload JSON, change serving, topology, or global simulation configuration, execute simulations, or interpret their results. For adding or modifying a simulator backend, use mserversim-adapter-development instead.
---

# MServerSim Development

Treat the checked-out repository as the source of truth. Resolve all paths from the repository root, identified by the `MServerSim` launcher, `src/cli.py` (the `build` / `sim` CLI implementation), and `src/adapters/workload_adapter.py`. Do not copy configuration schemas into product code.

For a task without prior repository context, read [agent-runbook.md](references/agent-runbook.md) first, then read the detailed references required by the selected workflow. When selecting a compute card/system, also read [supported-hardware.md](references/supported-hardware.md).

Use [agent-facing/README.md](agent-facing/README.md) as the navigation directory for all agent-facing documents. `agent-index.md` is a compatibility entry point.

For backend behavior, read [simulator-overview.md](references/simulator-overview.md), then the selected backend's detailed document under `references/simulators/`.

## Project Placement

- Select `project_root` before creating artifacts: use the user's explicit path, an established project in this conversation, or the matching existing directory under `sim_projects/`. Create a new top-level project only for a new task topic or an explicit user request. A project-name prefix on sibling directories does not group them.
- A parameter sweep has multiple `case_id` values inside the same project; repeating a case creates a new execution directory. Changing model/TP/EP requires rebuilding the workload, not changing the project. Preserve existing files by adding case versions and timestamped results.
- Read [artifact-layout.md](references/artifact-layout.md) before building into an existing project. Current `./MServerSim build --run-id` allocates a top-level directory and suffixes collisions; it cannot append a case to an existing project, and `/` in `--run-id` is sanitized. Use `./MServerSim skills/mserversim-development/scripts/build_project_case.py` for project-local builds. Do not invent CLI nesting flags or silently move inputs after simulation.
- Put inputs under `project_root/inputs/`, reusable commands under `scripts/`, raw results under `outputs/simulation_results/`, and series reports/figures under `outputs/summary/<series>/`. A project may aggregate its own cases and executions. Cross-project comparison is allowed when the user requests it; write it in the selected project and record source paths.
- For a multi-case task, capture and check directory ownership with `scripts/check_run_grouping.py` as described in the layout reference. Do not rename, delete, or exempt unrelated projects to make a check pass.

For any nccl task involving custom topology generation, Ring/Full Mesh topology,
or collective communication paths, you must read
[topology-construction-guidelines.md](references/topology-construction-guidelines.md) before
editing topology/configuration code or running the related simulation. Treat its
physical switch ordering, rank ordering, validation, and explicit-link-parameter
rules as implementation constraints.

## Use Existing Simulators

- For a simulation or JSON-configuration task, first read [configuration-contracts.md](references/configuration-contracts.md) completely and inspect the closest existing JSON artifacts before editing. Select the `sim` mode explicitly: use `--workload-json` with `--topology-config` for one workload graph, or use all four serving inputs for a P/D serving run.
- Treat the two modes separately: single workload replay automatically validates one workload graph, topology, and simulation config; P/D serving validates serving, context workload, generation workload, and topology together.
- Before a serving run, `MServerSim sim` automatically runs `src.validation.validate_simulation_inputs` with the exact four serving inputs and their `--simulation-config`; a failed validation prevents simulation. Do not apply this serving-only validator to single-workload simulations.
- Rebuild workload graphs when a model or either phase's parallelism changes: use `./MServerSim build` for a new project, or the project-local build helper for a new case in an existing project. Use `./MServerSim sim` only after resolving the final project-local input paths and simulation config.
- Analytical inference in both `sim` modes directly replays built workload JSON and never initializes a live AIConfigurator timing session. Serving requires both phase reference JSONs; compute formulas read the selected analytical system YAML (or explicit `effective_flops_per_s`). AIConfigurator compute retains native database lookup and its existing fallback behavior. Capacity estimation may reuse native model metadata without querying timing databases. The input validator checks paths and config validity, not backend data availability.
- `isl` / `osl` are shared request lengths declared in `simulation_config.json`; both modes read them (explicit workload-json or serving-config values take precedence). Report the resolved values and keep both modes consistent.
- For results, artifact layout, and regression checks, read [verification.md](references/verification.md) and [artifact-layout.md](references/artifact-layout.md). Preserve unrelated generated output and user changes.

### Select a Backend

Choose the existing backend according to the purpose of the run, and record the choice and its assumptions in the result:

| Backend | Use for | Strength | Limitation |
| --- | --- | --- | --- |
| `AIConfigurator` | Compute operator timing with a supported model/system | Uses hardware performance databases and is usually closest to calibrated measurements | Depends on supported models, hardware definitions, backend versions, and available databases |
| `MComm` | Communication operators and collectives | Models topology, bandwidth, latency, and traffic plans | Accuracy depends on topology and link parameters; it is not a substitute for network measurement |
| `Analytical` | Fast estimates, parameter sweeps, trend analysis, or environments without a full runtime | Low startup cost and broad portability; can use formulas or calibration data | Sensitive to assumptions; formula-only results are estimates, not calibrated hardware performance |
| `Gem5` | Detailed low-level or cycle-oriented hardware studies | Provides the most detailed execution model among the available backends | Slow, environment-dependent, and currently limited in supported operators and scenarios |

For ordinary serving experiments, prefer `AIConfigurator` for compute and `MComm` for communication when their required runtime data is available. Use `Analytical` when speed, portability, or parameter exploration matters more than absolute fidelity. Use `Gem5` only for bounded investigations where its setup and runtime cost are justified. Always inspect and report `details.source_mode`; do not describe analytical estimates or fallback results as measured hardware performance.

## Operating Rules

- Use reference workload replay for serving simulations. Generate context and generation workload JSON in one compatible `build` invocation when the model parallelism changes.
- The launcher retains the legacy name `run_id` for the top-level project namespace. `build --run-id` names a new project; it is not an execution ID. It creates inputs and outputs, not scripts, `build_manifest.json`, or `rebuild.sh`. The project-local helper instead writes a new case and records `case.json`; see the layout reference.
- Treat `--simulation-config` as a versioned input. Keep one project default at `inputs/simulation_config.json`; preserve existing defaults when adding cases. Case-specific snapshots may live under `inputs/case_configs/<series>/<case>/simulation_config.json` and must be passed explicitly. Do not edit a shared config to retroactively change old cases.
- Before changing a simulation configuration, state whether the change affects compute, communication, or decode stride. Request arrivals belong to the serving config; `request_profile.arrival.mode` supports `burst` and `fixed_qps` (with a finite positive `qps`).
- For an experiment, change one independent variable at a time unless the user explicitly requests a coupled change. Record the baseline, assumptions, exact input paths, and the `--simulation-config` path used.
- Run a bounded serving case before an expensive deployment profile. Inspect `serving_simulation.json` and its log; report TTFT, TPOT, output-token throughput, peak in-flight requests, and `backend_provenance.source_modes`. Do not treat fallback or analytical estimates as calibrated hardware performance.
- Do not represent a rough analytical estimate as calibrated hardware performance. Record the source mode and assumptions in adapter `details`.
- Both modes write an isolated case under `sim_projects/<run-id>/outputs/simulation_results/<timestamp>__<case>/data/`; single workload cases contain `<workload-stem>_simulation.json`, `simulation.log`, and `manifest.json`, while serving cases contain `serving_simulation.json`, `serving_simulation.log`, and `manifest.json`.

## Commands

Validate a planned serving run:

```bash
./MServerSim -m src.validation.validate_simulation_inputs \
  --serving-config sim_projects/<run-id>/inputs/serving_configs/<case>.json \
  --context-reference-json sim_projects/<run-id>/inputs/workload_configs/<model>_context_ops.json \
  --generation-reference-json sim_projects/<run-id>/inputs/workload_configs/<model>_generation_ops.json \
  --topology-config sim_projects/<run-id>/inputs/topology_configs/<topology>.json \
  --simulation-config sim_projects/<run-id>/inputs/simulation_config.json
```
