# Verification

For an end-to-end agent procedure, start with [agent-runbook.md](agent-runbook.md), then use the checks below.

For a multi-case task, first select the user's project and capture a directory
baseline using `scripts/check_run_grouping.py`; see [artifact-layout.md](artifact-layout.md).
Before delivery, check against that baseline and the final task/result indexes.
All active inputs and per-execution results must belong to the selected project;
series reports belong under its `outputs/summary/<series>/`. Preserve existing
files and add case versions. A new TP/EP combination does not authorize a sibling
top-level project. Do not treat a successful input validator as a placement check.

Run validation before an expensive serving simulation:

```bash
./MServerSim -m src.validation.validate_simulation_inputs \
  --serving-config <file> \
  --context-reference-json <file> \
  --generation-reference-json <file> \
  --topology-config <file> \
  --simulation-config <file>
```

For a configuration-only serving change, run `sim` (which automatically runs the serving validator) and the narrow tests that cover the changed scheduling or topology behavior. For a single-workload configuration change, run `sim` (which automatically runs the single-workload validator) and inspect the bounded replay. For a new adapter, add tests for request construction, successful result conversion, invalid input, and dispatch registration. Mock or cache external runtimes such as Gem5; do not make unit tests require Docker or a long hardware simulation.

Run a small, bounded serving case before a large deployment profile. For serving output, inspect `data/serving_simulation.json` for `mean_ttft_ms`, `mean_tpot_ms`, `output_token_throughput_tok_per_s`, `peak_inflight_requests`, `request_records`, and `notes`; inspect `data/serving_simulation.log` on failures. For single-workload output, inspect `data/<workload-stem>_simulation.json` and its `data/simulation.log`, including each node record's `source` field. Verify adapter-level `details.source_mode` values match the intended backend and do not confuse fallback estimates with live measurements.

## Provenance fields

Adapter results use `details.source_mode`; serialized single-workload node records expose the same value as `source`. Serving output records configured backends and collected runtime source modes in `backend_provenance`, with assumptions in `notes`/the log. A configured backend name alone is not evidence of calibrated hardware measurement.
