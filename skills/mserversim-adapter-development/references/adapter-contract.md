# Adapter Contract

`src/adapters/workload_adapter.py` is the only dispatch boundary. It classifies an operation, selects the configured backend, builds a backend request, runs it, and wraps the result as `OpSimulationResult`.

Implement a backend in `src/adapters/<backend>_adapter.py` with:

```python
def build_<backend>_simulation_request(...):
    # Normalize MServerSim operation data into a request.
    ...

def run_<backend>_simulation(request) -> dict[str, object]:
    return {
        "duration_ms": float,
        "details": {"source_mode": "..."},
    }
```

For a compute backend, register a case in `_run_compute_simulator`. For a communication backend, register it in `_run_communication_simulator`; expand collectives or traffic plans inside that adapter, not in the dispatcher or scheduler.

The input available to adapters includes `op_name`, `op_class`, serialized `params`, `runtime_kwargs`, a dependency context, and sometimes a live AIC operation/database. Preserve the meaningful inputs in the request dataclass. Use `aiconfigurator_adapter.py`, `mcomm_adapter.py`, `anal_adapter.py`, and `gem5_adapter.py` as patterns selected by backend type.

Compute runtime `attention_dp_input_scope` distinguishes `local` per-rank `x`
and `batch_size` from `global` group counts. Core replay/live compute factories
mark their already-sharded inputs `local`; communication retains global counts.
Supplement preserves local values, and normalizes legacy unmarked/global inputs
once, marking the normalized copy local so fallback/report recursion is idempotent.
Native AIC query calls must not receive this adapter-only metadata. This is a
runtime contract, not a user-facing simulation configuration option.

Return a finite, non-negative `duration_ms` in milliseconds. Put backend provenance, cache status, parsed raw measurements, assumptions, and topology metadata under `details`; use `details["source_mode"]` consistently. Raise a precise exception for unsupported operation classes or missing external runtime artifacts; never silently return zero for an unmodeled operation.

Analytical may use a project-selected `analytical_calibration_path`. Its raw-kernel
profile kind `piecewise_linear_us_per_layer` is exact-shape, bounded interpolation
of recorded microseconds, followed by one layer-count multiplier. It carries
`analytical_kernel_table` provenance and falls back to the formula outside sample
coverage; it is separate from legacy fitted-coefficient profiles. Never label
public tuning data as a matched submission measurement without that evidence.

Do not add a backend name to `simulation_config.json` until dispatch and tests support it. Lowercase comparison is used by the dispatcher, but preserve the user-facing configured name in result metadata.

Supplement MLA queries default to strict execution-metadata matching. An explicit
`supplement_mla_match_policy=compatible` allows historical table estimates with
recorded mismatches; it never averages distinct execution signatures. Policy,
`mla_device`, and `mla_version` are adapter metadata stripped before native query.
Fitted GEMM estimates retain an explicit uncached-weight HBM lower bound; exact
CSV measurements remain unchanged. Both bounds and metadata survive fallback
aggregation in each child provenance record.

MComm automatically caches complete independent single-collective results in its
adapter. Keys cover the complete effective request, topology contents, correction
settings and model/runtime fingerprint; layer repetition is applied after reuse.
For folded nodes, repeat the variable transport cost and charge the calibrated
protocol intercept once (fractional repeats below one retain proportional cost).
Uncorrected KV transfers and zero-cost/no-op requests have no intercept.
Persistent hits report `mcomm_result_cache` with the underlying `mcomm_simulation`
source and exact key/path/tier. Formula-derived duration tables are not supported. Concurrent identical requests share a per-key file lock;
failed computations are never stored. Cache storage is regenerable, Git-ignored
backend data rather than an experimental input or measured hardware dataset.

For PP=1 attention-DP serving, a CustomAllReduce receiving the complete
TP*ADP rank pool expands into concurrent contiguous TP rank groups. Its global
x is converted to the busiest DP group's local token count once before payload
construction. An explicitly supplied TP-sized group keeps its supplied local x.

Attention TP contract: `tp_size` is the actual Attention tensor-parallel width,
not TP*ADP. Runtime `attention_tp_size` must equal `tp_size`; do not divide it by
`attention_dp_size`. The attention rank-pool width is TP*ADP, independently of
MoE TP*EP. Native-live extraction, JSON replay, analytical replay and failed-live
fallback must preserve these field meanings, including nested containers.

For the unfused DeepSeek graph with PP1, Attention TP>1 and DP>1, ETP1 and
EP=TP*DP, MComm's `prepare_graph` expands an explicit ownership baseline:
TP AllReduce before add_norm_2, one sending owner per token, uniform TopK EP
dispatch/inverse combine, shared-expert TP AllReduce, then TP AllGather restoring
the routed output. Layout conversions use the existing 2-byte BF16 TP transport
contract and retain all layer counts/correction constants. No universal TP
payload divisor applies to other layouts. Combined partial-sum and already
folded TP-AllReduce graphs must not be silently mixed.

Core carries exact `global_token_count` and `global_request_count` alongside
busiest-rank local compute shapes. Ownership-tagged MoE uses the exact global
count in Analytical, native AIC, and supplement queries, including ragged batches.
Transport shards requests across ordered contiguous attention TP groups, then
assigns distinct token ranges to rank owners. Combine transposes dispatch;
restoration forwards the real, potentially unequal owner shards. Inputs and
stored workload graphs are not mutated. Backend-owned DAG preparation is shared
by live and reference replay; core only invokes the generic preparation hook.


Serving Prefill timing callbacks use explicit `actual_batch_size`; replica wrappers
preserve the pool index independently. Ordinary Decode KV progression was reverted
on 2026-11-23: ordinary callbacks use batch/tokens[/pool],
kv_length=None, initial ISL and cache keys(pool,batch,tokens). The pre-existing
memory-aware scheduler continues passing KV length and using four-part keys;
that behavior was not reverted. Structured Serving Timing traces label the
fixed_initial_context or memory_scheduler_progress policy and distinguish
profile queries from actual execution. Model replay adds the next token once.
No backend-specific protocol is implemented by this callback contract.
