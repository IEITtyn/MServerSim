from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

from ..path_utils import GRAPH_JSON_DIR, SERVING_CONFIG_DIR, TOPOLOGY_CONFIG_DIR, resolve_repo_config_path
from ..topology_builder import normalize_topology_payload
from src.adapters.workload_adapter import (
    _load_default_simulation_config,
    get_default_generation_stride,
    get_default_request_lengths,
)
from .metrics import build_concurrency_metrics
from .models import (
    ArrivalConfig,
    ConcurrentServingConfig,
    ConcurrencySimulationResult,
    DecodePoolConfig,
    ModelRuntimeConfig,
    ParallelismConfig,
    PrefillPoolConfig,
    RequestRecord,
    RequestProfile,
)
from .pipeline import (
    MemoryBudget, MemoryPool, PrefillServiceTiming, schedule_memory_serving,
    schedule_colocated_serving, schedule_pd_pipeline, schedule_replicated_serving,
)
from .kv_transfer import plan_kv_cache_flows, simulate_kv_cache_transfer_us
from .pp_profile import PPForwardPipelineRuntime, build_pp_forward_profile


def validate_memory_policy(policy):
    if policy is None:
        return
    if not isinstance(policy, dict):
        raise ValueError("simulation_config.memory_policy must be an object")
    allowed = {"usable_memory_fraction", "runtime_reserved_bytes", "weight_overhead_fraction", "kv_block_tokens", "trace_events",
               "kv_cache_free_gpu_memory_fraction", "mem_fraction_static"}
    if set(policy)-allowed:
        raise ValueError(f"Unknown memory_policy fields: {sorted(set(policy)-allowed)}")
    for name, default in (("usable_memory_fraction", .9), ("runtime_reserved_bytes", 2*1024**3),
                          ("weight_overhead_fraction", .01), ("kv_block_tokens", 16)):
        value = policy.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"memory_policy.{name} must be finite numeric")
        if (name == "usable_memory_fraction" and not 0 < value <= 1) or value < 0:
            raise ValueError(f"Invalid memory_policy.{name}: {value}")
        if name == "kv_block_tokens" and (value < 1 or not float(value).is_integer()):
            raise ValueError("memory_policy.kv_block_tokens must be a positive integer")
    if not isinstance(policy.get("trace_events", False), bool):
        raise ValueError("memory_policy.trace_events must be boolean")
    for name in ("kv_cache_free_gpu_memory_fraction", "mem_fraction_static"):
        value = policy.get(name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int,float))
                                  or not math.isfinite(value) or not 0 < value <= 1):
            raise ValueError(f"memory_policy.{name} must be in (0, 1]")
    if policy.get("kv_cache_free_gpu_memory_fraction") is not None and policy.get("mem_fraction_static") is not None:
        raise ValueError("Choose kv_cache_free_gpu_memory_fraction OR mem_fraction_static; their denominators differ")


def resolve_memory_policy(simulation_config):
    """Resolve the optional scheduling feature from simulation_config only."""
    backend = simulation_config.get("memory_simulator", "none")
    if not isinstance(backend, str) or backend.lower() not in {"none", "analytical"}:
        raise ValueError("simulation_config.memory_simulator must be 'none' or 'analytical'")
    if backend.lower() == "none":
        if "memory_policy" in simulation_config:
            raise ValueError("simulation_config.memory_policy requires memory_simulator='analytical'")
        return None
    policy = simulation_config.get("memory_policy", {})
    if policy is None:
        raise ValueError("simulation_config.memory_policy must be an object")
    validate_memory_policy(policy)
    return dict(policy)


def build_capacity_budgets(config, context_payload, generation_payload):
    """Use native model weights/KV/workspace formulas, without a timing DB.

    PP and ambiguous pool overlaps are rejected rather than assigning the
    entire model to the wrong GPU. This first policy supports PP=1, 1P1D and
    independent pairs, including colocated P/D.
    """
    from dataclasses import asdict
    from simulators.Analytics.analytical_model import build_analytical_memory_profile
    policy = config.memory_policy
    validate_memory_policy(policy)
    if len(config.prefill_pools) != len(config.decode_pools):
        raise ValueError("Capacity admission requires paired P/D pools (1P1D or independent replicas)")
    def phase_pool(payload, parallel, pool):
        if config.model.model_path != payload["model_name"]:
            raise ValueError("Capacity admission requires serving model_path to match workload model_name")
        if parallel.pp_size != 1:
            raise ValueError("Capacity admission currently requires PP=1")
        if len(pool.gpu_ids) != parallel.tp_size*parallel.attention_dp_size:
            raise ValueError("Capacity admission requires exactly one parallel domain per pool")
        estimate = build_analytical_memory_profile(payload, asdict(parallel),
            beam_width=config.model.beam_width,
            weight_overhead_fraction=policy.get("weight_overhead_fraction", .01))
        return MemoryPool(pool.gpu_ids, parallel.tp_size, parallel.attention_dp_size,
                          estimate.weight_bytes, estimate.kv_bytes_per_token, estimate.workspace)
    topology = normalize_topology_payload(json.loads(Path(config.topology_config).read_text()))
    devices = [node for node in topology["nodes"] if node.get("role") == "compute_device"]
    defaults = topology.get("topology_config", {}).get("node_defaults", {})
    budgets, seen = [], set()
    for p, d in zip(config.prefill_pools, config.decode_pools):
        p_cost = phase_pool(context_payload, config.context_parallelism, p)
        d_cost = phase_pool(generation_payload, config.generation_parallelism, d)
        p_ids, d_ids = set(p.gpu_ids), set(d.gpu_ids)
        if p_ids & d_ids and (p.gpu_ids != d.gpu_ids or (p_cost.tp,p_cost.dp) != (d_cost.tp,d_cost.dp)):
            raise ValueError("Colocated capacity admission requires identical P/D rank layouts")
        ids = p_ids | d_ids
        if ids & seen:
            raise ValueError("Memory-aware replicas must use disjoint GPU pools")
        seen.update(ids)
        capacities = {}
        for rank in sorted(ids):
            capacity = devices[rank].get("hbm_capacity_bytes", defaults.get("hbm_capacity_bytes"))
            if isinstance(capacity, bool) or not isinstance(capacity, (int,float)) or not math.isfinite(capacity) or capacity <= 0:
                raise ValueError(f"GPU {rank} requires positive hbm_capacity_bytes in topology")
            capacities[rank] = capacity
        budget = MemoryBudget(p_cost, d_cost, capacities,
            isl=config.request_profile.isl, osl=config.request_profile.osl,
            fraction=policy.get("usable_memory_fraction", .9),
            runtime_bytes=policy.get("runtime_reserved_bytes", 2*1024**3),
            block_tokens=policy.get("kv_block_tokens", 16), trace=policy.get("trace_events", False),
            kv_free_fraction=policy.get("kv_cache_free_gpu_memory_fraction"),
            static_memory_fraction=policy.get("mem_fraction_static"))
        budget.assumptions = {
            "weight_overhead_fraction": policy.get("weight_overhead_fraction", .01),
            "weight_shards": "uniform worst-rank bound; ceil expert count per EP rank",
            "workspace_model": "native AIC backend memory formula; not measured kernel allocation",
            "usable_memory_fraction": policy.get("usable_memory_fraction", .9),
            "kv_cache_free_gpu_memory_fraction": policy.get("kv_cache_free_gpu_memory_fraction"),
            "mem_fraction_static": policy.get("mem_fraction_static"),
            "kv_block_tokens": policy.get("kv_block_tokens", 16)}
        budgets.append(budget)
    return budgets


def build_request_arrival_times_us(profile: RequestProfile) -> list[float]:
    """Generate request timestamps without coupling arrival models to scheduling.

    ``burst`` enters every request at ``t=0``. ``fixed_qps`` produces evenly
    spaced arrivals beginning at ``t=0``. Future stochastic and trace sources
    extend this dispatch rather than changing the scheduler interface.
    """
    if profile.num_requests < 1:
        raise ValueError("request_profile.num_requests must be positive")
    if profile.arrival.mode == "burst":
        return [0.0] * profile.num_requests
    if profile.arrival.mode == "fixed_qps":
        qps = profile.arrival.qps
        if qps is None or not math.isfinite(qps) or qps <= 0:
            raise ValueError("request_profile.arrival.qps must be a finite positive number for fixed_qps")
        interval_us = 1_000_000.0 / qps
        return [request_index * interval_us for request_index in range(profile.num_requests)]
    raise ValueError(
        "Unsupported request arrival mode "
        f"{profile.arrival.mode!r}; supported modes are 'burst' and 'fixed_qps'."
    )


def _load_reference_payload(reference_json: str | Path) -> dict[str, object]:
    path = resolve_repo_config_path(reference_json, default_dir=GRAPH_JSON_DIR)
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_system_from_topology(topology_config: str | None) -> str | None:
    if not topology_config:
        return None
    path = resolve_repo_config_path(topology_config, default_dir=TOPOLOGY_CONFIG_DIR)
    payload = normalize_topology_payload(json.loads(path.read_text(encoding="utf-8")))
    top_level_gpu_type = str(payload.get("gpu_type") or "").strip()
    if top_level_gpu_type:
        return top_level_gpu_type
    node_gpu_types = {
        str(node.get("gpu_type")).strip()
        for node in list(payload.get("nodes") or [])
        if isinstance(node, dict) and str(node.get("gpu_type") or "").strip()
    }
    if not node_gpu_types:
        return None
    if len(node_gpu_types) > 1:
        raise ValueError(
            "Mixed gpu_type values in topology-config are not supported for serving config resolution: "
            f"{sorted(node_gpu_types)}"
        )
    return next(iter(node_gpu_types))


def _resolve_reference_model_settings(
    context_payload: dict[str, object],
    generation_payload: dict[str, object],
) -> dict[str, object]:
    """Return common workload build settings, rejecting mismatched phase files."""
    resolved: dict[str, object] = {}
    for payload in (context_payload, generation_payload):
        for key, value in dict(payload.get("model_config") or {}).items():
            if value is None:
                continue
            if key in {
                "tp_size",
                "pp_size",
                "attention_dp_size",
                "moe_tp_size",
                "moe_ep_size",
                "enable_wideep",
            }:
                continue
            if key in resolved and resolved[key] != value:
                raise ValueError(
                    f"Context and generation workload json disagree on model_config.{key}: "
                    f"{resolved[key]!r} != {value!r}"
                )
            resolved[key] = value

        backend = payload.get("backend")
        if backend is not None:
            if "backend" in resolved and resolved["backend"] != backend:
                raise ValueError(
                    "Context and generation workload json disagree on backend: "
                    f"{resolved['backend']!r} != {backend!r}"
                )
            resolved["backend"] = backend
    return resolved


def _phase_parallelism(payload: dict[str, object], fallback: ModelRuntimeConfig) -> ParallelismConfig:
    phase_config = dict(payload.get("model_config") or {})
    return ParallelismConfig(
        tp_size=int(phase_config.get("tp_size", fallback.tp_size)),
        pp_size=int(phase_config.get("pp_size", fallback.pp_size)),
        attention_dp_size=int(phase_config.get("attention_dp_size", fallback.attention_dp_size)),
        moe_tp_size=int(phase_config["moe_tp_size"]) if phase_config.get("moe_tp_size") is not None else fallback.moe_tp_size,
        moe_ep_size=int(phase_config["moe_ep_size"]) if phase_config.get("moe_ep_size") is not None else fallback.moe_ep_size,
    )


def _first_config_value(
    key: str,
    model_payload: dict[str, object],
    root_payload: dict[str, object],
    reference_settings: dict[str, object],
    default: object,
) -> object:
    for source in (model_payload, root_payload, reference_settings):
        if source.get(key) is not None:
            return source[key]
    return default


def load_serving_config(
    config_path: str | Path,
    *,
    context_reference_json: str | None = None,
    generation_reference_json: str | None = None,
    topology_config: str | None = None,
    simulation_config: dict | None = None,
) -> ConcurrentServingConfig:
    path = resolve_repo_config_path(config_path, default_dir=SERVING_CONFIG_DIR)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "memory_policy" in payload or "memory_simulator" in payload:
        raise ValueError("Move memory_simulator and memory_policy from serving config to simulation_config.json")
    memory_policy = resolve_memory_policy(
        _load_default_simulation_config() if simulation_config is None else simulation_config)
    resolved_context_reference_json = (
        context_reference_json
        if context_reference_json is not None
        else payload.get("context_reference_json")
    )
    resolved_generation_reference_json = (
        generation_reference_json
        if generation_reference_json is not None
        else payload.get("generation_reference_json")
    )
    resolved_topology_config = topology_config if topology_config is not None else payload.get("topology_config")
    resolved_system = _resolve_system_from_topology(str(resolved_topology_config) if resolved_topology_config else None)

    if not resolved_context_reference_json or not resolved_generation_reference_json:
        raise ValueError(
            "Concurrent serving config requires both context and generation workload json; "
            "provide them via CLI or config file."
        )

    context_reference_payload = (
        _load_reference_payload(str(resolved_context_reference_json)) if resolved_context_reference_json else {}
    )
    generation_reference_payload = (
        _load_reference_payload(str(resolved_generation_reference_json)) if resolved_generation_reference_json else {}
    )
    reference_model_settings = _resolve_reference_model_settings(
        context_reference_payload,
        generation_reference_payload,
    )
    for key in ("tp_size", "pp_size", "attention_dp_size", "moe_tp_size", "moe_ep_size"):
        value = dict(context_reference_payload.get("model_config") or {}).get(key)
        if value is not None:
            reference_model_settings[key] = value
    model_payload = dict(payload.get("model") or {})
    request_payload = dict(payload.get("request_profile") or {})
    arrival_payload = request_payload.get("arrival")
    if not isinstance(arrival_payload, dict):
        raise ValueError("request_profile.arrival must be an object")
    arrival_mode = arrival_payload.get("mode")
    if not isinstance(arrival_mode, str) or not arrival_mode:
        raise ValueError("request_profile.arrival.mode must be a non-empty string")
    arrival_qps = arrival_payload.get("qps")
    if arrival_mode == "fixed_qps":
        if isinstance(arrival_qps, bool):
            raise ValueError("request_profile.arrival.qps must be a finite positive number for fixed_qps")
        try:
            arrival_qps = float(arrival_qps)
        except (TypeError, ValueError) as exc:
            raise ValueError("request_profile.arrival.qps must be a finite positive number for fixed_qps") from exc
        if not math.isfinite(arrival_qps) or arrival_qps <= 0:
            raise ValueError("request_profile.arrival.qps must be a finite positive number for fixed_qps")
    deployment_payload = dict(payload.get("deployment") or {})
    request_count = int(request_payload.get("num_requests", 0))
    def batch_limit(value, legacy_default):
        if value == "auto" or (value is None and memory_policy is not None):
            if memory_policy is None:
                raise ValueError("Automatic capacity requires simulation_config.memory_simulator='analytical'")
            return request_count
        return int(value) if value is not None else legacy_default
    moe_tp_size = _first_config_value(
        "moe_tp_size", model_payload, payload, reference_model_settings, None
    )
    moe_ep_size = _first_config_value(
        "moe_ep_size", model_payload, payload, reference_model_settings, None
    )
    model = ModelRuntimeConfig(
            model_path=str(
                model_payload.get("model_path")
                or payload.get("model_path")
                or context_reference_payload.get("model_name")
                or generation_reference_payload.get("model_name")
                or ""
            ),
            system=resolved_system
            or (
                str(model_payload.get("system"))
                if model_payload.get("system") is not None
                else (str(payload.get("system")) if payload.get("system") is not None else None)
            ),
            backend=str(
                _first_config_value(
                    "backend", model_payload, payload, reference_model_settings, "trtllm"
                )
            ),
            database_mode=str(model_payload.get("database_mode") or payload.get("database_mode") or "HYBRID"),
            tp_size=int(
                _first_config_value("tp_size", model_payload, payload, reference_model_settings, 1)
            ),
            pp_size=int(
                _first_config_value("pp_size", model_payload, payload, reference_model_settings, 1)
            ),
            attention_dp_size=int(
                _first_config_value(
                    "attention_dp_size", model_payload, payload, reference_model_settings, 1
                )
            ),
            moe_tp_size=int(moe_tp_size) if moe_tp_size is not None else None,
            moe_ep_size=int(moe_ep_size) if moe_ep_size is not None else None,
            beam_width=int(
                request_payload.get(
                    "beam_width",
                    model_payload.get("beam_width", payload.get("beam_width", 1)),
                )
            ),
            stride=int(
                model_payload.get("stride")
                or payload.get("stride")
                or generation_reference_payload.get("stride")
                or context_reference_payload.get("stride")
                or get_default_generation_stride()
            ),
        )
    shared_isl, shared_osl = get_default_request_lengths()
    return ConcurrentServingConfig(
        name=str(payload.get("name") or path.stem),
        model=model,
        context_parallelism=_phase_parallelism(context_reference_payload, model),
        generation_parallelism=_phase_parallelism(generation_reference_payload, model),
        topology_config=str(resolved_topology_config) if resolved_topology_config is not None else None,
        context_reference_json=str(resolved_context_reference_json),
        generation_reference_json=str(resolved_generation_reference_json),
        request_profile=RequestProfile(
            num_requests=int(request_payload.get("num_requests", 0)),
            isl=int(
                request_payload.get("isl")
                or context_reference_payload.get("isl")
                or generation_reference_payload.get("isl")
                or shared_isl
                or 0
            ),
            osl=int(
                request_payload.get("osl")
                or generation_reference_payload.get("osl")
                or context_reference_payload.get("osl")
                or shared_osl
                or 0
            ),
            max_inflight_requests=batch_limit(request_payload.get("max_inflight_requests"), 0),
            arrival=ArrivalConfig(mode=arrival_mode, qps=arrival_qps if arrival_mode == "fixed_qps" else None),
        ),
        prefill_pools=[
            PrefillPoolConfig(
                name=str(item.get("name") or ""),
                gpu_ids=[int(gpu_id) for gpu_id in list(item.get("gpu_ids") or [])],
                batch_size=batch_limit(item.get("batch_size"), 1),
            )
            for item in list(deployment_payload.get("prefill_pools") or [])
        ],
        decode_pools=[
            DecodePoolConfig(
                name=str(item.get("name") or ""),
                gpu_ids=[int(gpu_id) for gpu_id in list(item.get("gpu_ids") or [])],
                batch_size=batch_limit(item.get("batch_size"), None),
            )
            for item in list(deployment_payload.get("decode_pools") or [])
        ],
        memory_simulator="analytical" if memory_policy is not None else "none",
        memory_policy=memory_policy,
    )


def simulate_concurrent_serving(
    *,
    serving_config_path: str | Path,
    context_reference_json: str | None = None,
    generation_reference_json: str | None = None,
    topology_config: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> ConcurrencySimulationResult:
    def report(message: str) -> None:
        if progress_callback is not None:
            progress_callback(message)

    report("Loading serving, workload, and topology configuration")
    config = load_serving_config(
        serving_config_path,
        context_reference_json=context_reference_json,
        generation_reference_json=generation_reference_json,
        topology_config=topology_config,
    )
    arrival_times_us = build_request_arrival_times_us(config.request_profile)
    _validate_serving_config(config)

    from src.core import simulate_live_model

    prefill_batch_sizes = {pool.batch_size for pool in config.prefill_pools}
    if len(prefill_batch_sizes) != 1 and config.memory_policy is None:
        raise ValueError("All prefill pools must currently use the same batch_size")
    prefill_batch_size = max(prefill_batch_sizes)
    report(f"Estimating prefill batch_size={prefill_batch_size}")
    simulation_kwargs = {
        "model_path": config.model.model_path,
        "system": config.model.system or "",
        "backend_name": config.model.backend,
        "database_mode": config.model.database_mode,
        "isl": config.request_profile.isl,
        "osl": config.request_profile.osl,
        "stride": config.model.stride,
        "beam_width": config.model.beam_width,
        "context_reference_json": config.context_reference_json,
        "generation_reference_json": config.generation_reference_json,
        "topology_config": config.topology_config,
    }
    context_parallel = config.context_parallelism
    generation_parallel = config.generation_parallelism
    context_parallel_kwargs = {
        "tp_size": context_parallel.tp_size,
        "pp_size": context_parallel.pp_size,
        "attention_dp_size": context_parallel.attention_dp_size,
        "moe_tp_size": context_parallel.moe_tp_size,
        "moe_ep_size": context_parallel.moe_ep_size,
    }
    generation_parallel_kwargs = {
        "tp_size": generation_parallel.tp_size,
        "pp_size": generation_parallel.pp_size,
        "attention_dp_size": generation_parallel.attention_dp_size,
        "moe_tp_size": generation_parallel.moe_tp_size,
        "moe_ep_size": generation_parallel.moe_ep_size,
    }
    context_payload = _load_reference_payload(config.context_reference_json)
    generation_payload = _load_reference_payload(config.generation_reference_json)
    transformer_layers = _transformer_layers_from_context(context_payload)
    prefill_runtimes: dict[tuple[int, int], PPForwardPipelineRuntime] = {}
    reported_prefill_hits: set[tuple] = set()
    reported_decode_hits: set[tuple] = set()

    def timing_trace(event):
        record = {"event": "execution", **event}
        pool, batch = record["pool_index"], record["batch_size"]
        if record["phase"] == "prefill":
            key = (pool, batch)
            record["profile_cached"] = key in prefill_runtimes
        else:
            length = record["kv_length"]
            key = ((pool, batch, record["token_count"]) if length is None
                   else (pool, batch, record["token_count"], length))
            record["model_sequence_start"] = (config.request_profile.isl if length is None else length) + 1
            record["kv_length_policy"] = "fixed_initial_context" if length is None else "memory_scheduler_progress"
            record["profile_cached"] = key in decode_chunk_times_us
        record["profile_key"] = list(key)
        print("[Serving][Timing] " + json.dumps(record, sort_keys=True))

    def prefill_service_time(pool_index: int, arrival_time_us: float, actual_batch_size: int | None = None) -> float | PrefillServiceTiming:
        batch_size = actual_batch_size if actual_batch_size is not None else prefill_batch_size
        key = (pool_index, batch_size)
        if key not in prefill_runtimes or key not in reported_prefill_hits:
            print("[Serving][Timing] " + json.dumps(dict(event="profile", phase="prefill", pool_index=pool_index,
                batch_size=batch_size, profile_key=list(key), cache_hit=key in prefill_runtimes), sort_keys=True))
            if key in prefill_runtimes:
                reported_prefill_hits.add(key)
        if key not in prefill_runtimes:
            profile = build_pp_forward_profile(
                workload=context_payload,
                parallelism=context_parallel,
                pool_gpu_ids=config.prefill_pools[pool_index].gpu_ids,
                batch_size=batch_size,
                sequence_length=config.request_profile.isl,
                phase="context",
                topology_config=str(config.topology_config),
                transformer_layers=transformer_layers,
                measure_full_model_on_stage_us=lambda stage_ranks: _simulate_phase_us(
                    simulate_live_model=simulate_live_model,
                    simulation_kwargs=simulation_kwargs,
                    parallel_kwargs={**context_parallel_kwargs, "pp_size": 1},
                    batch_size=batch_size,
                    phase="context",
                    pool_gpu_ids=stage_ranks,
                ),
            )
            prefill_runtimes[key] = PPForwardPipelineRuntime(profile)
        runtime = prefill_runtimes[key]
        if context_parallel.pp_size == 1:
            return runtime.duration_from(arrival_time_us)
        release, finish = runtime.schedule(arrival_time_us)
        return PrefillServiceTiming(release, finish)
    kv_transfer_op = next(
        (
            dict(op)
            for op in list(context_payload.get("ops_template") or [])
            if isinstance(op, dict)
            and str(op.get("class")) == "KVCacheTransfer"
            and str(op.get("scope")) == "serving_transition"
        ),
        None,
    )
    kv_layout = dict(kv_transfer_op.get("params") or {}) if kv_transfer_op else {}
    if not kv_layout:
        raise ValueError("Context workload is missing the KVCacheTransfer operator; regenerate it with 'MServerSim build'.")
    paired_replicas = (
        len(config.prefill_pools) > 1
        and len(config.prefill_pools) == len(config.decode_pools)
    )
    kv_transfer_times_us: dict[tuple[int, int], float] = {}

    def kv_transfer_time_us(prefill_pool_index: int, batch_size: int) -> float:
        key = (prefill_pool_index, batch_size)
        if key not in kv_transfer_times_us:
            # In 2P1D, both P pools transfer into the shared D pool. Only a
            # true replica deployment has one D pool per P pool.
            decode_pool_index = prefill_pool_index if paired_replicas else 0
            flows = plan_kv_cache_flows(
                kv_layout=kv_layout,
                batch_size=batch_size,
                isl=config.request_profile.isl,
                prefill_pool=config.prefill_pools[prefill_pool_index],
                decode_pool=config.decode_pools[decode_pool_index],
                context_parallelism=context_parallel,
                generation_parallelism=generation_parallel,
                topology_config=str(config.topology_config),
            )
            kv_transfer_times_us[key] = simulate_kv_cache_transfer_us(
                flows=flows,
                topology_config=str(config.topology_config),
                transfer_params=kv_layout,
            )
        return kv_transfer_times_us[key]
    # The first D batch may differ from later continuous batches. Cache each
    # actual batch-size replay instead of forcing D to use the P batch size.
    decode_chunk_times_us: dict[tuple, float] = {}
    reported_decode_batches: set[int] = set()

    def decode_chunk_time_us(batch_size: int, token_count: int, pool_index: int = 0, kv_length: int | None = None) -> float:
        key = (pool_index, batch_size, token_count) if kv_length is None else (pool_index, batch_size, token_count, kv_length)
        if key not in decode_chunk_times_us or key not in reported_decode_hits:
            print("[Serving][Timing] " + json.dumps(dict(event="profile", phase="decode", pool_index=pool_index,
                batch_size=batch_size, token_count=token_count, kv_length=kv_length,
                model_sequence_start=(kv_length if kv_length is not None else config.request_profile.isl)+1,
                profile_key=list(key), cache_hit=key in decode_chunk_times_us), sort_keys=True))
            if key in decode_chunk_times_us:
                reported_decode_hits.add(key)
        decode_kwargs = {**simulation_kwargs, "osl": token_count + 1}
        if kv_length is not None:
            decode_kwargs["isl"] = kv_length
        if key not in decode_chunk_times_us:
            if batch_size not in reported_decode_batches:
                report(f"Estimating decode batch_size={batch_size}")
                reported_decode_batches.add(batch_size)
            profile = build_pp_forward_profile(
                workload=generation_payload,
                parallelism=generation_parallel,
                pool_gpu_ids=config.decode_pools[pool_index].gpu_ids,
                batch_size=batch_size,
                sequence_length=token_count,
                phase="generation",
                topology_config=str(config.topology_config),
                transformer_layers=transformer_layers,
                measure_full_model_on_stage_us=lambda stage_ranks: _simulate_phase_us(
                    simulate_live_model=simulate_live_model,
                    simulation_kwargs=decode_kwargs,
                    parallel_kwargs={**generation_parallel_kwargs, "pp_size": 1},
                    batch_size=batch_size,
                    phase="generation",
                    pool_gpu_ids=stage_ranks,
                ),
            )
            decode_chunk_times_us[key] = profile.completion_time_us
        return decode_chunk_times_us[key]
    report("Scheduling prefill/decode pipeline")
    prefill_gpu_ids = {gpu_id for pool in config.prefill_pools for gpu_id in pool.gpu_ids}
    decode_gpu_ids = {gpu_id for pool in config.decode_pools for gpu_id in pool.gpu_ids}
    colocated = bool(prefill_gpu_ids & decode_gpu_ids)
    # Replication means one independent P/D pair per replica.  An asymmetric
    # deployment such as 2P1D is a shared PD pipeline, not a replica set.
    replicated = paired_replicas
    memory_statistics = None
    if config.memory_policy is not None:
        budgets = build_capacity_budgets(config, context_payload, generation_payload)
        report("Scheduling with per-GPU capacity admission (full-output KV reservation)")
        schedule, memory_statistics = schedule_memory_serving(
            arrival_times_us=arrival_times_us, max_inflight_requests=config.request_profile.max_inflight_requests,
            prefill_pools=config.prefill_pools, decode_pools=config.decode_pools, budgets=budgets,
            prefill_time=prefill_service_time, decode_time=decode_chunk_time_us,
            kv_time=kv_transfer_time_us, decode_tokens=config.request_profile.osl, decode_stride=config.model.stride,
            timing_trace=timing_trace)
    elif replicated:
        schedule = schedule_replicated_serving(
            arrival_times_us=arrival_times_us,
            max_inflight_requests=config.request_profile.max_inflight_requests,
            prefill_pools=config.prefill_pools,
            decode_pools=config.decode_pools,
            colocated=colocated,
            prefill_service_time_us=prefill_service_time,
            decode_tokens=config.request_profile.osl,
            decode_stride=config.model.stride,
            decode_chunk_time_us=decode_chunk_time_us,
            kv_transfer_time_us=kv_transfer_time_us,
            timing_trace=timing_trace,
        )
    elif colocated:
        schedule = schedule_colocated_serving(
            arrival_times_us=arrival_times_us,
            max_inflight_requests=config.request_profile.max_inflight_requests,
            prefill_pools=config.prefill_pools,
            decode_pools=config.decode_pools,
            prefill_service_time_us=prefill_service_time,
            decode_tokens=config.request_profile.osl,
            decode_stride=config.model.stride,
            decode_chunk_time_us=lambda batch_size, tokens: decode_chunk_time_us(batch_size, tokens, 0),
            timing_trace=timing_trace,
        )
    else:
        schedule = schedule_pd_pipeline(
            arrival_times_us=arrival_times_us,
            max_inflight_requests=config.request_profile.max_inflight_requests,
            prefill_pools=config.prefill_pools,
            decode_pools=config.decode_pools,
            prefill_service_time_us=prefill_service_time,
            decode_tokens=config.request_profile.osl,
            decode_stride=config.model.stride,
            decode_chunk_time_us=lambda batch_size, tokens: decode_chunk_time_us(batch_size, tokens, 0),
            timing_trace=timing_trace,
            kv_transfer_time_us=kv_transfer_time_us,
            fixed_qps_interval_us=(
                1_000_000.0 / float(config.request_profile.arrival.qps)
                if config.request_profile.arrival.mode == "fixed_qps"
                and config.request_profile.arrival.qps is not None
                else None
            ),
        )
    request_records = [
        RequestRecord(
            request_id=request.request_id,
            arrival_time_us=request.arrival_time_us,
            admission_time_us=request.admission_time_us,
            prefill_finish_time_us=request.prefill_finish_time_us,
            kv_transfer_start_time_us=request.kv_transfer_start_time_us,
            kv_transfer_finish_time_us=request.kv_transfer_finish_time_us,
            decode_start_time_us=request.decode_start_time_us,
            first_token_time_us=request.first_token_time_us,
            finish_time_us=request.finish_time_us,
            output_tokens=config.request_profile.osl,
        )
        for request in schedule.requests
    ]
    total_serving_time_us = max(record.finish_time_us or 0.0 for record in request_records)
    report("Computing serving metrics")
    metrics = build_concurrency_metrics(
        request_records=request_records,
        total_simulated_time_us=total_serving_time_us,
    )
    return ConcurrencySimulationResult(
        config=config,
        request_records=request_records,
        total_simulated_time_us=total_serving_time_us,
        output_token_throughput_tok_per_s=metrics["output_token_throughput_tok_per_s"],
        mean_ttft_ms=metrics["mean_ttft_ms"],
        mean_tpot_ms=metrics["mean_tpot_ms"],
        peak_inflight_requests=schedule.peak_inflight_requests,
        prefill_batches=schedule.prefill_batches,
        memory_statistics=memory_statistics,
        notes=[
            f"Prefill uses {len(config.prefill_pools)} pool(s) with batch_size={prefill_batch_size}.",
            ("Serving replicas use deterministic round-robin request assignment; each replica has an independent TP communication domain."
             if replicated else "") ,
            ("Prefill and decode share device IDs: decode-priority token-boundary scheduling prevents concurrent use of the same pool."
             if colocated else "Prefill completions join active decode at the next token boundary."),
            "KV cache P->D flows are derived from pool GPU IDs and PP/TP shard intersections.",
            _arrival_note(config.request_profile.arrival),
            "Prefill produces the first output token at KV-transfer completion; Decode continuously batches the remaining output tokens up to each pool's configured batch_size.",
            f"Serving config: {config.name}",
            f"Resolved context workload: {config.context_reference_json}",
            f"Resolved generation workload: {config.generation_reference_json}",
            f"Resolved topology config: {config.topology_config}",
            f"Decode chunk timing cache: {sorted(decode_chunk_times_us)}",
            f"KV transfer timing cache: {sorted(kv_transfer_times_us)}",
        ],
    )


def _simulation_duration_us(path: Path, *, remove_after_read: bool = False) -> float:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if remove_after_read:
        # The phase result is a scratch file.  Cleanup failures on read-only or
        # policy-restricted filesystems must not abort an otherwise valid run.
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    duration_us = float(payload.get("total_critical_path_us", 0.0))
    if duration_us <= 0:
        raise ValueError(f"Simulation phase produced a non-positive duration: {path}")
    return duration_us


def _simulate_phase_us(
    *,
    simulate_live_model: Callable[..., Path],
    simulation_kwargs: dict[str, object],
    parallel_kwargs: dict[str, object],
    batch_size: int,
    phase: str,
    pool_gpu_ids: list[int],
) -> float:
    path = simulate_live_model(
        **simulation_kwargs,
        **parallel_kwargs,
        batch_size=batch_size,
        phase=phase,
        mcomm_participant_ranks=pool_gpu_ids,
    )
    return _simulation_duration_us(path, remove_after_read=True)


def _transformer_layers_from_context(context_payload: dict[str, object]) -> int:
    for op in list(context_payload.get("ops_template") or []):
        if not isinstance(op, dict) or str(op.get("class")) != "KVCacheTransfer":
            continue
        value = dict(op.get("params") or {}).get("num_layers")
        if value is not None:
            return max(int(value), 1)
    raise ValueError("Context workload is missing KVCacheTransfer.num_layers for PP serving")


def _arrival_note(arrival: ArrivalConfig) -> str:
    if arrival.mode == "burst":
        return "Request arrival mode: burst (all requests arrive at t=0)."
    if arrival.mode == "fixed_qps":
        return f"Request arrival mode: fixed_qps ({arrival.qps:g} requests/s, first request at t=0)."
    return f"Request arrival mode: {arrival.mode}."


def _validate_serving_config(config: ConcurrentServingConfig) -> None:
    profile = config.request_profile
    if profile.num_requests < 1:
        raise ValueError("request_profile.num_requests must be positive")
    if profile.max_inflight_requests < 1:
        raise ValueError("request_profile.max_inflight_requests must be positive")
    if not config.prefill_pools or not config.decode_pools:
        raise ValueError("Serving config requires at least one prefill and one decode pool.")
    _validate_phase_pool_capacity(
        phase="context",
        parallelism=config.context_parallelism,
        pools=config.prefill_pools,
    )
    _validate_phase_pool_capacity(
        phase="generation",
        parallelism=config.generation_parallelism,
        pools=config.decode_pools,
    )


def _validate_phase_pool_capacity(
    *,
    phase: str,
    parallelism: ParallelismConfig,
    pools: list[PrefillPoolConfig] | list[DecodePoolConfig],
) -> None:
    if parallelism.tp_size < 1 or parallelism.pp_size < 1 or parallelism.attention_dp_size < 1:
        raise ValueError(f"{phase} parallel sizes must be positive")
    attention_width = parallelism.tp_size * parallelism.attention_dp_size
    moe_tp_size = parallelism.moe_tp_size or attention_width
    moe_ep_size = parallelism.moe_ep_size or 1
    if moe_tp_size < 1 or moe_ep_size < 1:
        raise ValueError(f"{phase} MoE parallel sizes must be positive")
    moe_width = moe_tp_size * moe_ep_size
    if moe_width != attention_width:
        raise ValueError(
            f"{phase} parallel width mismatch: TP={parallelism.tp_size} x "
            f"Attention-DP={parallelism.attention_dp_size} is {attention_width}, but "
            f"MoE-TP={moe_tp_size} x MoE-EP={moe_ep_size} is {moe_width}."
        )
    required_gpu_count = max(attention_width, moe_width) * parallelism.pp_size
    for pool in pools:
        if len(pool.gpu_ids) < required_gpu_count:
            raise ValueError(
                f"{phase} pool {pool.name!r} has {len(pool.gpu_ids)} GPU IDs, but "
                f"parallelism requires at least {required_gpu_count} "
                f"(TP={parallelism.tp_size}, PP={parallelism.pp_size}, "
                f"MoE-TP={moe_tp_size}, MoE-EP={moe_ep_size})."
            )
