from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.adapters.mcomm_adapter import (
    _apply_pass_through_route,
    build_mcomm_simulation_request,
    run_mcomm_simulation,
)
from src.utils.path_utils import TOPOLOGY_CONFIG_DIR, resolve_repo_config_path
from src.utils.topology_builder import normalize_topology_payload

from .models import DecodePoolConfig, ParallelismConfig, PrefillPoolConfig


def plan_kv_cache_flows(
    *,
    kv_layout: dict[str, Any],
    batch_size: int,
    isl: int,
    prefill_pool: PrefillPoolConfig,
    decode_pool: DecodePoolConfig,
    context_parallelism: ParallelismConfig,
    generation_parallelism: ParallelismConfig,
    topology_config: str,
) -> list[dict[str, Any]]:
    """Build P-rank to D-rank KV flows from PP/TP shard intersections."""
    p_tp, p_pp = context_parallelism.tp_size, context_parallelism.pp_size
    d_tp, d_pp = generation_parallelism.tp_size, generation_parallelism.pp_size
    required_p, required_d = p_tp * p_pp, d_tp * d_pp
    if len(prefill_pool.gpu_ids) < required_p or len(decode_pool.gpu_ids) < required_d:
        raise ValueError("Pool GPU IDs cannot represent the configured PP/TP ranks")
    num_layers = max(int(kv_layout["num_layers"]), 1)
    total_elements = float(kv_layout["elements_per_token"])
    bytes_per_element = float(kv_layout["bytes_per_element"])
    device_names = _topology_compute_devices(topology_config)
    p_gpu_names = _pool_gpu_names(prefill_pool.gpu_ids[:required_p], device_names)
    d_gpu_names = _pool_gpu_names(decode_pool.gpu_ids[:required_d], device_names)
    flows: list[dict[str, Any]] = []
    for p_stage in range(p_pp):
        for d_stage in range(d_pp):
            layer_fraction = _interval_overlap(p_stage / p_pp, (p_stage + 1) / p_pp, d_stage / d_pp, (d_stage + 1) / d_pp)
            if layer_fraction == 0:
                continue
            for p_rank in range(p_tp):
                for d_rank in range(d_tp):
                    shard_fraction = _interval_overlap(p_rank / p_tp, (p_rank + 1) / p_tp, d_rank / d_tp, (d_rank + 1) / d_tp)
                    if shard_fraction == 0:
                        continue
                    payload_bits = batch_size * isl * total_elements * layer_fraction * shard_fraction * bytes_per_element * 8.0
                    source = p_gpu_names[p_stage * p_tp + p_rank]
                    destination = d_gpu_names[d_stage * d_tp + d_rank]
                    # A colocated P/D rank already has the required shard in
                    # local memory; MComm models network traffic only.
                    if source == destination:
                        continue
                    flows.append({
                        "phase": "kv_cache_transfer",
                        "step": len(flows),
                        "source": source,
                        "destination": destination,
                        "communication_size_bits": payload_bits,
                        "inject_time_ns": 0.0,
                        "group": "kv_cache_transfer:0",
                        "dependency_group": None,
                    })
    return flows


def simulate_kv_cache_transfer_us(
    *,
    flows: list[dict[str, Any]],
    topology_config: str,
    transfer_params: dict[str, Any],
) -> float:
    if not flows:
        return 0.0
    request = build_mcomm_simulation_request(
        op_class="P2P",
        params={"h": 1, "bytes_per_element": 1, "pp_size": 2, **transfer_params},
        runtime_kwargs={"topology_config": topology_config},
    )
    routed_flows = _apply_pass_through_route(
        flows,
        params=transfer_params,
        topology_graph_path=request.topology_graph_path,
    )
    # KV cache 以太网传输：不使用通用 MComm 校正系数
    # 通用校正 (protocol=0.16ms, alpha=1.37) 适用于机内集合通信，
    # 但 KV cache 走以太网/NIC，协议开销和效率模型不同，故跳过校正
    result = run_mcomm_simulation(replace(request, traffic_plan=routed_flows, skip_correction=True))
    return float(result["duration_ms"]) * 1000.0


def _topology_compute_devices(topology_config: str) -> tuple[str, ...]:
    path = resolve_repo_config_path(topology_config, default_dir=TOPOLOGY_CONFIG_DIR)
    payload = normalize_topology_payload(json.loads(Path(path).read_text(encoding="utf-8")))
    names = [
        str(node["id"])
        for node in list(payload.get("nodes") or [])
        if isinstance(node, dict) and str(node.get("role", "")).lower() == "compute_device"
    ]
    if not names:
        raise ValueError(f"Topology has no compute_device nodes: {path}")
    # GPU IDs in serving configs index this declaration order. Do not sort by
    # name: lexicographic ordering would place board 10 before board 2.
    return tuple(names)


def _pool_gpu_names(gpu_ids: list[int], device_names: tuple[str, ...]) -> list[str]:
    names: list[str] = []
    for gpu_id in gpu_ids:
        # Serving-config GPU IDs are logical zero-based topology ranks. Do not
        # infer a one-based convention from a pool that simply omits rank 0.
        if gpu_id < 0 or gpu_id >= len(device_names):
            raise ValueError(f"Pool GPU ID {gpu_id} does not exist in topology with {len(device_names)} compute devices")
        names.append(device_names[gpu_id])
    return names


def _interval_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))
