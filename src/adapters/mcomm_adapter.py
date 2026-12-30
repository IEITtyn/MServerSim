from __future__ import annotations

import itertools
import fcntl
import sys
import tempfile
from threading import Lock
import json
import math
import os
import hashlib
from collections import OrderedDict, defaultdict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import networkx as nx
import yaml
from networkx.readwrite import json_graph

from simulators.MComm.comm_sim.comm_core import routing_weight
from simulators.MComm import AIServerTopologyConfig, MCommSimulator, build_ai_server_topology
from src.utils.topology_builder import normalize_topology_payload

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_GPUS_PER_BOARD = 8
_DEFAULT_INTRA_BOARD_LATENCY_NS = 100_000.0
_DEFAULT_INTRA_BOARD_BANDWIDTH_BPS = 400_000_000_000.0
_DEFAULT_INTER_BOARD_LATENCY_NS = 1_000_000.0
_DEFAULT_INTER_BOARD_BANDWIDTH_BPS = 100_000_000_000.0
_DEFAULT_INCLUDE_CONTROLLER = False
# The launcher gives each simulator process its own output directory.
_OUTPUT_DIR = Path(os.environ.get("MSERVER_SIM_OUTPUT_DIR") or _REPO_ROOT / "outputs")
_CACHE_DIR = _OUTPUT_DIR / "cache" / "mcomm"
_ROUTE_CACHE_PATH = Path(os.environ.get("MSERVER_SIM_ROUTE_CACHE") or _CACHE_DIR / "collective_route_cache.json")
_UNIVERSAL_PROTOCOL_MS = 0.160144
_UNIVERSAL_ALPHA = 1.368468
_ROUTE_CACHE_MEMORY: dict[str, Any] | None = None


def _correct_mcomm_duration_ms(*, raw_duration_ms: float) -> tuple[float, dict[str, Any]]:
    """Apply the universal calibrated correction to every MComm result."""
    protocol = _UNIVERSAL_PROTOCOL_MS
    efficiency = _UNIVERSAL_ALPHA
    corrected = protocol + efficiency * float(raw_duration_ms)
    return corrected, {
        "applied": True,
        "formula": "T_protocol + alpha * T_MComm",
        "scope": "all_mcomm_operations",
        "raw_duration_ms": raw_duration_ms,
        "protocol_ms": protocol,
        "alpha": efficiency,
        "corrected_duration_ms": corrected,
    }


def _load_route_cache_once() -> dict[str, Any]:
    """Read routes for this execution on first use."""
    global _ROUTE_CACHE_MEMORY
    if _ROUTE_CACHE_MEMORY is not None:
        return _ROUTE_CACHE_MEMORY
    try:
        payload = json.loads(_ROUTE_CACHE_PATH.read_text(encoding="utf-8")) if _ROUTE_CACHE_PATH.exists() else {}
    except (OSError, json.JSONDecodeError):
        payload = {}
    _ROUTE_CACHE_MEMORY = payload if isinstance(payload, dict) else {}
    return _ROUTE_CACHE_MEMORY


@dataclass(frozen=True)
class MCommSimulationRequest:
    """MComm 单次仿真的输入包。

    这个对象由 `workload_adapter.py` 里的 `_run_communication_simulator(...)` 构造，
    再交给 `run_mcomm_simulation(...)` 执行。
    """
    op_name: str
    op_class: str
    params: dict[str, Any]
    payload_bits: float
    topology_config: AIServerTopologyConfig
    traffic_plan: list[dict[str, Any]]
    topology_graph_path: str | None = None
    collective_optimization: dict[str, Any] | None = None
    skip_correction: bool = False  # KV cache 以太网传输不使用通用 MComm 校正系数
    repeat_count: float = 1.0


# MComm 适配层。
#
# 调用关系很明确：
# - `workload_adapter.py` 负责判断某个通信算子要不要走 MComm
# - `workload_adapter.py` 调用 `build_mcomm_simulation_request(...)`
# - `workload_adapter.py` 再调用 `run_mcomm_simulation(...)`
#
# 这个文件本身只负责两件事：
# 1. 把通信算子的参数展开成 topology / traffic plan
# 2. 把 traffic plan 喂给 MCommSimulator 并整理成统一结果
# 被调用关系：
# - `workload_adapter.py` 里的 `_run_communication_simulator(...)` 会先调用
#   `build_mcomm_simulation_request(...)`
# - 然后再调用 `run_mcomm_simulation(...)`

_OWNERSHIP_LAYOUT = "attention_tp_to_ep_unique_v1"


def prepare_moe_ownership_graph(nodes, edges):
    """Complete the unfused DeepSeek EP layout in both live and JSON DAGs.

    Attention/shared row-parallel projections produce partial sums. Complete
    them before nonlinear consumers, route each token from one owner, and
    rebuild the replicated attention layout after combine. For mixed EP/ETP send one activation per selected expert shard;
    owners sum the returned partials locally. No extra network reduction.
    """
    if any(node.op_class == "TrainingCompute" for node in nodes.values()):
        return nodes, edges
    result, links = dict(nodes), set(edges)
    for pre in list(nodes.values()):
        if pre.op_class != "MoEDispatch" or not pre.name.endswith("_moe_pre_dispatch"):
            continue
        p = pre.params
        if p.get("moe_token_ownership") == _OWNERSHIP_LAYOUT:
            continue
        tp, dp = _resolve_attention_tp_size(p), _as_int(p.get("attention_dp_size"), default=1)
        ep, etp = _as_int(p.get("moe_ep_size"), default=1), _as_int(p.get("moe_tp_size"), default=1)
        if not (dp > 1 and ep >= 1 and etp >= 1 and ep * etp == tp * dp and _as_int(p.get("pp_size"), default=1) == 1):
            continue
        # Keep unrelated model families and already fused collectives intact.
        if tp == 1 and (etp == 1 or ep == 1):
            continue
        if etp > 1 and (not any(n.name.endswith("_mla_block") for n in nodes.values())
                        or any(n.name.endswith("_tp_allreduce") and not n.name.endswith("_dense_tp_allreduce") for n in nodes.values())):
            continue
        phase = pre.name.removesuffix("_moe_pre_dispatch")
        by_name = {node.name: node for node in result.values()}
        required = [phase + suffix for suffix in (
            "_add_norm_2", "_moe_post_dispatch", "_shared_ffn2_gemm", "_router_gemm", "_mla_block")]
        if any(name not in by_name for name in required):
            raise ValueError("MoE token ownership requires the complete DeepSeek MLA/norm/router/shared graph")
        norm, post, shared, router, mla = [by_name[name] for name in required]
        if not _as_bool(p.get("reduce_results"), default=True):
            raise ValueError("MoE unfused ownership requires explicit partial-result reduction semantics")
        if phase + "_tp_allreduce" in by_name:
            raise ValueError("MoE ownership cannot add reductions to an already folded TP-allreduce graph")
        if any(node.simulator.lower() not in {"default", "mcomm"} for node in (pre, post)):
            raise ValueError("MoE layout requires MComm for both dispatch and combine")

        # Refuse a nonstandard graph rather than move a reduction across a
        # nonlinear consumer. The baseline handles the unfused DeepSeek DAG.
        if (mla.node_id, norm.node_id) not in links:
            raise ValueError("MoE attention reduction needs the MLA -> add_norm_2 boundary")

        layout = dict(moe_token_ownership=_OWNERSHIP_LAYOUT, attention_tp_size=tp,
                      tp_size=tp, attention_dp_size=dp, moe_ep_size=ep, moe_tp_size=etp,
                      num_gpus=ep * etp, pp_size=1,
                      mcomm_collective=("expert_parallel_all_to_all" if ep > 1 else "expert_tp_gather_scatter"))
        for node in (pre, post):
            result[node.node_id] = replace(node, params={**node.params, **layout})
        expert_name = phase + "_moe"
        if expert_name not in by_name or by_name[expert_name].op_class != "MoE":
            raise ValueError("MoE ownership requires its paired MoE compute node")
        expert = by_name[expert_name]
        result[expert.node_id] = replace(expert, params={**expert.params, **layout})

        def insert(anchor, stage, before=False):
            node_id = anchor.node_id + ":" + stage
            if node_id in result:
                raise ValueError(f"Duplicate ownership conversion {node_id}")
            params = {**p, **layout, "moe_layout_stage": stage,
                      "scale_factor": anchor.params.get("scale_factor", p.get("scale_factor", 1)),
                      # TP accumulation and post-TopK output are BF16, matching
                      # the existing unfused TP collective's 2-byte contract.
                      "layout_bytes_per_element": 2.0}
            fields = dict(node_id=node_id, name=phase + "_" + stage,
                          op_class="MoEDispatch", op_type="communication",
                          simulator="MComm", params=params)
            if hasattr(anchor, "op"):
                fields["op"] = None
            result[node_id] = type(anchor)(**fields)
            if before:
                incoming = [(a, b) for a, b in links if b == anchor.node_id]
                links.difference_update(incoming)
                links.update((a, node_id) for a, _ in incoming)
                links.add((node_id, anchor.node_id))
            else:
                outgoing = [(a, b) for a, b in links if a == anchor.node_id]
                links.difference_update(outgoing)
                links.update((node_id, b) for _, b in outgoing)
                links.add((anchor.node_id, node_id))

        if tp == 1:
            continue
        insert(norm, "attention_tp_complete", before=True)
        insert(shared, "shared_tp_complete")
        insert(post, "restore_attention_tokens")
    return result, links


def _dp_token_counts(tokens, batch, dp):
    """Split whole requests first, keeping each request's tokens together."""
    if batch <= 0 or tokens < batch or tokens % batch:
        raise ValueError("Expected a positive, integral number of tokens per request")
    q, r = divmod(batch, dp)
    return [(q + (i < r)) * (tokens // batch) for i in range(dp)]


def _ep_owner_counts(params, runtime_kwargs):
    """Ordinary EP with one DP owner per rank. Explicit byte counts bypass sharding."""
    dp = _as_int(params.get("attention_dp_size"), default=1)
    if (dp <= 1 or _as_float(params.get("payload_bytes"), default=-1) >= 0
            or _as_int(params.get("moe_tp_size"), default=1) != 1
            or _resolve_attention_tp_size(params) != 1
            or _as_int(params.get("moe_ep_size"), default=dp) != dp):
        return ()
    tokens = float(runtime_kwargs.get("global_token_count", runtime_kwargs.get("x", 1)))
    batch = float(runtime_kwargs.get("global_request_count", runtime_kwargs.get("batch_size", tokens)))
    if not tokens.is_integer() or not batch.is_integer():
        raise ValueError("EP requires integral token and request counts")
    return _dp_token_counts(int(tokens), int(batch), dp)


def _ownership_token_counts(params, runtime_kwargs):
    """Exact request-DP then token-TP ownership, including ragged batches."""
    dp = _as_int(params.get("attention_dp_size"), default=1)
    tp = _resolve_attention_tp_size(params)
    ep = _as_int(params.get("moe_ep_size"), default=1)
    if not (dp > 1 and ep >= 1 and ep * _as_int(params.get("moe_tp_size"), default=1) == dp * tp
            and _as_int(params.get("pp_size"), default=1) == 1):
        raise ValueError("Unique token ownership supports PP1, EP*ETP=AttentionTP*DP")
    if runtime_kwargs.get("attention_dp_input_scope") == "local" and "global_token_count" not in runtime_kwargs:
        raise ValueError("Ownership communication needs the exact global token count")
    tokens = float(runtime_kwargs.get("global_token_count", runtime_kwargs.get("x", 1)))
    batch = float(runtime_kwargs.get("global_request_count", runtime_kwargs.get("batch_size", tokens)))
    if not (math.isfinite(tokens) and math.isfinite(batch) and tokens >= 1 and batch >= 1
            and tokens.is_integer() and batch.is_integer() and (tokens / batch).is_integer()):
        raise ValueError("Ownership counts require positive integer requests and tokens/request")
    tokens, batch = int(tokens), int(batch)
    dp_tokens = _dp_token_counts(tokens, batch, dp)
    owners = []
    for local_tokens in dp_tokens:
        q, r = divmod(local_tokens, tp)
        owners.extend(q + (i < r) for i in range(tp))
    assert sum(owners) == tokens
    return dp_tokens, owners


def _direct_target_fractions(params, ep, topk):
    """Expected copies by EP rank, sampling distinct experts uniformly.

    Assign one extra expert to each of the first remainder ranks. Only
    communication is coalesced, not the TopK expert computations.
    """
    experts = _as_int(params.get("num_experts"), default=0)
    if ep == 1:
        return (1.0,), "gather_once_per_token"
    if not 1 <= topk <= experts:
        return (topk / ep,) * ep, "uniform_expert_targets"
    base, extra = divmod(experts, ep)
    total = math.comb(experts, topk)

    def hit(count):
        return (total - math.comb(experts - count, topk)) / total

    if not extra:
        return (hit(base),) * ep, "uniform_distinct_experts_unique_rank"
    return (hit(base + 1),) * extra + (hit(base),) * (ep - extra), "balanced_uneven_unique_rank"


def _mean_target_fraction(fractions):
    if fractions[0] == fractions[-1]:
        return fractions[0]
    return math.fsum(fractions) / len(fractions)


def _direct_ep_fractions(params):
    ep = _as_int(params.get("moe_ep_size"), default=0)
    if (ep > 1 and _as_int(params.get("moe_tp_size"), default=1) == 1
            and _moe_reduce_results_enabled(params)
            and _as_float(params.get("payload_bytes"), default=-1.0) < 0):
        topk = max(_as_int(params.get("topk"), default=1), 1)
        return _direct_target_fractions(params, ep, topk)[0]
    return ()


def _build_ownership_request(*, op_name, op_class, params, runtime_kwargs):
    """Build routing or one fully charged layout conversion; no hidden TP loss."""
    dp_tokens, owners = _ownership_token_counts(params, runtime_kwargs)
    tp, n = _resolve_attention_tp_size(params), len(owners)
    hidden = _as_int(params.get("hidden_size"), default=0)
    topk = _as_int(params.get("topk"), default=0)
    if hidden <= 0 or topk <= 0:
        raise ValueError("Ownership routing requires positive hidden size and TopK")
    topology = _build_topology_config(op_class=op_class, params=params, runtime_kwargs=runtime_kwargs)
    names = _participant_gpu_names(participant_count=n, topology_config=topology, runtime_kwargs=runtime_kwargs)
    stage = params.get("moe_layout_stage")
    pre = _as_bool(params.get("pre_dispatch"), default=False)
    if stage not in {None, "attention_tp_complete", "shared_tp_complete", "restore_attention_tokens"}:
        raise ValueError(f"Unknown ownership conversion {stage!r}")
    width = float(params.get("layout_bytes_per_element", 2)) if stage else _moe_bytes_per_element(params)
    etp = _as_int(params.get("moe_tp_size"), default=1)
    ep = n // etp
    fractions, assumption = _direct_target_fractions(params, ep, topk)
    fraction = _mean_target_fraction(fractions)
    payload = (max(dp_tokens) if stage else max(owners) * n * fraction) * hidden * width * 8
    plan = []

    def flow(source, destination, bits, group, dependency, phase, step=0, **extra):
        if bits > 0 and source != destination:
            plan.append(dict(source=source, destination=destination, communication_size_bits=bits,
                             inject_time_ns=0.0, group=group, dependency_group=dependency,
                             phase=phase, step=step, ownership_layout=_OWNERSHIP_LAYOUT, **extra))

    if not stage and ep == 1:
        # EP1: every rank holds all experts. Send each owner's unique tokens
        # directly to every other rank. Return partial sums to the owner
        # for local reduction, transposing even uneven or empty shards.
        payload = sum(owners) * hidden * width * 8
        phase = "moe_all_gather" if pre else "moe_reduce_scatter"
        for owner, count in enumerate(owners):
            if not count:
                continue
            for peer in range(n):
                src, dst = (owner, peer) if pre else (peer, owner)
                flow(names[src], names[dst], count * hidden * width * 8,
                     f"{phase}:direct", None, phase, logical_shard_index=owner)
    elif not stage:
        # Combine is the transpose of dispatch, not a second
        # owner-to-expert exchange when ownership counts are unequal.
        for owner, count in enumerate(owners):
            # Each of the EP destinations has ETP ranks. All shards
            # consume a complete hidden vector, not a 1/ETP slice.
            for expert in range(n):
                # Rank order is moe_tp_rank * ep + ep_rank.
                bits = count * fractions[expert % ep] * hidden * width * 8
                a, b = (owner, expert) if pre else (expert, owner)
                flow(names[a], names[b], bits, "owned_ep:0", None,
                     "moe_ep_dispatch" if pre else "moe_ep_combine",
                     owner_rank_index=owner, owner_token_count=count)
    else:
        phases = ("all_gather",) if stage == "restore_attention_tokens" else ("reduce_scatter", "all_gather")
        dependency = None
        for phase in phases:
            for step in range(tp - 1):
                group = f"{stage}:{phase}:{step}"
                for d, count in enumerate(dp_tokens):
                    for lane in range(tp):
                        source = d * tp + lane
                        # ReduceScatter leaves chunk lane+1 on this rank.
                        # Its following AllGather starts from that chunk;
                        # restoration instead starts from the owner's lane.
                        offset = 1 if phase == "all_gather" and stage != "restore_attention_tokens" else 0
                        shard = (lane + offset - step) % tp
                        # Restoration forwards each actual owner's shard;
                        # accumulation rings use equal hidden-vector chunks.
                        chunk = owners[d * tp + shard] if stage == "restore_attention_tokens" else count / tp
                        flow(names[source], names[d * tp + (lane + 1) % tp],
                             chunk * hidden * width * 8, group, dependency, phase, step,
                             logical_shard_index=shard)
                dependency = group

    if float(params.get("scale_factor", 1)) == 0:
        plan, payload = [], 0.0
    path = _resolve_topology_graph_path(runtime_kwargs)
    plan = _apply_pass_through_route(plan, params=params, topology_graph_path=path)
    plan, routes = _apply_load_balanced_routes(plan, op_class=op_class, topology_graph_path=path)
    return MCommSimulationRequest(op_name=op_name, op_class=op_class, params=dict(params),
        payload_bits=payload, topology_config=topology, traffic_plan=plan, topology_graph_path=path,
        collective_optimization=dict(selected=_OWNERSHIP_LAYOUT, stage=stage or ("dispatch" if pre else "combine"),
            dp_token_counts=dp_tokens, owner_token_counts=owners, routing_assumption=None if stage else assumption,
            layout_transport_dtype="bfloat16" if stage else None, load_balanced_routes=routes,
            transport_algorithm="ring" if stage else "direct"))


def build_mcomm_simulation_request(
    *, op_name: str = "", op_class: str, params: dict[str, Any],
    runtime_kwargs: dict[str, Any] | None = None,
) -> MCommSimulationRequest:
    """Build one collective; folded layers repeat its complete latency."""
    runtime_kwargs = dict(runtime_kwargs or {})
    # Core uses this factor to distribute folded layers over PP stages (or
    # remove already-expanded P2P boundaries), not to shrink each message.
    stage_fraction = float(runtime_kwargs.pop("mcomm_payload_scale", 1.0))
    layer_scale = float(params.get("scale_factor", 1.0))
    repeats = layer_scale * stage_fraction
    if any(not math.isfinite(x) or x < 0 for x in (layer_scale, stage_fraction, repeats)):
        raise ValueError("MComm scale_factor must be finite and non-negative")
    single_params = {**params, "scale_factor": 1.0 if repeats > 0 else 0.0}
    request = _build_single_mcomm_simulation_request(
        op_name=op_name, op_class=op_class, params=single_params, runtime_kwargs=runtime_kwargs,
    )
    return replace(request, repeat_count=repeats)


def _build_single_mcomm_simulation_request(
    *,
    op_name: str = "",
    op_class: str,
    params: dict[str, Any],
    runtime_kwargs: dict[str, Any] | None = None,
) -> MCommSimulationRequest:
    """把通信算子参数展开成 MComm 能执行的请求对象。

    被 `workload_adapter.py` 调用，用来把单个通信算子的语义参数转换成：
    - `payload_bits`
    - `topology_config`
    - `traffic_plan`
    """
    runtime_kwargs = dict(runtime_kwargs or {})
    if params.get("moe_token_ownership") == _OWNERSHIP_LAYOUT:
        return _build_ownership_request(op_name=op_name, op_class=op_class, params=params, runtime_kwargs=runtime_kwargs)
    if op_class == "CustomAllReduce":
        ranks = runtime_kwargs.get("mcomm_participant_ranks")
        tp = max(_as_int(params.get("tp_size"), default=1), 1)
        dp = max(_as_int(params.get("attention_dp_size"), default=1), 1)
        # Serving supplies the whole PP-stage pool and aggregate token count.
        # Attention-DP replicas perform independent TP collectives concurrently.
        if (dp > 1 and isinstance(ranks, (list, tuple)) and len(ranks) == tp * dp
                and not runtime_kwargs.get("mcomm_collective_rank_groups")):
            runtime_kwargs["mcomm_collective_rank_groups"] = [
                list(ranks[i:i + tp]) for i in range(0, len(ranks), tp)
            ]
            runtime_kwargs["x"] = max(math.ceil(_as_float(runtime_kwargs.get("x"), default=1) / dp), 1)
    topology_graph_path = _resolve_topology_graph_path(runtime_kwargs)
    payload_bits = _payload_bits(
        op_class=op_class,
        params=params,
        runtime_kwargs=runtime_kwargs,
    )
    topology_config = _build_topology_config(op_class=op_class, params=params, runtime_kwargs=runtime_kwargs)
    if payload_bits <= 0.0:
        return MCommSimulationRequest(
            op_name=op_name,
            op_class=op_class,
            params=dict(params),
            payload_bits=0.0,
            topology_config=topology_config,
            traffic_plan=[],
            topology_graph_path=topology_graph_path,
            collective_optimization={"selected": "noop", "reason": "explicit_zero_scale_factor"},
        )
    # Only one GPU → no communication possible, return zero duration immediately.
    participant_ranks = runtime_kwargs.get("mcomm_participant_ranks")
    if isinstance(participant_ranks, (list, tuple)) and len(participant_ranks) <= 1:
        return MCommSimulationRequest(
            op_name=op_name,
            op_class=op_class,
            params=dict(params),
            payload_bits=0.0,
            topology_config=topology_config,
            traffic_plan=[],
            topology_graph_path=topology_graph_path,
            collective_optimization={"selected": "noop", "reason": "single_participant"},
        )
    traffic_plan = _build_traffic_plan(
        op_class=op_class,
        payload_bits=payload_bits,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
        params=params,
    )
    collective_optimization: dict[str, Any] | None = None
    if op_class == "Broadcast":
        traffic_plan, collective_optimization = _build_broadcast_traffic_plan(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            params=params,
            topology_graph_path=topology_graph_path,
        )
    elif op_class == "AllGather":
        traffic_plan, collective_optimization = _build_allgather_traffic_plan(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            params=params,
            topology_graph_path=topology_graph_path,
        )
    elif op_class == "AllToAll":
        traffic_plan = _build_alltoall_plan(
            phase_name="all_to_all",
            payload_bits=payload_bits,
            participant_gpu_names=_participant_gpu_names(
                participant_count=_collective_participant_count(params),
                topology_config=topology_config,
                runtime_kwargs=runtime_kwargs,
            ),
            dependency_group=None,
        )
        collective_optimization = {
            "selected": "normal",
            "reason": "alltoall_uses_direct_per_peer_exchange",
            "required_capability": None,
        }
    elif op_class == "Reduce":
        traffic_plan, collective_optimization = _build_reduce_traffic_plan(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            params=params,
            topology_graph_path=topology_graph_path,
        )
    elif op_class == "ReduceScatter":
        traffic_plan, collective_optimization = _build_reducescatter_traffic_plan(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            params=params,
            topology_graph_path=topology_graph_path,
        )
    elif op_class == "AllReduce":
        rank_groups = runtime_kwargs.get("mcomm_collective_rank_groups") or params.get("mcomm_collective_rank_groups")
        if isinstance(rank_groups, list) and rank_groups:
            traffic_plan = _build_parallel_ring_allreduce_rank_groups(
                payload_bits=payload_bits,
                rank_groups=rank_groups,
                topology_config=topology_config,
                runtime_kwargs=runtime_kwargs,
            )
            collective_optimization = {
                "selected": "explicit_rank_groups",
                "rank_group_count": len(rank_groups),
                "algorithm": "parallel_ring_allreduce",
            }
        else:
            traffic_plan, collective_optimization = _build_allreduce_traffic_plan(
                payload_bits=payload_bits,
                topology_config=topology_config,
                runtime_kwargs=runtime_kwargs,
                params=params,
                topology_graph_path=topology_graph_path,
            )
    traffic_plan = _apply_pass_through_route(
        traffic_plan,
        params=params,
        topology_graph_path=topology_graph_path,
    )
    traffic_plan, route_details = _apply_load_balanced_routes(
        traffic_plan,
        op_class=op_class,
        topology_graph_path=topology_graph_path,
    )
    if collective_optimization is None:
        collective_optimization = {}
    collective_optimization["load_balanced_routes"] = route_details
    return MCommSimulationRequest(
        op_name=op_name,
        op_class=op_class,
        params=dict(params),
        payload_bits=payload_bits,
        topology_config=topology_config,
        traffic_plan=traffic_plan,
        topology_graph_path=topology_graph_path,
        collective_optimization=collective_optimization,
    )


def _apply_pass_through_route(
    traffic_plan: list[dict[str, Any]],
    *,
    params: dict[str, Any],
    topology_graph_path: str | None,
) -> list[dict[str, Any]]:
    """Route every flow through ``params['pass-through']`` when requested.

    The original plan defines communication groups. Each group becomes an
    inbound group (source to route) followed by an outbound group (route to
    destination), preserving the original group dependencies and concurrency.
    """
    route = params.get("pass-through", "default")
    if route in (None, "", "default"):
        return traffic_plan
    route = str(route)
    if topology_graph_path:
        graph = _load_pass_through_validation_graph(topology_graph_path)
        if route not in graph:
            raise ValueError(
                f"pass-through node {route!r} is not present in topology: {topology_graph_path}"
            )

    grouped_items: dict[str, list[dict[str, Any]]] = {}
    for item in traffic_plan:
        grouped_items.setdefault(str(item["group"]), []).append(item)

    completed_group = {
        group: f"{group}:pass-through:out"
        for group in grouped_items
    }
    transformed: list[dict[str, Any]] = []
    for group, group_items in grouped_items.items():
        inbound_group = f"{group}:pass-through:in"
        outbound_group = completed_group[group]
        dependency = group_items[0].get("dependency_group")
        mapped_dependency = completed_group.get(str(dependency)) if dependency else None
        inbound_items = [item for item in group_items if str(item["source"]) != route]
        outbound_items = [item for item in group_items if str(item["destination"]) != route]

        if inbound_items:
            for item in inbound_items:
                inbound = dict(item)
                inbound.update(destination=route, group=inbound_group, dependency_group=mapped_dependency)
                transformed.append(inbound)

        # A route that is already the source needs no inbound hop. Conversely,
        # a route that is already the destination finishes at the inbound hop.
        if outbound_items:
            outbound_dependency = inbound_group if inbound_items else mapped_dependency
            for item in outbound_items:
                outbound = dict(item)
                outbound.update(
                    source=route,
                    group=outbound_group,
                    dependency_group=outbound_dependency,
                )
                transformed.append(outbound)
        elif inbound_items:
            # Preserve the completed-group name expected by later groups.
            for item in transformed[-len(inbound_items):]:
                item["group"] = outbound_group
    return transformed


def _apply_load_balanced_routes(
    traffic_plan: list[dict[str, Any]],
    *,
    op_class: str,
    topology_graph_path: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assign and cache deterministic balanced shortest paths for every multi-flow plan."""
    if len(traffic_plan) <= 1:
        return traffic_plan, {"applied": False, "reason": "single_flow_plan"}
    if not topology_graph_path:
        return traffic_plan, {"applied": False, "reason": "no_custom_topology"}
    graph = _load_pass_through_validation_graph(topology_graph_path)
    topology_hash = hashlib.sha256(Path(topology_graph_path).read_bytes()).hexdigest()
    signature = [(str(item["source"]), str(item["destination"]), str(item.get("phase", "")), int(item.get("step", 0))) for item in traffic_plan]
    allocator = "global_minmax_v3"
    fixed_moe_routes = op_class == "MoEDispatch" and all(
        item.get("phase") in {"moe_ep_dispatch", "moe_ep_combine",
                              "moe_all_gather", "moe_reduce_scatter"}
        for item in traffic_plan
    )
    if fixed_moe_routes:
        # Route the active pairs with equal weights on a cold cache. This
        # fixes paths independently of which batch runs first. The simulator
        # still receives the original, potentially unequal per-flow sizes.
        allocator = "fixed_moe_pairs_v1"
    elif any(item.get("ownership_layout") == _OWNERSHIP_LAYOUT for item in traffic_plan):
        # TP layout conversions retain their existing volume-aware routing.
        signature = [(*key, float(item["communication_size_bits"]))
                     for key, item in zip(signature, traffic_plan)]
    # Include the allocator version so routes generated by the old sequential
    # greedy allocator cannot be silently reused after an algorithm change.
    key = hashlib.sha256(json.dumps({
        "allocator": allocator,
        "topology": topology_hash,
        "op": op_class,
        "signature": signature,
    }, sort_keys=True).encode()).hexdigest()
    cache = _load_route_cache_once()
    routes = cache.get(key)
    cache_hit = isinstance(routes, list) and len(routes) == len(traffic_plan)
    if not cache_hit:
        # Global min-max assignment.  The initial pass places the most
        # constrained flows first; the improvement pass then evaluates every
        # legal migration and applies the one that improves the *global*
        # objective.  This is still deterministic, keeps shortest paths only,
        # and reaches exact balance for the symmetric Ring AllToAll case.
        weight = routing_weight(graph)
        candidates_by_flow: list[list[list[str]]] = []
        for item in traffic_plan:
            candidates_by_flow.append(list(nx.all_shortest_paths(
                graph, item["source"], item["destination"], weight=weight
            )))

        def edge_key(a: str, b: str) -> tuple[str, str]:
            return tuple(sorted((a, b)))

        def path_edges(path: list[str]) -> list[tuple[str, str]]:
            return [edge_key(a, b) for a, b in zip(path, path[1:])]

        bandwidth = {
            edge_key(a, b): max(float(data.get("bandwidth_bps", 1.0)), 1.0)
            for a, b, data in graph.edges(data=True)
        }
        amounts = ([1.0] * len(traffic_plan) if fixed_moe_routes else
                   [float(item["communication_size_bits"]) for item in traffic_plan])
        load: defaultdict[tuple[str, str], float] = defaultdict(float)
        routes: list[list[str] | None] = [None] * len(traffic_plan)
        order = sorted(
            range(len(traffic_plan)),
            key=lambda i: (len(candidates_by_flow[i]), -amounts[i], tuple(candidates_by_flow[i][0])),
        )

        def objective() -> tuple[float, float, float]:
            utilizations = [load[e] / bandwidth[e] for e in bandwidth]
            if not utilizations:
                return (0.0, 0.0, 0.0)
            return (max(utilizations), sum(x * x for x in utilizations), sum(utilizations))

        for i in order:
            selected = min(
                candidates_by_flow[i],
                key=lambda path: (
                    max((load[e] + amounts[i]) / bandwidth[e] for e in path_edges(path)),
                    sum((load[e] + amounts[i]) / bandwidth[e] for e in path_edges(path)),
                    tuple(path),
                ),
            )
            routes[i] = selected
            for edge in path_edges(selected):
                load[edge] += amounts[i]

        # Coordinate descent over complete routes.  It deliberately uses a
        # strict lexicographic objective to prevent oscillation.
        for _ in range(max(1, len(traffic_plan) * 4)):
            current_objective = objective()
            best_move: tuple[tuple[float, float, float], int, list[str]] | None = None
            for i, current in enumerate(routes):
                assert current is not None
                old_edges = path_edges(current)
                for candidate in candidates_by_flow[i]:
                    if candidate == current:
                        continue
                    new_edges = path_edges(candidate)
                    for edge in old_edges:
                        load[edge] -= amounts[i]
                    for edge in new_edges:
                        load[edge] += amounts[i]
                    candidate_objective = objective()
                    for edge in new_edges:
                        load[edge] -= amounts[i]
                    for edge in old_edges:
                        load[edge] += amounts[i]
                    move = (candidate_objective, i, candidate)
                    if candidate_objective < current_objective and (best_move is None or move < best_move):
                        best_move = move
            if best_move is None:
                break
            _, i, selected = best_move
            for edge in path_edges(routes[i]):
                load[edge] -= amounts[i]
            routes[i] = selected
            for edge in path_edges(selected):
                load[edge] += amounts[i]

        routes = [route for route in routes if route is not None]
        cache[key] = routes
        try:
            _ROUTE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            _ROUTE_CACHE_PATH.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
        except OSError:
            # Persistence is an optimization; temporary/read-only test
            # workspaces must still build a valid balanced plan.
            pass
    updated = []
    for item, route in zip(traffic_plan, routes):
        copy = dict(item)
        copy["path_override"] = list(route)
        updated.append(copy)
    return updated, {"applied": True, "cache_hit": cache_hit, "cache_key": key, "route_count": len(routes)}


def _load_pass_through_validation_graph(path_str: str) -> nx.Graph:
    path = Path(path_str)
    payload = normalize_topology_payload(json.loads(path.read_text(encoding="utf-8")))
    graph = json_graph.node_link_graph(payload, directed=False, multigraph=False)
    if graph.number_of_nodes() == 0:
        raise ValueError(f"Custom topology graph is empty: {path}")
    return graph


def run_mcomm_simulation(request: MCommSimulationRequest) -> dict[str, Any]:
    single = _run_single_mcomm_simulation(request)
    single_ms = float(single["duration_ms"])
    correction = single["details"].get("duration_correction") or {}
    # Requested accounting policy: charge the validated intercept once per folded node.
    # Preserve single-message simulation/cache semantics and repeat only the
    # variable part. Fractional PP allocations retain their proportional cost.
    protocol_ms = float(correction.get("protocol_ms", 0.0)) if correction.get("applied") else 0.0
    protocol_count = min(request.repeat_count, 1.0)
    total_ms = (single_ms - protocol_ms) * request.repeat_count + protocol_ms * protocol_count
    return {
        "duration_ms": total_ms,
        "details": {
            **single["details"],
            "repeat_count": request.repeat_count,
            "single_collective_duration_ms": single_ms,
            "payload_bits_per_collective": request.payload_bits,
            "total_payload_bits": request.payload_bits * request.repeat_count,
            "total_protocol_duration_ms": protocol_ms * protocol_count,
            "protocol_application_count": protocol_count if protocol_ms else 0.0,
            "repetition_formula": "total = repeats * (single_collective_duration_ms - protocol_ms) + min(repeats, 1) * protocol_ms",
        },
    }


# Automatic cache of complete, independently simulated single collectives.
# Repetition stays outside this boundary, so layer counts never merge messages.
_RESULT_CACHE_SCHEMA = 1
_RESULT_CACHE_DEFAULT = _CACHE_DIR / 'results'
_RESULT_CACHE_MEMORY: OrderedDict[tuple[str, str], str] = OrderedDict()
_RESULT_CACHE_MEMORY_BYTES = 0
_RESULT_CACHE_MEMORY_LIMIT = 64 * 1024 * 1024
_RESULT_CACHE_MEMORY_LOCK = Lock()
_RESULT_CACHE_STRIPES = [Lock() for _ in range(64)]


def _result_cache_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


@lru_cache(maxsize=1)
def _mcomm_model_fingerprint() -> str:
    """Invalidate on backend/adapter/topology-helper or runtime version changes."""
    paths = sorted((_REPO_ROOT / 'simulators' / 'MComm').rglob('*.py'))
    paths += [Path(__file__), _REPO_ROOT / 'src' / 'utils' / 'topology_builder.py']
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(_REPO_ROOT)).encode())
        digest.update(path.read_bytes())
    digest.update(_result_cache_json(dict(python=list(sys.version_info[:2]),
        networkx=nx.__version__, yaml=yaml.__version__)).encode())
    return digest.hexdigest()


def _mcomm_result_cache_key(request: MCommSimulationRequest) -> tuple[str, dict[str, Any]]:
    topology = None
    if request.topology_graph_path:
        path = Path(request.topology_graph_path)
        # Contents, not pathname/mtime; preserve node/list order because it can
        # define ranks, while formatting and mapping-key order are irrelevant.
        topology = normalize_topology_payload(json.loads(path.read_text(encoding='utf-8')))
    optimization = request.collective_optimization
    if isinstance(optimization, dict):
        optimization = dict(optimization)
        route_details = optimization.get('load_balanced_routes')
        if isinstance(route_details, dict):
            # A planner cache hit is diagnostic state, not a different route.
            optimization['load_balanced_routes'] = {k:v for k,v in route_details.items() if k != 'cache_hit'}
    payload = dict(schema=_RESULT_CACHE_SCHEMA, model=_mcomm_model_fingerprint(),
        op_class=request.op_class,
        params=request.params,
        payload_bits=request.payload_bits,
        topology_config=asdict(request.topology_config) if request.topology_config is not None else None,
        topology_document=topology, traffic_plan=request.traffic_plan,
        collective_optimization=optimization,
        skip_correction=request.skip_correction,
        correction=dict(protocol_ms=_UNIVERSAL_PROTOCOL_MS, alpha=_UNIVERSAL_ALPHA))
    # op_name is a label; repeat_count scales this single result afterwards.
    canonical = _result_cache_json(payload)
    return hashlib.sha256(canonical.encode()).hexdigest(), json.loads(canonical)


def _remember_mcomm_result(memory_key: tuple[str, str], text: str) -> None:
    global _RESULT_CACHE_MEMORY_BYTES
    with _RESULT_CACHE_MEMORY_LOCK:
        previous = _RESULT_CACHE_MEMORY.pop(memory_key, None)
        if previous is not None:
            _RESULT_CACHE_MEMORY_BYTES -= len(previous.encode())
        size = len(text.encode())
        if size > _RESULT_CACHE_MEMORY_LIMIT:
            return
        _RESULT_CACHE_MEMORY[memory_key] = text
        _RESULT_CACHE_MEMORY_BYTES += size
        while len(_RESULT_CACHE_MEMORY) > 64 or _RESULT_CACHE_MEMORY_BYTES > _RESULT_CACHE_MEMORY_LIMIT:
            _, old = _RESULT_CACHE_MEMORY.popitem(last=False)
            _RESULT_CACHE_MEMORY_BYTES -= len(old.encode())


def _decode_mcomm_result_entry(text: str, key: str, payload: dict) -> dict | None:
    try:
        entry = json.loads(text)
        if not isinstance(entry, dict) or entry.get('schema') != _RESULT_CACHE_SCHEMA:
            return None
        if entry.get('cache_key') != key or entry.get('request') != payload:
            return None
        result = entry['result']
        value = float(result['duration_ms'])
        if not math.isfinite(value) or value < 0 or result['details']['source_mode'] != 'mcomm_simulation':
            return None
        if hashlib.sha256(_result_cache_json(result).encode()).hexdigest() != entry['result_sha256']:
            return None
        return result
    except (KeyError, TypeError, ValueError):
        return None


def _mark_mcomm_result_cache(result: dict, request: MCommSimulationRequest, metadata: dict) -> dict:
    # Each hit is freshly decoded: callers cannot mutate the stored result.
    details = dict(result['details'])
    if metadata.get('hit'):
        details.update(source_mode='mcomm_result_cache', cached_source_mode=details['source_mode'],
                       collective_optimization=request.collective_optimization)
        if isinstance(details.get('topology'), dict):
            details['topology'] = {**details['topology'], 'topology_graph_path': request.topology_graph_path}
    return {**result, 'details': {**details, 'result_cache': metadata}}


def _run_single_mcomm_simulation(request: MCommSimulationRequest) -> dict[str, Any]:
    """Reuse only exact complete requests; never promote legacy formula tables."""
    configured = os.environ.get('MSERVER_SIM_MCOMM_RESULT_CACHE', '')
    if configured.lower() == 'off':
        result = _simulate_single_mcomm_uncached(request)
        return _mark_mcomm_result_cache(result, request, dict(enabled=False, hit=False, reason='disabled'))
    try:
        key, payload = _mcomm_result_cache_key(request)
    except (OSError, TypeError, ValueError) as error:
        result = _simulate_single_mcomm_uncached(request)
        return _mark_mcomm_result_cache(result, request, dict(enabled=False, hit=False, reason=str(error)))
    directory = Path(configured).expanduser().resolve() if configured else _RESULT_CACHE_DEFAULT
    path = directory / key[:2] / (key + '.json')
    memory_key = (str(directory), key)
    metadata = dict(enabled=True, hit=False, cache_key=key, entry_path=str(path),
                    model_fingerprint=payload['model'], scope='single_collective')
    # Per-key process lock plus bounded thread stripes: other keys can compute
    # concurrently; a competing process waits then reads the published result.
    with _RESULT_CACHE_STRIPES[int(key[:8],16) % len(_RESULT_CACHE_STRIPES)]:
        with _RESULT_CACHE_MEMORY_LOCK:
            text = _RESULT_CACHE_MEMORY.get(memory_key)
            if text is not None:
                _RESULT_CACHE_MEMORY.move_to_end(memory_key)
        result = _decode_mcomm_result_entry(text, key, payload) if text else None
        if result is not None:
            return _mark_mcomm_result_cache(result, request, {**metadata, 'hit':True, 'tier':'memory'})
        handle = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.with_suffix('.lock').open('a')
            fcntl.flock(handle, fcntl.LOCK_EX)
        except OSError as error:
            if handle is not None:
                handle.close()
            result = _simulate_single_mcomm_uncached(request)
            return _mark_mcomm_result_cache(result, request, {**metadata, 'enabled':False, 'reason':str(error)})
        try:
            try:
                text = path.read_text(encoding='utf-8')
                result = _decode_mcomm_result_entry(text, key, payload)
            except (OSError, UnicodeError):
                result = None
            if result is not None:
                _remember_mcomm_result(memory_key, text)
                return _mark_mcomm_result_cache(result, request, {**metadata, 'hit':True, 'tier':'disk'})
            result = _simulate_single_mcomm_uncached(request)
            value = float(result['duration_ms'])
            if not math.isfinite(value) or value < 0:
                raise ValueError('MComm returned an invalid duration; result was not cached')
            if result['details'].get('source_mode') != 'mcomm_simulation':
                return _mark_mcomm_result_cache(result, request, {**metadata, 'stored':False, 'reason':'non_simulation_source'})
            entry = dict(schema=_RESULT_CACHE_SCHEMA, cache_key=key, request=payload,
                origin_op_name=request.op_name, result=result,
                result_sha256=hashlib.sha256(_result_cache_json(result).encode()).hexdigest())
            text = _result_cache_json(entry)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
                        prefix='.'+key+'-',suffix='.tmp',delete=False) as output:
                    temporary = Path(output.name)
                    output.write(text)
                os.replace(temporary, path)
                metadata['stored'] = True
            except OSError as error:
                metadata.update(stored=False, write_error=str(error))
            finally:
                if temporary is not None:
                    try:
                        temporary.unlink(missing_ok=True)
                    except OSError:
                        pass
            _remember_mcomm_result(memory_key, text)
            return _mark_mcomm_result_cache(result, request, {**metadata, 'tier':'computed'})
        finally:
            handle.close()


def _simulate_single_mcomm_uncached(request: MCommSimulationRequest) -> dict[str, Any]:
    """真正执行一次 MComm 仿真。

    被 `workload_adapter.py` 调用。这里会：
    1. 构建 AI server topology
    2. 创建 `MCommSimulator`
    3. 按 traffic plan 注入任务并等待完成
    4. 返回统一格式的 duration / details
    """
    topology = _load_topology_graph(request)
    simulator = MCommSimulator(topology)
    if not request.traffic_plan:
        return {
            "duration_ms": 0.0,
            "details": _build_mcomm_result_details(request=request, task_records=[]),
        }
    task_records = _execute_mcomm_request(simulator=simulator, request=request)
    final_completion_ns = _final_completion_ns(task_records=task_records, op_class=request.op_class)
    raw_duration_ms = final_completion_ns / 1_000_000.0
    if request.skip_correction:
        # KV cache 以太网传输：不使用通用 MComm 校正系数
        duration_ms = raw_duration_ms
        correction = {
            "applied": False,
            "reason": "kv_cache_ethernet_transfer_skip_universal_correction",
            "formula": "T_raw (no correction)",
            "scope": "kv_cache_transfer_only",
            "raw_duration_ms": raw_duration_ms,
            "corrected_duration_ms": duration_ms,
        }
    else:
        duration_ms, correction = _correct_mcomm_duration_ms(
            raw_duration_ms=raw_duration_ms,
        )
    return {
        "duration_ms": duration_ms,
        "details": {
            **_build_mcomm_result_details(request=request, task_records=task_records),
            "duration_correction": correction,

        },
    }


def _load_topology_graph(request: MCommSimulationRequest) -> nx.Graph:
    """加载本次 MComm 仿真要使用的拓扑图。

    被 `run_mcomm_simulation(...)` 调用：
    - 如果 `sim --topology-config` 提供了自定义拓扑 JSON，就优先加载它
    - 如果没有提供，则使用默认树形拓扑 `build_ai_server_topology()`
    """
    if not request.topology_graph_path:
        return build_ai_server_topology(request.topology_config)

    path = Path(request.topology_graph_path)
    payload = normalize_topology_payload(json.loads(path.read_text(encoding="utf-8")))
    graph = json_graph.node_link_graph(payload, directed=False, multigraph=False)
    if graph.number_of_nodes() == 0:
        raise ValueError(f"Custom topology graph is empty: {path}")
    _normalize_custom_topology_graph(graph, payload=payload)
    return graph


def _normalize_custom_topology_graph(graph: nx.Graph, *, payload: dict[str, Any] | None = None) -> None:
    """规范化自定义 topology 中的计算卡节点属性。

    规则：
    - 节点可以自己写 `gpu_type`
    - 如果节点没写，则回退到 topology 顶层的 `gpu_type`
    """
    payload = payload or {}
    default_gpu_type = payload.get("gpu_type")
    for _, attrs in graph.nodes(data=True):
        role = str(attrs.get("role", "")).strip().lower()
        if role == "compute_device":
            attrs.setdefault("is_compute_device", True)
        gpu_type = attrs.get("gpu_type", default_gpu_type)
        if gpu_type is not None:
            attrs.setdefault("gpu_type", str(gpu_type))
            attrs.setdefault("system", str(gpu_type))


def _await_completions(simulator: MCommSimulator, *, task_ids: list[int], op_class: str) -> dict[int, Any]:
    """等待一批 MComm task 完成。

    这是 `run_mcomm_simulation(...)` 的内部 helper，外部不会直接调用。
    """
    pending = set(task_ids)
    completed_by_task_id: dict[int, Any] = {}

    while pending:
        completed_tasks = simulator.get_completed_tasks()
        if not completed_tasks:
            break
        for task in completed_tasks:
            if task.task_id in pending:
                completed_by_task_id[task.task_id] = task
                pending.discard(task.task_id)

    if pending:
        completed_tasks = simulator.get_completed_tasks(current_time_ns="1 h")
        for task in completed_tasks:
            if task.task_id in pending:
                completed_by_task_id[task.task_id] = task
                pending.discard(task.task_id)

    if pending:
        raise RuntimeError(f"MComm tasks {sorted(pending)} did not complete for op_class={op_class!r}")
    return completed_by_task_id


def _execute_mcomm_request(
    *,
    simulator: MCommSimulator,
    request: MCommSimulationRequest,
) -> list[dict[str, Any]]:
    """按 group 顺序执行整份 traffic plan。

    这是 `run_mcomm_simulation(...)` 的内部 helper，负责把 plan 中的并发注入
    分组拆开执行。
    """
    task_records: list[dict[str, Any]] = []
    for _, group_items_iter in itertools.groupby(request.traffic_plan, key=lambda item: item["group"]):
        group_items = list(group_items_iter)
        inject_time_ns = _resolve_group_inject_time_ns(group_items=group_items, task_records=task_records)
        injected, completions = _inject_and_complete_group(
            simulator=simulator,
            group_items=group_items,
            inject_time_ns=inject_time_ns,
            op_class=request.op_class,
        )
        task_records.extend(
            _build_group_task_records(
                injected=injected,
                inject_time_ns=inject_time_ns,
                completions=completions,
            )
        )
    return task_records


def _resolve_group_inject_time_ns(
    *,
    group_items: list[dict[str, Any]],
    task_records: list[dict[str, Any]],
) -> float:
    """计算当前 group 的注入时刻。

    如果这个 group 依赖前一个 group，则等前一个 group 完成后再注入。

    这层依赖不是 core 生成的，而是 adapter 在展开通信算子时补出来的：
    - `CustomAllReduce` 会在 `_build_ring_allreduce_plan(...)` 里拆成
      `reduce_scatter` 和 `all_gather` 两个阶段
    - 每个阶段再拆成多个 group
    - 这些 group 通过 `dependency_group` 串起来

    所以这里的逻辑是“执行 adapter 生成好的 group 依赖”，不是重新推导
    core 的 DAG 依赖。
    """
    inject_time_ns = group_items[0]["inject_time_ns"]
    dependency_group = group_items[0]["dependency_group"]
    if dependency_group:
        return max(record["completion_time_ns"] for record in task_records if record["group"] == dependency_group)
    return inject_time_ns


def _inject_and_complete_group(
    *,
    simulator: MCommSimulator,
    group_items: list[dict[str, Any]],
    inject_time_ns: float,
    op_class: str,
) -> tuple[list[tuple[dict[str, Any], int]], dict[int, Any]]:
    """把一个 group 的所有通信流一次性注入到 MComm，并收集完成时间。"""
    injected: list[tuple[dict[str, Any], int]] = []
    for traffic in group_items:
        task_id = simulator.inject_traffic(
            source=traffic["source"],
            destination=traffic["destination"],
            communication_size_bits=traffic["communication_size_bits"],
            inject_time_ns=inject_time_ns,
            path_override=traffic.get("path_override"),
        )
        injected.append((traffic, task_id))
    completions = _await_completions(simulator, task_ids=[task_id for _, task_id in injected], op_class=op_class)
    return injected, completions


def _build_group_task_records(
    *,
    injected: list[tuple[dict[str, Any], int]],
    inject_time_ns: float,
    completions: dict[int, Any],
) -> list[dict[str, Any]]:
    """把 group 中每个 traffic 条目和对应 completion 组装成最终 task 记录。"""
    dependency_group = injected[0][0]["dependency_group"]
    records: list[dict[str, Any]] = []
    for traffic, task_id in injected:
        completed = completions[task_id]
        records.append(
            {
                "task_id": task_id,
                "phase": traffic["phase"],
                "step": traffic["step"],
                "source": traffic["source"],
                "destination": traffic["destination"],
                "communication_size_bits": traffic["communication_size_bits"],
                "inject_time_ns": inject_time_ns,
                "completion_time_ns": float(completed.completion_time_ns),
                "group": traffic["group"],
                "dependency_group": dependency_group,
                **{
                    key: traffic[key]
                    for key in ("logical_shard_index", "offload_stage")
                    if key in traffic
                },
                "path": traffic.get("path_override"),
            }
        )
    return records


def _final_completion_ns(*, task_records: list[dict[str, Any]], op_class: str) -> float:
    """从 task_records 里取最终完成时刻。

    这是 `run_mcomm_simulation(...)` 计算 duration 的最后一步。
    """
    if not task_records:
        raise RuntimeError(f"MComm traffic plan is empty for op_class={op_class!r}")
    return max(record["completion_time_ns"] for record in task_records)


def _build_mcomm_result_details(
    *,
    request: MCommSimulationRequest,
    task_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """整理 MComm 结果里的详细信息。

    这部分会被 `run_mcomm_simulation(...)` 放到统一返回值的 `details` 中。
    """
    return {
        "source_mode": "mcomm_simulation",
        "payload_bits": request.payload_bits,
        "collective_type": _collective_type_for_op_class(request.op_class, request.params),
        "task_count": len(task_records),
        "tasks": task_records,
        "collective_optimization": request.collective_optimization,
        "topology": {
            "source": "custom" if request.topology_graph_path else "default",
            "topology_graph_path": request.topology_graph_path,
            "num_boards": request.topology_config.num_boards,
            "gpus_per_board": request.topology_config.gpus_per_board,
            "include_controller": request.topology_config.include_controller,
            "intra_board_latency_ns": request.topology_config.intra_board_latency_ns,
            "intra_board_bandwidth_bps": request.topology_config.intra_board_bandwidth_bps,
            "inter_board_latency_ns": request.topology_config.inter_board_latency_ns,
            "inter_board_bandwidth_bps": request.topology_config.inter_board_bandwidth_bps,
        },
    }


def _build_traffic_plan(
    *,
    op_class: str,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """把不同通信算子展开成 MComm 的 traffic plan。

    这个函数只在 `build_mcomm_simulation_request(...)` 内部使用，
    由 `workload_adapter.py` 间接触发。
    """
    if op_class == "P2P":
        rank_pairs = runtime_kwargs.get("mcomm_rank_pairs") or params.get("mcomm_rank_pairs")
        if isinstance(rank_pairs, list) and rank_pairs:
            plan: list[dict[str, Any]] = []
            for index, pair in enumerate(rank_pairs):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError("mcomm_rank_pairs entries must be [source_rank, destination_rank].")
                source = _rank_to_compute_device_name(int(pair[0]), topology_config, runtime_kwargs)
                destination = _rank_to_compute_device_name(int(pair[1]), topology_config, runtime_kwargs)
                plan.append(
                    {
                        "phase": "p2p",
                        "step": 0,
                        "source": source,
                        "destination": destination,
                        "communication_size_bits": payload_bits,
                        "inject_time_ns": 0.0,
                        # Every TP lane crossing one PP boundary starts together.
                        "group": "p2p:0",
                        "dependency_group": None,
                    }
                )
            return plan
        source, destination = _pick_endpoints(
            op_class=op_class,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
        )
        return [
            {
                "phase": "p2p",
                "step": 0,
                "source": source,
                "destination": destination,
                "communication_size_bits": payload_bits,
                "inject_time_ns": 0.0,
                "group": "p2p:0",
                "dependency_group": None,
            }
        ]

    if op_class == "Broadcast":
        return _build_normal_broadcast_plan(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            params=params,
        )

    if op_class == "AllGather":
        return _build_normal_allgather_plan(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            params=params,
        )
    if op_class == "Gather":
        return _build_normal_gather_plan(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            params=params,
        )
    if op_class == "Scatter":
        return _build_normal_scatter_plan(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            params=params,
        )
    if op_class == "AllToAll":
        return _build_alltoall_plan(
            phase_name="all_to_all",
            payload_bits=payload_bits,
            participant_gpu_names=_participant_gpu_names(
                participant_count=_collective_participant_count(params),
                topology_config=topology_config,
                runtime_kwargs=runtime_kwargs,
            ),
            dependency_group=None,
        )

    if op_class == "Reduce":
        return _build_normal_reduce_plan(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            params=params,
        )

    if op_class == "ReduceScatter":
        return _build_ring_reducescatter_plan(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            participant_count=_collective_participant_count(params),
        )

    if op_class == "AllReduce":
        return _build_ring_allreduce_for_participants(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            participant_count=_collective_participant_count(params),
        )

    if op_class == "CustomAllReduce":
        rank_groups = runtime_kwargs.get("mcomm_collective_rank_groups") or params.get("mcomm_collective_rank_groups")
        if isinstance(rank_groups, list) and rank_groups:
            return _build_parallel_ring_allreduce_rank_groups(
                payload_bits=payload_bits,
                rank_groups=rank_groups,
                topology_config=topology_config,
                runtime_kwargs=runtime_kwargs,
            )
        return _build_ring_allreduce_plan(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            params=params,
        )

    if op_class == "MoEDispatch":
        return _build_moe_dispatch_plan(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            params=params,
        )

    if op_class == "TrtLLMWideEPMoEDispatch":
        return _build_wideep_moe_dispatch_plan(
            payload_bits=payload_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            params=params,
        )

    raise ValueError(f"Unsupported MComm op_class: {op_class}")


def _build_broadcast_traffic_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
    topology_graph_path: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Use Hypercast only when every participating switch supports it."""
    normal_plan = _build_normal_broadcast_plan(
        payload_bits=payload_bits,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
        params=params,
    )
    common_details = {"required_capability": "hypercast_enabled"}
    if not normal_plan:
        return normal_plan, {
            **common_details,
            "selected": "normal",
            "reason": "broadcast_has_fewer_than_two_participants",
            "switches": [],
        }
    if not topology_graph_path:
        return normal_plan, {
            **common_details,
            "selected": "normal",
            "reason": "custom_topology_required_for_switch_capability_check",
            "switches": [],
        }

    graph = _load_pass_through_validation_graph(topology_graph_path)
    source = str(normal_plan[0]["source"])
    destinations = [str(traffic["destination"]) for traffic in normal_plan]
    multicast_tree = _build_multicast_tree(graph=graph, source=source, destinations=destinations)
    if multicast_tree is None:
        return normal_plan, {
            **common_details,
            "selected": "normal",
            "reason": "broadcast_paths_do_not_form_a_switch_only_multicast_tree",
            "switches": [],
        }

    switch_names = sorted(
        node_name
        for node_name in multicast_tree["nodes"]
        if _node_role(graph, node_name) == "switch"
    )
    if not switch_names:
        return normal_plan, {
            **common_details,
            "selected": "normal",
            "reason": "broadcast_paths_do_not_include_a_switch",
            "switches": [],
        }
    unsupported_switches = [
        switch_name
        for switch_name in switch_names
        if not _as_bool(graph.nodes[switch_name].get("hypercast_enabled"), default=False)
    ]
    if unsupported_switches:
        return normal_plan, {
            **common_details,
            "selected": "normal",
            "reason": "not_all_switches_support_hypercast",
            "switches": switch_names,
            "unsupported_switches": unsupported_switches,
        }

    return _build_hypercast_broadcast_plan(payload_bits=payload_bits, multicast_tree=multicast_tree), {
        **common_details,
        "selected": "hypercast",
        "reason": "all_switches_support_hypercast",
        "switches": switch_names,
    }


def _build_normal_broadcast_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    participant_count = _broadcast_participant_count(params)
    if participant_count <= 1:
        return []
    gpu_names = _participant_gpu_names(
        participant_count=participant_count,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
    )
    return [
        {
            "phase": "broadcast",
            "step": 0,
            "source": gpu_names[0],
            "destination": destination,
            "communication_size_bits": payload_bits,
            "inject_time_ns": 0.0,
            "group": "broadcast:0",
            "dependency_group": None,
        }
        for destination in gpu_names[1:]
    ]


def _build_normal_gather_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """Gather one equal-size contribution from every non-root GPU to rank 0."""
    participants = _participant_gpu_names(
        participant_count=_collective_participant_count(params),
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
    )
    if len(participants) <= 1:
        return []
    root = participants[0]
    return [
        {
            "phase": "gather",
            "step": 0,
            "source": source,
            "destination": root,
            "communication_size_bits": payload_bits,
            "inject_time_ns": 0.0,
            "group": "gather:0",
            "dependency_group": None,
        }
        for source in participants[1:]
    ]


def _build_normal_scatter_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """Scatter one equal-size shard from rank 0 to every non-root GPU."""
    participants = _participant_gpu_names(
        participant_count=_collective_participant_count(params),
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
    )
    if len(participants) <= 1:
        return []
    root = participants[0]
    return [
        {
            "phase": "scatter",
            "step": 0,
            "source": root,
            "destination": destination,
            "communication_size_bits": payload_bits,
            "inject_time_ns": 0.0,
            "group": "scatter:0",
            "dependency_group": None,
        }
        for destination in participants[1:]
    ]


def _build_allgather_traffic_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
    topology_graph_path: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Use Hypercast for AllGather only when every forwarding switch supports it."""
    normal_plan = _build_normal_allgather_plan(
        payload_bits=payload_bits,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
        params=params,
    )
    common_details = {
        "required_capability": "hypercast_enabled",
        "baseline_algorithm": "ring",
    }
    if not normal_plan:
        return normal_plan, {
            **common_details,
            "selected": "normal",
            "reason": "allgather_has_fewer_than_two_participants",
            "algorithm": "ring",
            "switches": [],
        }
    if not topology_graph_path:
        return normal_plan, {
            **common_details,
            "selected": "normal",
            "reason": "custom_topology_required_for_switch_capability_check",
            "algorithm": "ring",
            "switches": [],
        }

    graph = _load_pass_through_validation_graph(topology_graph_path)
    participant_names = _participant_gpu_names(
        participant_count=_collective_participant_count(params),
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
    )
    multicast_trees: list[dict[str, Any]] = []
    for source in participant_names:
        destinations = [destination for destination in participant_names if destination != source]
        multicast_tree = _build_multicast_tree(graph=graph, source=source, destinations=destinations)
        if multicast_tree is None:
            return normal_plan, {
                **common_details,
                "selected": "normal",
                "reason": "allgather_paths_do_not_form_switch_only_multicast_trees",
                "algorithm": "ring",
                "switches": [],
            }
        multicast_trees.append(multicast_tree)

    switch_names = sorted({
        node_name
        for multicast_tree in multicast_trees
        for node_name in multicast_tree["nodes"]
        if _node_role(graph, node_name) == "switch"
    })
    if not switch_names:
        return normal_plan, {
            **common_details,
            "selected": "normal",
            "reason": "allgather_paths_do_not_include_a_switch",
            "algorithm": "ring",
            "switches": [],
        }
    unsupported_switches = [
        switch_name
        for switch_name in switch_names
        if not _as_bool(graph.nodes[switch_name].get("hypercast_enabled"), default=False)
    ]
    if unsupported_switches:
        return normal_plan, {
            **common_details,
            "selected": "normal",
            "reason": "not_all_switches_support_hypercast",
            "algorithm": "ring",
            "switches": switch_names,
            "unsupported_switches": unsupported_switches,
        }

    return _build_hypercast_allgather_plan(
        payload_bits=payload_bits,
        multicast_trees=multicast_trees,
    ), {
        **common_details,
        "selected": "hypercast",
        "reason": "all_switches_support_hypercast",
        "algorithm": "hypercast_tree",
        "switches": switch_names,
    }


def _build_normal_allgather_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    # The baseline AllGather is a staged ring. Each rank forwards one local
    # shard to its ring neighbor per step, so the plan models the same
    # N-1-step dependency structure used by common large-message collectives.
    return _build_ring_allgather_plan(
        payload_bits=payload_bits,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
        participant_count=_collective_participant_count(params),
    )


def _build_reduce_traffic_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
    topology_graph_path: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select a switch reduction tree when every reduction-path switch supports INC."""
    normal_plan = _build_normal_reduce_plan(
        payload_bits=payload_bits,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
        params=params,
    )
    common_details = {
        "required_capability": "in_network_compute_enabled",
        "root_rank": max(_as_int(runtime_kwargs.get("mcomm_source_rank"), default=0), 0),
        "model_assumption": "switches reduce equal-size inputs before forwarding the result to root",
    }
    if not normal_plan:
        return normal_plan, {**common_details, "selected": "normal", "reason": "reduce_has_fewer_than_two_participants", "switches": []}
    if not topology_graph_path:
        return normal_plan, {**common_details, "selected": "normal", "reason": "custom_topology_required_for_switch_capability_check", "switches": []}

    graph = _load_pass_through_validation_graph(topology_graph_path)
    participants = _participant_gpu_names(
        participant_count=_collective_participant_count(params),
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
    )
    reduction_tree = _build_multicast_tree(
        graph=graph,
        source=participants[0],
        destinations=participants[1:],
    )
    if reduction_tree is None:
        return normal_plan, {**common_details, "selected": "normal", "reason": "reduce_paths_do_not_form_switch_only_reduction_tree", "switches": []}

    switch_names = sorted(
        node_name for node_name in reduction_tree["nodes"] if _node_role(graph, node_name) == "switch"
    )
    if not switch_names:
        return normal_plan, {**common_details, "selected": "normal", "reason": "reduce_paths_do_not_include_a_switch", "switches": []}
    unsupported_switches = [
        switch_name for switch_name in switch_names
        if not _as_bool(graph.nodes[switch_name].get("in_network_compute_enabled"), default=False)
    ]
    if unsupported_switches:
        return normal_plan, {
            **common_details,
            "selected": "normal",
            "reason": "not_all_switches_support_in_network_compute",
            "switches": switch_names,
            "unsupported_switches": unsupported_switches,
        }
    return _build_inc_reduce_plan(payload_bits=payload_bits, reduction_tree=reduction_tree), {
        **common_details,
        "selected": "in_network_compute",
        "reason": "all_switches_support_in_network_compute",
        "switches": switch_names,
    }


def _build_normal_reduce_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    participant_count = _collective_participant_count(params)
    if participant_count <= 1:
        return []
    participants = _participant_gpu_names(
        participant_count=participant_count,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
    )
    root = participants[0]
    return [
        {
            "phase": "reduce",
            "step": 0,
            "source": source,
            "destination": root,
            "communication_size_bits": payload_bits,
            "inject_time_ns": 0.0,
            "group": "reduce:0",
            "dependency_group": None,
        }
        for source in participants[1:]
    ]


def _build_reducescatter_traffic_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
    topology_graph_path: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select switch reduction only when every reduction-path switch supports INC."""
    participant_count = _collective_participant_count(params)
    normal_plan = _build_ring_reducescatter_plan(
        payload_bits=payload_bits,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
        participant_count=participant_count,
    )
    common_details = {
        "required_capability": "in_network_compute_enabled",
        "model_assumption": "switches reduce equal-size shards before forwarding them upstream",
    }
    if not normal_plan:
        return normal_plan, {**common_details, "selected": "normal", "reason": "reducescatter_has_fewer_than_two_participants", "switches": []}
    if not topology_graph_path:
        return normal_plan, {**common_details, "selected": "normal", "reason": "custom_topology_required_for_switch_capability_check", "switches": []}

    graph = _load_pass_through_validation_graph(topology_graph_path)
    participants = _participant_gpu_names(
        participant_count=participant_count,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
    )
    reduction_trees: list[dict[str, Any]] = []
    for destination in participants:
        tree = _build_multicast_tree(
            graph=graph,
            source=destination,
            destinations=[source for source in participants if source != destination],
        )
        if tree is None:
            return normal_plan, {**common_details, "selected": "normal", "reason": "reducescatter_paths_do_not_form_switch_only_reduction_trees", "switches": []}
        reduction_trees.append(tree)

    switch_names = sorted({
        node_name
        for tree in reduction_trees
        for node_name in tree["nodes"]
        if _node_role(graph, node_name) == "switch"
    })
    if not switch_names:
        return normal_plan, {**common_details, "selected": "normal", "reason": "reducescatter_paths_do_not_include_a_switch", "switches": []}
    unsupported_switches = [
        switch_name for switch_name in switch_names
        if not _as_bool(graph.nodes[switch_name].get("in_network_compute_enabled"), default=False)
    ]
    if unsupported_switches:
        return normal_plan, {
            **common_details,
            "selected": "normal",
            "reason": "not_all_switches_support_in_network_compute",
            "switches": switch_names,
            "unsupported_switches": unsupported_switches,
        }
    return _build_inc_reducescatter_plan(
        payload_bits=payload_bits,
        participant_count=participant_count,
        reduction_trees=reduction_trees,
    ), {**common_details, "selected": "in_network_compute", "reason": "all_switches_support_in_network_compute", "switches": switch_names}


def _build_allreduce_traffic_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
    topology_graph_path: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Model AllReduce as independently selectable reduce-scatter and all-gather stages."""
    participant_count = _collective_participant_count(params)
    reduce_scatter_plan, reduce_scatter_details = _build_reducescatter_traffic_plan(
        payload_bits=payload_bits,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
        params=params,
        topology_graph_path=topology_graph_path,
    )
    reduce_scatter_plan = _rebase_plan_groups(reduce_scatter_plan, prefix="all_reduce:")
    reduced_shard_bits = max(payload_bits / max(participant_count, 1), 1.0)
    all_gather_plan, all_gather_details = _build_allgather_traffic_plan(
        payload_bits=reduced_shard_bits,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
        params=params,
        topology_graph_path=topology_graph_path,
    )
    if all_gather_details["selected"] == "normal":
        all_gather_plan = _build_ring_allgather_plan(
            payload_bits=reduced_shard_bits,
            topology_config=topology_config,
            runtime_kwargs=runtime_kwargs,
            participant_count=participant_count,
        )
        all_gather_details = {**all_gather_details, "algorithm": "ring"}
    else:
        all_gather_details = {**all_gather_details, "algorithm": "hypercast_tree"}
    reduce_scatter_details = {
        **reduce_scatter_details,
        "algorithm": "inc_reduction_tree" if reduce_scatter_details["selected"] == "in_network_compute" else "ring",
    }
    preceding_group = reduce_scatter_plan[-1]["group"] if reduce_scatter_plan else None
    all_gather_plan = _rebase_plan_groups(
        all_gather_plan,
        prefix="all_reduce:",
        initial_dependency_group=preceding_group,
    )
    selected_stages = [
        details["selected"]
        for details in (reduce_scatter_details, all_gather_details)
        if details["selected"] != "normal"
    ]
    return reduce_scatter_plan + all_gather_plan, {
        "selected": "+".join(selected_stages) if selected_stages else "normal",
        "algorithm": f"{reduce_scatter_details['algorithm']}+{all_gather_details['algorithm']}",
        "reduce_scatter": reduce_scatter_details,
        "all_gather": all_gather_details,
    }


def _build_ring_reducescatter_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    participant_count: int,
) -> list[dict[str, Any]]:
    if participant_count <= 1:
        return []
    gpu_names = _participant_gpu_names(
        participant_count=participant_count,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
    )
    chunk_bits = max(payload_bits / participant_count, 1.0)
    plan: list[dict[str, Any]] = []
    previous_group: str | None = None
    for step in range(participant_count - 1):
        group = f"reduce_scatter:{step}"
        for index, source in enumerate(gpu_names):
            plan.append({
                "phase": "reduce_scatter",
                "step": step,
                "source": source,
                "destination": gpu_names[(index + 1) % participant_count],
                "communication_size_bits": chunk_bits,
                "inject_time_ns": 0.0,
                "group": group,
                "dependency_group": previous_group,
                "logical_shard_index": (index - step) % participant_count,
            })
        previous_group = group
    return plan


def _build_ring_allgather_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    participant_count: int,
) -> list[dict[str, Any]]:
    """Build a staged ring AllGather with one shard sent per step.

    Each rank contributes ``payload_bits / N`` and forwards that shard for
    ``N - 1`` steps.  Sending the full payload on every step would model
    ``N`` times too much traffic and is not the standard Ring AllGather
    algorithm.
    """
    if participant_count <= 1:
        return []
    gpu_names = _participant_gpu_names(
        participant_count=participant_count,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
    )
    # Each rank contributes one N-way shard; every ring step forwards that
    # shard rather than the complete rank payload.
    shard_bits = max(payload_bits / max(participant_count, 1), 1.0)
    plan: list[dict[str, Any]] = []
    previous_group: str | None = None
    for step in range(participant_count - 1):
        group = f"all_gather:{step}"
        for index, source in enumerate(gpu_names):
            plan.append({
                "phase": "all_gather",
                "step": step,
                "source": source,
                "destination": gpu_names[(index + 1) % participant_count],
                "communication_size_bits": shard_bits,
                "inject_time_ns": 0.0,
                "group": group,
                "dependency_group": previous_group,
                "logical_shard_index": (index - step) % participant_count,
            })
        previous_group = group
    return plan


def _build_inc_reduce_plan(
    *,
    payload_bits: float,
    reduction_tree: dict[str, Any],
) -> list[dict[str, Any]]:
    """Reverse a root-to-leaf tree so INC aggregates inputs toward the root."""
    plan: list[dict[str, Any]] = []
    previous_group: str | None = None
    depths = sorted(reduction_tree["edges_by_depth"], reverse=True)
    for depth in depths:
        group = f"reduce_in_network_compute:{depth}"
        for parent, child in sorted(reduction_tree["edges_by_depth"][depth]):
            plan.append(
                {
                    "phase": "reduce_in_network_compute",
                    "step": len(depths) - depth,
                    "source": child,
                    "destination": parent,
                    "communication_size_bits": payload_bits,
                    "inject_time_ns": 0.0,
                    "group": group,
                    "dependency_group": previous_group,
                    "offload_stage": "in_network_compute",
                }
            )
        previous_group = group
    return plan


def _build_inc_reducescatter_plan(
    *,
    payload_bits: float,
    participant_count: int,
    reduction_trees: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reverse the per-output trees so switches aggregate shards toward each destination GPU."""
    plan: list[dict[str, Any]] = []
    previous_group: str | None = None
    depths = sorted({depth for tree in reduction_trees for depth in tree["edges_by_depth"]}, reverse=True)
    chunk_bits = max(payload_bits / max(participant_count, 1), 1.0)
    for depth in depths:
        group = f"reduce_scatter_in_network_compute:{depth}"
        for shard_index, tree in enumerate(reduction_trees):
            for parent, child in sorted(tree["edges_by_depth"].get(depth, [])):
                plan.append({
                    "phase": "reduce_scatter_in_network_compute",
                    "step": len(depths) - depth,
                    "source": child,
                    "destination": parent,
                    "communication_size_bits": chunk_bits,
                    "inject_time_ns": 0.0,
                    "group": group,
                    "dependency_group": previous_group,
                    "logical_shard_index": shard_index,
                    "offload_stage": "in_network_compute",
                })
        previous_group = group
    return plan


def _rebase_plan_groups(
    plan: list[dict[str, Any]],
    *,
    prefix: str,
    initial_dependency_group: str | None = None,
) -> list[dict[str, Any]]:
    """Namespace staged subplans and connect their first group to a predecessor."""
    groups = list(dict.fromkeys(str(item["group"]) for item in plan))
    group_mapping = {group: f"{prefix}{group}" for group in groups}
    rebased: list[dict[str, Any]] = []
    for item in plan:
        copy = dict(item)
        dependency = item.get("dependency_group")
        copy["group"] = group_mapping[str(item["group"])]
        copy["dependency_group"] = (
            group_mapping[str(dependency)] if dependency else initial_dependency_group
        )
        rebased.append(copy)
    return rebased


def _build_multicast_tree(
    *,
    graph: nx.Graph,
    source: str,
    destinations: list[str],
) -> dict[str, Any] | None:
    """Union source-to-destination paths into a switch-only forwarding tree."""
    parent_by_node: dict[str, str] = {}
    depth_by_node: dict[str, int] = {source: 0}
    tree_nodes = {source}
    weight = routing_weight(graph)
    for destination in destinations:
        try:
            path = nx.shortest_path(graph, source=source, target=destination, weight=weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        if any(_node_role(graph, node_name) != "switch" for node_name in path[1:-1]):
            return None
        for depth, node_name in enumerate(path):
            tree_nodes.add(node_name)
            depth_by_node[node_name] = min(depth_by_node.get(node_name, depth), depth)
            if depth == 0:
                continue
            parent = path[depth - 1]
            existing_parent = parent_by_node.get(node_name)
            if existing_parent is not None and existing_parent != parent:
                return None
            parent_by_node[node_name] = parent

    edges_by_depth: dict[int, list[tuple[str, str]]] = {}
    for child, parent in parent_by_node.items():
        edges_by_depth.setdefault(depth_by_node[child], []).append((parent, child))
    return {"nodes": tree_nodes, "edges_by_depth": edges_by_depth}


def _build_hypercast_broadcast_plan(
    *,
    payload_bits: float,
    multicast_tree: dict[str, Any],
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    previous_group: str | None = None
    for depth in sorted(multicast_tree["edges_by_depth"]):
        group = f"broadcast_hypercast:{depth}"
        for source, destination in sorted(multicast_tree["edges_by_depth"][depth]):
            plan.append(
                {
                    "phase": "broadcast_hypercast",
                    "step": depth - 1,
                    "source": source,
                    "destination": destination,
                    "communication_size_bits": payload_bits,
                    "inject_time_ns": 0.0,
                    "group": group,
                    "dependency_group": previous_group,
                }
            )
        previous_group = group
    return plan


def _build_hypercast_allgather_plan(
    *,
    payload_bits: float,
    multicast_trees: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Expand every rank's AllGather shard into its own Hypercast forwarding tree."""
    # ``payload_bits`` is the per-rank collective payload: each rank
    # contributes one N-way shard to AllGather.
    shard_bits = max(payload_bits / max(len(multicast_trees), 1), 1.0)
    plan: list[dict[str, Any]] = []
    previous_group: str | None = None
    depths = sorted({
        depth
        for multicast_tree in multicast_trees
        for depth in multicast_tree["edges_by_depth"]
    })
    for depth in depths:
        group = f"all_gather_hypercast:{depth}"
        for shard_index, multicast_tree in enumerate(multicast_trees):
            for source, destination in sorted(multicast_tree["edges_by_depth"].get(depth, [])):
                plan.append(
                    {
                        "phase": "all_gather_hypercast",
                        "step": depth - 1,
                        "source": source,
                        "destination": destination,
                        "communication_size_bits": shard_bits,
                        "inject_time_ns": 0.0,
                        "group": group,
                        "dependency_group": previous_group,
                        "logical_shard_index": shard_index,
                        "offload_stage": "hypercast",
                    }
                )
        previous_group = group
    return plan


def _node_role(graph: nx.Graph, node_name: str) -> str:
    return str(graph.nodes[node_name].get("role", "")).strip().lower()


def _build_ring_allreduce_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """构造 ring all-reduce 的通信流计划。

    这里的层级关系是：
    - 一个 `CustomAllReduce` 算子
    - 会被拆成多个 phase / step
    - 每个 step 对应一个 group
    - 一个 group 里的多条 traffic 会在同一时刻并发注入

    所以 `CustomAllReduce` 本身不是一个 group，而是会展开出一串 group。
    这些 group 之间通过 `dependency_group` 串起来，保证上一组完成后再进下一组。
    """
    participant_count = max(_as_int(params.get("tp_size"), default=1), 1)
    if participant_count <= 1:
        participant_count = 2

    gpu_names = _participant_gpu_names(
        participant_count=participant_count,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
    )
    chunk_bits = max(payload_bits / participant_count, 1.0)

    plan: list[dict[str, Any]] = []
    previous_group: str | None = None

    for phase_name in ("reduce_scatter", "all_gather"):
        for step in range(participant_count - 1):
            current_group = f"{phase_name}:{step}"
            for rank_index, source in enumerate(gpu_names):
                destination = gpu_names[(rank_index + 1) % participant_count]
                plan.append(
                    {
                        "phase": phase_name,
                        "step": step,
                        "source": source,
                        "destination": destination,
                        "communication_size_bits": chunk_bits,
                        "inject_time_ns": 0.0,
                        "group": current_group,
                        "dependency_group": previous_group,
                    }
                )
            previous_group = current_group
    return plan


def _build_ring_allreduce_for_participants(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    participant_count: int,
) -> list[dict[str, Any]]:
    if participant_count <= 1:
        return []
    gpu_names = _participant_gpu_names(
        participant_count=participant_count,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
    )
    chunk_bits = max(payload_bits / participant_count, 1.0)
    plan: list[dict[str, Any]] = []
    previous_group: str | None = None
    for phase_name in ("reduce_scatter", "all_gather"):
        for step in range(participant_count - 1):
            group = f"{phase_name}:{step}"
            for index, source in enumerate(gpu_names):
                plan.append({
                    "phase": phase_name,
                    "step": step,
                    "source": source,
                    "destination": gpu_names[(index + 1) % participant_count],
                    "communication_size_bits": chunk_bits,
                    "inject_time_ns": 0.0,
                    "group": group,
                    "dependency_group": previous_group,
                })
            previous_group = group
    return plan


def _build_parallel_ring_allreduce_rank_groups(
    *,
    payload_bits: float,
    rank_groups: list[Any],
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run independent explicit rank groups in lockstep ring phases.

    A DP group contains same TP-shard ranks from distinct replicas. Each ring
    is independent logically, but all groups contend on the same topology, so
    matching steps must be injected together into MComm.
    """
    gpu_groups: list[list[str]] = []
    participant_count: int | None = None
    for ranks in rank_groups:
        if not isinstance(ranks, (list, tuple)) or len(ranks) < 2:
            raise ValueError("mcomm_collective_rank_groups entries must contain at least two ranks.")
        if participant_count is None:
            participant_count = len(ranks)
        elif len(ranks) != participant_count:
            raise ValueError("All mcomm_collective_rank_groups must have equal sizes.")
        gpu_groups.append([
            _rank_to_compute_device_name(max(_as_int(rank, default=0), 0), topology_config, runtime_kwargs)
            for rank in ranks
        ])

    assert participant_count is not None
    chunk_bits = max(payload_bits / participant_count, 1.0)
    plan: list[dict[str, Any]] = []
    previous_group: str | None = None
    for phase_name in ("reduce_scatter", "all_gather"):
        for step in range(participant_count - 1):
            group = f"explicit_rank_groups:{phase_name}:{step}"
            for gpu_names in gpu_groups:
                for index, source in enumerate(gpu_names):
                    plan.append({
                        "phase": phase_name,
                        "step": step,
                        "source": source,
                        "destination": gpu_names[(index + 1) % participant_count],
                        "communication_size_bits": chunk_bits,
                        "inject_time_ns": 0.0,
                        "group": group,
                        "dependency_group": previous_group,
                    })
            previous_group = group
    return plan


def _build_moe_dispatch_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """构造 MoE dispatch 相关的通信流计划。

    被 `_build_traffic_plan(...)` 调用。
    """
    if _is_expert_parallel_alltoall(params):
        fractions = _direct_ep_fractions(params)
        owners = _ep_owner_counts(params, runtime_kwargs)
        rank_groups = runtime_kwargs.get("mcomm_collective_rank_groups") or params.get("mcomm_collective_rank_groups")
        if isinstance(rank_groups, list) and rank_groups:
            return _build_parallel_alltoall_rank_groups(
                phase_name=(
                    "moe_ep_dispatch"
                    if _as_bool(params.get("pre_dispatch"), default=False)
                    else "moe_ep_combine"
                ),
                payload_bits=payload_bits,
                target_fractions=fractions,
                owner_counts=owners,
                rank_groups=rank_groups,
                topology_config=topology_config,
                runtime_kwargs=runtime_kwargs,
            )
        participant_count = max(_resolve_moe_num_gpus(params), 1)
        return _build_alltoall_plan(
            phase_name=(
                "moe_ep_dispatch"
                if _as_bool(params.get("pre_dispatch"), default=False)
                else "moe_ep_combine"
            ),
            payload_bits=payload_bits,
            target_fractions=fractions,
            owner_counts=owners,
            participant_gpu_names=_participant_gpu_names(
                participant_count=participant_count,
                topology_config=topology_config,
                runtime_kwargs=runtime_kwargs,
            ),
            dependency_group=None,
        )

    if not _moe_reduce_results_enabled(params):
        return []

    attention_dp_size = max(_as_int(params.get("attention_dp_size"), default=1), 1)
    attention_tp_size = max(_resolve_attention_tp_size(params), 1)
    num_gpus = max(_resolve_moe_num_gpus(params), 1)
    gpu_names = _participant_gpu_names(
        participant_count=num_gpus,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
    )

    if attention_tp_size > 1:
        return _build_ring_collective_plan(
            phase_name="moe_allreduce",
            payload_bits=payload_bits,
            participant_gpu_names=gpu_names,
            group_prefix="moe_allreduce",
        )

    if attention_dp_size > 1:
        collective_phase = "moe_all_gather" if _as_bool(params.get("pre_dispatch"), default=False) else "moe_reduce_scatter"
        if _as_int(params.get("moe_ep_size"), default=1) == 1:
            # TP1/ADP layout has an equal-size buffer per peer. Preserve
            # gather/scatter semantics while scheduling direct transfers.
            return _build_alltoall_plan(
                phase_name=collective_phase, payload_bits=payload_bits,
                participant_gpu_names=gpu_names, dependency_group=None,
            )
        return _build_ring_collective_plan(
            phase_name=collective_phase,
            payload_bits=payload_bits,
            participant_gpu_names=gpu_names,
            group_prefix=collective_phase,
        )

    return []


def _build_wideep_moe_dispatch_plan(
    *,
    payload_bits: float,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """构造 DeepSeek WideEP MoE 的通信流计划。

    被 `_build_traffic_plan(...)` 调用。
    """
    participant_count = max(_resolve_moe_num_gpus(params), 1)
    if participant_count <= 1:
        return []

    gpu_names = _participant_gpu_names(
        participant_count=participant_count,
        topology_config=topology_config,
        runtime_kwargs=runtime_kwargs,
    )
    pre_dispatch = _as_bool(params.get("pre_dispatch"), default=False)

    if pre_dispatch:
        prepare_bits = max(_wideep_prepare_payload_bits(params), 1.0)
        dispatch_bits = max(payload_bits, 1.0)
        prepare_plan = _build_alltoall_plan(
            phase_name="alltoall_prepare",
            payload_bits=prepare_bits,
            participant_gpu_names=gpu_names,
            dependency_group=None,
        )
        dispatch_plan = _build_alltoall_plan(
            phase_name="alltoall_dispatch",
            payload_bits=dispatch_bits,
            participant_gpu_names=gpu_names,
            dependency_group="alltoall_prepare:0",
        )
        return prepare_plan + dispatch_plan

    combine_phase = "alltoall_combine_low_precision" if _as_bool(
        params.get("use_low_precision_combine"),
        default=False,
    ) else "alltoall_combine"
    return _build_alltoall_plan(
        phase_name=combine_phase,
        payload_bits=max(payload_bits, 1.0),
        participant_gpu_names=gpu_names,
        dependency_group=None,
    )


def _build_ring_collective_plan(
    *,
    phase_name: str,
    payload_bits: float,
    participant_gpu_names: list[str],
    group_prefix: str,
) -> list[dict[str, Any]]:
    """构造通用 ring collective 计划。

    被 `_build_moe_dispatch_plan(...)` 调用。
    """
    participant_count = len(participant_gpu_names)
    if participant_count <= 1:
        return []

    chunk_bits = max(payload_bits / participant_count, 1.0)
    plan: list[dict[str, Any]] = []
    previous_group: str | None = None
    for step in range(participant_count - 1):
        current_group = f"{group_prefix}:{step}"
        for rank_index, source in enumerate(participant_gpu_names):
            destination = participant_gpu_names[(rank_index + 1) % participant_count]
            plan.append(
                {
                    "phase": phase_name,
                    "step": step,
                    "source": source,
                    "destination": destination,
                    "communication_size_bits": chunk_bits,
                    "inject_time_ns": 0.0,
                    "group": current_group,
                    "dependency_group": previous_group,
                }
            )
        previous_group = current_group
    return plan


def _peer_bits(payload_bits, size, fractions, phase, owner_counts):
    # The buffer is averaged across owners and includes the local share.
    # Dispatch weights rows by tokens and columns by expert hit probability.
    # Combine transposes both dimensions, including ranks with zero requests.
    if (fractions and len(fractions) != size) or (owner_counts and len(owner_counts) != size):
        raise ValueError("Token and expert placement must match the EP group size")
    if fractions and fractions[0] != fractions[-1]:
        unit = payload_bits / math.fsum(fractions)
        bits = tuple(unit * f for f in fractions)
    else:
        bits = (max(payload_bits / size, 1.0),) * size
    if owner_counts:
        total = sum(owner_counts)
        weights = tuple(n * size / total for n in owner_counts)
    else:
        weights = (1.0,) * size
    if phase == "moe_ep_combine":
        return lambda i, j: bits[i] * weights[j]
    return lambda i, j: bits[j] * weights[i]


def _build_alltoall_plan(
    *,
    phase_name: str,
    payload_bits: float,
    target_fractions: tuple[float, ...] = (),
    owner_counts=(),
    participant_gpu_names: list[str],
    dependency_group: str | None,
) -> list[dict[str, Any]]:
    """构造 all-to-all 计划。"""
    participant_count = len(participant_gpu_names)
    if participant_count <= 1:
        return []

    # NCCL's per-rank AllToAll buffer is split into N destinations.  The
    # self-destination shard stays local, so only N-1 shards traverse the
    # network; dividing by N-1 would overstate wire traffic by N/(N-1).
    per_pair_bits = _peer_bits(payload_bits, participant_count, target_fractions, phase_name, owner_counts)
    plan: list[dict[str, Any]] = []
    group_name = f"{phase_name}:0"
    for i, source in enumerate(participant_gpu_names):
        for j, destination in enumerate(participant_gpu_names):
            bits = per_pair_bits(i, j)
            if source == destination or bits <= 0:
                continue
            plan.append(
                {
                    "phase": phase_name,
                    "step": 0,
                    "source": source,
                    "destination": destination,
                    "communication_size_bits": bits,
                    "inject_time_ns": 0.0,
                    "group": group_name,
                    "dependency_group": dependency_group,
                }
            )
    return plan


def _build_parallel_alltoall_rank_groups(
    *,
    phase_name: str,
    payload_bits: float,
    target_fractions: tuple[float, ...] = (),
    owner_counts=(),
    rank_groups: list[Any],
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run independent EP AllToAll groups concurrently on a shared topology."""
    gpu_groups: list[list[str]] = []
    participant_count: int | None = None
    for ranks in rank_groups:
        if not isinstance(ranks, (list, tuple)) or len(ranks) < 2:
            raise ValueError("EP AllToAll rank groups must contain at least two ranks.")
        if participant_count is None:
            participant_count = len(ranks)
        elif len(ranks) != participant_count:
            raise ValueError("All EP AllToAll rank groups must have equal sizes.")
        gpu_groups.append([
            _rank_to_compute_device_name(max(_as_int(rank, default=0), 0), topology_config, runtime_kwargs)
            for rank in ranks
        ])
    assert participant_count is not None
    per_peer_bits = _peer_bits(payload_bits, participant_count, target_fractions, phase_name, owner_counts)
    group_name = f"explicit_ep_rank_groups:{phase_name}:0"
    return [
        {
            "phase": phase_name,
            "step": 0,
            "source": source,
            "destination": destination,
            "communication_size_bits": per_peer_bits(i, j),
            "inject_time_ns": 0.0,
            "group": group_name,
            "dependency_group": None,
        }
        for gpu_names in gpu_groups
        for i, source in enumerate(gpu_names)
        for j, destination in enumerate(gpu_names)
        if source != destination and per_peer_bits(i, j) > 0
    ]


def _payload_bits(
    *,
    op_class: str,
    params: dict[str, Any],
    runtime_kwargs: dict[str, Any] | None = None,
) -> float:
    """根据通信算子参数估算 payload bits。

    `x` 是当前执行的 token/行数：prefill 为 `batch_size * isl`，
    decode 为 `batch_size * beam_width`。没有提供时保留旧的单 token 行为。
    """
    runtime_kwargs = runtime_kwargs or {}
    explicit_payload_bytes = _as_float(params.get("payload_bytes"), default=-1.0)
    scale_factor = max(_as_float(params.get("scale_factor"), default=1.0), 0.0)
    scale_factor *= max(_as_float(runtime_kwargs.get("mcomm_payload_scale"), default=1.0), 0.0)
    if explicit_payload_bytes >= 0.0:
        return explicit_payload_bytes * 8.0 * scale_factor
    runtime_x = max(_as_float(runtime_kwargs.get("x"), default=1.0), 1.0)
    h = max(_as_float(params.get("h"), default=0.0), 0.0)
    bytes_per_element = max(_as_float(params.get("bytes_per_element"), default=2.0), 1.0)
    # AIC leaves structurally present communication ops in the graph when
    # their parallel dimension is one.  An explicit zero scale is a no-op,
    # not a one-element transfer that should pay topology latency.
    if "scale_factor" in params and scale_factor == 0.0:
        return 0.0

    if op_class == "CustomAllReduce":
        participants = max(_as_int(params.get("tp_size"), default=1), 1)
        if participants <= 1:
            participants = 2
        # AIConfigurator defines CustomAllReduce's payload as x * hidden;
        # scale_factor is the number of repeated collectives (for example,
        # two residual all-reduces per transformer layer).  Omitting x makes
        # prefill communication appear as if it processed a single token.
        effective_elements = runtime_x * h * scale_factor
        return max(effective_elements * bytes_per_element * 8.0, 1.0)

    if op_class in {"Broadcast", "AllGather", "Gather", "Scatter", "AllToAll", "Reduce", "ReduceScatter", "AllReduce"}:
        effective_elements = runtime_x * h * max(scale_factor, 1.0)
        return max(effective_elements * bytes_per_element * 8.0, 1.0)

    if op_class == "P2P":
        effective_elements = runtime_x * h * max(scale_factor, 1.0)
        return max(effective_elements * bytes_per_element * 8.0, 1.0)

    if op_class == "MoEDispatch":
        hidden_size = max(_as_float(params.get("hidden_size"), default=0.0), 0.0)
        if _is_expert_parallel_alltoall(params):
            # With attention DP, each EP rank routes only its local token
            # shard.  ``runtime_x`` is the global decode batch supplied by
            # the serving scheduler, so using it directly overstates every
            # rank's AllToAll payload by the DP fanout.
            attention_dp_size = max(_as_int(params.get("attention_dp_size"), default=1), 1)
            owners = _ep_owner_counts(params, runtime_kwargs)
            if owners:
                runtime_x = sum(owners) / len(owners)
            elif attention_dp_size > 1:
                runtime_x = max(math.ceil(runtime_x / attention_dp_size), 1)
            num_tokens = runtime_x * max(_as_float(params.get("scale_num_tokens"), default=1.0), 1.0)
            num_tokens *= max(scale_factor, 1.0)
            # Include self here. AllToAll divides by EP and omits self once.
            topk = max(_as_int(params.get("topk"), default=1), 1)
            fractions = _direct_ep_fractions(params)
            copies = len(fractions) * _mean_target_fraction(fractions) if fractions else topk
            effective_elements = num_tokens * hidden_size * copies
            return max(effective_elements * _moe_bytes_per_element(params) * 8.0, 1.0)
        num_tokens = runtime_x * max(_as_float(params.get("scale_num_tokens"), default=1.0), 1.0)
        num_tokens *= max(scale_factor, 1.0)
        attention_dp_size = max(_as_float(params.get("attention_dp_size"), default=1.0), 1.0)
        effective_elements = num_tokens * hidden_size
        if _resolve_attention_tp_size(params) <= 1 and attention_dp_size > 1:
            # Replay supplies the group total; live may supply a local x.
            # Peer partitioning divides this full buffer by DP exactly once.
            if "global_token_count" in runtime_kwargs:
                effective_elements = (float(runtime_kwargs["global_token_count"]) * hidden_size
                                      * max(_as_float(params.get("scale_num_tokens"), default=1.0), 1.0)
                                      * max(scale_factor, 1.0))
            else:
                effective_elements *= attention_dp_size
        return max(effective_elements * _moe_bytes_per_element(params) * 8.0, 1.0)

    if op_class == "TrtLLMWideEPMoEDispatch":
        num_tokens = runtime_x * max(_as_float(params.get("scale_num_tokens"), default=1.0), 1.0)
        num_tokens *= max(scale_factor, 1.0)
        hidden_size = max(_as_float(params.get("hidden_size"), default=0.0), 0.0)
        topk = max(_as_float(params.get("topk"), default=1.0), 1.0)
        num_experts = max(_as_float(params.get("num_experts"), default=1.0), 1.0)
        remote_ranks = max(min(topk, num_experts, max(_as_float(params.get("moe_ep_size"), default=1.0) - 1.0, 1.0)), 1.0)
        pre_dispatch = _as_bool(params.get("pre_dispatch"), default=False)
        if pre_dispatch:
            bytes_per_element = _moe_bytes_per_element(params)
        else:
            bytes_per_element = 0.5 if _as_bool(params.get("use_low_precision_combine"), default=False) else 2.0
        effective_elements = num_tokens * hidden_size * remote_ranks
        return max(effective_elements * bytes_per_element * 8.0, 1.0)

    raise ValueError(f"Unsupported MComm op_class: {op_class}")


def _build_topology_config(
    *,
    op_class: str,
    params: dict[str, Any],
    runtime_kwargs: dict[str, Any],
) -> AIServerTopologyConfig:
    """把算子参数和 runtime 配置转换成 MComm 的 topology 配置。

    被 `build_mcomm_simulation_request(...)` 调用。
    """
    system_name = _resolve_system_name(runtime_kwargs)

    if op_class == "CustomAllReduce":
        participants = max(_as_int(params.get("tp_size"), default=1), 1)
        if participants <= 1:
            participants = 2
    elif op_class in {"Broadcast", "AllGather", "Gather", "Scatter", "AllToAll", "Reduce", "ReduceScatter", "AllReduce"}:
        participants = _collective_participant_count(params)
    elif op_class == "P2P":
        participants = max(_as_int(params.get("pp_size"), default=1), 1)
        if participants <= 1:
            participants = 2
    elif op_class in {"MoEDispatch", "TrtLLMWideEPMoEDispatch"}:
        participants = max(_resolve_moe_num_gpus(params), 1)
    else:
        raise ValueError(f"Unsupported MComm op_class: {op_class}")

    topology_defaults = _resolve_topology_defaults(system_name=system_name)

    gpus_per_board = max(
        _coalesce_int(
            runtime_kwargs.get("mcomm_gpus_per_board"),
            topology_defaults["gpus_per_board"],
        ),
        1,
    )
    num_boards = max(math.ceil(participants / gpus_per_board), 1)

    return AIServerTopologyConfig(
        num_boards=num_boards,
        gpus_per_board=gpus_per_board,
        intra_board_latency_ns=_coalesce_float(
            runtime_kwargs.get("mcomm_intra_board_latency_ns"),
            topology_defaults["intra_board_latency_ns"],
        ),
        intra_board_bandwidth_bps=_coalesce_float(
            runtime_kwargs.get("mcomm_intra_board_bandwidth_bps"),
            topology_defaults["intra_board_bandwidth_bps"],
        ),
        inter_board_latency_ns=_coalesce_float(
            runtime_kwargs.get("mcomm_inter_board_latency_ns"),
            topology_defaults["inter_board_latency_ns"],
        ),
        inter_board_bandwidth_bps=_coalesce_float(
            runtime_kwargs.get("mcomm_inter_board_bandwidth_bps"),
            topology_defaults["inter_board_bandwidth_bps"],
        ),
        include_controller=_coalesce_bool(
            runtime_kwargs.get("mcomm_include_controller"),
            _DEFAULT_INCLUDE_CONTROLLER,
        ),
    )


def _pick_endpoints(
    *,
    op_class: str,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
) -> tuple[str, str]:
    """为 P2P 或单向通信选择源 / 目标节点。

    被 `_build_traffic_plan(...)` 调用。
    """
    source_rank = max(_as_int(runtime_kwargs.get("mcomm_source_rank"), default=0), 0)
    destination_rank = runtime_kwargs.get("mcomm_destination_rank")

    if destination_rank is None:
        if op_class == "P2P":
            destination_rank = 1
        else:
            # Force inter-board traversal when possible so all-reduce traffic
            # uses the actual topology rather than collapsing to same-node math.
            destination_rank = topology_config.gpus_per_board if topology_config.num_boards > 1 else 1

    source = _rank_to_compute_device_name(source_rank, topology_config, runtime_kwargs)
    destination = _rank_to_compute_device_name(
        max(_as_int(destination_rank, default=1), 0),
        topology_config,
        runtime_kwargs,
    )
    if source == destination:
        destination = _rank_to_compute_device_name(source_rank + 1, topology_config, runtime_kwargs)
    return source, destination


def _participant_gpu_names(
    *,
    participant_count: int,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
) -> list[str]:
    """生成参与通信的 GPU 名称列表。

    被 `_build_moe_dispatch_plan(...)` 和 `_build_wideep_moe_dispatch_plan(...)` 调用。
    """
    explicit_ranks = runtime_kwargs.get("mcomm_participant_ranks")
    if isinstance(explicit_ranks, (list, tuple)) and explicit_ranks:
        if len(explicit_ranks) != participant_count:
            raise ValueError(
                f"mcomm_participant_ranks has {len(explicit_ranks)} entries, expected {participant_count}."
            )
        return [
            _rank_to_compute_device_name(max(_as_int(rank, default=0), 0), topology_config, runtime_kwargs)
            for rank in explicit_ranks
        ]
    participant_count = max(participant_count, 1)
    start_rank = max(_as_int(runtime_kwargs.get("mcomm_source_rank"), default=0), 0)
    # A physical Ring must drive the logical collective order.  A plain
    # numeric rank sequence is only valid when it follows the switch cycle;
    # otherwise multi-hop paths can concentrate traffic on one SW-SW link.
    topology_path = _resolve_topology_graph_path(runtime_kwargs)
    if topology_path:
        try:
            topology_payload = json.loads(Path(topology_path).read_text(encoding="utf-8"))
            graph_metadata = topology_payload.get("graph", {})
            if str(graph_metadata.get("inter_switch_topology", "")).lower() == "ring":
                switch_order = graph_metadata.get("switch_ring_order")
                links = topology_payload.get("links", [])
                if not isinstance(switch_order, list) or len(switch_order) < 2:
                    raise ValueError("Ring topology must define graph.switch_ring_order")
                switch_pairs = {
                    frozenset((link.get("source"), link.get("target")))
                    for link in links
                    if isinstance(link, dict)
                    and str(link.get("source", "")).startswith("pcie-sw-")
                    and str(link.get("target", "")).startswith("pcie-sw-")
                }
                for index, switch_name in enumerate(switch_order):
                    next_switch = switch_order[(index + 1) % len(switch_order)]
                    if frozenset((switch_name, next_switch)) not in switch_pairs:
                        raise ValueError(
                            f"Ring switch order contains non-adjacent pair: {switch_name} -> {next_switch}"
                        )
                recommended = graph_metadata.get("recommended_collective_rank_order")
                if not isinstance(recommended, list):
                    raise ValueError(
                        "Ring topology must define graph.recommended_collective_rank_order"
                    )
                ranks = [_as_int(rank, default=-1) for rank in recommended]
                if len(ranks) != len(set(ranks)) or any(rank < 0 for rank in ranks):
                    raise ValueError("Ring recommended collective rank order contains invalid or duplicate ranks")
                rank_to_switch = {
                    node.get("rank"): next(
                        (
                            link.get("target")
                            for link in topology_payload.get("links", [])
                            if link.get("source") == node.get("id")
                            and str(link.get("target", "")).startswith("pcie-sw-")
                        ),
                        None,
                    )
                    for node in topology_payload.get("nodes", [])
                    if node.get("rank") is not None
                }
                ordered_switches = [rank_to_switch.get(rank) for rank in ranks]
                if any(switch is None for switch in ordered_switches):
                    raise ValueError("Ring recommended rank order contains a GPU without a switch attachment")
                for index, switch_name in enumerate(ordered_switches):
                    next_switch = ordered_switches[(index + 1) % len(ordered_switches)]
                    if switch_name != next_switch and frozenset((switch_name, next_switch)) not in switch_pairs:
                        # Multiple GPUs on one switch are expected; only switch
                        # transitions must be physical Ring neighbors.
                        if switch_name not in switch_order or next_switch not in switch_order:
                            raise ValueError("Ring rank order references an unknown switch")
                        switch_index = switch_order.index(switch_name)
                        if switch_order[(switch_index + 1) % len(switch_order)] != next_switch:
                            raise ValueError("Ring rank order does not follow physical switch order")
                if len(ranks) < participant_count:
                    raise ValueError(
                        f"Ring recommended rank order has {len(ranks)} entries, expected at least {participant_count}"
                    )
                selected = ranks[start_rank : start_rank + participant_count]
                if len(selected) != participant_count:
                    raise ValueError("Ring participant range exceeds recommended collective rank order")
                return [
                    _rank_to_compute_device_name(rank, topology_config, runtime_kwargs)
                    for rank in selected
                ]
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Unable to read Ring topology metadata from {topology_path}: {error}") from error
    return [
        _rank_to_compute_device_name(start_rank + offset, topology_config, runtime_kwargs)
        for offset in range(participant_count)
    ]


def _collective_participant_count(params: dict[str, Any]) -> int:
    """Resolve collective participants from count or TP size."""
    explicit_count = _as_int(params.get("num_gpus"), default=0)
    if explicit_count > 0:
        return explicit_count
    return max(_as_int(params.get("tp_size"), default=1), 1)


def _broadcast_participant_count(params: dict[str, Any]) -> int:
    """Backward-compatible name for Broadcast participant resolution."""
    return _collective_participant_count(params)


def _resolve_moe_num_gpus(params: dict[str, Any]) -> int:
    """从 MoE 参数中推导参与通信的 GPU 数。

    被 `_build_moe_dispatch_plan(...)` 和 `_build_wideep_moe_dispatch_plan(...)` 调用。
    """
    num_gpus = _as_int(params.get("num_gpus"), default=0)
    if num_gpus > 0:
        return num_gpus
    moe_tp_size = max(_as_int(params.get("moe_tp_size"), default=1), 1)
    moe_ep_size = max(_as_int(params.get("moe_ep_size"), default=1), 1)
    return max(moe_tp_size * moe_ep_size, 1)


def _resolve_attention_tp_size(params: dict[str, Any]) -> int:
    """推导 attention 侧的 TP size。

    被 `_build_moe_dispatch_plan(...)` 和 `_collective_type_for_op_class(...)` 调用。
    """
    explicit = _as_int(params.get("attention_tp_size"), default=0)
    if explicit > 0:
        return explicit
    num_gpus = max(_resolve_moe_num_gpus(params), 1)
    attention_dp_size = max(_as_int(params.get("attention_dp_size"), default=1), 1)
    return max(num_gpus // attention_dp_size, 1)


def _moe_reduce_results_enabled(params: dict[str, Any]) -> bool:
    """判断 MoE 是否需要做 reduce results。

    被 `_build_moe_dispatch_plan(...)` 调用。
    """
    return _as_bool(params.get("reduce_results"), default=True)


def _is_expert_parallel_alltoall(params: dict[str, Any]) -> bool:
    """True when a MoEDispatch represents EP token routing, not TP reduction."""
    return str(params.get("mcomm_collective") or "").strip().lower() == "expert_parallel_all_to_all"


def _moe_bytes_per_element(params: dict[str, Any]) -> float:
    """推导 MoE 通信中每个元素占用的字节数。

    被 `_payload_bits(...)` 调用。
    """
    field = "moe_dispatch_dtype" if _as_bool(params.get("pre_dispatch"), default=False) else "moe_combine_dtype"
    dtype = params.get(field)
    if dtype is not None:
        dtype = str(dtype).strip().lower()
        widths = {"nvfp4": 9 / 16, "mxfp4": 17 / 32, "fp8": 1.0, "fp8_e4m3": 1.0, "bfloat16": 2.0, "bf16": 2.0,
                  "int8": 1.0, "w8a8_int8": 1.0, "w8a8": 1.0, "w8a8_int": 1.0}
        if dtype not in widths:
            raise ValueError(f"Unsupported {field}: {dtype!r}")
        return widths[dtype]
    quant_mode = str(params.get("quant_mode") or "").strip().lower()
    if quant_mode == "mxfp4":
        return 17 / 32
    if quant_mode == "nvfp4":
        return 0.5
    if quant_mode in {"fp8", "fp8_block", "int8", "w8a8_int8", "w8a8", "w8a8_int"}:
        return 1.0
    return max(_as_float(params.get("bytes_per_element"), default=2.0), 0.5)


def _wideep_prepare_payload_bits(params: dict[str, Any]) -> float:
    """估算 WideEP MoE prepare 阶段的 payload。

    被 `_build_wideep_moe_dispatch_plan(...)` 调用。
    """
    num_tokens = max(_as_float(params.get("scale_num_tokens"), default=1.0), 1.0)
    topk = max(_as_float(params.get("topk"), default=1.0), 1.0)
    return num_tokens * topk * 4.0 * 8.0


def _collective_type_for_op_class(op_class: str, params: dict[str, Any] | None = None) -> str:
    """把 op_class 映射成更具体的 collective 类型字符串。

    被 `_build_mcomm_result_details(...)` 调用。
    """
    if params and params.get("moe_token_ownership") == _OWNERSHIP_LAYOUT:
        stage = params.get("moe_layout_stage")
        if stage in {"attention_tp_complete", "shared_tp_complete"}:
            return "ring_allreduce"
        if stage == "restore_attention_tokens":
            return "all_gather"
        if _as_int(params.get("moe_ep_size"), default=1) == 1:
            return "all_gather" if _as_bool(params.get("pre_dispatch"), default=False) else "reduce_scatter"
        return "all_to_all"
    if op_class == "CustomAllReduce":
        return "ring_allreduce"
    if op_class == "Broadcast":
        return "broadcast"
    if op_class == "AllGather":
        return "all_gather"
    if op_class == "Gather":
        return "gather"
    if op_class == "Scatter":
        return "scatter"
    if op_class == "AllToAll":
        return "all_to_all"
    if op_class == "Reduce":
        return "reduce"
    if op_class == "ReduceScatter":
        return "reduce_scatter"
    if op_class == "AllReduce":
        return "all_reduce"
    if op_class == "P2P":
        return "p2p"
    if op_class == "TrtLLMWideEPMoEDispatch":
        return "all_to_all"
    if op_class == "MoEDispatch":
        if params is not None and _is_expert_parallel_alltoall(params):
            return "all_to_all"
        if params is not None:
            attention_tp_size = _resolve_attention_tp_size(params)
            attention_dp_size = max(_as_int(params.get("attention_dp_size"), default=1), 1)
            if attention_tp_size > 1:
                return "ring_allreduce"
            if attention_dp_size > 1:
                return "all_gather" if _as_bool(params.get("pre_dispatch"), default=False) else "reduce_scatter"
        return "moe_dispatch"
    return "unknown"


def _rank_to_gpu_name(rank: int, gpus_per_board: int) -> str:
    """把 rank 转成 `gpu-board-index-gpu-index` 这样的名称。

    被各类 plan 构造函数调用。
    """
    board_index = rank // gpus_per_board
    gpu_index = rank % gpus_per_board
    return f"gpu-{board_index}-{gpu_index}"


def _rank_to_compute_device_name(
    rank: int,
    topology_config: AIServerTopologyConfig,
    runtime_kwargs: dict[str, Any],
) -> str:
    """把逻辑 rank 映射成实际 topology 里的计算卡节点名。"""
    custom_device_names = _custom_topology_compute_device_names(runtime_kwargs)
    if custom_device_names:
        rank = max(rank, 0)
        if rank >= len(custom_device_names):
            raise ValueError(
                f"Requested compute device rank {rank} exceeds custom topology capacity "
                f"({len(custom_device_names)} devices)."
            )
        return custom_device_names[rank]
    return _rank_to_gpu_name(rank, topology_config.gpus_per_board)


@lru_cache(maxsize=None)
def _load_custom_topology_compute_device_names(path_str: str) -> tuple[str, ...]:
    """从自定义 topology JSON 中提取计算卡节点名列表。"""
    path = Path(path_str)
    payload = normalize_topology_payload(json.loads(path.read_text(encoding="utf-8")))
    graph = json_graph.node_link_graph(payload, directed=False, multigraph=False)
    _normalize_custom_topology_graph(graph, payload=payload)
    compute_nodes = [
        (str(node_name), attrs)
        for node_name, attrs in graph.nodes(data=True)
        if _is_compute_device_node(node_name, attrs)
    ]
    if not compute_nodes:
        raise ValueError(f"No compute_device nodes found in custom topology: {path}")
    return tuple(
        node_name
        for node_name, _ in sorted(
            compute_nodes,
            key=lambda item: (_as_int(item[1].get("rank"), default=2**31 - 1), item[0]),
        )
    )


def _custom_topology_compute_device_names(runtime_kwargs: dict[str, Any]) -> tuple[str, ...]:
    """读取当前 runtime 对应自定义 topology 的计算卡节点名列表。"""
    path = _resolve_topology_graph_path(runtime_kwargs)
    if not path:
        return ()
    return _load_custom_topology_compute_device_names(path)


def _is_compute_device_node(node_name: Any, attrs: dict[str, Any]) -> bool:
    """判断一个 topology 节点是否是计算卡节点。"""
    role = str(attrs.get("role", "")).strip().lower()
    if role in {"gpu", "compute_device", "accelerator", "compute", "compute_card", "device"}:
        return True
    if bool(attrs.get("is_compute_device")) or bool(attrs.get("is_gpu")):
        return True
    return str(node_name).strip().lower().startswith(("gpu-", "card", "accel-", "device-"))


def _as_float(value: Any, *, default: float) -> float:
    """尽量把任意值转成 float。

    被本文件里的数值解析 helper 调用。
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coalesce_float(*values: Any) -> float:
    """取第一个可用的 float 值。

    被 `_build_topology_config(...)` 调用。
    """
    for value in values:
        if value is None:
            continue
        return _as_float(value, default=0.0)
    return 0.0


def _coalesce_int(*values: Any) -> int:
    """取第一个可用的 int 值。

    被 `_build_topology_config(...)` 调用。
    """
    for value in values:
        if value is None:
            continue
        return _as_int(value, default=0)
    return 0


def _coalesce_bool(*values: Any) -> bool:
    """取第一个可用的 bool 值。

    被 `_build_topology_config(...)` 调用。
    """
    for value in values:
        if value is None:
            continue
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    return False


def _as_bool(value: Any, *, default: bool) -> bool:
    """尽量把任意值转成 bool。

    被本文件里的参数解析 helper 调用。
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _as_int(value: Any, *, default: int) -> int:
    """尽量把任意值转成 int。

    被本文件里的参数解析 helper 调用。
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _resolve_system_name(runtime_kwargs: dict[str, Any]) -> str | None:
    """从 runtime_kwargs 里解析 system 名称。

    被 `_build_topology_config(...)` 调用。
    """
    system_name = runtime_kwargs.get("system") or runtime_kwargs.get("system_name")
    if system_name:
        return str(system_name)
    return None


def _resolve_topology_graph_path(runtime_kwargs: dict[str, Any]) -> str | None:
    """解析 `sim --topology-config` 的输入路径。

    支持：
    - 只写文件名，此时默认到 `inputs/topology_configs/` 下查找（已废弃，建议使用完整路径）
    - 写相对路径或绝对路径，此时按用户给定路径解析
    """
    raw_value = runtime_kwargs.get("topology_config")
    if raw_value is None:
        return None
    topology_value = str(raw_value).strip()
    if not topology_value:
        return None

    candidate = Path(topology_value)
    if not candidate.is_absolute() and candidate.parent == Path("."):
        candidate = _REPO_ROOT / "sim_projects" / "topology_configs" / candidate
    elif not candidate.is_absolute():
        candidate = (_REPO_ROOT / candidate).resolve()

    if not candidate.exists():
        raise FileNotFoundError(f"Custom topology config not found: {candidate}")
    return str(candidate)


def _resolve_topology_defaults(*, system_name: str | None) -> dict[str, float | int]:
    """根据 system_name 推导默认拓扑参数。

    被 `_build_topology_config(...)` 调用。
    """
    if not system_name:
        return {
            "gpus_per_board": _DEFAULT_GPUS_PER_BOARD,
            "intra_board_latency_ns": _DEFAULT_INTRA_BOARD_LATENCY_NS,
            "intra_board_bandwidth_bps": _DEFAULT_INTRA_BOARD_BANDWIDTH_BPS,
            "inter_board_latency_ns": _DEFAULT_INTER_BOARD_LATENCY_NS,
            "inter_board_bandwidth_bps": _DEFAULT_INTER_BOARD_BANDWIDTH_BPS,
        }
    spec = _load_aiconfigurator_system_spec(system_name)
    node_spec = dict(spec.get("node") or {})
    p2p_latency_seconds = _as_float(node_spec.get("p2p_latency"), default=0.0)
    return {
        "gpus_per_board": max(_as_int(node_spec.get("num_gpus_per_node"), default=8), 1),
        "intra_board_latency_ns": p2p_latency_seconds * 1_000_000_000.0,
        "intra_board_bandwidth_bps": _as_float(node_spec.get("intra_node_bw"), default=0.0) * 8.0,
        "inter_board_latency_ns": p2p_latency_seconds * 1_000_000_000.0,
        "inter_board_bandwidth_bps": _as_float(node_spec.get("inter_node_bw"), default=0.0) * 8.0,
    }


@lru_cache(maxsize=None)
def _load_aiconfigurator_system_spec(system_name: str) -> dict[str, Any]:
    """读取 AIConfigurator 的 system YAML。

    被 `_resolve_topology_defaults(...)` 调用。
    """
    spec_path = _REPO_ROOT / "simulators" / "aiconfigurator" / "src" / "aiconfigurator" / "systems" / f"{system_name}.yaml"
    if not spec_path.exists():
        raise ValueError(f"AIConfigurator system YAML not found for system={system_name!r}")
    payload = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid AIConfigurator system YAML: {spec_path}")
    return payload
