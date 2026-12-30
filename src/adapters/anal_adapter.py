from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass, replace
from typing import Any

from simulators.Analytics.analytical_model import (
    run_analytical_communication_model,
    run_analytical_compute_model,
)


@dataclass(frozen=True)
class AnalyticalAdapterRequest:
    """解析式仿真器的单次请求。

    `workload_adapter.py` 只负责分流；
    这里负责把上层传下来的原始字段整理成 analytical model 能消费的统一输入。
    """

    op_name: str
    op_class: str
    op_type: str
    params: dict[str, Any]
    runtime_kwargs: dict[str, Any]


def build_analytical_simulation_request(
    *,
    op_name: str,
    op_class: str,
    op_type: str,
    params: dict[str, Any],
    runtime_kwargs: dict[str, Any] | None = None,
) -> AnalyticalAdapterRequest:
    """构造一次解析式仿真的 request。"""
    return AnalyticalAdapterRequest(
        op_name=op_name,
        op_class=op_class,
        op_type=op_type,
        params=dict(params),
        runtime_kwargs=dict(runtime_kwargs or {}),
    )


def run_analytical_adapter_simulation(request: AnalyticalAdapterRequest) -> dict[str, Any]:
    """执行一次解析式仿真。

    adapter 负责按 op_type 分流；
    analytical_model.py 只保留纯公式模型。
    """
    if request.op_type in {"compute", "fallback"}:
        return _run_analytical_fallback_or_compute(request)
    if request.op_type == "communication":
        return _run_communication(request)
    raise ValueError(f"Unsupported analytical op_type: {request.op_type!r}")


def _run_communication(request: AnalyticalAdapterRequest) -> dict[str, Any]:
    """Resolve missing transport inputs for a single direct two-rank domain."""
    from simulators.Analytics.analytical_model import (
        _resolve_bandwidth_bytes_per_s, _resolve_latency_seconds, _resolve_payload_bytes,
    )

    runtime = request.runtime_kwargs
    path = runtime.get("topology_config")
    if not path or request.op_class not in {"CustomAllReduce", "P2P"}:
        return run_analytical_communication_model(request)
    if all(resolve(request) is not None for resolve in
           (_resolve_latency_seconds, _resolve_payload_bytes, _resolve_bandwidth_bytes_per_s)):
        return run_analytical_communication_model(request)

    topology = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = {n["id"] for n in topology["nodes"] if n["role"] == "compute_device"}
    links = [e for e in topology["links"] if {e["source"], e["target"]} == ids]
    if len(ids) != 2 or len(links) != 1:
        raise ValueError("Analytical communication requires explicit inputs or one direct two-GPU link")
    link = links[0]
    params = dict(request.params)
    repeats = float(params.get("scale_factor", 1))
    if repeats < 0:
        raise ValueError("Invalid negative communication scale_factor")
    if _resolve_latency_seconds(request) is None:
        params["latency_ns"] = float(link["latency_ns"]) * repeats
    if _resolve_bandwidth_bytes_per_s(request) is None:
        params["bandwidth_bps"] = link["bandwidth_bps"]
    if _resolve_payload_bytes(request) is None:
        # A two-rank ring sends 2*(N-1)/N = 1 tensor per rank per AllReduce.
        # A structurally present P2P with scale zero transfers no bytes.
        if repeats and ("x" not in runtime or not params.get("h")):
            raise ValueError(f"Missing token count or hidden size for {request.op_name}")
        params["payload_bytes"] = (float(runtime.get("x", 0)) * float(params.get("h", 0))
                                   * float(params.get("bytes_per_element", 2)) * repeats)
    result = run_analytical_communication_model(replace(request, params=params))
    result["details"].update(transport="two_rank_direct", scale_factor=repeats)
    return result


def _run_analytical_fallback_or_compute(request: AnalyticalAdapterRequest) -> dict[str, Any]:
    """按照 AIConfigurator 的 FallbackOp 语义递归求值。

    AIC 的含义不是“挑一个叶子子算子就算完”，而是：
    - 先尝试 primary
    - primary 不可用时，再把 fallback 子树按顺序/层级展开后求和

    这一步必须放在 adapter 层做，否则 analytical_model 只能看到一个扁平叶子，
    会把 MLA / DeepSeek block 直接算小。
    """
    if request.op_class == "TrainingCompute":
        return _run_analytical_training_compute(request)

    if request.op_type != "fallback":
        return run_analytical_compute_model(request)

    fallback_tree = _normalize_fallback_tree(request.params, default_name=request.op_name)
    if fallback_tree is None:
        return run_analytical_compute_model(request)
    return _evaluate_fallback_tree(
        fallback_tree,
        runtime_kwargs=request.runtime_kwargs,
    )


def _run_analytical_training_compute(request: AnalyticalAdapterRequest) -> dict[str, Any]:
    """Evaluate a training wrapper from its referenced live forward operator.

    Training workloads deliberately keep the backward graph compact:
    ``TrainingCompute`` points to an AIC forward operator plus a documented
    multiplier.  Analytical timing evaluates that source operator's formula
    on the target system, then applies the same multiplier.
    """
    source_op = request.runtime_kwargs.get("live_op")
    if source_op is None:
        raise ValueError(
            f"Analytical TrainingCompute {request.op_name!r} requires its referenced live source operator."
        )
    timing_model = str(request.params.get("training_aiconfigurator_timing_model") or "forward_query")
    multiplier = 2.0 if timing_model == "forward_query_x2" else 1.0
    if timing_model == "fp_calibrated_memory_bytes":
        multiplier = float(request.params.get("memory_bytes_ratio", 1.0))
    if timing_model not in {"forward_query", "forward_query_x2", "fp_calibrated_memory_bytes"}:
        raise ValueError(
            f"Unsupported analytical TrainingCompute timing model {timing_model!r} for {request.op_name!r}."
        )

    source_request = AnalyticalAdapterRequest(
        op_name=str(getattr(source_op, "_name", request.op_name)),
        op_class=type(source_op).__name__,
        op_type=("fallback" if type(source_op).__name__ == "FallbackOp" else "compute"),
        params=_serialize_live_op_params(source_op),
        runtime_kwargs=dict(request.runtime_kwargs),
    )
    source_result = _run_analytical_fallback_or_compute(source_request)
    duration_ms = float(source_result["duration_ms"]) * multiplier
    return {
        "duration_ms": duration_ms,
        "details": {
            **dict(source_result.get("details", {})),
            "kind": "training_compute",
            "formula": f"source analytical duration x {multiplier:g}",
            "training_timing_model": timing_model,
            "training_multiplier": multiplier,
            "source_op_name": source_request.op_name,
            "source_op_class": source_request.op_class,
        },
    }


def _normalize_fallback_tree(params: dict[str, Any], *, default_name: str) -> dict[str, Any] | None:
    """把序列化后的 fallback 参数整理成统一的树形节点结构。"""
    primary = params.get("primary")
    fallback = params.get("fallback")
    if not isinstance(primary, dict) and not isinstance(fallback, list):
        return None
    return {
        "op_name": str(params.get("op_name") or default_name),
        "op_class": str(params.get("op_class") or "FallbackOp"),
        "op_type": "fallback",
        "params": dict(params),
        "primary": primary if isinstance(primary, dict) else None,
        "fallback": [child for child in fallback if isinstance(child, dict)] if isinstance(fallback, list) else [],
    }


def _evaluate_fallback_tree(node: dict[str, Any], *, runtime_kwargs: dict[str, Any]) -> dict[str, Any]:
    """递归求值 fallback 树。

    这里优先按 AIC 里已观测到的语义做保守处理：
    - 如果存在 fallback 子树，就把 fallback 子项按顺序全部求和
    - primary 仅在 fallback 子树缺失时才作为退路

    这样可以避免把 FallbackOp 误算成单个 primary 的极小值，从而把 MLA block
    整体压扁。
    """
    fallback_children = [child for child in list(node.get("fallback") or []) if isinstance(child, dict)]
    if not fallback_children:
        primary = node.get("primary")
        if isinstance(primary, dict):
            return _evaluate_analytical_node(primary, runtime_kwargs=runtime_kwargs)
        return _evaluate_analytical_node(node, runtime_kwargs=runtime_kwargs, force_compute=True)

    total_duration_ms = 0.0
    combined_details: dict[str, Any] = {
        "source_mode": "analytical_fallback",
        "model": "analytical",
        "kind": "fallback",
        "formula": "latency = sum(fallback child latencies)",
        "fallback_children": [],
    }
    for child in fallback_children:
        child_result = _evaluate_analytical_node(child, runtime_kwargs=runtime_kwargs)
        total_duration_ms += float(child_result["duration_ms"])
        combined_details["fallback_children"].append(
            {
                "op_name": child.get("op_name"),
                "op_class": child.get("op_class"),
                "duration_ms": float(child_result["duration_ms"]),
            }
        )
    combined_details["fallback_child_count"] = len(fallback_children)
    return {
        "duration_ms": float(total_duration_ms),
        "details": combined_details,
    }


def _evaluate_analytical_node(
    node: dict[str, Any],
    *,
    runtime_kwargs: dict[str, Any],
    force_compute: bool = False,
) -> dict[str, Any]:
    # This boundary enters a different operator. Folding/token-scaling controls
    # injected from the parent live op must not override the child's own params
    # (or its defaults). Keep shared request state such as x, s and system.
    child_runtime_kwargs = dict(runtime_kwargs)
    for key in ("scale_factor", "scale_num_tokens"):
        child_runtime_kwargs.pop(key, None)
    op_type = str(node.get("op_type") or ("compute" if force_compute else "compute"))
    request = AnalyticalAdapterRequest(
        op_name=str(node.get("op_name") or ""),
        op_class=str(node.get("op_class") or ""),
        op_type="compute" if force_compute else op_type,
        params=dict(node.get("params") or {}),
        runtime_kwargs=child_runtime_kwargs,
    )
    if op_type == "communication":
        return run_analytical_communication_model(request)
    if op_type == "fallback" and not force_compute:
        fallback_node = _normalize_fallback_tree(request.params, default_name=request.op_name)
        if fallback_node is not None:
            return _evaluate_fallback_tree(fallback_node, runtime_kwargs=child_runtime_kwargs)
    return run_analytical_compute_model(request)


def _serialize_live_op_params(op: object) -> dict[str, Any]:
    """把真实 op 对象转成 analytical 可读的参数字典。

    live op 的属性大多是 `_xxx` 形式，这里要去掉前导下划线，确保 analytical
    侧的 `_lookup_*` 能够命中。
    """
    from src.utils.workload_graph_extractor import _extract_op_params

    return _extract_op_params(op)
