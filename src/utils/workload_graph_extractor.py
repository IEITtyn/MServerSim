from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx

from src.utils.aiconfigurator_topology import (
    export_minimal_aiconfigurator_topology,
    export_minimal_serving_config,
)

try:  # pragma: no cover - optional during unit test collection
    from aiconfigurator.sdk.common import CommQuantMode, DatabaseMode, FMHAQuantMode, GEMMQuantMode, KVCacheQuantMode, MoEQuantMode
except ModuleNotFoundError:  # pragma: no cover
    class _DummyEnum:
        bfloat16 = "bfloat16"
        half = "half"
        SILICON = "SILICON"
        HYBRID = "HYBRID"
        EMPIRICAL = "EMPIRICAL"
        SOL = "SOL"
        SOL_FULL = "SOL_FULL"

        def __class_getitem__(cls, item: str) -> str:
            return getattr(cls, item)

    CommQuantMode = DatabaseMode = FMHAQuantMode = GEMMQuantMode = KVCacheQuantMode = MoEQuantMode = _DummyEnum

    def _missing_dependency(*args: Any, **kwargs: Any) -> Any:
        raise ModuleNotFoundError("aiconfigurator is not available in this environment")

    get_model = _missing_dependency
    get_database = _missing_dependency
    get_latest_database_version = _missing_dependency


REPO_ROOT = Path(__file__).resolve().parents[2]
GRAPH_JSON_DIR = REPO_ROOT / "sim_projects" / "workload_configs"
GRAPH_PLOT_DIR = REPO_ROOT / "sim_projects" / "workload_dependency_graphs"
TOPOLOGY_CONFIG_DIR = REPO_ROOT / "sim_projects" / "topology_configs"
SERVING_CONFIG_DIR = REPO_ROOT / "sim_projects" / "serving_configs"
RUNTIME_CONTROL_PARAM_KEYS = {
    "attention_dp_size",
    "attention_tp_size",
    "moe_ep_size",
    "moe_tp_size",
    "num_gpus",
    "pp_size",
    "tp_size",
}


@dataclass(frozen=True)
class GraphResult:
    model_name: str
    phase: str
    path: Path


@dataclass(frozen=True)
class GenerationStepMetadata:
    isl: int
    osl: int
    stride: int
    logical_generation_steps: int
    executed_generation_steps: int


@dataclass
class GraphBuildState:
    next_id: int = 0

    def allocate(self, base_name: str) -> str:
        node_id = f"op_{self.next_id:04d}"
        self.next_id += 1
        return f"{node_id}:{base_name}"


@dataclass(frozen=True)
class SerializationContext:
    """把 session 的并行配置显式带到 JSON 序列化阶段。

    这样 `wkl graph` 写出的 op 参数可以和 `sim` 使用的 live session 保持一致，
    避免 MoE / 通信算子在落盘时把并行字段退化成默认值。
    """

    tp_size: int
    pp_size: int
    attention_dp_size: int
    moe_tp_size: int
    moe_ep_size: int


def _get_model_config(model_or_session: Any) -> Any:
    model_config = getattr(model_or_session, "config", None)
    if model_config is None:
        model_config = getattr(getattr(model_or_session, "model", None), "config", None)
    return model_config


def _serialize_model_config(model_or_session: Any) -> dict[str, Any]:
    """Return the resolved AIC model configuration used to expand this workload.

    Per-op parameters describe the resulting shard shapes, but cannot reliably
    reconstruct the parallel layout that produced them.  Persist the complete
    resolved ModelConfig once at the workload root instead.
    """
    model_config = _get_model_config(model_or_session)
    if model_config is None:
        return {
            "tp_size": max(int(getattr(model_or_session, "tp_size", 1) or 1), 1),
            "pp_size": max(int(getattr(model_or_session, "pp_size", 1) or 1), 1),
            "attention_dp_size": max(int(getattr(model_or_session, "attention_dp_size", 1) or 1), 1),
            "moe_tp_size": max(int(getattr(model_or_session, "moe_tp_size", 1) or 1), 1),
            "moe_ep_size": max(int(getattr(model_or_session, "moe_ep_size", 1) or 1), 1),
        }

    fields = getattr(model_config, "__dataclass_fields__", {})
    return {
        key: _serialize_param_value(getattr(model_config, key))
        for key in fields
    }


def _op_name(op: object) -> str:
    return str(getattr(op, "_name", type(op).__name__))


def _op_type(op: object) -> str:
    try:
        from aiconfigurator.sdk.operations.communication import CustomAllReduce, NCCL, P2P
        from aiconfigurator.sdk.operations.moe import MoEDispatch, TrtLLMWideEPMoEDispatch
        from aiconfigurator.sdk.operations.overlap import FallbackOp, OverlapOp
    except ModuleNotFoundError:  # pragma: no cover
        return "compute"

    if isinstance(op, OverlapOp):
        return "overlap"
    if isinstance(op, FallbackOp):
        return "fallback"
    if isinstance(op, (CustomAllReduce, NCCL, P2P, MoEDispatch, TrtLLMWideEPMoEDispatch)):
        return "communication"
    op_name = type(op).__name__.lower()
    if "allreduce" in op_name or op_name in {"nccl", "p2p"}:
        return "communication"
    return "compute"


def _serialize_param_value(value: Any) -> Any:
    from aiconfigurator.sdk.operations.base import Operation

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Enum):
        return str(getattr(value, "name", value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Operation):
        return {
            "op_name": _op_name(value),
            "op_class": type(value).__name__,
            "op_type": _op_type(value),
            # FallbackOp children are evaluated by the analytical adapter.
            # Preserve their dimensions (for example GEMM N/K) instead of
            # keeping only name/type; otherwise composite DeepSeek MLA blocks
            # cannot derive child FLOPs on an analytical target.
            "params": {
                key.lstrip("_"): _serialize_param_value(inner)
                for key, inner in vars(value).items()
                if key != "_name"
            },
        }
    if isinstance(value, dict):
        return {str(key): _serialize_param_value(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_serialize_param_value(inner) for inner in value]
    if hasattr(value, "__dataclass_fields__"):
        return {
            "__dataclass__": type(value).__name__,
            "fields": {key: _serialize_param_value(getattr(value, key)) for key in value.__dataclass_fields__}
        }
    if hasattr(value, "__dict__"):
        return {
            "__object__": type(value).__name__,
            "fields": {key: _serialize_param_value(inner) for key, inner in value.__dict__.items()}
        }
    return repr(value)


def _extract_op_params(op: object) -> dict[str, Any]:
    payload: dict[str, Any] = {}

    if hasattr(op, "__dict__"):
        items = dict(vars(op)).items()
    else:
        # 某些 AIConfigurator op 可能使用 __slots__ 或其他非 __dict__ 容器，
        # 这里退化到 dir() + getattr()，尽量把可见实例字段提出来。
        items = []
        for key in dir(op):
            if key.startswith("__"):
                continue
            try:
                value = getattr(op, key)
            except Exception:
                continue
            if callable(value):
                continue
            items.append((key, value))

    for key, value in items:
        if key == "_name" or key == "name":
            continue
        # Internal-only fields: not consumed by ``query()`` and not tunable.
        # Keep them out of workload JSON so configs do not advertise dead knobs.
        if key in {
            "_constant_latency",
            "constant_latency",
            "_empirical_bw_scaling_factor",
            "empirical_bw_scaling_factor",
        }:
            continue
        payload[key.lstrip("_")] = _serialize_param_value(value)

    return payload


def _build_serialization_context(model_or_session: Any) -> SerializationContext:
    """从已展开的 AIC model 提取 graph/json 落盘要共享的并行上下文。"""
    model_config = _get_model_config(model_or_session)
    return SerializationContext(
        tp_size=max(int(getattr(model_config, "tp_size", 1) or 1), 1),
        pp_size=max(int(getattr(model_config, "pp_size", 1) or 1), 1),
        attention_dp_size=max(int(getattr(model_config, "attention_dp_size", 1) or 1), 1),
        moe_tp_size=max(int(getattr(model_config, "moe_tp_size", 1) or 1), 1),
        moe_ep_size=max(int(getattr(model_config, "moe_ep_size", 1) or 1), 1),
    )


def _build_aiconfigurator_model(
    *,
    model_path: str,
    backend_name: str,
    tp_size: int,
    pp_size: int,
    attention_dp_size: int,
    moe_tp_size: int | None,
    moe_ep_size: int | None,
    enable_wideep: bool = False,
    model_config_overrides: dict[str, Any] | None = None,
) -> object:
    """构造算子图所需的 model；刻意不加载 system 性能数据库。"""
    from aiconfigurator.sdk.config import ModelConfig
    from aiconfigurator.sdk.models import get_model

    model_config = ModelConfig(
        tp_size=tp_size,
        pp_size=pp_size,
        attention_dp_size=attention_dp_size,
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
        enable_wideep=enable_wideep,
    )
    quant_enums = {"gemm_quant_mode": GEMMQuantMode, "moe_quant_mode": MoEQuantMode,
                  "kvcache_quant_mode": KVCacheQuantMode, "fmha_quant_mode": FMHAQuantMode,
                  "comm_quant_mode": CommQuantMode}
    for key, value in (model_config_overrides or {}).items():
        if key not in {*quant_enums, "operator_quantization", "moe_dispatch_dtype", "moe_combine_dtype", "attention_compute_dtype"}:
            raise ValueError(f"Unsupported build model configuration override: {key}")
        setattr(model_config, key, quant_enums[key][value] if key in quant_enums else value)
    return get_model(model_path, model_config, backend_name)


def _normalize_serialized_params(
    *,
    op_name: str,
    op_class: str,
    params: dict[str, Any],
    context: SerializationContext,
) -> dict[str, Any]:
    """把写入 JSON 的关键并行字段收敛到 session 的真实上下文。

    这里不改变 live op 的生成逻辑，只修正落盘参数，保证：
    - `wkl graph` 产出的 reference JSON
    - `sim` 运行时使用的 session 配置
    在 `tp/attention_dp/moe_tp/moe_ep` 这些并行语义上保持一致。
    """
    normalized = dict(params)

    is_generation = op_name.startswith("generation_")
    existing_moe_tp_size = max(int(normalized.get("moe_tp_size") or 0), 0)
    existing_moe_ep_size = max(int(normalized.get("moe_ep_size") or 0), 0)
    existing_attention_dp_size = max(int(normalized.get("attention_dp_size") or 0), 0)

    resolved_attention_dp_size = max(existing_attention_dp_size or context.attention_dp_size, 1)
    resolved_attention_tp_size = max(int(normalized.get("attention_tp_size") or 0), 0)
    if resolved_attention_tp_size <= 0:
        resolved_attention_tp_size = max(context.tp_size, 1)

    resolved_moe_tp_size = max(existing_moe_tp_size or context.moe_tp_size, 1)
    # 对没有显式 moe_tp 的模型，live op 往往已经把 TP 融进了 moe_tp_size。
    # 如果 op 上还是默认值 1，而 attention TP 明显更大，则按 attention TP 对齐。
    if resolved_moe_tp_size == 1 and resolved_attention_tp_size > 1:
        resolved_moe_tp_size = resolved_attention_tp_size

    resolved_moe_ep_size = max(existing_moe_ep_size or context.moe_ep_size, 1)
    attention_group_gpus = max(resolved_attention_tp_size * resolved_attention_dp_size, 1)
    moe_group_gpus = max(resolved_moe_tp_size * resolved_moe_ep_size, 1)

    if op_class in {"MoE", "MoEDispatch", "TrtLLMWideEPMoEDispatch"}:
        normalized["is_context"] = not is_generation

    # workload json 只保留算子骨架，不在落盘阶段固化运行时并行配置。
    for key in RUNTIME_CONTROL_PARAM_KEYS:
        normalized.pop(key, None)

    return normalized


def _serialize_op(op: object, *, context: SerializationContext) -> dict[str, Any]:
    try:
        from aiconfigurator.sdk.operations.overlap import FallbackOp, OverlapOp
    except ModuleNotFoundError:  # pragma: no cover
        FallbackOp = OverlapOp = tuple()  # type: ignore[assignment]

    op_name = _op_name(op)
    op_class = type(op).__name__
    payload: dict[str, Any] = {
        "name": op_name,
        "class": op_class,
        "type": _op_type(op),
        "simulator": "default",
        "params": _normalize_serialized_params(
            op_name=op_name,
            op_class=op_class,
            params=_extract_op_params(op),
            context=context,
        ),
    }
    if payload["type"] == "communication":
        payload["params"]["pass-through"] = "default"
    if isinstance(op, OverlapOp):
        payload["group_a"] = [_serialize_op(child, context=context) for child in list(op._group_a)]
        payload["group_b"] = [_serialize_op(child, context=context) for child in list(op._group_b)]
    elif isinstance(op, FallbackOp):
        payload["primary"] = _serialize_op(op._primary, context=context)
        payload["fallback"] = [_serialize_op(child, context=context) for child in list(op._fallback)]
    return payload


def _build_generation_step_records(
    ops: list[object],
    *,
    isl: int,
    osl: int,
    stride: int,
    context: SerializationContext,
) -> tuple[GenerationStepMetadata, list[dict[str, Any]]]:
    # 这里和 AIConfigurator backend 的 generation 调度保持一致：
    # decode 不是按 `osl` 次展开，而是按 `range(0, osl - 1, stride)` 分 chunk。
    #
    # 因此总的逻辑 generation step 数是：
    #   logical_generation_steps = max(osl - 1, 0)
    #
    # 实际执行的 chunk 数是把这串逻辑 step 按 stride 切块后的结果：
    #   executed_generation_steps = ceil(logical_generation_steps / stride)
    #
    # 对每个 chunk：
    #   step_offset = 0, stride, 2*stride, ...
    #   repeat_count = min(stride, logical_generation_steps - step_offset)
    #
    # repeat_count 表示“这个 chunk 实际代表了多少个 generation step”。
    # 例如：
    #   osl=8, stride=32  -> logical_generation_steps=7
    #   只有 1 个 chunk，repeat_count=7
    #
    #   osl=100, stride=32 -> logical_generation_steps=99
    #   有 4 个 chunk，repeat_count 依次为 32, 32, 32, 3
    logical_generation_steps = max(osl - 1, 0)
    executed_generation_steps = 0 if logical_generation_steps == 0 else (logical_generation_steps + stride - 1) // stride
    metadata = GenerationStepMetadata(
        isl=isl,
        osl=osl,
        stride=stride,
        logical_generation_steps=logical_generation_steps,
        executed_generation_steps=executed_generation_steps,
    )
    records = []
    for chunk_index, step_offset in enumerate(range(0, logical_generation_steps, stride), start=1):
        repeat_count = min(stride, logical_generation_steps - step_offset)
        step_start = step_offset + 1
        records.append(
            {
                "executed_step": chunk_index,
                "step_start": step_start,
                "step_end": step_start + repeat_count - 1,
                "repeat_count": repeat_count,
                "sequence_length": isl + step_start,
                "ops": [_serialize_op(op, context=context) for op in ops],
            }
        )
    return metadata, records


def _write_generation_step_records(
    model_name: str,
    metadata: GenerationStepMetadata,
    records: list[dict[str, Any]],
    *,
    ops_template: list[dict[str, Any]],
    model_config: dict[str, Any],
    backend_name: str,
    output_dir: Path = GRAPH_JSON_DIR,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_tag = model_name.replace("/", "__").replace(" ", "_")
    path = output_dir / f"{model_tag}_generation_ops.json"
    payload = {
        "model_name": model_name,
        "phase": "generation",
        "backend": backend_name,
        "model_config": model_config,
        "ops_template": ops_template,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[WorkloadGraphExtractor] generation op records saved to: {path}")
    return path


def _write_context_step_records(
    model_name: str,
    *,
    ops_template: list[dict[str, Any]],
    model_config: dict[str, Any],
    backend_name: str,
    output_dir: Path = GRAPH_JSON_DIR,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_tag = model_name.replace("/", "__").replace(" ", "_")
    path = output_dir / f"{model_tag}_context_ops.json"
    payload = {
        "model_name": model_name,
        "phase": "context",
        "backend": backend_name,
        "model_config": model_config,
        "ops_template": ops_template,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[WorkloadGraphExtractor] context op records saved to: {path}")
    return path


def _build_kv_cache_layout(model: object) -> dict[str, Any]:
    """Persist model KV metadata for serving-time P->D flow construction."""
    elements_per_token_per_rank = int(model.get_kvcache_elements_per_token())
    tp_size = max(int(model.config.tp_size), 1)
    elements_per_token = elements_per_token_per_rank * tp_size
    bytes_per_element = float(model.config.kvcache_quant_mode.value.memory)
    if elements_per_token <= 0 or bytes_per_element <= 0:
        raise ValueError("Model reported an invalid KV cache layout for P->D transfer")
    return {
        "num_layers": max(int(getattr(model, "_num_layers", 0)), 1),
        "elements_per_token": elements_per_token,
        "bytes_per_element": bytes_per_element,
        "source_tp_size": tp_size,
        "layout": "uniform_layer_and_tp_shards",
    }


def _build_kv_cache_transfer_op(kv_cache_layout: dict[str, Any]) -> dict[str, Any]:
    """Describe the serving transition without fixing its runtime traffic plan."""
    return {
        "name": "context_kv_cache_transfer",
        "class": "KVCacheTransfer",
        "type": "communication",
        "scope": "serving_transition",
        "simulator": "MComm",
        "params": {
            "flow_mapping": "runtime_pp_tp_intersection",
            "pass-through": "default",
            **kv_cache_layout,
        },
    }


def _get_phase_ops(model: object, phase: str) -> list[object]:
    if phase == "context":
        return list(getattr(model, "context_ops", []))
    if phase == "generation":
        return list(getattr(model, "generation_ops", []))
    raise ValueError(f"Unsupported phase: {phase!r}")


def _append_ops(
    graph: nx.DiGraph,
    node_types: dict[str, str],
    node_labels: dict[str, str],
    state: GraphBuildState,
    ops: list[object],
) -> tuple[list[str], list[str]]:
    previous_exits: list[str] = []
    first_entries: list[str] = []

    for op in ops:
        entries, exits = _append_op(graph, node_types, node_labels, state, op)
        if not first_entries:
            first_entries = list(entries)
        for prev in previous_exits:
            for entry in entries:
                graph.add_edge(prev, entry)
        previous_exits = list(exits)

    return first_entries, previous_exits


def _append_op(
    graph: nx.DiGraph,
    node_types: dict[str, str],
    node_labels: dict[str, str],
    state: GraphBuildState,
    op: object,
) -> tuple[list[str], list[str]]:
    if isinstance(op, dict):
        return _append_serialized_op(graph, node_types, node_labels, state, op)

    from aiconfigurator.sdk.operations.overlap import OverlapOp

    if not isinstance(op, OverlapOp):
        node_name = _op_name(op)
        node_id = state.allocate(node_name)
        node_type = _op_type(op)
        graph.add_node(node_id)
        node_types[node_id] = node_type
        node_labels[node_id] = f"{node_name}\n[{node_type}]"
        return [node_id], [node_id]

    split_node = state.allocate(f"{_op_name(op)}__split")
    join_node = state.allocate(f"{_op_name(op)}__join")
    graph.add_node(split_node)
    graph.add_node(join_node)
    node_types[split_node] = "overlap_boundary"
    node_types[join_node] = "overlap_boundary"
    node_labels[split_node] = f"{_op_name(op)}__split\n[overlap_boundary]"
    node_labels[join_node] = f"{_op_name(op)}__join\n[overlap_boundary]"

    branch_entries_a, branch_exits_a = _append_ops(graph, node_types, node_labels, state, list(op._group_a))
    branch_entries_b, branch_exits_b = _append_ops(graph, node_types, node_labels, state, list(op._group_b))

    for entry in branch_entries_a + branch_entries_b:
        graph.add_edge(split_node, entry)
    for exit_node in branch_exits_a + branch_exits_b:
        graph.add_edge(exit_node, join_node)

    if not branch_entries_a and not branch_entries_b:
        graph.add_edge(split_node, join_node)

    return [split_node], [join_node]


def _append_serialized_op(
    graph: nx.DiGraph,
    node_types: dict[str, str],
    node_labels: dict[str, str],
    state: GraphBuildState,
    op: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Append a workload-JSON op so PNGs reflect the replayed workload exactly."""
    name = str(op.get("name") or "unknown_op")
    op_type = str(op.get("type") or "compute")
    if str(op.get("class") or "") != "OverlapOp" and op_type != "overlap":
        node_id = state.allocate(name)
        graph.add_node(node_id)
        node_types[node_id] = op_type
        node_labels[node_id] = f"{name}\n[{op_type}]"
        return [node_id], [node_id]

    split_node = state.allocate(f"{name}__split")
    join_node = state.allocate(f"{name}__join")
    graph.add_node(split_node)
    graph.add_node(join_node)
    node_types[split_node] = "overlap_boundary"
    node_types[join_node] = "overlap_boundary"
    node_labels[split_node] = f"{name}__split\n[overlap_boundary]"
    node_labels[join_node] = f"{name}__join\n[overlap_boundary]"

    entries_a, exits_a = _append_ops(graph, node_types, node_labels, state, list(op.get("group_a") or []))
    entries_b, exits_b = _append_ops(graph, node_types, node_labels, state, list(op.get("group_b") or []))
    for entry in entries_a + entries_b:
        graph.add_edge(split_node, entry)
    for exit_node in exits_a + exits_b:
        graph.add_edge(exit_node, join_node)
    if not entries_a and not entries_b:
        graph.add_edge(split_node, join_node)
    return [split_node], [join_node]


def _build_phase_graph(
    model_name: str,
    phase: str,
    ops: list[object] | list[dict[str, Any]],
    *,
    step_start: int | None = None,
    generation_metadata: GenerationStepMetadata | None = None,
    output_dir: Path = GRAPH_PLOT_DIR,
) -> GraphResult:
    graph = nx.DiGraph()
    node_types: dict[str, str] = {}
    node_labels: dict[str, str] = {}
    state = GraphBuildState()
    _append_ops(graph, node_types, node_labels, state, ops)
    _print_graph_structure(
        model_name,
        phase,
        graph,
        node_types,
        node_labels,
        step_start=step_start,
        generation_metadata=generation_metadata,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    model_tag = model_name.replace("/", "__").replace(" ", "_")
    if step_start is None:
        filename = f"{model_tag}_{phase}_dependency_graph.png"
        title = f"{model_name} | {phase} dependency graph"
    else:
        filename = f"{model_tag}_{phase}_step_{step_start}_dependency_graph.png"
        title = f"{model_name} | {phase} step {step_start} dependency graph"
        if generation_metadata is not None:
            title += (
                f"\nisl={generation_metadata.isl} osl={generation_metadata.osl} "
                f"stride={generation_metadata.stride} "
                f"logical_steps={generation_metadata.logical_generation_steps} "
                f"executed_steps={generation_metadata.executed_generation_steps}"
            )

    path = output_dir / filename
    _render_graph(graph, node_types, node_labels, title, path)
    return GraphResult(model_name=model_name, phase=phase, path=path)


def _print_graph_structure(
    model_name: str,
    phase: str,
    graph: nx.DiGraph,
    node_types: dict[str, str],
    node_labels: dict[str, str],
    *,
    step_start: int | None = None,
    generation_metadata: GenerationStepMetadata | None = None,
) -> None:
    header = f"[WorkloadGraphExtractor] {model_name} | {phase}"
    if step_start is not None:
        header += f" step={step_start}"
    print(header)
    if generation_metadata is not None:
        print(
            "[WorkloadGraphExtractor] generation metadata: "
            f"isl={generation_metadata.isl} osl={generation_metadata.osl} "
            f"stride={generation_metadata.stride} "
            f"logical_generation_steps={generation_metadata.logical_generation_steps} "
            f"executed_generation_steps={generation_metadata.executed_generation_steps}"
        )
    print(f"[WorkloadGraphExtractor] nodes ({graph.number_of_nodes()}):")
    for node in sorted(graph.nodes()):
        print(f"  - {node} {node_labels.get(node, node)}")
    print(f"[WorkloadGraphExtractor] edges ({graph.number_of_edges()}):")
    for source, target in sorted(graph.edges()):
        print(f"  - {source} -> {target}")


def _render_graph(
    graph: nx.DiGraph,
    node_types: dict[str, str],
    node_labels: dict[str, str],
    title: str,
    path: Path,
) -> None:
    nodes = sorted(graph.nodes())
    if not nodes:
        return

    is_dag = nx.is_directed_acyclic_graph(graph)
    single_line_dag = False
    if is_dag:
        layers = list(nx.topological_generations(graph))
        positions: dict[str, tuple[float, float]] = {}
        max_layer_width = max((len(layer) for layer in layers), default=1)
        if max_layer_width == 1:
            single_line_dag = True
            horizontal_gap = 7.2
            for level, layer_nodes in enumerate(layers):
                node = next(iter(layer_nodes))
                positions[node] = (level * horizontal_gap, 0.0)
        else:
            horizontal_gap = 6.2
            vertical_gap = 3.8
            for level, layer_nodes in enumerate(layers):
                layer_nodes = sorted(layer_nodes)
                layer_width = (len(layer_nodes) - 1) * horizontal_gap
                start_x = -layer_width / 2.0
                for idx, node in enumerate(layer_nodes):
                    positions[node] = (start_x + idx * horizontal_gap, -level * vertical_gap)
    else:
        positions = nx.spring_layout(graph, seed=7, k=1.8)

    node_colors = []
    for node in nodes:
        node_type = node_types.get(node, "unknown")
        if node_type == "communication":
            node_colors.append("#FDE6D8")
        elif node_type == "overlap_boundary":
            node_colors.append("#D1FAE5")
        elif node_type == "fallback":
            node_colors.append("#FCE7F3")
        else:
            node_colors.append("#DCEBFA")

    if is_dag:
        max_layer_width = max((len(layer) for layer in layers), default=1)
        if max_layer_width == 1:
            fig_width = max(24, len(layers) * 2.6)
            fig_height = 6.5
        else:
            fig_width = max(16, max_layer_width * 4.8)
            fig_height = max(10, len(layers) * 2.8)
    else:
        fig_width = max(16, len(nodes) * 1.8)
        fig_height = max(10, len(nodes) * 1.2)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.set_title(title)
    ax.axis("off")
    nx.draw_networkx_edges(
        graph,
        pos=positions,
        ax=ax,
        edge_color="#334155",
        width=2.2,
        arrows=True,
        arrowsize=24,
        connectionstyle="arc3,rad=0.08",
        min_source_margin=28,
        min_target_margin=30,
    )
    nx.draw_networkx_nodes(
        graph,
        pos=positions,
        nodelist=nodes,
        node_color=node_colors,
        node_size=3400,
        linewidths=1.2,
        edgecolors="#1F2937",
        ax=ax,
    )
    nx.draw_networkx_labels(
        graph,
        pos=positions,
        labels=node_labels,
        font_size=8.5,
        ax=ax,
    )

    if single_line_dag:
        x_values = [pos[0] for pos in positions.values()]
        y_values = [pos[1] for pos in positions.values()]
        x_padding = 4.5
        y_padding = 3.4
        x_min = min(x_values) - x_padding
        x_max = max(x_values) + x_padding
        y_center = (min(y_values) + max(y_values)) / 2.0
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_center - y_padding, y_center + y_padding)

    fig.subplots_adjust(left=0.04, right=0.96, top=0.94, bottom=0.04)
    plt.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.8)
    plt.close(fig)
    print(f"[WorkloadGraphExtractor] dependency graph saved to: {path}")


def _export_single_phase_dependency_graph(
    *,
    model_path: str,
    phase: str,
    model: object,
    context: SerializationContext,
    model_config: dict[str, Any],
    backend_name: str,
    isl: int,
    osl: int,
    stride: int,
    workload_output_dir: Path = GRAPH_JSON_DIR,
    graph_output_dir: Path = GRAPH_PLOT_DIR,
) -> list[Path]:
    results = []
    phase_ops = _get_phase_ops(model, phase)
    if phase_ops:
        if phase == "generation":
            generation_metadata, generation_step_records = _build_generation_step_records(
                phase_ops,
                isl=isl,
                osl=osl,
                stride=stride,
                context=context,
            )
            _write_generation_step_records(
                model_path,
                generation_metadata,
                generation_step_records,
                ops_template=[_serialize_op(op, context=context) for op in phase_ops],
                model_config=model_config,
                backend_name=backend_name,
                output_dir=workload_output_dir,
            )
            results.append(
                _build_phase_graph(
                    model_path,
                    phase,
                    phase_ops,
                    step_start=1,
                    generation_metadata=generation_metadata,
                    output_dir=graph_output_dir,
                )
            )
        else:
            kv_cache_layout = _build_kv_cache_layout(model)
            context_ops_template = [
                *[_serialize_op(op, context=context) for op in phase_ops],
                _build_kv_cache_transfer_op(kv_cache_layout),
            ]
            _write_context_step_records(
                model_path,
                ops_template=context_ops_template,
                model_config=model_config,
                backend_name=backend_name,
                output_dir=workload_output_dir,
            )
            results.append(
                _build_phase_graph(
                    model_path,
                    phase,
                    context_ops_template,
                    output_dir=graph_output_dir,
                )
            )
    return [result.path for result in results]


def _resolve_phase_parallelism(
    *,
    tp_size: int,
    pp_size: int,
    attention_dp_size: int,
    moe_tp_size: int | None,
    moe_ep_size: int | None,
    enable_wideep: bool = False,
    overrides: dict[str, int | bool | None] | None,
) -> dict[str, int | bool | None]:
    """Apply phase-specific parallelism overrides to the shared build settings."""
    resolved: dict[str, int | None] = {
        "tp_size": tp_size,
        "pp_size": pp_size,
        "attention_dp_size": attention_dp_size,
        "moe_tp_size": moe_tp_size,
        "moe_ep_size": moe_ep_size,
        "enable_wideep": enable_wideep,
    }
    for key, value in (overrides or {}).items():
        if key not in resolved:
            raise ValueError(f"Unsupported phase parallelism option: {key}")
        if value is not None:
            resolved[key] = value
    return resolved


def _required_gpu_count(context: SerializationContext) -> int:
    return max(context.tp_size, context.moe_tp_size * context.moe_ep_size) * context.pp_size


def export_aiconfigurator_dependency_graphs(
    *,
    model_path: str,
    system: str | None = None,
    backend_name: str = "trtllm",
    tp_size: int = 1,
    pp_size: int = 1,
    attention_dp_size: int = 1,
    moe_tp_size: int | None = None,
    moe_ep_size: int | None = None,
    enable_wideep: bool = False,
    model_config_overrides: dict[str, Any] | None = None,
    context_parallelism: dict[str, int | bool | None] | None = None,
    generation_parallelism: dict[str, int | bool | None] | None = None,
    isl: int = 0,
    osl: int = 1,
    stride: int | None = None,
    workload_output_dir: Path | None = None,
    topology_output_dir: Path | None = None,
    serving_output_dir: Path | None = None,
    graph_output_dir: Path | None = None,
) -> list[Path]:
    if stride is None:
        from src.adapters.workload_adapter import get_default_generation_stride

        stride = get_default_generation_stride()
    if stride < 1:
        raise ValueError("stride must be positive")
    workload_output_dir = workload_output_dir or GRAPH_JSON_DIR
    topology_output_dir = topology_output_dir or TOPOLOGY_CONFIG_DIR
    serving_output_dir = serving_output_dir or SERVING_CONFIG_DIR
    graph_output_dir = graph_output_dir or GRAPH_PLOT_DIR
    context_config = _resolve_phase_parallelism(
        tp_size=tp_size,
        pp_size=pp_size,
        attention_dp_size=attention_dp_size,
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
        enable_wideep=enable_wideep,
        overrides=context_parallelism,
    )
    generation_config = _resolve_phase_parallelism(
        tp_size=tp_size,
        pp_size=pp_size,
        attention_dp_size=attention_dp_size,
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
        enable_wideep=enable_wideep,
        overrides=generation_parallelism,
    )
    context_model = _build_aiconfigurator_model(
        model_path=model_path,
        backend_name=backend_name,
        model_config_overrides=model_config_overrides,
        **context_config,
    )
    generation_model = (
        context_model
        if generation_config == context_config
        else _build_aiconfigurator_model(
            model_path=model_path,
            backend_name=backend_name,
            model_config_overrides=model_config_overrides,
            **generation_config,
        )
    )
    context_serialization_context = _build_serialization_context(context_model)
    generation_serialization_context = _build_serialization_context(generation_model)
    context_model_config = _serialize_model_config(context_model)
    generation_model_config = _serialize_model_config(generation_model)
    paths = []
    paths.extend(
        _export_single_phase_dependency_graph(
            model_path=model_path,
            phase="context",
            model=context_model,
            context=context_serialization_context,
            model_config=context_model_config,
            backend_name=backend_name,
            isl=isl,
            osl=osl,
            stride=stride,
            workload_output_dir=workload_output_dir,
            graph_output_dir=graph_output_dir,
        )
    )
    paths.extend(
        _export_single_phase_dependency_graph(
            model_path=model_path,
            phase="generation",
            model=generation_model,
            context=generation_serialization_context,
            model_config=generation_model_config,
            backend_name=backend_name,
            isl=isl,
            osl=osl,
            stride=stride,
            workload_output_dir=workload_output_dir,
            graph_output_dir=graph_output_dir,
        )
    )
    if system:
        model_tag = model_path.replace("/", "__").replace(" ", "_")
        # MComm expands degenerate CustomAllReduce/P2P operations to a
        # two-rank flow, even when the model's parallel sizes are all one.
        participant_count = max(
            2,
            _required_gpu_count(context_serialization_context),
            _required_gpu_count(generation_serialization_context),
        )
        topology_path = export_minimal_aiconfigurator_topology(
            system=system,
            participant_count=participant_count,
            output_path=topology_output_dir / f"{model_tag}_{system}_minimal_topology.json",
        )
        print(f"[WorkloadGraphExtractor] minimal topology saved to: {topology_path}")
        paths.append(topology_path)
        serving_path = export_minimal_serving_config(
            model_config=generation_model_config,
            participant_count=participant_count,
            output_path=serving_output_dir / f"{model_tag}_{system}_serving_config.json",
        )
        print(f"[WorkloadGraphExtractor] serving config saved to: {serving_path}")
        paths.append(serving_path)
    return paths
