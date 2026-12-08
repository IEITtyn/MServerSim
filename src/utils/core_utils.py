from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

from src.utils.workload_graph_extractor import _extract_op_params, _op_name, _op_type
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
GRAPH_JSON_DIR = REPO_ROOT / "sim_projects" / "workload_configs"
GRAPH_PLOT_DIR = REPO_ROOT / "sim_projects" / "workload_dependency_graphs"
SIM_OUTPUT_DIR = Path(os.environ.get("MSERVER_SIM_OUTPUT_DIR", REPO_ROOT / "sim_projects" / "simulation_results"))
MS_TO_US = 1000.0


@dataclass(frozen=True)
class SimNode:
    node_id: str
    name: str
    op_class: str
    op_type: str
    simulator: str
    params: dict[str, Any]


@dataclass(frozen=True)
class ScheduledNode:
    node_id: str
    name: str
    op_class: str
    op_type: str
    duration_us: float
    global_start_us: float
    global_end_us: float
    simulator_name: str
    source: str
    predecessors: list[str]
    successors: list[str]


@dataclass(frozen=True)
class StepSimulationResult:
    phase: str
    executed_step: int
    step_start: int
    step_end: int
    repeat_count: int
    sequence_length: int
    node_count: int
    edge_count: int
    critical_path_us: float
    compute_work_us: float
    communication_work_us: float
    scheduled_nodes: list[ScheduledNode]


@dataclass(frozen=True)
class SimulationResult:
    input_json: str
    model_name: str
    phase: str
    isl: int
    osl: int
    stride: int
    logical_generation_steps: int
    executed_generation_steps: int
    simulated_steps: list[StepSimulationResult]
    total_critical_path_us: float
    input_token_throughput_tok_per_s: float | None
    output_token_throughput_tok_per_s: float | None
    mean_ttft_ms: float | None
    mean_tpot_ms: float | None


@dataclass(frozen=True)
class LiveSimNode:
    node_id: str
    name: str
    op_class: str
    op_type: str
    simulator: str
    params: dict[str, Any]
    op: object | None


@dataclass
class _RunningCompute:
    node_id: str
    start_time_ns: float
    end_time_ns: float
    result: Any


@dataclass(frozen=True)
class _TickEventRecord:
    category: str
    task_key: str
    text: str


@dataclass
class _TickLogBuffer:
    timestamp_ns: float | None = None
    started_records: dict[str, _TickEventRecord] | None = None
    ended_records: dict[str, _TickEventRecord] | None = None

    def __post_init__(self) -> None:
        if self.started_records is None:
            self.started_records = {}
        if self.ended_records is None:
            self.ended_records = {}


class _GraphBuilder:
    # graph_json 模式会先经过这里，把序列化的 op 记录恢复成可调度的 DAG。
    def __init__(self) -> None:
        self.next_id = 0
        self.nodes: dict[str, SimNode] = {}
        self.edges: set[tuple[str, str]] = set()

    def allocate(self, base_name: str) -> str:
        node_id = f"node_{self.next_id:04d}"
        self.next_id += 1
        return f"{node_id}:{base_name}"

    def add_node(
        self,
        *,
        name: str,
        op_class: str,
        op_type: str,
        simulator: str,
        params: dict[str, Any],
    ) -> str:
        node_id = self.allocate(name)
        self.nodes[node_id] = SimNode(
            node_id=node_id,
            name=name,
            op_class=op_class,
            op_type=op_type,
            simulator=simulator,
            params=params,
        )
        return node_id

    def add_edge(self, source: str, target: str) -> None:
        self.edges.add((source, target))


def _append_ops(builder: _GraphBuilder, ops: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    previous_exits: list[str] = []
    first_entries: list[str] = []

    for op in ops:
        entries, exits = _append_op(builder, op)
        if not first_entries:
            first_entries = list(entries)
        for prev in previous_exits:
            for entry in entries:
                builder.add_edge(prev, entry)
        previous_exits = list(exits)

    return first_entries, previous_exits


def _append_op(builder: _GraphBuilder, op: dict[str, Any]) -> tuple[list[str], list[str]]:
    name = str(op.get("name", "unknown_op"))
    op_class = str(op.get("class", "Unknown"))
    op_type = str(op.get("type", "compute"))
    simulator = str(op.get("simulator", "default"))
    params = dict(op.get("params") or {})
    if op_type == "communication" and "pass-through" in op:
        params["pass-through"] = op["pass-through"]
    if op_type == "fallback":
        # Reference workloads retain a compact fallback description in params
        # and the fully parameterized children at the op level.  The compute
        # adapter queries the former, so preserve the complete child tree.
        fallback_children = list(op.get("fallback") or params.get("fallback") or [])
        if fallback_children:
            params["fallback"] = [
                {
                    "op_name": str(child.get("name") or child.get("op_name") or "unknown_fallback_op"),
                    "op_class": str(child.get("class") or child.get("op_class") or "Unknown"),
                    "op_type": str(child.get("type") or child.get("op_type") or "compute"),
                    "params": dict(child.get("params") or {}),
                }
                for child in fallback_children
                if isinstance(child, dict)
            ]

    if op_class != "OverlapOp" and op_type != "overlap":
        node_id = builder.add_node(
            name=name,
            op_class=op_class,
            op_type=op_type,
            simulator=simulator,
            params=params,
        )
        return [node_id], [node_id]

    split_id = builder.add_node(
        name=f"{name}__split",
        op_class="OverlapBoundary",
        op_type="overlap_boundary",
        simulator=simulator,
        params={},
    )
    join_id = builder.add_node(
        name=f"{name}__join",
        op_class="OverlapBoundary",
        op_type="overlap_boundary",
        simulator=simulator,
        params={},
    )

    group_a = _inherit_scale_factor(
        list(op.get("group_a") or params.get("group_a") or []),
        params.get("scale_factor"),
    )
    group_b = _inherit_scale_factor(
        list(op.get("group_b") or params.get("group_b") or []),
        params.get("scale_factor"),
    )
    entries_a, exits_a = _append_ops(builder, group_a)
    entries_b, exits_b = _append_ops(builder, group_b)

    for entry in entries_a + entries_b:
        builder.add_edge(split_id, entry)
    for exit_node in exits_a + exits_b:
        builder.add_edge(exit_node, join_id)

    if not entries_a and not entries_b:
        builder.add_edge(split_id, join_id)

    return [split_id], [join_id]


def _inherit_scale_factor(ops: list[dict[str, Any]], scale_factor: Any) -> list[dict[str, Any]]:
    """Propagate an overlap container's layer repetition to flattened children."""
    try:
        scale = int(scale_factor)
    except (TypeError, ValueError):
        return ops
    if scale < 0:
        scale = 0
    inherited: list[dict[str, Any]] = []
    for op in ops:
        if not isinstance(op, dict):
            inherited.append(op)
            continue
        child = deepcopy(op)
        child_params = child.setdefault("params", {})
        if isinstance(child_params, dict):
            child_params.setdefault("scale_factor", scale)
        inherited.append(child)
    return inherited


def _emit_result(result: SimulationResult, output_path: Path, summary_label: str) -> Path:
    SIM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    total_critical_path_ms = result.total_critical_path_us / MS_TO_US

    print("[Core][Summary] ========================================")
    print(f"[Core][Summary] {summary_label}")
    print("[Core][Summary] output guide:")
    print("  metadata = whole-simulation context and step counts")
    print("  step header = current executed step and covered token range")
    print("  node_record = one operator's global timeline record")
    print("  step_summary = this step's aggregate timing/statistics on the global timeline")
    print("  total simulated time = sum of all executed steps' critical paths")
    print(
        "[Core][Summary] metadata: "
        f"model={result.model_name}, phase={result.phase}, isl={result.isl}, osl={result.osl}, "
        f"stride={result.stride}, logical_steps={result.logical_generation_steps}, "
        f"executed_steps={result.executed_generation_steps}"
    )
    for step in result.simulated_steps:
        if step.phase == "context":
            print(
                "[Core][Summary] "
                f"step {step.executed_step} (prefill): input_tokens={step.sequence_length}"
            )
        else:
            print(
                "[Core][Summary] step "
                f"{step.executed_step} (decode chunk): output_tokens={step.step_start}-{step.step_end}, "
                f"context_tokens={step.sequence_length}"
            )
        for node in step.scheduled_nodes:
            print(
                "  "
                f"node_record: {node.node_id} {_display_node_name(node.name)} [{node.op_type}/{node.op_class}] "
                f"global_start_us={node.global_start_us} global_end_us={node.global_end_us} "
                f"duration={node.duration_us}us "
                f"simulator={node.simulator_name} source={node.source} "
                f"preds={node.predecessors}"
            )
        step_global_start_us = min((node.global_start_us for node in step.scheduled_nodes), default=0.0)
        step_global_end_us = max((node.global_end_us for node in step.scheduled_nodes), default=0.0)
        print(
            "  "
            f"step_summary: repeat_count={step.repeat_count}, sequence_length={step.sequence_length}, "
            f"repeat_global_start_us={round(step_global_start_us, 3)}, "
            f"repeat_global_end_us={round(step_global_end_us, 3)}, "
            f"nodes={step.node_count}, edges={step.edge_count}, critical_path_us={step.critical_path_us}, "
            f"compute_work_us={step.compute_work_us}, communication_work_us={step.communication_work_us}"
        )
    print(
        "[Core][Summary] total simulated time: "
        f"{round(result.total_critical_path_us, 3)}us "
        f"({round(total_critical_path_ms, 3)}ms)"
    )
    print("[Core][Summary] final metrics:")
    print(f"  input token throughput (tok/s): {_format_optional_metric(result.input_token_throughput_tok_per_s)}")
    print(f"  output token throughput (tok/s): {_format_optional_metric(result.output_token_throughput_tok_per_s)}")
    print(f"  mean TTFT (ms): {_format_optional_metric(result.mean_ttft_ms)}")
    print(f"  mean TPOT (ms): {_format_optional_metric(result.mean_tpot_ms)}")
    print(f"[Core][Summary] simulation result saved to: {output_path}")
    print("[Core][Summary] ========================================")
    return output_path


def _format_optional_metric(value: float | None) -> str:
    if value is None:
        return "N/A"
    return str(round(value, 3))


def _dependency_context_from_step(step_record: dict[str, Any]) -> dict[str, Any]:
    return {
        "phase": str(step_record.get("phase", "generation")),
        "executed_step": int(step_record.get("executed_step", 0)),
        "step_start": int(step_record.get("step_start", 0)),
        "step_end": int(step_record.get("step_end", 0)),
        "repeat_count": int(step_record.get("repeat_count", 0)),
        "sequence_length": int(step_record.get("sequence_length", 0)),
    }


def _apply_global_time_offset(step_result: StepSimulationResult, *, offset_us: float) -> StepSimulationResult:
    return StepSimulationResult(
        phase=step_result.phase,
        executed_step=step_result.executed_step,
        step_start=step_result.step_start,
        step_end=step_result.step_end,
        repeat_count=step_result.repeat_count,
        sequence_length=step_result.sequence_length,
        node_count=step_result.node_count,
        edge_count=step_result.edge_count,
        critical_path_us=step_result.critical_path_us,
        compute_work_us=step_result.compute_work_us,
        communication_work_us=step_result.communication_work_us,
        scheduled_nodes=[
            ScheduledNode(
                node_id=node.node_id,
                name=node.name,
                op_class=node.op_class,
                op_type=node.op_type,
                duration_us=node.duration_us,
                global_start_us=round(node.global_start_us + offset_us, 3),
                global_end_us=round(node.global_end_us + offset_us, 3),
                simulator_name=node.simulator_name,
                source=node.source,
                predecessors=node.predecessors,
                successors=node.successors,
            )
            for node in step_result.scheduled_nodes
        ],
    )


def _print_running_state(
    *,
    step_record: dict[str, Any],
    current_time_ns: float,
    ended_records: list[_TickEventRecord],
    started_records: list[_TickEventRecord],
    running_compute: dict[str, _RunningCompute],
    nodes: dict[str, Any],
) -> None:
    running_lines: list[str] = []
    blocked_task_keys = {record.task_key for record in started_records}
    blocked_task_keys.update(record.task_key for record in ended_records)

    for node_id in sorted(running_compute):
        task_key = _node_task_key(node_id)
        if task_key in blocked_task_keys:
            continue
        item = running_compute[node_id]
        node = nodes[node_id]
        start_us = round(item.start_time_ns / 1_000.0, 3)
        end_us = round(item.end_time_ns / 1_000.0, 3)
        remaining_us = round(max(0.0, item.end_time_ns - current_time_ns) / 1_000.0, 3)
        running_lines.append(
            f"task={task_key} {_display_node_name(node.name)} [{node.op_type}/{node.op_class}] "
            f"event=running start={start_us}us end={end_us}us remaining={remaining_us}us "
            f"simulator={item.result.simulator_name} source={item.result.source}"
        )
    if not ended_records and not started_records and not running_lines:
        return

    current_time_us = round(current_time_ns / 1_000.0, 3)
    phase = str(step_record.get("phase", "generation"))
    if phase == "context":
        header = (
            "[Core][Simulation] "
            f"prefill step={int(step_record.get('executed_step', 0))} "
            f"input_tokens={int(step_record.get('sequence_length', 0))} "
            f"in-flight @ {current_time_us}us"
        )
    else:
        header = (
            "[Core][Simulation] "
            f"decode step={int(step_record.get('executed_step', 0))} "
            f"output_tokens={int(step_record.get('step_start', 0))}-{int(step_record.get('step_end', 0))} "
            f"context_tokens={int(step_record.get('sequence_length', 0))} "
            f"in-flight @ {current_time_us}us"
        )
    print(header)

    if ended_records:
        print("  ended_this_tick:")
        for record in ended_records:
            print(f"    {record.text}")

    if started_records:
        print("  started_this_tick:")
        for record in started_records:
            print(f"    {record.text}")

    if running_lines:
        print("  running_this_tick:")
        for line in running_lines:
            print(f"    {line}")


def _format_started_record(
    *,
    node: Any,
    current_time_ns: float,
    running_compute: _RunningCompute | None = None,
) -> str:
    start_us = round(current_time_ns / 1_000.0, 3)
    if running_compute is not None:
        end_us = round(running_compute.end_time_ns / 1_000.0, 3)
        return (
            f"task={_node_task_key(node.node_id)} {_display_node_name(node.name)} [{node.op_type}/{node.op_class}] "
            f"event=start start={start_us}us end={end_us}us "
            f"simulator={running_compute.result.simulator_name} source={running_compute.result.source}"
        )
    return (
        f"task={_node_task_key(node.node_id)} {_display_node_name(node.name)} "
        f"[{node.op_type}/{node.op_class}] event=start start={start_us}us"
    )


def _format_completed_record(
    *,
    node: Any,
    start_time_ns: float,
    end_time_ns: float,
    simulator_name: str,
    source: str,
) -> str:
    return (
        f"task={_node_task_key(node.node_id)} {_display_node_name(node.name)} "
        f"[{node.op_type}/{node.op_class}] "
        f"event=end start={round(start_time_ns / 1_000.0, 3)}us "
        f"end={round(end_time_ns / 1_000.0, 3)}us "
        f"simulator={simulator_name} source={source}"
    )


def _node_task_key(node_id: str) -> str:
    return node_id


def _display_node_name(name: str) -> str:
    if name.startswith("context_"):
        return f"prefill_{name[len('context_'):]}"
    if name.startswith("generation_"):
        return f"decode_{name[len('generation_'):]}"
    return name


def _build_live_generation_step_records(
    *,
    isl: int,
    osl: int,
    stride: int,
) -> list[dict[str, Any]]:
    logical_generation_steps = max(osl - 1, 0)
    records: list[dict[str, Any]] = []
    for chunk_index, step_offset in enumerate(range(0, logical_generation_steps, stride), start=1):
        repeat_count = min(stride, logical_generation_steps - step_offset)
        step_start = step_offset + 1
        records.append(
            {
                "phase": "generation",
                "executed_step": chunk_index,
                "step_start": step_start,
                "step_end": step_start + repeat_count - 1,
                "repeat_count": repeat_count,
                "sequence_length": isl + step_start,
            }
        )
    return records


def build_generation_step_records_from_metadata(
    *,
    isl: int,
    osl: int,
    stride: int,
    ops: list[dict[str, Any]] | None = None,
    phase: str = "generation",
) -> list[dict[str, Any]]:
    records = _build_live_generation_step_records(isl=isl, osl=osl, stride=stride)
    if not ops:
        return records
    return [
        {
            **record,
            "phase": phase,
            "ops": json.loads(json.dumps(ops)),
        }
        for record in records
    ]


def _append_live_ops(
    nodes: dict[str, LiveSimNode],
    edges: set[tuple[str, str]],
    ops: list[object],
    *,
    next_id: list[int],
) -> tuple[list[str], list[str]]:
    previous_exits: list[str] = []
    first_entries: list[str] = []
    for op in ops:
        entries, exits = _append_live_op(nodes, edges, op, next_id=next_id)
        if not first_entries:
            first_entries = list(entries)
        for prev in previous_exits:
            for entry in entries:
                edges.add((prev, entry))
        previous_exits = list(exits)
    return first_entries, previous_exits


def _append_live_op(
    nodes: dict[str, LiveSimNode],
    edges: set[tuple[str, str]],
    op: object,
    *,
    next_id: list[int],
) -> tuple[list[str], list[str]]:
    from aiconfigurator.sdk.operations.overlap import OverlapOp

    def allocate(base_name: str) -> str:
        node_id = f"node_{next_id[0]:04d}:{base_name}"
        next_id[0] += 1
        return node_id

    if isinstance(op, dict):
        node_name = str(op.get("op_name") or op.get("name") or "dict_op")
        node_id = allocate(node_name)
        nodes[node_id] = LiveSimNode(
            node_id=node_id,
            name=node_name,
            op_class=str(op.get("op_class") or op.get("class") or "DictOp"),
            op_type=str(op.get("op_type") or op.get("type") or "compute"),
            simulator="default",
            params={k: v for k, v in op.items() if k not in {"op_name", "op_class", "op_type", "name", "class", "type"}},
            op=op,
        )
        return [node_id], [node_id]

    if not isinstance(op, OverlapOp):
        node_id = allocate(_op_name(op))
        nodes[node_id] = LiveSimNode(
            node_id=node_id,
            name=_op_name(op),
            op_class=type(op).__name__,
            op_type=_op_type(op),
            simulator=str(getattr(op, "_mserversim_reference_simulator", "default")),
            params=_extract_op_params(op),
            op=op,
        )
        return [node_id], [node_id]

    split_id = allocate(f"{_op_name(op)}__split")
    join_id = allocate(f"{_op_name(op)}__join")
    nodes[split_id] = LiveSimNode(
        node_id=split_id,
        name=f"{_op_name(op)}__split",
        op_class="OverlapBoundary",
        op_type="overlap_boundary",
        simulator="default",
        params={},
        op=None,
    )
    nodes[join_id] = LiveSimNode(
        node_id=join_id,
        name=f"{_op_name(op)}__join",
        op_class="OverlapBoundary",
        op_type="overlap_boundary",
        simulator="default",
        params={},
        op=None,
    )

    entries_a, exits_a = _append_live_ops(nodes, edges, list(op._group_a), next_id=next_id)
    entries_b, exits_b = _append_live_ops(nodes, edges, list(op._group_b), next_id=next_id)
    for entry in entries_a + entries_b:
        edges.add((split_id, entry))
    for exit_node in exits_a + exits_b:
        edges.add((exit_node, join_id))
    if not entries_a and not entries_b:
        edges.add((split_id, join_id))
    return [split_id], [join_id]
