from __future__ import annotations

import json
import os
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.adapters.aiconfigurator_adapter import get_context_ops, get_generation_ops
from src.adapters.workload_adapter import (
    WorkloadAdapter,
    _load_default_simulation_config,
    get_default_generation_stride,
    get_default_request_lengths,
)
from src.utils.core_results import workload_metrics, write_core_results
from src.utils.core_utils import (
    SIM_OUTPUT_DIR,
    LiveSimNode,
    ScheduledNode,
    SimulationResult,
    StepSimulationResult,
    _GraphBuilder,
    _RunningCompute,
    _TickEventRecord,
    _TickLogBuffer,
    _append_live_ops,
    _append_ops,
    _apply_global_time_offset,
    _build_live_generation_step_records,
    build_generation_step_records_from_metadata,
    _dependency_context_from_step,
    _emit_result,
    _format_completed_record,
    _format_started_record,
    _node_task_key,
    _print_running_state,
)
from src.utils.path_utils import GRAPH_JSON_DIR, TOPOLOGY_CONFIG_DIR, resolve_repo_config_path
from src.utils.topology_builder import normalize_topology_payload


# ---------------------------------------------------------------------------
# Public entrypoints and main simulation flow
# 先把最常看的入口和核心调度路径放在前面，审阅时可以从这里顺着往下读：
# 1. simulate_graph_json / simulate_live_model
# 2. _simulate_step / _simulate_live_step
# 3. _simulate_event_driven_step
# 4. 图展开和工具函数


def _transient_simulation_run_suffix() -> str:
    """Return a per-process suffix for internal phase replay result files."""
    run_id = os.environ.get("MSERVER_SIM_RUN_ID", "").strip()
    if not run_id:
        return ""
    normalized = "".join(character if character.isalnum() else "_" for character in run_id)
    return f"_{normalized}" if normalized else ""
# ---------------------------------------------------------------------------


def _serving_pool_mcomm_kwargs(
    *,
    op_class: str,
    params: dict[str, Any],
    pp_size: int,
    pool_ranks: list[int] | tuple[int, ...] | None,
) -> dict[str, Any]:
    """Map a serving pool's ordered ranks to TP/EP and PP communication."""
    if not pool_ranks:
        return {}
    ranks = [int(rank) for rank in pool_ranks]
    if pp_size <= 1:
        return {"mcomm_participant_ranks": ranks}
    stage_width = max(
        int(params.get("moe_ep_size") or 0),
        int(params.get("tp_size") or 0),
        1,
    )
    groups = [ranks[start:start + stage_width] for start in range(0, len(ranks), stage_width)]
    groups = [group for group in groups if len(group) == stage_width]
    if not groups:
        return {"mcomm_participant_ranks": ranks}
    if op_class == "P2P":
        pairs = [
            [source, destination]
            for source_group, destination_group in zip(groups, groups[1:])
            for source, destination in zip(source_group, destination_group)
        ]
        return {
            "mcomm_rank_pairs": pairs,
            # The serialized P2P scale_factor aggregates PP-1 boundaries.
            "mcomm_payload_scale": 1.0 / max(len(groups) - 1, 1),
        }
    if op_class in {"CustomAllReduce", "MoEDispatch", "TrtLLMWideEPMoEDispatch"}:
        return {
            "mcomm_collective_rank_groups": groups,
            # Layer-scale communication is distributed over PP stages.
            "mcomm_payload_scale": 1.0 / len(groups),
        }
    return {"mcomm_participant_ranks": groups[0]}


@dataclass(frozen=True)
class _ReferenceRuntimeConfig:
    isl: int
    osl: int
    stride: int
    tp_size: int
    pp_size: int
    attention_dp_size: int
    moe_tp_size: int | None
    moe_ep_size: int | None
    phase_num_gpus: dict[str, int]
    mcomm_participant_ranks: tuple[int, ...] | None = None
    batch_size: int = 1
    beam_width: int = 1


def simulate_graph_json(graph_json_path: str | Path, *, topology_config: str | None = None) -> Path:
    path = Path(graph_json_path)
    payload = normalize_topology_payload(json.loads(path.read_text(encoding="utf-8")))
    # isl/osl come from one shared source (simulation_config.json), the same
    # values serving uses, so both modes query AIConfigurator with identical
    # token shapes and their results are comparable.  Explicit fields in the
    # workload json still win.
    resolved_isl, resolved_osl = _resolve_graph_json_request_lengths(payload)
    payload["isl"] = resolved_isl
    payload["osl"] = resolved_osl
    phase = str(payload.get("phase", "")).strip().lower()
    if phase == "generation":
        stride = get_default_generation_stride()
        logical_steps = max(resolved_osl - 1, 0)
        payload["stride"] = stride
        payload["logical_generation_steps"] = logical_steps
        payload["executed_generation_steps"] = (
            0 if logical_steps == 0 else (logical_steps + stride - 1) // stride
        )
    # Analytical inference consumes the serialized graph directly. Building an
    # AIC session here would make parameter interpretation depend on whether a
    # hardware performance database happened to be available.
    analytical = str(_load_default_simulation_config().get("compute_simulator", "aiconfigurator")).lower() == "analytical"
    live_graph_context = None if analytical else _load_graph_json_live_context(
        payload=payload,
        graph_json_path=path,
        topology_config=topology_config,
    )
    return _simulate_payload_sequence(
        payloads=[payload],
        write_summary=True,
        topology_config=topology_config,
        output_path=SIM_OUTPUT_DIR / f"{path.stem}_simulation.json",
        summary_label=f"simulated graph json: {path}",
        default_input_json=str(path),
        default_model_name=str(payload.get("model_name", "")),
        default_phase=str(payload.get("phase", "")),
        live_graph_context=live_graph_context,
    )


def _simulate_payload_sequence(
    *,
    write_summary: bool = False,
    payloads: list[dict[str, Any]],
    topology_config: str | None,
    output_path: Path,
    summary_label: str,
    default_input_json: str,
    default_model_name: str,
    default_phase: str,
    runtime_config: _ReferenceRuntimeConfig | None = None,
    live_graph_context: dict[str, Any] | None = None,
) -> Path:
    adapter = WorkloadAdapter.from_default_config()
    local_steps: list[StepSimulationResult] = []
    isl = 0
    osl = 0
    stride = 1
    logical_generation_steps = 0
    executed_generation_steps = 0
    input_json = default_input_json
    model_name = default_model_name
    phase = default_phase

    for payload in payloads:
        materialized_payload = _materialize_reference_payload(payload, runtime_config=runtime_config)
        payload_phase = str(materialized_payload.get("phase", "")).strip()
        live_context = _load_training_live_context(
            payload=materialized_payload,
            topology_config=topology_config,
        )
        executed_steps = _materialize_reference_executed_steps(materialized_payload)
        if payload_phase:
            for step in executed_steps:
                step.setdefault("phase", payload_phase)
        for step_record in executed_steps:
            if bool(step_record.get("use_live_aiconfigurator_context_ops")):
                if live_context is None:
                    raise ValueError(
                        "Step requests live AIConfigurator context ops, but the workload has no "
                        "aiconfigurator_live_context configuration."
                    )
                local_steps.append(
                    _simulate_training_live_step(
                        step_record=step_record,
                        ops=live_context["ops"],
                        adapter=adapter,
                        database=live_context["database"],
                        runtime_kwargs_factory=_training_context_runtime_kwargs_factory(
                            sequence_length=int(step_record.get("sequence_length", 0)),
                            system=live_context["system"],
                            topology_config=topology_config,
                        ),
                    )
                )
            elif live_graph_context is not None:
                # graph-json replay uses the same native AIConfigurator
                # PerfDatabase as serving, instead of AIConfigurator_supplement.
                local_steps.append(
                    _simulate_live_step(
                        step_record=step_record,
                        ops=live_graph_context["ops"],
                        adapter=adapter,
                        database=live_graph_context["database"],
                        runtime_kwargs_factory=_graph_json_live_runtime_kwargs_factory(
                            system=live_graph_context["system"],
                            topology_config=topology_config,
                            isl=live_graph_context["isl"],
                        ),
                    )
                )
            else:
                local_steps.append(
                    _simulate_step(
                        step_record,
                        adapter,
                        topology_config=topology_config,
                        runtime_config=runtime_config,
                    )
                )
        if not input_json:
            input_json = str(materialized_payload.get("input_json", ""))
        if not model_name:
            model_name = str(materialized_payload.get("model_name", ""))
        if not phase:
            phase = str(materialized_payload.get("phase", ""))
        isl = max(int(materialized_payload.get("isl", 0)), isl)
        osl = max(int(materialized_payload.get("osl", 0)), osl)
        stride = max(int(materialized_payload.get("stride", 1)), stride)
        logical_generation_steps += int(materialized_payload.get("logical_generation_steps", 0))
        executed_generation_steps += int(materialized_payload.get("executed_generation_steps", 0))

    simulated_steps: list[StepSimulationResult] = []
    cumulative_offset_us = 0.0
    for step in local_steps:
        simulated_steps.append(_apply_global_time_offset(step, offset_us=cumulative_offset_us))
        cumulative_offset_us += step.critical_path_us
    metrics = _build_serving_metrics(
        isl=isl,
        logical_generation_steps=logical_generation_steps,
        batch_size=runtime_config.batch_size if runtime_config is not None else 1,
        beam_width=runtime_config.beam_width if runtime_config is not None else 1,
        simulated_steps=simulated_steps,
    )
    result = SimulationResult(
        input_json=input_json,
        model_name=model_name,
        phase=phase,
        isl=isl,
        osl=osl,
        stride=stride,
        logical_generation_steps=logical_generation_steps,
        executed_generation_steps=executed_generation_steps,
        simulated_steps=simulated_steps,
        total_critical_path_us=round(sum(step.critical_path_us for step in simulated_steps), 3),
        input_token_throughput_tok_per_s=metrics["input_token_throughput_tok_per_s"],
        output_token_throughput_tok_per_s=metrics["output_token_throughput_tok_per_s"],
        mean_ttft_ms=metrics["mean_ttft_ms"],
        mean_tpot_ms=metrics["mean_tpot_ms"],
    )
    path = _emit_result(result, output_path, summary_label)
    # Internal serving replays must not publish a partial run summary.
    if write_summary:
        write_core_results(path, workload_metrics(result, payloads[0]))
    return path


def _load_training_live_context(
    *,
    payload: dict[str, Any],
    topology_config: str | None,
) -> dict[str, Any] | None:
    """Load the AIC inference context graph used as a training forward pass.

    AIC's B200 tables characterize inference kernels.  Training workload JSON
    may opt into this live context graph for its forward pass, while retaining
    explicitly modeled training-only work such as backward/recompute steps.
    """
    config = payload.get("aiconfigurator_live_context")
    if not isinstance(config, dict):
        return None

    # This graph supplies operator shapes for a derived training DAG.  Its AIC
    # system is a source database (currently B200), not the analytical target
    # chip.  The target system is injected only by WorkloadAdapter when it
    # evaluates compute timing, so topology gpu_type must not override it.
    resolved_system = str(config.get("system") or "b200_sxm")
    model_config = dict(payload.get("model_config") or {})
    context_ops, session = get_context_ops(
        model_path=str(config["model_path"]),
        system=resolved_system,
        backend_name=str(config.get("backend") or "trtllm"),
        backend_version=config.get("backend_version"),
        tp_size=int(model_config.get("tp_size", 1)),
        pp_size=int(model_config.get("pp_size", 1)),
        attention_dp_size=int(model_config.get("attention_dp_size", 1)),
        moe_tp_size=model_config.get("moe_tp_size"),
        moe_ep_size=model_config.get("moe_ep_size"),
        database_mode=str(config.get("database_mode") or "HYBRID"),
    )
    if bool(config.get("mcomm_moe_ep_alltoall")):
        # AIConfigurator's MoEDispatch class also represents TP/attention-DP
        # reductions.  DeepSeek training here uses the same ranks as an EP
        # group, so tag only these live dispatch objects for MComm's EP
        # token-routing AllToAll interpretation.
        for op in context_ops:
            if type(op).__name__ == "MoEDispatch":
                setattr(op, "_mcomm_collective", "expert_parallel_all_to_all")
                moe_tp_size = max(int(getattr(op, "_moe_tp_size", 1)), 1)
                moe_ep_size = max(int(getattr(op, "_moe_ep_size", 1)), 1)
                if moe_tp_size > 1:
                    setattr(
                        op,
                        "_mcomm_collective_rank_groups",
                        [
                            [moe_tp_rank * moe_ep_size + ep_rank for ep_rank in range(moe_ep_size)]
                            for moe_tp_rank in range(moe_tp_size)
                        ],
                    )
    return {
        "ops": _order_training_context_ops(
            context_ops,
            transformer_layer_only=bool(config.get("transformer_layer_only")),
        ),
        "database": session.database,
        "system": resolved_system,
    }


def _order_training_context_ops(
    context_ops: list[object],
    *,
    transformer_layer_only: bool,
) -> list[object]:
    """Place TP collectives at their Transformer sublayer dependencies.

    The inference model stores aggregate compute ops first and aggregate
    communications last for latency accounting.  A training DAG needs the
    logical order instead: the attention projection all-reduce precedes the
    MLP block, and the MLP all-reduce precedes the next-layer dependency.
    """
    by_name = {str(getattr(op, "_name", "")): op for op in context_ops}
    op_names = [str(getattr(op, "_name", "")) for op in context_ops]
    ordered_names = (
        "context_embedding",
        "context_embedding_ar",
        "context_add_norm_1",
        "context_qkv_gemm",
        "context_attention",
        "context_proj_gemm",
        "context_ar_1",
        "context_add_norm_2",
        "context_gate_ffn1_gemm",
        "context_act_gate",
        "context_ffn2_gemm",
        "context_ar_2",
        "context_logits_gemm",
        "context_p2p",
    )
    if transformer_layer_only and "context_mla_block" in op_names:
        # DeepSeek-V3's layer is MLA followed by its shared-expert and routed
        # MoE block.  The source list is already in dependency order.
        layer_names = {
            "context_add_norm_1", "context_mla_block", "context_add_norm_2",
            "context_shared_gate_up_gemm", "context_shared_act_gate",
            "context_shared_ffn2_gemm", "context_router_gemm",
            "context_moe_pre_dispatch", "context_moe", "context_moe_post_dispatch",
        }
        ordered = [op for op in context_ops if str(getattr(op, "_name", "")) in layer_names]
        for op in ordered:
            if hasattr(op, "_scale_factor"):
                setattr(op, "_scale_factor", 1)
        return ordered
    if transformer_layer_only and "context_mhc_pre" in op_names:
        # V4 contains two distinct attention objects with the same public
        # name.  Filter the source sequence instead of using a name map so
        # both stay in the training dependency graph.
        layer_names = {
            "context_mhc_pre", "context_attn_norm", "context_attention",
            "context_mhc_post", "context_ffn_norm", "context_shared_gate_up_gemm",
            "context_shared_act_gate", "context_shared_ffn2_gemm",
            "context_router_gemm", "context_moe_pre_dispatch", "context_moe",
            "context_moe_post_dispatch",
        }
        ordered = [op for op in context_ops if str(getattr(op, "_name", "")) in layer_names]
        for op in ordered:
            if hasattr(op, "_scale_factor"):
                setattr(op, "_scale_factor", 1)
        return ordered
    if transformer_layer_only:
        ordered_names = (
            "context_add_norm_1",
            "context_qkv_gemm",
            "context_attention",
            "context_proj_gemm",
            "context_ar_1",
            "context_add_norm_2",
            "context_gate_ffn1_gemm",
            "context_act_gate",
            "context_ffn2_gemm",
            "context_ar_2",
        )
    ordered = [by_name[name] for name in ordered_names if name in by_name]
    if transformer_layer_only:
        for op in ordered:
            if hasattr(op, "_scale_factor"):
                setattr(op, "_scale_factor", 1)
        return ordered
    ordered_ids = {id(op) for op in ordered}
    return [*ordered, *(op for op in context_ops if id(op) not in ordered_ids)]


def _training_context_runtime_kwargs_factory(
    *,
    sequence_length: int,
    system: str,
    topology_config: str | None,
) -> Any:
    def factory(*, node: LiveSimNode, step_record: dict[str, Any]) -> dict[str, Any]:
        if node.op_type == "overlap_boundary":
            return {}
        return {
            "x": max(sequence_length, 1),
            "batch_size": 1,
            "beam_width": 1,
            "s": max(sequence_length, 1),
            "prefix": 0,
            "gen_seq_imbalance_correction_scale": 1.0,
            "system": system,
            "topology_config": topology_config,
        }

    return factory


def simulate_live_model(
    *,
    model_path: str,
    system: str,
    backend_name: str = "trtllm",
    backend_version: str | None = None,
    tp_size: int = 1,
    pp_size: int = 1,
    attention_dp_size: int = 1,
    moe_tp_size: int | None = None,
    moe_ep_size: int | None = None,
    database_mode: str = "HYBRID",
    isl: int = 0,
    osl: int = 1,
    stride: int | None = None,
    batch_size: int = 1,
    beam_width: int = 1,
    context_reference_json: str | None = None,
    generation_reference_json: str | None = None,
    topology_config: str | None = None,
    mcomm_participant_ranks: list[int] | tuple[int, ...] | None = None,
    phase: str = "full",
) -> Path:
    if phase not in {"full", "context", "generation"}:
        raise ValueError("phase must be one of: full, context, generation")
    context_reference = _load_reference_workload_metadata(context_reference_json)
    generation_reference = _load_reference_workload_metadata(generation_reference_json)
    resolved_isl = _resolve_reference_workload_int(
        cli_value=isl,
        context_reference=context_reference,
        generation_reference=generation_reference,
        field_name="isl",
        default=0,
    )
    resolved_osl = _resolve_reference_workload_int(
        cli_value=osl,
        generation_reference=generation_reference,
        field_name="osl",
        default=1,
    )
    resolved_stride = _resolve_reference_workload_int(
        cli_value=stride,
        generation_reference=generation_reference,
        field_name="stride",
        default=get_default_generation_stride(),
        cli_value_is_explicit=stride is not None,
    )
    if str(_load_default_simulation_config().get("compute_simulator", "aiconfigurator")).lower() == "analytical":
        if not (context_reference and generation_reference):
            raise ValueError("Analytical serving requires built context and generation reference JSON inputs.")
        print("[Core][Analytical] Replaying built reference JSON directly; no live AIC timing session.")
        return _simulate_reference_pair(
            context_reference=context_reference,
            generation_reference=generation_reference,
            model_path=model_path,
            topology_config=topology_config,
            phase=phase,
            runtime_config=_build_reference_runtime_config(
                isl=resolved_isl, osl=resolved_osl, stride=resolved_stride,
                tp_size=tp_size, pp_size=pp_size, attention_dp_size=attention_dp_size,
                moe_tp_size=moe_tp_size, moe_ep_size=moe_ep_size,
                batch_size=batch_size, beam_width=beam_width,
                mcomm_participant_ranks=mcomm_participant_ranks,
            ),
        )
    resolved_system = _resolve_live_system_from_topology(
        system=system,
        topology_config=topology_config,
    )
    live_failure: Exception | None = None
    try:
        # PD 仿真：同一条请求先跑 context/prefill，再跑 generation/decode。
        context_ops, aic_session = get_context_ops(
            model_path=model_path,
            system=resolved_system,
            backend_name=backend_name,
            backend_version=backend_version,
            tp_size=tp_size,
            pp_size=pp_size,
            attention_dp_size=attention_dp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            database_mode=database_mode,
            context_reference_json=context_reference_json,
        )
        generation_ops = get_generation_ops(
            model=aic_session.model,
            generation_reference_json=generation_reference_json,
        )
    except Exception as exc:
        live_failure = exc
        if not (context_reference and generation_reference):
            raise
        print(
            "[Core][Fallback] live AIC session build failed; "
            "falling back to reference-json replay with AIConfigurator_supplement where needed."
        )
        print(f"[Core][Fallback] reason: {exc}")
        return _simulate_reference_pair(
            context_reference=context_reference,
            generation_reference=generation_reference,
            model_path=model_path,
            topology_config=topology_config,
            phase=phase,
            runtime_config=_build_reference_runtime_config(
                isl=resolved_isl,
                osl=resolved_osl,
                stride=resolved_stride,
                tp_size=tp_size,
                pp_size=pp_size,
                attention_dp_size=attention_dp_size,
                moe_tp_size=moe_tp_size,
                moe_ep_size=moe_ep_size,
                batch_size=batch_size,
                beam_width=beam_width,
                mcomm_participant_ranks=mcomm_participant_ranks,
            ),
        )

    adapter = WorkloadAdapter.from_default_config()
    context_step_record = _build_live_context_step_record(isl=resolved_isl)
    generation_step_records = _build_live_generation_step_records(
        isl=resolved_isl,
        osl=resolved_osl,
        stride=resolved_stride,
    )

    def runtime_kwargs_factory(*, node: LiveSimNode, step_record: dict[str, Any]) -> dict[str, Any]:
        if node.op_type == "overlap_boundary":
            return {}
        phase = str(step_record.get("phase", "generation"))
        # Per-GPU token count: in an attention-data-parallel (attention_dp_size > 1)
        # deployment the live model runs `attention_dp_size` independent replicas of
        # the per-GPU workload.  Every single-GPU compute / MoE / dispatch op expects
        # the per-replica share of tokens, while the MoE compute op internally scales
        # `x` by attention_dp_size to recover the total token count (and the MLA ops
        # are keyed on the total `batch_size`, passed separately below).  Feeding the
        # full batch aggregate here would over-count tokens by attention_dp_size.
        per_gpu_x = max(
            (batch_size * beam_width * (resolved_isl if phase == "context" else 1))
            // attention_dp_size,
            1,
        )
        runtime_kwargs = {
            "x": per_gpu_x,
            "global_token_count": batch_size * beam_width * (resolved_isl if phase == "context" else 1),
            "global_request_count": batch_size,
            "attention_dp_input_scope": "local",
            # MLA / attention ops consume `batch_size` directly and model the
            # per-replica (per-GPU) sequence count, so pass the per-GPU share
            # rather than the full attention-dp aggregate.
            "batch_size": max(batch_size // attention_dp_size, 1),
            "beam_width": beam_width,
            "s": int(step_record["sequence_length"]),
            "prefix": 0 if phase == "context" else None,
            "gen_seq_imbalance_correction_scale": 1.0,
            "system": resolved_system,
            "topology_config": topology_config,
        }
        runtime_kwargs.update(_serving_pool_mcomm_kwargs(
            op_class=node.op_class,
            params=node.params,
            pp_size=pp_size,
            pool_ranks=mcomm_participant_ranks,
        ))
        return runtime_kwargs

    local_steps = []
    if phase in {"full", "context"}:
        local_steps.append(
            _simulate_live_step(
                step_record=context_step_record,
                ops=context_ops,
                adapter=adapter,
                database=aic_session.database,
                runtime_kwargs_factory=runtime_kwargs_factory,
            )
        )
    if phase in {"full", "generation"}:
        local_steps.extend(
            _simulate_live_step(
                step_record=step_record,
                ops=generation_ops,
                adapter=adapter,
                database=aic_session.database,
                runtime_kwargs_factory=runtime_kwargs_factory,
            )
            for step_record in generation_step_records
        )
    simulated_steps: list[StepSimulationResult] = []
    cumulative_offset_us = 0.0
    for step in local_steps:
        simulated_steps.append(_apply_global_time_offset(step, offset_us=cumulative_offset_us))
        cumulative_offset_us += step.critical_path_us
    metrics = _build_serving_metrics(
        isl=resolved_isl,
        logical_generation_steps=max(resolved_osl - 1, 0) if phase in {"full", "generation"} else 0,
        batch_size=batch_size,
        beam_width=beam_width,
        simulated_steps=simulated_steps,
    )
    result = SimulationResult(
        input_json="",
        model_name=model_path,
        phase=phase,
        isl=resolved_isl,
        osl=resolved_osl,
        stride=resolved_stride,
        logical_generation_steps=max(resolved_osl - 1, 0) if phase in {"full", "generation"} else 0,
        executed_generation_steps=len(generation_step_records) if phase in {"full", "generation"} else 0,
        simulated_steps=simulated_steps,
        total_critical_path_us=round(sum(step.critical_path_us for step in simulated_steps), 3),
        input_token_throughput_tok_per_s=metrics["input_token_throughput_tok_per_s"],
        output_token_throughput_tok_per_s=metrics["output_token_throughput_tok_per_s"],
        mean_ttft_ms=metrics["mean_ttft_ms"],
        mean_tpot_ms=metrics["mean_tpot_ms"],
    )
    output_suffix = (
        ""
        if phase == "full"
        else f"_{phase}_bs{batch_size}_isl{resolved_isl}_osl{resolved_osl}"
    )
    output_path = SIM_OUTPUT_DIR / (
        f"{model_path.replace('/', '__').replace(' ', '_')}{output_suffix}"
        f"{_transient_simulation_run_suffix()}_live_simulation.json"
    )
    return _emit_result(
        result,
        output_path,
        (
            f"simulated live model ({phase} flow): model={model_path}, system={resolved_system}, backend={backend_name}, "
            f"version={aic_session.backend_version}"
        ),
    )


def _simulate_reference_pair(
    *,
    context_reference: dict[str, Any],
    generation_reference: dict[str, Any],
    model_path: str,
    topology_config: str | None,
    phase: str = "full",
    runtime_config: _ReferenceRuntimeConfig | None = None,
) -> Path:
    model_tag = model_path.replace("/", "__").replace(" ", "_")
    output_suffix = (
        ""
        if phase == "full"
        else f"_{phase}_bs{runtime_config.batch_size if runtime_config else 1}_"
        f"isl{runtime_config.isl if runtime_config else 0}_osl{runtime_config.osl if runtime_config else 0}"
    )
    output_path = SIM_OUTPUT_DIR / (
        f"{model_tag}{output_suffix}{_transient_simulation_run_suffix()}_live_simulation.json"
    )
    payloads = [context_reference, generation_reference]
    if phase == "context":
        payloads = [context_reference]
    elif phase == "generation":
        payloads = [generation_reference]
    return _simulate_payload_sequence(
        payloads=payloads,
        topology_config=topology_config,
        output_path=output_path,
        summary_label=f"simulated reference replay (PD flow): model={model_path}",
        default_input_json="",
        default_model_name=model_path,
        default_phase=phase,
        runtime_config=runtime_config,
    )


def _load_reference_workload_metadata(reference_json: str | None) -> dict[str, Any] | None:
    if not reference_json:
        return None
    path = resolve_repo_config_path(reference_json, default_dir=GRAPH_JSON_DIR)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Reference json must contain an object at the top level: {path}")
    return payload


def _materialize_reference_payload(
    payload: dict[str, Any],
    *,
    runtime_config: _ReferenceRuntimeConfig | None,
) -> dict[str, Any]:
    materialized = deepcopy(payload)
    phase = str(materialized.get("phase", "")).strip().lower()
    if "ops_template" in materialized:
        # Serving-transition communications are displayed in build artifacts,
        # but their P/D endpoints and traffic are constructed by the serving
        # scheduler rather than replayed as a context-model DAG node.
        materialized["ops_template"] = [
            op
            for op in list(materialized.get("ops_template") or [])
            if str(dict(op).get("scope") or "") != "serving_transition"
        ]
        materialized["ops_template"] = _apply_model_config_to_ops_template(
            list(materialized.get("ops_template") or []),
            model_config=dict(materialized.get("model_config") or {}),
        )

    if runtime_config is not None:
        materialized["isl"] = runtime_config.isl
        materialized["stride"] = runtime_config.stride
        if phase == "context":
            materialized["osl"] = 1
            materialized["logical_generation_steps"] = 0
            materialized["executed_generation_steps"] = 1
            if "ops_template" in materialized:
                materialized["ops_template"] = _inject_runtime_params_into_ops_template(
                    list(materialized.get("ops_template") or []),
                    runtime_config=runtime_config,
                    phase="context",
                )
        elif phase == "generation":
            materialized["osl"] = runtime_config.osl
            logical_generation_steps = max(runtime_config.osl - 1, 0)
            materialized["logical_generation_steps"] = logical_generation_steps
            materialized["executed_generation_steps"] = (
                0 if logical_generation_steps == 0 else (logical_generation_steps + runtime_config.stride - 1) // runtime_config.stride
            )
            if "ops_template" in materialized:
                materialized["ops_template"] = _inject_runtime_params_into_ops_template(
                    list(materialized.get("ops_template") or []),
                    runtime_config=runtime_config,
                    phase="generation",
                )
    return materialized


def _apply_model_config_to_ops_template(
    ops_template: list[dict[str, Any]],
    *,
    model_config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Apply root workload settings to every replayed operator parameter tree.

    ``ops_template`` is a snapshot expanded during ``build``.  The root
    ``model_config`` is the caller-controlled source of truth when replaying
    that snapshot, so its values override same-named operator parameters.
    """
    return [_apply_model_config_to_op(op, model_config=model_config) for op in ops_template]


def _apply_model_config_to_op(op: dict[str, Any], *, model_config: dict[str, Any]) -> dict[str, Any]:
    overridden = deepcopy(op)
    params = overridden.setdefault("params", {})
    if not isinstance(params, dict):
        return overridden

    quant_fields = {"gemm_quant_mode", "moe_quant_mode", "fmha_quant_mode", "kvcache_quant_mode", "comm_quant_mode"}
    # Quantization settings belong only to operators that consume them.
    # Injecting GEMM precision into every leaf changes Attention compute dtype.
    params.update({k: v for k, v in model_config.items() if k not in quant_fields or k in params})
    op_class = str(overridden.get("class") or overridden.get("op_class") or params.get("op_class") or "")
    if op_class in {"ContextMLA", "GenerationMLA", "MLAModule", "ContextAttention", "GenerationAttention"}:
        compute_dtype = model_config.get("attention_compute_dtype") or model_config.get("fmha_quant_mode")
        if compute_dtype:
            params["attention_compute_dtype"] = compute_dtype
        if "kv_cache_dtype" in params and model_config.get("kvcache_quant_mode"):
            params["kv_cache_dtype"] = model_config["kvcache_quant_mode"]
    if op_class == "GEMM" and "gemm_quant_mode" in model_config:
        params["quant_mode"] = model_config["gemm_quant_mode"]
    elif op_class == "MLABmm" and "gemm_quant_mode" in model_config:
        # Match the native DeepSeek builder: BF16 projections use BF16 BMM,
        # other projection modes use FP8 BMM. The supplement's legacy CSV
        # key is the model GEMM mode, so preserve that separately too.
        params["gemm_quant_mode"] = model_config["gemm_quant_mode"]
        params["quant_mode"] = "bfloat16" if model_config["gemm_quant_mode"] == "bfloat16" else "fp8"
    elif op_class == "MoE" and "moe_quant_mode" in model_config:
        params["quant_mode"] = model_config["moe_quant_mode"]
    # Named mixed-precision leaves take precedence over model-wide defaults,
    # including serialized fallback/overlap children (which use op_name).
    op_name = overridden.get("name") or overridden.get("op_name")
    precision = model_config.get("operator_quantization", {}).get(op_name)
    if precision is not None:
        params["quant_mode"] = precision

    for container in (overridden, params):
        primary = container.get("primary")
        if isinstance(primary, dict):
            container["primary"] = _apply_model_config_to_op(primary, model_config=model_config)
        for key in ("fallback", "group_a", "group_b"):
            children = container.get(key)
            if isinstance(children, list):
                container[key] = [
                    _apply_model_config_to_op(child, model_config=model_config)
                    if isinstance(child, dict)
                    else child
                    for child in children
                ]
    return overridden


def _materialize_reference_executed_steps(payload: dict[str, Any]) -> list[dict[str, Any]]:
    phase = str(payload.get("phase", "")).strip().lower()
    if phase == "context" and "ops_template" in payload:
        return [
            {
                "phase": "context",
                "executed_step": 1,
                "step_start": 0,
                "step_end": 0,
                "repeat_count": 1,
                "sequence_length": int(payload.get("isl", 0)),
                "ops": list(payload.get("ops_template") or []),
            }
        ]
    if phase == "generation" and "ops_template" in payload:
        return build_generation_step_records_from_metadata(
            isl=int(payload.get("isl", 0)),
            osl=int(payload.get("osl", 1)),
            stride=max(int(payload.get("stride", 32)), 1),
            ops=list(payload.get("ops_template") or []),
            phase="generation",
        )
    return [dict(step) for step in list(payload.get("executed_steps") or [])]


def _build_reference_runtime_config(
    *,
    isl: int,
    osl: int,
    stride: int,
    tp_size: int,
    pp_size: int,
    attention_dp_size: int,
    moe_tp_size: int | None,
    moe_ep_size: int | None,
    phase_num_gpus: dict[str, int] | None = None,
    batch_size: int = 1,
    beam_width: int = 1,
    mcomm_participant_ranks: list[int] | tuple[int, ...] | None = None,
) -> _ReferenceRuntimeConfig:
    # tp_size is already the actual attention TP width, not TP * ADP.
    resolved_attention_tp_size = max(tp_size, 1)
    resolved_moe_ep_size = max(int(moe_ep_size or 1), 1)
    resolved_moe_tp_size = max(int(moe_tp_size or resolved_attention_tp_size), 1)
    default_num_gpus = max(
        resolved_attention_tp_size * max(attention_dp_size, 1),
        resolved_moe_tp_size * resolved_moe_ep_size,
        1,
    )
    return _ReferenceRuntimeConfig(
        isl=isl,
        osl=osl,
        stride=max(stride, 1),
        tp_size=max(tp_size, 1),
        pp_size=max(pp_size, 1),
        attention_dp_size=max(attention_dp_size, 1),
        moe_tp_size=resolved_moe_tp_size,
        moe_ep_size=resolved_moe_ep_size,
        phase_num_gpus=phase_num_gpus or {"context": default_num_gpus, "generation": default_num_gpus},
        mcomm_participant_ranks=(tuple(int(rank) for rank in mcomm_participant_ranks) if mcomm_participant_ranks else None),
        batch_size=max(batch_size, 1),
        beam_width=max(beam_width, 1),
    )


def _inject_runtime_params_into_ops_template(
    ops_template: list[dict[str, Any]],
    *,
    runtime_config: _ReferenceRuntimeConfig,
    phase: str,
) -> list[dict[str, Any]]:
    return [
        _inject_runtime_params_into_op(op, runtime_config=runtime_config, phase=phase)
        for op in ops_template
    ]


def _inject_runtime_params_into_op(
    op: dict[str, Any],
    *,
    runtime_config: _ReferenceRuntimeConfig,
    phase: str,
) -> dict[str, Any]:
    injected = deepcopy(op)
    params = injected.setdefault("params", {})
    if isinstance(params, dict):
        params["pp_size"] = runtime_config.pp_size
        params["attention_dp_size"] = runtime_config.attention_dp_size
        params["tp_size"] = runtime_config.tp_size
        params["attention_tp_size"] = max(runtime_config.tp_size, 1)
        params["moe_ep_size"] = runtime_config.moe_ep_size
        params["moe_tp_size"] = runtime_config.moe_tp_size
        params["num_gpus"] = max(runtime_config.phase_num_gpus.get(phase, 1), 1)
        # A serialized MoEDispatch is ambiguous: it may model a local
        # attention-DP reduction or EP token routing.  In a workload with an
        # actual EP dimension, its pre/post dispatch pair routes tokens across
        # the expert ranks, so MComm must build an EP AllToAll plan.  Do this
        # during runtime materialization rather than changing the immutable
        # workload JSON, and leave EP=1 paths untouched.
        if str(injected.get("class") or "") == "MoEDispatch" and max(int(runtime_config.moe_ep_size or 1), 1) > 1:
            params["mcomm_collective"] = "expert_parallel_all_to_all"

    primary = injected.get("primary")
    if isinstance(primary, dict):
        injected["primary"] = _inject_runtime_params_into_op(primary, runtime_config=runtime_config, phase=phase)
    for key in ("fallback", "group_a", "group_b"):
        children = []
        for child in list(injected.get(key) or []):
            if isinstance(child, dict):
                children.append(_inject_runtime_params_into_op(child, runtime_config=runtime_config, phase=phase))
            else:
                children.append(child)
        if children:
            injected[key] = children
    return injected


def _resolve_reference_workload_int(
    *,
    cli_value: int | None,
    generation_reference: dict[str, Any] | None,
    context_reference: dict[str, Any] | None = None,
    field_name: str,
    default: int,
    cli_value_is_explicit: bool = False,
) -> int:
    if cli_value_is_explicit and cli_value is not None:
        return int(cli_value)
    if cli_value is not None and int(cli_value) != int(default):
        return int(cli_value)
    priority = (context_reference, generation_reference) if field_name == "isl" else (generation_reference,)
    for reference in priority:
        if not reference:
            continue
        value = reference.get(field_name)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid {field_name!r} value in reference json: {value!r}") from None
    if cli_value is not None:
        return int(cli_value)
    return int(default)


def _resolve_graph_json_request_lengths(payload: dict[str, Any]) -> tuple[int, int]:
    """Resolve the shared isl/osl for a graph-json replay.

    Priority: explicit workload-json fields > simulation_config.json (the same
    shared source serving falls back to) > single-token defaults.  Keeping the
    resolution in one place ensures the live AIConfigurator query shapes and
    the reported result metadata agree with serving.
    """
    configured_isl, configured_osl = get_default_request_lengths()

    def _resolve(explicit: Any, configured: int | None, field_name: str) -> int:
        if explicit is None:
            return configured if configured is not None else 1
        try:
            value = int(explicit)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"workload json {field_name} must be an integer") from exc
        if value < 1:
            raise ValueError(f"workload json {field_name} must be a positive integer")
        return value

    return (
        _resolve(payload.get("isl"), configured_isl, "isl"),
        _resolve(payload.get("osl"), configured_osl, "osl"),
    )


def _load_graph_json_live_context(
    *,
    payload: dict[str, Any],
    graph_json_path: Path,
    topology_config: str | None,
) -> dict[str, Any] | None:
    """Rebuild a native AIConfigurator session for single-workload graph-json replay.

    Serving already replays the same workload JSON as ``context_reference_json``
    against a live PerfDatabase.  A graph-json replay can use that same database
    instead of AIConfigurator_supplement, whose on-disk measurements only cover
    the supernode platform.  Any failure falls back to the serialized replay path so
    existing workloads keep their previous behaviour.
    """
    model_path = str(payload.get("model_name") or "").strip()
    phase = str(payload.get("phase", "")).strip().lower()
    if not model_path or phase not in {"context", "generation"} or "ops_template" not in payload:
        return None

    model_config = dict(payload.get("model_config") or {})
    resolved_isl, resolved_osl = _resolve_graph_json_request_lengths(payload)
    try:
        resolved_system = _resolve_live_system_from_topology(
            system="", topology_config=topology_config
        )
        if not resolved_system:
            raise ValueError(
                "No gpu_type in topology-config; cannot resolve an AIConfigurator system "
                "for graph-json replay."
            )
        context_ops, session = get_context_ops(
            model_path=model_path,
            system=resolved_system,
            backend_name=str(payload.get("backend") or "trtllm"),
            tp_size=int(model_config.get("tp_size", 1) or 1),
            pp_size=int(model_config.get("pp_size", 1) or 1),
            attention_dp_size=int(model_config.get("attention_dp_size", 1) or 1),
            moe_tp_size=model_config.get("moe_tp_size"),
            moe_ep_size=model_config.get("moe_ep_size"),
            database_mode="HYBRID",
            context_reference_json=str(graph_json_path) if phase == "context" else None,
        )
        ops = (
            context_ops
            if phase == "context"
            else get_generation_ops(
                model=session.model,
                generation_reference_json=str(graph_json_path),
            )
        )
    except Exception as exc:
        print(
            "[Core][Fallback] graph-json live AIConfigurator session build failed; "
            "replaying serialized ops with AIConfigurator_supplement where needed."
        )
        print(f"[Core][Fallback] reason: {exc}")
        return None

    return {
        "ops": ops,
        "database": session.database,
        "system": resolved_system,
        "isl": resolved_isl,
        "osl": resolved_osl,
    }


def _graph_json_live_runtime_kwargs_factory(
    *,
    system: str,
    topology_config: str | None,
    isl: int,
) -> Any:
    """Provide the runtime arguments required by native op.query(...) calls."""
    def factory(*, node: LiveSimNode, step_record: dict[str, Any]) -> dict[str, Any]:
        if node.op_type == "overlap_boundary":
            return {}
        phase = str(step_record.get("phase", "context"))
        return {
            "x": max(isl if phase == "context" else 1, 1),
            "batch_size": 1,
            "beam_width": 1,
            "s": int(step_record.get("sequence_length", isl)),
            "prefix": 0 if phase == "context" else None,
            "gen_seq_imbalance_correction_scale": 1.0,
            "system": system,
            "topology_config": topology_config,
        }
    return factory


def _resolve_live_system_from_topology(*, system: str, topology_config: str | None) -> str:
    """在 live sim 开始前，优先从 topology-config 推导本次 session 要使用的 system。

    规则：
    - 如果没有 topology-config，继续使用 CLI `--system`
    - 如果 topology 顶层配置了 `gpu_type`，直接覆盖 `--system`
    - 如果顶层没配，但所有计算卡节点都指向同一个 `gpu_type`，也用它覆盖 `--system`
    - 如果节点里出现多个不同 `gpu_type`，当前不支持 mixed-card live workload 生成，直接报错
    """
    if not topology_config:
        return system

    path = _resolve_topology_config_path(topology_config)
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
        return system
    if len(node_gpu_types) > 1:
        raise ValueError(
            "Mixed gpu_type values in topology-config are not supported for live workload generation: "
            f"{sorted(node_gpu_types)}"
        )
    return next(iter(node_gpu_types))


def _resolve_topology_config_path(topology_config: str) -> Path:
    """把 CLI 传入的 topology-config 解析成真实文件路径。"""
    return resolve_repo_config_path(topology_config, default_dir=TOPOLOGY_CONFIG_DIR)


def _build_serving_metrics(
    *,
    isl: int,
    logical_generation_steps: int,
    batch_size: int,
    beam_width: int,
    simulated_steps: list[StepSimulationResult],
) -> dict[str, float]:
    """基于 step 级结果，计算 serving 指标。"""
    prefill_time_us = next((step.critical_path_us for step in simulated_steps if step.phase == "context"), 0.0)
    decode_steps = [step for step in simulated_steps if step.phase != "context"]
    decode_time_us = sum(step.critical_path_us for step in decode_steps)
    parallel_requests = max(int(batch_size), 1) * max(int(beam_width), 1)

    input_tok_per_s: float | None = (
        isl * parallel_requests * 1_000_000.0 / prefill_time_us if prefill_time_us > 0 else None
    )
    output_tok_per_s: float | None = (
        logical_generation_steps * parallel_requests * 1_000_000.0 / decode_time_us
        if decode_time_us > 0 and logical_generation_steps > 0
        else None
    )
    mean_ttft_ms: float | None = (
        prefill_time_us / 1000.0 if prefill_time_us > 0 else None
    )
    mean_tpot_ms: float | None = (
        decode_time_us / logical_generation_steps / 1000.0 if decode_time_us > 0 and logical_generation_steps > 0 else None
    )
    return {
        "input_token_throughput_tok_per_s": round(input_tok_per_s, 3) if input_tok_per_s is not None else None,
        "output_token_throughput_tok_per_s": round(output_tok_per_s, 3) if output_tok_per_s is not None else None,
        "mean_ttft_ms": round(mean_ttft_ms, 3) if mean_ttft_ms is not None else None,
        "mean_tpot_ms": round(mean_tpot_ms, 3) if mean_tpot_ms is not None else None,
    }


def resolve_graph_json_path(graph_json: str | None = None, model_path: str | None = None) -> Path:
    if graph_json:
        return Path(graph_json)
    if model_path:
        model_tag = model_path.replace("/", "__").replace(" ", "_")
        return GRAPH_JSON_DIR / f"{model_tag}_generation_ops.json"
    raise ValueError("Either graph_json or model_path must be provided.")


def _simulate_step(
    step_record: dict[str, Any],
    adapter: WorkloadAdapter,
    *,
    topology_config: str | None = None,
    runtime_config: _ReferenceRuntimeConfig | None = None,
) -> StepSimulationResult:
    # graph_json 模式先把序列化后的 op 记录恢复成 DAG，再交给统一事件循环执行。
    builder = _GraphBuilder()
    _append_ops(builder, list(step_record.get("ops") or []))
    phase = str(step_record.get("phase", "generation"))

    def runtime_kwargs_factory(*, node, step_record):
        kwargs = {"topology_config": topology_config}
        if runtime_config is None:
            return kwargs
        batch = runtime_config.batch_size
        if node.op_type in {"compute", "fallback"}:
            # Compute formulas consume one attention-DP rank's requests.
            # MoE restores the group token count internally before EP sharding.
            # Round up to model the busiest rank when batch is not divisible.
            batch = (batch + runtime_config.attention_dp_size - 1) // runtime_config.attention_dp_size
            kwargs["attention_dp_input_scope"] = "local"
        # Communication retains aggregate x: its adapter already distributes
        # EP payload across attention-DP ranks. Dividing here would do it twice.
        kwargs.update(
            x=max(batch * (runtime_config.isl if phase == "context" else runtime_config.beam_width), 1),
            batch_size=batch,
            global_token_count=runtime_config.batch_size * (runtime_config.isl if phase == "context" else runtime_config.beam_width),
            global_request_count=runtime_config.batch_size,
            beam_width=runtime_config.beam_width,
            s=int(step_record.get("sequence_length", 0)),
            prefix=0 if phase == "context" else None,
        )
        if runtime_config.mcomm_participant_ranks:
            kwargs["mcomm_participant_ranks"] = list(runtime_config.mcomm_participant_ranks)
        kwargs.update(_serving_pool_mcomm_kwargs(
            op_class=node.op_class, params=node.params, pp_size=runtime_config.pp_size,
            pool_ranks=runtime_config.mcomm_participant_ranks,
        ))
        return kwargs

    return _simulate_event_driven_step(
        nodes=builder.nodes,
        edges=builder.edges,
        step_record=step_record,
        adapter=adapter,
        database=None,
        runtime_kwargs_factory=runtime_kwargs_factory,
    )


def _simulate_live_step(
    *,
    step_record: dict[str, Any],
    ops: list[object],
    adapter: WorkloadAdapter,
    database: object,
    runtime_kwargs_factory: Any,
) -> StepSimulationResult:
    # live 模式直接从 AIConfigurator 的 op 对象构图，但后续调度路径和 graph_json 模式一致。
    nodes: dict[str, LiveSimNode] = {}
    edges: set[tuple[str, str]] = set()
    _append_live_ops(nodes, edges, ops, next_id=[0])
    return _simulate_event_driven_step(
        nodes=nodes,
        edges=edges,
        step_record=step_record,
        adapter=adapter,
        database=database,
        runtime_kwargs_factory=runtime_kwargs_factory,
    )


def _simulate_training_live_step(
    *,
    step_record: dict[str, Any],
    ops: list[object],
    adapter: WorkloadAdapter,
    database: object,
    runtime_kwargs_factory: Any,
) -> StepSimulationResult:
    """Append serialized training-backward nodes after live AIC forward ops."""
    nodes: dict[str, LiveSimNode | Any] = {}
    edges: set[tuple[str, str]] = set()
    next_id = [0]
    _entries, forward_exits = _append_live_ops(nodes, edges, ops, next_id=next_id)
    training_source_ops = {str(getattr(op, "_name", "")): op for op in ops}
    backward_predecessors = forward_exits

    def append_serialized_ops(
        serialized_ops: list[dict[str, Any]],
        *,
        predecessors_to_attach: list[str],
    ) -> list[str]:
        builder = _GraphBuilder()
        _append_ops(builder, serialized_ops)
        if not builder.nodes:
            return predecessors_to_attach
        node_offset = len(nodes)
        node_map: dict[str, str] = {}
        for old_id, node in builder.nodes.items():
            suffix = old_id.split(":", 1)[-1]
            new_id = f"node_{node_offset + len(node_map):04d}:{suffix}"
            node_map[old_id] = new_id
            source_op_name = str(node.params.get("training_aiconfigurator_source_op") or "")
            source_op_index = node.params.get("training_aiconfigurator_source_op_index")
            source_op = training_source_ops.get(source_op_name)
            if source_op_index is not None:
                try:
                    source_op = ops[int(source_op_index)]
                except (TypeError, ValueError, IndexError) as exc:
                    raise ValueError(
                        f"Training op {node.name!r} references invalid AIConfigurator source index "
                        f"{source_op_index!r}."
                    ) from exc
                if source_op_name and str(getattr(source_op, "_name", "")) != source_op_name:
                    raise ValueError(
                        f"Training op {node.name!r} source index {source_op_index} does not match "
                        f"source op {source_op_name!r}."
                    )
            if source_op_name and source_op is None:
                raise ValueError(
                    f"Training op {node.name!r} references unknown AIConfigurator source op "
                    f"{source_op_name!r}."
                )
            nodes[new_id] = LiveSimNode(
                node_id=new_id,
                name=node.name,
                op_class=node.op_class,
                op_type=node.op_type,
                simulator=node.simulator,
                params=node.params,
                op=source_op,
            )
        edges.update((node_map[source], node_map[target]) for source, target in builder.edges)
        entries = [node_map[node_id] for node_id in builder.nodes if not any(
            target == node_id for _, target in builder.edges
        )]
        exits = [node_map[node_id] for node_id in builder.nodes if not any(
            source == node_id for source, _ in builder.edges
        )]
        for predecessor in predecessors_to_attach:
            for entry in entries:
                edges.add((predecessor, entry))
        return exits

    # PP forward activation transfers follow the live forward pass. They are
    # serialized separately so activation-checkpoint recompute remains a
    # backward-only operation.
    backward_predecessors = append_serialized_ops(
        list(step_record.get("pre_recompute_ops") or []),
        predecessors_to_attach=backward_predecessors,
    )

    # Full activation checkpointing replays this layer's forward kernels before
    # backward. Reuse the live AIC op objects so the recompute cost is queried
    # at the same B200 shapes as the original forward pass.
    if bool(step_record.get("use_live_aiconfigurator_activation_recompute")):
        recompute_entries, recompute_exits = _append_live_ops(
            nodes,
            edges,
            ops,
            next_id=next_id,
        )
        for forward_exit in backward_predecessors:
            for recompute_entry in recompute_entries:
                edges.add((forward_exit, recompute_entry))
        backward_predecessors = recompute_exits

    append_serialized_ops(
        list(step_record.get("ops") or []),
        predecessors_to_attach=backward_predecessors,
    )

    return _simulate_event_driven_step(
        nodes=nodes,
        edges=edges,
        step_record=step_record,
        adapter=adapter,
        database=database,
        runtime_kwargs_factory=runtime_kwargs_factory,
    )


def _build_live_context_step_record(*, isl: int) -> dict[str, Any]:
    return {
        "phase": "context",
        "executed_step": 0,
        "step_start": 0,
        "step_end": 0,
        "repeat_count": 1,
        "sequence_length": isl,
    }


def _simulate_event_driven_step(
    *,
    nodes: dict[str, Any],
    edges: set[tuple[str, str]],
    step_record: dict[str, Any],
    adapter: WorkloadAdapter,
    database: object | None,
    runtime_kwargs_factory: Any,
) -> StepSimulationResult:
    if hasattr(adapter, "prepare_graph"):
        nodes, edges = adapter.prepare_graph(nodes, edges)
    # 这里是整个 step 的统一事件驱动仿真循环。
    #
    # 它只维护一条全局逻辑时间线 current_time_ns，并在每一轮推进到
    # “下一个计算完成时刻”。通信算子不再走独立的共享网络状态机，
    # 而是和计算算子一样，直接由 adapter 返回一个统一的执行时长。
    node_ids = list(nodes)
    predecessors: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    successors: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    remaining_predecessors: dict[str, int] = {node_id: 0 for node_id in node_ids}
    for source, target in sorted(edges):
        predecessors[target].append(source)
        successors[source].append(target)
        remaining_predecessors[target] += 1

    ready_queue = deque(sorted(node_id for node_id in node_ids if remaining_predecessors[node_id] == 0))
    completed_nodes: set[str] = set()
    scheduled_nodes: list[ScheduledNode] = []
    compute_work_us = 0.0
    communication_work_us = 0.0
    current_time_ns = 0.0

    running_compute: dict[str, _RunningCompute] = {}

    dependency_context = _dependency_context_from_step(step_record)
    tick_log = _TickLogBuffer()

    def flush_tick_log(timestamp_ns: float) -> None:
        if tick_log.timestamp_ns is None or abs(tick_log.timestamp_ns - timestamp_ns) > 1e-6:
            return
        _print_running_state(
            step_record=step_record,
            current_time_ns=timestamp_ns,
            ended_records=list(tick_log.ended_records.values()),
            started_records=list(tick_log.started_records.values()),
            running_compute=running_compute,
            nodes=nodes,
        )
        tick_log.timestamp_ns = None
        tick_log.started_records.clear()
        tick_log.ended_records.clear()

    def append_tick_event(
        *,
        timestamp_ns: float,
        category: str,
        task_key: str,
        text: str,
    ) -> None:
        if tick_log.timestamp_ns is not None and abs(tick_log.timestamp_ns - timestamp_ns) > 1e-6:
            flush_tick_log(tick_log.timestamp_ns)
        if tick_log.timestamp_ns is None:
            tick_log.timestamp_ns = timestamp_ns
        record = _TickEventRecord(category=category, task_key=task_key, text=text)
        target = tick_log.started_records if category == "started" else tick_log.ended_records
        target[task_key] = record

    def complete_node(node_id: str, result: Any, start_time_ns: float, end_time_ns: float) -> None:
        nonlocal compute_work_us, communication_work_us
        node = nodes[node_id]
        duration_us = max(0.0, (end_time_ns - start_time_ns) / 1_000.0)
        if node.op_type == "compute":
            compute_work_us += duration_us
        elif node.op_type == "communication":
            communication_work_us += duration_us
        scheduled_nodes.append(
            ScheduledNode(
                node_id=node_id,
                name=node.name,
                op_class=node.op_class,
                op_type=node.op_type,
                duration_us=round(duration_us, 3),
                global_start_us=round(start_time_ns / 1_000.0, 3),
                global_end_us=round(end_time_ns / 1_000.0, 3),
                simulator_name=result.simulator_name,
                source=result.source,
                predecessors=sorted(predecessors[node_id]),
                successors=sorted(successors[node_id]),
            )
        )
        completed_nodes.add(node_id)
        for successor in successors[node_id]:
            remaining_predecessors[successor] -= 1
            if remaining_predecessors[successor] == 0:
                ready_queue.append(successor)
        ready_order = sorted(ready_queue)
        ready_queue.clear()
        ready_queue.extend(ready_order)

    def start_ready_nodes() -> bool:
        started_any = False
        while ready_queue:
            node_id = ready_queue.popleft()
            if node_id in completed_nodes or node_id in running_compute:
                continue
            node = nodes[node_id]
            runtime_kwargs = dict(runtime_kwargs_factory(node=node, step_record=step_record))

            if node.op_type == "overlap_boundary":
                # split / join 只是依赖图里的结构节点，不是真实硬件执行的算子。
                # 所以一旦 ready，就在当前时刻瞬时完成。
                result = adapter.simulate_scheduled_op(
                    node_id=node_id,
                    name=node.name,
                    op_class=node.op_class,
                    op_type=node.op_type,
                    params=node.params,
                    dependency_context=dependency_context,
                    simulator_name=node.simulator,
                    op=getattr(node, "op", None),
                    runtime_kwargs=runtime_kwargs,
                    database=database,
                )
                append_tick_event(
                    timestamp_ns=current_time_ns,
                    category="started",
                    task_key=_node_task_key(node_id),
                    text=_format_started_record(node=node, current_time_ns=current_time_ns),
                )
                complete_node(node_id, result, current_time_ns, current_time_ns)
                started_any = True
                continue

            if node.op_type in {"compute", "fallback"}:
                # 计算算子一旦启动，就会得到一个确定的完成时刻。
                # 这里先登记到 running_compute，真正完成要等全局时间推进到 end_time_ns。
                result = adapter.simulate_scheduled_op(
                    node_id=node_id,
                    name=node.name,
                    op_class=node.op_class,
                    op_type=node.op_type,
                    params=node.params,
                    dependency_context=dependency_context,
                    simulator_name=node.simulator,
                    op=getattr(node, "op", None),
                    runtime_kwargs=runtime_kwargs,
                    database=database,
                )
                duration_ns = max(0.0, float(result.duration_ms) * 1_000_000.0)
                if duration_ns <= 0:
                    append_tick_event(
                        timestamp_ns=current_time_ns,
                        category="started",
                        task_key=_node_task_key(node_id),
                        text=_format_started_record(node=node, current_time_ns=current_time_ns),
                    )
                    complete_node(node_id, result, current_time_ns, current_time_ns)
                else:
                    running_compute[node_id] = _RunningCompute(
                        node_id=node_id,
                        start_time_ns=current_time_ns,
                        end_time_ns=current_time_ns + duration_ns,
                        result=result,
                    )
                    append_tick_event(
                        timestamp_ns=current_time_ns,
                        category="started",
                        task_key=_node_task_key(node_id),
                        text=_format_started_record(
                            node=node,
                            current_time_ns=current_time_ns,
                            running_compute=running_compute[node_id],
                        ),
                    )
                started_any = True
                continue

            if node.op_type == "communication":
                # 通信算子和计算算子一样，统一走 simulator 入口。
                # 通信不再维护共享网络时间线，而是直接返回一个时延结果。
                result = adapter.simulate_scheduled_op(
                    node_id=node_id,
                    name=node.name,
                    op_class=node.op_class,
                    op_type=node.op_type,
                    params=node.params,
                    dependency_context=dependency_context,
                    simulator_name=node.simulator,
                    op=getattr(node, "op", None),
                    runtime_kwargs=runtime_kwargs,
                    database=database,
                )
                duration_ns = max(0.0, float(result.duration_ms) * 1_000_000.0)
                if duration_ns <= 0:
                    append_tick_event(
                        timestamp_ns=current_time_ns,
                        category="started",
                        task_key=_node_task_key(node_id),
                        text=_format_started_record(node=node, current_time_ns=current_time_ns),
                    )
                    complete_node(node_id, result, current_time_ns, current_time_ns)
                else:
                    running_compute[node_id] = _RunningCompute(
                        node_id=node_id,
                        start_time_ns=current_time_ns,
                        end_time_ns=current_time_ns + duration_ns,
                        result=result,
                    )
                    append_tick_event(
                        timestamp_ns=current_time_ns,
                        category="started",
                        task_key=_node_task_key(node_id),
                        text=_format_started_record(
                            node=node,
                            current_time_ns=current_time_ns,
                            running_compute=running_compute[node_id],
                        ),
                    )
                started_any = True
                continue

            raise ValueError(f"Unsupported node op_type: {node.op_type}")

        return started_any

    while len(completed_nodes) < len(node_ids):
        while start_ready_nodes():
            pass

        # 这里已经没有独立的通信事件队列了，所以只需要看计算任务完成时刻。
        next_compute_time_ns = min((item.end_time_ns for item in running_compute.values()), default=None)
        if next_compute_time_ns is None:
            break
        current_time_ns = next_compute_time_ns

        completed_compute_nodes = [
            node_id for node_id, item in running_compute.items() if item.end_time_ns <= next_compute_time_ns + 1e-6
        ]
        for node_id in sorted(completed_compute_nodes):
            item = running_compute.pop(node_id)
            append_tick_event(
                timestamp_ns=current_time_ns,
                category="completed",
                task_key=_node_task_key(node_id),
                text=_format_completed_record(
                    node=nodes[node_id],
                    start_time_ns=item.start_time_ns,
                    end_time_ns=item.end_time_ns,
                    simulator_name=item.result.simulator_name,
                    source=item.result.source,
                ),
            )
            complete_node(node_id, item.result, item.start_time_ns, item.end_time_ns)

        # 本轮 completed 处理完后，可能有新的 successor 在“同一个时间戳”变成 ready。
        # 这里必须立刻继续启动它们，再统一打印这一 tick，
        # 否则会出现“任务 start 时间属于上一个时间戳，但日志被拖到下一个时间戳才打印”的错位。
        while start_ready_nodes():
            pass

    if tick_log.timestamp_ns is not None:
        flush_tick_log(tick_log.timestamp_ns)

    repeat_count = int(step_record.get("repeat_count", 1))
    single_iteration_critical_path_us = round(current_time_ns / 1_000.0, 3)
    return StepSimulationResult(
        phase=str(step_record.get("phase", "generation")),
        executed_step=int(step_record.get("executed_step", 0)),
        step_start=int(step_record.get("step_start", 0)),
        step_end=int(step_record.get("step_end", 0)),
        repeat_count=repeat_count,
        sequence_length=int(step_record.get("sequence_length", 0)),
        node_count=len(nodes),
        edge_count=len(edges),
        critical_path_us=round(single_iteration_critical_path_us * repeat_count, 3),
        compute_work_us=round(compute_work_us * repeat_count, 3),
        communication_work_us=round(communication_work_us * repeat_count, 3),
        scheduled_nodes=sorted(
            scheduled_nodes,
            key=lambda item: (item.global_start_us, item.global_end_us, item.node_id),
        ),
    )
