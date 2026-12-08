from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from threading import Lock
from typing import Any

from src.utils.path_utils import GRAPH_JSON_DIR, resolve_repo_config_path


@dataclass(frozen=True)
class AIConfiguratorSession:
    model_path: str
    system: str
    backend_name: str
    backend_version: str
    tp_size: int
    pp_size: int
    attention_dp_size: int
    moe_tp_size: int | None
    moe_ep_size: int | None
    database_mode: str
    database: object
    model: object


@dataclass(frozen=True)
class AIConfiguratorSimulationRequest:
    op: object | None
    database: object | None
    op_name: str
    op_class: str
    op_type: str
    params: dict[str, Any]
    runtime_kwargs: dict[str, Any]


@dataclass(frozen=True)
class AIConfiguratorSessionRequest:
    model_path: str
    system: str
    backend_name: str
    backend_version: str | None
    tp_size: int | None
    pp_size: int
    attention_dp_size: int
    moe_tp_size: int | None
    moe_ep_size: int | None
    database_mode: str
    model_config_overrides: dict[str, Any] | None = None
    context_reference_json: str | None = None
    generation_reference_json: str | None = None


_SESSION_CACHE: dict[tuple[Any, ...], AIConfiguratorSession] = {}
_SESSION_LOCK = Lock()
RUNTIME_CONTROL_PARAM_KEYS = {
    "attention_dp_size",
    "attention_tp_size",
    "moe_ep_size",
    "moe_tp_size",
    "num_gpus",
    "pp_size",
    "tp_size",
}


# AIConfigurator 适配层。
#
# 这里主要分成两类职责：
# 1. 负载构造相关：把模型 / session / op 列表准备出来，供上层仿真流程消费
#    这部分主要被 `core.py` 里的 `get_context_ops(...)` 调用。
# 2. 执行相关：对单个 op 做 query，并返回统一的仿真结果
#    这部分主要被 `workload_adapter.py` 里的 `_run_*_simulator(...)` 调用。


def build_aiconfigurator_simulation_request(
    *,
    op: object | None,
    database: object | None,
    op_name: str,
    op_class: str,
    op_type: str,
    params: dict[str, Any] | None = None,
    runtime_kwargs: dict[str, Any] | None = None,
) -> AIConfiguratorSimulationRequest:
    """把单个 op 的执行输入打包成请求对象。

    被 `workload_adapter.py` 调用，用来把 `op`、`database` 和运行参数统一传给
    `run_aiconfigurator_simulation(...)`。
    """
    return AIConfiguratorSimulationRequest(
        op=op,
        database=database,
        op_name=str(op_name),
        op_class=str(op_class),
        op_type=str(op_type),
        params=dict(params or {}),
        runtime_kwargs=dict(runtime_kwargs or {}),
    )


def run_aiconfigurator_simulation(request: AIConfiguratorSimulationRequest) -> dict[str, Any]:
    """执行单个 AIConfigurator op 的 query。

    被 `workload_adapter.py` 调用，返回统一格式的 duration / details。
    """
    owned_moe = request.op_class == "MoE" and request.params.get("moe_token_ownership") == "attention_tp_to_ep_unique_v1"
    if owned_moe and "global_token_count" not in request.runtime_kwargs:
        raise ValueError("Unique MoE ownership requires exact global_token_count")
    if request.op is None or request.database is None:
        from simulators.AIConfigurator_supplement import run_aiconfigurator_supplement

        return run_aiconfigurator_supplement(
            op_name=request.op_name,
            op_class=request.op_class,
            op_type=request.op_type,
            params=request.params,
            # Supplement MoE CSV keys already describe the global expert
            # input count. Do not round it into an attention-DP local batch.
            runtime_kwargs=({**request.runtime_kwargs,
                             "x": request.runtime_kwargs["global_token_count"],
                             "attention_dp_input_scope": "local"}
                            if owned_moe else request.runtime_kwargs),
        )

    # Runtime shape scope belongs to the MServerSim adapter contract, not to
    # native AIC operation signatures. Supplement fallback consumes it above.
    query_kwargs = dict(request.runtime_kwargs)
    if owned_moe:
        # Native MoE.query multiplies x by its attention DP width internally.
        # A fractional local count is intentional: its product is exact B,
        # not ceil(B/DP)*DP. Other per-GPU compute ops keep their busiest shard.
        dp = max(int(getattr(request.op, "_attention_dp_size", 1)), 1)
        query_kwargs["x"] = request.runtime_kwargs["global_token_count"] / dp
    query_kwargs.pop("attention_dp_input_scope", None)
    query_kwargs.pop("supplement_mla_match_policy", None)
    query_kwargs.pop("mla_device", None)
    query_kwargs.pop("mla_version", None)
    result = request.op.query(request.database, **query_kwargs)
    timing_model = str(request.params.get("training_aiconfigurator_timing_model") or "")
    if timing_model:
        if timing_model == "forward_query":
            multiplier = 1.0
        elif timing_model == "forward_query_x2":
            multiplier = 2.0
        elif timing_model == "fp_calibrated_memory_bytes":
            multiplier = float(request.params["memory_bytes_ratio"])
        else:
            raise ValueError(
                f"Unsupported AIConfigurator training timing model {timing_model!r} "
                f"for op {request.op_name!r}."
            )
        result = float(result) * multiplier
    return {
        "duration_ms": float(result),
        "details": {
            "energy_wms": getattr(result, "energy", 0.0),
            "source_mode": (
                "aiconfigurator_live_training_model" if timing_model else "aiconfigurator_live_query"
            ),
            "synthetic": False,
            **({
                "training_timing_model": timing_model,
                "training_source_op": request.params.get("training_aiconfigurator_source_op"),
                "time_multiplier": multiplier,
            } if timing_model else {}),
        },
    }

def _session_key(
    *,
    model_path: str,
    system: str,
    backend_name: str,
    backend_version: str | None,
    tp_size: int,
    pp_size: int,
    attention_dp_size: int,
    moe_tp_size: int | None,
    moe_ep_size: int | None,
    database_mode: str,
    model_config_overrides: dict[str, Any] | None,
    context_reference_json: str | None,
    generation_reference_json: str | None,
) -> tuple[Any, ...]:
    return (
        model_path,
        system,
        backend_name,
        backend_version,
        tp_size,
        pp_size,
        attention_dp_size,
        moe_tp_size,
        moe_ep_size,
        database_mode,
        json.dumps(model_config_overrides or {}, sort_keys=True, default=str),
        context_reference_json,
        generation_reference_json,
    )


def run_aiconfigurator_session(request: AIConfiguratorSessionRequest) -> AIConfiguratorSession:
    """构造并缓存 AIConfigurator session。

    被 `get_context_ops(...)` 调用，用于加载模型并提取 context 阶段的算子列表。
    这一步属于“负载构造”，不是单个 op 的执行仿真。
    """
    key = _session_key(
        model_path=request.model_path,
        system=request.system,
        backend_name=request.backend_name,
        backend_version=request.backend_version,
        tp_size=request.tp_size,
        pp_size=request.pp_size,
        attention_dp_size=request.attention_dp_size,
        moe_tp_size=request.moe_tp_size,
        moe_ep_size=request.moe_ep_size,
        database_mode=request.database_mode,
        model_config_overrides=request.model_config_overrides,
        context_reference_json=request.context_reference_json,
        generation_reference_json=request.generation_reference_json,
    )

    cached = _SESSION_CACHE.get(key)
    if cached is not None:
        return cached

    with _SESSION_LOCK:
        cached = _SESSION_CACHE.get(key)
        if cached is not None:
            return cached

        from aiconfigurator.sdk.common import DatabaseMode
        from aiconfigurator.sdk.config import ModelConfig
        from aiconfigurator.sdk.models import get_model
        from aiconfigurator.sdk.perf_database import get_database, get_latest_database_version

        resolved_version = request.backend_version or get_latest_database_version(
            system=request.system,
            backend=request.backend_name,
        )
        if not resolved_version:
            raise ValueError(
                f"Failed to resolve backend version for system='{request.system}', "
                f"backend='{request.backend_name}'."
            )

        database = get_database(system=request.system, backend=request.backend_name, version=resolved_version)
        if database is None:
            raise ValueError(
                f"Failed to load PerfDatabase for system='{request.system}', backend='{request.backend_name}', "
                f"version='{resolved_version}'."
            )
        database.set_default_database_mode(DatabaseMode[request.database_mode.upper()])

        model_config = ModelConfig(
            tp_size=request.tp_size,
            pp_size=request.pp_size,
            attention_dp_size=request.attention_dp_size,
            moe_tp_size=request.moe_tp_size,
            moe_ep_size=request.moe_ep_size,
        )
        from aiconfigurator.sdk import common as aic_common

        # ModelConfig 的 quant 字段默认是 None，`_coerce_reference_value` 只在
        # 当前值已是 Enum 时才做字符串转换；这里显式提供 quant 字段对应的枚举，
        # 否则 reference JSON 中的字符串（如 "fp8_block"）会穿透到 SDK 导致
        # AttributeError: 'str' object has no attribute 'value'。
        _QUANT_ENUM_BY_FIELD = {
            "gemm_quant_mode": aic_common.GEMMQuantMode,
            "moe_quant_mode": aic_common.MoEQuantMode,
            "kvcache_quant_mode": aic_common.KVCacheQuantMode,
            "fmha_quant_mode": aic_common.FMHAQuantMode,
            "comm_quant_mode": aic_common.CommQuantMode,
        }
        for key, value in dict(request.model_config_overrides or {}).items():
            if not hasattr(model_config, key):
                continue
            current_value = getattr(model_config, key)
            setattr(
                model_config,
                key,
                _coerce_reference_value(
                    current_value,
                    value,
                    enum_cls=_QUANT_ENUM_BY_FIELD.get(key),
                ),
            )

        # 这里统一重建 AIConfigurator model，并缓存同一组参数下的 session。
        # 后续无论是取 generation_ops 还是执行 op.query(...)，都复用这一个 model/database，
        # 避免在一次仿真里重复构建。
        model = get_model(request.model_path, model_config, request.backend_name)
        session = AIConfiguratorSession(
            model_path=request.model_path,
            system=request.system,
            backend_name=request.backend_name,
            backend_version=resolved_version,
            tp_size=request.tp_size,
            pp_size=request.pp_size,
            attention_dp_size=request.attention_dp_size,
            moe_tp_size=request.moe_tp_size,
            moe_ep_size=request.moe_ep_size,
            database_mode=request.database_mode,
            database=database,
            model=model,
        )
        _SESSION_CACHE[key] = session
        return session


def load_phase_reference_params(reference_json: str | Path | None) -> list[dict[str, Any]]:
    """读取阶段参考 JSON，并按原始出现顺序提取参数列表。

    这个参考文件只用于“参数覆盖”，不会替代真实 op 的生成逻辑。
    这里保留顺序，而不是按名字建表，避免同名重复 op 被覆盖。
    """
    if not reference_json:
        return []
    path = resolve_repo_config_path(reference_json, default_dir=GRAPH_JSON_DIR)
    payload = json.loads(path.read_text(encoding="utf-8"))
    ops_template = list(payload.get("ops_template") or [])
    if ops_template:
        # KVCacheTransfer（scope=serving_transition）是 build 阶段附加的 serving
        # transition op，不属于 live model 的 phase op 列表；若把它计入参考参数，
        # apply_reference_params_to_ops 会因 reference/live op 数量不一致而失败。
        return [
            _strip_runtime_control_params(_copy_reference_params_tree(op))
            for op in ops_template
            if op.get("scope") != "serving_transition"
        ]
    executed_steps = list(payload.get("executed_steps") or [])
    if not executed_steps:
        return []
    first_step = executed_steps[0]
    return [_strip_runtime_control_params(_copy_reference_params_tree(op)) for op in list(first_step.get("ops") or [])]


def load_phase_model_config(reference_json: str | Path | None) -> dict[str, Any]:
    """Load the root model configuration that accompanies a reference workload."""
    if not reference_json:
        return {}
    path = resolve_repo_config_path(reference_json, default_dir=GRAPH_JSON_DIR)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return dict(payload.get("model_config") or {})


def _strip_runtime_control_params(op_payload: dict[str, Any]) -> dict[str, Any]:
    cleaned = deepcopy(op_payload)

    params = cleaned.get("params")
    if isinstance(params, dict):
        for key in list(params):
            if key in RUNTIME_CONTROL_PARAM_KEYS:
                params.pop(key, None)

    primary = cleaned.get("primary")
    if isinstance(primary, dict):
        cleaned["primary"] = _strip_runtime_control_params(primary)

    for key in ("fallback", "group_a", "group_b"):
        if key not in cleaned:
            continue
        children: list[Any] = []
        for child in list(cleaned.get(key) or []):
            if isinstance(child, dict):
                children.append(_strip_runtime_control_params(child))
            else:
                children.append(child)
        cleaned[key] = children

    return cleaned


def apply_reference_params_to_ops(
    ops: list[object],
    reference_params: list[dict[str, Any]] | None,
) -> None:
    """按原始顺序，把参考 JSON 里的参数覆盖到真实 op 对象上。

    这里只做顺序对齐，不再按 name 合并，避免同名重复 op 被覆盖。
    """
    if not reference_params:
        return

    if len(reference_params) != len(ops):
        raise ValueError(
            "Reference top-level op count does not match live op count: "
            f"reference={len(reference_params)}, live={len(ops)}"
        )

    for op, params in zip(ops, reference_params):
        _apply_reference_params_to_op_recursive(op, params)


def apply_model_config_to_ops(ops: list[object], model_config: dict[str, Any]) -> None:
    """Apply all root workload settings to matching fields on a live op tree."""
    for op in ops:
        _apply_model_config_to_op_recursive(op, model_config)


def _apply_model_config_to_op_recursive(op: object, model_config: dict[str, Any]) -> None:
    from aiconfigurator.sdk.operations.overlap import FallbackOp, OverlapOp

    for key, value in model_config.items():
        attribute = f"_{key}"
        if hasattr(op, attribute):
            setattr(op, attribute, _coerce_reference_value(getattr(op, attribute), value))

    override = model_config.get("operator_quantization", {}).get(getattr(op, "_name", ""))
    quant_field = {"GEMM": "gemm_quant_mode", "MoE": "moe_quant_mode"}.get(type(op).__name__)
    if quant_field and hasattr(op, "_quant_mode"):
        value = override or model_config.get(quant_field)
        if value is not None:
            old = op._quant_mode
            new = _coerce_reference_value(old, value)
            op._weights *= new.value.memory / old.value.memory
            op._quant_mode = new

    if isinstance(op, OverlapOp):
        for child in [*list(op._group_a), *list(op._group_b)]:
            _apply_model_config_to_op_recursive(child, model_config)
    elif isinstance(op, FallbackOp):
        _apply_model_config_to_op_recursive(op._primary, model_config)
        for child in list(op._fallback):
            _apply_model_config_to_op_recursive(child, model_config)


def _apply_reference_params_to_op_recursive(op: object, params: dict[str, Any]) -> None:
    from aiconfigurator.sdk.operations.overlap import FallbackOp, OverlapOp

    reference_simulator = params.pop("__mserversim_simulator__", None)
    if reference_simulator:
        setattr(op, "_mserversim_reference_simulator", str(reference_simulator))

    for key, value in params.items():
        if key == "group_a" and isinstance(op, OverlapOp):
            if len(value) != len(op._group_a):
                raise ValueError(
                    "Reference overlap group_a size does not match live op: "
                    f"reference={len(value)}, live={len(op._group_a)}"
                )
            for child, child_params in zip(list(op._group_a), list(value)):
                _apply_reference_params_to_op_recursive(child, dict(child_params))
            continue
        if key == "group_b" and isinstance(op, OverlapOp):
            if len(value) != len(op._group_b):
                raise ValueError(
                    "Reference overlap group_b size does not match live op: "
                    f"reference={len(value)}, live={len(op._group_b)}"
                )
            for child, child_params in zip(list(op._group_b), list(value)):
                _apply_reference_params_to_op_recursive(child, dict(child_params))
            continue
        if key == "primary" and isinstance(op, FallbackOp):
            _apply_reference_params_to_op_recursive(op._primary, dict(value))
            continue
        if key == "fallback" and isinstance(op, FallbackOp):
            if len(value) != len(op._fallback):
                raise ValueError(
                    "Reference fallback size does not match live op: "
                    f"reference={len(value)}, live={len(op._fallback)}"
                )
            for child, child_params in zip(list(op._fallback), list(value)):
                _apply_reference_params_to_op_recursive(child, dict(child_params))
            continue

        current_value = getattr(op, f"_{key}", None)
        setattr(op, f"_{key}", _coerce_reference_value(current_value, value))


def _copy_reference_params_tree(op: dict[str, Any]) -> dict[str, Any]:
    params = dict(op.get("params") or {})
    simulator = op.get("simulator")
    if simulator:
        params["__mserversim_simulator__"] = simulator
    if "group_a" in op:
        params["group_a"] = [_copy_reference_params_tree(child) for child in list(op.get("group_a") or [])]
    if "group_b" in op:
        params["group_b"] = [_copy_reference_params_tree(child) for child in list(op.get("group_b") or [])]
    if "primary" in op:
        primary = op.get("primary")
        params["primary"] = _copy_reference_params_tree(primary) if isinstance(primary, dict) else primary
    if "fallback" in op:
        params["fallback"] = [_copy_reference_params_tree(child) for child in list(op.get("fallback") or [])]
    return params


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError:
            return None
    return None


def _coerce_reference_value(
    current_value: Any,
    new_value: Any,
    enum_cls: type[Enum] | None = None,
) -> Any:
    """把参考 JSON 的字符串值，恢复成真实 op 期望的字段类型。"""
    if enum_cls is not None and isinstance(new_value, str):
        try:
            return enum_cls[new_value]
        except KeyError:
            for item in enum_cls:
                if getattr(item.value, "name", None) == new_value or str(item.value) == new_value:
                    return item
            return current_value
    if isinstance(current_value, Enum) and isinstance(new_value, str):
        enum_cls = type(current_value)
        try:
            return enum_cls[new_value]
        except KeyError:
            for item in enum_cls:
                if getattr(item.value, "name", None) == new_value or str(item.value) == new_value:
                    return item
            return current_value
    if isinstance(current_value, bool) and isinstance(new_value, str):
        lowered = new_value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    if isinstance(current_value, int) and isinstance(new_value, str):
        try:
            return int(new_value)
        except ValueError:
            return current_value
    if isinstance(current_value, float) and isinstance(new_value, str):
        try:
            return float(new_value)
        except ValueError:
            return current_value
    return new_value


def get_context_ops(
    *,
    model_path: str,
    system: str,
    backend_name: str = "trtllm",
    backend_version: str | None = None,
    tp_size: int | None = 1,
    pp_size: int = 1,
    attention_dp_size: int = 1,
    moe_tp_size: int | None = None,
    moe_ep_size: int | None = None,
    database_mode: str = "HYBRID",
    context_reference_json: str | None = None,
) -> tuple[list[object], AIConfiguratorSession]:
    """提取 context/prefill 阶段的算子列表。

    被 `src/core.py` 的 `simulate_live_model(...)` 调用，用来准备 prefill 阶段负载。
    """
    reference_params = load_phase_reference_params(context_reference_json)
    reference_model_config = load_phase_model_config(context_reference_json)
    session = run_aiconfigurator_session(
        AIConfiguratorSessionRequest(
            model_path=model_path,
            system=system,
            backend_name=backend_name,
            backend_version=backend_version,
            tp_size=tp_size,
            pp_size=pp_size,
            attention_dp_size=attention_dp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            database_mode=database_mode,
            model_config_overrides=reference_model_config,
            context_reference_json=context_reference_json,
        )
    )
    context_ops = list(getattr(session.model, "context_ops", []))
    apply_reference_params_to_ops(context_ops, reference_params)
    apply_model_config_to_ops(context_ops, reference_model_config)
    return context_ops, session


def get_generation_ops(
    *,
    model: object,
    generation_reference_json: str | None = None,
) -> list[object]:
    """提取 generation/decode 阶段的算子，并按参考 JSON 选择性覆盖参数。"""
    reference_params = load_phase_reference_params(generation_reference_json)
    reference_model_config = load_phase_model_config(generation_reference_json)
    generation_ops = list(getattr(model, "generation_ops", []))
    apply_reference_params_to_ops(generation_ops, reference_params)
    apply_model_config_to_ops(generation_ops, reference_model_config)
    return generation_ops
