from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable
import math
import warnings

import yaml

from simulators.Analytics.calibration import (
    default_calibration_path,
    load_calibration_table,
    resolve_calibration_profile,
)

_ANALYTICAL_SYSTEMS_DIR = Path(__file__).resolve().parent / "systems"


@dataclass(frozen=True)
class AnalyticalSimulationRequest:
    """解析式仿真请求。"""

    op_name: str
    op_class: str
    op_type: str
    params: dict[str, Any]
    runtime_kwargs: dict[str, Any]


def run_analytical_compute_model(request: AnalyticalSimulationRequest) -> dict[str, Any]:
    """计算类解析模型：优先走校准特征模型，未命中时回退到旧 FLOPs/算力模型。"""
    precision = _resolve_request_precision(request)
    system_name = _lookup_str(request, "system", "system_name", "gpu_type")
    op_features = extract_compute_features(request)
    calibration_match = None
    if _lookup_bool(request, "analytical_use_calibration", default=True):
        calibration_match = _resolve_runtime_calibration(
            system=system_name,
            phase=_lookup_str(request, "phase", "phase_name") or _lookup_str_from_context(request, "phase"),
            op_class=request.op_class,
            op_name=request.op_name,
            precision=precision,
            calibration_path=_lookup_str(request, "analytical_calibration_path"),
        )

    calibrated_duration_us = None
    calibration_fallback_reason = (
        "no_matching_profile" if calibration_match is None
        and _lookup_bool(request, "analytical_use_calibration", default=True)
        and _lookup_str(request, "analytical_calibration_path") else None
    )
    if calibration_match is not None:
        if calibration_match.profile.model_kind == "piecewise_linear_us_per_layer":
            calibrated_duration_us, calibration_fallback_reason = _evaluate_kernel_table_us(
                match=calibration_match, request=request, precision=precision,
            )
        else:
            _validate_calibrated_features(
                match=calibration_match, features=op_features, op_name=request.op_name,
                op_class=request.op_class, precision=precision,
            )
            calibrated_duration_us = _evaluate_calibrated_duration_us(
                match=calibration_match, features=op_features,
            )

    if calibrated_duration_us is not None:
        duration_ms = calibrated_duration_us / 1000.0
        return {
            "duration_ms": float(duration_ms),
            "details": {
                "source_mode": ("analytical_kernel_table" if calibration_match.profile.points else "analytical_calibration"),
                "model": "analytical",
                "kind": "compute",
                "formula": calibration_match.profile.model_kind,
                "precision": precision,
                "system": system_name,
                "features": op_features,
                "calibration_lookup_key": calibration_match.lookup_key,
                "calibration_match_level": calibration_match.match_level,
                "calibration_sample_count": calibration_match.profile.sample_count,
                "used_calibration": True,
                "feature_version": 3 if precision == "nvfp4" else 2,
                "calibration_provenance": calibration_match.profile.provenance,
                "calibration_path": _lookup_str(request, "analytical_calibration_path") or str(default_calibration_path()),
                "kernel_table_details": ({
                    "tokens_per_layer": _effective_token_count(request)/_layer_count(request),
                    "layers": _layer_count(request),
                    "sample_token_range": [calibration_match.profile.points[0][0], calibration_match.profile.points[-1][0]],
                    "interpolation": "linear_inside_range_only",
                } if calibration_match.profile.points else None),
            },
        }

    op_flops = _resolve_op_flops(request)
    if op_flops is None or op_flops < 0:
        raise ValueError(
            f"Analytical compute simulation for op {request.op_name!r} requires a non-negative "
            "'op_flops' (or 'flops' / 'num_flops') input, or a supported op_class-specific FLOPs inference rule."
        )

    utilization = _lookup_float(request, "utilization", "compute_utilization", "compute_efficiency", default=1.0)
    if utilization <= 0:
        raise ValueError(f"Compute utilization must be positive, got {utilization}.")

    effective_flops_per_s = _lookup_float(
        request,
        "effective_flops_per_s",
        "effective_flops",
        "compute_power_flops",
        "device_flops_per_s",
        "device_flops",
    )

    peak_flops_per_s = None
    if effective_flops_per_s is None:
        peak_flops_per_s = _infer_peak_flops_per_s(request, precision)
        if peak_flops_per_s is None:
            raise ValueError(
                f"Analytical compute simulation for op {request.op_name!r} requires either explicit "
                "effective_flops_per_s/compute_power_flops or a resolvable (system, precision) pair."
            )
        effective_flops_per_s = peak_flops_per_s * utilization
    elif effective_flops_per_s <= 0:
        raise ValueError(f"Effective FLOPs/s must be positive, got {effective_flops_per_s}.")

    compute_time_ms = op_flops / effective_flops_per_s * 1000.0 if effective_flops_per_s > 0 else 0.0

    # Roofline：同时考虑访存受限，时延取 max(算力受限, 访存受限)。
    # 仅当系统规格提供了标称 HBM 带宽且算子能解析出访存量时才启用访存项；
    # 否则退化为纯算力模型（保证 a100 等未提供带宽的旧配置向后兼容）。
    bandwidth_bytes_per_s = _infer_hbm_bandwidth_per_s(request)
    memory_bytes = op_features.get("memory_bytes")
    memory_time_ms = None
    roofline_limited = "compute"
    if bandwidth_bytes_per_s is not None and memory_bytes is not None and memory_bytes > 0:
        memory_time_ms = memory_bytes / bandwidth_bytes_per_s * 1000.0
        if memory_time_ms > compute_time_ms:
            roofline_limited = "memory"
        duration_ms = max(compute_time_ms, memory_time_ms)
    else:
        duration_ms = compute_time_ms

    return {
        "duration_ms": float(duration_ms),
        "details": {
            "source_mode": "analytical_formula",
            "model": "analytical",
            "kind": "compute",
            "formula": "duration_ms = max(op_flops/effective_flops_per_s, memory_bytes/bandwidth) * 1000",
            "op_flops": float(op_flops),
            "precision": precision,
            "utilization": float(utilization),
            "effective_flops_per_s": float(effective_flops_per_s),
            "peak_flops_per_s": None if peak_flops_per_s is None else float(peak_flops_per_s),
            "bandwidth_bytes_per_s": None if bandwidth_bytes_per_s is None else float(bandwidth_bytes_per_s),
            "memory_bytes": None if memory_bytes is None else float(memory_bytes),
            "compute_time_ms": float(compute_time_ms),
            "memory_time_ms": None if memory_time_ms is None else float(memory_time_ms),
            "roofline_limited": roofline_limited,
            "system": system_name,
            "features": op_features,
            "used_calibration": False,
            "feature_version": 3 if precision == "nvfp4" else 2,
            "calibration_fallback_reason": calibration_fallback_reason,
            "calibration_attempted_key": calibration_match.lookup_key if calibration_match else None,
        },
    }


def run_analytical_communication_model(request: AnalyticalSimulationRequest) -> dict[str, Any]:
    """通信类解析模型：基于 latency + payload / bandwidth 估算耗时。"""
    latency_s = _resolve_latency_seconds(request)
    if latency_s is None or latency_s < 0:
        raise ValueError(
            f"Analytical communication simulation for op {request.op_name!r} requires a non-negative latency "
            "input such as latency_ns/latency_us/latency_ms/latency_s."
        )

    payload_bytes = _resolve_payload_bytes(request)
    if payload_bytes is None or payload_bytes < 0:
        raise ValueError(
            f"Analytical communication simulation for op {request.op_name!r} requires a non-negative payload "
            "size input such as data_size_bytes/payload_bytes or communication_size_bits."
        )

    bandwidth_bytes_per_s = _resolve_bandwidth_bytes_per_s(request)
    if bandwidth_bytes_per_s is None or bandwidth_bytes_per_s <= 0:
        raise ValueError(
            f"Analytical communication simulation for op {request.op_name!r} requires a positive bandwidth "
            "input such as bandwidth_bps/bandwidth_bytes_per_s."
        )

    duration_ms = (latency_s + payload_bytes / bandwidth_bytes_per_s) * 1000.0
    return {
        "duration_ms": float(duration_ms),
        "details": {
            "source_mode": "analytical_formula",
            "model": "analytical",
            "kind": "communication",
            "formula": "duration_ms = (latency_s + payload_bytes / bandwidth_bytes_per_s) * 1000",
            "latency_s": float(latency_s),
            "payload_bytes": float(payload_bytes),
            "bandwidth_bytes_per_s": float(bandwidth_bytes_per_s),
        },
    }


def extract_compute_features(request: AnalyticalSimulationRequest) -> dict[str, float]:
    """提取离线拟合与在线推理共用的算子特征。"""
    op_class = str(request.op_class or "").strip()
    if op_class == "GEMM":
        flops = _infer_gemm_flops(request)
        features = {"flops": _as_nonnegative(flops)}
        features.update(_gemm_memory_features(request))
        return _with_common_features(features)
    if op_class == "MLAModule":
        return _with_common_features(_mla_module_features(request))
    if op_class == "ContextMLA":
        return _with_common_features(_context_mla_features(request))
    if op_class == "GenerationMLA":
        return _with_common_features(_generation_mla_features(request))
    if op_class == "MLABmm":
        return _with_common_features(_mla_bmm_features(request))
    if op_class == "ElementWise":
        return _with_common_features(_elementwise_features(request))
    if op_class == "Embedding":
        return _with_common_features(_embedding_features(request))
    if op_class in {"ContextDeepSeekV4AttentionModule", "GenerationDeepSeekV4AttentionModule", "ContextAttention", "GenerationAttention"}:
        return _with_common_features(_attention_features(request))
    if op_class == "MoE" or op_class.endswith("MoE"):
        # 同时覆盖 TrtLLMWideEPMoE（MoE 计算类，区别于 *Dispatch 通信类）。
        return _with_common_features(_moe_features(request))
    if op_class == "DeepSeekV4MHCModule":
        return _with_common_features(_mhc_features(request))
    flops = _resolve_op_flops(request)
    return _with_common_features({"flops": _as_nonnegative(flops)})


def _with_common_features(features: dict[str, float]) -> dict[str, float]:
    normalized = {str(key): float(value) for key, value in features.items() if value is not None}
    normalized.setdefault("bias_us", 1.0)
    return normalized


def _elementwise_features(request: AnalyticalSimulationRequest) -> dict[str, float]:
    tokens = _effective_token_count(request)
    dim_in = _lookup_float(request, "dim_in", "hidden_size", default=0.0) or 0.0
    dim_out = _lookup_float(request, "dim_out", "hidden_size", default=dim_in) or dim_in
    bytes_per_element = _bytes_per_element(request)
    memory_bytes = tokens * (dim_in + dim_out) * bytes_per_element
    return {
        "memory_bytes": max(memory_bytes, 0.0),
    }


def _embedding_features(request: AnalyticalSimulationRequest) -> dict[str, float]:
    tokens = _effective_token_count(request)
    column_size = _lookup_float(request, "column_size", "dim_out", "hidden_size", default=0.0) or 0.0
    bytes_per_element = _bytes_per_element(request)
    memory_bytes = tokens * column_size * bytes_per_element
    return {
        "memory_bytes": max(memory_bytes, 0.0),
    }


def _attention_features(request: AnalyticalSimulationRequest) -> dict[str, float]:
    """普通 GQA / MHA attention 的 Roofline 特征（ContextAttention / GenerationAttention）。

    FLOPs 与 HBM 流量必须分开建模：

    * attention score 本身就是 O(batch * s^2)，所以 ``attention_flops`` 保留 window 乘子；
    * HBM 流量不含 s^2：prefill 只读写 Q/K/V/O 各一次，decode 只读一次 KV cache，
      两者都与序列长度线性。旧实现把同一个 ``window`` 也乘进 ``memory_bytes``，
      而 prefill 的 ``tokens = batch * s * layers`` 已含 s，于是得到
      O(batch * s^2 * layers * heads)。

    GQA：Q/O 按 ``num_heads`` 计，KV cache 按 ``n_kv`` 计，K 与 V 各一份。

    假设（一阶近似，非标定模型）：未计 FlashAttention 分 tile 时对 K/V 的重复读取，
    因此这里给出的是访存下界；实际 HBM 流量介于线性与二次之间，需要实测校准。
    MLA 系列走 ``_context_mla_features`` / ``_generation_mla_features``，不受本函数影响。
    """
    tokens = _effective_token_count(request)
    hidden = _lookup_float(request, "hidden_size", default=0.0) or 0.0
    num_heads = _lookup_float(request, "num_heads", "n", default=0.0) or 0.0
    num_kv_heads = _lookup_float(request, "n_kv", "num_kv_heads", default=num_heads) or num_heads
    head_dim = _lookup_float(request, "head_dim", "head_size", default=0.0) or 0.0
    q_lora_rank = _lookup_float(request, "q_lora_rank", default=0.0) or 0.0
    o_lora_rank = _lookup_float(request, "o_lora_rank", default=0.0) or 0.0

    # window_size <= 0 或缺省表示 full attention。显式处理该哨兵值，不再依赖
    # `or` 把 0 回落成大数后再用 min() clamp 的巧合；计算结果与旧实现一致。
    sequence_length = max(_lookup_float(request, "s", default=tokens) or tokens, 1.0)
    window_size = _lookup_float(request, "window_size", default=None)
    if window_size is None or window_size <= 0:
        window = sequence_length
    else:
        window = max(min(window_size, sequence_length), 1.0)

    projection_flops = 2.0 * tokens * hidden * max(hidden + q_lora_rank + o_lora_rank, 1.0)
    attention_flops = 4.0 * tokens * num_heads * head_dim * window

    bpe = _bytes_per_element(request)
    qo_bytes_per_token = 2.0 * num_heads * head_dim * bpe          # Q 读 + O 写
    kv_bytes_per_token = 2.0 * num_kv_heads * head_dim * bpe       # K + V 各一份
    if "Context" in str(request.op_class or ""):
        # Prefill: tokens = batch * s * layers，Q/K/V/O 一次性读写，与 s 线性。
        memory_bytes = tokens * (qo_bytes_per_token + kv_bytes_per_token)
    else:
        # Decode: tokens = batch * layers，KV cache 长度 = window（sliding 时为窗口大小）。
        # 此处 window 是线性因子，不是二次项，需保留。
        memory_bytes = tokens * (qo_bytes_per_token + kv_bytes_per_token * window)
    return {
        "projection_flops": max(projection_flops, 0.0),
        "attention_flops": max(attention_flops, 0.0),
        "memory_bytes": max(memory_bytes, 0.0),
    }


def _moe_features(request: AnalyticalSimulationRequest) -> dict[str, float]:
    layers = _layer_count(request)
    tokens = _effective_token_count(request) / layers
    # 与 empirical 路径一致：MoE 计算算子内部会把 per-GPU 的 x 乘以 attention_dp_size，
    # 还原成 EP/DP 组的总 token 数（其它计算算子不做这一步）。
    attention_dp_size = _lookup_float(request, "attention_dp_size", default=1.0) or 1.0
    tokens = tokens * attention_dp_size
    if request.params.get("moe_token_ownership") == "attention_tp_to_ep_unique_v1":
        # ceil(B/DP)*DP models the busiest attention replica, not the number
        # of distinct tokens entering the global expert pool.
        global_tokens = _lookup_float(request, "global_token_count")
        if global_tokens is None or not math.isfinite(global_tokens) or global_tokens < 1:
            raise ValueError("Unique MoE ownership requires exact global_token_count")
        scale_tokens = _lookup_float(request, "scale_num_tokens", default=1.0) or 1.0
        tokens = global_tokens / scale_tokens
    hidden = _lookup_float(request, "hidden_size", default=0.0) or 0.0
    inter_size = _lookup_float(request, "inter_size", default=0.0) or 0.0
    topk = _lookup_float(request, "topk", default=1.0) or 1.0
    is_gated = _lookup_bool(request, "is_gated", default=False)
    gate_factor = 3.0 if is_gated else 2.0
    # inter_size is the full expert width (AIC query/SOL convention), not a TP
    # shard. Convert group work to one rank before dividing by single-GPU FLOPs/s.
    # Keep the legacy explicit divisor as an absolute override, not an additional
    # factor: existing callers may already set it to their intended shard count.
    tp = _lookup_float(request, "moe_tp_size", default=1.0)
    ep = _lookup_float(request, "moe_ep_size", default=1.0)
    for name, size in (("moe_tp_size", tp), ("moe_ep_size", ep)):
        if size is None or not math.isfinite(size) or size < 1 or not size.is_integer():
            raise ValueError(f"{name} must be a positive integer, got {size}.")
    expert_divisor = _lookup_float(request, "moe_ep_divisor")
    if expert_divisor is None:
        expert_divisor = tp * ep
    if not math.isfinite(expert_divisor) or expert_divisor <= 0:
        raise ValueError(f"moe_ep_divisor must be finite and positive, got {expert_divisor}.")
    expert_flops = layers * 2.0 * tokens * topk * hidden * inter_size * gate_factor / expert_divisor
    routing_flops = layers * 2.0 * tokens * hidden * max(topk, 1.0)
    num_experts = _lookup_float(request, "num_experts")
    if num_experts is None or not math.isfinite(num_experts) or num_experts < 1:
        raise ValueError("Analytical MoE memory model requires positive num_experts.")
    # Uniform routing SOL approximation. Input/output vectors are replicated
    # across expert TP ranks; intermediate activations and weights are sharded.
    # Apply the active-expert cap PER LAYER, before multiplying by layer count.
    local_tokens = tokens * topk / ep
    local_experts = min(num_experts / ep, local_tokens)
    precision = _resolve_request_precision(request)
    activation_dtype = _lookup_str(request, "activation_dtype") or precision
    output_dtype = _lookup_str(request, "output_dtype") or ("bfloat16" if precision in {"mxfp4", "nvfp4"} else activation_dtype)
    weight_dtype = _lookup_str(request, "weight_dtype") or precision
    io_data = local_tokens * hidden * (_precision_bytes(activation_dtype) + _precision_bytes(output_dtype))
    inter_data = local_tokens * inter_size * gate_factor / tp * _precision_bytes(activation_dtype)
    weight_data = hidden * inter_size * gate_factor / tp * local_experts * _precision_bytes(weight_dtype)
    io_scales = _block_scale_bytes(request, local_tokens, hidden, activation_dtype, weight=False)
    io_scales += _block_scale_bytes(request, local_tokens, hidden, output_dtype, weight=False)
    inter_scales = gate_factor * _block_scale_bytes(request, local_tokens, inter_size / tp, activation_dtype, weight=False)
    weight_scales = gate_factor * local_experts * _block_scale_bytes(request, hidden, inter_size / tp, weight_dtype, weight=True)
    # Legacy absolute divisor overrides retain their workload scaling relative
    # to physical TP*EP; they do not change the actual rank layout.
    memory_scale = layers * tp * ep / expert_divisor
    io_bytes = io_data * memory_scale
    inter_bytes = inter_data * memory_scale
    weight_bytes = weight_data * memory_scale
    scale_bytes = (io_scales + inter_scales + weight_scales) * memory_scale
    memory_bytes = io_bytes + inter_bytes + weight_bytes + scale_bytes
    return {
        "expert_flops": max(expert_flops, 0.0),
        "routing_flops": max(routing_flops, 0.0),
        "memory_bytes": max(memory_bytes, 0.0),
        "io_memory_bytes": io_bytes,
        "intermediate_memory_bytes": inter_bytes,
        "weight_memory_bytes": weight_bytes,
        "scale_memory_bytes": scale_bytes,
    }


def _mhc_features(request: AnalyticalSimulationRequest) -> dict[str, float]:
    tokens = _effective_token_count(request)
    hidden = _lookup_float(request, "hidden_size", default=0.0) or 0.0
    hc_mult = _lookup_float(request, "hc_mult", default=1.0) or 1.0
    sinkhorn_iters = _lookup_float(request, "sinkhorn_iters", default=1.0) or 1.0
    phase = str(_lookup_str(request, "op") or "").lower()
    phase_factor = 1.0 if phase == "pre" else 0.5 if phase == "post" else 1.0
    work_units = max(tokens * hidden * hc_mult * sinkhorn_iters * phase_factor, 0.0)
    memory_bytes = max(tokens * hidden * _bytes_per_element(request), 0.0)
    return {
        "work_units": work_units,
        "memory_bytes": memory_bytes,
    }


def _layer_count(request: AnalyticalSimulationRequest) -> float:
    layers = _lookup_float(request, "scale_factor", default=1.0)
    if layers is None or not math.isfinite(layers) or layers <= 0:
        raise ValueError(f"scale_factor must be finite and positive, got {layers}.")
    return layers


def _mla_shape(request: AnalyticalSimulationRequest, *, context: bool) -> tuple[float, float, float, float]:
    # Native MLA queries consume batch_size and s, then multiply latency by
    # scale_factor. Never square a token count which already contains layers.
    sequence = _lookup_float(request, "s", "sequence_length")
    if sequence is None or not math.isfinite(sequence) or sequence < 1:
        raise ValueError(f"Analytical {request.op_class} requires positive KV sequence length s.")
    batch = _lookup_float(request, "batch_size")
    if batch is None:
        x = _lookup_float(request, "x", default=1.0)
        batch = x / sequence if context else x
    if batch is None or not math.isfinite(batch) or batch <= 0:
        raise ValueError(f"Analytical {request.op_class} requires positive batch_size.")
    heads = _lookup_float(request, "num_heads", default=0.0) or 0.0
    return batch, sequence, heads, _layer_count(request)


def _mla_module_features(request: AnalyticalSimulationRequest) -> dict[str, float]:
    if _lookup_bool(request, "is_context", default=False):
        features = _context_mla_features(request)
        # AIC's context module SOL is the context attention envelope; it has no
        # extra decode-style pre/post BMM terms.
        return {"attention_flops": features["attention_flops"], "bmm_flops": 0.0,
                "memory_bytes": features["memory_bytes"]}
    features = _generation_mla_features(request)
    batch, _, heads, layers = _mla_shape(request, context=False)
    gemm_bytes = _precision_bytes(_lookup_str(request, "gemm_quant_mode") or "bfloat16")
    # Module includes both pre/post BMM; plain GenerationMLA does not.
    features["bmm_flops"] = layers * 4.0 * batch * heads * 128.0 * 512.0
    features["memory_bytes"] += layers * 2.0 * heads * (batch * 640.0 + 128.0 * 512.0) * gemm_bytes
    return features


def _context_mla_features(request: AnalyticalSimulationRequest) -> dict[str, float]:
    batch, sequence, heads, layers = _mla_shape(request, context=True)
    prefix = _lookup_float(request, "prefix", default=0.0) or 0.0
    if prefix < 0 or not math.isfinite(prefix):
        raise ValueError("MLA prefix must be finite and non-negative.")
    full_s = sequence + prefix
    kv_bytes = _precision_bytes(_lookup_str(request, "kvcache_quant_mode", "kv_cache_dtype") or "bfloat16")
    ops = layers * batch * heads * 320.0 * (full_s * full_s - prefix * prefix)
    memory = layers * batch * heads * (kv_bytes * full_s * 320.0 + 2.0 * sequence * 320.0)
    # Q/KV projections are separate GEMMs in the fallback graph. Do not count
    # this same attention operation twice as projection_flops + attention_flops.
    return {"projection_flops": 0.0, "attention_flops": ops, "memory_bytes": memory}


def _generation_mla_features(request: AnalyticalSimulationRequest) -> dict[str, float]:
    batch, sequence, heads, layers = _mla_shape(request, context=False)
    kv_bytes = _precision_bytes(_lookup_str(request, "kv_cache_dtype", "kvcache_quant_mode") or "bfloat16")
    attention_flops = layers * 2.0 * batch * heads * 1088.0 * sequence
    memory = layers * batch * (heads * 1088.0 * 2.0 + (sequence - 1.0) * 576.0 * kv_bytes)
    return {"attention_flops": attention_flops, "bmm_flops": 0.0, "memory_bytes": memory}


def _mla_bmm_features(request: AnalyticalSimulationRequest) -> dict[str, float]:
    # Like native MLABmm.query, num_tokens here is the runtime batch_size.
    tokens = _lookup_float(request, "batch_size", "x", default=1.0) or 1.0
    layers = _layer_count(request)
    heads = _lookup_float(request, "num_heads", default=0.0) or 0.0
    flops = layers * 2.0 * tokens * heads * 128.0 * 512.0
    memory = layers * heads * (tokens * 640.0 + 128.0 * 512.0) * _bytes_per_element(request)
    return {"bmm_flops": flops, "memory_bytes": memory}


def _effective_token_count(request: AnalyticalSimulationRequest) -> float:
    tokens = _lookup_float(request, "x")
    if tokens is not None and tokens > 0:
        # AIConfigurator 把整模型 N 层折叠进单个节点（scale_factor=层数），且 MoE 计算算子
        # 在内部会把 per-GPU 的 x 乘 attention_dp_size 还原成 EP/DP 组的总 token 数。这里先把
        # x 按 scale_factor / scale_num_tokens 展开（MoE 的 attention_dp_size 由 _moe_features 额外乘），
        # 才能和 empirical 路径的 token 语义保持一致。
        scale_factor = _lookup_float(request, "scale_factor", default=1.0) or 1.0
        scale_num_tokens = _lookup_float(request, "scale_num_tokens", default=1.0) or 1.0
        if scale_num_tokens <= 0:
            scale_num_tokens = 1.0
        return max(tokens * scale_factor / scale_num_tokens, 1.0)
    scale_factor = _lookup_float(request, "scale_factor", default=1.0) or 1.0
    scale_num_tokens = _lookup_float(request, "scale_num_tokens", default=1.0) or 1.0
    if scale_num_tokens <= 0:
        scale_num_tokens = 1.0
    batch_size = _lookup_float(request, "batch_size", default=1.0) or 1.0
    beam_width = _lookup_float(request, "beam_width", default=1.0) or 1.0
    sequence_length = _lookup_float(request, "s", "sequence_length", default=1.0) or 1.0
    phase = str(_lookup_str(request, "phase") or _lookup_str_from_context(request, "phase") or "").lower()
    if phase == "context":
        return max(scale_factor * batch_size * beam_width * sequence_length / scale_num_tokens, 1.0)
    return max(scale_factor * batch_size * beam_width / scale_num_tokens, 1.0)


def _bytes_per_element(request: AnalyticalSimulationRequest) -> float:
    return _precision_bytes(_resolve_request_precision(request))


def _precision_bytes(precision: str | None) -> float:
    precision = _normalize_precision(precision)
    # 纯 8-bit 格式（含 MXFP8 与 OCP-FP8 的 E4M3 / E5M2 编码）为 1 B/元素。
    # 与 _precision_to_flops_keys 中新增的 FP8 标签保持一致。
    if precision in {
        "fp8", "fp8_block", "mxfp8", "mxfp8_e4m3", "fp8_e4m3", "fp8_e5m2", "ocp_fp8",
    }:
        return 1.0
    # MXFP4 权重 0.5 B/元素。w4a16_mxfp4 是 W4/A16 混合精度：权重 4 bit，
    # 激活与累加仍 16 bit，这里只描述权重搬运的字节宽度。
    if precision in {"fp4", "nvfp4", "w4a16_mxfp4", "mxfp4"}:
        return 0.5
    if precision in {"int8"}:
        return 1.0
    if precision in {"fp32", "float32"}:
        return 4.0
    return 2.0


def _block_scale_bytes(
    request: AnalyticalSimulationRequest, rows: float, cols: float,
    precision: str | None, *, weight: bool,
) -> float:
    """FP8 block metadata, separate from the one-byte element payload.

    Default DS-R1-style model: FP32 scales per 128x128 weight tile or per
    1x128 activation block. Parameters allow a different kernel layout.
    """
    if rows <= 0 or cols <= 0:
        return 0.0
    if _normalize_precision(precision) == "mxfp4":
        # OCP MX: one E8M0 byte per 32 elements; weights block along K.
        return math.ceil(rows / 32) * cols if weight else rows * math.ceil(cols / 32)
    if _normalize_precision(precision) == "nvfp4":
        # ModelOpt NVFP4: E4M3 scale per16 values plus a tensor FP32 scale.
        blocks = math.ceil(rows / 16) * cols if weight else rows * math.ceil(cols / 16)
        return blocks + 4.0
    if _normalize_precision(precision) != "fp8_block":
        return 0.0
    block_rows = _lookup_float(request, "fp8_weight_block_rows" if weight else "fp8_activation_block_rows", default=128.0 if weight else 1.0)
    block_cols = _lookup_float(request, "fp8_weight_block_cols" if weight else "fp8_activation_block_cols", default=128.0)
    scale_bytes = _lookup_float(request, "fp8_scale_bytes", default=4.0)
    for name, value in (("block_rows", block_rows), ("block_cols", block_cols), ("fp8_scale_bytes", scale_bytes)):
        if value is None or not math.isfinite(value) or value <= 0 or not value.is_integer():
            raise ValueError(f"FP8 {name} must be a positive integer, got {value}.")
    return math.ceil(rows / block_rows) * math.ceil(cols / block_cols) * scale_bytes


def _evaluate_kernel_table_us(*, match: Any, request: AnalyticalSimulationRequest,
                              precision: str | None) -> tuple[float | None, str | None]:
    """Interpolate recorded per-layer times only inside an exact shape's range."""
    profile = match.profile
    activation = _lookup_str(request, "activation_dtype") or precision
    storage = {
        "precision": precision,
        "activation_dtype": activation,
        "weight_dtype": _lookup_str(request, "weight_dtype") or precision,
        "output_dtype": _lookup_str(request, "output_dtype") or (
            "bfloat16" if precision in {"nvfp4", "mxfp4"} else activation),
        "op_class": request.op_class,
    }
    for name, expected in profile.shape.items():
        actual = storage[name] if name in storage else (
            _lookup_float(request, name) if isinstance(expected, (int, float)) else _lookup_str(request, name))
        if actual != expected:
            return None, f"shape_mismatch:{name}:expected={expected}:actual={actual}"
    layers = _layer_count(request)
    tokens = _effective_token_count(request) / layers
    points = profile.points
    if tokens < points[0][0] or tokens > points[-1][0]:
        return None, f"outside_kernel_token_range:{tokens}:[{points[0][0]},{points[-1][0]}]"
    for x, us in points:
        if tokens == x:
            return us * layers, None
    for (x0, us0), (x1, us1) in zip(points, points[1:]):
        if x0 < tokens < x1:
            return (us0 + (us1-us0)*(tokens-x0)/(x1-x0))*layers, None
    return None, "no_kernel_interval"


def _evaluate_calibrated_duration_us(*, match: Any, features: dict[str, float]) -> float | None:
    coefficients = match.profile.coefficients
    if match.profile.model_kind != "linear_us_from_feature_sum":
        return None
    total = 0.0
    active = False
    for feature_name, coefficient in coefficients.items():
        feature_value = float(features.get(feature_name, 0.0) or 0.0)
        if feature_value <= 0:
            continue
        total += coefficient * feature_value
        active = True
    if not active:
        return None
    return max(total, 0.0)


def _validate_calibrated_features(
    *,
    match: Any,
    features: dict[str, float],
    op_name: str,
    op_class: str,
    precision: str | None,
) -> None:
    """校验当前输入是否落在已知校准覆盖范围内。

    这里不做“静默外推”，而是把明显超出历史样本范围的参数当成配置问题直接报错。
    """
    profile = match.profile
    missing = [name for name in profile.feature_order if name != "bias_us" and name not in features]
    if missing:
        raise ValueError(
            f"Analytical calibration for op {op_name!r} (class={op_class}, precision={precision!r}) "
            f"is missing required features: {missing}"
        )

    allowed_out_of_range_ratio = float(profile.fit_metrics.get("max_allowed_out_of_range_ratio", 0.2) or 0.2)
    if allowed_out_of_range_ratio < 0.0:
        allowed_out_of_range_ratio = 0.0

    violations: list[str] = []
    for feature_name, (min_value, max_value) in profile.feature_ranges.items():
        if feature_name == "bias_us":
            continue
        current = float(features.get(feature_name, 0.0) or 0.0)
        span = max(max_value - min_value, 0.0)
        padding = max(span * allowed_out_of_range_ratio, 1e-9)
        lower = min_value - padding
        upper = max_value + padding
        if current < lower or current > upper:
            violations.append(
                f"{feature_name}={current:.6g} outside [{min_value:.6g}, {max_value:.6g}] "
                f"(allowed padding={padding:.6g})"
            )

    if violations:
        warnings.warn(
            f"Analytical calibration input for op {op_name!r} (class={op_class}, precision={precision!r}) "
            f"falls outside the calibrated feature range and will be extrapolated: " + "; ".join(violations),
            RuntimeWarning,
            stacklevel=2,
        )


def _resolve_runtime_calibration(
    *,
    system: str | None,
    phase: str | None,
    op_class: str,
    op_name: str | None,
    precision: str | None,
    calibration_path: str | None = None,
):
    if calibration_path is not None and not Path(calibration_path).is_file():
        raise ValueError(f"Analytical calibration file does not exist: {calibration_path}")
    table = _cached_calibration_table(str(calibration_path or default_calibration_path()))
    match = resolve_calibration_profile(
        table,
        system=system,
        phase=phase,
        op_class=op_class,
        op_name=op_name,
        precision=precision,
    )
    if match is None:
        return None
    if match.profile.model_kind == "piecewise_linear_us_per_layer":
        return match
    # Feature definitions changed: old memory/MLA/MoE fit coefficients cannot
    # safely consume the corrected features. FLOPs-only GEMM fits remain valid.
    shape_changed = op_class in {"ContextMLA", "GenerationMLA", "MLAModule", "MLABmm"} or op_class.endswith("MoE")
    memory_changed = (op_class == "GEMM" or precision == "fp8_block") and bool(match.profile.coefficients.get("memory_bytes", 0))
    nvfp4_memory_changed = precision == "nvfp4" and any(
        "memory_bytes" in key and value for key, value in match.profile.coefficients.items()
    )
    required_version = 3 if nvfp4_memory_changed else 2
    raw_profile = table.get("profiles", {}).get(match.lookup_key, {})
    version = raw_profile.get("feature_version", table.get("feature_version", 1))
    if (shape_changed or memory_changed or nvfp4_memory_changed) and version != required_version:
        warnings.warn(
            f"Ignoring legacy analytical calibration {match.lookup_key!r}: corrected features "
            f"require refitting with feature_version={required_version}; using the formula model.",
            RuntimeWarning, stacklevel=2,
        )
        return None
    return match


def _resolve_latency_seconds(request: AnalyticalSimulationRequest) -> float | None:
    latency_s = _lookup_float(request, "latency_s", "latency_seconds")
    if latency_s is not None:
        return latency_s
    latency_ms = _lookup_float(request, "latency_ms")
    if latency_ms is not None:
        return latency_ms / 1000.0
    latency_us = _lookup_float(request, "latency_us")
    if latency_us is not None:
        return latency_us / 1_000_000.0
    latency_ns = _lookup_float(request, "latency_ns", "path_latency_ns")
    if latency_ns is not None:
        return latency_ns / 1_000_000_000.0
    return None


def _resolve_payload_bytes(request: AnalyticalSimulationRequest) -> float | None:
    payload_bytes = _lookup_float(
        request,
        "payload_bytes",
        "data_size_bytes",
        "communication_size_bytes",
        "message_size_bytes",
        "bytes",
    )
    if payload_bytes is not None:
        return payload_bytes
    payload_bits = _lookup_float(
        request,
        "payload_bits",
        "data_size_bits",
        "communication_size_bits",
        "message_size_bits",
        "bits",
    )
    if payload_bits is not None:
        return payload_bits / 8.0
    return None


def _resolve_bandwidth_bytes_per_s(request: AnalyticalSimulationRequest) -> float | None:
    bandwidth_bytes = _lookup_float(
        request,
        "bandwidth_bytes_per_s",
        "bandwidth_bytes",
        "allocated_bandwidth_bytes_per_s",
    )
    if bandwidth_bytes is not None:
        return bandwidth_bytes
    bandwidth_bps = _lookup_float(
        request,
        "bandwidth_bps",
        "allocated_bandwidth_bps",
        "link_bandwidth_bps",
    )
    if bandwidth_bps is not None:
        return bandwidth_bps / 8.0
    return None


def _infer_peak_flops_per_s(request: AnalyticalSimulationRequest, precision: str | None) -> float | None:
    system_name = _lookup_str(request, "system", "system_name", "gpu_type")
    if not system_name:
        return None
    spec = _load_system_spec(system_name)
    gpu = spec.get("gpu", {})
    for key in _precision_to_flops_keys(precision):
        value = gpu.get(key)
        if value is not None:
            return float(value)
    return None


def _infer_hbm_bandwidth_per_s(request: AnalyticalSimulationRequest) -> float | None:
    """从系统规格读取标称 HBM 带宽（字节/秒）。缺失时返回 None，Roofline 退化为纯算力。"""
    system_name = _lookup_str(request, "system", "system_name", "gpu_type")
    if not system_name:
        return None
    try:
        spec = _load_system_spec(system_name)
    except ValueError:
        return None
    value = spec.get("gpu", {}).get("hbm_bandwidth_bytes_per_s")
    return float(value) if value is not None else None


def _resolve_op_flops(request: AnalyticalSimulationRequest) -> float | None:
    explicit = _lookup_float(request, "op_flops", "flops", "num_flops", "floating_point_ops")
    if explicit is not None:
        return explicit
    return _infer_op_flops_from_params(request)


def _infer_op_flops_from_params(request: AnalyticalSimulationRequest) -> float | None:
    op_class = str(request.op_class or "").strip()
    if not op_class:
        return None

    if op_class == "GEMM":
        return _infer_gemm_flops(request)
    if op_class == "Embedding":
        return _infer_embedding_flops(request)
    if op_class == "ElementWise":
        return _infer_elementwise_flops(request)
    if op_class == "DeepSeekV4MHCModule":
        return _infer_deepseek_v4_mhc_flops(request)
    if op_class == "MLAModule":
        return _infer_mla_module_flops(request)
    if op_class == "ContextMLA":
        return _infer_context_mla_flops(request)
    if op_class == "GenerationMLA":
        return _infer_generation_mla_flops(request)
    if op_class == "MLABmm":
        return _infer_mla_bmm_flops(request)
    if op_class in {"ContextDeepSeekV4AttentionModule", "GenerationDeepSeekV4AttentionModule"}:
        return _infer_deepseek_v4_attention_flops(request)
    if op_class in {"ContextAttention", "GenerationAttention"}:
        return _infer_attention_flops(request)
    if op_class == "MoE" or op_class.endswith("MoE"):
        # 同时覆盖 TrtLLMWideEPMoE（MoE 计算类，区别于 *Dispatch 通信类）。
        return _infer_moe_flops(request)
    return None


def _infer_gemm_flops(request: AnalyticalSimulationRequest) -> float | None:
    m = _effective_token_count(request)
    n = _lookup_float(request, "n")
    k = _lookup_float(request, "k")
    if m is None or n is None or k is None:
        return None
    return 2.0 * m * n * k


def _gemm_memory_bytes(request: AnalyticalSimulationRequest) -> float | None:
    return _gemm_memory_features(request).get("memory_bytes")


def _gemm_memory_features(request: AnalyticalSimulationRequest) -> dict[str, float]:
    m = _effective_token_count(request)
    n = _lookup_float(request, "n")
    k = _lookup_float(request, "k")
    if m is None or n is None or k is None:
        return {}
    layers = _layer_count(request)
    m /= layers
    precision = _resolve_request_precision(request)
    activation_dtype = _lookup_str(request, "activation_dtype") or precision
    weight_dtype = _lookup_str(request, "weight_dtype") or precision
    output_dtype = _lookup_str(request, "output_dtype") or ("bfloat16" if precision in {"mxfp4", "nvfp4"} else activation_dtype)
    # One read of A(M,K) and B(K,N), one write of C(M,N) PER LAYER.
    # Folded layers use distinct weights, not one cached shared matrix.
    activation = layers * m * k * _precision_bytes(activation_dtype)
    weights = layers * k * n * _precision_bytes(weight_dtype)
    output = layers * m * n * _precision_bytes(output_dtype)
    scales = layers * (
        _block_scale_bytes(request, m, k, activation_dtype, weight=False)
        + _block_scale_bytes(request, k, n, weight_dtype, weight=True)
        + _block_scale_bytes(request, m, n, output_dtype, weight=False)
    )
    return {"memory_bytes": activation + weights + output + scales,
            "input_memory_bytes": activation, "weight_memory_bytes": weights,
            "output_memory_bytes": output, "scale_memory_bytes": scales}


def _infer_embedding_flops(request: AnalyticalSimulationRequest) -> float | None:
    tokens = _effective_token_count(request)
    hidden = _lookup_float(request, "column_size", "dim_out", "hidden_size")
    if tokens is None or hidden is None:
        return None
    return tokens * hidden


def _infer_elementwise_flops(request: AnalyticalSimulationRequest) -> float | None:
    tokens = _effective_token_count(request)
    width = _lookup_float(request, "dim_out", "dim_in", "hidden_size")
    if tokens is None or width is None:
        return None
    width = max(
        width,
        _lookup_float(request, "dim_in", default=width) or width,
        _lookup_float(request, "dim_out", default=width) or width,
    )
    return tokens * width


def _infer_deepseek_v4_mhc_flops(request: AnalyticalSimulationRequest) -> float | None:
    tokens = _effective_token_count(request)
    hidden = _lookup_float(request, "hidden_size")
    hc_mult = _lookup_float(request, "hc_mult", default=1.0) or 1.0
    sinkhorn_iters = _lookup_float(request, "sinkhorn_iters", default=1.0) or 1.0
    if tokens is None or hidden is None:
        return None
    phase = str(_lookup_str(request, "op") or "").lower()
    phase_factor = 1.0 if phase == "pre" else 0.5 if phase == "post" else 1.0
    return tokens * hidden * hc_mult * sinkhorn_iters * phase_factor


def _infer_deepseek_v4_attention_flops(request: AnalyticalSimulationRequest) -> float | None:
    features = _attention_features(request)
    return features["projection_flops"] + features["attention_flops"]


def _infer_mla_module_flops(request: AnalyticalSimulationRequest) -> float | None:
    features = _mla_module_features(request)
    return features["attention_flops"] + features["bmm_flops"]


def _infer_context_mla_flops(request: AnalyticalSimulationRequest) -> float | None:
    features = _context_mla_features(request)
    return features["projection_flops"] + features["attention_flops"]


def _infer_generation_mla_flops(request: AnalyticalSimulationRequest) -> float | None:
    features = _generation_mla_features(request)
    return features["attention_flops"] + features["bmm_flops"]


def _infer_mla_bmm_flops(request: AnalyticalSimulationRequest) -> float | None:
    features = _mla_bmm_features(request)
    return features["bmm_flops"]


def _infer_attention_flops(request: AnalyticalSimulationRequest) -> float | None:
    tokens = _effective_token_count(request)
    num_heads = _lookup_float(request, "n")
    head_size = _lookup_float(request, "head_size")
    window = _lookup_float(request, "window_size", default=_lookup_float(request, "s", default=tokens) or tokens) or tokens
    if tokens is None or num_heads is None or head_size is None:
        return None
    return 4.0 * tokens * num_heads * head_size * min(window, _lookup_float(request, "s", default=window) or window)


def _infer_moe_flops(request: AnalyticalSimulationRequest) -> float | None:
    features = _moe_features(request)
    return features["expert_flops"] + features["routing_flops"]


def _precision_to_flops_keys(precision: str | None) -> tuple[str, ...]:
    normalized = _normalize_precision(precision)
    mapping = {
        "bfloat16": ("bfloat16_tc_flops",),
        "bf16": ("bfloat16_tc_flops",),
        "float32": ("float32_tc_flops",),
        "fp32": ("float32_tc_flops",),
        "fp8": ("fp8_tc_flops", "int8_tc_flops"),
        "fp8_block": ("fp8_tc_flops", "int8_tc_flops"),
        # 纯 FP8 格式使用 FP8 峰值，混合精度需要单独校准。
        "mxfp8": ("fp8_tc_flops", "int8_tc_flops"),
        "mxfp8_e4m3": ("fp8_tc_flops", "int8_tc_flops"),
        "fp8_e4m3": ("fp8_tc_flops", "int8_tc_flops"),
        "fp8_e5m2": ("fp8_tc_flops", "int8_tc_flops"),
        "ocp_fp8": ("fp8_tc_flops", "int8_tc_flops"),
        "fp4": ("fp4_tc_flops",),
        "nvfp4": ("fp4_tc_flops",),
        # W4A16 的 FP4 峰值是乐观上界，实际吞吐需要校准。
        "w4a16_mxfp4": ("fp4_tc_flops",),
        "mxfp4": ("fp4_tc_flops",),
        "int8": ("int8_tc_flops",),
        # Prefer a distinct FP16 value, while retaining compatibility with
        # existing profiles that only provide a BF16 tensor-core peak.
        "half": ("float16_tc_flops", "bfloat16_tc_flops"),
        "float16": ("float16_tc_flops", "bfloat16_tc_flops"),
        "fp16": ("float16_tc_flops", "bfloat16_tc_flops"),
    }
    keys = mapping.get(normalized)
    if keys is not None:
        return keys
    # 未知 / 缺失的精度标签不再静默降级：静默回落到 BF16 峰值会改变 compute 时延，
    # 且 details.precision 仍记录原标签，从结果里看不出降级，必须显式告警。
    fallback = ("bfloat16_tc_flops",)
    if normalized is None:
        detail = "no precision/quant_mode label was supplied"
    else:
        detail = f"unknown precision/quant_mode label {normalized!r} has no peak-FLOPs mapping"
    warnings.warn(
        f"Analytical peak-FLOPs fallback: {detail}; using {fallback[0]!r}. "
        "This silently assumes a BF16 peak and can shift compute timing; "
        "add an explicit entry to _precision_to_flops_keys() instead.",
        RuntimeWarning,
        stacklevel=2,
    )
    return fallback


def _normalize_precision(precision: str | None) -> str | None:
    if precision is None:
        return None
    return str(precision).strip().lower()


def _resolve_request_precision(request: AnalyticalSimulationRequest) -> str | None:
    """统一从直接精度、量化模式和 MLA 子字段里提取可用于校准的精度标签。

    这样 FallbackOp / MLA / Attention 这类会携带多个 quant 字段的算子，不会因为只看
    `precision` 而丢失实际精度信息。
    """
    precision = _normalize_precision(_lookup_str(request, "precision", "compute_precision"))
    if precision:
        return precision

    if request.op_class in {"ContextMLA", "GenerationMLA", "MLAModule", "ContextAttention", "GenerationAttention"}:
        compute_dtype = _normalize_precision(_lookup_str(request, "attention_compute_dtype", "fmha_quant_mode"))
        if not compute_dtype:
            raise ValueError(
                f"{request.op_class} requires attention_compute_dtype or fmha_quant_mode; "
                "KV storage dtype and GEMM projection dtype do not specify Attention compute precision."
            )
        return compute_dtype

    quant_mode = _normalize_precision(_lookup_str(request, "quant_mode"))
    if quant_mode:
        return quant_mode

    for key in ("gemm_quant_mode", "fmha_quant_mode", "kvcache_quant_mode", "kv_cache_dtype"):
        value = _normalize_precision(_lookup_str(request, key))
        if value:
            return value
    return None


def _lookup_float(request: AnalyticalSimulationRequest, *keys: str, default: float | None = None) -> float | None:
    for container in (request.runtime_kwargs, request.params):
        for key in keys:
            value = container.get(key)
            if value is None:
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return default


def _lookup_str(request: AnalyticalSimulationRequest, *keys: str) -> str | None:
    for container in (request.runtime_kwargs, request.params):
        for key in keys:
            value = container.get(key)
            if value is None:
                continue
            text = str(value).strip()
            if text:
                return text
    return None


def _lookup_str_from_context(request: AnalyticalSimulationRequest, key: str) -> str | None:
    value = request.runtime_kwargs.get("dependency_context", {})
    if isinstance(value, dict):
        raw = value.get(key)
        if raw is not None:
            text = str(raw).strip()
            if text:
                return text
    return None


def _lookup_bool(request: AnalyticalSimulationRequest, *keys: str, default: bool = False) -> bool:
    for container in (request.runtime_kwargs, request.params):
        for key in keys:
            value = container.get(key)
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                normalized = value.strip().lower()
                if normalized in {"true", "1", "yes", "y"}:
                    return True
                if normalized in {"false", "0", "no", "n"}:
                    return False
            if value is not None:
                return bool(value)
    return default


def _as_nonnegative(value: float | None) -> float:
    if value is None:
        return 0.0
    return max(float(value), 0.0)


@lru_cache(maxsize=None)
def _load_system_spec(system_name: str) -> dict[str, Any]:
    spec_path = _ANALYTICAL_SYSTEMS_DIR / f"{system_name}.yaml"
    if not spec_path.exists():
        raise ValueError(f"Analytical system YAML not found for system={system_name!r}")
    payload = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid analytical system YAML: {spec_path}")
    return payload


@lru_cache(maxsize=1)
def _cached_calibration_table(path: str) -> dict[str, Any]:
    return load_calibration_table(path)


@dataclass(frozen=True)
class AnalyticalMemoryProfile:
    """Per-rank capacity estimates, independent of scheduling state."""
    weight_bytes: float
    kv_bytes_per_token: float
    workspace: Callable[[int, int], float]


def build_analytical_memory_profile(payload, parallelism, *, beam_width=1, weight_overhead_fraction=.01):
    """Estimate resident weights, KV and workspace without a timing database."""
    import dataclasses
    from types import SimpleNamespace
    from aiconfigurator.sdk import common
    from aiconfigurator.sdk.config import ModelConfig
    from aiconfigurator.sdk.models import get_model
    from aiconfigurator.sdk.backends.factory import get_backend

    enums = {"gemm_quant_mode": common.GEMMQuantMode, "moe_quant_mode": common.MoEQuantMode,
             "kvcache_quant_mode": common.KVCacheQuantMode, "fmha_quant_mode": common.FMHAQuantMode,
             "comm_quant_mode": common.CommQuantMode}
    kwargs = {key: value for key, value in payload.get("model_config", {}).items()
              if key in {f.name for f in dataclasses.fields(ModelConfig)}}
    for key, enum in enums.items():
        if isinstance(kwargs.get(key), str):
            kwargs[key] = enum[kwargs[key]]
    kwargs.update(parallelism)
    model = get_model(str(payload["model_name"]), ModelConfig(**kwargs), str(payload["backend"]))
    backend = get_backend(str(payload["backend"]))
    weights = sum(float(op.get_weights()) for op in model.context_ops + model.encoder_ops)
    if not math.isfinite(weights) or weights <= 0:
        raise ValueError("Cannot infer positive resident model weights for capacity admission")
    # Native weight formulas use fractional uniform EP sharding. Bound the
    # largest shard when expert counts are not divisible by EP (e.g. 256/24).
    experts = getattr(model, "_num_experts", 0)
    ep = model.config.moe_ep_size or 1
    if experts:
        weights *= math.ceil(experts/ep)*ep/experts
    weights *= 1+float(weight_overhead_fraction)
    # Explicit runtime reserve accounts for NCCL/CUDA/framework allocations;
    # the native method supplies only its family-specific workspace estimate.
    dummy_db = SimpleNamespace(system_spec={"misc": {"nccl_mem": {1: 0, 2: 0, 4: 0, 8: 0}, "other_mem": 0}})
    def workspace(batch, tokens):
        result = backend._get_memory_usage(model, dummy_db, batch_size=batch,
            beam_width=beam_width, isl=tokens, osl=0,
            num_tokens=batch*tokens, max_seq_len=0)
        return float(result["activations"])*1024**3
    return AnalyticalMemoryProfile(weights,
        float(model.get_kvcache_bytes_per_sequence(1))*beam_width, workspace)


def analytical_kv_capacity(capacity, usable, weights, runtime, workspace=0, *,
                           free_fraction=None, static_fraction=None):
    """KV budget in bytes; fraction denominators match TRT/SGLang semantics."""
    free = max(0.0, usable-weights-runtime-workspace)
    if free_fraction is not None:
        return free*free_fraction
    if static_fraction is not None:
        return min(free, max(0.0, capacity*static_fraction-weights))
    return free


def analytical_kv_bytes(tokens, block_tokens, bytes_per_token):
    return math.ceil(tokens/block_tokens)*block_tokens*bytes_per_token
