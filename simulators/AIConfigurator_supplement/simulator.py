from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from threading import Lock
from typing import Any


_SUPPLEMENT_DIR = Path(__file__).resolve().parent
_CSV_INDEX_CACHE: dict[tuple[str, str], dict[tuple[object, ...], float]] = {}
_CSV_SAMPLE_CACHE: dict[tuple[str, tuple[str, ...]], list[tuple[tuple[object, ...], float]]] = {}
_CSV_INDEX_LOCK = Lock()
_REPORT_LOCK = Lock()
_REPO_ROOT = _SUPPLEMENT_DIR.parents[1]
_DTYPE_ALIASES = {
    "w8a8": "w8a8_int8",
    "w8a8_int": "w8a8_int8",
}
_DEFAULT_PERFORMANCE_FRAMEWORK = "SGLang"
_DP_SHARDED_COMPUTE_CLASSES = {
    "Embedding",
    "ElementWise",
    "GEMM",
    "MoE",
    "ContextMLA",
    "GenerationMLA",
    "MLABmm",
}


def run_aiconfigurator_supplement(
    *,
    op_name: str,
    op_class: str,
    op_type: str,
    params: dict[str, Any] | None = None,
    runtime_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve a compute timing from the device CSV database.

    An exact lookup is preferred. When a shape is missing, a fitted or
    workload-scaled estimate may be returned with ``details.estimated=True``
    and ``details.needs_measurement=True``. Placeholder timings are disabled:
    if neither a lookup nor an estimate is available, raises RuntimeError.
    Callers must ensure the device data directory contains the required
    CSV/parquet files and device_memory.json.
    """
    params = dict(params or {})
    runtime_kwargs = dict(runtime_kwargs or {})
    csv_result = _query_device_csv(
        op_class=op_class,
        op_type=op_type,
        op_name=op_name,
        params=params,
        runtime_kwargs=runtime_kwargs,
    )
    if csv_result is not None:
        report_runtime_kwargs = _query_runtime_kwargs(
            op_class=op_class, params=params, runtime_kwargs=runtime_kwargs
        )
        _write_lookup_report(
            op_name=op_name,
            op_class=op_class,
            op_type=op_type,
            params=params,
            runtime_kwargs=report_runtime_kwargs,
            result=csv_result,
        )
        return csv_result

    gpu_type = _topology_gpu_type(runtime_kwargs.get("topology_config"))
    data_dir = _SUPPLEMENT_DIR / "data" / f"mx-{gpu_type}-data" if gpu_type else None
    detail_lines = [
        f"op_name={op_name!r}",
        f"op_class={op_class!r}",
        f"op_type={op_type!r}",
        f"gpu_type={gpu_type!r}",
        f"data_dir={data_dir}",
        f"params={_normalize_mapping(params)}",
        f"runtime_kwargs={_normalize_mapping(runtime_kwargs)}",
    ]
    if op_class in {"Embedding", "ElementWise"} and data_dir is not None:
        mem_path = data_dir / "device_memory.json"
        detail_lines.append(f"device_memory.json exists={mem_path.exists()}")
        if not mem_path.exists():
            detail_lines.append("HINT: Embedding/ElementWise require device_memory.json with memory_bandwidth.peak_bytes_per_s")
    raise RuntimeError(
        "AIConfigurator supplement: no lookup or fitted result available; placeholders are disabled.\n"
        + "\n".join(f"  {line}" for line in detail_lines)
    )


def _query_device_csv(
    *,
    op_class: str,
    op_type: str,
    op_name: str | None = None,
    params: dict[str, Any],
    runtime_kwargs: dict[str, Any],
) -> dict[str, Any] | None:
    """Return a compute timing from the active device CSV, or None.

    An exact lookup is attempted first; a missing shape may be resolved by
    log-linear interpolation / workload scaling and is then flagged as an
    estimate in ``details``. Only compute operators are eligible.
    Communication remains owned by MComm, and data files are loaded lazily
    per device and operator family.
    """
    if op_type not in {"compute", "fallback"}:
        return None
    gpu_type = _topology_gpu_type(runtime_kwargs.get("topology_config"))
    if not gpu_type:
        return None
    data_dir = _SUPPLEMENT_DIR / "data" / f"mx-{gpu_type}-data"
    if not data_dir.is_dir():
        return None

    if op_class in _DP_SHARDED_COMPUTE_CLASSES:
        runtime_kwargs = _query_runtime_kwargs(
            op_class=op_class, params=params, runtime_kwargs=runtime_kwargs
        )

    if op_class in {"Embedding", "ElementWise"}:
        return _memory_formula_result(
            data_dir=data_dir,
            op_class=op_class,
            params=params,
            runtime_kwargs=runtime_kwargs,
        )

    if op_class == "GEMM":
        scale_num_tokens = max(_as_int(params.get("scale_num_tokens"), default=1), 1)
        key = (
            _performance_framework(params, runtime_kwargs),
            _normalized_dtype(params.get("quant_mode")),
            max(_as_int(runtime_kwargs.get("x"), default=1) // scale_num_tokens, 1),
            _as_int(params.get("n"), default=0),
            _as_int(params.get("k"), default=0),
        )
        latency = _get_csv_index(data_dir=data_dir, family="gemm").get(key)
        result = _csv_lookup_result(latency=latency, data_dir=data_dir, family="gemm", key=key)
        result = result or _fitted_csv_result(
            path=data_dir / "gemm_perf.csv", key=key,
            columns=("framework", "gemm_dtype", "m", "n", "k"), x_index=2,
            strict_indices=(0, 1), shape_indices=(3, 4), workload_scale=_gemm_shape_scale,
        )
        if result is None:
            return None
        result = _bound_gemm_estimate(result, key=key, data_dir=data_dir)
        # GEMM CSV rows measure one invocation.  In the reference workload,
        # scale_factor is the number of repeated transformer-layer invocations;
        # scale_num_tokens remains part of the batch-shape key above.  Keep the
        # lookup key unchanged and scale only the returned duration.
        result = _apply_scale_factor(result, params)
        return result

    if op_class == "MoE":
        key = (
            _performance_framework(params, runtime_kwargs),
            _normalized_dtype(params.get("quant_mode")),
            max(_as_int(runtime_kwargs.get("x"), default=1), 1),
            _as_int(params.get("hidden_size"), default=0),
            _as_int(params.get("inter_size"), default=0),
            _as_int(params.get("topk"), default=0),
            _as_int(params.get("num_experts"), default=0),
            _as_int(params.get("moe_tp_size"), default=0),
            _as_int(params.get("moe_ep_size"), default=0),
        )
        latency = _get_csv_index(data_dir=data_dir, family="moe").get(key)
        result = _csv_lookup_result(latency=latency, data_dir=data_dir, family="moe", key=key)
        result = result or _fitted_csv_result(
            path=data_dir / "moe_perf.csv", key=key,
            columns=("framework", "moe_dtype", "num_tokens", "hidden_size", "inter_size", "topk", "num_experts", "moe_tp_size", "moe_ep_size"),
            x_index=2, strict_indices=(0, 1), shape_indices=(3, 4, 5, 6, 7, 8),
            workload_scale=_moe_shape_scale,
        )
        if result is None:
            return None
        result = _apply_scale_factor(result, params)
        return result

    if op_class == "FallbackOp":
        result = _query_fallback_components(data_dir=data_dir, params=params, runtime_kwargs=runtime_kwargs)
        return None if result is None else _apply_scale_factor(result, params)

    return None


def _apply_scale_factor(result: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """Apply workload repetition count without changing the performance key."""
    scale_factor = max(_as_int(params.get("scale_factor"), default=1), 0)
    if scale_factor == 1:
        return result
    scaled = dict(result)
    details = dict(result.get("details") or {})
    base_duration_ms = float(result.get("duration_ms", 0.0))
    scaled_duration_ms = base_duration_ms * scale_factor
    scaled["duration_ms"] = scaled_duration_ms
    details.update({
        "base_duration_ms": base_duration_ms,
        "scale_factor": scale_factor,
        "scale_formula": "single_invocation_latency * scale_factor",
        "scaled_duration_ms": scaled_duration_ms,
    })
    scaled["details"] = details
    return scaled


def _attention_local_runtime(runtime_kwargs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """Convert global serving batch/token counts to one attention-DP rank."""
    scope = runtime_kwargs.get("attention_dp_input_scope", "global")
    if scope not in {"global", "local"}:
        raise ValueError("attention_dp_input_scope must be 'global' or 'local'")
    if scope == "local":
        return {}
    dp = max(_as_int(params.get("attention_dp_size"), default=1), 1)
    if dp <= 1:
        return {}
    updates: dict[str, Any] = {}
    for key in ("batch_size", "x"):
        if key in runtime_kwargs:
            value = max(_as_int(runtime_kwargs.get(key), default=1), 1)
            updates[key] = max((value + dp - 1) // dp, 1)
    return updates


def _query_runtime_kwargs(
    *, op_class: str, params: dict[str, Any], runtime_kwargs: dict[str, Any]
) -> dict[str, Any]:
    """Return the runtime shape seen by one Attention-DP rank.

    Core compute calls already mark their request shard local. Legacy global
    calls are normalized once here. Fallback containers forward the original
    scope to each child, and normalized copies stay local on repeated calls.
    Communication keeps its global runtime separately.
    """
    if op_class not in _DP_SHARDED_COMPUTE_CLASSES:
        return dict(runtime_kwargs)
    local_runtime = _attention_local_runtime(runtime_kwargs, params)
    return {**runtime_kwargs, **local_runtime, "attention_dp_input_scope": "local"}


def _bound_gemm_estimate(
    result: dict, *, key: tuple, data_dir: Path, decode_output_projection: bool = False,
) -> dict:
    """Bound a fitted GEMM by streaming A/B/C once from/to device HBM.

    This is an explicit uncached-weight estimate, not a correction to measured
    samples. Use the existing analytical byte model, with no fitted efficiency.
    """
    if result['details'].get('source_mode') != 'aiconfigurator_supplement_csv_fit':
        return result
    from simulators.Analytics.analytical_model import (
        AnalyticalSimulationRequest, _gemm_memory_features,
    )
    path = data_dir / 'device_memory.json'
    if not path.exists():
        raise ValueError(f'Fitted GEMM requires HBM bandwidth in {path}; no unbounded batch extrapolation is allowed')
    bandwidth = float(json.loads(path.read_text())['memory_bandwidth']['peak_bytes_per_s'])
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError(f'Invalid GEMM HBM bandwidth in {path}')
    precision = {'w8a8_int8': 'int8', 'sq': 'int8', 'int8_wo': 'int8',
                 'int4_wo': 'fp4'}.get(key[1], key[1])
    supported = {'int8', 'bfloat16', 'float16', 'fp16', 'fp32', 'float32',
                 'fp8', 'fp8_block', 'fp8_static', 'fp8_ootb', 'mxfp4', 'nvfp4', 'fp4'}
    if precision not in supported:
        raise ValueError(f'No memory layout for fitted GEMM dtype {key[1]!r}')
    if precision in {'fp8_static', 'fp8_ootb'}:
        precision = 'fp8'
    params = dict(n=key[3], k=key[4], quant_mode=precision, scale_factor=1)
    if key[1] in {'int8_wo', 'int4_wo'}:
        params.update(activation_dtype='bfloat16', output_dtype='bfloat16')
    def memory_features(shape_params):
        return _gemm_memory_features(AnalyticalSimulationRequest(
            op_name='gemm_fit_bound', op_class='GEMM', op_type='compute',
            params=shape_params, runtime_kwargs=dict(x=key[2], batch_size=key[2])))

    memory = memory_features(params)
    floor = memory['memory_bytes'] / bandwidth * 1000
    previous = result['duration_ms']
    estimate = previous
    method = 'max(csv_shape_estimate_ms, memory_bytes / peak_hbm_bytes_per_s * 1000)'
    extra = {}
    details = result['details']
    source_shape = details.get('fit_source_dimensions', [])
    if (decode_output_projection
            and details.get('fit_method') == 'nearest_shape_log_linear_interpolation'
            and len(source_shape) == 2
            and source_shape[0] == key[3] and 0 < source_shape[1] < key[4]):
        # Preserve the smaller-K sample's overhead. Model only the added
        # bytes at peak HBM bandwidth. This is a streaming estimate, not a
        # measurement or a model of how compute efficiency changes with K.
        anchor_ms = previous / details['fit_shape_scale']
        source_bytes = memory_features({**params, 'k': source_shape[1]})['memory_bytes']
        incremental_ms = (memory['memory_bytes'] - source_bytes) / bandwidth * 1000
        estimate = anchor_ms + incremental_ms
        method = 'max(anchor_latency_ms + incremental_hbm_ms, target_hbm_floor_ms)'
        extra = dict(gemm_shape_estimate='decode_projection_incremental_hbm',
                     gemm_anchor_latency_ms=anchor_ms,
                     gemm_incremental_hbm_ms=incremental_ms)
    return {**result, 'duration_ms': max(estimate, floor), 'details': {
        **result['details'], 'fit_unbounded_duration_ms': previous,
        **extra,
        'gemm_memory_bound_ms': floor, 'gemm_memory_features': memory,
        'bandwidth_bytes_per_s': bandwidth,
        'memory_assumption': 'stream A/B/C once per invocation; weights are not assumed cached',
        'estimate_formula': method,
        'needs_measurement': True,
    }}


def _query_mla_csv(*, path: Path, key: tuple, params: dict,
                   runtime_kwargs: dict) -> dict | None:
    """Match execution metadata before either exact shape lookup or fitting."""
    policy = runtime_kwargs.get('supplement_mla_match_policy', 'strict')
    if not isinstance(policy, str) or policy not in {'strict', 'compatible'}:
        raise ValueError('supplement_mla_match_policy must be strict or compatible')
    if not path.exists():
        return None
    rows = _mla_rows(path)
    rows = [r for r in rows if r.get('framework') == key[0]
            and r.get('op_name') == key[1] and r.get('mla_dtype') == key[2]]
    if not rows:
        return None
    kv = params.get('kv_cache_dtype') or params.get('kvcache_quant_mode')
    expected = {
        'kernel_source': params.get('attention_backend'),
        'kv_cache_dtype': kv,
        'device': runtime_kwargs.get('mla_device') or params.get('mla_device'),
        'version': runtime_kwargs.get('mla_version') or params.get('mla_version'),
    }
    aliases = {'w8a8_int8': 'int8', 'bf16': 'bfloat16', 'fa3': 'flash_attention'}
    def normalize(value):
        value = str(value or '').strip().lower()
        return aliases.get(value, value)
    fields = ('kernel_source', 'kv_cache_dtype', 'device', 'version')
    def issues(row):
        result = []
        for field in fields:
            actual = normalize(row.get(field))
            requested = normalize(expected[field])
            if not actual or 'generic' in actual or actual in {'unknown', 'unspecified'}:
                result.append(f'{field}: unverified table value {row.get(field)!r}')
            if not requested:
                result.append(f'{field}: not specified in request')
            if requested and requested != actual:
                result.append(f'{field}: requested {expected[field]!r}, table {row.get(field)!r}')
        return result
    exact_metadata = [r for r in rows if not issues(r)]
    if exact_metadata:
        rows = exact_metadata
    elif policy == 'strict':
        raise ValueError(f'MLA execution metadata does not match {path}: {issues(rows[0])}. '
                         'Supply matching measurements or explicitly select supplement_mla_match_policy=compatible.')
    if not exact_metadata and policy == 'compatible':
        fewest_issues = min(len(issues(r)) for r in rows)
        rows = [r for r in rows if len(issues(r)) == fewest_issues]
    # Even compatibility mode must not merge timings from distinct kernels,
    # precisions, devices or versions into a single average.
    signatures = {tuple(r.get(f) for f in fields) for r in rows}
    if len(signatures) != 1:
        raise ValueError(f'Ambiguous MLA execution metadata in {path}; specify mla_device, mla_version, KV dtype and attention_backend')
    selected = rows[0]
    columns = ('framework','op_name','mla_dtype','num_heads','batch_size','isl','tp_size','step')
    samples = [(tuple(_coerce_csv_value(r[c], key[i]) for i,c in enumerate(columns)), float(r['latency'])) for r in rows]
    hits = [value for shape,value in samples if shape == key]
    result = _csv_lookup_result(latency=sum(hits)/len(hits) if hits else None,
        data_dir=path.parent, family=path.stem.removesuffix('_perf'), key=key)
    result = result or _fitted_csv_result(path=path, key=key, columns=columns,
        x_index=4, strict_indices=(0,1,2), shape_indices=(3,5,6,7),
        workload_scale=_mla_shape_scale, samples_override=samples)
    if result is None:
        return None
    mismatches = issues(selected)
    result['details'].update(mla_match_policy=policy,
        mla_table_metadata={f:selected.get(f) for f in fields},
        mla_requested_metadata=expected, mla_metadata_issues=mismatches,
        mla_metadata_match=not mismatches,
        mla_unchecked_fields=[f for f in fields if not expected[f]])
    if mismatches:
        result['details'].update(source_mode='aiconfigurator_supplement_csv_fit',
            shape_lookup_exact=bool(hits), lookup_exact=False,
            source_type='compatibility_estimate', needs_measurement=True,
            fit_method=result['details'].get('fit_method','explicit_metadata_compatibility'))
    return result


_MLA_ROWS_CACHE: dict[Path, list[dict]] = {}


def _mla_rows(path: Path) -> list[dict]:
    # Immutable experiment tables, loaded once per process like the other CSVs.
    if path not in _MLA_ROWS_CACHE:
        with path.open(newline='', encoding='utf-8') as handle:
            _MLA_ROWS_CACHE[path] = list(csv.DictReader(handle))
    return _MLA_ROWS_CACHE[path]


def _fitted_csv_result(
    *,
    path: Path,
    key: tuple[object, ...],
    columns: tuple[str, ...],
    x_index: int,
    strict_indices: tuple[int, ...],
    shape_indices: tuple[int, ...],
    workload_scale: Any,
    samples_override: list | None = None,
) -> dict[str, Any] | None:
    """Estimate a CSV-backed operator from compatible CSV-backed samples.

    Framework and dtype are never substituted.  We first use the identical
    shape and fit latency in log(x)/log(latency) space.  If that shape was not
    recorded, a nearest CSV-backed shape under the same framework and dtype
    is selected and scaled by an operator-specific work estimate.
    """
    samples = (samples_override if samples_override is not None else
               _get_csv_samples(path=path, columns=columns, target_key=key))
    compatible = [sample for sample in samples if all(sample[0][index] == key[index] for index in strict_indices)]
    if not compatible:
        return None

    target_shape = tuple(key[index] for index in shape_indices)
    groups: dict[tuple[object, ...], list[tuple[tuple[object, ...], float]]] = {}
    for sample in compatible:
        groups.setdefault(tuple(sample[0][index] for index in shape_indices), []).append(sample)
    if not groups:
        return None

    exact_shape = target_shape in groups
    source_shape = target_shape if exact_shape else min(
        groups,
        key=lambda shape: _shape_distance(target_shape, shape),
    )
    points_by_x: dict[int, list[float]] = {}
    for sample_key, latency in groups[source_shape]:
        x = max(_as_int(sample_key[x_index], default=1), 1)
        if latency > 0:
            points_by_x.setdefault(x, []).append(latency)
    points = sorted((x, sum(values) / len(values)) for x, values in points_by_x.items())
    if not points:
        return None

    target_x = max(_as_int(key[x_index], default=1), 1)
    shape_factor = 1.0 if exact_shape else max(float(workload_scale(key, source_shape, shape_indices)), 1e-9)
    if len(points) == 1:
        base_x, base_latency = points[0]
        latency = base_latency * (target_x / base_x) * shape_factor
        method = "single_point_workload_scaled"
        sample_points = points
    else:
        lower, upper = _bracketing_points(points, target_x)
        latency = _log_linear_latency(lower, upper, target_x) * shape_factor
        method = "log_linear_interpolation" if lower[0] <= target_x <= upper[0] else "log_linear_extrapolation"
        if not exact_shape:
            method = f"nearest_shape_{method}"
        sample_points = [lower, upper]
    if not math.isfinite(latency) or latency <= 0:
        return None
    return {
        "duration_ms": max(latency, 1e-9),
        "details": {
            "energy_wms": 0.0,
            "source_mode": "aiconfigurator_supplement_csv_fit",
            "synthetic": None,
            "data_origin": "internal_test_verified",
            "provenance_ledger": "docs/data/inventory.csv",
            "estimated": True,
            "needs_measurement": True,
            "data_file": str(path),
            "lookup_key": repr(key),
            "source_type": "fitted",
            "lookup_exact": False,
            "fit_method": method,
            "fit_target_x": target_x,
            "fit_source_shape": repr(source_shape),
            "fit_source_dimensions": list(source_shape),
            "fit_shape_scale": shape_factor,
            "fit_samples": [{"x": x, "latency_ms": value} for x, value in sample_points],
        },
    }


def _get_csv_samples(*, path: Path, columns: tuple[str, ...], target_key: tuple[object, ...]) -> list[tuple[tuple[object, ...], float]]:
    cache_key = (str(path), columns)
    cached = _CSV_SAMPLE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    with _CSV_INDEX_LOCK:
        cached = _CSV_SAMPLE_CACHE.get(cache_key)
        if cached is not None:
            return cached
        samples: list[tuple[tuple[object, ...], float]] = []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    try:
                        row_key = tuple(_coerce_csv_value(row[column], target_key[index]) for index, column in enumerate(columns))
                        samples.append((row_key, float(row["latency"])))
                    except (KeyError, TypeError, ValueError):
                        continue
        _CSV_SAMPLE_CACHE[cache_key] = samples
        return samples


def _coerce_csv_value(value: str, target: object) -> object:
    return int(value) if isinstance(target, int) else value


def _shape_distance(target: tuple[object, ...], candidate: tuple[object, ...]) -> float:
    distance = 0.0
    for target_value, candidate_value in zip(target, candidate):
        target_number = max(_as_int(target_value, default=0), 0)
        candidate_number = max(_as_int(candidate_value, default=0), 0)
        if target_number > 0 and candidate_number > 0:
            distance += abs(math.log(target_number / candidate_number))
        elif target_value != candidate_value:
            distance += 100.0
    return distance


def _bracketing_points(points: list[tuple[int, float]], target_x: int) -> tuple[tuple[int, float], tuple[int, float]]:
    if target_x < points[0][0]:
        return points[0], points[1]
    if target_x > points[-1][0]:
        return points[-2], points[-1]
    for lower, upper in zip(points, points[1:]):
        if lower[0] <= target_x <= upper[0]:
            return lower, upper
    return points[-2], points[-1]


def _log_linear_latency(lower: tuple[int, float], upper: tuple[int, float], target_x: int) -> float:
    lower_x, lower_latency = lower
    upper_x, upper_latency = upper
    fraction = math.log(target_x / lower_x) / math.log(upper_x / lower_x)
    return math.exp(math.log(lower_latency) + fraction * math.log(upper_latency / lower_latency))


def _gemm_shape_scale(target: tuple[object, ...], source_shape: tuple[object, ...], shape_indices: tuple[int, ...]) -> float:
    return (max(_as_int(target[3], default=1), 1) * max(_as_int(target[4], default=1), 1)) / (max(_as_int(source_shape[0], default=1), 1) * max(_as_int(source_shape[1], default=1), 1))


def _moe_shape_scale(target: tuple[object, ...], source_shape: tuple[object, ...], shape_indices: tuple[int, ...]) -> float:
    target_work = max(_as_int(target[3], default=1), 1) * max(_as_int(target[4], default=1), 1) * max(_as_int(target[5], default=1), 1)
    target_work /= max(_as_int(target[7], default=1), 1) * max(_as_int(target[8], default=1), 1)
    source_work = max(_as_int(source_shape[0], default=1), 1) * max(_as_int(source_shape[1], default=1), 1) * max(_as_int(source_shape[2], default=1), 1)
    source_work /= max(_as_int(source_shape[4], default=1), 1) * max(_as_int(source_shape[5], default=1), 1)
    return target_work / source_work


def _memory_formula_result(
    *,
    data_dir: Path,
    op_class: str,
    params: dict[str, Any],
    runtime_kwargs: dict[str, Any],
) -> dict[str, Any] | None:
    """Estimate fixed-formula memory operators from device peak bandwidth."""
    device_memory_path = data_dir / "device_memory.json"
    if not device_memory_path.exists():
        return None
    try:
        device_memory = json.loads(device_memory_path.read_text(encoding="utf-8"))
        bandwidth_bytes_per_s = float(device_memory["memory_bandwidth"]["peak_bytes_per_s"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if bandwidth_bytes_per_s <= 0:
        return None

    x = max(_as_int(runtime_kwargs.get("x"), default=1), 1)
    scale_factor = max(_as_int(params.get("scale_factor"), default=1), 0)
    # This workload-level formula is intentionally independent of model
    # quantization; its 2-byte element width is a fixed model assumption.
    bytes_per_element = 2
    if op_class == "Embedding":
        column_size = max(_as_int(params.get("column_size"), default=0), 0)
        memory_bytes = scale_factor * x * column_size * bytes_per_element
        formula = "scale_factor * x * column_size * 2"
    else:
        scale_num_tokens = max(_as_int(params.get("scale_num_tokens"), default=1), 1)
        tokens = max(x // scale_num_tokens, 1)
        dim_in = max(_as_int(params.get("dim_in"), default=0), 0)
        dim_out = max(_as_int(params.get("dim_out"), default=0), 0)
        memory_bytes = scale_factor * tokens * (dim_in + dim_out) * bytes_per_element
        formula = "scale_factor * (x / scale_num_tokens) * (dim_in + dim_out) * 2"

    return {
        "duration_ms": memory_bytes / bandwidth_bytes_per_s * 1000.0,
        "details": {
            "energy_wms": 0.0,
            "source_mode": "aiconfigurator_supplement_memory_formula",
            "source_type": "formula",
            "estimated": True,
            "synthetic": True,
            "data_origin": "internal_test_verified",
            "provenance_ledger": "docs/data/inventory.csv",
            "needs_measurement": False,
            "data_file": str(device_memory_path),
            "memory_bytes": memory_bytes,
            "bandwidth_bytes_per_s": bandwidth_bytes_per_s,
            "bytes_per_element": bytes_per_element,
            "quantization_independent": True,
            "formula": formula,
        },
    }


def _topology_gpu_type(topology_config: Any) -> str | None:
    if not topology_config:
        return None
    candidate = Path(str(topology_config))
    paths = [candidate]
    if not candidate.is_absolute():
        paths.extend(
            [
                _REPO_ROOT / candidate,
                _REPO_ROOT / "sim_projects" / "topology_configs" / candidate,
            ]
        )
    path = next((item for item in paths if item.exists()), None)
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    gpu_type = str(payload.get("gpu_type") or "").strip().lower()
    return gpu_type or None


def _get_csv_index(*, data_dir: Path, family: str) -> dict[tuple[object, ...], float]:
    cache_key = (str(data_dir), family)
    cached = _CSV_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached
    with _CSV_INDEX_LOCK:
        cached = _CSV_INDEX_CACHE.get(cache_key)
        if cached is not None:
            return cached
        path = data_dir / f"{family}_perf.csv"
        if not path.exists():
            index: dict[tuple[object, ...], float] = {}
        elif family == "gemm":
            index = _load_gemm_csv(path)
        elif family == "moe":
            index = _load_moe_csv(path)
        else:
            index = {}
        _CSV_INDEX_CACHE[cache_key] = index
        return index


def _load_gemm_csv(path: Path) -> dict[tuple[object, ...], float]:
    samples: dict[tuple[object, ...], list[float]] = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = (row["framework"], row["gemm_dtype"], int(row["m"]), int(row["n"]), int(row["k"]))
            samples.setdefault(key, []).append(float(row["latency"]))
    return {key: sum(values) / len(values) for key, values in samples.items()}


def _load_moe_csv(path: Path) -> dict[tuple[object, ...], float]:
    samples: dict[tuple[object, ...], list[float]] = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = (
                row["framework"],
                row["moe_dtype"],
                int(row["num_tokens"]),
                int(row["hidden_size"]),
                int(row["inter_size"]),
                int(row["topk"]),
                int(row["num_experts"]),
                int(row["moe_tp_size"]),
                int(row["moe_ep_size"]),
            )
            samples.setdefault(key, []).append(float(row["latency"]))
    return {key: sum(values) / len(values) for key, values in samples.items()}


def _query_fallback_components(
    *,
    data_dir: Path,
    params: dict[str, Any],
    runtime_kwargs: dict[str, Any],
) -> dict[str, Any] | None:
    """Sum CSV-backed fallback children only when every child has a matching row."""
    children = []
    for child in list(params.get("fallback") or []):
        if not isinstance(child, dict):
            continue
        child_copy = dict(child)
        child_params = dict(child.get("params") or {})
        if "attention_dp_size" not in child_params and "attention_dp_size" in params:
            child_params["attention_dp_size"] = params["attention_dp_size"]
        child_copy["params"] = child_params
        children.append(child_copy)
    if not children:
        return None

    child_details = _fallback_child_lookup_details(
        data_dir=data_dir,
        children=children,
        runtime_kwargs=runtime_kwargs,
        container_scale_factor=params.get("scale_factor", 1),
    )
    if any(detail["status"] == "miss" for detail in child_details):
        return None

    latencies = [float(detail["duration_ms"]) for detail in child_details]

    has_fit = any(detail["status"] == "fit" for detail in child_details)
    return {
        "duration_ms": sum(latencies),
        "details": {
            "energy_wms": 0.0,
            "source_mode": "aiconfigurator_supplement_csv_fit" if has_fit else "aiconfigurator_supplement_csv",
            "synthetic": None,
            "data_origin": "internal_test_verified",
            "provenance_ledger": "docs/data/inventory.csv",
            "estimated": True,
            "lookup_exact": not has_fit,
            "source_type": "fitted" if has_fit else "internal_verified_table",
            "needs_measurement": has_fit,
            "data_file": "fallback component tables",
            "lookup_key": repr([detail["lookup_key"] for detail in child_details]),
            "fallback_children": child_details,
        },
    }


def _fallback_child_lookup_details(
    *,
    data_dir: Path,
    children: list[dict[str, Any]],
    runtime_kwargs: dict[str, Any],
    container_scale_factor: float = 1,
) -> list[dict[str, Any]]:
    """Describe every fallback child lookup, including misses.

    A FallbackOp is CSV-backed only when this complete list contains no misses.
    Keeping the partial result is useful for lookup reports and makes it clear
    that a database placeholder is never a partially summed CSV-backed latency.
    """
    details: list[dict[str, Any]] = []
    for child in children:
        child_params = dict(child.get("params") or {})
        # Historical graphs repeat the layer count on both wrapper and leaves.
        # Native exports instead use wrapper=1 and leaf=number of layers.
        # Remove only the redundant historical copy; preserve native leaf work.
        if (container_scale_factor != 1
                and child_params.get("scale_factor") == container_scale_factor):
            child_params.pop("scale_factor", None)
        child_class = str(child.get("op_class") or "")
        child_name = str(child.get("op_name") or "")
        result, key, data_file = _query_fallback_child_result(
            data_dir=data_dir,
            op_class=child_class,
            op_name=child_name,
            params=child_params,
            runtime_kwargs=runtime_kwargs,
        )
        if result is None:
            details.append({
                "op_name": child_name,
                "op_class": child_class,
                "status": "miss",
                "data_file": str(data_file),
                "lookup_key": repr(key),
            })
            continue
        source_mode = str(dict(result.get("details") or {}).get("source_mode") or "")
        details.append({
            "op_name": child_name,
            "op_class": child_class,
            "status": "fit" if source_mode == "aiconfigurator_supplement_csv_fit" else "hit",
            "source_mode": source_mode,
            "duration_ms": result["duration_ms"],
            "data_file": str(data_file),
            "lookup_key": repr(key),
            "fit_method": dict(result.get("details") or {}).get("fit_method", ""),
            "provenance": dict(result.get("details") or {}),
        })
    return details


def _query_fallback_child_result(
    *,
    data_dir: Path,
    op_class: str,
    op_name: str,
    params: dict[str, Any],
    runtime_kwargs: dict[str, Any],
) -> tuple[dict[str, Any] | None, tuple[object, ...], Path]:
    query_runtime = _query_runtime_kwargs(
        op_class=op_class, params=params, runtime_kwargs=runtime_kwargs
    )
    x = max(_as_int(query_runtime.get("x"), default=1), 1)
    if op_class == "GEMM":
        scale = max(_as_int(params.get("scale_num_tokens"), default=1), 1)
        key = (
            _performance_framework(params, runtime_kwargs),
            _normalized_dtype(params.get("gemm_quant_mode") or params.get("quant_mode")),
            max(x // scale, 1),
            _as_int(params.get("n"), default=0),
            _as_int(params.get("k"), default=0),
        )
        path = data_dir / "fallback_gemm_perf.csv"
        latency = _load_fallback_gemm_csv(path).get(key)
        result = _csv_lookup_result(latency=latency, data_dir=data_dir, family="fallback_gemm", key=key)
        result = result or _fitted_csv_result(
            path=path, key=key, columns=("framework", "gemm_dtype", "m", "n", "k"), x_index=2,
            strict_indices=(0, 1), shape_indices=(3, 4), workload_scale=_gemm_shape_scale,
        )
        if result is not None:
            result = _bound_gemm_estimate(
                result, key=key, data_dir=data_dir,
                decode_output_projection=op_name in {"generation_proj_gemm", "decode_proj_gemm"},
            )
            result = _apply_scale_factor(result, params)
    elif op_class == "MLABmm":
        table_name = "mla_gen_pre" if bool(params.get("if_pre")) else "mla_gen_post"
        key = (
            _performance_framework(params, runtime_kwargs),
            table_name,
            _normalized_dtype(params.get("gemm_quant_mode") or params.get("quant_mode")),
            x,
            _as_int(params.get("num_heads"), default=0),
        )
        path = data_dir / "fallback_mla_bmm_perf.csv"
        latency = _load_fallback_bmm_csv(path).get(key)
        result = _csv_lookup_result(latency=latency, data_dir=data_dir, family="fallback_mla_bmm", key=key)
        result = result or _fitted_csv_result(
            path=path, key=key, columns=("framework", "op_name", "bmm_dtype", "num_tokens", "num_heads"), x_index=3,
            strict_indices=(0, 1, 2), shape_indices=(4,), workload_scale=_bmm_shape_scale,
        )
        if result is not None:
            result = _apply_scale_factor(result, params)
    elif op_class in {"ContextMLA", "GenerationMLA"}:
        is_context = op_class == "ContextMLA"
        batch_size = max(_as_int(query_runtime.get("batch_size"), default=1), 1)
        sequence_length = max(_as_int(query_runtime.get("s"), default=1), 1)
        key = (
            _performance_framework(params, runtime_kwargs),
            "mla_context" if is_context else "mla_generation",
            # Attention execution precision is independent of projection/KV
            # precision. Keep legacy fields for older exported workloads.
            _normalized_dtype(
                params.get("attention_compute_dtype")
                or params.get("fmha_quant_mode")
                or params.get("gemm_quant_mode")
            ),
            _as_int(params.get("num_heads"), default=0),
            batch_size,
            sequence_length if is_context else 1,
            _as_int(params.get("tp_size"), default=1),
            0 if is_context else max(sequence_length - 1, 1),
        )
        path = data_dir / (
            "fallback_context_mla_perf.csv"
            if is_context else "fallback_generation_mla_perf.csv"
        )
        result = _query_mla_csv(path=path, key=key, params=params,
                                runtime_kwargs=runtime_kwargs)
        if result is not None:
            result = _apply_scale_factor(result, params)
    else:
        return None, ("unsupported_operator_class", op_class), data_dir
    return result, key, path


def _bmm_shape_scale(target: tuple[object, ...], source_shape: tuple[object, ...], shape_indices: tuple[int, ...]) -> float:
    return max(_as_int(target[4], default=1), 1) / max(_as_int(source_shape[0], default=1), 1)


def _mla_shape_scale(target: tuple[object, ...], source_shape: tuple[object, ...], shape_indices: tuple[int, ...]) -> float:
    # Decode isl is always 1; step is the cached history before this token.
    generation = target[1] == "mla_generation"
    target_length = target[7] + 1 if generation else target[5]
    source_length = source_shape[3] + 1 if generation else source_shape[1]
    target_work = max(target[3], 1) * max(target_length, 1) / max(target[6], 1)
    source_work = max(source_shape[0], 1) * max(source_length, 1) / max(source_shape[2], 1)
    return target_work / source_work



def _load_fallback_gemm_csv(path: Path) -> dict[tuple[object, ...], float]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        return {
            (row["framework"], row["gemm_dtype"], int(row["m"]), int(row["n"]), int(row["k"])): float(row["latency"])
            for row in csv.DictReader(file)
        }


def _load_fallback_bmm_csv(path: Path) -> dict[tuple[object, ...], float]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        samples: dict[tuple[object, ...], list[float]] = {}
        for row in csv.DictReader(file):
            key = (row["framework"], row["op_name"], row["bmm_dtype"], int(row["num_tokens"]), int(row["num_heads"]))
            samples.setdefault(key, []).append(float(row["latency"]))
        return {key: sum(values) / len(values) for key, values in samples.items()}


def _normalized_dtype(value: Any) -> str:
    dtype = str(value or "").strip().lower()
    return _DTYPE_ALIASES.get(dtype, dtype)


def _performance_framework(params: dict[str, Any], runtime_kwargs: dict[str, Any]) -> str:
    """Select the CSV-backed framework; existing supernode inputs default to SGLang."""
    return str(
        runtime_kwargs.get("framework")
        or params.get("framework")
        or _DEFAULT_PERFORMANCE_FRAMEWORK
    ).strip()


def _csv_lookup_result(
    *,
    latency: float | None,
    data_dir: Path,
    family: str,
    key: tuple[object, ...],
) -> dict[str, Any] | None:
    if latency is None:
        return None
    return {
        "duration_ms": latency,
        "details": {
            "energy_wms": 0.0,
            "source_mode": "aiconfigurator_supplement_csv",
            "synthetic": None,
            "data_origin": "internal_test_verified",
            "provenance_ledger": "docs/data/inventory.csv",
            "estimated": True,
            "lookup_exact": True,
            "source_type": "internal_verified_table",
            "needs_measurement": False,
            "data_file": str(data_dir / f"{family}_perf.csv"),
            "lookup_key": repr(key),
        },
    }


def _write_lookup_report(
    *,
    op_name: str,
    op_class: str,
    op_type: str,
    params: dict[str, Any],
    runtime_kwargs: dict[str, Any],
    result: dict[str, Any],
) -> None:
    report_path = os.environ.get("MSERVER_SIM_LOOKUP_REPORT")
    if not report_path:
        return
    details = dict(result.get("details") or {})
    source = str(details.get("source_mode") or "")
    x = _as_int(runtime_kwargs.get("x"), default=1)
    query: dict[str, Any] = {"operator_family": op_class, "operator_type": op_type, "runtime_x": x}
    if op_class == "GEMM":
        scale = max(_as_int(params.get("scale_num_tokens"), default=1), 1)
        query.update({"framework": _performance_framework(params, runtime_kwargs), "dtype": _normalized_dtype(params.get("quant_mode")), "m": max(x // scale, 1), "n": _as_int(params.get("n"), default=0), "k": _as_int(params.get("k"), default=0)})
    elif op_class == "MoE":
        query.update({"framework": _performance_framework(params, runtime_kwargs), "dtype": _normalized_dtype(params.get("quant_mode")), "num_tokens": x, "hidden_size": _as_int(params.get("hidden_size"), default=0), "inter_size": _as_int(params.get("inter_size"), default=0), "topk": _as_int(params.get("topk"), default=0), "num_experts": _as_int(params.get("num_experts"), default=0), "moe_tp_size": _as_int(params.get("moe_tp_size"), default=0), "moe_ep_size": _as_int(params.get("moe_ep_size"), default=0)})
    elif op_class in {"Embedding", "ElementWise"}:
        query.update({
            "calculation_mode": "memory_formula",
            "memory_bytes": details.get("memory_bytes", ""),
            "bandwidth_bytes_per_s": details.get("bandwidth_bytes_per_s", ""),
            "bytes_per_element": details.get("bytes_per_element", ""),
            "quantization_independent": details.get("quantization_independent", ""),
            "formula": details.get("formula", ""),
            "scale_factor": _as_int(params.get("scale_factor"), default=1),
        })
        if op_class == "Embedding":
            query["column_size"] = _as_int(params.get("column_size"), default=0)
        else:
            query.update({
                "scale_num_tokens": _as_int(params.get("scale_num_tokens"), default=1),
                "dim_in": _as_int(params.get("dim_in"), default=0),
                "dim_out": _as_int(params.get("dim_out"), default=0),
            })
    elif op_class == "FallbackOp":
        children = [child for child in list(params.get("fallback") or []) if isinstance(child, dict)]
        data_dir = _fallback_data_dir(runtime_kwargs)
        if data_dir is None:
            query["fallback_children"] = []
            query["fallback_data_available"] = False
        else:
            query["fallback_children"] = _fallback_child_lookup_details(
                data_dir=data_dir,
                children=children,
                runtime_kwargs=runtime_kwargs,
                container_scale_factor=params.get("scale_factor", 1),
            )
            query["fallback_data_available"] = True
            query["runtime_batch_size"] = max(_as_int(runtime_kwargs.get("batch_size"), default=1), 1)
            query["runtime_sequence_length"] = max(_as_int(runtime_kwargs.get("s"), default=1), 1)
    else:
        query["csv_supported"] = False
    row = {
        "status": (
            "fit" if source == "aiconfigurator_supplement_csv_fit"
            else "hit" if source in {"aiconfigurator_supplement_csv", "aiconfigurator_supplement_memory_formula"}
            else "miss"
        ),
        "source": source,
        "op_name": op_name,
        "op_class": op_class,
        "op_type": op_type,
        "duration_ms": result.get("duration_ms", ""),
        "performance_query": json.dumps(query, ensure_ascii=False, sort_keys=True),
        "data_file": details.get("data_file", ""),
        "data_line": _find_csv_line(details.get("data_file"), op_class=op_class, query=query),
        "fit_method": details.get("fit_method", ""),
        "fit_target_x": details.get("fit_target_x", ""),
        "fit_source_shape": details.get("fit_source_shape", ""),
        "params": json.dumps(_normalize_mapping(params), ensure_ascii=False, sort_keys=True),
        "runtime_kwargs": json.dumps(_normalize_mapping(runtime_kwargs), ensure_ascii=False, sort_keys=True),
    }
    path = Path(report_path)
    with _REPORT_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        header = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if header:
                writer.writeheader()
            writer.writerow(row)


def _find_csv_line(data_file: Any, *, op_class: str, query: dict[str, Any]) -> int | str:
    """Resolve the CSV-backed row number for a successful CSV lookup report."""
    if not data_file:
        return ""
    path = Path(str(data_file))
    if not path.exists():
        return ""
    with path.open(newline="", encoding="utf-8") as file:
        for line_number, row in enumerate(csv.DictReader(file), start=2):
            if op_class == "GEMM" and (
                row.get("framework") == query.get("framework")
                and row.get("gemm_dtype") == query.get("dtype")
                and int(row["m"]) == query.get("m")
                and int(row["n"]) == query.get("n")
                and int(row["k"]) == query.get("k")
            ):
                return line_number
            if op_class == "MoE" and (
                row.get("framework") == query.get("framework")
                and row.get("moe_dtype") == query.get("dtype")
                and int(row["num_tokens"]) == query.get("num_tokens")
                and int(row["hidden_size"]) == query.get("hidden_size")
                and int(row["inter_size"]) == query.get("inter_size")
                and int(row["topk"]) == query.get("topk")
                and int(row["num_experts"]) == query.get("num_experts")
                and int(row["moe_tp_size"]) == query.get("moe_tp_size")
                and int(row["moe_ep_size"]) == query.get("moe_ep_size")
            ):
                return line_number
    return ""


def _fallback_data_dir(runtime_kwargs: dict[str, Any]) -> Path | None:
    gpu_type = _topology_gpu_type(runtime_kwargs.get("topology_config"))
    if not gpu_type:
        return None
    data_dir = _SUPPLEMENT_DIR / "data" / f"mx-{gpu_type}-data"
    return data_dir if data_dir.is_dir() else None


def _normalize_mapping(mapping: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in sorted(mapping.items(), key=lambda item: str(item[0])):
        if isinstance(value, dict):
            normalized[str(key)] = _normalize_mapping(value)
        elif isinstance(value, (list, tuple)):
            normalized[str(key)] = [
                _normalize_mapping(item) if isinstance(item, dict) else _normalize_scalar(item)
                for item in value
            ]
        else:
            normalized[str(key)] = _normalize_scalar(value)
    return normalized


def _normalize_scalar(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _as_int(value: Any, *, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
