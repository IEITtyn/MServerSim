from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json
import math


_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CALIBRATION_PATH = _REPO_ROOT / "simulators" / "Analytics" / "calibration.json"


@dataclass(frozen=True)
class CalibrationProfile:
    """单个 `(system, phase, op_class, precision)` 组的解析式校准参数。"""

    model_kind: str
    coefficients: dict[str, float]
    sample_count: int
    feature_order: tuple[str, ...]
    feature_ranges: dict[str, tuple[float, float]]
    fit_metrics: dict[str, float]
    points: tuple[tuple[float, float], ...] = ()
    shape: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CalibrationMatch:
    """运行时命中的校准结果以及命中的粒度。"""

    profile: CalibrationProfile
    match_level: str
    lookup_key: str


def default_calibration_path() -> Path:
    return _DEFAULT_CALIBRATION_PATH


def load_calibration_table(path: str | Path | None = None) -> dict[str, Any]:
    resolved = Path(path) if path else _DEFAULT_CALIBRATION_PATH
    if not resolved.exists():
        return {"version": 1, "profiles": {}}
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid calibration payload at {resolved}")
    payload.setdefault("version", 1)
    payload.setdefault("profiles", {})
    return payload


def resolve_calibration_profile(
    table: dict[str, Any],
    *,
    system: str | None,
    phase: str | None,
    op_class: str,
    op_name: str | None = None,
    precision: str | None,
) -> CalibrationMatch | None:
    """按更细粒度的 profile 优先回退，避免把不同子算子混在一起。

    优先级大致是：
    1. `system + phase + op_name + precision`
    2. `system + op_name + precision`
    3. `system + phase + op_class + precision`
    4. `system + phase + op_name`
    5. `system + op_name`
    6. `system + phase + op_class`
    7. `system + op_class + precision`
    8. `system + op_class`
    9. `op_class`
    """
    profiles = table.get("profiles")
    if not isinstance(profiles, dict):
        return None

    normalized_system = _normalize_token(system)
    normalized_phase = _normalize_token(phase)
    normalized_op_class = _normalize_token(op_class)
    normalized_op_name = _normalize_token(op_name)
    normalized_precision = _normalize_token(precision)

    candidates = []
    if normalized_system and normalized_phase and normalized_op_name and normalized_precision:
        candidates.append(
            (
                f"system:{normalized_system}/phase:{normalized_phase}/op_name:{normalized_op_name}/precision:{normalized_precision}",
                "system_phase_op_name_precision",
            )
        )
    if normalized_system and normalized_op_name and normalized_precision:
        candidates.append(
            (
                f"system:{normalized_system}/op_name:{normalized_op_name}/precision:{normalized_precision}",
                "system_op_name_precision",
            )
        )
    if normalized_system and normalized_phase and normalized_op_class and normalized_precision:
        candidates.append(
            (
                f"system:{normalized_system}/phase:{normalized_phase}/op_class:{normalized_op_class}/precision:{normalized_precision}",
                "system_phase_op_precision",
            )
        )
    if normalized_system and normalized_phase and normalized_op_name:
        candidates.append(
            (
                f"system:{normalized_system}/phase:{normalized_phase}/op_name:{normalized_op_name}",
                "system_phase_op_name",
            )
        )
    if normalized_system and normalized_op_name:
        candidates.append(
            (
                f"system:{normalized_system}/op_name:{normalized_op_name}",
                "system_op_name",
            )
        )
    if normalized_system and normalized_phase:
        candidates.append(
            (
                f"system:{normalized_system}/phase:{normalized_phase}/op_class:{normalized_op_class}",
                "system_phase_op",
            )
        )
    if normalized_system and normalized_precision:
        candidates.append(
            (
                f"system:{normalized_system}/op_class:{normalized_op_class}/precision:{normalized_precision}",
                "system_op_precision",
            )
        )
    if normalized_system:
        candidates.append((f"system:{normalized_system}/op_class:{normalized_op_class}", "system_op"))
    candidates.append((f"op_class:{normalized_op_class}", "op"))

    for key, level in candidates:
        payload = profiles.get(key)
        if not isinstance(payload, dict):
            continue
        min_samples = int(table.get("min_profile_samples", 2) or 2)
        if "/phase:" in key or "/op_name:" in key:
            min_samples = int(table.get("min_phase_profile_samples", 1) or 1)
        if int(payload.get("sample_count", 0) or 0) < min_samples:
            continue
        model_kind = str(payload.get("model_kind") or "").strip()
        coefficients = payload.get("coefficients")
        feature_order = payload.get("feature_order")
        sample_count = payload.get("sample_count", 0)
        if not model_kind or not isinstance(coefficients, dict):
            continue
        if not isinstance(feature_order, list):
            feature_order = list(coefficients.keys())
        feature_ranges = _normalize_feature_ranges(payload.get("feature_ranges"))
        fit_metrics = _normalize_fit_metrics(payload.get("fit_metrics"))
        points = ()
        shape = payload.get("shape", {})
        provenance = payload.get("provenance", {})
        if model_kind == "piecewise_linear_us_per_layer":
            if coefficients:
                raise ValueError(f"Kernel table {key!r} must not contain fitted coefficients")
            if not isinstance(shape, dict) or not shape or not isinstance(provenance, dict) or not provenance.get("source_url"):
                raise ValueError(f"Kernel table {key!r} requires shape and source_url provenance")
            required = {"op_class", "precision", "activation_dtype", "weight_dtype", "output_dtype"}
            if shape.get("op_class") == "GEMM":
                required |= {"n", "k"}
            elif shape.get("op_class") == "MoE":
                required |= {"hidden_size", "inter_size", "num_experts", "moe_tp_size",
                             "moe_ep_size", "attention_dp_size", "topk", "is_gated"}
            else:
                raise ValueError(f"Unsupported kernel table op_class for {key!r}")
            if not required.issubset(shape):
                raise ValueError(f"Kernel table {key!r} missing shape fields: {sorted(required-set(shape))}")
            try:
                points = tuple(sorted((float(x), float(us)) for x, us in payload["points"]))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid kernel points for {key!r}") from error
            if not points or any(not math.isfinite(x) or not math.isfinite(us) or x <= 0 or us <= 0 for x, us in points):
                raise ValueError(f"Kernel table {key!r} requires finite positive token/time pairs")
            if len({x for x, _ in points}) != len(points):
                raise ValueError(f"Kernel table {key!r} has duplicate token counts")
            if int(sample_count) != len(points):
                raise ValueError(f"Kernel table {key!r} sample_count must equal its recorded point count")
        profile = CalibrationProfile(
            model_kind=model_kind,
            coefficients={str(k): float(v) for k, v in coefficients.items()},
            sample_count=int(sample_count),
            feature_order=tuple(str(name) for name in feature_order),
            feature_ranges=feature_ranges,
            fit_metrics=fit_metrics,
            points=points,
            shape=dict(shape),
            provenance=dict(provenance),
        )
        return CalibrationMatch(profile=profile, match_level=level, lookup_key=key)
    return None


def _normalize_token(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    return text or None


def _normalize_feature_ranges(payload: Any) -> dict[str, tuple[float, float]]:
    if not isinstance(payload, dict):
        return {}
    normalized: dict[str, tuple[float, float]] = {}
    for key, value in payload.items():
        if isinstance(value, dict):
            min_value = value.get("min")
            max_value = value.get("max")
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            min_value, max_value = value
        else:
            continue
        try:
            low = float(min_value)
            high = float(max_value)
        except (TypeError, ValueError):
            continue
        if low > high:
            low, high = high, low
        normalized[str(key)] = (low, high)
    return normalized


def _normalize_fit_metrics(payload: Any) -> dict[str, float]:
    if not isinstance(payload, dict):
        return {}
    normalized: dict[str, float] = {}
    for key, value in payload.items():
        try:
            normalized[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return normalized
