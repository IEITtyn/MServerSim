"""MComm 的单位解析工具。

这个模块负责把外部输入统一转换成内部标准单位：
- 时间统一转成 `ns`
- 通信大小统一转成 `bits`
- 带宽统一转成 `bits/s`

这样上层接口可以接受字符串输入，比如：
- `"10 ms"`
- `"8 Gb"`
- `"40 Gb/s"`

而内部仿真逻辑始终只处理纯数字，避免单位混用。
"""

from __future__ import annotations

import re
from typing import Any


_NUMBER_WITH_UNIT_RE = re.compile(
    r"^\s*(?P<value>[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?P<unit>[A-Za-zµ/]+)?\s*$"
)


def parse_time_ns(value: Any) -> float:
    """把时间输入解析成纳秒。

    支持的写法：
    - 数字：默认就是 ns
    - 字符串：`ns`、`us`、`µs`、`ms`、`s`
    """
    return _parse_value_with_unit(
        value,
        default_unit="ns",
        multipliers={
            "ns": 1.0,
            "us": 1_000.0,
            "µs": 1_000.0,
            "ms": 1_000_000.0,
            "s": 1_000_000_000.0,
        },
        value_name="time",
    )


def parse_bits(value: Any) -> float:
    """把通信大小解析成 bit。"""
    return _parse_value_with_unit(
        value,
        default_unit="bit",
        multipliers={
            "b": 1.0,
            "bit": 1.0,
            "bits": 1.0,
            "kb": 1_000.0,
            "kbit": 1_000.0,
            "kbits": 1_000.0,
            "mb": 1_000_000.0,
            "mbit": 1_000_000.0,
            "mbits": 1_000_000.0,
            "gb": 1_000_000_000.0,
            "gbit": 1_000_000_000.0,
            "gbits": 1_000_000_000.0,
            "tb": 1_000_000_000_000.0,
            "tbit": 1_000_000_000_000.0,
            "tbits": 1_000_000_000_000.0,
        },
        value_name="communication size",
    )


def parse_bps(value: Any) -> float:
    """把带宽解析成 bits/s。"""
    return _parse_value_with_unit(
        value,
        default_unit="bps",
        multipliers={
            "bps": 1.0,
            "bit/s": 1.0,
            "bits/s": 1.0,
            "b/s": 1.0,
            "kbps": 1_000.0,
            "kbit/s": 1_000.0,
            "kbits/s": 1_000.0,
            "kb/s": 1_000.0,
            "mbps": 1_000_000.0,
            "mbit/s": 1_000_000.0,
            "mbits/s": 1_000_000.0,
            "mb/s": 1_000_000.0,
            "gbps": 1_000_000_000.0,
            "gbit/s": 1_000_000_000.0,
            "gbits/s": 1_000_000_000.0,
            "gb/s": 1_000_000_000.0,
            "tbps": 1_000_000_000_000.0,
            "tbit/s": 1_000_000_000_000.0,
            "tbits/s": 1_000_000_000_000.0,
            "tb/s": 1_000_000_000_000.0,
        },
        value_name="bandwidth",
    )


def _parse_value_with_unit(value: Any, default_unit: str, multipliers: dict[str, float], value_name: str) -> float:
    """解析一个可能带单位的值，并返回内部标准单位对应的浮点数。"""
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        raise TypeError(f"{value_name} must be a number or string, got {type(value).__name__}")

    match = _NUMBER_WITH_UNIT_RE.match(value)
    if not match:
        raise ValueError(f"invalid {value_name} literal: {value!r}")

    numeric_value = float(match.group("value"))
    unit = match.group("unit")
    if unit is None:
        unit = default_unit
    normalized_unit = unit.replace("μ", "µ").lower()

    if normalized_unit not in multipliers:
        raise ValueError(f"unsupported {value_name} unit: {unit!r}")

    return numeric_value * multipliers[normalized_unit]
