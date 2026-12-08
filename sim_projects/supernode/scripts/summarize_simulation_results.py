#!/usr/bin/env python3
"""Summarize serving simulation result directories into CSV and JSON."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any


DEFAULT_LABELS = [
    "deepseek_v3_supernode_2p1d_p16_d32_inflight_512",
    "deepseek_v3_supernode_2p1d_p16_d32_inflight_768",
    "deepseek_v3_supernode_2p1d_p16_d32_inflight_1024",
    "deepseek_v3_supernode_1p1d_p16_d48_inflight_512",
    "deepseek_v3_supernode_1p1d_p16_d48_inflight_768",
    "deepseek_v3_supernode_1p1d_p16_d48_inflight_1024",
    "deepseek_v3_supernode_1p1d_p16_d48_inflight_1280",
    "deepseek_v3_supernode_1p1d_p16_d48_inflight_1536",
]


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("sim_projects"), help="Directory containing simulation_results subdirectories.")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--label", action="append", dest="labels")
    parser.add_argument(
        "--capped-arrival-rate-req-per-s",
        type=float,
        default=None,
        help=(
            "Optional assertion that the recorded fixed arrival rate matches this value."
        ),
    )
    return parser.parse_args()


def number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def latest_results(input_dir: Path, labels: list[str]) -> dict[str, tuple[dict[str, Any], Path]]:
    found: dict[str, tuple[dict[str, Any], Path]] = {}
    manifest_paths = set(input_dir.glob("*/manifest.json")) | set(
        input_dir.glob("*/data/manifest.json")
    )
    for manifest_path in sorted(manifest_paths):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        label = str(manifest.get("run_label") or "")
        if label not in labels:
            continue
        result_path = manifest_path.parent / "serving_simulation.json"
        created = str(manifest.get("created_at") or "")
        previous = found.get(label)
        if previous is None or created >= str(previous[0].get("created_at") or ""):
            found[label] = (dict(manifest, created_at=created), result_path)
    return found


def valid_records(records: object) -> bool:
    if not isinstance(records, list):
        return False
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            return False
        request_id = record.get("request_id")
        if type(request_id) not in (str, int) or request_id == "" or request_id in seen:
            return False
        seen.add(request_id)
        times = {key: value for key, value in record.items()
                 if key.endswith("_time_us") and value is not None}
        for value in times.values():
            if type(value) not in (int, float) or value < 0 or value > sys.float_info.max or not math.isfinite(value):
                return False
        for sequence in (
            ("arrival_time_us", "admission_time_us", "first_token_time_us", "finish_time_us"),
            ("arrival_time_us", "admission_time_us", "prefill_finish_time_us", "finish_time_us"),
            ("kv_transfer_start_time_us", "kv_transfer_finish_time_us", "finish_time_us"),
            ("decode_start_time_us", "finish_time_us"),
        ):
            values = [times[key] for key in sequence if key in times]
            if any(a > b for a, b in zip(values, values[1:])):
                return False
    return True


def summarize(
    label: str,
    manifest: dict[str, Any],
    result: dict[str, Any],
    capped_arrival_rate_req_per_s: float | None = None,
) -> dict[str, Any]:
    config = result.get("config") or {}
    model = config.get("model") or {}
    context = config.get("context_parallelism") or {}
    generation = config.get("generation_parallelism") or {}
    request_profile = config.get("request_profile") or {}
    records = result.get("request_records", [])
    if not valid_records(records):
        return {"run_label": label, "status": "invalid"}
    kv_durations = [
        number(record.get("kv_transfer_finish_time_us"))
        - number(record.get("kv_transfer_start_time_us"))
        for record in records
        if record.get("kv_transfer_start_time_us") is not None
        and record.get("kv_transfer_finish_time_us") is not None
    ]
    capped_ttft_durations = [
        number(record.get("first_token_time_us")) - number(record.get("admission_time_us"))
        for record in records
        if record.get("admission_time_us") is not None
        and record.get("first_token_time_us") is not None
    ]
    complete = sum(1 for record in records if record.get("finish_time_us") is not None)
    expected = request_profile.get("num_requests")
    arrival = request_profile.get("arrival") or {}
    qps = arrival.get("qps") if arrival.get("mode") == "fixed_qps" else None
    status = "incomplete"
    if type(expected) is int and expected > 0 and expected == len(records) == complete:
        status = "complete"
    if capped_arrival_rate_req_per_s is not None and qps != capped_arrival_rate_req_per_s:
        status = "arrival_rate_mismatch"
    return {
        "status": status,
        "run_label": label,
        "run_directory": str(manifest.get("run_directory") or ""),
        "serving_config": str(manifest.get("serving_config") or config.get("name") or ""),
        "context_reference_json": str(manifest.get("context_reference_json") or config.get("context_reference_json") or ""),
        "generation_reference_json": str(manifest.get("generation_reference_json") or config.get("generation_reference_json") or ""),
        "topology_config": str(manifest.get("topology_config") or config.get("topology_config") or ""),
        "context_tp_size": context.get("tp_size", ""),
        "context_pp_size": context.get("pp_size", ""),
        "context_moe_tp_size": context.get("moe_tp_size", ""),
        "context_moe_ep_size": context.get("moe_ep_size", ""),
        "context_attention_dp_size": context.get("attention_dp_size", ""),
        "generation_tp_size": generation.get("tp_size", ""),
        "generation_pp_size": generation.get("pp_size", ""),
        "generation_moe_tp_size": generation.get("moe_tp_size", ""),
        "generation_moe_ep_size": generation.get("moe_ep_size", ""),
        "generation_attention_dp_size": generation.get("attention_dp_size", ""),
        "isl": request_profile.get("isl", ""),
        "osl": request_profile.get("osl", ""),
        "num_requests": request_profile.get("num_requests", ""),
        "max_inflight_requests": request_profile.get("max_inflight_requests", ""),
        "total_simulated_time_s": number(result.get("total_simulated_time_us")) / 1000000.0,
        "mean_ttft_ms": result.get("mean_ttft_ms", ""),
        "configured_arrival_qps": qps,
        "configured_arrival_mode": arrival.get("mode", ""),
        "mean_admission_to_first_token_ms": (
            round(sum(capped_ttft_durations) / len(capped_ttft_durations) / 1000.0, 3)
            if capped_ttft_durations
            else ""
        ),
        "mean_tpot_ms": result.get("mean_tpot_ms", ""),
        "output_token_throughput_tok_per_s": result.get("output_token_throughput_tok_per_s", ""),
        "peak_inflight_requests": result.get("peak_inflight_requests", ""),
        "request_records": len(records),
        "completed_requests": complete,
        "mean_kv_transfer_ms": (sum(kv_durations) / len(kv_durations) / 1000.0) if kv_durations else "",
        "max_kv_transfer_ms": (max(kv_durations) / 1000.0) if kv_durations else "",
        "created_at": manifest.get("created_at", ""),
    }


def main() -> int:
    parsed = args()
    labels = parsed.labels or DEFAULT_LABELS
    found = latest_results(parsed.input_dir.resolve(), labels)
    rows: list[dict[str, Any]] = []
    for label in labels:
        item = found.get(label)
        if item is None:
            rows.append({"status": "missing", "run_label": label})
            continue
        manifest, result_path = item
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            rows.append({"status": "missing", "run_label": label, "run_directory": str(result_path.parent)})
            continue
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            rows.append({"status": "invalid", "run_label": label, "run_directory": str(result_path.parent)})
            continue
        rows.append(
            summarize(
                label,
                manifest,
                result,
                parsed.capped_arrival_rate_req_per_s,
            )
        )

    fields = list(dict.fromkeys(key for row in rows for key in row))
    parsed.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with parsed.output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if parsed.output_json:
        parsed.output_json.parent.mkdir(parents=True, exist_ok=True)
        parsed.output_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} simulation summaries to {parsed.output_csv}")
    incomplete = [
        f"{row.get('run_label', '?')}: {row.get('status', 'unknown')}"
        for row in rows
        if row.get("status") != "complete"
    ]
    if incomplete:
        print("Incomplete scenario results: " + ", ".join(incomplete), file=sys.stderr)
    return 0 if not incomplete else 1


if __name__ == "__main__":
    raise SystemExit(main())
