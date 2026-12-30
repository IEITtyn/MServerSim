"""Compact metrics for one completed simulation, alongside its full result."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.utils.core_utils import SimulationResult


def serving_metrics(payload: dict) -> dict:
    config = payload["config"]
    profile = config["request_profile"]
    return {
        "mode": "serving",
        "model_name": config["model"]["model_path"],
        "isl": profile["isl"],
        "osl": profile["osl"],
        "request_count": len(payload["request_records"]),
        "total_simulated_time_us": payload["total_simulated_time_us"],
        "output_token_throughput_tok_per_s": payload["output_token_throughput_tok_per_s"],
        "mean_ttft_ms": payload["mean_ttft_ms"],
        "mean_tpot_ms": payload["mean_tpot_ms"],
        "peak_inflight_requests": payload["peak_inflight_requests"],
        "source_modes": payload["backend_provenance"]["source_modes"],
    }


def workload_metrics(result: SimulationResult, workload: dict) -> dict:
    steps = result.simulated_steps
    # Step work already includes repeat_count. Parallel work can overlap.
    metrics = {
        "mode": "single_workload",
        "model_name": result.model_name,
        "total_critical_path_us": result.total_critical_path_us,
        "compute_work_us": round(sum(s.compute_work_us for s in steps), 3),
        "communication_work_us": round(sum(s.communication_work_us for s in steps), 3),
        "source_modes": sorted({n.source for s in steps for n in s.scheduled_nodes if n.source}),
    }
    if workload.get("collectives"):
        # Pure collectives use a placeholder context graph, not token inference.
        metrics["collective_count"] = len(workload["collectives"])
        metrics["collective_types"] = sorted(set(workload["collectives"]))
        for key in ("collective_dtype", "collective_payload_bytes_per_gpu"):
            if key in workload:
                metrics[key] = workload[key]
    else:
        metrics.update(
            phase=result.phase, isl=result.isl, osl=result.osl,
            input_token_throughput_tok_per_s=result.input_token_throughput_tok_per_s,
            output_token_throughput_tok_per_s=result.output_token_throughput_tok_per_s,
            mean_ttft_ms=result.mean_ttft_ms, mean_tpot_ms=result.mean_tpot_ms,
        )
    return metrics


def write_core_results(result_path: Path, metrics: dict) -> Path:
    path = result_path.with_name("core_results.json")
    content = json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(content + "\n", encoding="utf-8")
    temporary.replace(path)
    return path
