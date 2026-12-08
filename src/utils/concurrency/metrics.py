from __future__ import annotations

from .models import RequestRecord


def build_concurrency_metrics(
    *,
    request_records: list[RequestRecord],
    total_simulated_time_us: float,
) -> dict[str, float | None]:
    completed = [record for record in request_records if record.finish_time_us is not None]
    if not completed:
        return {
            "output_token_throughput_tok_per_s": None,
            "mean_ttft_ms": None,
            "mean_tpot_ms": None,
        }

    # TTFT is the end-to-end server-side latency from actual request arrival
    # until the first generated token is ready. Prefill produces its logits;
    # therefore TTFT includes P batching/execution and P->D KV transfer, but
    # not the subsequent Decode steps for remaining output tokens.
    ttft_values_ms = [
        (record.first_token_time_us - record.arrival_time_us) / 1000.0
        for record in completed
        if record.first_token_time_us is not None
    ]
    tpot_values_ms = [
        (record.finish_time_us - record.first_token_time_us) / max(record.output_tokens - 1, 1) / 1000.0
        for record in completed
        if record.first_token_time_us is not None and record.finish_time_us is not None and record.output_tokens > 0
    ]
    total_output_tokens = sum(record.output_tokens for record in completed)
    throughput = (
        total_output_tokens * 1_000_000.0 / total_simulated_time_us
        if total_simulated_time_us > 0 and total_output_tokens > 0
        else None
    )
    return {
        "output_token_throughput_tok_per_s": round(throughput, 3) if throughput is not None else None,
        "mean_ttft_ms": round(sum(ttft_values_ms) / len(ttft_values_ms), 3) if ttft_values_ms else None,
        "mean_tpot_ms": round(sum(tpot_values_ms) / len(tpot_values_ms), 3) if tpot_values_ms else None,
    }
