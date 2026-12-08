from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ArrivalConfig:
    """How requests enter the serving scheduler."""

    mode: str = "burst"
    qps: float | None = None


@dataclass(frozen=True)
class RequestProfile:
    num_requests: int
    isl: int
    osl: int
    max_inflight_requests: int
    arrival: ArrivalConfig = field(default_factory=ArrivalConfig)


@dataclass(frozen=True)
class ModelRuntimeConfig:
    model_path: str
    system: str | None
    backend: str
    database_mode: str
    tp_size: int
    pp_size: int
    attention_dp_size: int
    moe_tp_size: int | None = None
    moe_ep_size: int | None = None
    beam_width: int = 1
    stride: int = 32


@dataclass(frozen=True)
class ParallelismConfig:
    tp_size: int
    pp_size: int
    attention_dp_size: int
    moe_tp_size: int | None
    moe_ep_size: int | None


@dataclass(frozen=True)
class PrefillPoolConfig:
    name: str
    gpu_ids: list[int]
    batch_size: int


@dataclass(frozen=True)
class DecodePoolConfig:
    name: str
    gpu_ids: list[int]
    batch_size: int | None = None


@dataclass(frozen=True)
class PrefillBatchRecord:
    pool_name: str
    request_ids: list[str]
    start_time_us: float
    finish_time_us: float


@dataclass(frozen=True)
class ConcurrentServingConfig:
    name: str
    model: ModelRuntimeConfig
    context_parallelism: ParallelismConfig
    generation_parallelism: ParallelismConfig
    topology_config: str | None
    context_reference_json: str | None
    generation_reference_json: str | None
    request_profile: RequestProfile
    prefill_pools: list[PrefillPoolConfig]
    decode_pools: list[DecodePoolConfig]
    memory_simulator: str = "none"
    memory_policy: dict | None = None


@dataclass(frozen=True)
class ServiceTimeEstimate:
    phase: str
    batch_size: int
    latency_us: float
    token_count: int
    source: str


@dataclass(frozen=True)
class RequestRecord:
    request_id: str
    arrival_time_us: float
    admission_time_us: float | None = None
    prefill_finish_time_us: float | None = None
    kv_transfer_start_time_us: float | None = None
    kv_transfer_finish_time_us: float | None = None
    decode_start_time_us: float | None = None
    first_token_time_us: float | None = None
    finish_time_us: float | None = None
    output_tokens: int = 0


@dataclass(frozen=True)
class ConcurrencySimulationResult:
    config: ConcurrentServingConfig
    request_records: list[RequestRecord]
    total_simulated_time_us: float
    output_token_throughput_tok_per_s: float | None
    mean_ttft_ms: float | None
    mean_tpot_ms: float | None
    peak_inflight_requests: int = 0
    prefill_batches: list[PrefillBatchRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    memory_statistics: dict | None = None
