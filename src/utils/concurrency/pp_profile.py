"""Stage-level forward timing for PP serving without new input fields."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from src.adapters.mcomm_adapter import build_mcomm_simulation_request, run_mcomm_simulation

from .forward_pipeline import schedule_forward_pipeline, stage_layer_counts
from .models import ParallelismConfig


@dataclass(frozen=True)
class PPForwardProfile:
    stage_compute_times_us: list[float]
    boundary_p2p_times_us: list[float]

    @property
    def completion_time_us(self) -> float:
        return schedule_forward_pipeline(
            arrival_times_us=[0.0],
            stage_compute_times_us=self.stage_compute_times_us,
            boundary_p2p_times_us=self.boundary_p2p_times_us,
        ).batch_finish_times_us[0]


class PPForwardPipelineRuntime:
    """Persistent PP stage availability for consecutive serving batches."""
    def __init__(self, profile: PPForwardProfile) -> None:
        self._profile = profile
        self._stage_available = [0.0] * len(profile.stage_compute_times_us)

    def duration_from(self, arrival_time_us: float) -> float:
        _release, finish = self.schedule(arrival_time_us)
        return finish - arrival_time_us

    def schedule(self, arrival_time_us: float) -> tuple[float, float]:
        """Return (stage-zero release, final-stage finish) for one batch."""
        ready = arrival_time_us
        stage_zero_release = arrival_time_us
        for index, compute in enumerate(self._profile.stage_compute_times_us):
            start = max(self._stage_available[index], ready)
            finish = start + compute
            self._stage_available[index] = finish
            if index == 0:
                stage_zero_release = finish
            ready = finish + (self._profile.boundary_p2p_times_us[index]
                              if index < len(self._profile.boundary_p2p_times_us) else 0.0)
        return stage_zero_release, ready


def build_pp_forward_profile(
    *,
    workload: dict[str, Any],
    parallelism: ParallelismConfig,
    pool_gpu_ids: list[int],
    batch_size: int,
    sequence_length: int,
    phase: str,
    topology_config: str,
    transformer_layers: int | None = None,
    measure_full_model_on_stage_us: Callable[[list[int]], float],
) -> PPForwardProfile:
    """Derive forward stage costs from existing workload metadata and pool order.

    The callback replays the model with PP=1 on each actual stage group.  Its
    full-model time is scaled by the stage's layer count; boundary activations
    are then timed as independent MComm P2P operations.  The serialized PP
    aggregate is never replayed as simultaneous stage traffic.
    """
    pp_size = max(parallelism.pp_size, 1)
    if pp_size == 1:
        return PPForwardProfile([measure_full_model_on_stage_us(pool_gpu_ids)], [])
    layer_count = transformer_layers or _transformer_layers(workload)
    counts = stage_layer_counts(layer_count, pp_size)
    stage_width = max(
        parallelism.tp_size * parallelism.attention_dp_size,
        (parallelism.moe_tp_size or 1) * (parallelism.moe_ep_size or 1),
    )
    if len(pool_gpu_ids) < stage_width * pp_size:
        raise ValueError("Serving pool cannot represent every PP stage")
    stage_ranks = [pool_gpu_ids[index * stage_width:(index + 1) * stage_width] for index in range(pp_size)]
    stage_times = [
        measure_full_model_on_stage_us(ranks) * count / layer_count
        for ranks, count in zip(stage_ranks, counts)
    ]
    p2p_params = _pp_p2p_params(workload)
    boundary_times = [
        _measure_boundary_p2p_us(
            params=p2p_params,
            source_ranks=stage_ranks[index],
            destination_ranks=stage_ranks[index + 1],
            batch_size=batch_size,
            sequence_length=sequence_length,
            phase=phase,
            topology_config=topology_config,
        )
        for index in range(pp_size - 1)
    ]
    return PPForwardProfile(stage_times, boundary_times)


def _transformer_layers(workload: dict[str, Any]) -> int:
    for op in list(workload.get("ops_template") or []):
        params = dict(op.get("params") or {}) if isinstance(op, dict) else {}
        if str(op.get("class")) == "KVCacheTransfer" and params.get("num_layers"):
            return max(int(params["num_layers"]), 1)
    value = workload.get("transformer_layers")
    if value:
        return max(int(value), 1)
    raise ValueError("PP serving workload is missing transformer layer count")


def _pp_p2p_params(workload: dict[str, Any]) -> dict[str, Any]:
    for op in list(workload.get("ops_template") or []):
        if isinstance(op, dict) and str(op.get("class")) == "P2P":
            params = dict(op.get("params") or {})
            params["scale_factor"] = 1
            return params
    raise ValueError("PP serving workload is missing its P2P operator")


def _measure_boundary_p2p_us(
    *,
    params: dict[str, Any],
    source_ranks: list[int],
    destination_ranks: list[int],
    batch_size: int,
    sequence_length: int,
    phase: str,
    topology_config: str,
) -> float:
    request = build_mcomm_simulation_request(
        op_class="P2P",
        params=params,
        runtime_kwargs={
            "topology_config": topology_config,
            "x": max(batch_size * (sequence_length if phase == "context" else 1), 1),
            "mcomm_rank_pairs": [[source, destination] for source, destination in zip(source_ranks, destination_ranks)],
        },
    )
    return float(run_mcomm_simulation(request)["duration_ms"]) * 1000.0
