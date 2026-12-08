"""Forward-only pipeline scheduling shared conceptually with PP training.

Training uses its own 1F1B schedule, which is outside this module's scope.
Serving needs only the forward half: a batch progresses through every PP
stage, while a later batch may start on stage zero as soon as it is free.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ForwardPipelineTask:
    batch_index: int
    stage_index: int
    start_time_us: float
    finish_time_us: float


@dataclass(frozen=True)
class ForwardPipelineSchedule:
    batch_finish_times_us: list[float]
    tasks: list[ForwardPipelineTask]


def stage_layer_counts(transformer_layers: int, pp_size: int) -> list[int]:
    """Distribute remainder layers to the earliest stages, as training does."""
    if transformer_layers < 1 or pp_size < 1:
        raise ValueError("transformer_layers and pp_size must be positive")
    base, remainder = divmod(transformer_layers, pp_size)
    return [base + int(stage < remainder) for stage in range(pp_size)]


def schedule_forward_pipeline(
    *,
    arrival_times_us: list[float],
    stage_compute_times_us: list[float],
    boundary_p2p_times_us: list[float] | None = None,
) -> ForwardPipelineSchedule:
    """Schedule forward PP work with one non-preemptive stream per stage.

    A task on stage *i* waits both for that stage to become free and for the
    preceding stage's activation P2P transfer.  Selecting the earliest ready
    task mirrors the dependency/event scheduling used by the training 1F1B
    scheduler, without introducing backward tasks or their priority rule.
    """
    if not stage_compute_times_us:
        raise ValueError("At least one pipeline stage is required")
    if any(duration < 0 for duration in stage_compute_times_us):
        raise ValueError("Stage compute times must be non-negative")
    stage_count = len(stage_compute_times_us)
    boundaries = list(boundary_p2p_times_us or [0.0] * max(stage_count - 1, 0))
    if len(boundaries) != max(stage_count - 1, 0):
        raise ValueError("One P2P duration is required for every adjacent stage pair")
    if any(duration < 0 for duration in boundaries):
        raise ValueError("P2P times must be non-negative")

    ordered = sorted(enumerate(arrival_times_us), key=lambda item: (item[1], item[0]))
    stage_available = [0.0] * stage_count
    finish_by_batch_stage: dict[tuple[int, int], float] = {}
    tasks: list[ForwardPipelineTask] = []

    for batch_index, arrival in ordered:
        for stage_index, compute_time in enumerate(stage_compute_times_us):
            dependency_ready = arrival if stage_index == 0 else (
                finish_by_batch_stage[(batch_index, stage_index - 1)] + boundaries[stage_index - 1]
            )
            start = max(stage_available[stage_index], dependency_ready)
            finish = start + compute_time
            stage_available[stage_index] = finish
            finish_by_batch_stage[(batch_index, stage_index)] = finish
            tasks.append(ForwardPipelineTask(batch_index, stage_index, start, finish))

    return ForwardPipelineSchedule(
        batch_finish_times_us=[finish_by_batch_stage[(index, stage_count - 1)] for index in range(len(arrival_times_us))],
        tasks=tasks,
    )
