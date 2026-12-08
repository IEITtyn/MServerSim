from __future__ import annotations

import heapq
from dataclasses import dataclass


@dataclass(frozen=True)
class AdmissionDecision:
    request_id: str
    arrival_time_us: float
    admission_time_us: float
    finish_time_us: float


def admit_requests(
    *,
    arrival_times_us: list[float],
    max_inflight_requests: int,
    service_time_us: float,
) -> list[AdmissionDecision]:
    """Admit requests FIFO while enforcing a fixed in-flight limit.

    The caller supplies the service duration because admission is independent
    of the later pool scheduler. Requests with the same arrival timestamp keep
    input order, which makes a burst deterministic.
    """
    if max_inflight_requests < 1:
        raise ValueError("request_profile.max_inflight_requests must be positive")
    if service_time_us <= 0:
        raise ValueError("service_time_us must be positive")
    if any(arrival < 0 for arrival in arrival_times_us):
        raise ValueError("request arrival times must be non-negative")

    ordered_arrivals = sorted(enumerate(arrival_times_us), key=lambda item: (item[1], item[0]))
    active_finish_times: list[float] = []
    decisions: list[AdmissionDecision] = []
    for request_index, arrival_time_us in ordered_arrivals:
        while active_finish_times and active_finish_times[0] <= arrival_time_us:
            heapq.heappop(active_finish_times)

        if len(active_finish_times) < max_inflight_requests:
            admission_time_us = arrival_time_us
        else:
            admission_time_us = heapq.heappop(active_finish_times)

        finish_time_us = admission_time_us + service_time_us
        heapq.heappush(active_finish_times, finish_time_us)
        decisions.append(
            AdmissionDecision(
                request_id=f"request_{request_index}",
                arrival_time_us=arrival_time_us,
                admission_time_us=admission_time_us,
                finish_time_us=finish_time_us,
            )
        )
    return decisions
