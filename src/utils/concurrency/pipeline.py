from __future__ import annotations

import heapq
import inspect
import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Callable

from .models import DecodePoolConfig, PrefillBatchRecord, PrefillPoolConfig


@dataclass(frozen=True)
class PrefillServiceTiming:
    stage0_release_time_us: float
    finish_time_us: float


@dataclass(frozen=True)
class PipelineRequestTiming:
    request_id: str
    arrival_time_us: float
    admission_time_us: float
    prefill_finish_time_us: float
    kv_transfer_start_time_us: float
    kv_transfer_finish_time_us: float
    decode_start_time_us: float
    first_token_time_us: float
    finish_time_us: float


@dataclass(frozen=True)
class PipelineSchedule:
    requests: list[PipelineRequestTiming]
    prefill_batches: list[PrefillBatchRecord]
    peak_inflight_requests: int


def _accepts_timing_arguments(callback, *args, **kwargs) -> bool:
    """Inspect once at the boundary; never swallow a backend's TypeError."""
    try:
        inspect.signature(callback).bind(*args, **kwargs)
    except TypeError:
        return False
    return True


def _prefill_with_actual_batch(callback):
    if not callable(callback):
        return lambda pool, now, batch: callback
    if _accepts_timing_arguments(callback, 0, 0.0, actual_batch_size=1):
        return lambda pool, now, batch: callback(pool, now, actual_batch_size=batch)
    if _accepts_timing_arguments(callback, 0, 0.0):
        # Compatibility for explicitly fixed-service-time callers.
        return lambda pool, now, batch: callback(pool, now)
    raise TypeError("Prefill timing callback must accept pool/time and optional actual_batch_size")


def schedule_pd_pipeline(
    *,
    arrival_times_us: list[float],
    max_inflight_requests: int,
    prefill_pools: list[PrefillPoolConfig],
    decode_pools: list[DecodePoolConfig],
    prefill_service_time_us: float | Callable[[int, float], float | PrefillServiceTiming],
    decode_tokens: int,
    decode_stride: int,
    decode_chunk_time_us: Callable[[int, int], float],
    kv_transfer_time_us: Callable[[int, int], float] | None = None,
    fixed_qps_interval_us: float | None = None,
    timing_trace: Callable[[dict], None] | None = None,
) -> PipelineSchedule:
    """Event scheduler with token-boundary continuous decode batching.

    For fixed-QPS traffic, the interval controls client-side sending.  A full
    in-flight window pauses later sends; when a request finishes, sending
    resumes at the configured interval instead of releasing an overdue burst.
    """
    if not prefill_pools or not decode_pools or max_inflight_requests < 1:
        raise ValueError("Serving pipeline requires pools and positive max_inflight_requests")
    prefill_time = _prefill_with_actual_batch(prefill_service_time_us)
    pending = deque(sorted(enumerate(arrival_times_us), key=lambda item: (item[1], item[0])))
    # Keep a FIFO queue per P pool.  Requests are assigned deterministically
    # so a busy pool accumulates a real next-batch queue instead of repeatedly
    # launching underfilled batches from a shared arrival stream.
    prefill_queues: list[deque[tuple[int, float]]] = [deque() for _ in prefill_pools]
    available_pools = set(range(len(prefill_pools)))
    pool_last_start = [float("-inf")] * len(prefill_pools)
    prefill_events: list[tuple[float, int, list[tuple[int, float]]]] = []
    prefill_releases: list[tuple[float, int]] = []
    kv_events: list[tuple[float, list[tuple[int, float]]]] = []
    ready: deque[list[tuple[int, float]]] = deque()
    active: list[int] = []
    remaining: dict[int, int] = {}
    data: dict[int, dict[str, float]] = {}
    batches: list[PrefillBatchRecord] = []
    inflight = peak = 0
    now = 0.0
    next_send_allowed_us = 0.0
    client_paused_on_inflight = False

    def enqueue_arrived_requests() -> None:
        nonlocal inflight, peak, next_send_allowed_us, client_paused_on_inflight
        while pending and pending[0][1] <= now and inflight < max_inflight_requests:
            scheduled_send = max(pending[0][1], next_send_allowed_us)
            # QPS keeps advancing while P/D events execute.  Catch up every
            # due send at its scheduled timestamp.  The sole exception is a
            # sender that was explicitly paused by a full in-flight window:
            # it resumes from the slot release time instead of a catch-up burst.
            if fixed_qps_interval_us is not None and client_paused_on_inflight:
                scheduled_send = now
            if scheduled_send > now:
                break
            request_id, arrival = pending.popleft()
            actual_arrival = scheduled_send if fixed_qps_interval_us is not None else arrival
            prefill_queues[request_id % len(prefill_pools)].append((request_id, actual_arrival))
            inflight += 1
            peak = max(peak, inflight)
            if fixed_qps_interval_us is not None:
                next_send_allowed_us = actual_arrival + fixed_qps_interval_us
            client_paused_on_inflight = False
            if inflight >= max_inflight_requests:
                client_paused_on_inflight = True
                break

    def next_client_send_time_us() -> float:
        """Return the next sender event, respecting QPS and backpressure."""
        if not pending or inflight >= max_inflight_requests:
            return float("inf")
        return max(pending[0][1], next_send_allowed_us)

    def start_prefill() -> None:
        for pool_index in sorted(available_pools, key=lambda i: (pool_last_start[i], i)):
            capacity = prefill_pools[pool_index].batch_size
            queue = prefill_queues[pool_index]
            # Prefer a full P batch.  Once all arrivals have been consumed or
            # client-side backpressure has filled the in-flight window,
            # release the partial batch so the window can make progress.
            if not queue or (len(queue) < capacity and pending and inflight < max_inflight_requests):
                continue
            batch: list[tuple[int, float]] = []
            while queue and len(batch) < capacity:
                batch.append(queue.popleft())
            available_pools.remove(pool_index)
            pool_last_start[pool_index] = now
            timing = prefill_time(pool_index, now, len(batch))
            if isinstance(timing, PrefillServiceTiming):
                release, finish = timing.stage0_release_time_us, timing.finish_time_us
            else:
                release, finish = now + timing, now + timing
            if timing_trace:
                timing_trace(dict(phase="prefill", pool_index=pool_index, batch_size=len(batch), start_us=now, end_us=finish))
            for request_id, arrival in batch:
                data[request_id] = {"arrival": arrival, "admission": now, "prefill_finish": finish}
            batches.append(PrefillBatchRecord(prefill_pools[pool_index].name, [f"request_{i}" for i, _ in batch], now, finish))
            heapq.heappush(prefill_events, (finish, pool_index, batch))
            heapq.heappush(prefill_releases, (release, pool_index))

    def merge_ready() -> None:
        nonlocal inflight
        limit = max(pool.batch_size or max_inflight_requests for pool in decode_pools)
        while ready and len(active) < limit:
            queued = ready.popleft()
            take = min(limit - len(active), len(queued))
            for request_id, _ in queued[:take]:
                data[request_id]["decode_start"] = now
                # Prefill produces the logits for the first generated token;
                # after KV handoff that token is already available to the
                # client. Decode only needs to produce the remaining tokens.
                data[request_id]["first_token"] = data[request_id]["kv_transfer_finish"]
                remaining[request_id] = max(decode_tokens - 1, 0)
                if remaining[request_id] > 0:
                    active.append(request_id)
                else:
                    data[request_id]["finish"] = now
                    inflight -= 1
            if take < len(queued):
                ready.appendleft(queued[take:])

    while pending or any(prefill_queues) or prefill_events or kv_events or ready or active:
        enqueue_arrived_requests()
        while prefill_releases and prefill_releases[0][0] <= now:
            _, pool_index = heapq.heappop(prefill_releases)
            available_pools.add(pool_index)
        while prefill_events and prefill_events[0][0] <= now:
            finish, pool_index, batch = heapq.heappop(prefill_events)
            transfer_finish = finish + (kv_transfer_time_us(pool_index, len(batch)) if kv_transfer_time_us else 0.0)
            for request_id, _ in batch:
                data[request_id]["kv_transfer_start"] = finish
                data[request_id]["kv_transfer_finish"] = transfer_finish
            heapq.heappush(kv_events, (transfer_finish, batch))
        while kv_events and kv_events[0][0] <= now:
            _, batch = heapq.heappop(kv_events)
            ready.append(batch)
        merge_ready()
        start_prefill()

        if active:
            tokens = min(decode_stride, min(remaining[i] for i in active))
            full_duration = decode_chunk_time_us(len(active), tokens)
            next_external_event = min(
                prefill_events[0][0] if prefill_events else float("inf"),
                kv_events[0][0] if kv_events else float("inf"),
                next_client_send_time_us(),
            )
            if next_external_event < now + full_duration:
                tokens = 1
            duration = decode_chunk_time_us(len(active), tokens)
            end = now + duration
            if timing_trace:
                timing_trace(dict(phase="decode", pool_index=0, batch_size=len(active), token_count=tokens,
                                  kv_length=None,
                                  remaining_min=min(remaining[i] for i in active), decode_tokens=decode_tokens,
                                  start_us=now, end_us=end))
            for request_id in active:
                remaining[request_id] -= tokens
            now = end
            completed = [request_id for request_id in active if remaining[request_id] == 0]
            for request_id in completed:
                data[request_id]["finish"] = now
                active.remove(request_id)
                inflight -= 1
            continue

        next_times = [prefill_events[0][0]] if prefill_events else []
        if prefill_releases:
            next_times.append(prefill_releases[0][0])
        if kv_events:
            next_times.append(kv_events[0][0])
        next_client_send = next_client_send_time_us()
        if next_client_send < float("inf"):
            next_times.append(next_client_send)
        if not next_times:
            break
        now = max(now, min(next_times))

    return PipelineSchedule(
        requests=[
            PipelineRequestTiming(
                f"request_{i}", value["arrival"], value["admission"], value["prefill_finish"],
                value.get("kv_transfer_start", value["prefill_finish"]),
                value.get("kv_transfer_finish", value["prefill_finish"]), value["decode_start"],
                value["first_token"], value["finish"],
            )
            for i, value in sorted(data.items())
        ],
        prefill_batches=batches,
        peak_inflight_requests=peak,
    )


def schedule_colocated_serving(
    *,
    arrival_times_us: list[float],
    max_inflight_requests: int,
    prefill_pools: list[PrefillPoolConfig],
    decode_pools: list[DecodePoolConfig],
    prefill_service_time_us: float | Callable[[float], float],
    decode_tokens: int,
    decode_stride: int,
    decode_chunk_time_us: Callable[[int, int], float],
    timing_trace: Callable[[dict], None] | None = None,
) -> PipelineSchedule:
    """Schedule a non-PD deployment whose P and D pools share devices.

    One device pool cannot execute a prefill batch and a decode batch at the
    same time.  Decode keeps priority to preserve token latency; one queued
    prefill batch is admitted at a decode-token boundary, then joins the next
    continuous decode batch.  This is a non-preemptive approximation of
    chunked-prefill serving, rather than a claim of hardware concurrency.
    """
    if not prefill_pools or not decode_pools or max_inflight_requests < 1:
        raise ValueError("Serving pipeline requires pools and positive max_inflight_requests")
    prefill_time = _prefill_with_actual_batch(prefill_service_time_us)
    if len(prefill_pools) != 1 or len(decode_pools) != 1:
        raise ValueError("Colocated serving currently requires one prefill and one decode pool")

    pending = deque(sorted(enumerate(arrival_times_us), key=lambda item: (item[1], item[0])))
    active: list[int] = []
    remaining: dict[int, int] = {}
    data: dict[int, dict[str, float]] = {}
    batches: list[PrefillBatchRecord] = []
    inflight = peak = 0
    now = 0.0
    decode_limit = max(int(decode_pools[0].batch_size or max_inflight_requests), 1)
    prefill_limit = max(int(prefill_pools[0].batch_size), 1)

    def ready_pending() -> bool:
        return bool(pending and pending[0][1] <= now and inflight < max_inflight_requests)

    def run_prefill() -> bool:
        nonlocal now, inflight, peak
        if not ready_pending():
            return False
        capacity = min(prefill_limit, max_inflight_requests - inflight, decode_limit - len(active))
        if capacity <= 0:
            return False
        batch: list[tuple[int, float]] = []
        while pending and pending[0][1] <= now and len(batch) < capacity:
            batch.append(pending.popleft())
        if not batch:
            return False
        start = now
        timing = prefill_time(0, start, len(batch))
        # Colocated P/D cannot exploit the stage-zero release while Decode owns
        # the same devices, but it must still accept the PP timing contract.
        finish = timing.finish_time_us if isinstance(timing, PrefillServiceTiming) else start + timing
        if timing_trace:
            timing_trace(dict(phase="prefill", pool_index=0, batch_size=len(batch), start_us=start, end_us=finish))
        immediate_completions = 0
        for request_id, arrival in batch:
            data[request_id] = {
                "arrival": arrival,
                "admission": start,
                "prefill_finish": finish,
                "kv_transfer_start": finish,
                "kv_transfer_finish": finish,
                "decode_start": finish,
                "first_token": finish,
            }
            remaining[request_id] = max(decode_tokens - 1, 0)
            if remaining[request_id] > 0:
                active.append(request_id)
            else:
                data[request_id]["finish"] = finish
                immediate_completions += 1
        batches.append(PrefillBatchRecord(prefill_pools[0].name, [f"request_{i}" for i, _ in batch], start, finish))
        inflight += len(batch)
        peak = max(peak, inflight)
        inflight -= immediate_completions
        now = finish
        return True

    while pending or active:
        if not active:
            if run_prefill():
                continue
            if pending:
                now = max(now, pending[0][1])
                continue
            break

        # Keep the first-token latency of an admitted request ahead of any
        # later prefill.  Afterwards prefill may be inserted only at a token
        # boundary, never concurrently with this decode operation.
        if ready_pending():
            if run_prefill():
                continue

        tokens = min(decode_stride, min(remaining[request_id] for request_id in active))
        duration = decode_chunk_time_us(len(active), tokens)
        if timing_trace:
            timing_trace(dict(phase="decode", pool_index=0, batch_size=len(active), token_count=tokens,
                              kv_length=None,
                              remaining_min=min(remaining[i] for i in active), decode_tokens=decode_tokens,
                              start_us=now, end_us=now+duration))
        now += duration
        for request_id in active:
            remaining[request_id] -= tokens
        completed = [request_id for request_id in active if remaining[request_id] == 0]
        for request_id in completed:
            data[request_id]["finish"] = now
            active.remove(request_id)
            inflight -= 1

    return PipelineSchedule(
        requests=[
            PipelineRequestTiming(
                f"request_{i}", value["arrival"], value["admission"], value["prefill_finish"],
                value["kv_transfer_start"], value["kv_transfer_finish"], value["decode_start"],
                value["first_token"], value["finish"],
            )
            for i, value in sorted(data.items())
        ],
        prefill_batches=batches,
        peak_inflight_requests=peak,
    )


def _overlapping_peak(requests):
    peak = 0
    # Replica peaks may occur at different times. Count overlapping request
    # lifetimes, releasing completions before admissions at the same timestamp.
    inflight = 0
    events = [(r.admission_time_us, 1) for r in requests]
    events.extend((r.finish_time_us, -1) for r in requests)
    for _, change in sorted(events):
        inflight += change
        peak = max(peak, inflight)
    return peak


def schedule_replicated_serving(
    *,
    arrival_times_us: list[float],
    max_inflight_requests: int,
    prefill_pools: list[PrefillPoolConfig],
    decode_pools: list[DecodePoolConfig],
    colocated: bool,
    prefill_service_time_us: float | Callable[[int], float],
    decode_tokens: int,
    decode_stride: int,
    decode_chunk_time_us: Callable[[int, int], float] | Callable[[int, int, int], float],
    kv_transfer_time_us: Callable[[int, int], float] | None = None,
    timing_trace: Callable[[dict], None] | None = None,
) -> PipelineSchedule:
    """Run independent P/D replica pairs after deterministic request sharding.

    A serving replica is an independent TP domain.  It must not be represented
    as one larger decode batch or one wider collective merely because several
    replicas share the same topology JSON.  Requests are assigned round-robin
    so simultaneous burst traffic is balanced without introducing an
    unmodeled global dispatcher latency.
    """
    if len(prefill_pools) != len(decode_pools) or not prefill_pools:
        raise ValueError("Replicated serving requires equally sized non-empty prefill/decode pool lists")
    replica_count = len(prefill_pools)
    prefill_time = _prefill_with_actual_batch(prefill_service_time_us)
    # Ordinary serving retains its original batch/tokens[/pool] callback.
    accepts_pool_index = _accepts_timing_arguments(decode_chunk_time_us, 1, 1, 0)
    shards: list[list[tuple[int, float]]] = [[] for _ in range(replica_count)]
    for request_id, arrival in enumerate(arrival_times_us):
        shards[request_id % replica_count].append((request_id, arrival))
    active = min(replica_count, len(arrival_times_us))
    if max_inflight_requests < active:
        raise ValueError("max_inflight_requests must allow one slot per active replica")
    requests: list[PipelineRequestTiming] = []
    batches: list[PrefillBatchRecord] = []
    for replica_index, shard in enumerate(shards):
        if not shard:
            continue
        per_replica_inflight = max_inflight_requests // active + (replica_index < max_inflight_requests % active)
        local_arrivals = [arrival for _, arrival in shard]
        local_prefill_time = lambda pool, now, *, actual_batch_size, index=replica_index: prefill_time(index, now, actual_batch_size)
        local_decode_time = lambda batch, tokens, index=replica_index: (
            decode_chunk_time_us(batch, tokens, index)
            if accepts_pool_index else decode_chunk_time_us(batch, tokens)
        )
        local_trace = (lambda event, index=replica_index: timing_trace({**event, "pool_index": index})) if timing_trace else None
        if colocated:
            local = schedule_colocated_serving(
                arrival_times_us=local_arrivals,
                max_inflight_requests=per_replica_inflight,
                prefill_pools=[prefill_pools[replica_index]],
                decode_pools=[decode_pools[replica_index]],
                prefill_service_time_us=local_prefill_time,
                decode_tokens=decode_tokens,
                decode_stride=decode_stride,
                decode_chunk_time_us=local_decode_time,
                timing_trace=local_trace,
            )
        else:
            local = schedule_pd_pipeline(
                arrival_times_us=local_arrivals,
                max_inflight_requests=per_replica_inflight,
                prefill_pools=[prefill_pools[replica_index]],
                decode_pools=[decode_pools[replica_index]],
                prefill_service_time_us=local_prefill_time,
                decode_tokens=decode_tokens,
                decode_stride=decode_stride,
                decode_chunk_time_us=local_decode_time,
                timing_trace=local_trace,
                kv_transfer_time_us=(
                    (lambda _pool, batch_size, index=replica_index: kv_transfer_time_us(index, batch_size))
                    if kv_transfer_time_us else None
                ),
            )
        def global_id(value: str) -> str:
            local_index = int(value.removeprefix("request_"))
            return f"request_{shard[local_index][0]}"

        requests.extend(replace(r, request_id=global_id(r.request_id)) for r in local.requests)
        batches.extend(replace(b, request_ids=[global_id(r) for r in b.request_ids])
                       for b in local.prefill_batches)
    peak = _overlapping_peak(requests)
    return PipelineSchedule(
        requests=sorted(requests, key=lambda request: int(request.request_id.removeprefix("request_"))),
        prefill_batches=sorted(batches, key=lambda batch: (batch.start_time_us, batch.pool_name)),
        peak_inflight_requests=peak,
    )


@dataclass(frozen=True)
class MemoryPool:
    gpu_ids: list[int]
    tp: int
    dp: int
    weight_bytes: float
    kv_bytes_per_token: float
    workspace: Callable[[int, int], float]  # local batch, query tokens per request

    def ranks(self, request_id: int) -> list[int]:
        group = request_id % self.dp
        return self.gpu_ids[group*self.tp:(group+1)*self.tp]

    def workspace_for(self, requests: list[int], query_tokens: int) -> dict[int, float]:
        counts = [0] * self.dp
        for request in requests:
            counts[request % self.dp] += 1
        return {rank: self.workspace(count, query_tokens)
                for group, count in enumerate(counts) if count
                for rank in self.gpu_ids[group*self.tp:(group+1)*self.tp]}


class MemoryBudget:
    """Reserve completion KV at admission, track resident KV at each event.

    A reservation is not an allocation. It prevents late decode OOM without
    needing an unmodeled preemption/offload algorithm. DP requests are placed
    deterministically; TP ranks hold replicated MLA KV or their GQA shards.
    """
    def __init__(self, prefill, decode, capacities, *, isl, osl, fraction=.9,
                 runtime_bytes=2*1024**3, block_tokens=16, trace=False,
                 kv_free_fraction=None, static_memory_fraction=None):
        self.prefill, self.decode = prefill, decode
        self.isl, self.osl, self.block_tokens = isl, osl, block_tokens
        self.capacities = dict(capacities)
        for value in (kv_free_fraction, static_memory_fraction):
            if value is not None and (not isinstance(value, (int,float)) or isinstance(value, bool)
                                      or not math.isfinite(value) or not 0 < value <= 1):
                raise ValueError("KV memory fraction must be in (0, 1]")
        if kv_free_fraction is not None and static_memory_fraction is not None:
            raise ValueError("KV free fraction and static memory fraction are mutually exclusive")
        self.kv_free_fraction = kv_free_fraction
        self.static_memory_fraction = static_memory_fraction
        self.limits = {rank: int(size*fraction) for rank, size in capacities.items()}
        self.weights = {rank: max(pool.weight_bytes for pool in (prefill, decode) if rank in pool.gpu_ids)
                        for rank in capacities}
        self.static = {rank: size+runtime_bytes for rank, size in self.weights.items()}
        if static_memory_fraction is not None:
            for rank, weights in self.weights.items():
                if weights > capacities[rank]*static_memory_fraction:
                    raise ValueError(f"Model weights exceed weights+KV static budget on GPU {rank}")
        self.reserved, self.resident = {}, {}
        self.trace_enabled, self.trace = trace, []
        self.peaks = {rank: self.static[rank] for rank in capacities}
        self.reserved_peaks = dict(self.peaks)
        self.updates = 0
        self.kv_capacity_min = {rank: float("inf") for rank in capacities}
        self.observe(0, "weights_loaded")

    def kv_capacity(self, rank, workspace=0):
        """KV capacity bound, not an extra allocation added on top of KV use.

        Remaining-free fraction: after model/runtime/workspace allocation.
        Static fraction: weights + KV as a fraction of physical device memory.
        Both retain the independent hard total-memory budget.
        """
        from simulators.Analytics.analytical_model import analytical_kv_capacity
        return analytical_kv_capacity(self.capacities[rank], self.limits[rank],
            self.weights[rank], self.static[rank]-self.weights[rank], workspace,
            free_fraction=self.kv_free_fraction, static_fraction=self.static_memory_fraction)

    def kv(self, pool, tokens):
        from simulators.Analytics.analytical_model import analytical_kv_bytes
        return analytical_kv_bytes(tokens, self.block_tokens, pool.kv_bytes_per_token)

    def allocations(self, request_id, p_tokens, d_tokens):
        result = {}
        for pool, tokens in ((self.prefill, p_tokens), (self.decode, d_tokens)):
            if tokens:
                for rank in pool.ranks(request_id):
                    result[rank] = max(result.get(rank, 0), self.kv(pool, tokens))
        return result

    def can_admit(self, candidates):
        hypothetical = dict(self.reserved)
        for request in candidates:
            hypothetical[request] = self.allocations(request, self.isl, self.isl+self.osl)
        p_work = self.prefill.workspace_for(candidates, self.isl)
        d_work = self.decode.workspace_for(list(hypothetical), 1)
        return all(sum(v.get(rank, 0) for v in hypothetical.values()) <=
                   self.kv_capacity(rank, max(p_work.get(rank, 0), d_work.get(rank, 0)))
                   and self.static[rank]+max(p_work.get(rank, 0), d_work.get(rank, 0)) <= self.limits[rank]
                   for rank in self.capacities)

    def admit(self, candidates):
        if not self.can_admit(candidates):
            raise ValueError("Memory admission exceeds a GPU capacity budget")
        for request in candidates:
            self.reserved[request] = self.allocations(request, self.isl, self.isl+self.osl)
            self.resident[request] = self.allocations(request, self.isl, 0)
        for rank in self.capacities:
            used = self.static[rank] + sum(v.get(rank, 0) for v in self.reserved.values())
            self.reserved_peaks[rank] = max(self.reserved_peaks[rank], used)

    def handoff(self, requests):
        for request in requests:
            self.reserved[request] = self.allocations(request, 0, self.isl+self.osl)
            self.resident[request] = self.allocations(request, 0, self.isl)

    def copy_start(self, requests):
        for request in requests:
            self.resident[request] = self.allocations(request, self.isl, self.isl)

    def grow(self, request, generated):
        self.resident[request] = self.allocations(request, 0, self.isl+generated)

    def release(self, request):
        del self.resident[request]
        del self.reserved[request]

    def observe(self, time_us, event, workspace=None):
        workspace = workspace or {}
        snapshot = {}
        for rank in self.capacities:
            kv = sum(v.get(rank, 0) for v in self.resident.values())
            reserved = sum(v.get(rank, 0) for v in self.reserved.values())
            work = workspace.get(rank, 0)
            used = self.static[rank]+kv+work
            if not math.isfinite(used) or used > self.limits[rank]+1e-6:
                raise ValueError(f"Estimated OOM on GPU {rank}: {used:.0f} bytes > budget {self.limits[rank]}; event={event}")
            kv_capacity = self.kv_capacity(rank, work)
            if reserved > kv_capacity+1e-6 or kv > reserved+1e-6:
                raise ValueError(f"KV cache budget exceeded on GPU {rank}: reserved={reserved:.0f}, resident={kv:.0f}, capacity={kv_capacity:.0f}; event={event}")
            self.peaks[rank] = max(self.peaks[rank], used)
            self.kv_capacity_min[rank] = min(self.kv_capacity_min[rank], kv_capacity)
            snapshot[rank] = dict(resident_kv_bytes=kv, reserved_kv_bytes=reserved,
                                  kv_capacity_bytes=kv_capacity,
                                  free_kv_reservation_bytes=kv_capacity-reserved,
                                  workspace_bytes=work, total_bytes=used)
        self.updates += 1
        if self.trace_enabled:
            self.trace.append(dict(time_us=time_us, event=event, per_gpu=snapshot))

    def summary(self):
        return dict(source_mode="analytical_capacity_estimate", reservation_policy="full_output_kv",
                    requests_remaining_at_end=len(self.reserved),
                    kv_budget_policy=("remaining_free_fraction" if self.kv_free_fraction is not None else
                                      "weights_plus_kv_static_fraction" if self.static_memory_fraction is not None else "shared_capacity"),
                    kv_cache_free_gpu_memory_fraction=self.kv_free_fraction,
                    mem_fraction_static=self.static_memory_fraction,
                    assumptions=getattr(self, "assumptions", {}),
                    event_updates=self.updates, trace=self.trace,
                    per_gpu=[dict(gpu_id=rank, capacity_bytes=self.capacities[rank],
                                  usable_bytes=self.limits[rank], weight_bytes=self.weights[rank],
                                  runtime_reserved_bytes=self.static[rank]-self.weights[rank],
                                  resident_kv_bytes_at_end=sum(v.get(rank, 0) for v in self.resident.values()),
                                  reserved_kv_bytes_at_end=sum(v.get(rank, 0) for v in self.reserved.values()),
                                  kv_capacity_without_workspace_bytes=self.kv_capacity(rank),
                                  min_observed_kv_capacity_bytes=self.kv_capacity_min[rank],
                                  peak_estimated_bytes=self.peaks[rank],
                                  peak_static_plus_reserved_kv_bytes=self.reserved_peaks[rank])
                             for rank in self.capacities])


def _schedule_memory_pair(arrivals, limit, p_pool, d_pool, budget, prefill_time, decode_time,
          kv_time, osl, stride, timing_trace=None):
    pending = deque(enumerate(arrivals))
    active, remaining, data, batches = [], {}, {}, []
    now, peak = 0.0, 0
    prefill_event = None  # P resources held until KV handoff completes
    p_work = {}
    colocated = set(p_pool.gpu_ids) == set(d_pool.gpu_ids)
    while pending or active or prefill_event:
        if prefill_event is not None and prefill_event[2] <= now and not prefill_event[3]:
            ready, ids, finish, _ = prefill_event
            budget.copy_start(ids)
            p_work = {}
            prefill_event = (ready, ids, finish, True)
            budget.observe(now, "kv_copy_start")
        if prefill_event is not None and prefill_event[0] <= now:
            ready, ids, _, _ = prefill_event
            budget.handoff(ids)
            for request in ids:
                data[request]["first_token"] = ready
                remaining[request] = osl-1
                if osl > 1:
                    active.append(request)
                else:
                    data[request]["decode_start"] = ready
                    data[request]["finish"] = ready
                    budget.release(request)
            prefill_event, p_work = None, {}
            budget.observe(now, "kv_handoff")
        if pending and pending[0][1] <= now and prefill_event is None:
            # Decode's batch limit bounds each execution, not all resident
            # requests. Prefilled requests may wait while retaining their KV.
            capacity = min(p_pool.batch_size, limit-len(budget.reserved))
            candidates = []
            for request, arrival in pending:
                if arrival > now or len(candidates) >= capacity:
                    break
                candidates.append(request)
            lo, hi = 0, len(candidates)
            while lo < hi:
                mid = (lo+hi+1)//2
                if budget.can_admit(candidates[:mid]):
                    lo = mid
                else:
                    hi = mid-1
            if lo:
                ids = candidates[:lo]
                budget.admit(ids)
                peak = max(peak, len(budget.reserved))
                p_work = budget.prefill.workspace_for(ids, budget.isl)
                budget.observe(now, "prefill_start", p_work)
                timing = prefill_time(now, len(ids))
                finish = timing.finish_time_us if isinstance(timing, PrefillServiceTiming) else now+timing
                if timing_trace:
                    timing_trace(dict(phase="prefill", pool_index=0, batch_size=len(ids), start_us=now, end_us=finish))
                handoff = finish + (0 if colocated else kv_time(len(ids)))
                if not math.isfinite(handoff) or handoff < now:
                    raise ValueError("Invalid memory-aware prefill service time")
                for request in ids:
                    _, arrival = pending.popleft()
                    data[request] = dict(arrival=arrival, admission=now, prefill_finish=finish,
                                         kv_start=finish, kv_finish=handoff)
                batches.append(PrefillBatchRecord(p_pool.name, [f"request_{r}" for r in ids], now, finish))
                prefill_event = (handoff, ids, finish, False)
                if colocated:
                    now = handoff
                    continue
            elif not active and prefill_event is None:
                raise ValueError("Estimated OOM: one request plus its completion KV and workspace cannot fit; inspect per-GPU weights/capacity and memory_policy")
        if active:
            running = active[:d_pool.batch_size or len(active)]
            for request in running:
                data[request].setdefault("decode_start", now)
            tokens = min(stride, min(remaining[r] for r in running))
            kv_length = max(budget.isl+osl-1-remaining[r] for r in running)
            duration = decode_time(len(running), tokens, kv_length)
            external = (prefill_event[0] if prefill_event[3] else prefill_event[2]) if prefill_event else float("inf")
            if pending and pending[0][1] > now:
                external = min(external, pending[0][1])
            if external < now+duration and tokens > 1:
                tokens = 1
                duration = decode_time(len(running), tokens, kv_length)
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("Invalid memory-aware decode service time")
            if timing_trace:
                timing_trace(dict(phase="decode", pool_index=0, batch_size=len(running), token_count=tokens,
                                  kv_length=kv_length, input_length=budget.isl,
                                  remaining_min=min(remaining[r] for r in running), decode_tokens=osl,
                                  start_us=now, end_us=now+duration))
            work = dict(p_work)
            work.update(budget.decode.workspace_for(running, 1))
            for request in running:
                remaining[request] -= tokens
                budget.grow(request, osl-1-remaining[request])
            budget.observe(now, "decode_chunk_preallocated", work)
            now += duration
            for request in running:
                if remaining[request] == 0:
                    data[request]["finish"] = now
                    active.remove(request)
                    budget.release(request)
            budget.observe(now, "decode_complete", p_work)
            continue
        next_times = []
        if prefill_event:
            next_times.append(prefill_event[0] if prefill_event[3] else prefill_event[2])
        if pending and pending[0][1] > now:
            next_times.append(pending[0][1])
        if next_times:
            now = min(next_times)
        elif pending:
            raise ValueError("Memory-aware scheduler cannot make progress")
    records = [PipelineRequestTiming(f"request_{r}", v["arrival"],v["admission"],v["prefill_finish"],
               v["kv_start"],v["kv_finish"],v["decode_start"],v["first_token"],v["finish"])
               for r,v in sorted(data.items())]
    return PipelineSchedule(records, batches, peak)


def schedule_memory_serving(*, arrival_times_us, max_inflight_requests, prefill_pools,
                            decode_pools, budgets, prefill_time, decode_time,
                            kv_time, decode_tokens, decode_stride, timing_trace=None):
    count = len(budgets)
    requests, batches = [], []
    for index, budget in enumerate(budgets):
        global_ids = list(range(index, len(arrival_times_us), count))
        if not global_ids:
            continue
        active_replicas = min(count, len(arrival_times_us))
        limit = max_inflight_requests//active_replicas + (index < max_inflight_requests%active_replicas)
        if limit < 1:
            raise ValueError("Memory-aware max_inflight_requests must allow one slot per active replica, or use auto")
        local = _schedule_memory_pair([arrival_times_us[r] for r in global_ids], limit,
            prefill_pools[index], decode_pools[index], budget,
            lambda time, batch: prefill_time(index, time, batch),
            lambda batch, tokens, length: decode_time(batch, tokens, index, length),
            lambda batch: kv_time(index, batch), decode_tokens, decode_stride,
            (lambda event, index=index: timing_trace({**event, "pool_index": index})) if timing_trace else None)
        def global_id(value):
            return f"request_{global_ids[int(value.removeprefix('request_'))]}"
        requests.extend(replace(r, request_id=global_id(r.request_id)) for r in local.requests)
        batches.extend(replace(b, request_ids=[global_id(r) for r in b.request_ids]) for b in local.prefill_batches)
    peak = _overlapping_peak(requests)
    return PipelineSchedule(sorted(requests,key=lambda r:int(r.request_id.removeprefix("request_"))),
                            sorted(batches,key=lambda b:(b.start_time_us,b.pool_name)), peak), {
        "source_mode": "analytical_capacity_estimate", "replicas": [b.summary() for b in budgets],
        "notes": ["Full-output KV reserved at admission; resident KV grows per decode chunk.",
                  "Workspace uses native AIC family formulas; runtime reserve and weight overhead are assumptions.",
                  "PP=1; P resources held until KV handoff; mixed decode lengths timed at maximum active KV length."]}
