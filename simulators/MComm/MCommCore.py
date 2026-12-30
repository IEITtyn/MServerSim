"""MComm 核心接口层。

这里放对外暴露的核心类和核心方法：
- 拓扑配置与构建
- 通信任务提交
- 仿真时间推进
- 已完成任务返回

通信相关的 rate 求解细节放在 `comm_sim/comm_core.py` 中。
这个文件负责维护任务状态、驱动事件循环，并在每次查询时推进仿真。
时间单位统一使用 `ns`，通信大小统一使用 `bits`，带宽统一使用 `bits/s`。
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Dict, List

import networkx as nx

from .comm_sim.comm_core import NS_PER_SECOND, CommunicationTask, CompletedTask, _RateSolver
from .units import parse_bits, parse_time_ns


TIME_TOLERANCE_NS = 1e-6
REMAINING_SIZE_TOLERANCE_BITS = 1e-3


@dataclass(frozen=True)
class ActiveTaskSnapshot:
    """当前时刻一条活跃通信流的只读快照。"""

    task_id: int
    source: str
    destination: str
    submit_time_ns: float
    ready_time_ns: float
    remaining_size_bits: float
    allocated_bandwidth_bps: float


@dataclass(frozen=True)
class CommunicationStateSnapshot:
    """当前仿真时刻的通信侧整体状态。"""

    current_time_ns: float
    active_tasks: List[ActiveTaskSnapshot]


class MCommSimulator:
    """MComm 对外核心仿真器。

    这个类负责：
    - 接收通信任务
    - 按查询时间推进仿真
    - 返回已完成任务

    真正“算每条流量 rate”的工作交给 `comm_sim/comm_core.py`。
    """

    def __init__(self, topology: nx.Graph) -> None:
        if topology.number_of_nodes() == 0:
            raise ValueError("topology must not be empty")

        # 拓扑是仿真器的“物理世界”，后续所有路由和带宽求解都依赖它。
        self._topology = topology
        # `_solver` 只负责算带宽，不负责推进时间。
        self._solver = _RateSolver(topology)
        # 任务 id 递增分配，便于测试、调试和结果回溯。
        self._next_task_id = itertools.count(1)
        # 所有任务的统一状态表，按 task_id 维护。
        self._tasks: Dict[int, CommunicationTask] = {}
        self._pending: list[tuple[float, int]] = []
        # 当前仿真已经推进到的时间点。
        self._current_time_ns = 0.0

    def submit_communication_task(
        self,
        source: str,
        destination: str,
        communication_size_bits: float | str,
        submit_time_ns: float | str = 0.0,
    ) -> int:
        """输入一条通信任务，并返回任务 id。

        这个接口适合“提前排队”任务：
        - 任务可以安排到未来时刻
        - 仿真器不会立刻推进时间
        - 真正是否开始传输，要等 `get_completed_tasks()` 推进到对应时刻
        """
        communication_size_bits_value = parse_bits(communication_size_bits)
        submit_time_ns_value = parse_time_ns(submit_time_ns)
        self._validate_task_input(source, destination, communication_size_bits_value, submit_time_ns_value)
        return self._register_task(
            source=source,
            destination=destination,
            communication_size_bits=communication_size_bits_value,
            submit_time_ns=submit_time_ns_value,
        )

    def inject_traffic(
        self,
        source: str,
        destination: str,
        communication_size_bits: float | str,
        inject_time_ns: float | str,
        path_override: tuple[str, ...] | list[str] | None = None,
    ) -> int:
        """在指定仿真时刻向指定节点之间打入一条流量。

        这个接口允许你把流量安排到未来时刻：
        - `inject_time_ns` 可以等于当前仿真时间，也可以晚于当前仿真时间
        - 仿真器会在时间推进到注入时刻后，才把这条流量纳入竞争
        - 但不能把流量打回过去，因为那会破坏已经推进过的仿真状态
        """
        communication_size_bits_value = parse_bits(communication_size_bits)
        inject_time_ns_value = parse_time_ns(inject_time_ns)
        self._validate_task_input(source, destination, communication_size_bits_value, inject_time_ns_value)
        if inject_time_ns_value + TIME_TOLERANCE_NS < self._current_time_ns:
            raise ValueError("inject_time_ns must not be earlier than current simulation time")

        return self._register_task(
            source=source,
            destination=destination,
            communication_size_bits=communication_size_bits_value,
            submit_time_ns=inject_time_ns_value,
            path_override=path_override,
        )

    def get_completed_tasks(self, current_time_ns: float | str | None = None) -> List[CompletedTask]:
        """推进仿真并返回完成任务。

        两种调用方式对应两种语义： 
        - 传入 `current_time_ns`：把仿真推进到这个时间点，并返回这段时间内完成的任务
        - 不传 `current_time_ns`：只推进到“下一个完成事件”，返回那一批刚完成的任务
        """
        current_time_ns_value = parse_time_ns(current_time_ns) if current_time_ns is not None else None
        if current_time_ns_value is not None and current_time_ns_value < 0:
            raise ValueError("current_time_ns must be non-negative")
        if current_time_ns_value is not None and current_time_ns_value + TIME_TOLERANCE_NS < self._current_time_ns:
            raise ValueError("current_time_ns must not go backwards")

        completed_tasks: List[CompletedTask] = []

        while True:
            while self._pending and self._pending[0][0] <= self._current_time_ns:
                arrival, task_id = heapq.heappop(self._pending)
                completed_tasks.append(CompletedTask(task_id, arrival))
            if current_time_ns_value is None and completed_tasks:
                return completed_tasks
            if current_time_ns_value is not None and self._current_time_ns >= current_time_ns_value:
                break

            # 当前已经进入传输阶段、正在竞争链路带宽的任务。
            active_tasks = self._get_active_tasks(self._current_time_ns)
            # 未来最近会进入系统的任务，用于判断下一个事件点。
            next_ready_time_ns = self._next_wakeup(after_time_ns=self._current_time_ns)

            # 如果当前没有活跃任务，说明系统在等下一条流到达。
            if not active_tasks:
                if current_time_ns_value is None:
                    if next_ready_time_ns is None:
                        return completed_tasks
                    self._current_time_ns = max(self._current_time_ns, next_ready_time_ns)
                    continue

                if next_ready_time_ns is None or next_ready_time_ns > current_time_ns_value:
                    self._current_time_ns = current_time_ns_value
                    break
                self._current_time_ns = max(self._current_time_ns, next_ready_time_ns)
                continue

            # 求解当前活跃任务的公平带宽分配。
            rate_by_task_id = self._solver.solve_max_min_fair_rates(active_tasks)
            for task in active_tasks:
                task.allocated_bandwidth_bps = rate_by_task_id[task.task_id]

            # 下一事件可能是“某条流先完成”，也可能是“有新流进入系统”。
            next_completion_time_ns = self._get_next_completion_time_ns(active_tasks, rate_by_task_id)
            candidate_event_times = [next_completion_time_ns]
            if current_time_ns_value is not None:
                candidate_event_times.append(current_time_ns_value)
            if next_ready_time_ns is not None and next_ready_time_ns > self._current_time_ns:
                candidate_event_times.append(next_ready_time_ns)
            event_time_ns = min(candidate_event_times)

            # 把所有活跃任务推进到这个事件点。
            self._advance_active_tasks(active_tasks, rate_by_task_id, event_time_ns)
            self._current_time_ns = event_time_ns

            completion_cutoff_ns = (
                next_completion_time_ns
                if current_time_ns_value is None
                else min(next_completion_time_ns, current_time_ns_value)
            )
            for task in active_tasks:
                if (
                    task.completion_time_ns is None
                    and task.remaining_size_bits <= REMAINING_SIZE_TOLERANCE_BITS
                    and self._current_time_ns + TIME_TOLERANCE_NS >= completion_cutoff_ns
                ):
                    task.remaining_size_bits = 0.0
                    # Release capacity immediately. Notify dependents only on arrival.
                    task.completion_time_ns = self._current_time_ns + task.path_latency_ns
                    heapq.heappush(self._pending, (task.completion_time_ns, task.task_id))

        completed_tasks.sort(key=lambda task: (task.completion_time_ns, task.task_id))
        return completed_tasks

    def get_task(self, task_id: int) -> CommunicationTask:
        """按任务 id 读取完整任务信息，便于调试或扩展。"""
        try:
            return self._tasks[task_id]
        except KeyError as exc:
            raise KeyError(f"unknown task_id: {task_id}") from exc

    @property
    def current_time_ns(self) -> float:
        """Return the simulator's current logical time."""
        return self._current_time_ns

    def peek_next_event_time_ns(self) -> float | None:
        """Return the next communication-side event time without advancing state."""
        active_tasks = self._get_active_tasks(self._current_time_ns)
        next_ready_time_ns = self._next_wakeup(after_time_ns=self._current_time_ns)

        if not active_tasks:
            return next_ready_time_ns

        rate_by_task_id = self._solver.solve_max_min_fair_rates(active_tasks)
        next_completion_time_ns = self._get_next_completion_time_ns(active_tasks, rate_by_task_id)
        candidate_event_times = [next_completion_time_ns]
        if next_ready_time_ns is not None and next_ready_time_ns > self._current_time_ns:
            candidate_event_times.append(next_ready_time_ns)
        return min(candidate_event_times) if candidate_event_times else None

    def snapshot_state(self) -> CommunicationStateSnapshot:
        """返回当前时刻所有活跃通信流的剩余状态，不推进仿真。"""
        active_tasks = self._get_active_tasks(self._current_time_ns)
        if active_tasks:
            rate_by_task_id = self._solver.solve_max_min_fair_rates(active_tasks)
        else:
            rate_by_task_id = {}

        snapshots = [
            ActiveTaskSnapshot(
                task_id=task.task_id,
                source=task.source,
                destination=task.destination,
                submit_time_ns=task.submit_time_ns,
                ready_time_ns=task.ready_time_ns,
                remaining_size_bits=max(0.0, float(task.remaining_size_bits)),
                allocated_bandwidth_bps=max(0.0, float(rate_by_task_id.get(task.task_id, task.allocated_bandwidth_bps))),
            )
            for task in sorted(active_tasks, key=lambda item: item.task_id)
        ]
        return CommunicationStateSnapshot(current_time_ns=self._current_time_ns, active_tasks=snapshots)

    def _register_task(
        self,
        source: str,
        destination: str,
        communication_size_bits: float,
        submit_time_ns: float,
        path_override: tuple[str, ...] | list[str] | None = None,
    ) -> int:
        """把一条已经通过校验的任务写入仿真器状态。"""
        task_id = next(self._next_task_id)
        task = self._solver.build_communication_task(
            task_id=task_id,
            source=source,
            destination=destination,
            communication_size_bits=communication_size_bits,
            submit_time_ns=submit_time_ns,
            path_override=path_override,
        )
        self._tasks[task_id] = task
        return task_id

    def _validate_task_input(
        self,
        source: str,
        destination: str,
        communication_size_bits: float,
        submit_time_ns: float,
    ) -> None:
        if source not in self._topology:
            raise ValueError(f"unknown source node: {source}")
        if destination not in self._topology:
            raise ValueError(f"unknown destination node: {destination}")
        if source == destination:
            raise ValueError("source and destination must be different")
        if communication_size_bits <= 0:
            raise ValueError("communication_size_bits must be positive")
        if submit_time_ns < 0:
            raise ValueError("submit_time_ns must be non-negative")

    def _get_active_tasks(self, at_time_ns: float) -> List[CommunicationTask]:
        # 只有已经到达 ready_time、但还没完成的任务，才有资格参与当前带宽竞争。
        return [
            task
            for task in self._tasks.values()
            if task.completion_time_ns is None and task.ready_time_ns <= at_time_ns + TIME_TOLERANCE_NS
        ]

    def _next_wakeup(self, after_time_ns: float) -> float | None:
        ready = self._get_next_ready_time_ns(after_time_ns)
        if not self._pending:
            return ready
        arrival = self._pending[0][0]
        return arrival if ready is None else min(ready, arrival)

    def _get_next_ready_time_ns(self, after_time_ns: float) -> float | None:
        # 在所有未完成任务里，找到未来最近的 ready 时刻。
        future_ready_times = [
            task.ready_time_ns
            for task in self._tasks.values()
            if task.completion_time_ns is None and task.ready_time_ns > after_time_ns + TIME_TOLERANCE_NS
        ]
        return min(future_ready_times, default=None)

    def _get_next_completion_time_ns(
        self,
        active_tasks: List[CommunicationTask],
        rate_by_task_id: Dict[int, float],
    ) -> float:
        # 在当前带宽分配下，估计每条活跃流还要多久才能传完。
        completion_times_ns: List[float] = []
        for task in active_tasks:
            rate_bps = rate_by_task_id[task.task_id]
            if rate_bps <= 0:
                continue
            # rate 的单位是 bits/s，所以要乘上 1e9 才能换算成 ns。
            time_to_finish_ns = task.remaining_size_bits / rate_bps * NS_PER_SECOND
            completion_times_ns.append(self._current_time_ns + time_to_finish_ns)

        if not completion_times_ns:
            raise RuntimeError("active tasks exist but no positive bandwidth was allocated")
        return min(completion_times_ns)

    def _advance_active_tasks(
        self,
        active_tasks: List[CommunicationTask],
        rate_by_task_id: Dict[int, float],
        target_time_ns: float,
    ) -> None:
        # 速率乘以时间，得到这一段时间里实际传输了多少比特。
        delta_ns = max(0.0, target_time_ns - self._current_time_ns)
        if delta_ns <= 0:
            return

        for task in active_tasks:
            rate_bps = rate_by_task_id[task.task_id]
            transmitted_bits = rate_bps * delta_ns / NS_PER_SECOND
            task.remaining_size_bits = max(0.0, task.remaining_size_bits - transmitted_bits)
