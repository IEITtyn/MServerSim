"""MComm 通信 rate 求解器。

这个模块只负责一件事：
给定当前活跃的通信任务，按照 max-min fairness 计算每条流量的带宽。

它不维护任务时间，不推进事件，也不返回完成任务。
时间单位统一使用 `ns`，通信大小统一使用 `bits`，带宽统一使用 `bits/s`。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Tuple

import networkx as nx


NS_PER_SECOND = 1_000_000_000.0


@dataclass
class CommunicationTask:
    """通信任务状态。

    这里保留的是求解器需要知道的信息：路径、剩余工作量和完成状态。
    所有时间字段都使用 ns。
    """

    task_id: int
    source: str
    destination: str
    communication_size_bits: float
    submit_time_ns: float
    path: Tuple[str, ...]
    path_edges: Tuple[Tuple[str, str], ...]
    path_latency_ns: float
    switch_latency_ns: float
    ready_time_ns: float
    remaining_size_bits: float
    allocated_bandwidth_bps: float = 0.0
    completion_time_ns: float | None = None


@dataclass(frozen=True)
class CompletedTask:
    """完成任务的轻量结果。"""

    task_id: int
    completion_time_ns: float


def _delay(attrs, key):
    value = float(attrs.get(key, 0.0))
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be finite and non-negative")
    return value


def _node_delay(attrs):
    key = {"switch": "switch_latency_ns", "nic": "nic_latency_ns"}.get(attrs.get("role"))
    return _delay(attrs, key) if key else 0.0


def routing_weight(graph):
    """Minimize fixed delay, breaking ties by hops, even for zero-delay links."""
    nodes = {n: _node_delay(data).as_integer_ratio() for n, data in graph.nodes(data=True)}
    links = {(u, v): _delay(data, "latency_ns").as_integer_ratio()
             for u, v, data in graph.edges(data=True)}
    # Binary floats have power-of-two denominators. Integer ticks avoid an
    # epsilon that could reverse the order of two close delays.
    scale = max((d for _, d in (*nodes.values(), *links.values())), default=1)
    def ticks(pair):
        return pair[0] * (scale // pair[1])

    costs = {}
    for (u, v), delay in links.items():
        # Each interior node contributes twice. Endpoint costs are constant
        # across routes. A simple path has fewer than len(graph) hops.
        cost = (2 * ticks(delay) + ticks(nodes[u]) + ticks(nodes[v])) * (len(graph) + 1) + 1
        costs[u, v] = cost
        if not graph.is_directed():
            costs[v, u] = cost
    return lambda u, v, data: costs[u, v]


class _RateSolver:
    """只负责计算活跃任务的公平带宽分配。"""

    def __init__(self, topology: nx.Graph) -> None:
        if topology.number_of_nodes() == 0:
            raise ValueError("topology must not be empty")
        # 求解器需要知道整张拓扑，才能查看每条链路的容量和每条流经过哪些边。
        self._topology = topology
        self._weight = routing_weight(topology)

    def build_communication_task(
        self,
        task_id: int,
        source: str,
        destination: str,
        communication_size_bits: float,
        submit_time_ns: float,
        path_override: tuple[str, ...] | list[str] | None = None,
    ) -> CommunicationTask:
        """构造一条通信任务，并把最短时延路径一并算出来。

        这个方法只做“任务初始化”，不负责推进仿真时间。
        它会把下面三件事一次性准备好：
        - 最短时延路径
        - 路径总时延
        - 初始剩余工作量
        """
        path = list(path_override) if path_override is not None else nx.shortest_path(self._topology, source, destination, weight=self._weight)
        if not path or path[0] != source or path[-1] != destination or any(node not in self._topology for node in path):
            raise ValueError("path_override must be a valid path from source to destination")
        if any(not self._topology.has_edge(path[index], path[index + 1]) for index in range(len(path) - 1)):
            raise ValueError("path_override contains a non-existent topology edge")
        # 拓扑图的邻接关系可以是无向的，但 PCIe/NIC 链路的带宽是全双工
        # 的；这里必须保留实际传输方向，不能把 (u, v) 与 (v, u) 合并。
        path_edges = tuple(self._normalize_edge(path[i], path[i + 1]) for i in range(len(path) - 1))
        # Charge the fixed delay once after serialization, including forced routes.
        link_latency_ns = math.fsum(_delay(self._topology.edges[e], "latency_ns") for e in path_edges)
        switch_latency_ns = math.fsum(_node_delay(self._topology.nodes[n]) for n in path
                                     if self._topology.nodes[n].get("role") == "switch")
        path_latency_ns = link_latency_ns + math.fsum(_node_delay(self._topology.nodes[n]) for n in path)

        return CommunicationTask(
            task_id=task_id,
            source=source,
            destination=destination,
            communication_size_bits=communication_size_bits,
            submit_time_ns=submit_time_ns,
            path=tuple(path),
            path_edges=path_edges,
            path_latency_ns=path_latency_ns,
            switch_latency_ns=switch_latency_ns,
            ready_time_ns=submit_time_ns,
            remaining_size_bits=communication_size_bits,
        )

    def solve_max_min_fair_rates(self, active_tasks: List[CommunicationTask]) -> Dict[int, float]:
        """对活跃任务做最大最小公平带宽分配。

        这个方法只做 rate 求解，不碰时间推进。
        调用者拿到 rate 之后，可以自己决定怎么推进仿真时间。
        """
        # 先把每条链路的总带宽拿出来，作为本轮可分配的容量上限。
        # nx.Graph 只保存一条无向拓扑边，但物理链路是全双工的；为每条
        # 拓扑边显式创建两个方向的独立容量池。
        residual_capacity: Dict[Tuple[str, str], float] = {}
        for left, right, data in self._topology.edges(data=True):
            bandwidth = data["bandwidth_bps"]
            residual_capacity[(left, right)] = bandwidth
            residual_capacity[(right, left)] = bandwidth
        # rates 保存每条流当前最终分到的带宽，单位是 bits/s。
        rates: Dict[int, float] = {task.task_id: 0.0 for task in active_tasks}
        # unfrozen_task_ids 表示还可以继续“整体抬高速率”的任务。
        unfrozen_task_ids = {task.task_id for task in active_tasks}
        # task_by_id 便于按任务 id 快速查找路径信息。
        task_by_id = {task.task_id: task for task in active_tasks}

        while unfrozen_task_ids:
            # 统计当前还没冻结的任务分别占用了哪些链路。
            link_to_unfrozen_tasks: Dict[Tuple[str, str], List[int]] = {}
            for task_id in unfrozen_task_ids:
                for edge in task_by_id[task_id].path_edges:
                    link_to_unfrozen_tasks.setdefault(edge, []).append(task_id)

            # 对每条链路，计算“如果这些任务平均分这一条链路，它们最多还能涨多少”。
            candidate_shares: List[Tuple[Tuple[str, str], float]] = []
            for edge, users in link_to_unfrozen_tasks.items():
                if users:
                    candidate_shares.append((edge, residual_capacity[edge] / len(users)))

            if not candidate_shares:
                break

            # 这一轮中最先被打满的链路，就是当前的瓶颈链路。
            delta_rate_bps = min(share for _, share in candidate_shares)
            bottleneck_edges = {
                edge for edge, share in candidate_shares if math.isclose(share, delta_rate_bps, abs_tol=1e-9)
            }

            # 还没冻结的任务，统一先往上抬到这一轮的公平增量。
            for task_id in unfrozen_task_ids:
                rates[task_id] += delta_rate_bps

            # 相应地扣减这些任务消耗掉的链路容量。
            for edge, users in link_to_unfrozen_tasks.items():
                residual_capacity[edge] = max(0.0, residual_capacity[edge] - delta_rate_bps * len(users))

            # 经过瓶颈链路的任务不能再继续涨了，否则会突破该链路容量。
            frozen_this_round = {
                task_id
                for task_id in unfrozen_task_ids
                if any(edge in bottleneck_edges for edge in task_by_id[task_id].path_edges)
            }
            if not frozen_this_round:
                raise RuntimeError("max-min solver failed to freeze any task")

            unfrozen_task_ids -= frozen_this_round

        return rates

    @staticmethod
    def _normalize_edge(left: str, right: str) -> Tuple[str, str]:
        # 保留方向：正反向链路分别拥有独立的全双工带宽。
        return (left, right)
