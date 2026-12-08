"""构建可配置的 AI 服务器拓扑。

这个模块将多台 AI 服务器及其连接关系表示为 NetworkX 图。
图里的节点包括 controller、switch、cpu、memory 和 gpu；
边则表示它们之间的通信链路，并可以为不同链路设置不同的时延和带宽。

注意这里的时间单位已经统一为 `ns`，所以所有 latency 字段都以纳秒表示。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import networkx as nx

from .units import parse_bps, parse_time_ns


@dataclass(frozen=True)
class AIServerTopologyConfig:
    """AI 服务器拓扑的配置对象。

    参数含义：
    - num_boards: 板子的数量，也可以理解为有多少个逻辑分组
    - gpus_per_board: 每个板子下挂多少张 GPU
    - intra_board_latency_ns: 板内链路时延，单位 ns
    - intra_board_bandwidth_bps: 板内链路带宽，单位 bits/s
    - inter_board_latency_ns: 板间链路时延，单位 ns
    - inter_board_bandwidth_bps: 板间链路带宽，单位 bits/s
    - include_controller: 是否额外加一个 controller 节点
    - board_prefix / switch_prefix / cpu_prefix / memory_prefix / gpu_prefix:
      节点命名前缀，方便生成更规整、可读的节点名
    """

    num_boards: int
    gpus_per_board: int
    intra_board_latency_ns: float = 100_000.0
    intra_board_bandwidth_bps: float = 400_000_000_000.0
    inter_board_latency_ns: float = 1_000_000.0
    inter_board_bandwidth_bps: float = 100_000_000_000.0
    include_controller: bool = True
    board_prefix: str = "board"
    switch_prefix: str = "switch"
    cpu_prefix: str = "cpu"
    memory_prefix: str = "memory"
    gpu_prefix: str = "gpu"

    def __post_init__(self) -> None:
        """在对象创建后做参数合法性检查。"""
        if self.num_boards < 1:
            raise ValueError("num_boards must be at least 1")
        if self.gpus_per_board < 1:
            raise ValueError("gpus_per_board must be at least 1")
        object.__setattr__(self, "intra_board_latency_ns", parse_time_ns(self.intra_board_latency_ns))
        object.__setattr__(self, "inter_board_latency_ns", parse_time_ns(self.inter_board_latency_ns))
        object.__setattr__(self, "intra_board_bandwidth_bps", parse_bps(self.intra_board_bandwidth_bps))
        object.__setattr__(self, "inter_board_bandwidth_bps", parse_bps(self.inter_board_bandwidth_bps))
        if self.intra_board_latency_ns < 0 or self.inter_board_latency_ns < 0:
            raise ValueError("latency must be non-negative")
        if self.intra_board_bandwidth_bps <= 0 or self.inter_board_bandwidth_bps <= 0:
            raise ValueError("bandwidth must be positive")


def build_ai_server_topology(config: AIServerTopologyConfig) -> nx.Graph:
    """根据配置构建 AI 服务器之间的网络拓扑图。

    返回的图中，每条边都带有：
    - `latency_ns`: 链路时延，单位 ns
    - `bandwidth_bps`: 链路带宽，单位 bits/s

    这样通信仿真器在求最短路和算传输时间时就有统一数据来源。
    """
    graph = nx.Graph()

    # 可选 controller。
    # 如果后续你要模拟集中式控制、调度或管理层，这个节点会很有用。
    if config.include_controller:
        graph.add_node("controller", role="controller")

    # 按配置创建每个板子、每个 switch、每个 CPU 和每个 memory 节点。
    board_names: List[str] = [f"{config.board_prefix}-{i}" for i in range(config.num_boards)]
    switch_names: List[str] = [f"{config.switch_prefix}-{i}" for i in range(config.num_boards)]
    cpu_names: List[str] = [f"{config.cpu_prefix}-{i}" for i in range(config.num_boards)]
    memory_names: List[str] = [f"{config.memory_prefix}-{i}" for i in range(config.num_boards)]
    for board_name in board_names:
        graph.add_node(board_name, role="board")
    for switch_name in switch_names:
        graph.add_node(switch_name, role="switch")
    for cpu_name in cpu_names:
        graph.add_node(cpu_name, role="cpu")
    for memory_name in memory_names:
        graph.add_node(memory_name, role="memory")

    # controller 到各个 switch 的链路。
    if config.include_controller:
        for switch_name in switch_names:
            graph.add_edge(
                "controller",
                switch_name,
                link_type="control",
                latency_ns=config.inter_board_latency_ns,
                bandwidth_bps=config.inter_board_bandwidth_bps,
            )

    # 为每一块板建立板内资源连接：
    # - switch -> cpu
    # - cpu -> memory
    for board_index, (board_name, switch_name, cpu_name, memory_name) in enumerate(
        zip(board_names, switch_names, cpu_names, memory_names)
    ):
        graph.nodes[cpu_name]["board"] = board_name
        graph.nodes[memory_name]["board"] = board_name

        graph.add_edge(
            switch_name,
            cpu_name,
            link_type="switch_to_cpu",
            latency_ns=config.intra_board_latency_ns,
            bandwidth_bps=config.intra_board_bandwidth_bps,
        )

        graph.add_edge(
            cpu_name,
            memory_name,
            link_type="cpu_to_memory",
            latency_ns=config.intra_board_latency_ns,
            bandwidth_bps=config.intra_board_bandwidth_bps,
        )

    # 为每块板挂接 GPU。
    for board_index, (board_name, switch_name) in enumerate(zip(board_names, switch_names)):
        for gpu_index in range(config.gpus_per_board):
            gpu_name = f"{config.gpu_prefix}-{board_index}-{gpu_index}"
            graph.add_node(gpu_name, role="gpu", board=board_name, switch=switch_name)
            graph.add_edge(
                gpu_name,
                switch_name,
                link_type="intra_board",
                latency_ns=config.intra_board_latency_ns,
                bandwidth_bps=config.intra_board_bandwidth_bps,
            )

    # 板间互联：所有 switch 两两相连。
    for left_index in range(len(switch_names)):
        for right_index in range(left_index + 1, len(switch_names)):
            left_switch = switch_names[left_index]
            right_switch = switch_names[right_index]
            graph.add_edge(
                left_switch,
                right_switch,
                link_type="inter_board",
                latency_ns=config.inter_board_latency_ns,
                bandwidth_bps=config.inter_board_bandwidth_bps,
            )

    return graph
