# nccl 拓扑构建约束

拓扑生成必须同时描述物理连接关系和集合通信的推荐 rank 顺序，不能默认
`GPU rank 0, 1, ..., N-1` 就是物理 Ring 顺序。

## Ring

Ring 拓扑的 `graph` 必须包含：

```json
{
  "inter_switch_topology": "ring",
  "switch_ring_order": ["SW0", "SW1", "SW2", "SW3"],
  "recommended_collective_rank_order": [0, 1, 2, 3]
}
```

`switch_ring_order` 中相邻交换机（包括首尾）必须存在直接 SW-SW 链路。
推荐 rank 顺序必须按交换机 Ring 顺序分组，每组内部按 GPU rank 排序。

构建后必须验证：

1. Ring 顺序的每个相邻交换机对都有直接链路；
2. 推荐 rank 不重复、覆盖所有参与 GPU；
3. rank 顺序中的交换机切换符合物理 Ring 顺序；
4. 按该顺序生成 Ring collective 时，跨交换机边界与物理链路一一对应；
5. 链路带宽、时延只取显式 JSON 配置，不按模块类型猜测默认值。

## MServerSim 实现要求

`src/adapters/mcomm_adapter.py` 的参与 GPU 生成逻辑必须优先读取并校验上述元数据。
元数据缺失或不一致时应报错，不能静默退回数字 rank 顺序。

当前 16 GPU、四交换机 Ring 的推荐顺序为：

```text
0..7 -> 12..15 -> 8..11 -> 回到 0
```

## Full Mesh

Full Mesh 拓扑中每一对交换机必须存在直接链路。rank 顺序可以使用默认顺序，但仍
应保留交换机邻接元数据，供路径分析和后续调度使用。
