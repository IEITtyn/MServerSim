# MComm

## 功能

模拟通信算子、collective、P2P、KV transfer 和 MoE 流量在给定硬件拓扑上的完成时间。

## 输入

- node-link topology（设备、交换节点、链路带宽和延迟）；
- collective 类型、参与 rank、payload、TP/PP/EP 参数；
- serving pool GPU IDs 和必要的注入/分组信息。

## 仿真原理

adapter 将逻辑通信算子展开成 traffic plan，选择 Ring、Tree、in-network reduction 等算法，向 MCommSimulator 注入通信流，并根据链路带宽、传播延迟、竞争和完成事件计算总耗时。

## 应用方法

将 `communication_simulator` 设置为 `MComm`。自定义 topology 必须使用正确的 compute-device rank、link source/target、带宽和延迟；特殊 collective 先阅读 topology construction guidelines。

## 输出与可信度

检查 `source_mode: "mcomm_simulation"`、选择的 algorithm、traffic plan、payload 和 topology metadata。结果是拓扑模型下的通信估计，不等价于真实网络测量。

## 限制与失败

拓扑、rank 映射或 collective 语义不完整会导致错误或不可信结果。MComm 不负责 compute 算子计时，也不能替代端到端真实系统 benchmark。

## 折叠通信的重复次数

MComm adapter把算子的scale_factor作为完整collective的重复次数，先用单层payload计算
一次物理通信和校正，再按重复次数累计可变传输部分；按用户指定口径，固定protocol项在一个折叠节点中只计一次。
公式为 `repeats * (single_ms - protocol_ms) + min(repeats, 1) * protocol_ms`；零次数为零，不足一次的PP分摊保持比例。
PP的mcomm_payload_scale作用于折叠次数，保留单条消息宽度。
输出repeat_count、single_collective_duration_ms、payload_bits_per_collective和total_payload_bits。

普通MoEDispatch的EP AllToAll payload遵循完整发送缓冲区约定：每rank的
`local_tokens * hidden * topk * bytes_per_element`包含本地目标分片。
traffic plan按EP等分并仅省略self一次，因此实际远端流量为缓冲区的`(EP-1)/EP`。
不要在payload中先扣本地比例。自动结果缓存通过源码指纹使旧模型结果失效。
protocol=0.160144 ms、alpha=1.368468由用户确认已验证，本次保留数值，只调整折叠重复时固定项的累计方式。

## 自动结果缓存

正式MComm adapter默认启用自动结果缓存，不需要额外workload配置或实验启动脚本。旧显式时延查表、公式缓存及生成脚本已删除。缓存边界位于独立single-collective仿真之前；命中后直接返回原始完整结果，再按本次repeat_count乘耗时，固定protocol项按当前折叠节点仅计一次。

- 默认目录为本次执行输出下的 `data/cache/mcomm/results/`。路由表保存在同级的 `data/cache/mcomm/collective_route_cache.json`。Git 忽略运行缓存。
- 可用`MSERVER_SIM_MCOMM_RESULT_CACHE=/绝对目录`更换位置；设为`off`可强制重新计算，不读写自动缓存。
- key覆盖算子类别、所有非缓存参数、消息量、默认拓扑参数、自定义拓扑的完整规范化内容、完整有序traffic plan（参与GPU、rank分组、注入时间、依赖、通信算法）、collective选择、是否跳过修正及protocol/alpha。还包含MComm、adapter、拓扑辅助代码的源码指纹和运行库版本，模型修改自动失效。节点及链路列表顺序保留，避免改变rank含义后误命中。
- 只忽略显示名称、路由缓存命中状态等非计时诊断字段及外层重复次数；不同全局batch只有在实际每卡消息量、完整通信计划及其他参数完全一致时才复用。拓扑文件路径/JSON排版变化不改变语义，文件内容变化则重新计算。
- 第一层为有大小限制的进程内LRU，第二层为持久化JSON。每key跨进程文件锁避免同时重复计算，临时文件原子替换避免半写入；损坏、版本不匹配、校验失败的文件视为miss。计算失败不缓存，缓存不可写不改变有效仿真结果。
- 命中时`source_mode=mcomm_result_cache`，`cached_source_mode=mcomm_simulation`，`details.result_cache`记录key、存放路径、模型指纹、memory/disk层及hit。miss仍为`mcomm_simulation`并记录是否写入成功。完整原始tasks和校正明细保留。
- 只存储实际MComm仿真结果，不接受旧公式/拟合时延表输入。

这是MServerSim的MComm后端请求级缓存，不对可变的`MCommSimulator`实例中间事件状态做复用。缓存机制的独立测试包含真实小规模通信、线程/多进程竞争、持久化命中、参数失效及结果一致性。
