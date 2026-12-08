# Simulator Overview

MServerSim 将 workload graph 的每个算子交给 compute 或 communication adapter，得到算子耗时，再由 graph scheduler 或 serving scheduler 组合成时间线和指标。

| Backend | 主要功能 | 核心方法 | 典型用途 |
| --- | --- | --- | --- |
| [AIConfigurator](simulators/aiconfigurator.md) | 计算算子性能 | 查询模型/硬件性能数据库 | 常规 compute serving |
| [AIConfigurator_supplement](simulators/aiconfigurator-supplement.md) | 补充计算算子计时 | 按 `gpu_type` 查 `mx-<gpu_type>-data/` 的 CSV/parquet | 有对应硬件补充性能表及来源记录时 |
| [MComm](simulators/mcomm.md) | 通信算子和 collective | 拓扑上的 traffic plan 仿真 | AllReduce、P2P、MoE 通信 |
| [Analytical](simulators/analytical.md) | 快速估算 | 公式、校准和 fallback 树 | sweep、趋势和缺数据环境 |
| [Gem5](simulators/gem5.md) | 低层硬件计时 | kernel + Gem5 cycle simulation | 有限的详细硬件研究 |

## 选择决策

- 普通 serving：compute 选 AIConfigurator，communication 选 MComm。
- 需要快速扫描或没有性能数据库：选 Analytical，并确认 `simulators/Analytics/systems/` 有对应 system 定义。
- topology 的 `gpu_type` 有 `simulators/AIConfigurator_supplement/data/mx-<gpu_type>-data/` 补充数据时，compute 走 AIConfigurator_supplement，communication 仍通常使用 MComm。
- 需要周期级硬件细节：compute 可选 Gem5；先确认运行时和算子支持。

运行前确认所选后端的数据文件在位；输入 validator 只校验路径与配置，不校验后端数据可用性。配置后端名称表示选择意图，不代表实际来源。运行后必须检查 serving 的 `backend_provenance.source_modes` 或 single-workload 节点的 `source`。
