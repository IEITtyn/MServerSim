# Supported Compute Hardware

本文件定义 MServerSim 当前可用于计算算子计时的计算卡/system 名称与数据位置。名称必须与 topology 的 `gpu_type`、build 的 `--system` 以及 AIConfigurator 的 system 标识一致。

## AIConfigurator 原生 system

当前仓库 `simulators/aiconfigurator/src/aiconfigurator/systems/data/` 提供以下 system：

```text
a100_pcie  a100_sxm  a30       b60       b200_sxm  b300_sxm
gb200      gb300     h100_pcie h100_sxm h200_sxm  l4
l40s       rtx_pro_6000_server
```

这些名称表示 AIConfigurator 有对应的 system 数据目录；具体模型、推理 backend、量化方式、backend version 和 serving mode 仍必须通过 AIConfigurator support matrix 检查。不能仅凭 system 名称保证任意 workload 可运行。

## AIConfigurator_supplement

补充仿真器按 topology 的 `gpu_type` 选择 `simulators/AIConfigurator_supplement/data/mx-<gpu_type>-data/`。当前目录：

| 目录 | 状态 |
| --- | --- |
| `mx-supernode_gpu-data/` | 完整：GEMM、MoE、MLA/Fallback perf 表 + `device_memory.json` |
| `mx-h200_sxm-data/` | 仅 `device_memory.json`，缺 GEMM/MoE/MLA perf 表 |

目录内参与查表的文件：`gemm_perf.csv`、`moe_perf.csv`、`fallback_*_perf.csv`、`device_memory.json`。查表只读取这些随仓库发布的 perf 表，顺序为「精确查表 → 拟合/工作量缩放估计 → 抛出 `RuntimeError`」。

补充仿真器不是完整硬件 support matrix。**占位耗时（placeholder）已禁用**：不会返回伪造的 1 ms 结果；精确查表未命中时会返回带 `details.estimated=True` / `details.needs_measurement=True` 的拟合估计，只有连估计都无法给出时才抛 `RuntimeError`。只有 `device_memory.json` 的目录只能支撑 Embedding/ElementWise，GEMM/MoE 算子会失败。结果中的 `source_mode` 和 `details.synthetic`/`details.estimated`/`details.needs_measurement` 必须一并检查，拟合估计不能描述为实测。详见 [aiconfigurator-supplement.md](simulators/aiconfigurator-supplement.md)。

## Analytical 硬件定义

`simulators/Analytics/systems/` 当前只提供 `a100_pcie.yaml`。`analytical` 后端需要对应 yaml 给出峰值 FLOP/s，或由请求显式给出 `effective_flops_per_s`。没有对应 system 定义时，不能直接用 `h200_sxm` 等名称跑 analytical。详见 [analytical.md](simulators/analytical.md)。

## 选择规则

1. 使用 AIConfigurator 原生数据时，`--system` 应使用上表中的精确字符串，例如 `h200_sxm`；topology 的 `gpu_type` 应保持一致。注意 MServerSim 的 `aiconfigurator` compute 后端当前经 `AIConfigurator_supplement` 分支计时，运行前先确认对应的 `mx-<gpu_type>-data/` 数据齐全。
2. 使用补充数据时，确认 `mx-<gpu_type>-data/` 目录存在且包含所需 perf 表。
3. 使用 `analytical` 时，确认 `simulators/Analytics/systems/` 有对应 yaml，或显式配置算力参数。
4. 不要把 `supernode_gpu` 当作 AIConfigurator 原生 system，也不要把 `h200_sxm` 的数据推断到 `supernode_gpu`。
5. 如果模型、backend、量化模式或算子不在数据范围内，应补齐数据或明确记录 fallback/缺失数据风险。

## Agent 检查清单

- build 前确认 `--system` 是支持列表中的精确字符串；
- 自定义 topology 的 `gpu_type` 与所选后端的数据目录/system yaml 一致；
- 运行 `sim` 前确认后端数据文件在位（输入 validator 不检查数据可用性）；
- 仿真后检查 `backend_provenance.source_modes`（serving）或节点 `source`（single-workload）；
- 发现 `*_fallback` 或 `needs_measurement=true` 时，在总结中明确标注结果限制。
