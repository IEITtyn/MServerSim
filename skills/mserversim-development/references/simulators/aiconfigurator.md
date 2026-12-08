# AIConfigurator

## 功能

为模型 workload 的 compute 算子提供基于性能数据库的延迟估计，并支持模型、硬件 system、推理 backend、量化和并行配置。

## 输入

- workload JSON 或 live model 参数；
- `model_path`、`system`、backend 和可选 backend version；
- 算子 class、shape、dtype、batch、phase 和并行度；
- 可选 topology，用于 serving 的 rank/系统解析。

## 仿真原理

adapter 将算子参数转换为 AIConfigurator request，构造或复用 session/model，然后查询对应 PerfDatabase。结果是数据库或运行时 backend 返回的算子 `duration_ms`，不是逐指令执行。

## 应用方法

在 `simulation_config.json` 中设置 `compute_simulator: "aiconfigurator"`，并使用 supported system。模型或并行度变化时重新 `build` 生成 workload；不要手工修改算子图。

## 输出与可信度

结果节点包含 `simulator_name` 和 `source`；adapter 细节使用 `details.source_mode`。数据库命中通常可解释为 database-backed estimate，但仍需检查 model/system/backend/量化组合是否在 support matrix 中。

## 限制与失败

缺少模型、system、版本或算子数据时可能转入 supplement/fallback，或直接报错。发现 `*_fallback`、`synthetic` 或 `needs_measurement` 时不得称为硬件实测。
