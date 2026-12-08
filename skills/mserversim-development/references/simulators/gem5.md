# Gem5

## 功能

对受支持的 compute kernel 进行较详细的周期级硬件仿真，当前 adapter 重点支持 GEMM 等有限算子。

## 输入

- 算子 shape、dtype、batch 和硬件 system 参数；
- Gem5 kernel、平台配置脚本和 Docker runtime；
- 可选已有结果缓存。

## 仿真原理

adapter 将上层算子参数映射为 kernel CLI，构造 Docker/Gem5 命令并执行；仿真结束后解析 `stats.txt` 的 `simSeconds` 等统计量换算为 `duration_ms`。缓存命中时不会重复执行 kernel。

## 应用方法

在 compute backend 中选择 `Gem5` 前确认 Gem5 平台、kernel、Docker 和硬件配置可用。只运行 bounded case；为长时间 sweep 优先考虑 Analytical 或数据库后端。

## 输出与可信度

检查算子结果的 `source_mode`：`gem5_simulation` 表示本次运行，`gem5_run_cache` 表示命中运行缓存，`gem5_reference` 表示按参数命中本地参考表。参考表命中时 `reference_env_confirmed=False`。

## 限制与失败

启动慢、环境依赖强、支持的 kernel 和场景有限。Docker、kernel binary、硬件配置或 `stats.txt` 缺失时应报告明确错误，不要把缓存或 fallback 描述成新的 Gem5 实测。
