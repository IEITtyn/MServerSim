# MServerSim Agent Index

正式目录页见 [agent-facing/README.md](agent-facing/README.md)。本文件保留为兼容入口。

这是面向 agent 的文件导航。先判断任务类型，再按阅读顺序加载所需文件。

## 使用现有仿真器

阅读顺序：

1. [agent-runbook.md](references/agent-runbook.md)：最短端到端执行流程。
2. [simulator-overview.md](references/simulator-overview.md)：选择后端和了解总体架构。
3. 对应后端原理：
   - [aiconfigurator.md](references/simulators/aiconfigurator.md)
   - [aiconfigurator-supplement.md](references/simulators/aiconfigurator-supplement.md)
   - [mcomm.md](references/simulators/mcomm.md)
   - [analytical.md](references/simulators/analytical.md)
   - [gem5.md](references/simulators/gem5.md)
4. [supported-hardware.md](references/supported-hardware.md)：计算卡和 system 支持范围。
5. [configuration-contracts.md](references/configuration-contracts.md)：JSON 字段和输入关系。
6. [verification.md](references/verification.md)：验证、指标和 provenance 检查。
7. [artifact-layout.md](references/artifact-layout.md)：输入、输出和脚本目录。

自动校验脚本：

```text
src.validation.validate_simulation_inputs
```

## 新增或修改仿真器

使用 `mserversim-adapter-development` skill，阅读顺序：

1. `skills/mserversim-adapter-development/SKILL.md`
2. `skills/mserversim-adapter-development/references/adapter-contract.md`
3. 对应 `src/adapters/<backend>_adapter.py`
4. 对应测试文件

## 按问题查找

| 问题 | 文件 |
| --- | --- |
| 不知道下一步怎么运行 | `agent-runbook.md` |
| 不知道选择哪个后端 | `simulator-overview.md` |
| 不知道某后端怎么算 | `references/simulators/*.md` |
| 不知道计算卡是否支持 | `supported-hardware.md` |
| 不知道 JSON 怎么写 | `configuration-contracts.md` |
| 不知道结果放哪里 | `artifact-layout.md` |
| 不知道如何验证结果 | `verification.md` |
| 不知道如何接入新后端 | `mserversim-adapter-development` skill |
