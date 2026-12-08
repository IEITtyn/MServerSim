# MServerSim Agent-Facing Directory

这是 MServerSim 面向 agent 的文档目录。根规则由仓库的 `AGENTS.md` 定义；执行规则由
上级 `SKILL.md` 定义；本页负责导航，不重复定义规则。

```text
skills/mserversim-development/
├── SKILL.md                         # skill 入口和强制工作流
├── agent-facing/README.md           # 本目录
├── agent-index.md                   # 兼容入口，指向本页
├── agents/openai.yaml               # skill 元数据
├── scripts/
│   ├── build_project_case.py        # 在已有project内构建新case，避免CLI另建同级目录
│   ├── check_run_grouping.py        # 顶层目录基线和输入/结果归属检查
│   └── install_repo_router.py       # 可选：安装读取当前仓库规则的全局入口
├── references/                      # agent 执行所需的详细知识和规范
│   ├── agent-runbook.md              # 无上下文 agent 的最短执行流程
│   ├── simulator-overview.md         # 后端选择和统一架构
│   ├── simulators/                   # 各内置仿真器的独立说明
│   │   ├── aiconfigurator.md         # 原生性能数据库查询
│   │   ├── aiconfigurator-supplement.md # 补充查表、拟合和 fallback
│   │   ├── mcomm.md                  # 拓扑通信和 collective 仿真
│   │   ├── analytical.md             # 公式、校准和分析估算
│   │   └── gem5.md                   # Gem5 kernel/cycle 仿真
│   ├── supported-hardware.md         # 计算卡和 system 支持范围
│   ├── configuration-contracts.md    # JSON 输入规范
│   ├── topology-construction-guidelines.md # nccl/Ring/Full Mesh 拓扑约束
│   ├── verification.md               # 验证和结果检查
│   └── artifact-layout.md            # inputs/outputs/scripts 产物规范
└── src/validation/                   # 运行时输入校验（被 MServerSim 自动调用）
    └── validate_simulation_inputs.py # serving/single-workload validator
```

## 推荐阅读路径

### 普通仿真

`agent-runbook.md` -> `simulator-overview.md` -> 对应 `simulators/*.md` ->
`supported-hardware.md` -> `configuration-contracts.md` -> `verification.md` ->
`artifact-layout.md`

### 新增或修改仿真器

转到 `skills/mserversim-adapter-development/`，依次阅读其 `SKILL.md`、
`references/adapter-contract.md`、目标 adapter 和对应测试。

## 按问题查找

| 问题 | 文档 |
| --- | --- |
| 如何开始运行 | `references/agent-runbook.md` |
| 选择哪个仿真器 | `references/simulator-overview.md` |
| 某个仿真器如何工作 | `references/simulators/<backend>.md` |
| 哪些计算卡可用 | `references/supported-hardware.md` |
| JSON 怎么写 | `references/configuration-contracts.md` |
| 结果放在哪里 | `references/artifact-layout.md` |
| 向已有项目追加TP/EP扫描点 | `scripts/build_project_case.py`，参数见`--help` |
| 检查是否散建同级项目 | `scripts/check_run_grouping.py`，操作见`references/artifact-layout.md` |
| 如何判断结果有效 | `references/verification.md` |
| 输入是否合法 | `src/validation/validate_simulation_inputs.py` |
