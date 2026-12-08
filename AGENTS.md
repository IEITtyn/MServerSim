# MServerSim Agent Guidance

- 使用现有仿真器进行 build、配置、运行或分析前，必须完整阅读 `skills/mserversim-development/SKILL.md`。
- 新增或修改仿真器、adapter、后端分发或后端测试前，必须完整阅读 `skills/mserversim-adapter-development/SKILL.md` 及其 `references/adapter-contract.md`。
- 任何 serving 仿真必须先运行 validator，再运行 `sim`。
- 不得覆盖已有 `sim_projects/<run-id>/inputs`、`sim_projects/<run-id>/outputs`、`sim_projects/<run-id>/scripts` 实验目录。
- 修改配置后，必须在结果中记录实际输入路径和 `--simulation-config`。
- 用户指定的实验目录是本任务的 `project_root`；同一项目的参数扫描使用不同 `case_id`，不得自行散建同级项目目录。目录术语及当前 CLI 的兼容行为见 `skills/mserversim-development/references/artifact-layout.md`。
