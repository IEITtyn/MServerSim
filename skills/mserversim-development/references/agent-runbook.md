# MServerSim Agent Runbook

这是一份面向没有仓库上下文的 agent 的最短执行流程。详细字段和边界见
[configuration-contracts.md](configuration-contracts.md)，产物见
[artifact-layout.md](artifact-layout.md)。选择计算卡或 system 前先阅读
[supported-hardware.md](supported-hardware.md)。
选择后端原理和应用方法时，先读 [simulator-overview.md](simulator-overview.md)，再读对应的
`simulators/*.md`。

## 1. 识别任务

- 先确定`project_root`：用户指定目录优先，否则延续会话中已选项目或已有同主题项目。
- 要改变模型或任一阶段并行度：先重建workload，在项目内使用新case_id，不为每个扫描点另建顶层项目。
- 只回放一个 workload 图：使用 single-workload 模式。
- 要模拟请求到达、Prefill/Decode pool 或 P/D：使用 serving 模式。
- 修改配置前先确定实验变量，保留已有输入文件和execution结果。目录术语与归属检查见[artifact-layout.md](artifact-layout.md)。

## 2. Build

新主题的首次构建使用CLI；这里的`--run-id`实际选择顶层project_id：

```bash
./MServerSim build \
  --model-path Qwen/Qwen3-32B \
  --system h200_sxm \
  --tp-size 2 \
  --run-id <new_project_id>
```

已有项目内添加case：

```bash
./MServerSim skills/mserversim-development/scripts/build_project_case.py \
  --project-root sim_projects/<project_id> --series tp_ep_scan --case-id <new_case_id> \
  --model-path Qwen/Qwen3-32B --system h200_sxm --tp-size 2
```

不要用`build --run-id <existing_project>`追加case，它会创建`<existing_project>-2`；
`--run-id project/case`也不会嵌套。项目内工具调用同一个exporter，并将配置快照和产物索引写入
`inputs/case_configs/<series>/<case>/`。普通CLI不生成build_manifest.json/rebuild.sh；项目内工具的索引叫case.json。
运行前核对最终serving、workload、topology和simulation config，均应位于同一project inputs内。
实际生效路径以每次sim结果的manifest为准。

## 3. Serving 仿真

```bash
./MServerSim sim \
  --serving-config sim_projects/<run-id>/inputs/serving_configs/<case>.json \
  --context-reference-json sim_projects/<run-id>/inputs/workload_configs/<model>_context_ops.json \
  --generation-reference-json sim_projects/<run-id>/inputs/workload_configs/<model>_generation_ops.json \
  --topology-config sim_projects/<run-id>/inputs/topology_configs/<topology>.json \
  --simulation-config sim_projects/<run-id>/inputs/simulation_config.json
```

先用相同五个输入执行`./MServerSim -m src.validation.validate_simulation_inputs ...`，通过后再sim；
sim还会自动再次校验。示例中的run-id指project_id，可把输入路径替换为项目内case路径及显式配置快照。

## 4. Single-workload 仿真

```bash
./MServerSim sim \
  --workload-json sim_projects/<run-id>/inputs/workload_configs/<workload>.json \
  --topology-config sim_projects/<run-id>/inputs/topology_configs/<topology>.json \
  --simulation-config sim_projects/<run-id>/inputs/simulation_config.json
```

该模式自动运行 single-workload validator，不使用 serving 配置或 serving-only 参数。

## 5. Validator 失败处理

按错误信息创建或修正同一项目inputs中的新case版本，再重新运行validator。常见原因：

- 文件不存在或 JSON 不是对象；
- 单次仿真输入来自不同项目namespace；
- topology 缺少 compute device 或 GPU rank 不匹配；
- 并行度、pool 容量、arrival 或 simulation backend 不合法。

## 6. 检查结果

- serving：检查 `data/serving_simulation.json`、`serving_simulation.log` 和 `manifest.json`；
- single-workload：检查 `data/<workload-stem>_simulation.json`、`simulation.log` 和 `manifest.json`；
- 确认 manifest 的 `run_id`、实际输入路径、`simulation_config`、`mode` 和 `schema_version` 正确；
- 确认结果位于 `sim_projects/<run-id>/outputs/simulation_results/<timestamp>__<case>/data/`。
- series汇总放入项目`outputs/summary/<series>/`，允许合并项目内多个case和execution。
- 对多case任务，使用开始前的目录基线运行`check_run_grouping.py`，检查是否出现新同级项目或越界引用。

## 7. Provenance 解释

- single-workload 节点记录中的 `source` 是实际算子来源；
- serving 结果中的 `backend_provenance.source_modes` 是本次运行收集到的来源模式；
- `analytical_*`、`*_fallback` 和 cache 来源不能描述为硬件实测；
- 配置中的 backend 名称只表示选择意图，不等于实际测量来源。

## 8. 恢复规则

仿真失败时先查看对应 `simulation.log`，再根据错误修改输入或环境。修复后必须重新通过
validator 并生成新的 case 目录；不要覆盖已有结果，也不要把 `outputs/` 中的结果当作输入。
