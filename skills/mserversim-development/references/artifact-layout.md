# Experiment Artifact Layout

先确定用户选择的 `project_root`，再创建输入或运行仿真。`inputs` 保存输入，`outputs` 保存生成物，
`scripts` 保存重放与汇总命令。同一项目的参数扫描在项目内部增加 case，不能拆成多个同级项目。

## 术语与当前CLI

| 术语 | 含义 | 路径/兼容字段 |
|---|---|---|
| `project_root` / `project_id` | 用户选定的一组实验的父目录 | `sim_projects/<project_id>/` |
| `case_id` | 一套模型、硬件、TP/EP、请求参数等配置 | 项目内部的唯一名称；变更已有输入时使用新版本 |
| execution | 一个case的一次执行 | `outputs/simulation_results/<timestamp>__<case>/` |
| CLI `run_id` | 旧命名，当前代码实际指项目namespace | manifest `run_id`等于`project_id`，不等于case或execution |

用户明确给出目录时使用该目录。延续当前项目或添加同一主题的case时复用父目录。
只有新主题或用户明确要求新项目时才新建顶层目录；不要把某个项目名硬编码成所有任务的默认项目。

## Layout

```text
sim_projects/<project_id>/
  inputs/
    simulation_config.json        # 项目默认配置，已有实验使用时不得原地改写其历史含义
    serving_configs/<series>/<case>/
    workload_configs/<series>/<case>/
    topology_configs/             # 共享拓扑；case专属拓扑可放<series>/<case>/
    user_data/                          # 实测表、trace 等用户数据
    case_configs/<series>/<case>/
      simulation_config.json      # 可选的不可变case配置快照，必须显式指定
      case.json                   # 项目内构建工具写入的来源与产物索引

  outputs/
    workload_dependency_graphs/<series>/<case>/
    simulation_results/
      <timestamp>__<case>/
        data/
          serving_simulation.json  # P/D serving
          serving_simulation.log   # P/D serving
          <workload-stem>_simulation.json # 单 workload
          simulation.log            # 单 workload
          manifest.json
        summary/
          summary.md
          figures/
            <figure>.png
    summary/<series>/
      summary.csv
      comparison.md
      figures/
        <figure>.png

  scripts/<series>/
    run_smoke.sh
    run_sim.sh
    summarize.sh
```

`series`是同一项目内的一批相关case，可以省略；已有简单案例的扁平JSON布局继续有效，不为统一外观搬动无关文件。
每次execution的`summary/`解释单次运行，`outputs/summary/<series>/`允许汇总项目内多个case和execution。
用户要求跨项目对比时，可读取其明确指定的源项目，并在选定项目的summary中记录来源；不再笼统禁止跨`run_id`汇总。
不要在顶层新增只有scripts/报告而没有实验输入的“套件项目”。

## inputs

`project_root/inputs/`是该项目的仿真输入根目录。模型或阶段并行度改变时重新生成workload，
在同一project下使用新的case_id；已有输入文件不覆盖，共享目录可新增case子目录。
配置关系见[configuration-contracts.md](configuration-contracts.md)。

## 向已有项目构建case

当前`./MServerSim build --run-id`只支持分配一个新的顶层项目；已有目录会被追加`-2`等后缀，
`--run-id project/case`中的`/`会被替换，不能产生嵌套目录。不要把这个限制解释成每个扫描点都必须另建项目。

已有项目使用下面的工具，它调用当前workload exporter，构建参数、算法与普通build共用实现：

```bash
./MServerSim skills/mserversim-development/scripts/build_project_case.py \
  --project-root sim_projects/<project_id> \
  --series tp_ep_scan --case-id <new_case_id> \
  --model-path Qwen/Qwen3-32B --system h200_sxm --tp-size 2
```

工具要求已有项目及有效simulation config；默认读取项目默认配置，也可用`--simulation-config`指定本项目内的配置。
它冻结一份case配置快照，创建workload、依赖图和`case.json`；有`--system`时还生成最小topology/serving样例。
不提供`--system`时只构建图，可搭配项目已有拓扑；运行前仍需建立/核对serving配置、实际请求长度与pool容量。
重复case_id会拒绝写入，失败case保留诊断日志，修正后使用新版本case_id。
新主题的首次构建仍可使用`./MServerSim build --run-id <new_project_id>`。

## outputs

`project_root/outputs/`只保存生成物，不作为后续sim输入。不要在outputs中保存被sim使用的配置副本。

| 路径 | 创建时机 | 作用 |
| --- | --- | --- |
| `workload_dependency_graphs/` | `build` | context 与 generation 的依赖图 PNG，用于检查生成的算子依赖。 |
| `simulation_results/<timestamp>__<case>/` | 每次 `sim` | 单次运行的不可变结果目录；时间戳避免覆盖同一 case 的历史运行。 |
| `<case>/data/<workload-stem>_simulation.json` | 单 workload `sim` | 单个 workload 图回放结果、算子时间线和关键路径指标。 |
| `<case>/data/simulation.log` | 单 workload `sim` | 单 workload 回放的标准输出和错误日志。 |
| `<case>/data/` | `sim` | 给智能体、脚本和排障使用的可复现记录。 |
| `<case>/data/serving_simulation.json` | `sim` | 主结果：配置快照、TTFT、TPOT、输出 token 吞吐、in-flight 峰值、请求和 Prefill batch 时间线，以及 `backend_provenance`（配置后端和实际收集到的 `source_modes`）。 |
| `<case>/data/serving_simulation.log` | `sim` | 详细执行日志；失败、异常时延或 source mode 异常时用于排查。 |
| `<case>/data/manifest.json` | `sim` | 复现元数据：`schema_version`、`mode`、run ID、生成时间、实际输入路径、`--simulation-config` 路径和完整命令。两种模式使用同一公共字段；serving 额外记录四个输入，single-workload 额外记录 workload 与 topology。 |
| `<case>/summary/` | 分析/绘图步骤 | 给人阅读的单 case 总结，不作为 `sim` 输入。 |
| `<case>/summary/summary.md` | 分析步骤 | 本 case 的实验目的、关键指标、瓶颈判断、假设和局限。 |
| `<case>/summary/figures/<figure>.png` | 绘图步骤 | 本 case 的时间线、请求分布或关键指标图。 |
| `outputs/summary/<series>/summary.csv` | 汇总脚本 | 项目内多个case或execution的关键指标，包含实际输入与simulation config路径。 |
| `outputs/summary/<series>/comparison.md` | 汇总脚本或人工 | 对比对象、控制变量、结论、假设和已知局限。 |
| `outputs/summary/<series>/figures/<figure>.png` | 绘图步骤 | 基于汇总数据生成的图。 |

`operator_lookup_report.csv` 不属于约定输出。算子计时来源应通过 `data/serving_simulation.json` 的结果说明或 `data/serving_simulation.log` 排查，而不是作为常规交付物。

当前 launcher 会将 serving 与单 workload 的结果、日志和 manifest 写入 case 下的 `data/`。serving manifest 记录四个实际输入路径，单 workload manifest 记录 workload、topology 和 `--simulation-config`；两者都会记录 `run_id`。单次运行会同时创建空的 `summary/` 目录，供后续人工或脚本写入总结和 figures。

## scripts

`project_root/scripts/<series>/`保存可重放的实验操作，不保存结果数据。
当前launcher的build不创建scripts，也不写build_manifest.json/rebuild.sh；不要引用旧版本不存在的产物。
按实际需要建立下列入口，Python脚本也可以，不要求照搬扩展名。

| 文件 | 作用 |
| --- | --- |
| `run_smoke.sh` | 先运行 validator，再运行小规模 serving case。 |
| `run_sim.sh` | 运行正式 serving case；显式引用同一 run 的四个输入和 `--simulation-config`，将结果写入同一 run 的 `outputs`。 |
| `summarize.sh` | 汇总本 run 的结果到 `summary.csv`，生成 comparison 文档和 figures。 |

`run_smoke.sh`、`run_sim.sh`、`summarize.sh` 是目标约定，在对应实验需要时手工创建。

## 归属检查与迁移

多case任务开始时先记录顶层目录基线，完成时用同一基线检查，不在发现散建后重新生成基线来豁免：

```bash
./MServerSim skills/mserversim-development/scripts/check_run_grouping.py \
  --project-root sim_projects/<project_id> \
  --baseline .tmp/<session>/project-layout.json --write-baseline
# 完成后；--index可多次指定项目内任务/结果索引
./MServerSim skills/mserversim-development/scripts/check_run_grouping.py \
  --project-root sim_projects/<project_id> \
  --baseline .tmp/<session>/project-layout.json \
  --index sim_projects/<project_id>/inputs/case_configs/<series>/tasks.json
```

脚本只报告新同级目录和索引中的越界/缺失路径，不移动或删除文件。并发任务产生的无关目录先确认来源，
不能为通过检查改动他人的项目。已知旧目录由开始前的基线保留，不用项目名前缀猜测归属。

用户要求归档已有散建实验时，先校验归档和路径映射；更新输入引用、脚本、索引、报告链接和manifest。
manifest保存原始来源，不把迁移后的路径冒充实际历史调用；重跑validator并比较指标/请求记录后再清理旧副本。
这属于路径迁移，不修改既有计算/通信口径，也不自动重跑整批仿真。
