# MServerSim

MServerSim 用于评估大语言模型的 Prefill/Decode（P/D）推理部署。

## Install

### 操作系统

| 系统 | 支持情况 | 前提 |
|---|---|---|
| macOS（Apple Silicon / Intel） | 支持 | Apple Silicon 需原生 arm64 Python |
| Linux（x86_64 / arm64） | 支持 | 需 `python3.1x` 命令名；Debian/Ubuntu 另装对应版本的 `python3.1x-venv` |
| Windows | 仅 WSL 2 | 原生 CMD / PowerShell / Git Bash 不支持 |

`./MServerSim` 启动器与 `.sh` 案例脚本是 bash 脚本，`.py` 案例脚本由启动器用 venv 解释器执行；整条运行链需要 POSIX 环境。Windows 用户请在 **WSL 2 内** clone 并按 Linux 流程操作，仓库放在 Linux 文件系统（`~/`）下而非 `/mnt/c`；若已在 Windows 侧 clone，用 WSL 内的 Git 重新 clone，避免脚本被转成 CRLF。

需要 **64 位** Python 3.11–3.12（推荐 3.12；3.13 暂不支持，`numpy 1.26.x` 没有对应预编译 wheel）。Apple Silicon 上必须是原生 arm64 解释器。首次构建还需能访问 PyPI；除此之外不要求系统预装任何 Python 包。

从构建到运行只需要一个命令 `./MServerSim`：

```bash
./MServerSim setup                      # 一次性构建完整环境（myenv/）并验证
./MServerSim setup --fresh              # 完全新建，不复用任何已装依赖
./MServerSim setup --print-python       # 只打印会选用哪个解释器，便于排障
```

`./MServerSim setup` 会扫描 PATH 中所有 `python3.12` / `3.11` 命中并逐个校验（版本、位数、架构），在 macOS 上还会补查 `/opt/homebrew/bin` 与 `/usr/local/bin`，因此 Intel 版 Anaconda 排在前面也不会误选 x86_64。若已有 `myenv` 来源不一致或校验不过，会自动移成 `myenv.backup-<时间戳>` 再重建；旧环境只移动、不删除，备份目录已被 `.gitignore` 忽略。想手动固定解释器：

```bash
MSERVERSIM_PYTHON=/opt/homebrew/bin/python3.12 ./MServerSim setup
```

正式 setup 使用精确版本与 PyPI SHA-256 校验安装运行和构建依赖。最新 macOS 的验收组合为 Python 3.12、SciPy 1.16.3。最低支持版本为 Python 3.11，Pillow/Tornado 使用修复版本，详见 [依赖复核](docs/RELEASE.md#依赖范围与-sbom)。

本次发行支持范围为经上述正式 setup 安装并验收的默认 CLI。随源码保留的上游 aiconfigurator `webapp`、`service`、`dev` extras 不在本次支持范围，须单独升级、锁定和验收后启用；已知依赖问题及扫描范围见 [SBOM](docs/RELEASE.md#依赖范围与-sbom)。

唯一无法由脚本凭空变出的是一个合格的 Python 解释器：全新机器需先装好它（macOS 用 `brew install python@3.12`；Linux 按发行版安装 Python 3.11–3.12 及对应 venv 模块）。`./MServerSim setup` 等价于 `bash setup.sh`。

### 使用 `./MServerSim` 启动器

`./MServerSim` 是唯一的运行入口：它把仓库内的 venv 锁定为唯一解释器，参数原样转发。查找顺序为 `MSERVERSIM_PYTHON`（显式覆盖）→ 仓库根下的 `myenv` / `.venv` / `venv` / `env`；**不会回退到系统 `python3`**（宿主通常没装 pandas / scipy）。

执行前它会把 venv 的 `bin` 放到 PATH 最前、导出 `VIRTUAL_ENV` / `MSERVERSIM_PYTHON`，把 `PYTHONPATH` 覆盖为项目自己的两棵源码树并清掉 `PYTHONHOME`（`setup` 分支还会额外清掉 conda 遗留变量）。因此案例脚本、并行任务、脚本内部的裸 `python3` / `pip` 全都落在这个 venv 里，嵌套调用不会漂移，运行期与系统 Python、PATH 顺序完全解耦。

| 调用形式 | 实际执行 |
|---|---|
| `./MServerSim setup [--fresh\|--print-python]` | `bash setup.sh`（唯一不需要已有 venv 的子命令） |
| `./MServerSim build ...` | `<python> src/cli.py build ...` |
| `./MServerSim sim ...` | `<python> src/cli.py sim ...` |
| `./MServerSim -m <module> ...` | `<python> -m <module> ...` |
| `./MServerSim path/to/script.py ...` | `<python> path/to/script.py ...` |
| `./MServerSim path/to/case.sh ...` | `bash path/to/case.sh` |
| `./MServerSim exec <命令> [参数...]` | 在该 venv 环境里执行任意外部命令 |
| `./MServerSim shell` | 进入已激活该 venv 的交互式子 shell，`exit` 返回 |

无需 `source myenv/bin/activate`，也无需每次设置环境变量。需要裸跑时用 `./MServerSim exec python3 ...`。

### 排障

- **`./MServerSim setup` 报「未找到合格的 Python」**：多是 PATH 遮蔽。`which -a python3.12 python3.11` 列出全部命中，用 `file -L <path>` 看架构；也可用 `./MServerSim setup --print-python` 确认最终选择。
- **机器上没有合格的 Python**：先装 64 位 Python 3.11–3.12；离线环境需预置 wheel 或内网 PyPI 镜像。
- **已有旧的 / 混合架构的 `myenv`**：`./MServerSim setup` 自动备份重建，或 `./MServerSim setup --fresh` 无条件全新。
- **直接敲 `python3 xxx.py` 报 `No module named 'pandas'`**：绕过了 `./MServerSim`，统一走 `./MServerSim` 或 `./MServerSim exec`。
- **scipy 导入报 Mach-O 零填充段错误（`__DATA/__thread_bss`）**：编译扩展与解释器架构不匹配，用 `./MServerSim setup --fresh` 重建原生 arm64 环境。
- **仿真报 `RuntimeError: no lookup or fitted result available` 或 `[Core][Fallback]`**：这是下游表象，往上翻日志找 `[Core][Fallback] reason`，先修导入 / 环境问题，不要去补 supplement 数据。
- **确需临时沿用不合格的旧环境**：`MSERVERSIM_SKIP_PYTHON_CHECK=1 ./MServerSim ...`（仅供本地排查）。

## 执行案例

仓库自带四个案例，输入统一位于 `sim_projects/<run-id>/inputs/`：

1. **Quickstart** — 最小可跑通的输入，覆盖 serving 与单 workload 两种回放
2. **NCCL 集合通信扫描** — 多拓扑下的集合通信耗时扫描
3. **超节点批量 Serving 仿真** — 64 卡超节点上的批量 P/D serving 回放
4. **Gem5细粒度联合仿真** — Mserversim与Gem5仿真器联合后的批量 P/D serving 回放

每个 run 的 `inputs/` 由四类配置组成：`simulation_config.json`、`serving_configs/`、`workload_configs/`、`topology_configs/`。各文件的具体字段见对应配置与 `skills/` 下的参考文档；后端选择与 `isl` / `osl` 说明见下方「配置与后端」。

### 1. Quickstart

验证 P/D serving 回放与单 workload 回放，两者共用一份 `simulation_config.json`。

```bash
./MServerSim sim_projects/quickstart/scripts/validate_serving_inputs.sh
./MServerSim sim_projects/quickstart/scripts/run_serving_sim.sh
./MServerSim sim_projects/quickstart/scripts/run_single_workload_context.sh
./MServerSim sim_projects/quickstart/scripts/run_single_workload_generation.sh
```

四行依次是：只校验 serving 输入、P/D serving 回放、单 workload context 回放、单 workload generation 回放。结果写入 `sim_projects/quickstart/outputs/simulation_results/<timestamp>__<case>/`，附 `manifest.json` 记录实际输入。

### 2. NCCL 集合通信扫描

对多种 PCIe 6.0 x16 拓扑 × payload × collective 组合各跑一次单 workload 回放，汇总各拓扑的耗时曲线。

```bash
./MServerSim sim_projects/nccl/scripts/run_nccl_collective_simulations.py
```

每个扫描点在 `inputs/workload_configs/` 内临时生成负载，运行后自动清理。仿真显式读取 `sim_projects/nccl/inputs/simulation_config.json`。负载快照、汇总 CSV、逐点结果与图表写入 `sim_projects/nccl/outputs/collective_simulations/runs/<timestamp>-<pid>/`。三个公开案例的运行结果均在本地生成。每次仿真的 MComm 路由缓存和通信结果缓存保存在该次输出的 `data/cache/mcomm/` 下。可用 `--output-dir` 指定位置，但只有 `sim_projects/nccl/outputs/` 下的路径会被忽略。

### 3. 超节点批量 Serving 仿真

在64卡超节点上批量回放8个DeepSeek-V3 P/D场景，默认4并行写入同一批次，跑完自动汇总对比表。计算使用 `AIConfigurator_supplement` 表、拟合与访存公式；通信使用MComm及其自动结果缓存。相同完整通信请求直接复用实际仿真结果，旧公式时延表及生成脚本已删除。输入已固化，不需要重新build。

**Inputs 目录结构**（`sim_projects/supernode/inputs/`）：

```text
sim_projects/supernode/inputs/
├── simulation_config.json     # 全局仿真配置：compute / communication 后端、generation_stride
├── serving_configs/           # 各场景的 serving 部署 + 请求画像
├── workload_configs/          # DeepSeek-V3 的 context / generation 算子模板
├── topology_configs/          # 64 卡超节点拓扑
└── user_data/                 # 分场景配置与构建记录
```

```bash
MSERVER_SIM_PARALLELISM=4 ./MServerSim sim_projects/supernode/scripts/run_generated_serving_configs_supernode_dsv3.sh
```

结果写入 `sim_projects/supernode/outputs/simulation_results/<timestamp>__deepseek_v3_supernode_dsv3/`：各场景目录、并行日志、顶层 summary CSV / JSON 与 `operator_lookup_tables/`。

案例 3 使用透传拓扑 `inputs/topology_configs/example_supernode_64gpu.json`。每个 Retimer 两侧的串行链路合并为一条 512 Gb/s、2000 ns 的直连。

案例 3 使用 `inputs/workload_configs/` 下的 D32、D48 负载图，每种布局各有 Prefill 和 Decode 两份。精度、输入路径和复建命令见[案例 3 说明](sim_projects/supernode/scripts/README.md)。

### 4. Gem5细粒度联合仿真

在 上述64 卡超节点上仿真场景中，后端算子性能查找时，GEMM算子直接通过Gem5仿真器进行实时的硬件结构仿真和运行，每次仿真的结果根据算子输入参数字段进行缓存便于后续使用。
Gem5仿真器运行依赖docker镜像“ghcr.io/gem5/gcn-gpu:v24-0”,请先docker pull下载镜像。
**Inputs 目录结构**（`sim_projects/supernode_gem5/inputs/`）：

```text
sim_projects/supernode_gem5/inputs/
├── simulation_config.json     # 全局仿真配置：compute / communication 后端、generation_stride
├── serving_configs/           # 各场景的 serving 部署 + 请求画像
├── workload_configs/          # DeepSeek-V3 的 context / generation 算子模板 GEMM算子的后端修改为Gem5
├── topology_configs/          # 64 卡超节点拓扑
└── user_data/                 # 分场景配置与构建记录
```

#### 使用本地参考表或缓存进行 smoke 测试

匹配的本地参考表或运行缓存可提供 GEMM 耗时。首次使用公开源码且没有本地数据时，请先完成下方 Gem5 构建。参考表命中在结果中标记为 `gem5_reference`。

```bash
MSERVER_SIM_PARALLELISM=4 ./MServerSim sim_projects/supernode_gem5/scripts/run_generated_serving_configs_supernode_dsv3.sh
```
#### 从头构建Gem5：(耗时较长)

一键执行（拉取镜像 → 初始化并核对子模块版本 → scons 构建 gem5.opt → 构建 m5 库 → 构建 kernel）：

```bash
python3 sim_projects/supernode_gem5/scripts/gem5_build.py
```

或分步执行。镜像固定为不可变 digest，避免 tag 漂移：

下载基础docker镜像：
```bash
docker pull ghcr.io/gem5/gcn-gpu:v24-0@sha256:9c1c322bf4571a9f9d0b3f20c742ebf4b1e16e6193d7d5224ed97579923c2daf
```

初始化并核对子模块版本（脚本会校验 `simulators/Gem5/cycle_sim/platform` 检出是否等于 gitlink 固定 commit，非空目录不等于环境可复现）：
```bash
git submodule update --init simulators/Gem5/cycle_sim/platform
```

以下 scons/make 均挂载 `Gem5/cycle_sim/`（platform 与 kernel 的共同父目录），使 kernel Makefile 的相对路径 `GEM5_PATH?= ../../platform` 在容器内可解析：

构建 VEGA_X86 gem5.opt：
```bash
cd simulators/Gem5/cycle_sim
docker run --rm -v ${PWD}:${PWD} -w ${PWD}/platform -u $UID:$GID ghcr.io/gem5/gcn-gpu:v24-0@sha256:9c1c322bf4571a9f9d0b3f20c742ebf4b1e16e6193d7d5224ed97579923c2daf scons -sQ -j$(nproc) build/VEGA_X86/gem5.opt
```

构建 m5 C 库（kernel Makefile 链接 `-lm5` 依赖）：
```bash
cd simulators/Gem5/cycle_sim
docker run --rm -v ${PWD}:${PWD} -w ${PWD}/platform/util/m5 -u $UID:$GID ghcr.io/gem5/gcn-gpu:v24-0@sha256:9c1c322bf4571a9f9d0b3f20c742ebf4b1e16e6193d7d5224ed97579923c2daf scons -sQ build/x86/out/libm5.a
```

构建 GEMM / AllReduce kernel 二进制（adapter 的 `-c` 载荷）：
```bash
cd simulators/Gem5/cycle_sim
docker run --rm -v ${PWD}:${PWD} -w ${PWD}/kernel/GEMM -u $UID:$GID ghcr.io/gem5/gcn-gpu:v24-0@sha256:9c1c322bf4571a9f9d0b3f20c742ebf4b1e16e6193d7d5224ed97579923c2daf make
docker run --rm -v ${PWD}:${PWD} -w ${PWD}/kernel/AllReduce_cc -u $UID:$GID ghcr.io/gem5/gcn-gpu:v24-0@sha256:9c1c322bf4571a9f9d0b3f20c742ebf4b1e16e6193d7d5224ed97579923c2daf make
```

（可选）清理运行缓存或使参考数据失效。默认保留全部缓存，不做清理：

- `--clean-runtime-cache`：仅删除 git 忽略的运行缓存目录
  `pre_result/.run_cache/`；本地自备的参考表单独保存。
- `--invalidate-reference --yes`：仅将本地参考表 `pre_result/GEMM` 移入
  `.invalidated/<时间戳>/` 隔离目录（不删除，可恢复）。

```bash
python3 sim_projects/supernode_gem5/scripts/gem5_build.py --clean-runtime-cache
python3 sim_projects/supernode_gem5/scripts/gem5_build.py --invalidate-reference --yes
```

运行
```bash
MSERVER_SIM_PARALLELISM=4 ./MServerSim sim_projects/supernode_gem5/scripts/run_generated_serving_configs_supernode_dsv3.sh
```

> 验证状态（2026-11-22）：已在干净克隆上完成从零构建（`gem5_build.py`：gem5.opt → m5 库 → GEMM/AllReduce kernel），并在无缓存条件下留存真实运行记录。

结果写入 `sim_projects/supernode_gem5/outputs/simulation_results/<timestamp>__deepseek_v3_supernode_dsv3/`：各场景目录、并行日志、顶层 summary CSV / JSON 与 `operator_lookup_tables/`。

### 运行产物与清理

每个案例都在 `sim_projects/<run-id>/outputs/` 下新建带时间戳的批次目录，**不会覆盖已有结果**；产物整体被 `.gitignore` 忽略。确认旧批次不再需要后按目录清理：

```bash
du -sh sim_projects/*/outputs/simulation_results/*/
rm -rf "sim_projects/supernode/outputs/simulation_results/BATCH_NAME"
rm -rf "sim_projects/nccl/outputs/collective_simulations/runs/RUN_NAME"
```

### 结果解读

每次成功执行 `./MServerSim sim` 后，结果目录的 `data/core_results.json` 保存核心指标，完整结果和日志仍在同一目录。

- 服务仿真包含请求数、ISL、OSL、仿真总时长、输出吞吐、平均 TTFT、平均 TPOT 和在途请求峰值。
- 单负载包含关键路径总时长、计算与通信累计工作时间。推理负载另列阶段、吞吐和时延，集合通信负载另列算子类型、次数及配置中提供的精度和每卡数据量。并行工作可能重叠，累计工作时间之和不代表总时长。
- 时间单位由字段后缀 `_us`、`_ms` 标明，吞吐单位为 token/s。`source_modes` 记录实际计时来源，`null` 表示该项没有数值。输入路径和命令见同目录的 `manifest.json`。

- **16 卡 ring 与 full_mesh 耗时相同**：当前对称拓扑下两种布线算出的耗时一致，这是模型的已知限制，不代表真实硬件等价；做拓扑敏感性分析时不要直接引用该对照。
- **案例 3、4 的汇总指标**：`mean_ttft_ms` 为仿真输出，`mean_admission_to_first_token_ms` 为已记录请求从准入到首个 token 的平均时间。到达模式和 QPS 取自本次运行配置。

## Build

生成 Qwen3-32B 的 workload、topology 和 serving 配置：

```bash
./MServerSim build \
  --run-id quickstart_demo \
  --model-path Qwen/Qwen3-32B \
  --system h200_sxm \
  --tp-size 2
```

生成文件位于 `sim_projects/quickstart_demo/inputs/`，依赖图位于 `sim_projects/quickstart_demo/outputs/workload_dependency_graphs/`；输入与产物都归在同一个 run-id 下，仓库根目录不写文件。`--run-id` 目录已存在时会自动追加 `-2`、`-3` 等后缀，不覆盖已有输入，请以命令输出里的实际 run-id 为准。仓库已自带 quickstart 输入，模型或并行度变化时才需要重新 build。

## 配置与后端

所有仿真输入统一位于 `sim_projects/<run-id>/inputs/`，一次 `sim` 的输入必须来自同一个 run；仓库根目录不再有 `inputs/` 或 `outputs/`。

两种 `sim` 模式都优先使用原生 AIConfigurator 数据库做 live query；`AIConfigurator_supplement` 只在 live session 构造失败时回退，按 topology 的 `gpu_type` 读取 `simulators/AIConfigurator_supplement/data/mx-<gpu_type>-data/` 下的 perf 表。仓库只对 `supernode_gpu` 提供完整 perf 表（案例 3 即走这条回退路径），`h200_sxm` 仅有带宽数据，其它硬件需自备对应 perf 表。`compute_simulator` 可选 `aiconfigurator`（默认且可用）、`analytical`（仓库只自带 `a100_pcie` 一份硬件定义，但不含 `h200_sxm`，自带三个案例不能直接用它）、`gem5`（需外部二进制与 Docker 镜像，不随仓库发布）。输入校验只检查路径与配置合法性。

`isl` / `osl` 的取值优先级：单 workload 为 workload JSON 顶层 → `simulation_config.json` → 内置默认；serving 为 `request_profile` → context/generation reference JSON → `simulation_config.json`。quickstart 两种模式共用 128/88；案例 2 由 workload JSON 顶层给出，案例 3 由各 serving config 的 `request_profile` 给出。

更多配置约束、验证流程和后端选择见 [mserversim-development skill](skills/mserversim-development/SKILL.md)；新增或修改仿真器见 [mserversim-adapter-development skill](skills/mserversim-adapter-development/SKILL.md)。

## Code Structure

```text
MServerSim                        # 唯一入口（bash）：setup 构建环境；其余命令锁定 venv 后按类型分派
setup.sh                          # ./MServerSim setup 的实现
src/cli.py                        # build / sim 的 CLI 实现（仅这两个子命令由启动器 exec）
src/                              # 仿真核心：回放、后端适配、调度、输入校验
src/bootstrap/python_guard.py     # 构建/启动期解释器校验（版本 / 位数 / 架构）；按路径直接执行，不 import
simulators/                       # 内置仿真器（aiconfigurator 为第三方 vendored 组件）
skills/                           # 开发规范与参考文档
sim_projects/<run-id>/inputs/     # 仿真输入（仓库自带三个案例）
sim_projects/<run-id>/scripts/    # 案例脚本
sim_projects/<run-id>/outputs/    # 运行产物（默认不进版本库）
```

## License

本仓库自研代码采用 [MIT License](LICENSE)。仓库自带的仿真、校准与缓存数据由本项目整理并发布，随同一 MIT 许可一并提供。其中 `simulators/aiconfigurator/` 是第三方 vendored 组件，采用 **Apache License 2.0**（Copyright NVIDIA CORPORATION & AFFILIATES），其完整许可证文本见 [`simulators/aiconfigurator/LICENSE`](simulators/aiconfigurator/LICENSE)。第三方组件与 Python 依赖的许可边界汇总见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。

补充性能表的数据来源和公开批准状态见 [数据台账](docs/RELEASE.md#项目数据来源台账)。精确查表以 `lookup_exact` 标识，内部测试核验以 `data_origin=internal_test_verified` 标识。原始采集方式未补证的记录保守标记 `estimated=true`，拟合与公式结果使用独立的 `source_type`。
