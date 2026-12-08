# Configuration Contracts

可用计算卡/system 名称和 AIConfigurator、AIConfigurator_supplement 的适用边界见
[supported-hardware.md](supported-hardware.md)。选择 `--system` 或 topology `gpu_type`
前必须先核对该文件；具体模型/backend/量化组合仍以 AIConfigurator support matrix 和
补充数据实际命中情况为准。

本文件定义 MServerSim 的 JSON 输入职责和当前校验规则。修改任意 JSON 前，先读取最接近的已有样例；模型、并行度改变时使用 `build` 重新生成 workload，不要手工拼接算子图。

本文路径中的`<run-id>`沿用CLI旧命名，指`sim_projects/`下的项目namespace，即`project_id`。
一个项目可以有多个case及多次execution；参数变化不要求新建同级项目。
用户选定的`project_root`、case版本和项目内构建方式以[artifact-layout.md](artifact-layout.md)为准。

## 输入关系

| 文件 | 职责 | 谁应修改 |
| --- | --- | --- |
| `sim_projects/<run-id>/inputs/simulation_config.json` | 计算/通信后端、可选显存仿真和 decode stride | 实验负责人 |
| `sim_projects/<run-id>/inputs/serving_configs/*.json` | 请求负载、到达方式、P/D pool | 实验负责人 |
| `sim_projects/<run-id>/inputs/workload_configs/*_{context,generation}_ops.json` | 模型算子图和阶段并行度 | `build` 生成 |
| `sim_projects/<run-id>/inputs/topology_configs/*.json` | 设备和链路拓扑 | 实验负责人或 `build` 生成 |
| `sim_projects/<run-id>/inputs/user_data/` | 仅存放用户数据（如实测表和 trace）。配置放在 inputs 根目录或对应配置子目录 | 实验负责人 |

P/D serving 模式必须同时传入 serving、context workload、generation workload 和 topology 四个文件。单 workload 模式只传 `--workload-json` 与 `--topology-config`，不使用本文件的 serving 约束。

两种模式的输入均应来自同一个 `sim_projects/<run-id>/inputs/`：允许各配置类型下使用`<series>/<case>/`子目录。
单workload使用一个workload和一个topology；serving额外使用serving配置及context/generation两个workload。
显式指定本项目inputs内的simulation config：可以是项目默认文件，也可以是不可变case快照，不要求五个文件位于同一叶目录。

## 输入目录约定

首次 `build --run-id <run-id>` 创建一个新项目输入目录；已有项目添加case使用项目内构建工具。
`sim_projects/<run-id>/inputs/`是该项目的输入根目录，最小结构如下（series/case子目录可按需增加）：

```text
sim_projects/<run-id>/inputs/
  simulation_config.json
  serving_configs/
    <case>.json
  workload_configs/
    <model>_context_ops.json
    <model>_generation_ops.json
  topology_configs/
    <topology>.json
  user_data/
    <user-defined-files>
```

| 路径 | 来源 | 编辑规则 |
| --- | --- | --- |
| `simulation_config.json` | 首次build创建默认文件 | 已有case依赖时保留；后端/stride变更记录在新case快照。 |
| `serving_configs/*.json` | `build` 创建样例或实验负责人新增 | 可修改请求 profile、arrival 和 pool；不同实验变量使用不同文件名。 |
| `topology_configs/*.json` | `build` 创建样例或实验负责人新增 | 可修改节点、链路、带宽和时延。 |
| `workload_configs/<series>/<case>/*.json`（也兼容原有扁平路径） | build/exporter生成 | 视为只读；模型或并行度变化时在同一项目增加新case并重新构建。 |
| `user_data/` | `build` 创建空目录，实验负责人填充 | 放置 trace、请求样本、外部测量数据、补充表或其他自定义文件；内部目录和文件名由用户定义。 |

运行 serving 仿真时，四个主输入和 `--simulation-config` 都应显式引用同一个 `sim_projects/<run-id>/inputs/` 下的文件。例如：

```bash
./MServerSim sim \
  --serving-config sim_projects/<run-id>/inputs/serving_configs/<case>.json \
  --context-reference-json sim_projects/<run-id>/inputs/workload_configs/<model>_context_ops.json \
  --generation-reference-json sim_projects/<run-id>/inputs/workload_configs/<model>_generation_ops.json \
  --topology-config sim_projects/<run-id>/inputs/topology_configs/<topology>.json \
  --simulation-config sim_projects/<run-id>/inputs/simulation_config.json
```

不要用裸文件名混合引用其他项目的输入。新增或修改case时，结果记录必须写出实际路径；
模型或并行度变化时重新构建到新的case路径，保留项目namespace及已有输入文件。

`user_data/` 当前不被 `build` 或 `sim` 自动解析。只有当新增配置字段、脚本或 adapter 明确引用其中的文件时才会参与实验；引用时使用 `sim_projects/<run-id>/inputs/user_data/...` 的完整相对路径，并在配置或结果中说明文件格式、单位和用途。

## simulation_config.json

`sim`的后端与请求默认配置。项目保持一个默认入口，case可保留独立配置快照；每次通过`--simulation-config`显式指定。

```json
{
  "compute_simulator": "aiconfigurator",
  "communication_simulator": "MComm",
  "memory_simulator": "none",
  "generation_stride": 32
}
```

| 字段 | 类型/取值 | 含义 |
| --- | --- | --- |
| `compute_simulator` | 字符串：`aiconfigurator`、`analytical`、`Gem5` | compute 算子的计时后端。 |
| `communication_simulator` | 字符串：`MComm`、`aiconfigurator`、`analytical` | communication 算子的计时后端。 |
| `memory_simulator` | 可选字符串：`none`、`analytical` | serving 核心调度是否启用逐卡显存约束；默认 `none`，独立于计算计时后端。单 workload 回放没有请求调度，不能启用。 |
| `memory_policy` | 可选对象 | 启用 `memory_simulator: "analytical"` 后使用的容量参数，见下文；不能放在 serving JSON。 |
| `supplement_mla_match_policy` | 可选：`strict`（默认）、`compatible` | 补充MLA表的执行元数据匹配策略；兼容模式明确标记估计，详见补充后端文档。 |
| `mla_device`、`mla_version` | 可选非空字符串 | 补充MLA查询期望的表设备和软件版本；严格模式须明确提供。 |
| `generation_stride` | 正整数 | 无新请求加入时，一个 decode 时间块合并的 token 数；更大可减少仿真步数。 |
| `isl` | 可选正整数 | 输入 token 数；两种 `sim` 模式共享的请求长度，缺省时回落为 1。 |
| `osl` | 可选正整数 | 输出 token 数；两种 `sim` 模式共享的请求长度，缺省时回落为 1。 |
| `analytical_system` | 可选字符串 | analytical 后端的系统选择；`topology`/`auto` 表示从 topology 的 `gpu_type` 推导。 |
| `analytical_precision` | 可选字符串 | analytical 后端精度；`topology`/`auto` 表示随系统推导。 |
| `analytical_use_calibration` | 可选布尔值 | 是否使用 analytical 校准数据。 |
| `analytical_calibration_path` | 可选字符串 | 显式校准JSON路径；未设置时使用后端默认表。项目实验的表放在本项目inputs/user_data内。 |

选择顺序：`--simulation-config <path>` 优先；否则 launcher 从输入路径推导 `sim_projects/<run-id>/inputs/simulation_config.json`。结果报告必须记录最终使用的路径。

### 当前输入目录与后端数据

`sim_projects/quickstart/inputs/`的默认`simulation_config.json`（`aiconfigurator` + `MComm`）由两个模式共用。
“一个默认入口”不禁止case快照：例如`inputs/case_configs/<series>/<case>/simulation_config.json`。
比较不同后端/硬件/stride或需要冻结输入时使用新case快照，保留原默认值及历史配置；
不要创建没有case引用关系的同级`simulation_config_2.json`等文件。
快照必须显式传入；省略参数时launcher只推导项目默认文件，不会按case_id自动选择快照。

计算后端为 `analytical` 时，两种 `sim` 模式均直接回放build生成的JSON，不初始化live AIC计时session。
计算后端为 `aiconfigurator` 时保留原生数据库及live构造失败后的回退行为；当前
`gpu_type: h200_sxm` 的数据齐全，quickstart可直接跑通。只有补充数据回退路径才需要
`data/mx-<gpu_type>-data/` 的perf表及来源记录。输入校验不检查后端数据可用性：

| `compute_simulator` | 数据来源 | 当前 quickstart（`h200_sxm`）状态 |
| --- | --- | --- |
| `aiconfigurator` | 原生 AIConfigurator `systems/data/<system>/`（serving 与单 workload 共用） | 可用，算子来源为 `aiconfigurator_live_query` |
| `analytical` | `simulators/Analytics/systems/<system>.yaml`（或显式 `effective_flops_per_s`） | 仓库自带 `a100_pcie`，无 `h200_sxm.yaml`，attention 类算子无法推导算力 |

### 请求长度 isl / osl

`isl` / `osl` 是两种模式共用的请求长度，统一声明在 `simulation_config.json`（quickstart 为 128/88）。取值优先级：单 workload 为 workload JSON 顶层字段 → `simulation_config.json` → 内置默认 1/1；serving 为 serving config 的 `request_profile` → context/generation reference JSON → `simulation_config.json`。`generation` workload 按 `osl` 与 `generation_stride` 展开 decode 批次。结果 JSON 必须记录实际解析出的 `isl` / `osl`，两种模式应保持一致。

细节见 [aiconfigurator-supplement.md](simulators/aiconfigurator-supplement.md)、[analytical.md](simulators/analytical.md) 和 [supported-hardware.md](supported-hardware.md)。

## serving_config.json

用于定义服务负载和 P/D 资源分配，不应用它改变 workload 的算子形状或阶段并行度。

```json
{
  "name": "example",
  "context_reference_json": "sim_projects/<run-id>/inputs/workload_configs/model_context_ops.json",
  "generation_reference_json": "sim_projects/<run-id>/inputs/workload_configs/model_generation_ops.json",
  "topology_config": "sim_projects/<run-id>/inputs/topology_configs/topology.json",
  "request_profile": {
    "isl": 128,
    "osl": 88,
    "num_requests": 1,
    "max_inflight_requests": 1,
    "arrival": {"mode": "burst"}
  },
  "deployment": {
    "prefill_pools": [{"name": "prefill_0", "gpu_ids": [0, 1], "batch_size": 1}],
    "decode_pools": [{"name": "decode_0", "gpu_ids": [0, 1], "batch_size": 1}]
  }
}
```

### 顶层字段

| 字段 | 必需 | 含义 |
| --- | --- | --- |
| `name` | 否 | 实验/配置名；缺失时使用文件名。 |
| `description` | 否 | 人类可读的实验假设说明。 |
| `context_reference_json`、`generation_reference_json`、`topology_config` | 否，若命令行已提供 | 引用的输入文件。命令行同名参数优先。 |
| `model` | 否 | 运行时的补充模型设置；阶段并行度应以 workload 的 `model_config` 为准。 |
| `request_profile` | 是 | 请求长度、数量、到达方式和并发上限。 |
| `deployment` | 是 | Prefill 与 Decode pool。 |

运行时模型字段按 `serving.model`、serving 顶层、workload `model_config` 的顺序解析。阶段实际并行度仍以 context/generation workload 的 `model_config` 为准；不要在不重新 build 的情况下仅修改 serving 中的并行字段来宣称 workload 已改变。

### request_profile

| 字段 | 类型/约束 | 含义 |
| --- | --- | --- |
| `isl` | 正整数 | 输入序列长度，单位 token。 |
| `osl` | 正整数 | 每个请求的输出长度，单位 token。 |
| `num_requests` | 正整数 | 总请求数。 |
| `max_inflight_requests` | 正整数 | 同时处于 P 到完整 D 生命周期中的最大请求数。 |
| `beam_width` | 可选正整数 | beam search 宽度，默认 `1`。 |
| `arrival.mode` | `burst` 或 `fixed_qps` | 请求到达模型。`burst` 表示全部请求在 `t=0` 到达。 |
| `arrival.qps` | `fixed_qps` 时必需的有限正数 | 每秒请求数；第一个请求在 `t=0`，之后等间隔到达。 |

Poisson 与 trace 到达模型当前不受支持。

### deployment

`prefill_pools` 和 `decode_pools` 均为非空数组；每个元素具有以下字段：

| 字段 | 类型/约束 | 含义 |
| --- | --- | --- |
| `name` | 字符串 | pool 标识，建议在同阶段唯一。 |
| `gpu_ids` | 非重复整数数组 | topology 中 `compute_device` 的零基 rank，不是 node `id` 字符串。 |
| `batch_size` | 正整数 | pool 的调度容量；Prefill 控制成批请求数，Decode 控制 active decode batch 上限。 |

每个 Prefill pool 必须独立满足 context workload 的并行度；每个 Decode pool 必须独立满足 generation workload 的并行度。所需 GPU 数为：

```text
required_gpus = max(TP * attention_DP, MoE_TP * MoE_EP) * PP
```

其中未指定 `MoE_TP` 时按 `TP * attention_DP` 处理，未指定 `MoE_EP` 时按 `1` 处理；并且必须满足：

```text
MoE_TP * MoE_EP == TP * attention_DP
```

当前 `gpu_ids` 用于逻辑 pool 资源和 KV transfer 的 rank 映射。它们必须落在 topology compute-device rank 范围内，但尚未建模细粒度的 TP/PP/MoE rank placement。

## 按逐卡显存容量准入（可选）

显存是核心 serving 调度的可选仿真项，仅在所选 `simulation_config.json` 中配置 `memory_simulator: "analytical"` 和 `memory_policy`。缺省或 `"none"` 时使用原调度器与固定上限，不进行显存估算；计算计时仍由 `compute_simulator` 独立选择。启用后，serving 中的 batch 和在途上限可以设为 `"auto"` 或省略，由逐卡容量约束接纳请求。显式正整数仍作为额外调度上限。`auto` 不等于无限显存，也不等于吞吐最优 batch 搜索。

`simulation_config.json` 示例（合并到现有后端配置）：

```json
{
  "compute_simulator": "analytical",
  "communication_simulator": "MComm",
  "memory_simulator": "analytical",
  "memory_policy": {
    "usable_memory_fraction": 0.9,
    "runtime_reserved_bytes": 2147483648,
    "weight_overhead_fraction": 0.01,
    "kv_block_tokens": 16,
    "trace_events": true
  },
  "generation_stride": 32
}
```

serving JSON 中只配置请求和部署，例如 `request_profile.max_inflight_requests: "auto"`、P/D pool 的 `batch_size: "auto"`。旧的 serving 顶层 `memory_policy`/`memory_simulator` 会明确提示迁移；旧 `mode: "capacity"` 字段已移除，启用方式统一为 simulation config 的 `memory_simulator`。已有实验输入保持原样，不自动改写。

实现职责：`src/utils/concurrency/core.py` 解析仿真选项、构造显存账本并调用调度；`src/utils/concurrency/pipeline.py` 负责逐卡准入、占用、增长、交接和释放；所有模型容量公式集中在既有 `simulators/Analytics/analytical_model.py`，没有独立的显存调度/adapter 模块。validator 使用命令行指定的同一份 simulation config 进行检查。

以上字段还需搭配原来的 workload/topology 输入。每张使用的 compute-device 必须具有正数 `hbm_capacity_bytes`，也可从 topology 的 `node_defaults` 继承。各字段默认值如上，唯独 `trace_events` 默认 `false`（仍持续维护逐卡峰值，只省略事件明细）。

- 权重、KV dtype 和模型维度来自已有 workload 的原生 AIC model metadata，不查询性能数据库；权重计算包含全部本地专家，不以本 batch 活跃专家数代替常驻权重。EP 不能整除专家数时使用最大 shard 的保守上界。`weight_overhead_fraction` 显式补充量化元数据/结构开销。
- 工作区复用所选 AIC backend 的模型族公式；`runtime_reserved_bytes` 是每卡 CUDA/NCCL/框架固定预留，默认 2 GiB。这些是可配置估算假设，不是实际 allocator 测量；计算后端的流量特征 `memory_bytes` 不作为容量占用。
- 准入时预留已知 `ISL+OSL` 的分块 KV 空间和未来 Decode 工作区，避免生成中途因 KV 增长而死锁。实际 resident KV 随 decode chunk 更新，完成后释放；未准入请求只在主机队列等待。DP 按请求轮转、TP 组内持有 MLA KV 副本或 GQA shard。显存最紧张的 rank 决定可接纳 batch。
- 当前支持 PP=1 的单副本共置、1P1D 分离及独立配对副本；副本之间不能共享 GPU，部分重叠/不一致的共置布局和 2P1D 会明确拒绝。P 池保守地持有资源直到 KV 交接完成，未建模换出、抢占或碎片整理。
- Prefill 按本次真实 batch 计时；Decode 缓存包含当前 KV 位置。不同长度请求同批时，计时使用最长活跃 KV 长度，容量则逐请求记账。准入依据容量，不寻找最优吞吐 batch。
- Decode 的 `batch_size` 仅限制一次执行的请求数；已 Prefill 的其他请求可以持有 KV 等待，不将该上限等同于整个生命周期的在途上限。多副本的总在途峰值按请求时间线的实际重叠计算；validator 检查实际使用到的全部 Attention-DP 放置。
- 输出 `memory_statistics`，来源为 `analytical_capacity_estimate`，包含每副本每卡物理容量、可用预算、权重、固定预留和估算峰值；启用 trace 后额外记录 Prefill、KV copy/handoff、Decode 分块及释放事件。
- 输出还包含 `requests_remaining_at_end`，以及每卡的 `resident_kv_bytes_at_end` / `reserved_kv_bytes_at_end`，用于检查结束后请求和 KV 均已释放；常驻权重及 runtime 预留仍保留。

该模式的“未溢出”仅指所声明显存模型的预算检查通过。真实硬件是否 OOM 仍取决于未标定的 workspace、碎片、量化布局等；应使用实测数据校准预留和开销。旧配置及已有实验不自动启用此模式。

### KV cache 专用预算

`usable_memory_fraction` 是整卡总占用的硬上限，不是 KV cache 的专用比例。另支持以下两个互斥字段，未设置时保持原共享容量行为，不自动套用框架默认值或某个 MLPerf 提交的比例：

| `memory_policy` 字段 | 对应参数语义 | 估算预算 |
|---|---|---|
| `kv_cache_free_gpu_memory_fraction` | TensorRT-LLM `kv_cache_config.free_gpu_memory_fraction` / CLI 同名别名：扣除模型和缓冲后，剩余显存用于 KV 的比例 | `f * max(U-W-R-A, 0)` |
| `mem_fraction_static` | SGLang `--mem-fraction-static`：模型权重 + KV 池占物理整卡显存的比例 | `min(max(g*C-W, 0), max(U-W-R-A, 0))` |

其中 `C` 为物理容量，`U=C*usable_memory_fraction`，`W` 为常驻权重估计，`R` 为 runtime 固定预留，`A` 为工作区。TRT/SGLang 两个比例必须是 `(0,1]`，不能同时设置，因为分母不同。每张卡都要求完成请求所需的 KV 预留不超过该预算，且总占用不超过 U。

示例：

```json
"memory_simulator": "analytical",
"memory_policy": {
  "usable_memory_fraction": 1.0,
  "kv_cache_free_gpu_memory_fraction": 0.95,
  "runtime_reserved_bytes": 2147483648,
  "trace_events": true
}
```

上例没有额外施加整卡 90% 硬上限，而是将扣除 W/R/A 后的 95% 作为 KV 预算。0.95 是示例值，正式比较须逐个提交核对。MI355X/SGLang 的 `mem_fraction_static` 不能直接填入 TRT 字段。

当前实现是候选批次工作区相关的 KV 容量估算，沿用 AIC 的 fraction-based budget check；并不精确模拟 CUDA allocator 在启动时的固定 KV 池预分配。容量预算、实际已用 KV block、完整输出预留分别记录；KV 预算不重复加到已用 KV 上。输出 `kv_budget_policy`、每卡 `kv_capacity_without_workspace_bytes`、`min_observed_kv_capacity_bytes`；trace 中记录 `kv_capacity_bytes`、`resident_kv_bytes`、`reserved_kv_bytes` 和 `free_kv_reservation_bytes`。

语义来源：[TensorRT-LLM CLI](https://nvidia.github.io/TensorRT-LLM/commands/trtllm-serve/trtllm-serve.html)、[SGLang server arguments](https://docs.sglang.io/docs/advanced_features/server_arguments)，以及仓库原生 AIC `InferenceSummary._check_and_set_kv_cache_oom()`。这些是框架参数定义，不表示 MLPerf 统一规定某个显存比例。

## workload JSON

`build` 生成一对兼容文件：`*_context_ops.json` 与 `*_generation_ops.json`。它们是可回放的算子图，通常不手工编辑。

```json
{
  "model_name": "Qwen/Qwen3-32B",
  "phase": "context",
  "backend": "trtllm",
  "model_config": {"tp_size": 2, "pp_size": 1, "attention_dp_size": 1},
  "ops_template": []
}
```

| 字段 | 约束 | 含义 |
| --- | --- | --- |
| `model_name` | 非空字符串 | 模型标识。 |
| `phase` | `context` 或 `generation` | workload 阶段。 |
| `backend` | context/generation 必须一致 | build 时使用的模型 backend。 |
| `model_config` | 对象 | 模型、量化和并行度设置。 |
| `ops_template` | 数组 | 按依赖顺序序列化的算子模板。 |

`model_config` 中的 `tp_size`、`pp_size`、`attention_dp_size`、`moe_tp_size`、`moe_ep_size` 决定每个阶段的并行度；context 与 generation 可以不同。除这些阶段并行字段外，两份 workload 的共享模型设置必须一致。`context` workload 末尾的 `KVCacheTransfer` 由 build 写入，供 serving 运行时构建 P 到 D 的 KV 流。

混合精度在 build 时配置，不在 `simulation_config.json` 中全局替换精度。项目内构建工具支持
`--model-config-overrides <本项目 inputs 内的 JSON>`，接受五种 `*_quant_mode`、
`operator_quantization`（完整算子名到量化枚举名的映射），以及可选
`moe_dispatch_dtype` / `moe_combine_dtype`（通信元素格式）及
`attention_compute_dtype`（Attention计算精度，与KV存储及投影精度分开）。例如默认 GEMM 为
`bfloat16`，单独将 `context_proj_gemm` 和 `generation_proj_gemm` 映射为 `mxfp4`。
未知算子名会导致构建失败；覆盖设置写入 workload 的 `model_config`，build、live/reference
回放与 analytical 显存估计使用同一设置。已有 workload 不自动改写。

`mxfp4` 表示 W4A4；容量和通信按每32个元素一个 E8M0 scale（17/32 byte/元素），
计时的权重和输入流量分别记录数据与 scale，输出默认 BF16。计算使用系统 YAML 的
`fp4_tc_flops`，属于 roofline 估算，不包含已标定的量化内核开销或融合收益。

## topology JSON

Topology 使用 node-link JSON：`nodes` 定义设备/交换节点，`links` 定义连接。MComm 读取其规范化后的图。

```json
{
  "gpu_type": "h200_sxm",
  "topology_config": {
    "node_defaults": {"gpu_type": "h200_sxm"},
    "link_defaults": {
      "intra_node": {"latency_ns": 10000.0, "bandwidth_bps": 3600000000000.0}
    }
  },
  "nodes": [{"id": "gpu-0-0", "role": "compute_device", "rank": 0}],
  "links": []
}
```

| 字段 | 含义 |
| --- | --- |
| `gpu_type` | 顶层默认 GPU/system 类型。 |
| `topology_config.node_defaults.gpu_type` | 未在节点上显式指定时的 compute-device 默认类型。 |
| `topology_config.node_defaults.oam_gpu_type` | OAM 节点的默认 GPU 类型。 |
| `topology_config.link_defaults.<link_type>` | 同类 link 的默认 `latency_ns` 与 `bandwidth_bps`。 |
| `nodes[].id` | node 唯一字符串标识；link 的 source/target 引用此值。 |
| `nodes[].role` | `compute_device` 才计入可分配 GPU 数；其他常见值包括 `cpu`、`nic`、`switch`、`retimer`。 |
| `nodes[].rank` | build 生成拓扑中的 compute-device 零基 rank；自定义 topology 的 pool `gpu_ids` 按 compute-device 的顺序校验。 |
| `links[].source`、`links[].target` | 两端 node ID。 |
| `links[].link_type` | 链路类型，用于选择默认参数。 |
| `links[].latency_ns` | 单链路时延，单位 ns；显式值覆盖默认值。 |
| `links[].bandwidth_bps` | 单链路带宽，单位 bit/s；显式值覆盖默认值。 |

`nodes` 和 `links` 必须为数组，且至少包含一个 `role: "compute_device"` 节点。拓扑顶层与节点 GPU 类型混用时，应避免不同 compute device 使用多个 `gpu_type`，因为 serving 配置解析不支持混合 GPU 类型。

## 配置优先级与验证

1. CLI 的 `--context-reference-json`、`--generation-reference-json`、`--topology-config` 覆盖 serving JSON 中的同名字段。
2. serving JSON 决定请求 profile、arrival、P/D deployment 和运行时模型字段；其 `model` 对象优先于顶层同名字段，再优先于 workload `model_config`。
3. context/generation workload 的 `model_config` 决定各阶段实际并行度，并补充缺失的模型设置。
4. 选定的 simulation config 独占显存仿真开关及参数，并提供默认 `generation_stride`；serving/workload 中显式 `stride` 可覆盖该默认值。

每个 P/D serving run 前必须执行：

```bash
./MServerSim -m src.validation.validate_simulation_inputs \
  --serving-config <serving.json> \
  --context-reference-json <context.json> \
  --generation-reference-json <generation.json> \
  --topology-config <topology.json> \
  --simulation-config <simulation_config.json>
```

通过 validator 不代表硬件性能已经校准。运行后仍需检查结果中的 backend `source_mode`（single-workload 节点记录使用 `source`），并在报告中记录四个输入文件和 `--simulation-config` 路径。Serving validator 还会检查 simulation config 的后端名称、文件存在性以及所有输入是否属于同一个 `sim_projects/<run-id>`。

### NVFP4 混合精度补充

`nvfp4` 的 GEMM/MoE 计时分别计算 4-bit payload、每16个值一个E4M3 scale、
每tensor一个FP32全局scale；输出缺省BF16。常驻权重沿用AIC的9/16 byte/元素估计，
极小的tensor全局scale和布局开销由显存的weight_overhead_fraction补充。
NVFP4 memory特征更新为feature_version=3，依赖旧memory特征的校准不能直接复用。
`moe_dispatch_dtype: "nvfp4"`的通信容量为9/16 byte/元素，Combine格式需单独声明，
不能仅由权重FP4推断Combine也采用FP4。
