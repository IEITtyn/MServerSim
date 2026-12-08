# AIConfigurator_supplement

## 功能

为 workload graph 的计算算子提供补充性能表计时及公式估计。当 `aiconfigurator` 后端在 MServerSim 中没有可查询的原生 op/database 时，`src/adapters/aiconfigurator_adapter.py` 会把请求转到这里，按 topology 的 `gpu_type` 选择数据目录。

## 数据目录

目录由 `gpu_type` 推导：`simulators/AIConfigurator_supplement/data/mx-<gpu_type>-data/`。当前仓库中：

| 目录 | 内容 |
| --- | --- |
| `mx-supernode_gpu-data/` | 完整的 GEMM、MoE、MLA/Fallback 与内存带宽数据 |
| `mx-h200_sxm-data/` | 目前只有 `device_memory.json`（H200 SXM 4.8 TB/s 峰值带宽） |

参与查表的文件：`gemm_perf.csv`、`moe_perf.csv`、`fallback_gemm_perf.csv`、`fallback_context_mla_perf.csv`、`fallback_generation_mla_perf.csv`、`fallback_mla_bmm_perf.csv`、`device_memory.json`（同名 `.parquet` 为副本）。查表只读取这些随仓库发布的 perf 表：先按规范化 key 做精确查表，未命中时在相同 framework/dtype 下尝试拟合或工作量缩放，返回带 `estimated` / `needs_measurement` 标记的估计值；两者都不可用时才抛出 `RuntimeError`。

`Embedding`、`ElementWise` 只用 `device_memory.json` 的 `memory_bandwidth.peak_bytes_per_s` 按带宽公式估算；`GEMM`、`MoE`、MLA 类算子依赖上面的 perf 表（精确查表或拟合估计），两者都不可用时会失败。

## 输入

- 算子 class、shape、dtype、phase、batch 和 runtime kwargs；
- topology 的 `gpu_type`（决定数据目录）；
- `data/mx-<gpu_type>-data/` 下的 CSV/parquet 与 `device_memory.json`。

## 仿真原理

adapter 先按规范化 key 做精确查表；缺少精确 shape 时在相同 framework/dtype 下做拟合或工作量缩放。命中后返回统一的 `duration_ms` 与 provenance details，并记录 `data_file` 和 lookup key。

核心回放传入的计算批量带运行时标记 `attention_dp_input_scope: local`，表示
`x` 与 `batch_size` 已分配到单个 Attention-DP rank，补充后端不得再次除以 ADP。
旧调用未标记或标记为 `global` 时仍兼容转换一次；规范化副本标记为 local，
避免 fallback 子树或报告链路重复转换。此标记不需要用户修改 JSON 配置。

`ContextMLA` / `GenerationMLA` 的执行精度优先读取 `attention_compute_dtype`，
缺省时依次兼容旧的 `fmha_quant_mode`、`gemm_quant_mode`。显式 Attention 精度未命中时，
不会改用其他精度的表；KV 存储精度也不用于推断 Attention 执行精度。

MLA 前后 `MLABmm` 按原生构图规则使用 BF16 或 FP8 执行；旧补充表的
`bmm_dtype` 列以模型 `gemm_quant_mode` 分组，回放保留该旧查询标签用于兼容，
不将表标签视为新的执行精度或将 INT8 与 FP8 相互替换。

## 应用方法

在 `simulation_config.json` 中把 `compute_simulator` 设为 `aiconfigurator` 时，两种 `sim` 模式会先构造原生 AIConfigurator live session 并查询 `simulators/aiconfigurator/src/aiconfigurator/systems/data/<system>/`；只有 session 构造失败（模型/system 不在原生库、topology 缺 `gpu_type` 等）才回退到本补充仿真器。回退时按 topology 的 `gpu_type` 读取 `mx-<gpu_type>-data/`，需确认该目录已包含所需 perf 表。通信算子不由 supplement 负责，交给 MComm。

## 输出与可信度

检查 `source_mode`、`details.source_type`、`details.data_origin`、`details.lookup_exact`、`details.estimated`、`details.synthetic`、lookup key 和 `data_file`。项目负责人已确认内部测试核验及批准公开，逐组证据见 `docs/RELEASE.md#项目数据来源台账`。精确 CSV 命中使用 `internal_verified_table`，保守标记 `estimated=true`、`synthetic=null`；拟合使用 `fitted`，带宽公式使用 `formula`。采集方式补证后再更新实测标签。

## 限制与失败

它不是完整 support matrix，也不保证所有模型、dtype、framework 和算子都有数据。**占位耗时（placeholder）已禁用**：不会返回伪造的 1 ms 结果。查表顺序为「精确查表 → 拟合/工作量缩放估计（结果中 `details.estimated=True`、`details.needs_measurement=True`，`source_mode` 为 `aiconfigurator_supplement_csv_fit`）→ 抛出 `RuntimeError: no lookup or fitted result available; placeholders are disabled.`」。因此目录里只有 `device_memory.json` 时，Embedding/ElementWise 仍可通过带宽公式估算，第一个 GEMM/MoE 算子会失败。该限制只作用于回退路径；两种 `sim` 模式默认走原生 AIConfigurator live query，不受此限制。如确需回退到 supplement，需补齐对应硬件的 perf 表，或为 `analytical` 后端补上硬件算力定义后切换后端。

## 计时完整性与执行元数据

GEMM只有拟合/外推结果应用HBM访存下界；精确原始样本不被改写。下界复用Analytical的A/B/C字节模型，逐次调用读取不同层的权重，按device_memory.json峰值带宽计算，最终使用max(原拟合,访存下界)。这是明确的权重未缓存假设，不是实测延迟或拟合效率系数；缺少带宽时拒绝这种外推。metadata记录原估计、字节组成和下界。

MLA decode的历史长度是step，当前可见长度为step+1；context仍以isl计算。跨长度的工作量缩放为估计，记录来源形状和缩放比例，不将单长度表外推称为实测。

`simulation_config.json`支持`supplement_mla_match_policy`：

- `strict`（默认）：要求Attention内核来源、KV精度、设备、版本均明确且匹配。内核与KV来自算子参数；设备、版本可通过`mla_device`、`mla_version`配置传入。缺失信息、generic标签或不匹配均报错。
- `compatible`：显式允许沿用不完全匹配的历史表，结果为`aiconfigurator_supplement_csv_fit`、`lookup_exact=false`、`needs_measurement=true`；记录请求字段、表字段及每项未验证/不匹配原因。兼容模式也不会混合不同内核、KV精度、设备和版本的行；无法唯一选择时仍报错。

以上是补充后端的选项，不传给原生AIC query。案例3使用`inputs/simulation_config.json`显式选择兼容模式，因原表仅有generic设备/版本和Triton标签；这不能作为硬件复现验收结果。旧配置未设置此字段时按严格模式执行；需要重放历史估计应新建兼容配置快照，保留旧文件。
