# Analytical

## 功能

用低成本公式和可选校准数据估计 compute、fallback、training compute 以及部分 communication 算子耗时。

## 输入

- 算子 class、shape、dtype、token 数、batch 和并行参数；
- system/precision：来自 `simulation_config.json` 的 `analytical_system` / `analytical_precision`（`topology`/`auto` 表示从 topology 的 `gpu_type` 推导），或请求中显式的 `effective_flops_per_s` / `compute_power_flops`；
- `simulators/Analytics/systems/<system>.yaml` 中的峰值算力定义；
- `analytical_use_calibration`、`simulators/Analytics/calibration.json` 和 fallback 子树。

`analytical_calibration_path`可在simulation_config中指定项目内JSON；启用校准时仅查所选表，
未匹配的算子回退公式，不再串用另一张默认表。未设置此字段或禁用校准时维持原行为。

现有profile机制另支持`model_kind: "piecewise_linear_us_per_layer"`：`coefficients`必须
为空字典，`points`存原始`[每层token数, 单层微秒]`记录，`sample_count`等于点数。
profile key沿用小写规范化的system/op_name/precision键；可使用完整analytical_system
路径限定硬件。必须提供完整shape与`provenance.source_url`，分别匹配计算和存储精度；
GEMM须匹配N/K，MoE须匹配H/I、专家数、TopK、gating、TP/EP/ADP。仅对样本范围内的
相同形状线性插值，随后乘该节点层数一次，不做外推，也不按总吞吐拟合倍率。

命中结果标记`analytical_kernel_table`，记录数据来源、表路径、样本范围与折叠层数。
shape不符或超出范围回退`analytical_formula`并在`calibration_fallback_reason`记录原因；
表路径错误或格式损坏报错，不静默吞掉。算子调优记录不自动等于提交系统实测；硬件、
时钟、软件版本和融合差异应写入provenance，并在实验报告中说明。

当前 `simulators/Analytics/systems/` 只提供 `a100_pcie.yaml`，该文件通过 `gpu.float16_tc_flops` / `gpu.bfloat16_tc_flops` 等键给出对应精度的峰值 FLOP/s。若 topology 推导出的 `gpu_type`（如 `h200_sxm`）没有同名 yaml，且请求没有显式算力，attention 等算子无法推导 `peak_flops_per_s`，会直接报 `ValueError: ... requires either explicit effective_flops_per_s/compute_power_flops or a resolvable (system, precision) pair.`。GEMM/Embedding/ElementWise 可能因命中 `calibration.json` 先通过，报错会推迟到第一个 attention 类算子。

## 仿真原理

Analytical inference统一直接回放build生成的workload JSON，不因GB200/GB300等硬件存在
原生性能数据库而先构建live AIC计时session。Serving仍需context/generation两份reference。
显存公式可复用原生模型维度与权重元数据，但不查询性能数据库；这不属于live计时回放。

DeepSeek V3/R1新构建的图读取`first_k_dense_replace`与`moe_layer_freq`，分别生成Dense
与MoE FFN。R1为3层Dense、58层MoE；Attention仍61层。Dense使用普通GEMM量化模式，
可由精确operator_quantization覆盖；TP>1时按TP分片并补充所需归约。Decode输出投影
K为`num_heads * v_head_dim / TP`。修复不回写历史JSON；需要重新build两阶段负载，
以便计时图与常驻权重估计使用同一结构。WideEP现有PDL/MTP缩放保留，不再把MoE层数
错误地应用于全部FFN，也不将MTP额外MoE层分给Dense。

adapter 根据工作量、带宽、固定开销和并行缩放构造公式；有校准数据时优先使用校准参数。FallbackOp 按 primary/fallback 树递归展开，子项耗时按定义组合，并记录使用的 formula 和 assumptions。核心公式为 `duration_ms = op_flops / effective_flops_per_s * 1000`。

展开 Fallback 子节点（含嵌套子树和 primary 分支）时，父节点运行时的 `scale_factor` / `scale_num_tokens` 不向下继承；每个子节点使用自身参数或默认值。`x`、序列长度、system 和精度等共享请求参数继续传递。父包装节点的乘数不会再额外乘到已折叠层数的子节点上；直接计算节点的运行时覆盖行为保持不变。

MoE（包括 `TrtLLMWideEPMoE`）使用完整专家宽度 `inter_size`。令单层全组 token 数 `T=x/scale_num_tokens*attention_dp_size`，层数为 `L=scale_factor`，每专家 GEMM 数 `G=3`（gated）或 `2`。专家 FLOPs 为 `L*2*T*topk*H*I/(TP*EP)*G`。缺省 TP/EP 均为 1；显式值须为正整数。路由 FLOPs 保持现有独立项，不随专家分片缩减。

Serving参考JSON回放中的计算 `x` / `batch_size` 使用单个Attention-DP rank的请求量，
非整除batch按 `ceil(batch/ADP)` 估计最重rank。Prefill的 `x` 再乘ISL；MoE公式在内部
乘ADP恢复组token后按EP分摊。通信保留副本总token量，由MComm的EP payload逻辑单独
按ADP分发，不能在core中对通信再次除ADP。该约定也适用于没有原生AIC session的硬件。

MoE 访存使用均匀路由的 SOL 近似，要求正数 `num_experts`：每 rank 每层 routed token 数 `R=T*topk/EP`，活跃本地专家数 `A=min(num_experts/EP,R)`。输入输出为 `L*R*H*(input_bytes+output_bytes)`，中间激活为 `L*R*I*G/TP*activation_bytes`，权重为 `L*A*H*I*G/TP*weight_bytes`，另加 block scale 元数据。活跃专家上限先按单层计算，再乘 L。该模型允许分数 token/专家以表示均匀负载，不模拟实际路由倾斜、缓存复用、padding 或 kernel workspace。

旧参数 `moe_ep_divisor` 若存在，是专家计算总分摊因子的绝对覆盖值；访存各分项在实际 TP/EP 布局计算后乘 `TP*EP/moe_ep_divisor`，保留显式工作量校正作用。它不是物理 rank 分组设置，常规扫描应使用实际 TP/EP。

MLA 使用独立的 `batch_size`、KV 长度 `s`（必需）及 `scale_factor`，层数仅线性作用一次。ContextMLA 的 attention FLOPs 不再重复作为 projection FLOPs 计入；投影由图中的独立 GEMM 计时。GenerationMLA 仅包含 attention；MLAModule 的 generation 分支另包含两个 MLABmm，context 分支沿用原生 context SOL。默认 KV 为 BF16，以 `kv_cache_dtype` / `kvcache_quant_mode` 覆盖，独立于计算精度。MLABmm 的输入 token 数沿用原生 query 的 `batch_size` 语义。

Attention计算精度从显式 `precision` / `compute_precision`，或
`attention_compute_dtype` / `fmha_quant_mode` 读取。不得从 `gemm_quant_mode` 或
KV dtype推断；缺少计算精度时明确报错。Build将模型的attention_compute_dtype（缺省为
所配置FMHA精度）写入Attention叶子；回放不再把GEMM量化字段注入所有非GEMM节点。

GEMM 访存按每层各读一次 `A(M,K)`、`B(K,N)`，写一次 `C(M,N)`，再乘层数；不假设跨层权重缓存。GEMM 和 MoE 可用 `activation_dtype`、`weight_dtype`、`output_dtype` 分别指定存储精度，缺省使用请求精度（output 缺省跟随 activation）。

`fp8_block` 元素本身为 1 byte。GEMM/MoE 另计 scale 元数据，默认权重 128×128 一份 FP32 scale、激活 1×128 一份 FP32 scale；可用 `fp8_weight_block_rows/cols`、`fp8_activation_block_rows/cols`、`fp8_scale_bytes` 调整。这是显式的布局假设，未计 kernel padding；其他算子的通用字节宽度模型只计算元素 payload。结果 features 分项记录 input/output 或 IO、intermediate、weight 及 scale 字节数。

当前特征口径为 `feature_version=2`。受上述变化影响的旧 MLA/MoE 校准、依赖旧访存特征的 GEMM/FP8 block 校准会告警并回退公式，避免误用旧拟合系数。重新采样拟合后，须在对应 profile（或整张同版本表）记录 `feature_version: 2`；不能只给旧系数补版本号。仅依赖未改变 FLOPs 的 GEMM 拟合仍可使用。历史仿真文件不会自动更新。

## 应用方法

在 `simulation_config.json` 中将 compute 或 communication backend 设置为 `analytical`，用于快速 sweep、趋势分析或缺少完整 runtime 数据的环境。运行前确认 system yaml 或显式算力已就绪，并显式记录 system、precision、校准开关和公式假设。

## 输出与可信度

检查 `source_mode`（如 `analytical_calibration`、`analytical_formula`、`analytical_fallback`）和 details 中的 formula/calibration 信息。公式估计不应表述为实测。

## 限制与失败

结果对 shape、带宽、并行缩放和校准质量敏感。未知 system/precision、缺少 fallback source 或不支持的算子会报错；不要静默将无意义的零值当作结果。
