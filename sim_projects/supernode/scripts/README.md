# 案例 3 超节点配置

默认入口仍为 `sim_projects/supernode/scripts/run_generated_serving_configs_supernode_dsv3.sh`，8个场景现已使用以下新图：

- `inputs/workload_configs/deepseek-ai__DeepSeek-V3_{context,generation}_ops_p16_d32.json`
- `inputs/workload_configs/deepseek-ai__DeepSeek-V3_{context,generation}_ops_p16_d48.json`

路径均相对 `sim_projects/supernode`。每个场景显式使用 `--simulation-config sim_projects/supernode/inputs/simulation_config.json`。后端仍为aiconfigurator补充表和MComm、stride32；正式请求仍为ISL/OSL2048、30QPS、原8组并发和原P/D资源分配。

新图由现有构图器正式生成：3层Dense、58层MoE/router/dispatch/combine，Attention61层；decode o_proj为N7168/K16384，prefill TP8时K2048。

运行直接使用负载图内的 `model_config`。重建从对应布局的 context 负载图读取共享精度字段。五项量化模式保留 w8a8_int8 标签，未替换为FP8/BF16；新增枚举只提供该标签的图构造兼容，不增加原生硬件内核或测量数据。MLA BMM仍保留原构图器的FP8算子表达和既有INT8表标签传递方式，本轮未重新推断BMM真实执行精度。

原D48旧图把专家数手工写为288；正式构图器按DeepSeek-V3模型元数据生成256个逻辑路由专家。EP48下的物理padding/EPLB不能由旧图288倒推已启用；新图没有额外添加padding专家。补充MoE表缺失新形状时会标记拟合估计，不能描述为精确实测复现。新图不继承旧图手工挂载的MoE duration cache，通信由MComm执行；本轮没有修改其时延系数。

另修正补充后端对Fallback层数的兼容：原图wrapper=61/child=61只计61次；新图wrapper=1/child=61仍计61次，不再删除子项层数。

构图重放：`bash sim_projects/supernode/scripts/rebuild.sh <新series名称>`，拒绝覆盖已有case。`validate_and_smoke.py`先校验8个正式场景，再按每布局1请求、2输出token跑包含decode的smoke；这些小样本不作为正式吞吐/TPOT结果。

运行和重建共用项目默认配置，其中 supplement_mla_match_policy=compatible。该兼容模式将Triton/generic旧表与负载声明不一致处标记为估计。GEMM外推增加按实际矩阵字节数计算的HBM下界；MLA decode工作量纳入历史KV长度。原始CSV及通信参数未修改。
