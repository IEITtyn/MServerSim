# 当前开发版本验证记录

日期：2026-11-19。本记录描述当前开发版本，不表示硬件性能准确性已经验收。

## 本轮修改

- 修复 Analytical 的计算/访存特征、MoE TP/EP分摊、MLA层数及精度传递。
- 为原始内核计时表增加严格形状匹配、范围内插值和来源记录；未新增按整机分数反拟合的效率倍率。
- 修复 Attention 精度字段在补充CSV后端中的兼容，以及MLA BMM的执行精度与旧表标签传递。
- 明确全局批量与每卡批量的运行时约定，修复核心回放与补充后端重复除以Attention-DP的问题。
- 多层通信按独立collective重复计时，普通EP AllToAll仅排除一次本地流量。
- 显存准入为核心调度可选项，容量公式保留在Analytical模型中。

## 已执行验证

- 根目录108项单元测试通过，包含跨核心、adapter、补充CSV及fallback子树的ADP>1查询测试。
- 构造级安全和发布元数据16项测试通过；其中缺失来源清单的负例会打印预期FAIL，测试整体为OK。
- 第三方逐文件来源校验通过：1057份相同、14份修改、112份省略、1份新增。
- 项目数据台账15份文件校验通过。
- 暂存候选树REUSE许可检查通过，1330份文件均有版权和许可信息。
- Gitleaks 8.30.0对暂存候选树和现有Git历史扫描通过，未发现凭据泄露；扫描工具的官方发布包校验和已核验。
- Quickstart的3项回放完成，数值较旧基线变化已定位到每层通信启动项的重复计时。
- NCCL的35个公开扫描点，与此前保存基线的指标及逐节点耗时一致。
- 超节点案例的8项完整serving回放完成；先validator后sim，共完成81,920个请求。输入文件哈希、输出长度及完成时间检查通过。
- 154项运行时形状检查及真实生产图的25次查询规范化记录确认：global batch512、ADP32在核心和补充后端均为每卡16，不再缩为1。

各实验原始日志、测量记录和机器路径保留在本地，不随本提交公开。历史发布检查文档的本机路径采用占位符导出，原件保留在本地忽略目录；历史结果不代表当前提交的CI结果。

## 目标仓库合并验证

合入 `tyn513/MServerSim` 原有 Gem5 后端、案例及子模块引用，保留本地路径边界检查和统一 `source_mode` 返回字段。合并后重新运行108项单元测试和16项安全及元数据测试，全部通过；未运行依赖Docker的Gem5硬件仿真。以上暂存树许可及凭据扫描记录针对合并前候选版本。

## 案例3结构修复验证

structure_v2保留w8a8_int8表标签并补齐建图枚举兼容；补充Fallback兼容wrapper=1/child=61的新图和wrapper=61/child=61的历史图，两者层数均只计一次。111项单元测试、16项安全及元数据测试通过。8个正式输入通过validator，D32和D48各完成一个请求、两个输出token的serving smoke，包含实际decode。未修改性能表或通信校正系数。复建和配置路径见sim_projects/supernode/scripts/README.md。

## 补充计时完整性修复

GEMM外推增加逐调用HBM字节下界，MLA跨长度估计纳入step+1，MLA查表先匹配内核/KV精度/设备/版本，默认严格拒绝不一致。案例3timing_fixes_v3配置显式选择历史表兼容模式并记录估计来源。123项单元测试及16项安全/元数据测试通过，8个正式输入validator通过，D32/D48各完成一次包含decode的单请求、两token smoke。此验证不包含8组完整性能重跑。

## 已知限制

- 当前性能预测与端到端实测仍有偏差，不能称为已校准的硬件复现。
- 通用通信启动/带宽修正对小消息EP32/48缺少独立验证；数值没有为贴近整机结果重新调节。
- 原始MoE内核表与EP接收布局、共享专家融合方式的适配仍需核实。
- 补充MLA表的内核/硬件元数据与实际执行环境尚未完整对齐。
- 此次历史验证使用案例3重建图：3Dense+58MoE、decode投影K16384；已通过8项validator和两个包含decode的单请求smoke，当时未重跑8项完整serving。当前配置与重放入口见[案例 3 说明](../sim_projects/supernode/scripts/README.md)。
- 默认CLI以外的上游可选功能及Gem5运行环境边界见SECURITY.md和RELEASE.md。

## MComm自动结果缓存

MComm adapter新增默认启用的完整请求结果缓存，支持有界内存LRU及跨进程持久化。缓存指纹包含完整通信计划、规模、拓扑内容、源码/运行库版本及修正参数；独立single-collective结果缓存后再乘本次层数，原始时延公式未变。13项新增测试覆盖内存/磁盘命中、线程和多进程去重、真实两卡通信一致性、参数/拓扑/版本失效、损坏与写入失败及旧公式来源隔离。完整单元测试136项、安全/元数据测试16项通过。该轮未重跑8组场景。

案例 3 的完整运行记录和性能指标保留在本地。

## INT8通信位宽回归修复与受控验证

发现新图w8a8_int8在MComm旧推断中回退为2字节，已补齐INT8别名及显式wire字段解析，旧时长缓存版本升至v4，自动缓存由源码指纹失效。137项根目录测试及16项安全/元数据测试通过。详细验证记录内部留存。


## 2026-11-19：移除旧MComm时延查表

删除显式时延表的读取、写回、请求字段和旁路分支，通信仅保留正式自动结果缓存。删除supernode与supernode_gem5旧缓存目录（5122个JSON，约16.2 MB）和两个生成脚本；4份旧generation负载移除配置，README、技能文档及当前数据台账同步更新。历史仿真结果与发布验证快照保留为历史证据。未调整protocol/alpha、逐层重复通信或计算模型。

验证：136项模型测试通过（含12项自动缓存测试，覆盖真实微型MComm缓存/非缓存结果一致、并发复用与失效）；4套修改输入通过显式validator；当前14项数据台账逐项SHA256验证通过；上游源码provenance验证通过。未重跑整批serving，最新structure_v2任务原本未启用旧查表，本次删除不改变其计时公式。清理及输入校验记录内部留存。


## 2026-11-20：折叠多层通信固定项仅计一次

已验证的参数为protocol=0.160144 ms与alpha=1.368468，多层累计时不再重复固定开销。按该口径，保留单次collective的流量仿真与缓存，在外层将公式改为repeats*(single_ms-protocol)+min(repeats,1)*protocol。单层不变，零次数为零，fractional PP分摊保留比例，未应用校正的KV传输仍只乘重复次数。结果额外记录total_protocol_duration_ms和protocol_application_count，原duration_correction仍描述单次缓存结果。58层Dispatch+Combine固定项由18.576704 ms改为0.320288 ms。未将此改动冒充实际重叠建模。

## 2026-11-20：DS-R1扫描中的TP分组映射

96项扫描首轮8卡8项成功，其余88项因CustomAllReduce收到全副本rank列表而失败（例如16个rank、TP2期望2个）。在MComm adapter内将完整TP*ADP池拆为并发的TP子组，并将全局x分摊到最繁忙ADP组；明确TP组的旧调用保持原样。新增3项回归测试，全部140项模型测试通过。原始失败日志保留，随后使用同一96项输入启动新的完整execution批次，先检查8卡与16卡/EP1及EP16。未修改输入或校正系数。

## 2026-11-20：修复Attention TP字段的重复ADP除法

本轮修正 TP 字段。core的reference runtime不再将实际TP除ADP；注入attention_tp_size直接使用tp_size，默认Attention池宽度按TP*ADP计算；exporter中的同类上下文推导也同步修正。Native live原生MoEDispatch原本正确，通过真实原生算子构图与正式JSON序列化/回放的边界对照确认一致，无需更改上游实现。

新增4项回归测试，覆盖64个native-live/JSON子场景（TP1/2/4/8/16/32/64，ADP8及ADP1，EP1/8，context/generation，dispatch/combine）、默认池宽度、嵌套Fallback/Overlap，以及analytical入口和live session失败后的reference回退。144项模型测试全部通过。测试不需要硬件或完整性能数据库。

没有修改通信分组算法、消息量公式、FP8/FP4精度、protocol/alpha或固定项累计方式。TP字段修复会改变使用该字段的既有分支选择，是预期行为；EP分组与TP重复流量问题仍待单独修复。本轮未重跑87项性能扫描，历史结果不更新。注意先前96项跑通所需的CustomAllReduce分组修复是本轮之前的独立修改，仍在当前工作区，未与本轮字段修复混为一项。

## 2026-11-21: scoped DeepSeek ETP1 token ownership

- Backed up the complete pre-change versions, including existing uncommitted
  fixes, before editing. Historical sweep inputs/results are preserved.
- PP1, Attention TP>1/DP>1, EP=TP*DP and MoETP1 now uses an unfused correctness
  baseline: attention partial-sum AllReduce before norm/router, unique token
  owners for EP dispatch, inverse combine, shared-expert AllReduce, and routed
  output AllGather. BF16 TP conversion traffic and all repeated layer costs are
  charged; alpha/protocol coefficients are unchanged.
- Ragged owner counts conserve exact global tokens; scoped MoE compute uses
  exact global counts rather than ceil(B/DP)*DP. Native AIC/supplement/Analytical
  query contracts and live/JSON requests are tested together.
- Other EP/ETP, PP, TP1/DP1 and WideEP layouts retain their prior behavior.
  In particular the general EP grouping issue is not claimed fixed. The new
  baseline models uniform expert-target traffic, not a measured fused dispatcher.
- Two validated 16-GPU, 17-request serving smoke tests completed on the existing
  GB300 and MI355X topologies (ISL800/OSL33). These are bounded correctness checks,
  not replacements for the historical 87-task benchmark or MLPerf comparisons.


## Ordinary serving timing inputs (2026-11-23)

The ordinary Decode KV-progress change from November22
has been reverted. Ordinary colocated, shared-PD and replica scheduling again
queries Decode with batch/tokens[/pool], leaving kv_length=None. Replay uses the
initial ISL and a three-part cache key (pool,batch,tokens), as before that change.
This restores the historical fixed-context approximation; it is not a new claim
of variable-length accuracy. The pre-existing memory-aware scheduler still
passes KV progression; its timing/capacity behavior is unchanged.

The real Prefill-batch fix is retained: all ordinary modes pass len(batch) to
prefill_service_time(..., actual_batch_size=...). Replica pool indices remain
independent. Structured Serving Timing trace now explicitly labels ordinary
Decode fixed_initial_context versus memory_scheduler_progress and records the
corresponding three- or four-part cache key. Profile queries and actual execution
remain separate. No backend formula, precision or communication coefficient changed.

Historical rerun diagnostics, regression records and backups for cases 1–3 are retained internally.
