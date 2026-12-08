#!/usr/bin/env bash
# 案例 3：单 workload 回放 —— context（prefill）workload。
# `sim` 会自动运行 single-workload validator，无需单独调用校验脚本。
# 结果写入 sim_projects/quickstart/outputs/simulation_results/<timestamp>__<case>/data/：
#   Qwen__Qwen3-32B_context_ops_simulation.json、simulation.log、manifest.json
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

INPUTS="sim_projects/quickstart/inputs"

./MServerSim sim \
  --workload-json "$INPUTS/workload_configs/Qwen__Qwen3-32B_context_ops.json" \
  --topology-config "$INPUTS/topology_configs/Qwen__Qwen3-32B_h200_sxm_minimal_topology.json" \
  --simulation-config "$INPUTS/simulation_config.json"
