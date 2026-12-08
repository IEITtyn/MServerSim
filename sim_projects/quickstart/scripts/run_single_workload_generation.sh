#!/usr/bin/env bash
# 案例 4：单 workload 回放 —— generation（decode）workload。
# 按 simulation_config.json 的 osl 与 generation_stride 展开 decode 批次（88 tokens、stride 32 → 3 个批次）。
# 结果写入 sim_projects/quickstart/outputs/simulation_results/<timestamp>__<case>/data/：
#   Qwen__Qwen3-32B_generation_ops_simulation.json、simulation.log、manifest.json
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

INPUTS="sim_projects/quickstart/inputs"

./MServerSim sim \
  --workload-json "$INPUTS/workload_configs/Qwen__Qwen3-32B_generation_ops.json" \
  --topology-config "$INPUTS/topology_configs/Qwen__Qwen3-32B_h200_sxm_minimal_topology.json" \
  --simulation-config "$INPUTS/simulation_config.json"
