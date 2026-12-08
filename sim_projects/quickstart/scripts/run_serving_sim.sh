#!/usr/bin/env bash
# 案例 2：P/D serving 回放（先校验四个输入，再运行仿真）。
# 结果写入 sim_projects/quickstart/outputs/simulation_results/<timestamp>__<case>/data/：
#   serving_simulation.json（TTFT / TPOT / 吞吐）、serving_simulation.log、manifest.json
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

INPUTS="sim_projects/quickstart/inputs"

./MServerSim -m src.validation.validate_simulation_inputs \
  --serving-config "$INPUTS/serving_configs/Qwen__Qwen3-32B_h200_sxm_serving_config.json" \
  --context-reference-json "$INPUTS/workload_configs/Qwen__Qwen3-32B_context_ops.json" \
  --generation-reference-json "$INPUTS/workload_configs/Qwen__Qwen3-32B_generation_ops.json" \
  --topology-config "$INPUTS/topology_configs/Qwen__Qwen3-32B_h200_sxm_minimal_topology.json" \
  --simulation-config "$INPUTS/simulation_config.json"

./MServerSim sim \
  --serving-config "$INPUTS/serving_configs/Qwen__Qwen3-32B_h200_sxm_serving_config.json" \
  --context-reference-json "$INPUTS/workload_configs/Qwen__Qwen3-32B_context_ops.json" \
  --generation-reference-json "$INPUTS/workload_configs/Qwen__Qwen3-32B_generation_ops.json" \
  --topology-config "$INPUTS/topology_configs/Qwen__Qwen3-32B_h200_sxm_minimal_topology.json" \
  --simulation-config "$INPUTS/simulation_config.json"
