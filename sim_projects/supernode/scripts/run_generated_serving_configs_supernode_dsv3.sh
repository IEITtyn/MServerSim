#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"

max_parallel="${MSERVER_SIM_PARALLELISM:-4}"
if ! [[ "$max_parallel" =~ ^[1-9][0-9]*$ ]]; then
  echo "MSERVER_SIM_PARALLELISM must be a positive integer, got: $max_parallel" >&2
  exit 2
fi

# Keep every parallel script invocation self-contained.  The individual
# scenario outputs, execution logs, simulation summary, and lookup tables all
# belong to this one batch directory.
batch_id="$(date +%Y%m%d-%H%M%S)__deepseek_v3_supernode_dsv3"
result_root="sim_projects/supernode/outputs/simulation_results/$batch_id"
log_dir="$result_root/parallel_logs"
mkdir -p "$log_dir"

running_pids=()
failed=0

wait_one() {
  local pid="$1"
  if ! wait "$pid"; then
    failed=1
  fi
}

run_sim() {
  local label="$1"
  shift
  echo "[launch] $label"
  MSERVER_SIM_OUTPUT_ROOT="$repo_root/$result_root" \
  MSERVER_SIM_RUN_ID="$label" \
  "$@" >"$log_dir/${label}.log" 2>&1 &
  running_pids+=("$!")

  if (( ${#running_pids[@]} >= max_parallel )); then
    wait_one "${running_pids[0]}"
    running_pids=("${running_pids[@]:1}")
  fi
}

# 2P1D: two 16-GPU Prefill pools and one 32-GPU Decode pool.
run_sim deepseek_v3_supernode_2p1d_p16_d32_inflight_512 \
  ./MServerSim sim --serving-config sim_projects/supernode/inputs/serving_configs/deepseek_v3_supernode_2p1d_p16_d32_inflight_512.json --context-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_context_ops_p16_d32.json --generation-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_generation_ops_p16_d32.json --topology-config sim_projects/supernode/inputs/topology_configs/example_supernode_64gpu.json --simulation-config sim_projects/supernode/inputs/simulation_config.json
run_sim deepseek_v3_supernode_2p1d_p16_d32_inflight_768 \
  ./MServerSim sim --serving-config sim_projects/supernode/inputs/serving_configs/deepseek_v3_supernode_2p1d_p16_d32_inflight_768.json --context-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_context_ops_p16_d32.json --generation-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_generation_ops_p16_d32.json --topology-config sim_projects/supernode/inputs/topology_configs/example_supernode_64gpu.json --simulation-config sim_projects/supernode/inputs/simulation_config.json
run_sim deepseek_v3_supernode_2p1d_p16_d32_inflight_1024 \
  ./MServerSim sim --serving-config sim_projects/supernode/inputs/serving_configs/deepseek_v3_supernode_2p1d_p16_d32_inflight_1024.json --context-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_context_ops_p16_d32.json --generation-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_generation_ops_p16_d32.json --topology-config sim_projects/supernode/inputs/topology_configs/example_supernode_64gpu.json --simulation-config sim_projects/supernode/inputs/simulation_config.json

# 1P1D: one 16-GPU Prefill pool and one 48-GPU Decode pool.
run_sim deepseek_v3_supernode_1p1d_p16_d48_inflight_512 \
  ./MServerSim sim --serving-config sim_projects/supernode/inputs/serving_configs/deepseek_v3_supernode_1p1d_p16_d48_inflight_512.json --context-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_context_ops_p16_d48.json --generation-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_generation_ops_p16_d48.json --topology-config sim_projects/supernode/inputs/topology_configs/example_supernode_64gpu.json --simulation-config sim_projects/supernode/inputs/simulation_config.json
run_sim deepseek_v3_supernode_1p1d_p16_d48_inflight_768 \
  ./MServerSim sim --serving-config sim_projects/supernode/inputs/serving_configs/deepseek_v3_supernode_1p1d_p16_d48_inflight_768.json --context-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_context_ops_p16_d48.json --generation-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_generation_ops_p16_d48.json --topology-config sim_projects/supernode/inputs/topology_configs/example_supernode_64gpu.json --simulation-config sim_projects/supernode/inputs/simulation_config.json
run_sim deepseek_v3_supernode_1p1d_p16_d48_inflight_1024 \
  ./MServerSim sim --serving-config sim_projects/supernode/inputs/serving_configs/deepseek_v3_supernode_1p1d_p16_d48_inflight_1024.json --context-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_context_ops_p16_d48.json --generation-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_generation_ops_p16_d48.json --topology-config sim_projects/supernode/inputs/topology_configs/example_supernode_64gpu.json --simulation-config sim_projects/supernode/inputs/simulation_config.json
run_sim deepseek_v3_supernode_1p1d_p16_d48_inflight_1280 \
  ./MServerSim sim --serving-config sim_projects/supernode/inputs/serving_configs/deepseek_v3_supernode_1p1d_p16_d48_inflight_1280.json --context-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_context_ops_p16_d48.json --generation-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_generation_ops_p16_d48.json --topology-config sim_projects/supernode/inputs/topology_configs/example_supernode_64gpu.json --simulation-config sim_projects/supernode/inputs/simulation_config.json
run_sim deepseek_v3_supernode_1p1d_p16_d48_inflight_1536 \
  ./MServerSim sim --serving-config sim_projects/supernode/inputs/serving_configs/deepseek_v3_supernode_1p1d_p16_d48_inflight_1536.json --context-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_context_ops_p16_d48.json --generation-reference-json sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_generation_ops_p16_d48.json --topology-config sim_projects/supernode/inputs/topology_configs/example_supernode_64gpu.json --simulation-config sim_projects/supernode/inputs/simulation_config.json

for pid in "${running_pids[@]}"; do
  wait_one "$pid"
done

if (( failed != 0 )); then
  echo "One or more simulations failed; inspect logs under $log_dir" >&2
  exit 1
fi

summary_csv="$result_root/deepseek_v3_supernode_dsv3_simulation_summary.csv"
summary_json="$result_root/deepseek_v3_supernode_dsv3_simulation_summary.json"
# A non-zero exit means at least one scenario result was missing or invalid.
# Keep going so the lookup tables are still exported for inspection.
summary_incomplete=0
if ! ./MServerSim sim_projects/supernode/scripts/summarize_simulation_results.py \
  --input-dir "$result_root" \
  --output-csv "$summary_csv" \
  --output-json "$summary_json"; then
  echo "Warning: some scenarios have incomplete results; see $summary_csv" >&2
  summary_incomplete=1
fi

lookup_tables_dir="$result_root/operator_lookup_tables"
./MServerSim sim_projects/supernode/scripts/export_operator_lookup_tables.py \
  --input-dir "$result_root" \
  --pattern '*/operator_lookup_report.csv' \
  --pattern '*/data/operator_lookup_report.csv' \
  --output-dir "$lookup_tables_dir"
lookup_summary_csv="$lookup_tables_dir/lookup_summary.csv"

echo "Batch results: $result_root"
echo "Summary CSV: $summary_csv"
echo "Summary JSON: $summary_json"
echo "Operator lookup summary: $lookup_summary_csv"
echo "Operator lookup tables: $lookup_tables_dir"
if (( summary_incomplete != 0 )); then
  # Lookup tables were still exported above for inspection, but the batch is
  # not usable as a result: report failure through the exit code.
  echo "Warning: summary contains incomplete scenarios; see $summary_csv" >&2
  exit 1
fi
echo "All simulations completed with parallelism=$max_parallel"
