#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"
# Existing cases are immutable; supply a new series to build another version.
series="${1:-rebuild}"
for ep in 32 48; do
  ./MServerSim skills/mserversim-development/scripts/build_project_case.py \
    --project-root sim_projects/supernode --series "$series" --case-id "p16_d$ep" \
    --model-path deepseek-ai/DeepSeek-V3 --backend trtllm \
    --tp-size 1 --pp-size 1 --attention-dp-size "$ep" --moe-tp-size 1 --moe-ep-size "$ep" \
    --context-tp-size 8 --context-pp-size 2 --context-attention-dp-size 1 \
    --context-moe-tp-size 8 --context-moe-ep-size 1 \
    --simulation-config sim_projects/supernode/inputs/simulation_config.json \
    --model-config-overrides "sim_projects/supernode/inputs/workload_configs/deepseek-ai__DeepSeek-V3_context_ops_p16_d${ep}.json"
done
