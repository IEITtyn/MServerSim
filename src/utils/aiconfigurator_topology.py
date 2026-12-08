from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


_REPO_ROOT = Path(__file__).resolve().parents[2]
_AIC_SYSTEMS_DIR = _REPO_ROOT / "simulators" / "aiconfigurator" / "src" / "aiconfigurator" / "systems"


def export_minimal_aiconfigurator_topology(
    *,
    system: str,
    participant_count: int,
    output_path: Path,
    systems_dir: Path | None = None,
) -> Path:
    """Write the smallest GPU topology that preserves AIC's bandwidth tiers.

    AIC selects communication bandwidth from the system YAML using only the
    participant count and ``num_gpus_per_node``. The generated graph represents
    that abstraction directly: GPU pairs within one node use ``intra_node_bw``;
    pairs across nodes use ``inter_node_bw``. It is intentionally not a
    board-level physical topology.
    """
    system_name = str(system).strip()
    if not system_name:
        raise ValueError("system must be non-empty")

    spec_path = (systems_dir or _AIC_SYSTEMS_DIR) / f"{system_name}.yaml"
    if not spec_path.is_file():
        raise FileNotFoundError(f"AIConfigurator system spec not found: {spec_path}")

    payload = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("node"), dict):
        raise ValueError(f"Invalid AIConfigurator system spec: {spec_path}")
    node_spec = dict(payload["node"])

    gpus_per_node = _positive_int(node_spec.get("num_gpus_per_node"), "num_gpus_per_node")
    intra_node_bw_bps = _positive_float(node_spec.get("intra_node_bw"), "intra_node_bw") * 8.0
    inter_node_bw_bps = _positive_float(node_spec.get("inter_node_bw"), "inter_node_bw") * 8.0
    latency_ns = _nonnegative_float(node_spec.get("p2p_latency", 0.0), "p2p_latency") * 1_000_000_000.0
    gpu_count = max(int(participant_count), 1)

    nodes = []
    for rank in range(gpu_count):
        node_index = rank // gpus_per_node
        gpu_index = rank % gpus_per_node
        nodes.append(
            {
                "id": f"gpu-{node_index}-{gpu_index}",
                "role": "compute_device",
                "is_compute_device": True,
                "board": f"node_{node_index}",
                "layer": "gpu",
                "gpu_type": system_name,
                "rank": rank,
            }
        )

    links = []
    for left_rank in range(gpu_count):
        for right_rank in range(left_rank + 1, gpu_count):
            left_node = left_rank // gpus_per_node
            right_node = right_rank // gpus_per_node
            intra_node = left_node == right_node
            links.append(
                {
                    "source": nodes[left_rank]["id"],
                    "target": nodes[right_rank]["id"],
                    "link_type": "intra_node" if intra_node else "inter_node",
                    "latency_ns": latency_ns,
                    "bandwidth_bps": intra_node_bw_bps if intra_node else inter_node_bw_bps,
                }
            )

    topology = {
        "gpu_type": system_name,
        "topology_config": {
            "node_defaults": {"gpu_type": system_name},
            "link_defaults": {
                "intra_node": {"latency_ns": latency_ns, "bandwidth_bps": intra_node_bw_bps},
                "inter_node": {"latency_ns": latency_ns, "bandwidth_bps": inter_node_bw_bps},
            },
        },
        "graph": {
            "name": f"{system_name}_minimal_topology",
            "participant_count": gpu_count,
            "gpus_per_node": gpus_per_node,
        },
        "nodes": nodes,
        "links": links,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(topology, indent=2), encoding="utf-8")
    return output_path


def export_single_switch_aiconfigurator_topology(
    *,
    system: str,
    participant_count: int,
    output_path: Path,
    systems_dir: Path | None = None,
) -> Path:
    """Write a physical single-switch topology for a small GPU group.

    Each GPU connects only to ``switch-0``. The switch carries explicit
    collective-offload capability flags, currently disabled by default. The
    GPU-to-switch latency is half of AIC's node-local GPU-to-GPU latency so an
    endpoint-to-endpoint path preserves the original latency tier.
    """
    system_name = str(system).strip()
    if not system_name:
        raise ValueError("system must be non-empty")

    spec_path = (systems_dir or _AIC_SYSTEMS_DIR) / f"{system_name}.yaml"
    if not spec_path.is_file():
        raise FileNotFoundError(f"AIConfigurator system spec not found: {spec_path}")
    payload = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("node"), dict):
        raise ValueError(f"Invalid AIConfigurator system spec: {spec_path}")
    node_spec = dict(payload["node"])

    gpu_count = _positive_int(participant_count, "participant_count")
    link_bandwidth_bps = _positive_float(node_spec.get("intra_node_bw"), "intra_node_bw") * 8.0
    endpoint_latency_ns = _nonnegative_float(node_spec.get("p2p_latency", 0.0), "p2p_latency") * 1_000_000_000.0
    gpu_to_switch_latency_ns = endpoint_latency_ns / 2.0
    switch_id = "switch-0"

    nodes = [
        {
            "id": switch_id,
            "role": "switch",
            "board": "node_0",
            "layer": "fabric",
            "module_type": "fabric_switch",
            "label": "Single Fabric Switch",
            "hypercast_enabled": False,
            "in_network_compute_enabled": False,
        }
    ]
    nodes.extend(
        {
            "id": f"gpu-0-{rank}",
            "role": "compute_device",
            "is_compute_device": True,
            "board": "node_0",
            "layer": "gpu",
            "gpu_type": system_name,
            "rank": rank,
        }
        for rank in range(gpu_count)
    )
    links = [
        {
            "source": f"gpu-0-{rank}",
            "target": switch_id,
            "link_type": "gpu_to_switch",
            "latency_ns": gpu_to_switch_latency_ns,
            "bandwidth_bps": link_bandwidth_bps,
        }
        for rank in range(gpu_count)
    ]
    topology = {
        "gpu_type": system_name,
        "topology_config": {
            "node_defaults": {"gpu_type": system_name},
            "link_defaults": {
                "gpu_to_switch": {
                    "latency_ns": gpu_to_switch_latency_ns,
                    "bandwidth_bps": link_bandwidth_bps,
                }
            },
        },
        "graph": {
            "name": f"{system_name}_{gpu_count}gpu_single_switch_topology",
            "participant_count": gpu_count,
            "gpus_per_node": gpu_count,
        },
        "nodes": nodes,
        "links": links,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(topology, indent=2), encoding="utf-8")
    return output_path


def export_minimal_serving_config(
    *,
    model_config: dict[str, Any],
    participant_count: int,
    output_path: Path,
) -> Path:
    """Write an editable colocated-serving example for a built workload."""
    gpu_ids = list(range(max(int(participant_count), 1)))
    config = {
        "name": output_path.stem,
        "model": {
            **{
                key: model_config[key]
                for key in ("tp_size", "pp_size", "attention_dp_size", "moe_tp_size", "moe_ep_size")
                if key in model_config
            },
        },
        "request_profile": {
            "isl": 128,
            "osl": 88,
            "beam_width": 1,
            "num_requests": 1,
            "max_inflight_requests": 1,
            "arrival": {"mode": "burst"},
        },
        "deployment": {
            "prefill_pools": [{"name": "prefill_0", "gpu_ids": gpu_ids, "batch_size": 1}],
            "decode_pools": [{"name": "decode_0", "gpu_ids": gpu_ids, "batch_size": 1}],
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return output_path


def _positive_int(value: Any, field_name: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"{field_name} must be positive")
    return parsed


def _positive_float(value: Any, field_name: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise ValueError(f"{field_name} must be positive")
    return parsed


def _nonnegative_float(value: Any, field_name: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise ValueError(f"{field_name} must be non-negative")
    return parsed
