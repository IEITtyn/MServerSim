from __future__ import annotations

from copy import deepcopy
from typing import Any


def normalize_topology_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Expand topology defaults in a node-link JSON payload.

    The supported top-level schema is:
    - `gpu_type`: default GPU/system type for compute nodes
    - `topology_config.node_defaults.oam_gpu_type`: default OAM GPU model
    - `topology_config.node_defaults.gpu_type`: fallback compute-node type
    - `topology_config.link_defaults.<link_type>.latency_ns`
    - `topology_config.link_defaults.<link_type>.bandwidth_bps`
    - `topology_config.link_defaults.default.*`

    Existing explicit node/link values are preserved. Missing values are filled
    from the configured defaults.
    """
    normalized = deepcopy(payload)
    topology_config = dict(normalized.get("topology_config") or {})
    node_defaults = dict(topology_config.get("node_defaults") or {})
    link_defaults = dict(topology_config.get("link_defaults") or {})

    default_gpu_type = _clean_str(normalized.get("gpu_type")) or _clean_str(node_defaults.get("gpu_type"))
    oam_gpu_type = (
        _clean_str(node_defaults.get("oam_gpu_type"))
        or _clean_str(node_defaults.get("oam_model"))
        or _clean_str(node_defaults.get("oam_gpu_model"))
    )

    if default_gpu_type and not normalized.get("gpu_type"):
        normalized["gpu_type"] = default_gpu_type

    for node in normalized.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        layer = _clean_str(node.get("layer")).lower()
        module_type = _clean_str(node.get("module_type") or node.get("kind")).lower()
        is_oam_node = layer == "oam" or module_type == "oam" or bool(node.get("is_oam"))

        if not _clean_str(node.get("gpu_type")):
            if is_oam_node and oam_gpu_type:
                node["gpu_type"] = oam_gpu_type
            elif default_gpu_type:
                node["gpu_type"] = default_gpu_type

        if node.get("gpu_type") is not None:
            node.setdefault("system", str(node["gpu_type"]))

    for link in normalized.get("links") or []:
        if not isinstance(link, dict):
            continue
        link_type = _clean_str(link.get("link_type")).lower() or "default"
        defaults = dict(link_defaults.get(link_type) or link_defaults.get("default") or {})
        if link.get("latency_ns") is None and defaults.get("latency_ns") is not None:
            link["latency_ns"] = defaults["latency_ns"]
        if link.get("bandwidth_bps") is None and defaults.get("bandwidth_bps") is not None:
            link["bandwidth_bps"] = defaults["bandwidth_bps"]

    return normalized


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()
