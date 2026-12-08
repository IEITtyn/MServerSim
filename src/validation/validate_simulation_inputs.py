#!/usr/bin/env python3
"""Validate the JSON artifacts required by a serving ``MServerSim sim`` run."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def validate_analytical_calibration_config(config: dict[str, Any], errors: list[str]) -> None:
    if "analytical_use_calibration" in config and not isinstance(config["analytical_use_calibration"], bool):
        errors.append("simulation_config.analytical_use_calibration must be a boolean")
    path = config.get("analytical_calibration_path")
    if path is None:
        return
    if not isinstance(path, str) or not path.strip():
        errors.append("simulation_config.analytical_calibration_path must be a non-empty path")
        return
    try:
        table = load_json(Path(path).expanduser())
        if not isinstance(table.get("profiles"), dict):
            errors.append("analytical calibration table must contain a profiles object")
    except ValueError as error:
        errors.append(str(error))


def find_sim_projects_root() -> Path:
    """Locate the repository's ``sim_projects/`` by walking up from this module."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "sim_projects"
        if candidate.is_dir():
            return candidate
    raise ValueError("cannot locate sim_projects/ above src/validation/")


def parallelism(payload: dict[str, Any]) -> dict[str, int | None]:
    config = payload.get("model_config") or {}
    if not isinstance(config, dict):
        raise ValueError("workload model_config must be an object")
    keys = ("tp_size", "pp_size", "attention_dp_size", "moe_tp_size", "moe_ep_size")
    result: dict[str, int | None] = {}
    for key in keys:
        value = config.get(key)
        if value is None:
            result[key] = None
            continue
        try:
            number = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"model_config.{key} must be a positive integer") from exc
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError(f"model_config.{key} must be a positive integer")
        if number < 1:
            raise ValueError(f"model_config.{key} must be positive")
        result[key] = number
    return result


def required_gpus(config: dict[str, int | None]) -> int:
    tp_size = config["tp_size"] or 1
    pp_size = config["pp_size"] or 1
    attention_dp_size = config["attention_dp_size"] or 1
    attention_width = tp_size * attention_dp_size
    moe_tp_size = config["moe_tp_size"] or attention_width
    moe_ep_size = config["moe_ep_size"] or 1
    moe_width = moe_tp_size * moe_ep_size
    if moe_width != attention_width:
        raise ValueError(
            f"parallel width mismatch: TP={tp_size} x Attention-DP={attention_dp_size} "
            f"is {attention_width}, but MoE-TP={moe_tp_size} x MoE-EP={moe_ep_size} "
            f"is {moe_width}"
        )
    return max(attention_width, moe_width) * pp_size


def validate_pool_group(
    name: str,
    pools: Any,
    needed: int,
    topology_device_count: int,
    errors: list[str],
    automatic: bool = False,
) -> None:
    if not isinstance(pools, list) or not pools:
        errors.append(f"deployment.{name} must be a non-empty array")
        return
    for index, pool in enumerate(pools):
        if not isinstance(pool, dict):
            errors.append(f"deployment.{name}[{index}] must be an object")
            continue
        gpu_ids = pool.get("gpu_ids")
        if not isinstance(gpu_ids, list) or len(gpu_ids) < needed:
            errors.append(f"deployment.{name}[{index}].gpu_ids needs at least {needed} entries")
        elif (
            any(isinstance(gpu_id, bool) or not isinstance(gpu_id, int) for gpu_id in gpu_ids)
            or any(gpu_id < 0 or gpu_id >= topology_device_count for gpu_id in gpu_ids)
        ):
            errors.append(
                f"deployment.{name}[{index}].gpu_ids must use zero-based ranks "
                f"in [0, {topology_device_count - 1}]"
            )
        elif len(set(gpu_ids)) != len(gpu_ids):
            errors.append(f"deployment.{name}[{index}].gpu_ids must not contain duplicates")
        value = pool.get("batch_size")
        if automatic and value in (None, "auto"):
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            errors.append(f"deployment.{name}[{index}].batch_size must be a positive integer")


def validate_single_workload(workload: dict[str, Any], topology: dict[str, Any], errors: list[str]) -> None:
    if not isinstance(workload.get("model_name"), str) or not workload["model_name"].strip():
        errors.append("workload.model_name must be a non-empty string")
    if workload.get("phase") not in {"context", "generation", "full"}:
        errors.append("workload.phase must be 'context', 'generation', or 'full'")
    ops = workload.get("ops_template")
    if not isinstance(ops, list) or not ops:
        errors.append("workload.ops_template must be a non-empty array")
    try:
        parallelism(workload)
    except ValueError as exc:
        errors.append(str(exc))
    nodes = topology.get("nodes")
    links = topology.get("links")
    if not isinstance(nodes, list) or not isinstance(links, list):
        errors.append("topology must contain nodes and links arrays")
    elif not any(isinstance(node, dict) and str(node.get("role", "")).lower() == "compute_device" for node in nodes):
        errors.append("topology must contain at least one compute_device node")


def validate_supplement_config(config: dict, errors: list[str]) -> None:
    policy = config.get("supplement_mla_match_policy", "strict")
    if not isinstance(policy, str) or policy not in {"strict", "compatible"}:
        errors.append("simulation_config.supplement_mla_match_policy must be strict or compatible")
    for field in ("mla_device", "mla_version"):
        if field in config and (not isinstance(config[field], str) or not config[field].strip()):
            errors.append(f"simulation_config.{field} must be a non-empty string")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("serving", "single-workload"), default="serving")
    parser.add_argument("--workload-json", type=Path)
    parser.add_argument("--serving-config", type=Path)
    parser.add_argument("--context-reference-json", type=Path)
    parser.add_argument("--generation-reference-json", type=Path)
    parser.add_argument("--topology-config", type=Path)
    parser.add_argument("--simulation-config", type=Path)
    args = parser.parse_args()

    if args.mode == "single-workload":
        required = {"workload-json": args.workload_json, "topology-config": args.topology_config, "simulation-config": args.simulation_config}
        missing = [name for name, value in required.items() if value is None]
        if missing:
            print(f"INVALID: single-workload mode requires {', '.join('--' + name for name in missing)}", file=sys.stderr)
            return 2
        paths = {name: value.expanduser().resolve() for name, value in required.items()}
        try:
            input_root = find_sim_projects_root()
            run_ids = set()
            for name, path in paths.items():
                if not path.is_file():
                    raise ValueError(f"{name} does not exist: {path}")
                relative = path.relative_to(input_root)
                if len(relative.parts) < 3:
                    raise ValueError(f"{name} must be under sim_projects/<run-id>/inputs/: {path}")
                run_ids.add(relative.parts[0])
            if len(run_ids) != 1:
                raise ValueError(f"all single-workload inputs must use one sim_projects/<run-id>; found {sorted(run_ids)}")
            workload = load_json(paths["workload-json"])
            topology = load_json(paths["topology-config"])
            simulation_config = load_json(paths["simulation-config"])
        except (ValueError, OSError) as exc:
            print(f"INVALID: {exc}", file=sys.stderr)
            return 2
        errors: list[str] = []
        validate_analytical_calibration_config(simulation_config, errors)
        validate_supplement_config(simulation_config, errors)
        validate_single_workload(workload, topology, errors)
        compute = simulation_config.get("compute_simulator")
        communication = simulation_config.get("communication_simulator")
        if not isinstance(compute, str) or compute.lower() not in {"aiconfigurator", "analytical", "gem5"}:
            errors.append("simulation_config.compute_simulator must be one of aiconfigurator, analytical, Gem5")
        if not isinstance(communication, str) or communication.lower() not in {"mcomm", "aiconfigurator", "analytical"}:
            errors.append("simulation_config.communication_simulator must be one of MComm, aiconfigurator, analytical")
        from src.utils.concurrency.core import resolve_memory_policy
        try:
            if resolve_memory_policy(simulation_config) is not None:
                errors.append("memory_simulator requires serving mode; single-workload replay has no request scheduler")
        except ValueError as exc:
            errors.append(str(exc))
        stride = simulation_config.get("generation_stride", 32)
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
            errors.append("simulation_config.generation_stride must be a positive integer")
        if errors:
            print("INVALID:", file=sys.stderr)
            print("\n".join(f"- {error}" for error in errors), file=sys.stderr)
            return 2
        print(json.dumps({"status": "valid", "mode": "single-workload", "model": workload["model_name"], "topology_nodes": len(topology["nodes"])}, ensure_ascii=False, indent=2))
        return 0

    required = {"serving-config": args.serving_config, "context-reference-json": args.context_reference_json, "generation-reference-json": args.generation_reference_json, "topology-config": args.topology_config, "simulation-config": args.simulation_config}
    missing = [name for name, value in required.items() if value is None]
    if missing:
        print(f"INVALID: serving mode requires {', '.join('--' + name for name in missing)}", file=sys.stderr)
        return 2

    errors: list[str] = []
    try:
        paths = {
            "serving-config": args.serving_config.expanduser().resolve(),
            "context-reference-json": args.context_reference_json.expanduser().resolve(),
            "generation-reference-json": args.generation_reference_json.expanduser().resolve(),
            "topology-config": args.topology_config.expanduser().resolve(),
            "simulation-config": args.simulation_config.expanduser().resolve(),
        }
        missing = [f"{name} does not exist: {path}" for name, path in paths.items() if not path.is_file()]
        if missing:
            raise ValueError("; ".join(missing))
        input_root = find_sim_projects_root()
        run_ids = set()
        for name, path in paths.items():
            try:
                relative = path.relative_to(input_root)
            except ValueError as exc:
                raise ValueError(f"{name} must be under {input_root}: {path}") from exc
            if len(relative.parts) < 3:
                raise ValueError(f"{name} must be under sim_projects/<run-id>/inputs/: {path}")
            run_ids.add(relative.parts[0])
        if len(run_ids) != 1:
            raise ValueError(f"all serving inputs must use one sim_projects/<run-id>; found {sorted(run_ids)}")

        serving = load_json(paths["serving-config"])
        context = load_json(paths["context-reference-json"])
        generation = load_json(paths["generation-reference-json"])
        topology = load_json(paths["topology-config"])
        simulation_config = load_json(paths["simulation-config"])
        context_parallelism = parallelism(context)
        generation_parallelism = parallelism(generation)
    except ValueError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2

    validate_analytical_calibration_config(simulation_config, errors)
    validate_supplement_config(simulation_config, errors)
    supported_compute = {"aiconfigurator", "analytical", "gem5"}
    supported_communication = {"mcomm", "aiconfigurator", "analytical"}
    compute = simulation_config.get("compute_simulator")
    communication = simulation_config.get("communication_simulator")
    if not isinstance(compute, str) or compute.lower() not in supported_compute:
        errors.append("simulation_config.compute_simulator must be one of aiconfigurator, analytical, Gem5")
    if not isinstance(communication, str) or communication.lower() not in supported_communication:
        errors.append("simulation_config.communication_simulator must be one of MComm, aiconfigurator, analytical")
    stride = simulation_config.get("generation_stride", 32)
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        errors.append("simulation_config.generation_stride must be a positive integer")

    for label, payload in (("context", context), ("generation", generation)):
        if not payload.get("model_name"):
            errors.append(f"{label} workload is missing model_name")
        if not isinstance(payload.get("ops_template"), list):
            errors.append(f"{label} workload is missing ops_template array")

    if context.get("backend") is not None and generation.get("backend") is not None:
        if context["backend"] != generation["backend"]:
            errors.append("workload mismatch: backend differs between context and generation")

    deployment = serving.get("deployment")
    profile = serving.get("request_profile")
    if not isinstance(deployment, dict):
        errors.append("serving config deployment must be an object")
        deployment = {}
    if not isinstance(profile, dict):
        errors.append("serving config request_profile must be an object")
        profile = {}
    from src.utils.concurrency.core import resolve_memory_policy
    memory_policy = None
    try:
        memory_policy = resolve_memory_policy(simulation_config)
    except ValueError as exc:
        errors.append(str(exc))
    if "memory_policy" in serving or "memory_simulator" in serving:
        errors.append("Move memory_simulator and memory_policy from serving config to simulation_config.json")
    automatic = memory_policy is not None
    for key in ("isl", "osl", "num_requests", "max_inflight_requests"):
        if automatic and key == "max_inflight_requests" and profile.get(key) in (None, "auto"):
            continue
        if not isinstance(profile.get(key), int) or profile[key] < 1:
            errors.append(f"request_profile.{key} must be a positive integer")
    arrival = profile.get("arrival")
    if not isinstance(arrival, dict):
        errors.append("request_profile.arrival must be an object")
    elif arrival.get("mode") == "fixed_qps":
        qps = arrival.get("qps")
        if isinstance(qps, bool):
            errors.append("request_profile.arrival.qps must be a finite positive number for fixed_qps")
        else:
            try:
                valid_qps = math.isfinite(float(qps)) and float(qps) > 0
            except (TypeError, ValueError):
                valid_qps = False
            if not valid_qps:
                errors.append("request_profile.arrival.qps must be a finite positive number for fixed_qps")
    elif arrival.get("mode") != "burst":
        errors.append("request_profile.arrival.mode must be 'burst' or 'fixed_qps'")

    topology_device_count = sum(
        1
        for node in list(topology.get("nodes") or [])
        if isinstance(node, dict) and str(node.get("role", "")).lower() == "compute_device"
    )
    if topology_device_count < 1:
        errors.append("topology must contain at least one compute_device node")
    validate_pool_group(
        "prefill_pools", deployment.get("prefill_pools"), required_gpus(context_parallelism),
        topology_device_count, errors,
        automatic=automatic,
    )
    validate_pool_group(
        "decode_pools", deployment.get("decode_pools"), required_gpus(generation_parallelism),
        topology_device_count, errors,
        automatic=automatic,
    )
    if not isinstance(topology.get("nodes"), list) or not isinstance(topology.get("links"), list):
        errors.append("topology must contain nodes and links arrays")

    if automatic and not errors:
        # Opt-in capacity mode needs a valid memory layout and enough room for
        # one complete request, not just syntactically valid batch fields.
        from src.utils.concurrency.core import load_serving_config, build_capacity_budgets
        try:
            resolved = load_serving_config(paths["serving-config"],
                context_reference_json=str(paths["context-reference-json"]),
                generation_reference_json=str(paths["generation-reference-json"]),
                topology_config=str(paths["topology-config"]),
                simulation_config=simulation_config)
            budgets = build_capacity_budgets(resolved, context, generation)
            for index, budget in enumerate(budgets):
                # Local request IDs rotate across Attention-DP groups. Testing
                # only ID 0 misses smaller devices in every other group.
                local_requests = len(range(index, resolved.request_profile.num_requests, len(budgets)))
                placements = min(local_requests, math.lcm(budget.prefill.dp, budget.decode.dp))
                for request_id in range(placements):
                    if not budget.can_admit([request_id]):
                        errors.append(f"memory_policy: one complete request plus workspace does not fit "
                                      f"replica {index}, DP placement {request_id}")
        except (ValueError, TypeError, KeyError) as exc:
            errors.append(f"memory_policy: {exc}")

    if errors:
        print("INVALID:", file=sys.stderr)
        print("\n".join(f"- {error}" for error in errors), file=sys.stderr)
        return 2
    print(json.dumps({
        "status": "valid",
        "model": context["model_name"],
        "context_parallelism": context_parallelism,
        "generation_parallelism": generation_parallelism,
        "topology_nodes": len(topology["nodes"]),
        "topology_links": len(topology["links"]),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
