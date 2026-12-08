#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from getpass import getuser
from pathlib import Path


# This CLI lives at <repo>/src/cli.py; the user-facing entry point is the
# <repo>/MServerSim launcher, which resolves the venv and execs this file.
REPO_ROOT = Path(__file__).resolve().parents[1]
AIC_DIR = REPO_ROOT / "simulators" / "aiconfigurator"
def _resolve_python_bin() -> Path:
    """Locate the project's Python interpreter.

    Priority: $MSERVERSIM_PYTHON -> conventional virtualenv names under
    REPO_ROOT (myenv, .venv, venv, env) -> the interpreter running this
    script.  This keeps the project runnable no matter what the user named
    their virtualenv.
    """
    override = os.environ.get("MSERVERSIM_PYTHON")
    if override:
        return Path(override)
    for name in ("myenv", ".venv", "venv", "env"):
        candidate = REPO_ROOT / name / "bin" / "python"
        if candidate.exists():
            return candidate
    return Path(sys.executable)


PYTHON_BIN = _resolve_python_bin()

# Simulation child processes are self-contained: they only need these two
# source trees on sys.path.  A host-injected PYTHONPATH is deliberately not
# forwarded, since it can carry sitecustomize hooks (e.g. file-deletion
# guards) that intercept the simulator while it writes its results.
_SIM_PYTHONPATH = os.pathsep.join(
    [str(AIC_DIR / "src"), str(REPO_ROOT / "src")]
)


# Make the project's own source trees importable no matter how this script is
# launched (direct `python src/cli.py`, invoked from a case script, etc.). The
# simulation child processes still receive their sys.path exclusively from
# _SIM_PYTHONPATH above and never inherit a host-injected PYTHONPATH.
for _src in (AIC_DIR / "src", REPO_ROOT / "src"):
    _src_str = str(_src)
    if _src_str not in sys.path:
        sys.path.insert(0, _src_str)


def _safe_run_label(value: str) -> str:
    label = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip(".-")
    if not label:
        raise ValueError("--run-id must contain at least one letter or number")
    return label


def _prepare_build_artifacts(args: list[str]) -> tuple[list[str], dict[str, Path]]:
    """Create one build workspace across inputs and outputs."""
    requested_run_id = _option_value(args, "--run-id")
    cleaned_args = _without_option(args, "--run-id")
    username = os.environ.get("USER") or getuser()
    default_run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}__{username}"
    base_run_id = _safe_run_label(requested_run_id or default_run_id)

    collision_index = 1
    while True:
        run_id = base_run_id if collision_index == 1 else f"{base_run_id}-{collision_index}"
        input_root = REPO_ROOT / "sim_projects" / run_id / "inputs"
        output_root = REPO_ROOT / "sim_projects" / run_id / "outputs"
        if any(path.exists() for path in (input_root, output_root)):
            collision_index += 1
            continue
        break

    paths = {
        "run_id": Path(run_id),
        "input_root": input_root,
        "workload_dir": input_root / "workload_configs",
        "topology_dir": input_root / "topology_configs",
        "serving_dir": input_root / "serving_configs",
        "user_data_dir": input_root / "user_data",
        "output_root": output_root,
        "graph_dir": output_root / "workload_dependency_graphs",
    }
    for key in ("workload_dir", "topology_dir", "serving_dir", "user_data_dir", "graph_dir"):
        paths[key].mkdir(parents=True, exist_ok=True)
    simulation_config_path = input_root / "simulation_config.json"
    simulation_config_path.write_text(
        json.dumps(
            {
                "compute_simulator": "aiconfigurator",
                "communication_simulator": "MComm",
                "memory_simulator": "none",
                "generation_stride": 32,
                "isl": 128,
                "osl": 88,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return cleaned_args, paths


def _option_value(args: list[str], option: str) -> str | None:
    for index, value in enumerate(args[:-1]):
        if value == option:
            return args[index + 1]
    return None


def _without_option(args: list[str], option: str) -> list[str]:
    cleaned: list[str] = []
    index = 0
    while index < len(args):
        if args[index] == option:
            if index + 1 >= len(args):
                raise ValueError(f"{option} requires a path")
            index += 2
            continue
        cleaned.append(args[index])
        index += 1
    return cleaned


def _resolve_simulation_config(args: list[str]) -> tuple[list[str], Path]:
    """Select an explicit config or infer it from the requirement input path."""
    explicit = _option_value(args, "--simulation-config")
    cleaned = _without_option(args, "--simulation-config")
    if explicit:
        return cleaned, Path(explicit).expanduser().resolve()

    input_root = (REPO_ROOT / "sim_projects").resolve()
    input_options = (
        "--workload-json",
        "--serving-config",
        "--context-reference-json",
        "--generation-reference-json",
        "--topology-config",
    )
    for option in input_options:
        raw_path = _option_value(cleaned, option)
        if not raw_path:
            continue
        try:
            relative = Path(raw_path).expanduser().resolve().relative_to(input_root)
        except ValueError:
            continue
        if len(relative.parts) >= 3:
            candidate = input_root / relative.parts[0] / "inputs" / "simulation_config.json"
            if candidate.exists():
                return cleaned, candidate
    return cleaned, input_root / "simulation_config.json"


def _infer_run_id(args: list[str]) -> str | None:
    """Infer a shared experiment run ID from sim_projects/<run-id>/inputs/... paths."""
    input_root = (REPO_ROOT / "sim_projects").resolve()
    candidates: set[str] = set()
    for index, value in enumerate(args[:-1]):
        if not value.startswith("--"):
            continue
        raw_path = args[index + 1]
        if raw_path.startswith("--"):
            continue
        try:
            relative = Path(raw_path).expanduser().resolve().relative_to(input_root)
        except ValueError:
            continue
        if len(relative.parts) >= 1:
            candidates.add(relative.parts[0])
    if len(candidates) > 1:
        raise ValueError("all simulation inputs must belong to the same sim_projects/<run-id>/ directory")
    return next(iter(candidates), None)


def _validate_input_scope(args: list[str], simulation_config: Path) -> None:
    """Require all declared simulation inputs to belong to one sim_projects/<run-id>/."""
    input_root = (REPO_ROOT / "sim_projects").resolve()
    paths: list[Path] = [simulation_config.resolve()]
    options = {
        "--workload-json", "--serving-config", "--context-reference-json",
        "--generation-reference-json", "--topology-config",
    }
    for index, value in enumerate(args[:-1]):
        if value in options:
            paths.append(Path(args[index + 1]).expanduser().resolve())
    run_ids: set[str] = set()
    for path in paths:
        try:
            relative = path.relative_to(input_root)
        except ValueError as exc:
            raise ValueError(f"simulation input must be under {input_root}: {path}") from exc
        if len(relative.parts) < 3:
            raise ValueError(f"simulation input must be under sim_projects/<run-id>/inputs/: {path}")
        run_ids.add(relative.parts[0])
    if len(run_ids) > 1:
        raise ValueError(f"all simulation inputs must belong to the same sim_projects/<run-id>; found {sorted(run_ids)}")


def _run_serving_validator(args: list[str], simulation_config: Path) -> int:
    validator_args: list[str] = []
    for option in ("--serving-config", "--context-reference-json", "--generation-reference-json", "--topology-config"):
        value = _option_value(args, option)
        if not value:
            print(f"[MServerSim] serving simulation requires {option}")
            return 2
        validator_args.extend((option, value))
    validator_args.extend(("--simulation-config", str(simulation_config)))
    completed = subprocess.run(
        [str(PYTHON_BIN), "-m", "src.validation.validate_simulation_inputs", *validator_args],
        cwd=REPO_ROOT,
    )
    return completed.returncode


def _run_single_workload_validator(args: list[str], simulation_config: Path) -> int:
    workload = _option_value(args, "--workload-json")
    topology = _option_value(args, "--topology-config")
    if not workload or not topology:
        print("[MServerSim] single-workload simulation requires --workload-json and --topology-config")
        return 2
    completed = subprocess.run(
        [
            str(PYTHON_BIN),
            "-m",
            "src.validation.validate_simulation_inputs",
            "--mode",
            "single-workload",
            "--workload-json",
            workload,
            "--topology-config",
            topology,
            "--simulation-config",
            str(simulation_config),
        ],
        cwd=REPO_ROOT,
    )
    return completed.returncode


def _prepare_pythonpath() -> None:
    os.environ["PYTHONPATH"] = _SIM_PYTHONPATH
    if str(AIC_DIR / "src") not in sys.path:
        sys.path.insert(0, str(AIC_DIR / "src"))
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))


def _run_graph(args: list[str]) -> int:
    if not PYTHON_BIN.exists():
        print(f"Missing python interpreter: {PYTHON_BIN}")
        return 1
    if "-h" in args or "--help" in args:
        print(
            "Usage: ./MServerSim build --model-path <model> [options]\n\n"
            "Build artifacts are grouped under sim_projects/<run-id>/ using\n"
            "<timestamp>__<username> by default. Use --run-id <name> to choose the name.\n\n"
            "Common options:\n"
            "  --system <system>\n"
            "  --tp-size <n> --pp-size <n> --attention-dp-size <n>\n"
            "  --context-tp-size <n> --generation-tp-size <n>\n"
            "  --run-id <name>\n"
            "  --all-supported\n"
        )
        return 0

    env = os.environ.copy()
    env["MPLBACKEND"] = "agg"
    env["MPLCONFIGDIR"] = str(REPO_ROOT / ".tmp" / "matplotlib")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    env["PYTHONPATH"] = _SIM_PYTHONPATH

    try:
        args, artifact_paths = _prepare_build_artifacts(args)
    except ValueError as exc:
        print(f"[MServerSim] {exc}")
        return 2
    print(f"[MServerSim] build run: {artifact_paths['run_id']}")
    print(f"[MServerSim] inputs: {artifact_paths['input_root']}")
    print(f"[MServerSim] outputs: {artifact_paths['output_root']}")

    helper = """
import argparse
from pathlib import Path
from aiconfigurator.sdk.common import DefaultHFModels
from aiconfigurator.sdk.models.helpers import check_is_moe
from utils.workload_graph_extractor import export_aiconfigurator_dependency_graphs

parser = argparse.ArgumentParser(
    add_help=True,
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--model-path", default=None)
parser.add_argument(
    "--system",
    default="h200_sxm",
    help="AIConfigurator system YAML used to generate the minimal topology",
)
parser.add_argument("--backend", default="trtllm")
parser.add_argument("--tp-size", type=int, default=1)
parser.add_argument("--pp-size", type=int, default=1)
parser.add_argument("--attention-dp-size", type=int, default=1)
parser.add_argument("--moe-tp-size", type=int, default=None)
parser.add_argument("--moe-ep-size", type=int, default=None)
parser.add_argument("--enable-wideep", action="store_true")
for phase in ("context", "generation"):
    option_prefix = f"--{phase.replace('_', '-')}-"
    parser.add_argument(f"{option_prefix}tp-size", type=int, default=None)
    parser.add_argument(f"{option_prefix}pp-size", type=int, default=None)
    parser.add_argument(f"{option_prefix}attention-dp-size", type=int, default=None)
    parser.add_argument(f"{option_prefix}moe-tp-size", type=int, default=None)
    parser.add_argument(f"{option_prefix}moe-ep-size", type=int, default=None)
    parser.add_argument(f"{option_prefix}enable-wideep", action="store_true", default=None)
parser.add_argument("--all-supported", action="store_true")
parser.add_argument("--workload-output-dir", required=True, type=Path)
parser.add_argument("--topology-output-dir", required=True, type=Path)
parser.add_argument("--serving-output-dir", required=True, type=Path)
parser.add_argument("--graph-output-dir", required=True, type=Path)
parsed = parser.parse_args()

if not parsed.all_supported and not parsed.model_path:
    parser.error("--model-path is required unless --all-supported is set")
model_paths = sorted(DefaultHFModels) if parsed.all_supported else [parsed.model_path]
parallelism_keys = ("tp_size", "pp_size", "attention_dp_size", "moe_tp_size", "moe_ep_size", "enable_wideep")
base_parallelism = {
    key: getattr(parsed, key)
    for key in ("tp_size", "pp_size", "attention_dp_size", "enable_wideep")
}
def phase_parallelism(phase):
    return {
        key: getattr(parsed, f"{phase}_{key}")
        for key in parallelism_keys
        if getattr(parsed, f"{phase}_{key}") is not None
    }

all_paths = []
for model_path in model_paths:
    moe_ep_size = parsed.moe_ep_size
    moe_tp_size = parsed.moe_tp_size
    if moe_ep_size is None and moe_tp_size is None and check_is_moe(model_path):
        moe_ep_size = 1
    try:
        paths = export_aiconfigurator_dependency_graphs(
            model_path=model_path,
            system=parsed.system,
            backend_name=parsed.backend,
            **base_parallelism,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            context_parallelism=phase_parallelism("context"),
            generation_parallelism=phase_parallelism("generation"),
            workload_output_dir=parsed.workload_output_dir,
            topology_output_dir=parsed.topology_output_dir,
            serving_output_dir=parsed.serving_output_dir,
            graph_output_dir=parsed.graph_output_dir,
        )
    except Exception as exc:
        if parsed.all_supported and parsed.moe_tp_size is None and parsed.moe_ep_size is None:
            try:
                paths = export_aiconfigurator_dependency_graphs(
                    model_path=model_path,
                    system=parsed.system,
                    backend_name=parsed.backend,
                    tp_size=parsed.tp_size,
                    pp_size=parsed.pp_size,
                    attention_dp_size=parsed.attention_dp_size,
                    moe_tp_size=moe_tp_size,
                    moe_ep_size=1,
                    enable_wideep=parsed.enable_wideep,
                    context_parallelism=phase_parallelism("context"),
                    generation_parallelism=phase_parallelism("generation"),
                    workload_output_dir=parsed.workload_output_dir,
                    topology_output_dir=parsed.topology_output_dir,
                    serving_output_dir=parsed.serving_output_dir,
                    graph_output_dir=parsed.graph_output_dir,
                )
                print(f"[MServerSim] retry with --moe-ep-size 1 succeeded for {model_path}")
            except Exception as retry_exc:
                print(f"[MServerSim] failed for {model_path}: {type(retry_exc).__name__}: {retry_exc}")
                continue
        else:
            print(f"[MServerSim] failed for {model_path}: {type(exc).__name__}: {exc}")
            continue
    if not paths:
        print(f"[MServerSim] no dependency graphs were generated for {model_path}")
        continue
    all_paths.extend(paths)
    for path in paths:
        print(path)
if not all_paths:
    raise SystemExit("No dependency graphs were generated.")
"""
    artifact_args = [
        "--workload-output-dir", str(artifact_paths["workload_dir"]),
        "--topology-output-dir", str(artifact_paths["topology_dir"]),
        "--serving-output-dir", str(artifact_paths["serving_dir"]),
        "--graph-output-dir", str(artifact_paths["graph_dir"]),
    ]
    return subprocess.run(
        [str(PYTHON_BIN), "-c", helper, *args, *artifact_args],
        cwd=REPO_ROOT,
        env=env,
        check=False,
    ).returncode


def _run_core_sim(args: list[str]) -> int:
    if not PYTHON_BIN.exists():
        print(f"Missing python interpreter: {PYTHON_BIN}")
        return 1

    try:
        args, simulation_config = _resolve_simulation_config(args)
        run_id = _infer_run_id(args)
        _validate_input_scope(args, simulation_config)
    except ValueError as exc:
        print(f"[MServerSim] {exc}")
        return 2
    if not simulation_config.exists():
        print(f"[MServerSim] simulation config does not exist: {simulation_config}")
        return 2

    if "--workload-json" in args:
        validator_rc = _run_single_workload_validator(args, simulation_config)
        if validator_rc != 0:
            print("[MServerSim] single-workload validator failed; simulation was not started")
            return validator_rc
        return _run_workload_json_sim(args, simulation_config=simulation_config, run_id=run_id)

    validator_rc = _run_serving_validator(args, simulation_config)
    if validator_rc != 0:
        print("[MServerSim] serving validator failed; simulation was not started")
        return validator_rc

    env = os.environ.copy()
    env["MSERVER_SIM_SIMULATION_CONFIG"] = str(simulation_config)
    env["PYTHONPATH"] = _SIM_PYTHONPATH
    serving_config = next(
        (args[index + 1] for index, value in enumerate(args[:-1]) if value == "--serving-config"),
        "serving_simulation",
    )
    context_reference_json = next(
        (args[index + 1] for index, value in enumerate(args[:-1]) if value == "--context-reference-json"),
        "context_workload",
    )
    generation_reference_json = next(
        (args[index + 1] for index, value in enumerate(args[:-1]) if value == "--generation-reference-json"),
        "generation_workload",
    )
    topology_config = next(
        (args[index + 1] for index, value in enumerate(args[:-1]) if value == "--topology-config"),
        "topology",
    )

    def artifact_label(value: str, *, max_length: int = 18) -> str:
        label = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(value).stem).strip(".-") or "unnamed"
        return label[:max_length]

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_label = os.environ.get("MSERVER_SIM_RUN_ID", "").strip()
    # Batch runs already supply a unique label per scenario.  Keep it intact so
    # parallel scenarios never share a result directory (the short truncation is
    # only for the fallback where the label comes from a serving config path).
    label = artifact_label(run_label, max_length=96) if run_label else artifact_label(serving_config)
    run_name = f"{timestamp}__{label}"
    if not run_id:
        print("[MServerSim] serving simulation requires a known run-id from sim_projects/<run-id>/")
        return 2
    result_root = Path(env["MSERVER_SIM_OUTPUT_ROOT"]) if env.get("MSERVER_SIM_OUTPUT_ROOT") else (
        REPO_ROOT / "sim_projects" / run_id / "outputs" / "simulation_results"
    )
    run_dir = result_root / run_name
    collision_index = 1
    while True:
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            collision_index += 1
            run_dir = result_root / f"{run_name}-{collision_index}"
    data_dir = run_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    summary_dir = run_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "mode": "serving",
                "created_at": datetime.now().astimezone().isoformat(),
                "run_directory": str(run_dir),
                "run_id": run_id,
                "run_label": run_label or None,
                "collision_index": collision_index,
                "serving_config": str(Path(serving_config).expanduser().resolve()),
                "context_reference_json": str(Path(context_reference_json).expanduser().resolve()),
                "generation_reference_json": str(Path(generation_reference_json).expanduser().resolve()),
                "topology_config": str(Path(topology_config).expanduser().resolve()),
                "simulation_config": str(simulation_config),
                "command": [str(PYTHON_BIN), "src/cli.py", "sim", *args,
                            "--simulation-config", str(simulation_config)],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    env["MSERVER_SIM_OUTPUT_DIR"] = str(data_dir)
    # Keep the per-operator lookup report beside the serving result so batch
    # exporters can discover it in both current and legacy layouts.
    env["MSERVER_SIM_LOOKUP_REPORT"] = str(data_dir / "operator_lookup_report.csv")

    helper = """
import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
import contextlib
import io
import sys
print("[MServerSim] Initializing serving simulation", flush=True)
from utils.concurrency.core import simulate_concurrent_serving
from src.adapters.workload_adapter import get_source_modes, reset_source_modes

parser = argparse.ArgumentParser(add_help=True, allow_abbrev=False)
parser.add_argument("--serving-config", required=True)
parser.add_argument("--context-reference-json", required=True)
parser.add_argument("--generation-reference-json", required=True)
parser.add_argument("--topology-config", required=True)
parsed = parser.parse_args()

output_dir = Path(os.environ["MSERVER_SIM_OUTPUT_DIR"])
output_dir.mkdir(parents=True, exist_ok=True)
result_path = output_dir / "serving_simulation.json"
log_path = output_dir / "serving_simulation.log"
def progress(message):
    print(f"[MServerSim] {message}", file=sys.__stdout__, flush=True)

try:
    reset_source_modes()
    with log_path.open("w", encoding="utf-8") as log_file, \
            contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
        result = simulate_concurrent_serving(
            serving_config_path=parsed.serving_config,
            context_reference_json=parsed.context_reference_json,
            generation_reference_json=parsed.generation_reference_json,
            topology_config=parsed.topology_config,
            progress_callback=progress,
        )
except Exception as exc:
    print(f"[MServerSim] simulation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    print(f"[MServerSim] detailed log: {log_path}", file=sys.stderr)
    raise

result_payload = {
    "backend_provenance": {
        "configured_compute_simulator": json.loads(
            Path(os.environ["MSERVER_SIM_SIMULATION_CONFIG"]).read_text(encoding="utf-8")
        ).get("compute_simulator"),
        "configured_communication_simulator": json.loads(
            Path(os.environ["MSERVER_SIM_SIMULATION_CONFIG"]).read_text(encoding="utf-8")
        ).get("communication_simulator"),
        "source_mode_location": "source modes are resolved at the simulator-adapter dispatch boundary; the selected mode for each operator is recorded on its node record",
        "source_modes": get_source_modes(),
    },
    "config": asdict(result.config),
    "total_simulated_time_us": result.total_simulated_time_us,
    "output_token_throughput_tok_per_s": result.output_token_throughput_tok_per_s,
    "mean_ttft_ms": result.mean_ttft_ms,
    "mean_tpot_ms": result.mean_tpot_ms,
    "peak_inflight_requests": result.peak_inflight_requests,
    "request_records": [asdict(record) for record in result.request_records],
    "prefill_batches": [asdict(batch) for batch in result.prefill_batches],
    "notes": result.notes,
}
if result.memory_statistics is not None:
    result_payload["memory_statistics"] = result.memory_statistics
with result_path.open("w", encoding="utf-8") as result_file:
    print(json.dumps(result_payload, ensure_ascii=False, indent=2), file=result_file)
print(json.dumps({
    "total_simulated_time_us": result.total_simulated_time_us,
    "output_token_throughput_tok_per_s": result.output_token_throughput_tok_per_s,
    "mean_ttft_ms": result.mean_ttft_ms,
    "mean_tpot_ms": result.mean_tpot_ms,
    "peak_inflight_requests": result.peak_inflight_requests,
    "request_count": len(result.request_records),
    "run_directory": str(output_dir),
    "result_json": str(result_path),
    "simulation_log": str(log_path),
}, ensure_ascii=False, indent=2))
"""
    start_time = time.perf_counter()
    completed = subprocess.run(
        [str(PYTHON_BIN), "-c", helper, *args],
        cwd=REPO_ROOT,
        env=env,
        check=False,
    )
    elapsed_s = time.perf_counter() - start_time
    print(f"[MServerSim] simulation wall time: {elapsed_s:.3f}s")
    return completed.returncode


def _run_workload_json_sim(
    args: list[str], *, simulation_config: Path, run_id: str | None
) -> int:
    """Run one workload graph through the existing ``MServerSim sim`` command."""
    env = os.environ.copy()
    env["MSERVER_SIM_SIMULATION_CONFIG"] = str(simulation_config)
    env["PYTHONPATH"] = _SIM_PYTHONPATH
    workload_json = next(
        (args[index + 1] for index, value in enumerate(args[:-1]) if value == "--workload-json"),
        "workload",
    )
    topology_config = next(
        (args[index + 1] for index, value in enumerate(args[:-1]) if value == "--topology-config"),
        "topology",
    )
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    case_label = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(workload_json).stem).strip(".-") or "workload"
    run_name = f"{timestamp}__{case_label[:18]}"
    if not run_id:
        print("[MServerSim] single-workload simulation requires a known run-id from sim_projects/<run-id>/")
        return 2
    result_root = Path(env["MSERVER_SIM_OUTPUT_ROOT"]) if env.get("MSERVER_SIM_OUTPUT_ROOT") else (
        REPO_ROOT / "sim_projects" / run_id / "outputs" / "simulation_results"
    )
    run_dir = result_root / run_name
    collision_index = 1
    while True:
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            collision_index += 1
            run_dir = result_root / f"{run_name}-{collision_index}"
    data_dir = run_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary").mkdir(parents=True, exist_ok=True)
    env["MSERVER_SIM_OUTPUT_DIR"] = str(data_dir)
    manifest = {
        "schema_version": 1,
        "mode": "single_workload",
        "created_at": datetime.now().astimezone().isoformat(),
        "run_directory": str(run_dir),
        "run_id": run_id,
        "collision_index": collision_index,
        "workload_json": str(Path(workload_json).expanduser().resolve()),
        "topology_config": str(Path(topology_config).expanduser().resolve()),
        "simulation_config": str(simulation_config),
        "command": [str(PYTHON_BIN), "src/cli.py", "sim", *args,
                    "--simulation-config", str(simulation_config)],
    }
    (data_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    helper = """
import argparse
import json
from src.core import simulate_graph_json

parser = argparse.ArgumentParser(add_help=True, allow_abbrev=False)
parser.add_argument("--workload-json", required=True)
parser.add_argument("--topology-config", required=True)
parsed = parser.parse_args()

result_path = simulate_graph_json(
    parsed.workload_json,
    topology_config=parsed.topology_config,
)
print(json.dumps({"result_json": str(result_path)}))
"""
    completed = subprocess.run(
        [str(PYTHON_BIN), "-c", helper, *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    (data_dir / "simulation.log").write_text(
        completed.stdout + completed.stderr, encoding="utf-8"
    )
    if completed.stdout:
        print(completed.stdout, end="")
    if completed.stderr:
        print(completed.stderr, end="", file=sys.stderr)
    return completed.returncode


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(
            "Usage:\n"
            "  ./MServerSim build <workload-build-args...>\n"
            "  ./MServerSim sim --workload-json <workload.json> --topology-config <topology.json> [--simulation-config <config.json>]\n"
            "  ./MServerSim sim --context-reference-json <context.json> "
            "--generation-reference-json <generation.json> --topology-config <topology.json>\n"
            "  ./MServerSim sim --serving-config <serving.json> "
            "--context-reference-json <context.json> --generation-reference-json <generation.json> "
            "--topology-config <topology.json>\n\n"
            "Example:\n"
            "  ./MServerSim build --model-path Qwen/Qwen3-32B --tp-size 4\n"
        )
        return 1

    if args[:1] == ["build"]:
        return _run_graph(args[1:])
    if args[:1] == ["sim"]:
        return _run_core_sim(args[1:])

    print(
        "Unsupported command. Try: ./MServerSim build ... or ./MServerSim sim ..."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
