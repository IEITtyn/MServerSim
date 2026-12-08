#!/usr/bin/env python3
"""Run nccl collective workloads with their matching PCIe 6.0 x16 topologies."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[3]
NCCL_INPUT_DIR = REPO_ROOT / "sim_projects" / "nccl" / "inputs"
NCCL_OUTPUT_DIR = REPO_ROOT / "sim_projects" / "nccl" / "outputs"
BASE_RESULT_DIR = NCCL_OUTPUT_DIR / "collective_simulations"
# Each default run writes to its own local results directory.
RUN_ID = f"{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}"
RESULT_DIR = BASE_RESULT_DIR / "runs" / RUN_ID

COLLECTIVES = ("Broadcast", "AllGather", "Reduce", "ReduceScatter", "AllReduce", "AllToAll", "Gather", "Scatter")
DEFAULT_HIDDEN_SIZE = 8192
DEFAULT_BYTES_PER_ELEMENT = 2


def build_workload(
    *,
    participant_count: int,
    hidden_size: int | None = None,
    bytes_per_element: int = DEFAULT_BYTES_PER_ELEMENT,
    total_data_bytes: int | None = None,
    collectives: tuple[str, ...] = COLLECTIVES,
) -> dict[str, Any]:
    """Build one context workload whose collectives form a linear DAG.

    ``ops_template`` is intentionally ordered.  MServerSim's reference replay
    turns consecutive entries into predecessor/successor edges.  Callers may
    narrow ``collectives`` to simulate a subset; the default keeps all eight.
    """
    if not collectives:
        raise ValueError("collectives must not be empty")
    unknown = [name for name in collectives if name not in COLLECTIVES]
    if unknown:
        raise ValueError(f"unsupported collectives: {unknown}")
    resolved_hidden_size = hidden_size if hidden_size is not None else DEFAULT_HIDDEN_SIZE
    # MComm computes payload as h * bytes_per_element.  The command-line
    # payload is deliberately per participating GPU and per collective, so it
    # does not change with participant count or with the workload DAG.
    payload_bytes_per_gpu = (
        total_data_bytes
        if total_data_bytes is not None
        else resolved_hidden_size * bytes_per_element
    )
    resolved_hidden_size = payload_bytes_per_gpu / bytes_per_element

    prefix = f"nccl_{participant_count}gpu"
    common_params = {
        "num_gpus": participant_count,
        "tp_size": participant_count,
        "h": resolved_hidden_size,
        "bytes_per_element": bytes_per_element,
        "scale_factor": 1,
    }
    ops = [
        {
            "name": f"{prefix}_{collective.lower()}",
            "class": collective,
            "type": "communication",
            "simulator": "mcomm",
            "params": dict(common_params),
        }
        for collective in collectives
    ]
    return {
        "model_name": f"{prefix}_collective_workload",
        "phase": "context",
        "isl": 1,
        "collectives": list(collectives),
        "collective_payload_bytes_per_gpu": payload_bytes_per_gpu,
        "workload_payload_bytes_across_collectives": payload_bytes_per_gpu * len(collectives),
        "description": (
            "Linear collective workload: " + " -> ".join(collectives) + ". Each operation uses all listed "
            "GPUs and the same per-GPU logical payload."
        ),
        "model_config": {
            "tp_size": participant_count,
            "pp_size": 1,
            "attention_dp_size": 1,
            "moe_tp_size": participant_count,
            "moe_ep_size": 1,
        },
        "ops_template": ops,
    }


def write_workload(
    *,
    participant_count: int,
    output_dir: Path,
    case_label: str,
    hidden_size: int | None = None,
    bytes_per_element: int = DEFAULT_BYTES_PER_ELEMENT,
    total_data_bytes: int | None = None,
    collectives: tuple[str, ...] = COLLECTIVES,
) -> Path:
    output_path = output_dir / f"nccl_{case_label}_payload_{total_data_bytes}_ops.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            build_workload(
                participant_count=participant_count,
                hidden_size=hidden_size,
                bytes_per_element=bytes_per_element,
                total_data_bytes=total_data_bytes,
                collectives=collectives,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return output_path


CASE_CONFIGS = (
    {
        "label": "8gpu_offload",
        "participant_count": 8,
        "topology": REPO_ROOT / "sim_projects" / "nccl" / "inputs" / "topology_configs" / "nccl_pcie6_x16_8gpu_offload.json",
    },
    {
        "label": "8gpu_dual_switch",
        "participant_count": 8,
        "topology": REPO_ROOT / "sim_projects" / "nccl" / "inputs" / "topology_configs" / "nccl_pcie6_x16_8gpu_dual_switch.json",
    },
    {
        "label": "16gpu_offload",
        "participant_count": 16,
        "topology": REPO_ROOT / "sim_projects" / "nccl" / "inputs" / "topology_configs" / "nccl_pcie6_x16_16gpu_offload.json",
    },
    {
        "label": "16gpu_full_mesh",
        "participant_count": 16,
        "topology": REPO_ROOT / "sim_projects" / "nccl" / "inputs" / "topology_configs" / "nccl_pcie6_x16_16gpu_clos.json",
    },
    {
        "label": "16gpu_ring",
        "participant_count": 16,
        "topology": REPO_ROOT / "sim_projects" / "nccl" / "inputs" / "topology_configs" / "nccl_pcie6_x16_16gpu_ring.json",
    },
)
COLLECTIVE_CLASSES = COLLECTIVES
# The three collectives that matter for the 16-card single-node comparison.  Pass
# --collectives to widen the sweep back to all eight.
DEFAULT_COLLECTIVES = ("AllReduce", "AllGather", "ReduceScatter")
ALL_TOTAL_DATA_BYTES = (
    1 * 1024 * 1024,
    2 * 1024 * 1024,
    4 * 1024 * 1024,
    8 * 1024 * 1024,
    16 * 1024 * 1024,
    32 * 1024 * 1024,
    64 * 1024 * 1024,
    128 * 1024 * 1024,
    256 * 1024 * 1024,
    512 * 1024 * 1024,
    1024 * 1024 * 1024,
    2 * 1024 * 1024 * 1024,
    4 * 1024 * 1024 * 1024,
)
# The default sweep focuses on bandwidth-bound transfers, which are the scope
# of the 16-card single-node comparison. Small payloads are dominated by fixed
# per-collective overhead, where the universal correction is known to be less
# accurate; they are outside the default comparison scope. Pass
# --min-total-data-bytes 0 (and extend --total-data-bytes) to include them.
MIN_TOTAL_DATA_BYTES = 64 * 1024 * 1024
DEFAULT_TOTAL_DATA_BYTES = tuple(
    size for size in ALL_TOTAL_DATA_BYTES if size >= MIN_TOTAL_DATA_BYTES
)

def _extract_collective_durations(
    *,
    result_path: Path,
    participant_count: int,
    topology_path: Path,
    case_label: str,
    total_data_bytes: int,
    collectives: tuple[str, ...],
) -> list[dict[str, Any]]:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for step in result["simulated_steps"]:
        for node in step["scheduled_nodes"]:
            if node["op_type"] != "communication" or node["op_class"] not in collectives:
                continue
            rows.append(
                {
                    "participant_count": participant_count,
                    "per_gpu_payload_bytes": total_data_bytes,
                    "case": case_label,
                    "topology": topology_path.name,
                    "collective": node["op_class"],
                    "op_name": node["name"],
                    "duration_us": node["duration_us"],
                    "start_us": node["global_start_us"],
                    "end_us": node["global_end_us"],
                    "simulator": node["simulator_name"],
                }
            )
    found = [row["collective"] for row in rows]
    if found != list(collectives):
        raise RuntimeError(
            f"Expected one linear sequence of {list(collectives)}, got {found} in {result_path}"
        )
    return rows


def _write_duration_records(
    *,
    rows: list[dict[str, Any]],
    case: dict[str, Any],
    total_data_bytes: int,
) -> tuple[Path, Path]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"nccl_{case['label']}_payload_{total_data_bytes}_collective_durations"
    json_path = RESULT_DIR / f"{stem}.json"
    csv_path = RESULT_DIR / f"{stem}.csv"
    json_path.write_text(
        json.dumps(
            {
                "case": case["label"],
                "participant_count": case["participant_count"],
                "topology": Path(case["topology"]).name,
                "per_gpu_payload_bytes": total_data_bytes,
                "collective_durations": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path


def _write_sweep_results(
    *,
    all_rows: list[dict[str, Any]],
    collectives: tuple[str, ...] = DEFAULT_COLLECTIVES,
    min_total_data_bytes: int = MIN_TOTAL_DATA_BYTES,
) -> tuple[Path, Path, list[Path]]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULT_DIR / "nccl_collective_duration_sweep.csv"
    json_path = RESULT_DIR / "nccl_collective_duration_sweep.json"

    with csv_path.open("w", newline="", encoding="utf-8") as output_file:
        fieldnames = [
            "per_gpu_payload_bytes",
            "collective",
            "case",
            "participant_count",
            "topology",
            "duration_us",
        ]
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {
                key: row[key]
                for key in fieldnames
            }
            for row in all_rows
        )

    plot_dir = RESULT_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_paths: list[Path] = []
    for collective in collectives:
        figure, axis = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
        series: list[tuple[dict[str, Any], list[tuple[float, float]]]] = []
        for case in CASE_CONFIGS:
            points = sorted(
                (
                    row["per_gpu_payload_bytes"] / (1024 * 1024),
                    row["duration_us"],
                )
                for row in all_rows
                if row["collective"] == collective and row["case"] == case["label"]
            )
            if points:
                series.append((case, points))

        # Some optimized paths have exactly equal modelled durations.  Spread
        # only those coincident curves slightly on the log-scaled x-axis so
        # all topology series remain visible; the CSV/JSON keep exact payloads.
        duplicate_positions: dict[tuple[float, ...], list[int]] = {}
        for index, (_, points) in enumerate(series):
            signature = tuple(y_value for _, y_value in points)
            duplicate_positions.setdefault(signature, []).append(index)
        display_offsets = [0.0] * len(series)
        for indexes in duplicate_positions.values():
            if len(indexes) == 1:
                continue
            for rank, index in enumerate(indexes):
                display_offsets[index] = (rank - (len(indexes) - 1) / 2) * 0.035

        for index, (case, points) in enumerate(series):
            x_values, y_values = zip(*points)
            shifted_x_values = [x_value * (2 ** display_offsets[index]) for x_value in x_values]
            axis.plot(
                shifted_x_values,
                y_values,
                marker=("o", "s", "^", "D", "P")[index],
                linewidth=1.8,
                linestyle="-" if "320" in case["label"] else "--",
                label=case["label"],
            )
        axis.set_title(f"nccl {collective}: duration vs per-GPU payload")
        axis.set_xlabel("Per-GPU logical payload per collective (MiB)")
        axis.set_ylabel("Execution time (us)")
        axis.set_xscale("log", base=2)
        axis.set_xticks(sorted({point[0] for _, points in series for point in points}))
        axis.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
        if any(len(indexes) > 1 for indexes in duplicate_positions.values()):
            axis.text(
                0.99,
                0.02,
                "Coincident duration series are horizontally separated for display only.",
                transform=axis.transAxes,
                ha="right",
                va="bottom",
                fontsize=7,
                color="#4b5563",
            )
        plot_path = plot_dir / f"nccl_{collective.lower()}_duration_vs_payload.png"
        figure.savefig(plot_path, dpi=180)
        plt.close(figure)
        plot_paths.append(plot_path)

    json_path.write_text(
        json.dumps(
            {
                "duration_unit": "us",
                "per_gpu_payload_unit": "bytes",
                "collectives": list(collectives),
                "min_total_data_bytes": min_total_data_bytes,
                "cases": [
                    {**case, "topology": Path(case["topology"]).name}
                    for case in CASE_CONFIGS
                ],
                "collective_duration_sweep": all_rows,
                "plots": [str(path) for path in plot_paths],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return json_path, csv_path, plot_paths


def _run_mserversim_workload(*, workload_path: Path, topology_path: Path, case_label: str, total_data_bytes: int) -> Path:
    """Invoke ``MServerSim sim`` in its single-workload mode."""
    command = [
        sys.executable,
        str(REPO_ROOT / "src" / "cli.py"),
        "sim",
        "--workload-json",
        str(workload_path),
        "--topology-config",
        str(topology_path),
        "--simulation-config",
        str(NCCL_INPUT_DIR / "simulation_config.json"),
    ]
    subprocess_env = os.environ.copy()
    # MServerSim derives the per-run result directory from this root and always
    # overwrites MSERVER_SIM_OUTPUT_DIR with the inner data dir, so pointing the
    # root here keeps every intermediate artifact under this run's RESULT_DIR.
    subprocess_env["MSERVER_SIM_OUTPUT_ROOT"] = str(
        RESULT_DIR / "intermediate_mserversim_results"
    )
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=subprocess_env,
        text=True,
        capture_output=True,
        check=False,
    )
    log_dir = RESULT_DIR / "mserversim_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"nccl_{case_label}_payload_{total_data_bytes}.log").write_text(
        completed.stdout + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"MServerSim sim --workload-json failed for {case_label}; "
            f"see {log_dir / f'nccl_{case_label}.log'}"
        )
    for line in reversed(completed.stdout.splitlines()):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if payload.get("result_json"):
            return Path(str(payload["result_json"]))
    raise RuntimeError(f"MServerSim sim did not report result_json for {case_label}")


def run_case(
    *,
    case: dict[str, Any],
    total_data_bytes: int,
    collectives: tuple[str, ...],
) -> tuple[list[dict[str, Any]], Path, Path]:
    participant_count = int(case["participant_count"])
    topology_path = Path(case["topology"])
    if not topology_path.exists():
        raise FileNotFoundError(f"Missing topology for {participant_count} GPUs: {topology_path}")

    with TemporaryDirectory(prefix=".sweep-", dir=NCCL_INPUT_DIR / "workload_configs") as directory:
        workload_path = write_workload(
            participant_count=participant_count,
            output_dir=Path(directory),
            case_label=str(case["label"]),
            total_data_bytes=total_data_bytes,
            collectives=collectives,
        )
        # Keep the exact input with the results for later inspection or replay.
        snapshots = RESULT_DIR / "generated_workloads"
        snapshots.mkdir(parents=True, exist_ok=True)
        (snapshots / workload_path.name).write_bytes(workload_path.read_bytes())
        result_path = _run_mserversim_workload(
            workload_path=workload_path,
            topology_path=topology_path,
            case_label=str(case["label"]),
            total_data_bytes=total_data_bytes,
        )
    raw_result_dir = RESULT_DIR / "raw_mserversim_results"
    raw_result_dir.mkdir(parents=True, exist_ok=True)
    (raw_result_dir / f"nccl_{case['label']}_payload_{total_data_bytes}_simulation.json").write_bytes(
        result_path.read_bytes()
    )
    rows = _extract_collective_durations(
        result_path=result_path,
        participant_count=participant_count,
        topology_path=topology_path,
        case_label=str(case["label"]),
        total_data_bytes=total_data_bytes,
        collectives=collectives,
    )
    json_path, csv_path = _write_duration_records(
        rows=rows,
        case=case,
        total_data_bytes=total_data_bytes,
    )
    return rows, json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collectives",
        nargs="+",
        choices=list(COLLECTIVE_CLASSES),
        default=list(DEFAULT_COLLECTIVES),
        help=(
            "Collectives to simulate; they are placed in one linear workload DAG "
            "in the given order. Defaults to AllReduce, AllGather and ReduceScatter."
        ),
    )
    parser.add_argument(
        "--participants",
        type=int,
        choices=sorted({int(case["participant_count"]) for case in CASE_CONFIGS}),
        nargs="+",
        default=sorted({int(case["participant_count"]) for case in CASE_CONFIGS}),
        help="Participant counts to simulate; each selected count runs all matching topologies.",
    )
    parser.add_argument(
        "--total-data-bytes",
        type=int,
        nargs="+",
        default=list(DEFAULT_TOTAL_DATA_BYTES),
        help=(
            "One or more logical payload sizes in bytes per participating GPU and "
            "per collective; each size runs all selected topologies. Defaults to "
            "64 MiB and above; use --min-total-data-bytes 0 to include smaller "
            "payloads."
        ),
    )
    parser.add_argument(
        "--min-total-data-bytes",
        type=int,
        default=MIN_TOTAL_DATA_BYTES,
        help=(
            "Skip payloads smaller than this size (default 64 MiB). The default "
            "focuses on bandwidth-bound transfers; small payloads are dominated "
            "by fixed per-collective overhead, where the universal correction is "
            "known to be less accurate. Use 0 to simulate every requested payload."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for this run's results. Defaults to "
            "collective_simulations/runs/<timestamp>-<pid> so repeated runs "
            "have separate outputs."
        ),
    )
    args = parser.parse_args()
    global RESULT_DIR
    if args.output_dir is not None:
        RESULT_DIR = args.output_dir.resolve()
        try:
            RESULT_DIR.relative_to(NCCL_OUTPUT_DIR)
        except ValueError:
            print(
                "Warning: --output-dir is outside sim_projects/nccl/outputs/, so "
                "its artifacts are not covered by .gitignore and may be picked "
                "up by 'git add -A'.",
                file=sys.stderr,
            )
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    if any(size <= 0 for size in args.total_data_bytes):
        raise SystemExit("--total-data-bytes values must be positive")
    collectives: tuple[str, ...] = tuple(dict.fromkeys(args.collectives))
    if not collectives:
        raise SystemExit("--collectives must name at least one collective")
    payload_sizes = sorted(size for size in set(args.total_data_bytes) if size >= args.min_total_data_bytes)
    skipped_sizes = sorted(set(args.total_data_bytes) - set(payload_sizes))
    if skipped_sizes:
        print(
            "skipping {} payload(s) below {} bytes: {}".format(
                len(skipped_sizes),
                args.min_total_data_bytes,
                ", ".join(f"{size // (1024 * 1024)} MiB" for size in skipped_sizes),
            )
        )
    if not payload_sizes:
        raise SystemExit(
            f"no payload left after --min-total-data-bytes {args.min_total_data_bytes}"
        )

    all_rows: list[dict[str, Any]] = []
    for total_data_bytes in payload_sizes:
        for case in CASE_CONFIGS:
            if int(case["participant_count"]) not in args.participants:
                continue
            rows, json_path, csv_path = run_case(
                case=case,
                total_data_bytes=total_data_bytes,
                collectives=collectives,
            )
            all_rows.extend(rows)
            print(f"nccl {case['label']} payload={total_data_bytes} durations: {json_path}")
            print(f"nccl {case['label']} payload={total_data_bytes} CSV: {csv_path}")
    sweep_json_path, sweep_csv_path, plot_paths = _write_sweep_results(
        all_rows=all_rows,
        collectives=collectives,
        min_total_data_bytes=args.min_total_data_bytes,
    )
    print(f"nccl duration sweep: {sweep_json_path}")
    print(f"nccl duration sweep CSV: {sweep_csv_path}")
    for plot_path in plot_paths:
        print(f"nccl plot: {plot_path}")


if __name__ == "__main__":
    main()
