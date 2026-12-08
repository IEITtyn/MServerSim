#!/usr/bin/env python3
"""Export deduplicated lookup reports as one detailed table per operator class.

Each output table expands the fields used to query the performance CSV.  A
miss is annotated with the unsupported source, unavailable CSV data, query
values absent from the CSV, or an unmatched combination of otherwise valid
values.  These annotations describe lookup coverage; they do not mean the
simulation itself failed (the supplement DB is the normal fallback).
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
from collections import Counter, OrderedDict, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = REPO_ROOT / "simulators" / "Component" / "AIConfigurator_supplement" / "data"
CSV_QUERY_FIELDS = {
    "GEMM": ("dtype", "m", "n", "k"),
    "MoE": (
        "dtype",
        "num_tokens",
        "hidden_size",
        "inter_size",
        "topk",
        "num_experts",
        "moe_tp_size",
        "moe_ep_size",
    ),
}
CSV_COLUMNS = {
    "GEMM": {"dtype": "gemm_dtype", "m": "m", "n": "n", "k": "k"},
    "MoE": {
        "dtype": "moe_dtype",
        "num_tokens": "num_tokens",
        "hidden_size": "hidden_size",
        "inter_size": "inter_size",
        "topk": "topk",
        "num_experts": "num_experts",
        "moe_tp_size": "moe_tp_size",
        "moe_ep_size": "moe_ep_size",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("sim_projects"),
        help="Directory containing operator lookup CSV reports.",
    )
    parser.add_argument(
        "--pattern",
        action="append",
        help="Filename glob used to select reports; may be supplied more than once.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for per-operator tables and lookup_summary.csv.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
        help="AIConfigurator supplement data directory.",
    )
    return parser.parse_args()


def load_json(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value) if value else {}
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def normalize(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def csv_rows(data_root: Path, family: str, runtime: dict[str, Any]) -> list[dict[str, str]] | None:
    return cached_csv_rows(str(data_root.resolve()), family, str(runtime.get("topology_config") or ""))


@lru_cache(maxsize=None)
def cached_csv_rows(data_root_text: str, family: str, topology_text: str) -> list[dict[str, str]] | None:
    data_root = Path(data_root_text)
    topology = Path(topology_text)
    candidates = [topology, REPO_ROOT / topology, REPO_ROOT / "sim_projects" / "topology_configs" / topology]
    topology_path = next((path for path in candidates if path.exists()), None)
    if topology_path is None:
        return None
    try:
        gpu_type = str(json.loads(topology_path.read_text(encoding="utf-8")).get("gpu_type") or "").lower()
    except json.JSONDecodeError:
        return None
    csv_path = data_root / f"mx-{gpu_type}-data" / f"{family.lower()}_perf.csv"
    if not csv_path.exists():
        return None
    with csv_path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


@lru_cache(maxsize=None)
def cached_csv_lookup_index(
    data_root_text: str,
    family: str,
    topology_text: str,
) -> tuple[dict[str, set[str]], set[tuple[str, ...]]] | None:
    records = cached_csv_rows(data_root_text, family, topology_text)
    if records is None:
        return None
    fields = CSV_QUERY_FIELDS[family]
    columns = CSV_COLUMNS[family]
    values_by_field = {
        field: {normalize(record.get(columns[field])) for record in records}
        for field in fields
    }
    combinations = {
        tuple(normalize(record.get(columns[field])) for field in fields)
        for record in records
    }
    return values_by_field, combinations


def lookup_status_info(
    row: dict[str, str],
    query: dict[str, Any],
    runtime: dict[str, Any],
    data_root: Path,
) -> tuple[str, dict[str, str]]:
    family = row["op_class"]
    if str(query.get("calculation_mode") or "") == "memory_formula":
        return "", {
            "query_calculation_mode_match": "formula_applied"
        }
    if family not in CSV_QUERY_FIELDS or row["op_type"] != "compute":
        return "csv_not_supported", {}
    index = cached_csv_lookup_index(
        str(data_root.resolve()), family, str(runtime.get("topology_config") or "")
    )
    fields = CSV_QUERY_FIELDS[family]
    if index is None:
        return (
            "csv_data_file_not_found",
            {f"query_{field}_match": "data_file_not_found" for field in fields},
        )

    values_by_field, combinations = index
    unavailable = [
        f"{key}={normalize(query.get(key))}:no_matching_value"
        for key in fields
        if normalize(query.get(key)) not in values_by_field[key]
    ]
    statuses = {
        f"query_{field}_match": (
            "value_found" if normalize(query.get(field)) in values_by_field[field] else "value_not_found"
        )
        for field in fields
    }
    if unavailable:
        return "; ".join(unavailable), statuses
    query_combination = tuple(normalize(query.get(field)) for field in fields)
    if query_combination not in combinations:
        return (
            "query_combination:no_matching_row",
            {key: "value_found_combination_not_found" for key in statuses},
        )
    # This indicates a discrepancy between the report and the active CSV.
    if row.get("status") == "hit":
        return "", {key: "matched" for key in statuses}
    return "report_csv_inconsistency", {key: "report_csv_inconsistency" for key in statuses}


def query_match_statuses(
    row: dict[str, str],
    query: dict[str, Any],
    runtime: dict[str, Any],
    data_root: Path,
) -> dict[str, str]:
    """Return a per-query-field lookup status for CSV-backed operator classes."""
    return lookup_status_info(row, query, runtime, data_root)[1]


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "unknown"


def fallback_child_query_fields(child: dict[str, Any]) -> dict[str, Any]:
    """Expand the component-table key of one FallbackOp child into columns."""
    op_class = str(child.get("op_class") or "")
    raw_key = str(child.get("lookup_key") or "")
    try:
        key = ast.literal_eval(raw_key)
    except (SyntaxError, ValueError):
        key = ()
    fields: dict[str, Any] = {
        "query_lookup_table": Path(str(child.get("data_file") or "")).name,
        "query_lookup_key": raw_key,
    }
    if op_class == "GEMM" and len(key) == 4:
        fields.update({"query_dtype": key[0], "query_m": key[1], "query_n": key[2], "query_k": key[3]})
    elif op_class == "MLABmm" and len(key) == 4:
        fields.update({"query_bmm_op_name": key[0], "query_dtype": key[1], "query_num_tokens": key[2], "query_num_heads": key[3]})
    elif op_class in {"ContextMLA", "GenerationMLA"} and len(key) == 8:
        fields.update({
            "query_mla_op_name": key[0], "query_dtype": key[1], "query_kv_cache_dtype": key[2],
            "query_num_heads": key[3], "query_batch_size": key[4], "query_isl": key[5],
            "query_tp_size": key[6], "query_step": key[7],
        })
    return fields


def fallback_child_rows(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten fallback component diagnostics from lookup reports into table rows."""
    merged: OrderedDict[tuple[str, ...], dict[str, Any]] = OrderedDict()
    for entry in entries:
        row = dict(entry["row"])
        query = load_json(row.get("performance_query", ""))
        params = load_json(row.get("params", ""))
        runtime = row.get("runtime_kwargs", "")
        params_by_name = {
            str(child.get("op_name") or ""): child.get("params")
            for child in list(params.get("fallback") or [])
            if isinstance(child, dict)
        }
        for child in list(query.get("fallback_children") or []):
            if not isinstance(child, dict):
                continue
            status = str(child.get("status") or "miss")
            child_query = fallback_child_query_fields(child)
            data_file = str(child.get("data_file") or "")
            flattened = {
                "lookup_status": status,
                "lookup_source": "aiconfigurator_supplement_csv" if status == "hit" else "csv_lookup_miss",
                "op_class": str(child.get("op_class") or ""),
                "op_name": str(child.get("op_name") or ""),
                "op_type": "compute",
                "duration_ms": child.get("duration_ms", ""),
                "fallback_parent_op": row.get("op_name", ""),
                "fallback_parent_runtime_x": query.get("runtime_x", ""),
                **child_query,
                "missing_lookup_params": "" if status == "hit" else "query_combination:no_matching_row",
                "operator_params": json.dumps(params_by_name.get(str(child.get("op_name") or ""), {}), ensure_ascii=False, sort_keys=True),
                "runtime_kwargs": runtime,
                "data_file": data_file,
                "data_line": "",
                "source_reports": ";".join(entry["reports"]),
                "source_report_count": len(entry["reports"]),
                "occurrence_count": entry["occurrences"],
            }
            # A fallback child is identified by its concrete performance query.
            # Parent runtime x is retained only for readability and is already
            # represented by the component lookup key for these operators.
            dedupe_key = (
                flattened["op_class"],
                flattened["op_name"],
                flattened["op_type"],
                str(flattened.get("query_lookup_table", "")),
                str(flattened.get("query_lookup_key", "")),
            )
            existing = merged.get(dedupe_key)
            if existing is None:
                merged[dedupe_key] = flattened
                continue
            existing["occurrence_count"] = int(existing["occurrence_count"]) + int(flattened["occurrence_count"])
            prior_reports = set(filter(None, str(existing["source_reports"]).split(";")))
            prior_reports.update(filter(None, str(flattened["source_reports"]).split(";")))
            existing["source_reports"] = ";".join(sorted(prior_reports))
            existing["source_report_count"] = len(prior_reports)
    return list(merged.values())


def write_fallback_child_table(output_dir: Path, entries: list[dict[str, Any]]) -> None:
    rows = fallback_child_rows(entries)
    if not rows:
        return
    query_fields = sorted({key for row in rows for key in row if key.startswith("query_")})
    fields = [
        "lookup_status", "lookup_source", "op_class", "op_name", "op_type", "duration_ms",
        "fallback_parent_op", "fallback_parent_runtime_x", *query_fields,
        "missing_lookup_params", "operator_params", "runtime_kwargs", "data_file", "data_line",
        "source_reports", "source_report_count", "occurrence_count",
    ]
    rows.sort(key=lambda row: (0 if row["lookup_status"] == "hit" else 1, row["op_class"], row["op_name"], str(row.get("query_lookup_key", ""))))
    table_path = output_dir / "FallbackOp_children_operator_lookup.csv"
    with table_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    patterns = args.pattern or ["*_operator_lookup_report.csv"]
    reports = sorted({path for pattern in patterns for path in args.input_dir.glob(pattern)})
    if not reports:
        raise SystemExit(f"No reports matching {patterns!r} in {args.input_dir}")

    merged: OrderedDict[tuple[str, ...], dict[str, Any]] = OrderedDict()
    original_fields: list[str] | None = None
    total_rows = 0
    for report in reports:
        with report.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames:
                continue
            if original_fields is None:
                original_fields = reader.fieldnames
            elif reader.fieldnames != original_fields:
                raise SystemExit(f"Header mismatch: {report}")
            for row in reader:
                total_rows += 1
                key = tuple(row.get(field, "") for field in original_fields)
                entry = merged.setdefault(key, {"row": row, "reports": [], "occurrences": 0})
                if report.name not in entry["reports"]:
                    entry["reports"].append(report.name)
                entry["occurrences"] += 1

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in merged.values():
        row = dict(entry["row"])
        query = load_json(row.get("performance_query", ""))
        runtime = load_json(row.get("runtime_kwargs", ""))
        missing_reason, parameter_statuses = lookup_status_info(row, query, runtime, args.data_root)
        enriched: dict[str, Any] = {
            "lookup_status": row.get("status", ""),
            "lookup_source": row.get("source", ""),
            "op_class": row.get("op_class", "unknown"),
            "op_name": row.get("op_name", ""),
            "op_type": row.get("op_type", ""),
            "duration_ms": row.get("duration_ms", ""),
            "data_file": row.get("data_file", ""),
            "data_line": row.get("data_line", ""),
            "missing_lookup_params": "" if row.get("status") == "hit" else missing_reason,
            "operator_params": row.get("params", ""),
            "runtime_kwargs": row.get("runtime_kwargs", ""),
            "source_reports": ";".join(entry["reports"]),
            "source_report_count": len(entry["reports"]),
            "occurrence_count": entry["occurrences"],
        }
        for key, value in query.items():
            enriched[f"query_{key}"] = value
        enriched.update(parameter_statuses)
        by_class[row.get("op_class", "unknown")].append(enriched)

    summary_rows: list[dict[str, Any]] = []
    for op_class, rows in sorted(by_class.items()):
        query_value_fields = sorted(
            {
                key
                for row in rows
                for key in row
                if key.startswith("query_") and not key.endswith("_match")
            }
        )
        query_match_fields = sorted(
            {key for row in rows for key in row if key.startswith("query_") and key.endswith("_match")}
        )
        fields = [
            "lookup_status", "lookup_source", "op_class", "op_name", "op_type", "duration_ms",
            *query_value_fields,
            *query_match_fields,
            "missing_lookup_params", "operator_params", "runtime_kwargs", "data_file", "data_line",
            "source_reports", "source_report_count", "occurrence_count",
        ]
        rows.sort(key=lambda row: (0 if row["lookup_status"] == "hit" else 1, row["op_name"], row.get("operator_params", "")))
        table_path = output_dir / f"{safe_filename(op_class)}_operator_lookup.csv"
        with table_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        counts = Counter(row["lookup_status"] for row in rows)
        summary_rows.append({
            "op_class": op_class,
            "unique_queries": len(rows),
            "hit_queries": counts["hit"],
            "miss_queries": counts["miss"],
            "table": table_path.name,
        })

    with (output_dir / "lookup_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["op_class", "unique_queries", "hit_queries", "miss_queries", "table"])
        writer.writeheader()
        writer.writerows(summary_rows)
    write_fallback_child_table(output_dir, list(merged.values()))
    print(f"Processed {len(reports)} report(s), {total_rows} row(s), {len(merged)} unique row(s) -> {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
