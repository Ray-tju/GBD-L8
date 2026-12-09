#!/usr/bin/env python3
"""Export the paper Table-II metrics for a completed GBD-L8 TCN-PINN run.

The paper protocol gives every source--horizon cell the same weight.  This
module deliberately ignores the pooled ``source_id=ALL`` rows because pooling
would give sources with more test samples a larger influence on the result.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np


MODEL_NAME = "TCN-PINN"
EXPECTED_HORIZONS = (20.0, 60.0, 120.0)
CHANNEL_ORDER = ("displacement", "coherence", "speed")
CHANNEL_LABELS = {
    "displacement": "Displacement",
    "coherence": "Coherence",
    "speed": "Deformation speed",
}
TABLE_METRICS = (
    "MAE",
    "RMSE",
    "R2",
    "CCC",
    "P90AE",
    "P95AE",
    "WAPE",
    "SpearmanR",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty table summary")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _finite_mean(values: Iterable[float]) -> tuple[float, int]:
    array = np.asarray(list(values), dtype=np.float64)
    finite = np.isfinite(array)
    if not finite.any():
        return float("nan"), 0
    return float(np.mean(array[finite])), int(np.count_nonzero(finite))


def summarize_equal_source_horizon(
    metric_rows: list[dict[str, object]],
    *,
    model_name: str = MODEL_NAME,
    expected_source_count: int = 8,
    expected_horizons: tuple[float, ...] = EXPECTED_HORIZONS,
    strict: bool = True,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Macro-average metrics over the source x horizon grid.

    ``metric_rows`` must contain the source-specific rows emitted by
    ``train_tcn_pinn_v11.py``.  Duplicate cells are rejected so that an
    accidentally repeated evaluation cannot silently alter a paper result.
    """

    selected = [
        row
        for row in metric_rows
        if str(row.get("split", "test")) == "test"
        and str(row.get("model")) == model_name
        and str(row.get("source_id")) != "ALL"
    ]
    if not selected:
        raise RuntimeError(f"No source-specific test rows found for {model_name!r}")

    sources = sorted({str(row["source_id"]) for row in selected})
    horizons = sorted({float(row["horizon_minutes"]) for row in selected})
    expected_horizon_set = {float(value) for value in expected_horizons}
    problems: list[str] = []
    if len(sources) != int(expected_source_count):
        problems.append(
            f"expected {expected_source_count} sources, found {len(sources)}: {sources}"
        )
    if set(horizons) != expected_horizon_set:
        problems.append(
            f"expected horizons {sorted(expected_horizon_set)}, found {horizons}"
        )

    expected_cells = {
        (source, horizon) for source in sources for horizon in expected_horizons
    }
    summary_rows: list[dict[str, object]] = []
    finite_counts: dict[str, dict[str, int]] = {}
    minimum_cell_n: dict[str, int] = {}

    for channel in CHANNEL_ORDER:
        local = [row for row in selected if str(row.get("channel")) == channel]
        by_cell: dict[tuple[str, float], dict[str, object]] = {}
        for row in local:
            key = (str(row["source_id"]), float(row["horizon_minutes"]))
            if key in by_cell:
                problems.append(f"duplicate {channel} cell: {key}")
            by_cell[key] = row
        missing = sorted(expected_cells - set(by_cell))
        extra = sorted(set(by_cell) - expected_cells)
        if missing:
            problems.append(f"missing {channel} cells: {missing}")
        if extra:
            problems.append(f"unexpected {channel} cells: {extra}")

        ordered_cells = sorted(expected_cells)
        counts = [int(float(by_cell[key].get("N", 0))) for key in ordered_cells if key in by_cell]
        if any(value <= 0 for value in counts):
            problems.append(f"{channel} contains a source-horizon cell with N <= 0")
        minimum_cell_n[channel] = min(counts) if counts else 0

        output: dict[str, object] = {
            "channel": channel,
            "model": model_name,
            "display_name": "TCN-PINN",
            "macro_cell_count": len(by_cell),
        }
        finite_counts[channel] = {}
        for metric in TABLE_METRICS:
            mean, finite_count = _finite_mean(
                float(by_cell[key][metric])
                for key in ordered_cells
                if key in by_cell
            )
            output[f"Mean_{metric}"] = mean
            finite_counts[channel][metric] = finite_count
            if finite_count != len(expected_cells):
                problems.append(
                    f"{channel}/{metric} has {finite_count}/{len(expected_cells)} finite cells"
                )
        summary_rows.append(output)

    complete = not problems
    audit = {
        "model": model_name,
        "aggregation": "equal-weight macro average across source-horizon cells",
        "pooled_ALL_rows_used": False,
        "sources": sources,
        "source_count": len(sources),
        "horizons_minutes": horizons,
        "channels": list(CHANNEL_ORDER),
        "expected_cells_per_channel": int(expected_source_count)
        * len(expected_horizons),
        "finite_cell_counts": finite_counts,
        "minimum_cell_N": minimum_cell_n,
        "complete": complete,
        "problems": problems,
    }
    if strict and problems:
        raise RuntimeError("Table-II protocol audit failed: " + "; ".join(problems))
    return summary_rows, audit


def _format_metric(value: object) -> str:
    number = float(value)
    return f"{number:.4f}" if math.isfinite(number) else "--"


def write_table_artifacts(
    metric_rows: list[dict[str, object]],
    output_dir: Path,
    *,
    model_name: str = MODEL_NAME,
    strict: bool = True,
    metrics_csv: Path | None = None,
    formal_claim_allowed: bool | None = None,
) -> tuple[list[dict[str, object]], dict[str, object], dict[str, str]]:
    """Write CSV, Markdown, LaTeX rows, and a machine-readable audit."""

    output_dir.mkdir(parents=True, exist_ok=True)
    summary, audit = summarize_equal_source_horizon(
        metric_rows,
        model_name=model_name,
        strict=strict,
    )
    if metrics_csv is not None and metrics_csv.exists():
        audit["input_metrics_csv"] = str(metrics_csv.resolve())
        audit["input_metrics_sha256"] = hashlib.sha256(metrics_csv.read_bytes()).hexdigest()
    if formal_claim_allowed is None:
        run_summary_path = output_dir / "run_summary.json"
        if run_summary_path.exists():
            run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
            formal_claim_allowed = bool(run_summary.get("formal_claim_allowed", False))
            audit["run_status"] = str(run_summary.get("status", "unknown"))
        else:
            formal_claim_allowed = False
            audit["run_status"] = "missing_run_summary"
    audit["formal_claim_allowed"] = bool(formal_claim_allowed)
    audit["paper_eligible"] = bool(audit["complete"] and formal_claim_allowed)

    csv_path = output_dir / "table02_tcn_pinn_accuracy_robustness.csv"
    tex_path = output_dir / "table02_tcn_pinn_rows.tex"
    md_path = output_dir / "table02_tcn_pinn_accuracy_robustness.md"
    audit_path = output_dir / "table02_tcn_pinn_audit.json"
    _write_csv(csv_path, summary)

    latex_lines = [
        "% Auto-generated TCN-PINN rows; equal-weight source--horizon macro average.",
        (
            "% PAPER-ELIGIBLE FORMAL RESULT"
            if audit["paper_eligible"]
            else "% NOT PAPER-ELIGIBLE: quick, pilot, incomplete, or unaudited run"
        ),
    ]
    markdown_lines = [
        "| Target | Method | Mean MAE | Mean RMSE | Mean R2 | Mean CCC | Mean P90AE | Mean P95AE | Mean WAPE (%) | Mean Spearman rho |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        channel = str(row["channel"])
        values = [_format_metric(row[f"Mean_{metric}"]) for metric in TABLE_METRICS]
        latex_lines.extend(
            [
                f"% {CHANNEL_LABELS[channel]}",
                r"TCN--PINN & " + " & ".join(values) + r" \\",
            ]
        )
        markdown_lines.append(
            "| "
            + " | ".join([CHANNEL_LABELS[channel], "TCN-PINN", *values])
            + " |"
        )
    tex_path.write_text("\n".join(latex_lines) + "\n", encoding="utf-8")
    md_path.write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    paths = {
        "csv": str(csv_path),
        "latex_rows": str(tex_path),
        "markdown": str(md_path),
        "audit": str(audit_path),
    }
    return summary, audit, paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Table-II TCN-PINN rows from a completed V11 run."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Completed run directory containing test_metrics.csv.",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Export partial quick/pilot results while recording audit failures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics_csv = args.run_dir / "test_metrics.csv"
    if not metrics_csv.exists():
        raise FileNotFoundError(metrics_csv)
    rows = _read_csv(metrics_csv)
    summary, audit, paths = write_table_artifacts(
        rows,
        args.run_dir,
        strict=not args.allow_incomplete,
        metrics_csv=metrics_csv,
    )
    print(
        json.dumps(
            {"table_metrics": summary, "protocol_audit": audit, "artifacts": paths},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
