#!/usr/bin/env python3
"""Export a complete seven-method TCN-PINN paper-results LaTeX package.

The exporter merges the frozen V11 baseline archive with the independently
trained TCN-PINN archive only after proving that their sample identities,
targets, masks, and horizons are exactly aligned.  Metrics are macro-averaged
with equal weight over eight sources and three forecast horizons.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


from landslide_sota.site_names import CORE_SITE_LABELS as SOURCE_LABELS


SOURCE_ORDER = tuple(SOURCE_LABELS)
CHANNEL_ORDER = ("displacement", "coherence", "speed")
CHANNEL_TITLES = {
    "displacement": "Displacement",
    "coherence": "Coherence",
    "speed": "Deformation speed",
}
METHOD_ORDER = (
    "Persistence",
    "Physics-Kinematic",
    "Physics-Linear-Trend",
    "Patch-Transformer",
    "Time-Aware TCN",
    "UniSTK-Net",
    "TCN-PINN",
)
METHOD_LABELS = {
    "Persistence": "Persistence",
    "Physics-Kinematic": "Physics-Kinematic",
    "Physics-Linear-Trend": "Linear-Trend",
    "Patch-Transformer": "PatchTST-Fusion",
    "Time-Aware TCN": "Time-Aware TCN",
    "UniSTK-Net": "UniSTK-Net",
    "TCN-PINN": "TCN-PINN",
}
METRICS = (
    "MAE",
    "RMSE",
    "R2",
    "CCC",
    "P90AE",
    "P95AE",
    "WAPE",
    "SpearmanR",
)
HIGHER_IS_BETTER = {"R2", "CCC", "SpearmanR"}
ALIGNMENT_KEYS = (
    "sample_index",
    "source_id",
    "point_id",
    "forecast_origin_row",
    "forecast_origin_time_ns",
    "target",
    "target_mask",
    "actual_horizon",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tcn-run", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def array_hash(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def load_archive(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        result = {key: np.asarray(archive[key]) for key in archive.files}
    if "target_mask" not in result and "mask" in result:
        result["target_mask"] = np.asarray(result["mask"], dtype=bool)
    return result


def audit_alignment(
    tcn_archive: dict[str, np.ndarray],
    baseline_archive: dict[str, np.ndarray],
) -> dict[str, object]:
    rows: dict[str, object] = {}
    for key in ALIGNMENT_KEYS:
        if key not in tcn_archive or key not in baseline_archive:
            raise RuntimeError(f"Alignment key missing from an archive: {key}")
        left = tcn_archive[key]
        right = baseline_archive[key]
        if left.dtype.kind in {"f", "c"}:
            equal = bool(np.array_equal(left, right, equal_nan=True))
        else:
            equal = bool(np.array_equal(left, right))
        rows[key] = {
            "equal": equal,
            "shape_tcn": list(left.shape),
            "shape_baseline": list(right.shape),
            "sha256_tcn": array_hash(left),
            "sha256_baseline": array_hash(right),
        }
        if not equal:
            raise RuntimeError(f"Frozen-test alignment failed for {key}")
    return {
        "aligned": True,
        "sample_count": int(len(tcn_archive["sample_index"])),
        "keys": rows,
    }


def normalize_metric_row(row: dict[str, str]) -> dict[str, object]:
    return {
        "source_id": row["source_id"],
        "model": row["model"],
        "horizon_minutes": float(row["horizon_minutes"]),
        "channel": row["channel"],
        **{metric: float(row[metric]) for metric in METRICS},
        "N": int(float(row["N"])),
    }


def load_metric_rows(tcn_run: Path, baseline_run: Path) -> list[dict[str, object]]:
    baseline_rows = [
        normalize_metric_row(row)
        for row in read_csv(baseline_run / "comparison_metrics_by_source.csv")
        if row["split"] == "test"
        and row["model"] in METHOD_ORDER[:-1]
        and row["source_id"] in SOURCE_ORDER
    ]
    tcn_rows = [
        normalize_metric_row(row)
        for row in read_csv(tcn_run / "test_metrics.csv")
        if row["split"] == "test"
        and row["model"] == "TCN-PINN"
        and row["source_id"] in SOURCE_ORDER
    ]
    rows = baseline_rows + tcn_rows
    expected = len(SOURCE_ORDER) * 3 * len(CHANNEL_ORDER)
    for method in METHOD_ORDER:
        count = sum(row["model"] == method for row in rows)
        if count != expected:
            raise RuntimeError(
                f"Expected {expected} source-horizon-channel cells for {method}, "
                f"found {count}"
            )
    return rows


def aggregate(
    rows: list[dict[str, object]],
    *,
    source: str | None = None,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for channel in CHANNEL_ORDER:
        for method in METHOD_ORDER:
            selected = [
                row
                for row in rows
                if row["channel"] == channel
                and row["model"] == method
                and (source is None or row["source_id"] == source)
            ]
            expected = 24 if source is None else 3
            if len(selected) != expected:
                raise RuntimeError(
                    f"Expected {expected} cells for {source or 'ALL'} / "
                    f"{channel} / {method}, found {len(selected)}"
                )
            output.append(
                {
                    "source_id": source or "ALL_MACRO",
                    "source_label": SOURCE_LABELS.get(source or "", "ALL"),
                    "channel": channel,
                    "model": method,
                    "display_name": METHOD_LABELS[method],
                    "macro_cell_count": len(selected),
                    **{
                        metric: float(
                            np.mean([float(row[metric]) for row in selected])
                        )
                        for metric in METRICS
                    },
                }
            )
    return output


def format_value(value: float, metric: str) -> str:
    if metric in {"R2", "CCC", "SpearmanR"} and value < 0:
        return f"$-{abs(value):.4f}$"
    return f"{value:.4f}"


def ranked_latex(
    value: float,
    metric: str,
    values: list[float],
) -> str:
    reverse = metric in HIGHER_IS_BETTER
    ordered = sorted(values, reverse=reverse)
    best, second = ordered[0], ordered[1]
    text = format_value(value, metric)
    if np.isclose(value, best, rtol=1e-10, atol=1e-12):
        return rf"\textbf{{{text}}}"
    if np.isclose(value, second, rtol=1e-10, atol=1e-12):
        return rf"\underline{{{text}}}"
    return text


def overall_table_latex(overall: list[dict[str, object]]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Overall prediction performance for displacement, coherence and deformation speed across accuracy and robustness metrics.}",
        r"\label{tab:tcn_pinn_overall_performance}",
        r"\begingroup",
        r"\fontsize{7.8pt}{8.9pt}\selectfont",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\renewcommand{\arraystretch}{1.03}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textbf{Accuracy}} & \multicolumn{4}{c}{\textbf{Robustness}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"\textbf{Method} & \textbf{Mean MAE $\downarrow$} & \textbf{Mean RMSE $\downarrow$} & \textbf{Mean $R^2$ $\uparrow$} & \textbf{Mean CCC $\uparrow$} & \textbf{Mean P90AE $\downarrow$} & \textbf{Mean P95AE $\downarrow$} & \textbf{Mean WAPE (\%) $\downarrow$} & \textbf{Mean $\rho_s$ $\uparrow$} \\",
        r"\midrule",
    ]
    metric_order = METRICS
    for section_index, channel in enumerate(CHANNEL_ORDER):
        if section_index:
            lines.append(r"\midrule")
        lines.append(
            rf"\multicolumn{{9}}{{@{{}}l}}{{\textbf{{({chr(97 + section_index)}) {CHANNEL_TITLES[channel]}}}}} \\"
        )
        channel_rows = [row for row in overall if row["channel"] == channel]
        values_by_metric = {
            metric: [float(row[metric]) for row in channel_rows]
            for metric in metric_order
        }
        for method in METHOD_ORDER:
            row = next(item for item in channel_rows if item["model"] == method)
            label = METHOD_LABELS[method]
            cells = [
                ranked_latex(
                    float(row[metric]), metric, values_by_metric[metric]
                )
                for metric in metric_order
            ]
            lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}",
            r"\begin{minipage}{0.98\textwidth}",
            r"\footnotesize",
            r"\textit{Note:} Metrics are computed independently for each of the eight monitoring sources and three prediction horizons (20, 60 and 120 min), and are then macro-averaged with equal source--horizon weight. Best and second-best values are shown in bold and underlined, respectively. All methods are implemented and evaluated in the same framework using identical frozen test samples, target values, masks and horizons. Method references: Persistence \cite{schubert1992persistence}, Physics-Kinematic \cite{yang2021prediction}, Linear-Trend \cite{liu2024landslide}, PatchTST-Fusion \cite{xia2026interpretable}, Time-Aware TCN \cite{huang2022displacement} and UniSTK-Net \cite{an2026unified}.",
            r"\end{minipage}",
            r"\endgroup",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines)


def source_subtable(
    source: str,
    letter: str,
    source_rows: list[dict[str, object]],
) -> list[str]:
    metric_pairs = (
        ("displacement", "MAE"),
        ("displacement", "P95AE"),
        ("speed", "MAE"),
        ("speed", "P95AE"),
        ("coherence", "MAE"),
        ("coherence", "P95AE"),
    )
    values = {
        pair: [
            float(row[pair[1]])
            for row in source_rows
            if row["channel"] == pair[0]
        ]
        for pair in metric_pairs
    }
    lines = [
        r"\begin{minipage}[t]{0.495\textwidth}",
        rf"\centering\textbf{{({letter}) {SOURCE_LABELS[source]} Dataset}}\\[-2pt]",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{\textbf{Displacement}} & \multicolumn{2}{c}{\textbf{Speed}} & \multicolumn{2}{c}{\textbf{Coherence}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"\textbf{Method} & \textbf{MAE $\downarrow$} & \textbf{P95AE $\downarrow$} & \textbf{MAE $\downarrow$} & \textbf{P95AE $\downarrow$} & \textbf{MAE $\downarrow$} & \textbf{P95AE $\downarrow$} \\",
        r"\midrule",
    ]
    for method in METHOD_ORDER:
        label = METHOD_LABELS[method]
        cells: list[str] = []
        for channel, metric in metric_pairs:
            row = next(
                item
                for item in source_rows
                if item["channel"] == channel and item["model"] == method
            )
            cells.append(
                ranked_latex(float(row[metric]), metric, values[(channel, metric)])
            )
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{minipage}"])
    return lines


def sourcewise_table_latex(
    source_aggregates: dict[str, list[dict[str, object]]],
) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Source-wise prediction performance for displacement, coherence and deformation speed averaged across the 20-, 60-, and 120-min horizons.}",
        r"\label{tab:tcn_pinn_sourcewise}",
        r"\begingroup",
        r"\fontsize{5.7pt}{6.3pt}\selectfont",
        r"\setlength{\tabcolsep}{1.2pt}",
        r"\renewcommand{\arraystretch}{1.00}",
    ]
    for index, source in enumerate(SOURCE_ORDER):
        lines.extend(
            source_subtable(
                source,
                chr(97 + index),
                source_aggregates[source],
            )
        )
        if index % 2 == 0:
            lines.append(r"\hfill")
        elif index != len(SOURCE_ORDER) - 1:
            lines.append(r"\par\vspace{3pt}")
    lines.extend(
        [
            r"\par\vspace{2pt}",
            r"\begin{minipage}{0.98\textwidth}",
            r"\footnotesize",
            r"\textit{Note:} Each entry is computed independently at 20, 60 and 120 min and then averaged with equal horizon weight on the same frozen test samples. Bold and underlined values denote the best and second-best results within each source and metric, respectively.",
            r"\end{minipage}",
            r"\endgroup",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines)


def manuscript_latex(
    overall: list[dict[str, object]],
    source_aggregates: dict[str, list[dict[str, object]]],
) -> str:
    return "\n\n".join((
        "% Required packages: booktabs, graphicx",
        overall_table_latex(overall),
        sourcewise_table_latex(source_aggregates),
    )) + "\n"


def main() -> None:
    args = parse_args()
    tcn_run = args.tcn_run.resolve()
    baseline_run = args.baseline_run.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else (tcn_run / "paper_results" / "complete_7methods")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    tcn_archive = load_archive(tcn_run / "test_predictions.npz")
    baseline_archive = load_archive(baseline_run / "test_predictions.npz")
    alignment = audit_alignment(tcn_archive, baseline_archive)

    rows = load_metric_rows(tcn_run, baseline_run)
    overall = aggregate(rows)
    source_aggregates = {source: aggregate(rows, source=source) for source in SOURCE_ORDER}
    source_rows = [row for source in SOURCE_ORDER for row in source_aggregates[source]]

    write_csv(output_dir / "table02_overall_7methods.csv", overall)
    write_csv(output_dir / "table03_sourcewise_7methods.csv", source_rows)

    tex = manuscript_latex(overall, source_aggregates)
    tex_path = output_dir / "tcn_pinn_complete_results.tex"
    tex_path.write_text(tex, encoding="utf-8")

    audit = {
        "status": "complete",
        "published_scores_checked": False,
        "tcn_run": str(tcn_run),
        "baseline_run": str(baseline_run),
        "alignment": alignment,
        "methods": list(METHOD_ORDER),
        "sources": list(SOURCE_ORDER),
        "horizons_minutes": [20, 60, 120],
        "aggregation": "equal-weight macro average over source-horizon cells",
        "outputs": {
            "latex": str(tex_path),
            "overall_csv": str(output_dir / "table02_overall_7methods.csv"),
            "sourcewise_csv": str(output_dir / "table03_sourcewise_7methods.csv"),
        },
    }
    (output_dir / "COMPLETE_RESULTS_AUDIT.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(tex_path)


if __name__ == "__main__":
    main()
