"""Aggregate and print the eight-site benchmark tables."""

import csv
import json
import math
import os
import shutil
import sys

import numpy as np

from landslide_sota.site_names import PAPER_TO_LEGACY
from scripts.export_tcn_pinn_complete_latex import HIGHER_IS_BETTER, METHOD_LABELS, METHOD_ORDER, METRICS, SOURCE_LABELS, SOURCE_ORDER

METHODS = tuple(METHOD_LABELS[k] for k in METHOD_ORDER)
CHANNELS = (("displacement", "Displacement (mm)"), ("speed", "Velocity (mm/min)"), ("coherence", "Coherence (1)"))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def summarize(rows, keys):
    groups = {}
    for row in rows:
        group = tuple(row[key] for key in keys)
        groups.setdefault(group, []).append(row)
    result = []
    for group, members in groups.items():
        entry = dict(zip(keys, group))
        entry["N_sum"] = sum(row["N"] for row in members)
        entry["site_horizon_cells"] = len(members)
        for metric in METRICS:
            values = np.asarray([row[metric] for row in members], dtype=float)
            finite = values[np.isfinite(values)]
            entry[metric] = float(finite.mean()) if len(finite) else float("nan")
            entry[metric + "_valid_groups"] = len(finite)
        result.append(entry)
    return result


def read_scores(path, by_site):
    index = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            method = row.get("display_name") or row["method"]
            site = PAPER_TO_LEGACY.get(row["source_id"], row["source_id"]) if by_site else None
            key = (site, method, row["channel"])
            count = row.get("macro_cell_count") or row["site_horizon_cells"]
            if key in index or int(count) != (3 if by_site else 24):
                raise ValueError(f"{path}: duplicate row or wrong number of site/horizon cells for {key}")
            index[key] = {k: float(row[k]) if row[k].strip() else math.nan for k in METRICS}
    return index


def panel(title, headers, metric_names, rows, styled):
    ranks = []
    formatted = []
    widths = []
    for column, metric in enumerate(metric_names):
        values = [row[column] for row in rows]
        ordered = sorted({v for v in values if math.isfinite(v)}, reverse=metric in HIGHER_IS_BETTER)
        ranks.append({value: r for r, value in enumerate(ordered[:2], 1)})
        numbers = [f"{v:.4f}" if math.isfinite(v) else "n.a." for v in values]
        formatted.append(numbers)
        widths.append(max(len(headers[column]), max(map(len, numbers)) + 1))
    label_width = max(map(len, METHODS))
    header = "Method".ljust(label_width) + "  " + "  ".join(h.rjust(w) for h, w in zip(headers, widths))
    width = max(len(header), len(title))
    lines = [title.ljust(width), header.ljust(width), "-" * width]
    for i, method in enumerate(METHODS):
        cells = []
        for j, value in enumerate(rows[i]):
            rank = ranks[j].get(value)
            number = formatted[j][i]
            if styled and rank:
                number = f"\033[{1 if rank == 1 else 4}m{number.rjust(widths[j])}\033[0m"
            else:
                tag = {1: "*", 2: "+"}.get(rank, "") if not styled else ""
                number = (number + tag).rjust(widths[j])
            cells.append(number)
        lines.append(f"{method:<{label_width}}  " + "  ".join(cells))
    return lines


def print_tables(root, macro_path, site_path, diagnostic=False):
    overall = read_scores(macro_path, by_site=False)
    by_site = read_scores(site_path, by_site=True)
    sites = {key[0] for key in by_site}
    if sites == set(SOURCE_ORDER):
        sites = SOURCE_ORDER
    elif diagnostic and len(sites) == 8:
        sites = sorted(sites)
    else:
        raise ValueError(f"Expected the eight PHOTO development sites; found {sorted(sites)}")
    keys = [(m, c) for m in METHODS for c, _ in CHANNELS]
    if (set(overall) != {(None, m, c) for m, c in keys}
            or set(by_site) != {(s, m, c) for s in sites for m, c in keys}):
        raise ValueError("Missing or unexpected method/target rows in the requested run.")
    styled = sys.stdout.isatty() and os.environ.get("TERM") != "dumb" and "NO_COLOR" not in os.environ
    print(f"Run: {root}\nMetrics: {macro_path.parent}")
    benchmark = root / "benchmark_run.json"
    protocol = load_json(benchmark).get("training_protocol", {}) if benchmark.is_file() else {}
    run_label = "development evaluation"
    if (root / "replay_manifest.json").is_file() or (root / "replay_audit.json").is_file():
        run_label = "replay of the released checkpoints"
    elif protocol.get("dual_anchor"):
        run_label = "dual-anchor experiment"
        print("Dual-anchor variant: hindcast-gated Linear-Trend displacement and 120-minute median coherence.")
    elif protocol.get("linear_residual"):
        run_label = "linear-residual experiment"
        print("All four learning methods use the Linear-Trend displacement residual variant.")
    elif protocol:
        run_label = "retrained benchmark"
    if protocol.get("auto_batch"):
        run_label += ", automatic training batch"
    if diagnostic:
        print("Diagnostic run")
    print("Bold = best, underline = second" if styled else "* = best, + = second")
    print(f"\nTable 6 ({run_label}) | 8 sites x 3 horizons (20, 60, 120 min)")
    headers = ("MAE", "RMSE", "R2", "CCC", "P90AE", "P95AE", "WAPE(%)", "Spearman")
    for i, (ch, title) in enumerate(CHANNELS):
        values = [[overall[None, m, ch][k] for k in METRICS] for m in METHODS]
        print("\n" + "\n".join(panel(f"({chr(97+i)}) {title}", headers, METRICS, values, styled)))
    print(f"\nTable 9 ({run_label}) | D = displacement, V = velocity, C = coherence")
    pairs = [(ch, k) for ch, _ in CHANNELS for k in ("MAE", "P95AE")]
    headers = ("D_MAE", "D_P95AE", "V_MAE", "V_P95AE", "C_MAE", "C_P95AE")
    panels = []
    for i, site in enumerate(sites):
        values = [[by_site[site, m, ch][k] for ch, k in pairs] for m in METHODS]
        panels.append(panel(f"({chr(97+i)}) {SOURCE_LABELS.get(site, site)}", headers,
                            [k for _, k in pairs], values, styled))
    cols = shutil.get_terminal_size(fallback=(100, 24)).columns
    for left, right in zip(panels[::2], panels[1::2]):
        if len(left[0]) + len(right[0]) + 4 <= cols:
            print("\n" + "\n".join(a + "    " + b for a, b in zip(left, right)))
        else:
            print("\n" + "\n".join(left) + "\n\n" + "\n".join(right))
