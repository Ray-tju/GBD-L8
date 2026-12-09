#!/usr/bin/env python3
"""Rescore the paired GBD-L8 Table 4 forecasts at disjoint test origins (no fitting)."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from export_tcn_pinn_complete_latex import (
    ALIGNMENT_KEYS, METHOD_LABELS, METHOD_ORDER, SOURCE_LABELS, audit_alignment, write_csv,
)

CHANNELS = ("displacement", "speed", "coherence")
LEADS = (20, 60, 120)
MINUTE = 60_000_000_000
HISTORY = 360 * MINUTE
SCHEDULES = ("earliest_finish", "latest_start")
# Frozen, printed Table 3 test window counts and Table 4 equal-site/horizon MAE, RMSE.
TEST_COUNTS = dict(DWQ=10780, HS=52360, HY=23408, JB=26026, LHL=23628,
                   QK=13706, YC=9548, ZD=66836)
TABLE4 = {
    "displacement": ((1.4568,2.2079),(1.0339,1.5400),(.9494,1.4553),(.4947,1.0978),
                     (.3717,.5719),(.3187,.5422),(.2399,.4495)),
    "speed": ((.0378,.0537),(.0324,.0466),(.0412,.0580),(.0202,.0315),(.0198,.0296),
              (.0241,.0350),(.0217,.0313)),
    "coherence": ((.0603,.1078),(.0611,.1090),(.0624,.1109),(.0439,.0808),
                  (.0458,.0827),(.0479,.0851),(.0496,.0897)),
}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_archive(path, methods):
    """Align by canonical sample index; load only identity, mask, targets and point forecasts."""
    with np.load(path, allow_pickle=False) as z:
        ids = z["sample_index"]
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids) or len(np.unique(ids)) != len(ids):
            raise ValueError(f"Empty or duplicate/noninteger sample indices: {path}")
        order = np.argsort(ids)
        arrays = {}
        for key in ALIGNMENT_KEYS:
            source_key = "mask" if key == "target_mask" and key not in z else key
            arrays[key] = z[source_key][order]
        for method in methods:
            key = "pred_" + method.replace(" ", "_").replace("-", "_")
            arrays[method] = z[key][order]
    return arrays


def validate_arrays(archive):
    n = len(archive["sample_index"])
    for field in ("forecast_origin_time_ns", "forecast_origin_row", "point_id", "source_id"):
        if archive[field].shape != (n,):
            raise ValueError(f"Invalid identity column: {field}")
    origins = archive["forecast_origin_time_ns"]
    if origins.dtype.kind not in "iu" or np.any(origins == np.iinfo(np.int64).min):
        raise ValueError("Missing or invalid integer nanosecond acquisition timestamps")
    mask = archive["target_mask"]
    if mask.shape != (n, 3) or not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Expected a binary [sample, horizon] mask")
    mask = mask.astype(bool, copy=False)
    lead = archive["actual_horizon"]
    if lead.shape != mask.shape or lead.dtype.kind != "f":
        raise ValueError("Expected floating-point actual matched leads in minutes")
    if not np.isfinite(lead[mask]).all() or np.any(lead[mask] <= 0):
        raise ValueError("Invalid matched target time")
    if archive["target"].shape != (n, 3, 3) or not np.isfinite(archive["target"][mask]).all():
        raise ValueError("Invalid three-channel targets on a valid forecast")
    return mask


def choose_origins(origin, end, reverse):
    """Maximum-cardinality interval scheduling. Touching closed intervals conflict."""
    start = origin - HISTORY
    order = np.lexsort((-end, -start)) if reverse else np.lexsort((start, end))
    chosen = np.zeros(len(origin), dtype=bool)
    boundary = None
    for k in order:
        if boundary is None or (end[k] < boundary if reverse else start[k] > boundary):
            chosen[k] = True
            boundary = start[k] if reverse else end[k]
    if np.any(start[chosen][1:] <= end[chosen][:-1]):
        raise AssertionError("Selected intervals intersect")
    return chosen


def schedule_geometry(sites, times, actual_leads, mask):
    """Select all eligible cells at a retained site/origin using ONLY timing and the mask."""
    row_schedules = {s: np.zeros(len(times), dtype=bool) for s in SCHEDULES}
    origin_rows, coverage = [], []
    for site in np.unique(sites):
        eligible = (sites == site) & mask.any(axis=1)
        rows = np.flatnonzero(eligible)
        origins, groups = np.unique(times[rows], return_inverse=True)
        if not len(origins):
            continue
        # Archives store matched lead times as float32 minutes. Guard against a
        # rounded-down duration admitting an interval that touches a target.
        leads = np.max(np.where(mask[rows], actual_leads[rows], 0), axis=1)
        upper = np.nextafter(leads, np.array(np.inf, dtype=leads.dtype)).astype(np.float64)
        last = np.zeros(len(origins), dtype=np.int64)
        np.maximum.at(last, groups, np.ceil(upper * MINUTE).astype(np.int64))
        ends = origins + last
        counts = np.bincount(groups)
        selected = {}
        for name in SCHEDULES:
            keep = choose_origins(origins, ends, reverse=name == "latest_start")
            selected[name] = keep
            row_schedules[name][rows] = keep[groups]
        gaps = np.diff(origins)
        history_overlap = np.maximum(0.0, 1 - gaps / HISTORY)
        coverage.append(dict(site=site, all_windows=int(np.sum(sites == site)),
                             eligible_windows=len(rows), eligible_origins=len(origins),
                             adjacent_pairs=len(gaps),
                             adjacent_pairs_overlapping_360min=int(np.sum(gaps < HISTORY)),
                             mean_adjacent_history_duration_overlap_fraction=(
                                float(np.mean(history_overlap)) if len(gaps) else ""),
                             **{f"{k}_origins": int(np.sum(v)) for k, v in selected.items()},
                             **{f"{k}_windows": int(np.sum(counts[v])) for k, v in selected.items()}))
        for i, origin in enumerate(origins):
            origin_rows.append(dict(site=site, origin_time_ns=int(origin), history_start_ns=int(origin-HISTORY),
                                    latest_target_upper_ns=int(ends[i]), n_windows=int(counts[i]),
                                    **{k: int(v[i]) for k, v in selected.items()}))
    return row_schedules, origin_rows, coverage


def site_scores(method, target, pred, mask, sites, times, schedules):
    if pred.shape != target.shape or not np.isfinite(pred[mask]).all():
        raise ValueError(f"{method}: invalid predictions on the common target mask")
    rows = []
    for site in np.unique(sites):
        ids = np.flatnonzero(sites == site)
        errors = pred[ids].astype(np.float64) - target[ids].astype(np.float64)
        for h, minutes in enumerate(LEADS):
            for schedule, chosen in schedules.items():
                valid = mask[ids, h] & chosen[ids]
                n = int(valid.sum())
                if n:
                    e = errors[valid, h, :]
                    mae = np.abs(e).mean(axis=0)
                    rmse = np.sqrt(np.square(e).mean(axis=0))
                origins = len(np.unique(times[ids[valid]]))
                for c, channel in enumerate(CHANNELS):
                    rows.append(dict(method=method, site=site, horizon_minutes=minutes, channel=channel,
                                     schedule=schedule, windows=n, unique_origins=origins,
                                     MAE=float(mae[c]) if n else "", RMSE=float(rmse[c]) if n else ""))
    return rows


def macros(rows, name):
    """Full & thinned metrics on identical supported site--horizon cells; equal weight per cell."""
    macro, checks = [], []
    for c in CHANNELS:
        full = {(r["site"], r["horizon_minutes"]): r for r in rows
                if r["channel"] == c and r["schedule"] == "all" and r["windows"]}
        for s in ("all", *SCHEDULES):
            sub = [r for r in rows if r["channel"] == c and r["schedule"] == s and r["windows"]]
            if not sub:
                raise ValueError(f"No valid forecasts: {name} {c} {s}")
            ref = [full[(r["site"], r["horizon_minutes"])] for r in sub]
            result = dict(method=name, channel=c, schedule=s, full_supported_site_horizons=len(full),
                          compared_site_horizons=len(sub), retained_windows_x_horizons=sum(r["windows"] for r in sub),
                          reference_windows_x_horizons=sum(r["windows"] for r in ref),
                          minimum_origins_per_compared_site_horizon=min(r["unique_origins"] for r in sub))
            for i, m in enumerate(("MAE", "RMSE")):
                before = float(np.mean([r[m] for r in ref]))
                after = float(np.mean([r[m] for r in sub]))
                result.update({f"all_matched_{m}": before, m: after, f"delta_{m}": after-before,
                               f"delta_{m}_pct": (after-before)*100/before if before else ""})
                if s == "all":
                    method_i = list(PAPER_METHODS.values()).index(name)
                    expected = TABLE4[c][method_i][i]
                    checks.append(dict(method=name, channel=c, metric=m, calculated=after,
                                       paper_printed=expected, matches=abs(expected-after) <= 0.00005001))
            macro.append(result)
    return macro, checks


PAPER_METHODS = {m: ("TCN-PINN" if m == "TCN-PINN" else METHOD_LABELS[m]) for m in METHOD_ORDER}


def run(baseline_run, tcn_run, output, *, diagnostic=False):
    from gbd_l8_spatial_dependence import spatial_rows

    paths = [Path(folder).resolve() / "test_predictions.npz" for folder in (baseline_run, tcn_run)]
    dest = Path(output).resolve()
    # A failed or interrupted invocation never leaves part of a prior successful paper table.
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError(f"Use a fresh output directory: {dest}")
    baseline = read_archive(paths[0], METHOD_ORDER[:-1])
    tcn = read_archive(paths[1], METHOD_ORDER[-1:])
    alignment = audit_alignment(tcn, baseline)
    mask = validate_arrays(baseline)
    target = baseline["target"]
    sites = baseline["source_id"].astype(str)
    times = baseline["forecast_origin_time_ns"]
    # Check that each canonical window has just one vote at this cell/origin.
    for site in np.unique(sites):
        rows = sites == site
        if len(np.unique(np.column_stack((times[rows], baseline["point_id"][rows])), axis=0)) != rows.sum():
            raise ValueError(f"{site}: duplicate cell + forecast-origin windows")
    schedules, origins, coverage = schedule_geometry(sites, times, baseline["actual_horizon"], mask)
    schedules = {"all": np.ones(len(sites), dtype=bool), **schedules}
    cells, summary, paper, spatial = [], [], [], []
    for method, name in PAPER_METHODS.items():
        pred = (tcn if method == "TCN-PINN" else baseline)[method]
        scores = site_scores(name, target, pred, mask, sites, times, schedules)
        aggregate, checks = macros(scores, name)
        cells.extend(scores)
        summary.extend(aggregate)
        paper.extend(checks)
        spatial.extend(spatial_rows(name, target, pred, mask, sites, baseline["point_id"], times,
                                    horizons=LEADS, channels=CHANNELS))
    counts = {SOURCE_LABELS.get(str(s), str(s)): int((sites == s).sum()) for s in np.unique(sites)}
    count_match = counts == TEST_COUNTS
    all_24 = all(r["compared_site_horizons"] == 24 for r in summary if r["schedule"] == "all")
    scores_match = set(counts) == set(TEST_COUNTS) and all_24 and all(r["matches"] for r in paper)
    status = "submission_mismatch"
    if scores_match:
        status = "table3_table4_matched" if count_match else "table4_metrics_matched_cohort_unverified"
    audit = dict(
        status="diagnostic" if diagnostic else status,
        table4_mae_rmse_reproduced=scores_match, table3_counts_match=count_match,
        table3_test_counts=TEST_COUNTS, archive_counts=counts,
        cohort_note="Table 3 counts registered test windows. The archives contain evaluated windows. "
                    "If their counts differ, reconcile the evaluated subset and filters against the "
                    "original test manifest before using the sensitivity results in the response. "
                    "Rounded score matches do not establish checkpoint or sample provenance.",
        alignment=alignment, archives=[dict(path=str(p), sha256=file_hash(p)) for p in paths],
        protocol="At each site, choose common origins by closed interval scheduling using forecast origin minus "
                 "360 min through the largest valid actual lead across its windows and horizons. "
                 "Advance the stored lead by one floating-point ULP to guard against timestamp rounding. "
                 "Score all eligible cells at those origins on the common target mask. Earliest finish is primary; "
                 "latest start is a pre-specified phase check. No forecasts or error values enter either schedule.",
        inference="Descriptive paired sensitivity on fixed models and test cells. The schedules do not withhold "
                  "training dates and the analysis does not estimate future-period generalization.",
        counts_unit="A test window is one cell at one origin. A target forecasts one window/horizon. "
                    "The same site/origin is counted once per horizon in site_horizon metrics.",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        (stage/"overlap_audit.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
        write_csv(stage/"table4_check.csv", paper)
        if diagnostic or scores_match:
            write_csv(stage/"overlap_macro.csv", summary)
            write_csv(stage/"overlap_site_horizon.csv", cells)
            write_csv(stage/"origin_coverage.csv", coverage)
            write_csv(stage/"origin_selection.csv", origins)
            write_csv(stage/"same_date_error_correlation.csv", spatial)
        if dest.exists():
            dest.rmdir()  # Succeeds only if it is still empty.
        stage.rename(dest)
    if not diagnostic and not scores_match:
        raise ValueError(f"Archives do not reproduce the eight-site Table 4 MAE and RMSE. "
                         f"See {dest/'overlap_audit.json'} and table4_check.csv. "
                         "To study a different cohort explicitly use --diagnostic with a separate output.")
    print(f"{audit['status']}: {len(times):,} test windows; {dest/'overlap_macro.csv'}")
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-run", type=Path, required=True, help="Six-baseline test archive directory")
    p.add_argument("--tcn-run", type=Path, required=True, help="TCN-PINN test archive directory")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--diagnostic", action="store_true", help="Explicitly allow a non-submission cohort")
    args = p.parse_args()
    run(args.baseline_run, args.tcn_run, args.output, diagnostic=args.diagnostic)
