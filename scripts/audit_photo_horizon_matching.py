"""Audit Eq. (10) against the original GBD-L8 spatial_dense window manifest."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

import numpy as np
import torch

if Path(__file__).resolve().parent.name == "scripts":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from landslide_sota.data.robust_v2_forecast import (
    ForecastNormalization, RobustForecastWindowDataset, _nearest_future_index,
)

from landslide_sota.site_names import CORE_SITE_LABELS as SITES


HORIZONS = (20, 60, 120)
SPLITS = ("train", "val", "test")
NS_MIN = 60_000_000_000


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def histogram_stats(hist, horizon):
    ns = np.array(sorted(hist), dtype=np.int64)
    weights = np.array([hist[int(x)] for x in ns], dtype=np.int64)
    if not weights.sum():
        raise ValueError("No valid targets")
    delta = np.repeat(ns, weights) / NS_MIN
    p05, p25, median, p75, p95 = np.percentile(delta, [5, 25, 50, 75, 95])
    return dict(actual_p05_min=horizon+p05, actual_median_min=horizon+median,
                actual_p95_min=horizon+p95, deviation_mean_min=delta.mean(),
                deviation_p05_min=p05, deviation_p25_min=p25, deviation_median_min=median,
                deviation_p75_min=p75, deviation_p95_min=p95, deviation_min_min=delta.min(),
                deviation_max_min=delta.max(), abs_deviation_median_min=np.median(np.abs(delta)),
                abs_deviation_p95_min=np.percentile(np.abs(delta), 95),
                abs_deviation_max_min=np.abs(delta).max(), early_n=int(weights[ns < 0].sum()),
                exact_n=int(weights[ns == 0].sum()), late_n=int(weights[ns > 0].sum()))


def audit_site(case, ids, samples, native_mask, factor, minimum):
    times = np.asarray(case["timestamps_ns"], dtype=np.int64)
    if not np.all(np.diff(times) > 0):
        raise ValueError("Acquisition times must increase strictly")
    cadence = float(case["native_cadence_min"])
    tolerance = max(minimum, factor*cadence)
    ends = samples["end_index"][ids]
    points = samples["point_id"][ids]
    origins, inverse = np.unique(ends, return_inverse=True)
    origin_set = set(origins.tolist())
    if len(np.unique(ends.astype(np.int64)*case["raw"].shape[1]+points)) != len(ids):
        raise ValueError("Duplicate candidate cell/origin pair")
    segments = case["segment_ids"]
    stats = {}
    for col, horizon in enumerate(HORIZONS):
        reasons = np.zeros(len(origins), dtype=np.uint8)
        future = np.zeros(len(origins), dtype=np.int64)
        error_ns = np.zeros(len(origins), dtype=np.int64)
        for j, origin in enumerate(origins):
            target, _ = _nearest_future_index(times, int(origin), horizon, cadence, factor, minimum)
            if target < 0:
                reasons[j] = 1
            elif segments[target] != segments[origin]:
                reasons[j] = 2
            elif target not in origin_set:
                reasons[j] = 3
            else:
                future[j] = target
                error_ns[j] = times[target]-times[origin]-horizon*NS_MIN
                if abs(int(error_ns[j])) / NS_MIN > tolerance + 1e-9:
                    raise ValueError("Accepted match exceeds the site's tolerance")
        reason = reasons[inverse]
        temporal_ok = reason == 0
        finite = np.isfinite(case["raw"][future[inverse[temporal_ok]], points[temporal_ok], :3]).all(axis=1)
        reason[np.flatnonzero(temporal_ok)[~finite]] = 4
        valid = reason == 0
        # Independently compare every reconstructed validity flag with the masks used by the forecasting loader.
        np.testing.assert_array_equal(valid, native_mask[:,col])
        frequencies = np.bincount(inverse[valid], minlength=len(origins))
        hist = Counter()
        for offset, count in zip(error_ns[frequencies > 0], frequencies[frequencies > 0]):
            hist[int(offset)] += int(count)
        counts = Counter(candidate_windows=len(ids), windows_with_any_target=int(native_mask.any(axis=1).sum()),
                         valid_targets=int(valid.sum()), no_future_within_tolerance=int((reason == 1).sum()),
                         different_continuous_segment=int((reason == 2).sum()),
                         target_outside_allowed_origin_rows=int((reason == 3).sum()),
                         nonfinite_target_channels=int((reason == 4).sum()))
        assert sum(hist.values()) == counts["valid_targets"]
        stats[horizon] = counts, hist
    return stats


def compute(data):
    plan = data["splits"]["joint_all_sources"]
    cases = data["cases"]
    if {case["source_id"] for case in cases} != set(SITES) or len(cases) != len(SITES):
        raise ValueError("This audit requires all eight original GBD-L8 sites")
    cfg = data["config"]
    factor, minimum = cfg["horizon_tolerance_factor"], cfg["horizon_tolerance_min_minutes"]
    if (factor, minimum) != (.5, 2.) or tuple(data["channels"]) != ("displacement","speed","coherence"):
        raise ValueError("Dataset configuration differs from the submitted Eq. (10)")
    samples = data["samples"]
    all_ids = np.concatenate([plan[k] for k in SPLITS])
    np.testing.assert_array_equal(np.sort(all_ids), np.arange(len(samples["end_index"])))
    if not np.all(samples["window_size"][all_ids] == 360):
        raise ValueError("A manifest entry has a noncanonical history length")
    # No model inputs or normalization statistics are used to form a target mask.
    norm = ForecastNormalization(mean=np.zeros(3), std=np.ones(3), sample_count=0, fitted_experiment="mask_only")
    cells, cadence_info = {}, {}
    for split in SPLITS:
        ids = np.asarray(plan[split], dtype=np.int64)
        ds = RobustForecastWindowDataset(data, "joint_all_sources", split, norm, HORIZONS,
                indices=ids, require_all_channels=True, target_row_policy="exact_origin_rows", feature_set="lite",
                precomputed_global_spatial_context_by_source={}, precomputed_source_spatial_metadata={})
        full_mask = np.zeros((len(samples["end_index"]), len(HORIZONS)), dtype=bool)
        full_mask[ds.indices] = ds.target_validity_mask
        for k, case in enumerate(cases):
            site = SITES[case["source_id"]]
            site_ids = ids[samples["source_index"][ids] == k]
            cadence = float(case["native_cadence_min"])
            cadence_info[site] = cadence, max(minimum, factor*cadence)
            for h, pair in audit_site(case,site_ids,samples,full_mask[site_ids],factor,minimum).items():
                cells[split,site,h] = pair
        print(f"{split}: {len(ids):,} manifest windows; {len(ds):,} with any valid target", flush=True)
    rows, hist_rows = [], []
    for split in ("all", *SPLITS):
        partitions = SPLITS if split == "all" else (split,)
        for site in (*SITES.values(), "Pooled"):
            sites = SITES.values() if site == "Pooled" else (site,)
            for h in HORIZONS:
                counts, hist = Counter(), Counter()
                for s in partitions:
                    for loc in sites:
                        n, offsets = cells[s,loc,h]
                        counts.update(n)
                        hist.update(offsets)
                valid, total = counts["valid_targets"], counts["candidate_windows"]
                cadence, tolerance = cadence_info.get(site, ("",""))
                assert valid + sum(counts[k] for k in ("no_future_within_tolerance", "different_continuous_segment",
                                    "target_outside_allowed_origin_rows","nonfinite_target_channels")) == total
                rows.append(dict(split=split,site=site,cadence_min=cadence,tolerance_min=tolerance,
                                 horizon_min=h,**counts,valid_pct=100*valid/total,
                                 **histogram_stats(hist,h)))
                hist_rows.extend(dict(split=split,site=site,horizon_min=h,deviation_ns=ns,
                                      deviation_min=ns/NS_MIN,valid_target_count=n) for ns,n in sorted(hist.items()))
    return rows, hist_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path, required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    rows, hist = compute(data)
    args.output.mkdir(parents=True,exist_ok=True)
    save_csv(args.output/"horizon_matching_summary.csv",rows)
    save_csv(args.output/"horizon_deviation_frequencies.csv",hist)
    for r in rows:
        if r["site"] == "Pooled" and r["split"] in ("all","test"):
            print(f"{r['split']:5} {r['horizon_min']:3} min | {r['valid_targets']:,}/{r['candidate_windows']:,} "
                  f"({r['valid_pct']:.2f}%) | actual P5/median/P95 {r['actual_p05_min']:.2f}, "
                  f"{r['actual_median_min']:.2f}, {r['actual_p95_min']:.2f} | "
                  f"P95 absolute deviation {r['abs_deviation_p95_min']:.2f} min")


if __name__ == "__main__":
    main()
