"""Evaluate the causal Linear-Trend baseline with an ordinary least-squares intercept."""

import numpy as np

from photo_displacement_candidates import _fit
from run_photo_window_transfer import HORIZONS, load_tensor

OLS = "OLS with fitted intercept, no limit"


def predict(time, history, leads):
    recent = time >= -120.
    if recent.sum() < 2:
        recent = time >= -360.
    t = time[recent]
    y = history[recent].astype(np.float64)
    last = history[-1, :, None]
    floor = last - .35
    _, weighted = _fit(t, y, np.exp(t[:, None] / 120.))
    intercept, ordinary = _fit(t, y, np.ones((len(t), 1)))
    weighted_line = last + leads * weighted.astype(np.float32)[:, None]
    ordinary_line = last + leads * ordinary.astype(np.float32)[:, None]
    return {
        "Persistence": np.broadcast_to(last, leads.shape),
        "Published trend": np.maximum(weighted_line, floor),
        "Uniform weights": np.maximum(ordinary_line, floor),
        "No backtrack limit": weighted_line,
        "Uniform weights, no limit": ordinary_line,
        OLS: intercept[:, None] + leads * ordinary[:, None],
    }


def ols_displacement(data, sample_ids, leads):
    """Apply the same causal free-intercept displacement trend to every cohort."""
    samples = data["samples"]
    source, starts, ends, points = (samples[key][sample_ids] for key in
                                  ("source_index", "start_index", "end_index", "point_id"))
    result = np.empty(leads.shape, dtype=np.float64)
    for index in np.unique(source):
        case = data["cases"][int(index)]
        positions = np.flatnonzero(source == index)
        order = positions[np.lexsort((starts[positions], ends[positions]))]
        boundaries = np.flatnonzero(
            (np.diff(starts[order]) != 0) | (np.diff(ends[order]) != 0)
        ) + 1
        for group in np.split(order, boundaries):
            first, end = starts[group[0]], ends[group[0]]
            timestamps = case["timestamps_ns"][first:end + 1]
            elapsed = ((timestamps - timestamps[-1]) / 60e9).astype(np.float32).astype(np.float64)
            history = case["raw"][first:end + 1, points[group], 0]
            result[group] = predict(elapsed, history, leads[group])[OLS]
    return result


def development_ols_scores(data, archive=None):
    """Score OLS against the physical targets on the canonical development test split."""
    from photo_displacement_candidates import iter_sites
    from train_robust_v2_forecast import regression_metrics

    if archive is not None:
        archived_ids = archive["sample_index"]
        order = np.argsort(archived_ids)
    scores = {}
    window_count = 0
    for site, batch in iter_sites(data, "joint_all_sources", "test"):
        ids = batch["sample_index"]
        leads, mask = batch["actual_horizon"], batch["target_mask"]
        if archive is not None:
            matching = order[np.searchsorted(archived_ids[order], ids)]
            np.testing.assert_array_equal(archived_ids[matching], ids)
            np.testing.assert_array_equal(archive["actual_horizon"][matching], leads)
            np.testing.assert_array_equal(archive["target_mask"][matching], mask)
        predictions = ols_displacement(data, ids, leads)
        for index, horizon in enumerate(HORIZONS):
            keep = mask[:, index]
            if not keep.any():
                raise ValueError(f"{site} has no valid {horizon:g}-minute displacement targets")
            scores[site, int(horizon)] = regression_metrics(batch["target"][keep, index], predictions[keep, index])
        window_count += len(ids)
    if archive is not None and window_count != len(archived_ids):
        raise ValueError("The OLS and benchmark development cohorts differ")
    return scores, window_count
