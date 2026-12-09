"""Recover aligned physical targets and evaluate a frozen local-history predictor."""

import numpy as np

from photo_displacement_candidates import HORIZONS
from run_photo_local_transfer import features, predict


def forecast_site(data, batch, fitted, predictor=None):
    """Frozen D/C forecasts from same-cell histories and the supplied forecasting leads."""
    samples = data["samples"]
    ids = batch["sample_index"]
    starts, ends, points = (samples[key][ids] for key in ("start_index", "end_index", "point_id"))
    case = data["cases"][samples["source_index"][ids[0]]]
    clock = np.asarray(case["timestamps_ns"])
    raw = case["raw"]
    leads = batch["actual_horizon"]
    forecast = batch["prediction"]
    linear = forecast[..., 1]
    median = np.empty(len(ids), dtype=np.float64)
    estimates = np.empty((*leads.shape, 2), dtype=np.float64)
    order = np.lexsort((starts, ends))
    breaks = np.flatnonzero((np.diff(starts[order]) != 0) | (np.diff(ends[order]) != 0)) + 1
    for group in np.split(order, breaks):
        start, end = starts[group[0]], ends[group[0]]
        time = (clock[start:end + 1] - clock[end]) / 60e9
        keep = time >= -360.
        history = raw[start:end + 1, points[group], :3][keep]
        fd, fc, sd, sc, level = features(time[keep], history, leads[group], forecast[group])
        median[group] = level
        for h in range(3):
            for c, (x, scale, base) in enumerate(((fd[:, h], sd[:, h], linear[group, h]),
                                                  (fc[:, h], sc, level))):
                design = (x, scale.astype(np.float32), base.astype(np.float32), None)
                parameters = fitted[f"{h},{c}"]
                estimates[group, h, c] = (predict(design, parameters, c) if predictor is None
                                          else predictor(design, parameters, c, h))
    return estimates, median


def physical_targets(case, batch):
    """Recover the three observed channels at each scored acquisition."""
    mask = batch["target_mask"]
    target = np.full((*mask.shape, 3), np.nan, dtype=np.float32)
    clock = np.asarray(case["timestamps_ns"])
    ends = batch["forecast_origin_row"]
    points = batch["point_id"]
    for h in range(len(HORIZONS)):
        valid = mask[:, h]
        target_ns = clock[ends[valid]] + np.rint(batch["actual_horizon"][valid, h].astype(np.float64) * 60e9).astype(np.int64)
        right = np.minimum(np.searchsorted(clock, target_ns), len(clock) - 1)
        left = np.maximum(right - 1, 0)
        j = np.where(np.abs(clock[left] - target_ns) < np.abs(clock[right] - target_ns), left, right)
        target[valid, h] = case["raw"][j, points[valid], :3]
    np.testing.assert_array_equal(batch["target"][mask], target[..., 0][mask])
    return target
