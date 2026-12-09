"""Causal raw-unit displacement forecasts on the native PHOTO evaluation windows."""
from __future__ import annotations

import numpy as np

from landslide_sota.data.robust_v2_forecast import _nearest_future_index, _same_temporal_segment
from scripts.run_gbd_l8_external_sites import HORIZONS, canonical


SPANS = (30, 60, 120, 240)
ROBUST_SPANS = (60, 120)
CANDIDATES = (
    "Persistence", "Linear-Trend", "Physics-Kinematic",
    *(f"Fitted-Line-{span}min" for span in SPANS),
    *(f"Huber-Line-{span}min" for span in ROBUST_SPANS),
)


def _fit(time, values, weights):
    """Exponential weighted least squares; optionally one weight per cell and time."""
    time = time[:, None]
    weights = weights / weights.sum(axis=0)
    centre = (weights * time).sum(axis=0)
    level = (weights * values).sum(axis=0)
    offset = time - centre
    denom = (weights * offset**2).sum(axis=0)
    numer = (weights * offset * (values - level)).sum(axis=0)
    slope = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 1e-12)
    return level - slope * centre, slope


def forecast_history(elapsed_minutes, raw, leads):
    """Predict [cell, horizon, method] from [historical acquisition, cell, D/V/C].

    Elapsed minutes end at zero. The caller supplies leads available for the
    forecasting task. The benchmark uses its actual matched horizons.
    """
    time = np.asarray(elapsed_minutes, dtype=np.float32).astype(np.float64)
    raw = np.asarray(raw)
    leads = np.asarray(leads, dtype=np.float32)
    if raw.shape != (len(time), len(leads), 3) or leads.ndim != 2 or not len(time):
        raise ValueError("Expected raw [time, cell, 3] and leads [cell, horizon]")
    if time[-1] != 0 or not np.all(np.diff(time) > 0):
        raise ValueError("Elapsed times must increase to zero")
    keep = time >= -360.
    raw, time = raw[keep], time[keep]
    last = raw[-1, :, 0, None].astype(np.float32)
    result = np.empty((*leads.shape, len(CANDIDATES)), dtype=np.float32)
    result[:, :, 0] = last
    for column, span in enumerate(SPANS, 3):
        recent = time >= -span
        if np.sum(recent) < 2:
            recent = np.ones(len(time), dtype=bool)
        t = time[recent]
        disp = raw[recent, :, 0].astype(np.float64)
        if not np.isfinite(disp).all():
            raise ValueError("A fitted-line history contains missing displacement")
        weights = np.exp(t[:, None] / span)
        offset, slope = _fit(t, disp, weights)
        result[:, :, column] = offset[:, None] + leads * slope[:, None]
        if span in ROBUST_SPANS:
            # One Huber reweighting step using the median absolute deviation.
            residual = disp - (offset + t[:, None] * slope)
            scale = 1.4826 * np.median(np.abs(residual - np.median(residual, axis=0)), axis=0)
            cutoff = 1.345 * np.maximum(scale, 1e-6)
            robust_weights = weights * np.minimum(1., cutoff / np.maximum(np.abs(residual), 1e-12))
            intercept, robust_slope = _fit(t, disp, robust_weights)
            col = 3 + len(SPANS) + ROBUST_SPANS.index(span)
            result[:, :, col] = intercept[:, None] + leads * robust_slope[:, None]
        if span == 120:
            # Same 120-min trend, robust speed, damping and floor as baseline_predictions.
            result[:, :, 1] = np.maximum(last + leads * slope.astype(np.float32)[:, None], last - .35)
            speed = raw[recent, :, 1].astype(np.float64)
            if not np.isfinite(raw[recent]).all():
                raise ValueError("The reference benchmark requires complete recent history")
            _, speed_slope = _fit(t, speed, weights)
            w = weights / np.sum(weights)
            mean = (w * speed).sum(axis=0)
            std = np.sqrt((w * (speed - mean)**2).sum(axis=0))
            recent_mean = np.mean(speed[t >= -45.], axis=0)
            rate = np.clip(recent_mean, mean - 2.5 * std, mean + 2.5 * std).astype(np.float32)
            bound = 2. * np.maximum(std, 1e-6).astype(np.float32) / 120.
            accel = np.clip(speed_slope.astype(np.float32), -bound, bound)
            damp = 1. / (1. + leads / 120.)
            avg_speed = rate[:, None] + .5 * leads * accel[:, None] * damp
            result[:, :, 2] = np.maximum(last + leads * avg_speed, last - .35)
    return result


def _site(dataset, site_index, sample_ids):
    case = dataset["cases"][site_index]
    samples = dataset["samples"]
    raw = case["raw"]
    stamps = np.asarray(case["timestamps_ns"], dtype=np.int64)
    starts = samples["start_index"][sample_ids]
    ends = samples["end_index"][sample_ids]
    points = samples["point_id"][sample_ids]
    allowed = set(np.unique(ends).tolist())
    policy = dataset["config"]
    mask = np.zeros((len(points), len(HORIZONS)), dtype=bool)
    actual = np.broadcast_to(HORIZONS, mask.shape).copy()
    target = np.full(mask.shape, np.nan, dtype=np.float32)
    pred = np.empty((*mask.shape, len(CANDIDATES)), dtype=np.float32)
    # A fixed radar acquisition and window duration have the same clock for
    # every cell. Fit across the cells in that window in a single array call.
    order = np.lexsort((starts, ends))
    split_at = np.flatnonzero((np.diff(ends[order]) != 0) | (np.diff(starts[order]) != 0)) + 1
    for idx in np.split(order, split_at):
        first, end = starts[idx[0]], ends[idx[0]]
        p = points[idx]
        for j, horizon in enumerate(HORIZONS):
            future, delay = _nearest_future_index(
                stamps, end, float(horizon), case["native_cadence_min"],
                policy["horizon_tolerance_factor"], policy["horizon_tolerance_min_minutes"],
            )
            if future in allowed and _same_temporal_segment(case, end, future):
                outcome = raw[future, p, :3]
                good = np.isfinite(outcome).all(axis=1)
                positions = idx[good]
                actual[positions, j] = delay
                target[positions, j] = outcome[good, 0]
                mask[positions, j] = True
        if mask[idx].any():
            history = raw[first:end + 1, p, :3]
            elapsed = (stamps[first:end + 1] - stamps[end]) / 60e9
            pred[idx] = forecast_history(elapsed, history, actual[idx])
    keep = mask.any(axis=1)
    return dict(
        sample_index=sample_ids[keep], point_id=points[keep], forecast_origin_row=ends[keep],
        forecast_origin_time_ns=stamps[ends[keep]], actual_horizon=actual[keep],
        target_mask=mask[keep], target=target[keep], prediction=pred[keep],
    )


def iter_sites(dataset, experiment, split):
    """Yield each site's eligible sample IDs, masks, raw targets and forecasts."""
    if tuple(dataset["channels"]) != ("displacement", "speed", "coherence"):
        raise ValueError("Unexpected physical channel order")
    ids = canonical(dataset, dataset["splits"][experiment][split])
    source = dataset["samples"]["source_index"][ids]
    for i in np.unique(source):
        yield str(dataset["cases"][i]["source_id"]), _site(dataset, i, ids[source == i])
