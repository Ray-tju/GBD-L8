"""Features for a transferable displacement correction on native radar windows."""
from __future__ import annotations

import numpy as np

from scripts.photo_displacement_candidates import CANDIDATES, HORIZONS, _fit, iter_sites


LINEAR = CANDIDATES.index("Linear-Trend")
PERSISTENCE = CANDIDATES.index("Persistence")
ALTERNATIVES = tuple(index for index in range(len(CANDIDATES)) if index != LINEAR)
ALTERNATIVE_NAMES = tuple(CANDIDATES[index] for index in ALTERNATIVES)
FEATURE_NAMES = (
    "intercept",
    *(f"difference_{name}" for name in ALTERNATIVE_NAMES),
    "recent_hindcast_error",
    "hindcast_magnitude",
    "hindcast_available",
    "latest_rate",
    "recent_median_rate",
    "recent_median_absolute_rate",
    "coherence_at_origin",
    "recent_median_coherence",
    "coherence_change",
    "log_displacement_scale",
    "median_sampling_interval",
    "latest_sampling_interval",
    *(f"low_coherence_x_{name}" for name in ALTERNATIVE_NAMES),
    *(f"hindcast_complexity_x_{name}" for name in ALTERNATIVE_NAMES),
    "hindcast_x_low_coherence",
    "hindcast_x_trend_direction",
)


def historical_innovation(elapsed, displacement, horizon, cadence):
    """Backtest a 120-minute WLS trend against the already observed origin.

    Its pseudo-origin is the acquisition closest to `-horizon`, with an
    allowable timing mismatch of up to half the observed cadence or 2 min.
    Training the WLS trend uses only frames at or before the pseudo-origin.
    """
    index = int(np.argmin(np.abs(elapsed[:-1] + horizon)))
    if abs(elapsed[index] + horizon) > max(2.0, 0.5 * cadence):
        return np.zeros(displacement.shape[1]), False
    support = elapsed[:index + 1] - elapsed[index]
    recent = support >= -120.
    if recent.sum() < 2:
        recent = np.ones(len(support), dtype=bool)
    if recent.sum() < 2:
        return np.zeros(displacement.shape[1]), False
    _, slope = _fit(support[recent], displacement[:index + 1][recent],
                    np.exp(support[recent, None] / 120.))
    extrapolated_increment = np.maximum(-elapsed[index] * slope, -0.35)
    observed_increment = displacement[-1] - displacement[index]
    return observed_increment - extrapolated_increment, True


def window_features(elapsed, history, forecasts):
    """Return causal [cell, horizon, feature] covariates and a local mm scale.

    `forecasts` are the common benchmark forecasts calculated by
    `forecast_history`. Historical backtests use the nominal leads. The scale
    combines the linear forecast increment with the typical historical rate
    times the nominal lead. No site labels, future observations or fitted
    state enter this function.
    """
    elapsed = np.asarray(elapsed, dtype=np.float64)
    history = np.asarray(history)
    forecasts = np.asarray(forecasts, dtype=np.float32)
    if (history.ndim != 3 or history.shape[0] != len(elapsed) or history.shape[2] != 3
            or forecasts.shape != (history.shape[1], len(HORIZONS), len(CANDIDATES))):
        raise ValueError("Expected [history, cell, D/V/C] and [cell, horizon, candidate] arrays")
    if len(elapsed) < 2 or elapsed[-1] != 0. or np.any(np.diff(elapsed) <= 0.):
        raise ValueError("At least two increasing acquisition times ending at zero are required")
    keep = elapsed >= -360.
    elapsed, history = elapsed[keep], history[keep]
    if (len(elapsed) < 2 or not np.isfinite(history[..., 0]).all()
            or not np.isfinite(history[-1]).all() or not np.isfinite(forecasts).all()):
        raise ValueError("History and candidate forecasts must be finite within the causal window")
    displacement = history[..., 0].astype(np.float64)
    gaps = np.diff(elapsed)
    cadence = float(np.median(gaps))
    recent_rates = (np.diff(displacement, axis=0) / gaps[:, None])[elapsed[1:] >= -120.]
    rate = np.median(recent_rates, axis=0)
    absolute_rate = np.median(np.abs(recent_rates), axis=0)
    origin_coherence = np.clip(history[-1, :, 2], 0., 1.)
    recent_coherence = history[elapsed >= -120., :, 2]
    recent_coherence = np.where(np.isfinite(recent_coherence), recent_coherence, np.nan)
    recent_coherence = np.clip(np.nanmedian(recent_coherence, axis=0), 0., 1.)
    low_coherence = 1.0 - recent_coherence
    linear = forecasts[..., LINEAR]
    linear_increment = linear - forecasts[..., PERSISTENCE]
    scale = np.maximum(0.15, np.maximum(np.abs(linear_increment), absolute_rate[:, None] * HORIZONS))
    disagreement = np.clip((forecasts[..., ALTERNATIVES] - linear[..., None]) / scale[..., None], -4., 4.)

    result = np.empty((*linear.shape, len(FEATURE_NAMES)), dtype=np.float32)
    for column, horizon in enumerate(HORIZONS):
        current_scale = scale[:, column]
        error, available = historical_innovation(elapsed, displacement, float(horizon), cadence)
        innovation = np.clip(error / current_scale, -4., 4.)
        complexity = np.minimum(1.0, np.abs(innovation))
        differences = disagreement[:, column]
        result[:, column] = np.column_stack((
            np.ones(len(current_scale)),
            differences,
            innovation,
            np.abs(innovation),
            np.full(len(current_scale), float(available)),
            np.clip(history[-1, :, 1] * horizon / current_scale, -4., 4.),
            np.clip(rate * horizon / current_scale, -4., 4.),
            absolute_rate * horizon / current_scale,
            origin_coherence,
            recent_coherence,
            origin_coherence - recent_coherence,
            np.clip(np.log1p(current_scale), 0., 6.),
            np.full(len(current_scale), min(cadence / 20., 2.)),
            np.full(len(current_scale), min(gaps[-1] / 20., 2.)),
            differences * low_coherence[:, None],
            differences * complexity[:, None],
            innovation * low_coherence,
            innovation * np.sign(linear_increment[:, column]),
        ))
    return result, scale.astype(np.float32)


def iter_features(dataset, experiment, split):
    """Add feature and scale arrays to each site's unchanged benchmark cohort."""
    samples = dataset["samples"]
    for site, batch in iter_sites(dataset, experiment, split):
        rows = batch["sample_index"]
        if not len(rows):
            shape = batch["target_mask"].shape
            yield site, dict(batch, features=np.empty((*shape, len(FEATURE_NAMES)), dtype=np.float32),
                             scale=np.empty(shape, dtype=np.float32))
            continue
        case = dataset["cases"][samples["source_index"][rows[0]]]
        starts = samples["start_index"][rows]
        ends = samples["end_index"][rows]
        timestamps = np.asarray(case["timestamps_ns"], dtype=np.int64)
        point_ids = batch["point_id"]
        original = batch["prediction"]
        features = np.empty((*original.shape[:2], len(FEATURE_NAMES)), dtype=np.float32)
        scale = np.empty(original.shape[:2], dtype=np.float32)
        order = np.lexsort((starts, ends))
        cuts = np.flatnonzero((np.diff(ends[order]) != 0) | (np.diff(starts[order]) != 0)) + 1
        for indices in np.split(order, cuts):
            first, end = int(starts[indices[0]]), int(ends[indices[0]])
            elapsed = (timestamps[first:end + 1] - timestamps[end]) / 60e9
            history = case["raw"][first:end + 1, point_ids[indices], :3]
            features[indices], scale[indices] = window_features(elapsed, history, original[indices])
        yield site, dict(batch, features=features, scale=scale)
