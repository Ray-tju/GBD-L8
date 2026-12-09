"""Causal raw-unit baselines and residual-head features for a new radar site."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from audit_photo_linear_trend import ols_displacement
from photo_displacement_candidates import CANDIDATES, _fit, forecast_history
from photo_raw_external_baselines import conventional_forecasts
from run_photo_window_transfer import HORIZONS, PAPER_DATASET_SHA256, SOURCE_ORDER, read, sha256


_FEATURE_COUNT = 16
_CONTROLS = ("Persistence", "Linear-Trend", "Physics-Kinematic")


def _paths(history_root):
    return history_root / "local_fit" / "development_lock.json", history_root / "history"


@lru_cache(maxsize=4)
def _development_history(history_root):
    from photo_local_history_candidate import load_candidate
    import run_photo_local_transfer as local

    lock_file, candidate_folder = _paths(history_root)
    lock = read(lock_file)
    if (lock["dataset_sha256"] != PAPER_DATASET_SHA256
            or lock["script_sha256"] != sha256(Path(local.__file__))
            or set(lock["donors"]) != set(SOURCE_ORDER)
            or lock["horizons"] != [20, 60, 120]
            or lock["channels"] != ["displacement", "coherence"]):
        raise ValueError("Expected a verified development-only local-history model")
    return lock["all_sites_fit"], load_candidate(candidate_folder, lock_file)


def _controls(raw_dataset, case, batch, controls):
    if controls is None:
        controls = conventional_forecasts(raw_dataset, case, batch)
        linear = controls["Linear-Trend"].astype(np.float64)
        linear[..., 0] = ols_displacement(raw_dataset, batch["sample_index"], batch["actual_horizon"])
        controls["Linear-Trend"] = linear
    expected = (*batch["actual_horizon"].shape, 3)
    for name in _CONTROLS:
        values = np.asarray(controls[name])
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError(f"{name}: controls are not aligned to requested sample IDs and horizons")
    return {name: np.asarray(controls[name], dtype=np.float32) for name in _CONTROLS}


def requested_leads(arrays):
    return np.broadcast_to(np.asarray(HORIZONS, dtype=np.float32), arrays["h"].shape)


def prospective_controls(raw_dataset, site, arrays):
    case, = (case for case in raw_dataset["cases"] if case["source_id"] == site)
    return _controls(raw_dataset, case, {"sample_index": arrays["ids"], "actual_horizon": requested_leads(arrays)}, None)


def _history_summary(time, raw, leads, base_slope):
    displacement, speed, coherence = np.moveaxis(raw, -1, 0)
    if len(time) < 2 or (np.diff(time) <= 0).any() or time[-1] != 0:
        raise ValueError("Causal histories must end at the forecast origin")
    if not (np.isfinite(displacement).all() and np.isfinite(coherence).all()):
        raise ValueError("Displacement and coherence histories must be finite")

    def trailing(span):
        mask = time >= -span
        return mask if mask.sum() >= 2 else np.ones(len(time), dtype=bool)

    recent = trailing(120.)
    short = trailing(60.)
    near = trailing(35.)
    d0, c0 = displacement[-1], coherence[-1]
    speed = np.where(np.isfinite(speed), speed, base_slope)
    wide_median_speed = np.median(speed[recent], axis=0)
    narrow_median_speed = np.median(speed[near], axis=0)
    wide_median_c = np.median(coherence[recent], axis=0)
    short_median_c = np.median(coherence[short], axis=0)
    c_ewma = np.average(coherence[recent], axis=0, weights=np.exp(time[recent] / 45.))
    c_volatility = np.median(np.abs(coherence[recent] - wide_median_c), axis=0)
    v_volatility = np.median(np.abs(speed[recent] - wide_median_speed), axis=0)
    _, recent_rate = _fit(time[short], displacement[short], np.exp(time[short, None] / 60.))
    history_weight = np.exp(time[recent, None] / 120.)
    intercept, rate = _fit(time[recent], displacement[recent], history_weight)
    residual = displacement[recent] - (intercept + time[recent, None] * rate)
    spread = 1.4826 * np.median(np.abs(residual - np.median(residual, axis=0)), axis=0)
    huber_weight = history_weight * np.minimum(
        1., 1.345 * np.maximum(spread, 1e-6) / np.maximum(np.abs(residual), 1e-12)
    )
    robust_intercept, robust_rate = _fit(time[recent], displacement[recent], huber_weight)

    def mix(short_value, long_value, decay):
        retention = np.exp(-leads / decay)
        return retention * short_value[:, None] + (1. - retention) * long_value[:, None]

    recent_d = d0[:, None] + leads * recent_rate[:, None]
    robust_d = robust_intercept[:, None] + leads * robust_rate[:, None]
    recent_v = mix(narrow_median_speed, wide_median_speed, 90.)
    robust_v = mix(wide_median_speed, base_slope, 75.)
    blended_c = mix(c0, c_ewma, 45.)
    recent_c = mix(c_ewma, short_median_c, 60.)
    robust_c = mix(short_median_c, wide_median_c, 120.)
    history = np.stack((displacement, speed, coherence), axis=-1)
    return (recent_d, robust_d, recent_v, robust_v, blended_c, recent_c, robust_c,
            v_volatility, c_volatility, c0, wide_median_c, recent_rate, robust_rate, history)


def build_anchors(raw_dataset, site, arrays, audit, *, history_root=None, controls=None):
    """Return raw-unit anchor arrays and bounded causal features for one split.

    Only sample IDs, history-derived origins and scales, and supplied horizons
    enter here. Targets and their availability masks are handled by the fitter.
    Controls may be reused from an already verified prepared test split.
    """
    ids = np.asarray(arrays["ids"], dtype=np.int64)
    leads = np.asarray(arrays["h"], dtype=np.float32)
    origin = np.asarray(arrays["origin"], dtype=np.float64)
    scale = np.asarray(arrays["scale"], dtype=np.float64)
    if (ids.ndim != 1 or not len(ids) or leads.shape != (len(ids), 3)
            or origin.shape != (len(ids), 3) or scale.shape != (len(ids), 2)
            or np.any(ids < 0) or not np.isfinite(leads).all() or np.any(leads <= 0)
            or not np.isfinite(origin).all() or not np.isfinite(scale).all()
            or np.any(scale <= 0)):
        raise ValueError("Expected aligned, finite causal window coordinates")
    cases, samples = raw_dataset["cases"], raw_dataset["samples"]
    if np.any(ids >= len(samples["source_index"])):
        raise ValueError("Sample IDs are outside the raw forecast archive")
    sources = np.unique(samples["source_index"][ids])
    if len(sources) != 1 or cases[int(sources[0])]["source_id"] != site:
        raise ValueError(f"Window IDs do not refer exclusively to {site}")
    case = cases[int(sources[0])]
    timestamps = np.asarray(case["timestamps_ns"], dtype=np.int64)
    starts, ends, points = (np.asarray(samples[key])[ids] for key in ("start_index", "end_index", "point_id"))
    raw = np.asarray(case["raw"])
    if (np.any(starts < 0) or np.any(ends <= starts) or np.any(ends >= len(timestamps))
            or np.any(points < 0) or np.any(points >= raw.shape[1])):
        raise ValueError("Window histories fall outside the site's observation record")

    batch = {"sample_index": ids, "actual_horizon": leads}
    controls = _controls(raw_dataset, case, batch, controls)
    anchors = {
        "physics": controls["Physics-Kinematic"],
        "linear": controls["Linear-Trend"],
        "persistence": controls["Persistence"],
        **{key: np.empty_like(controls["Physics-Kinematic"])
           for key in ("weighted_history", "recent_history", "robust_history")},
    }
    profile = audit.get("normalization_profile") or {}
    center, divisor = profile.get("center_mm", 0.), profile.get("divisor", 1.)
    if (not np.isfinite(center) or not np.isfinite(divisor) or divisor <= 0
            or profile.get("calibration_end_ns", int(timestamps[ends].min())) > timestamps[ends].min()):
        raise ValueError("Window affine normalization must be fixed before the first supplied issue")
    last_d = origin[:, 0] * divisor + center
    base_slope = origin[:, 1] * divisor
    d_scale = np.maximum(scale[:, 0] * divisor, .15)
    weighted_d = last_d[:, None] + leads * base_slope[:, None]
    features = np.empty((*leads.shape, _FEATURE_COUNT), dtype=np.float32)
    history_forecasts = (
        np.empty((*leads.shape, len(CANDIDATES)), dtype=np.float32) if history_root is not None else None
    )
    order = np.lexsort((starts, ends))
    boundaries = np.flatnonzero((np.diff(starts[order]) != 0) | (np.diff(ends[order]) != 0)) + 1
    for rows in np.split(order, boundaries):
        start, end = int(starts[rows[0]]), int(ends[rows[0]])
        time = ((timestamps[start:end + 1] - timestamps[end]) / 60e9).astype(np.float32).astype(np.float64)
        keep = time >= -360.
        history = raw[start:end + 1, points[rows], :3][keep].astype(np.float64)
        (recent_d, robust_d, recent_v, robust_v, blended_c, recent_c, robust_c,
         v_spread, c_spread, last_c, median_c, recent_rate, robust_rate, complete) = _history_summary(
            time[keep], history, leads[rows], base_slope[rows],
        )
        physics = anchors["physics"][rows]
        linear = anchors["linear"][rows]
        anchors["weighted_history"][rows] = np.stack((weighted_d[rows], physics[..., 1], blended_c), axis=-1)
        anchors["recent_history"][rows] = np.stack((recent_d, recent_v, recent_c), axis=-1)
        anchors["robust_history"][rows] = np.stack((robust_d, robust_v, robust_c), axis=-1)

        d_normalizer = d_scale[rows, None]
        speed_normalizer = np.maximum(v_spread[:, None], .01)
        c_normalizer = np.maximum(c_spread[:, None], .01)
        cols = np.broadcast_arrays(
            leads[rows] / 120., np.log1p(d_normalizer), last_c[:, None], median_c[:, None],
            v_spread[:, None] * 10., c_spread[:, None] * 4.,
            (weighted_d[rows] - last_d[rows, None]) / d_normalizer,
            (recent_rate[:, None] - base_slope[rows, None]) / speed_normalizer,
            (robust_rate[:, None] - base_slope[rows, None]) / speed_normalizer,
            (physics[..., 0] - weighted_d[rows]) / d_normalizer,
            (linear[..., 0] - weighted_d[rows]) / d_normalizer,
            (physics[..., 1] - base_slope[rows, None]) / speed_normalizer,
            (recent_v - physics[..., 1]) / speed_normalizer,
            (robust_v - physics[..., 1]) / speed_normalizer,
            (blended_c - last_c[:, None]) / c_normalizer,
            (robust_c - last_c[:, None]) / c_normalizer,
        )
        features[rows] = np.clip(np.stack(cols, axis=-1), -8., 8.)
        if history_forecasts is not None:
            history_forecasts[rows] = forecast_history(time[keep], complete, leads[rows])

    if history_root is not None:
        from photo_local_history_candidate import forecast_candidate_site

        fitted, models = _development_history(Path(history_root).resolve())
        dc = forecast_candidate_site(raw_dataset, dict(batch, prediction=history_forecasts), fitted, models)
        anchors["development_history"] = np.stack(
            (dc[..., 0], anchors["physics"][..., 1], dc[..., 1]), axis=-1
        ).astype(np.float32)
    if not np.isfinite(features).all() or not all(np.isfinite(anchor).all() for anchor in anchors.values()):
        raise ValueError("A causal anchor or feature contains nonfinite predictions")
    return anchors, features

