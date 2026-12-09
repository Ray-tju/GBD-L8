"""Create causal fine-tuning and embargoed test windows for an external radar site."""

from datetime import datetime, timezone
import hashlib
from pathlib import Path

import numpy as np

from evaluate_photo_local_transfer import physical_targets
from landslide_sota.data.robust_v2_forecast import _nearest_future_index
from photo_external_cutoff import development_cutoff_view
from photo_raw_external_baselines import conventional_forecasts
from photo_window_coordinates import prepare_site
import run_photo_window_transfer as window
from train_robust_v2_forecast import train_global_context_point_support


MINUTE_NS = 60_000_000_000
HOUR_NS = 60 * MINUTE_NS
UNRELEASED = np.iinfo(np.int64).max
NOMINAL_HORIZONS = np.asarray(window.HORIZONS)


def dataset_sites(dataset: Path) -> tuple[str, ...]:
    """Inspect a supplied archive's registered site identifiers."""
    return tuple(str(case["source_id"]) for case in window.load_tensor(dataset)["cases"])


def _prefix_profile(case, reference, points=None):
    """Fit a reversible D/V transform to the earliest usable monitoring prefix."""
    clock = np.asarray(case["timestamps_ns"], dtype=np.int64)
    segments = np.asarray(case["segment_ids"])
    if not len(clock) or len(clock) != len(segments) or np.any(np.diff(clock) <= 0):
        raise ValueError(f"{case['source_id']} has no valid acquisition clock")
    if not np.isfinite(reference) or reference <= 0.0:
        raise ValueError("Expected a finite, positive development reference scale")
    first = 0
    for end in range(1, len(clock)):
        if segments[end] != segments[end - 1]:
            first = end
        if clock[end] - clock[first] >= 342 * MINUTE_NS:
            break
    else:
        raise ValueError(f"{case['source_id']} has no continuous 342-minute normalization prefix")

    points = np.unique(case["field_skeleton_point_ids"] if points is None else points)
    raw = np.asarray(case["raw"])
    if points.ndim != 1 or not len(points) or points[0] < 0 or points[-1] >= raw.shape[1]:
        raise ValueError("Invalid radar support for per-site normalization")
    prefix = raw[first:end + 1, points, :2].astype(np.float64)
    d, v = prefix[..., 0], prefix[..., 1]
    usable = np.isfinite(d).sum(axis=0) >= 2
    if not usable.any():
        raise ValueError(f"{case['source_id']} has no usable displacement prefix")
    d = d[:, usable]
    anchors = d[np.argmax(np.isfinite(d), axis=0), np.arange(d.shape[1])]
    departures = d - anchors
    low, high = np.percentile(departures[np.isfinite(departures)], (25., 75.))
    finite_v = v[np.isfinite(v)]
    velocity_mad = np.median(np.abs(finite_v - np.median(finite_v))) if len(finite_v) else 0.
    scale = max(.15, float(high - low + 60. * velocity_mad))
    return {
        "center_mm": float(np.median(d[np.isfinite(d)])),
        "divisor": scale / reference,
        "observed_scale_mm": scale,
        "reference_scale_mm": reference,
        "calibration_start_ns": int(clock[first]),
        "calibration_end_ns": int(clock[end]),
    }


def reference_scale_from_development(dataset: Path) -> float:
    """Calculate the equal-site reference using only development training cells."""
    if window.sha256(dataset) != window.PAPER_DATASET_SHA256:
        raise ValueError("Expected the locked eight-site development dataset")
    data = window.load_tensor(dataset)
    supports = train_global_context_point_support(data, data["splits"]["joint_all_sources"]["train"])
    return float(np.median([
        _prefix_profile(case, 1., supports[index])["observed_scale_mm"]
        for index, case in enumerate(data["cases"])
    ]))


def _normalize(values, profile):
    transformed = np.array(values, dtype=np.float64, copy=True)
    transformed[..., 0] -= profile["center_mm"]
    transformed[..., :2] /= profile["divisor"]
    return transformed


def restore_predictions(predictions, profile):
    """Decode the optional station affine transform after window decoding."""
    if profile is None:
        return np.asarray(predictions)
    restored = np.array(predictions, dtype=np.float64, copy=True)
    restored[..., :2] *= profile["divisor"]
    restored[..., 0] += profile["center_mm"]
    return restored


def _releases(case, batch, config):
    """When could each matched target have been known to the adaptation fit?"""
    clock = np.asarray(case["timestamps_ns"], dtype=np.int64)
    ends = np.asarray(batch["forecast_origin_row"], dtype=np.int64)
    valid = batch["target_mask"]
    points = batch["point_id"]
    origins, inverse = np.unique(ends, return_inverse=True)
    release = np.full(valid.shape, UNRELEASED, dtype=np.int64)
    for k, h in enumerate(NOMINAL_HORIZONS):
        matched = np.array([
            _nearest_future_index(clock, end, float(h), case["native_cadence_min"],
                                  config["horizon_tolerance_factor"],
                                  config["horizon_tolerance_min_minutes"])[0]
            for end in origins
        ])
        rows = valid[:, k]
        chosen = matched[inverse[rows]]
        if np.any(chosen <= ends[rows]):
            raise ValueError("A valid target is not after its forecast origin")
        np.testing.assert_array_equal(case["raw"][chosen, points[rows], 0], batch["target"][rows, k])
        np.testing.assert_allclose((clock[chosen] - clock[ends[rows]]) / MINUTE_NS,
                                   batch["actual_horizon"][rows, k], rtol=1e-6, atol=1e-5)
        nominal = np.searchsorted(clock, clock[ends[rows]] + round(float(h) * MINUTE_NS))
        # A nearest early acquisition is known to be the closest only when the
        # first acquisition at or after the nominal lead has arrived.
        mature = nominal < len(clock)
        positions = np.flatnonzero(rows)[mature]
        release[positions, k] = clock[np.maximum(chosen[mature], nominal[mature])]
    return release


def _split(data, case, batch, calibration_hours, buffer_hours):
    issue = batch["forecast_origin_time_ns"]
    ids = batch["sample_index"]
    clock = np.asarray(case["timestamps_ns"], dtype=np.int64)
    start = clock[data["samples"]["start_index"][ids]]
    np.testing.assert_array_equal(issue, clock[data["samples"]["end_index"][ids]])
    release = _releases(case, batch, data["config"])
    cutoff = issue.min() + round(calibration_hours * HOUR_NS)
    valid = batch["target_mask"]
    train = valid & (issue[:, None] < cutoff) & (release <= cutoff)
    test = valid & (issue[:, None] > cutoff)
    if buffer_hours > 0:
        buffer_end = cutoff + round(buffer_hours * HOUR_NS)
        test &= (release != UNRELEASED) & (issue[:, None] > buffer_end) & (start[:, None] > cutoff)
    if not train.any(axis=0).all() or not test.any(axis=0).all():
        raise ValueError(
            f"{case['source_id']} needs released calibration targets and later holdout windows at all three horizons; "
            f"calibration counts {train.sum(axis=0).tolist()}, holdout counts {test.sum(axis=0).tolist()}"
        )
    if (train.any(axis=1) & test.any(axis=1)).any():
        raise RuntimeError("Temporal few-shot windows overlap")
    first_test_issue = issue[test.any(axis=1)].min()
    first_test_history = start[test.any(axis=1)].min()
    if release[train].max() > cutoff or first_test_issue <= cutoff:
        raise RuntimeError("The few-shot cutoff was violated")
    if buffer_hours > 0 and first_test_history <= cutoff:
        raise RuntimeError("The configured history embargo was violated")
    train_origins = [len(np.unique(issue[keep])) for keep in train.T]
    test_origins = [len(np.unique(issue[keep])) for keep in test.T]

    def iso(ns):
        return datetime.fromtimestamp(int(ns) / 1e9, timezone.utc).isoformat()

    def digests(selected):
        return {str(int(h)): hashlib.sha256(ids[selected[:, i]].astype("<i8").tobytes()).hexdigest()
                for i, h in enumerate(NOMINAL_HORIZONS)}

    return train, test, {
        "first_issue_utc": iso(issue.min()),
        "calibration_cutoff_utc": iso(cutoff),
        "last_calibration_release_utc": iso(release[train].max()),
        "earliest_test_issue_utc": iso(first_test_issue),
        "earliest_test_history_utc": iso(first_test_history),
        "test_origin_policy": "all_valid_origins_after_cutoff" if buffer_hours == 0 else "history_embargo",
        "test_history_overlaps_calibration_period": bool(first_test_history <= cutoff),
        "calibration_windows": int(train.any(axis=1).sum()),
        "test_windows": int(test.any(axis=1).sum()),
        "calibration_windows_by_horizon": train.sum(axis=0).tolist(),
        "test_windows_by_horizon": test.sum(axis=0).tolist(),
        "calibration_origins_by_horizon": train_origins,
        "test_origins_by_horizon": test_origins,
        "calibration_ids_sha256": digests(train),
        "test_ids_sha256": digests(test),
    }


def _select(batch, mask):
    selected = mask.any(axis=1)
    return {
        **{name: values[selected] for name, values in batch.items()},
        "target_mask": mask[selected],
    }


def _coordinates(data, case, batch, context, profile):
    if profile is None:
        return prepare_site(data, batch, case, context, with_targets=False)
    if profile["calibration_end_ns"] > batch["forecast_origin_time_ns"].min():
        raise ValueError("The site's affine normalization uses readings beyond an eligible issue")
    ids = batch["sample_index"]
    samples = data["samples"]
    starts, ends, points = (samples[k][ids] for k in ("start_index", "end_index", "point_id"))
    cells, local_points = np.unique(points, return_inverse=True)
    stop = int(ends.max()) + 1
    local_case = dict(case, raw=_normalize(case["raw"][:stop, cells, :3], profile),
                      timestamps_ns=case["timestamps_ns"][:stop])
    local_context = np.array(context[:stop], dtype=np.float64, copy=True)
    local_context[:, 0, 0] -= profile["center_mm"]
    local_context[..., :2] /= profile["divisor"]
    local_samples = dict(start_index=starts, end_index=ends, point_id=local_points)
    local_batch = dict(sample_index=np.arange(len(ids)), actual_horizon=batch["actual_horizon"],
                       target_mask=batch["target_mask"])
    result = prepare_site(dict(samples=local_samples), local_batch, local_case, local_context, with_targets=False)
    result["ids"] = ids
    return result


def load_site(dataset: Path, site: str, calibration_hours=4., buffer_hours=0., reference_scale=None):
    """Return training arrays, training clocks, physical test arrays, controls, and split audit."""
    if site in window.SOURCE_ORDER:
        raise ValueError(f"{site} belongs to the eight development stations")
    if not np.isfinite([calibration_hours, buffer_hours]).all() or calibration_hours <= 0. or buffer_hours < 0.:
        raise ValueError("Require a positive calibration interval and nonnegative history embargo")
    data, _ = development_cutoff_view(window.load_tensor(dataset))
    case = next((case for case in data["cases"] if case["source_id"] == site), None)
    if case is None:
        raise ValueError(f"{site} is absent from {dataset}")
    batch = next((batch for name, batch in window.iter_sites(data, "external_sites", "test") if name == site), None)
    if batch is None or not len(batch["sample_index"]):
        raise ValueError(f"{site} has no eligible forecast windows")
    calibration, holdout, split = _split(data, case, batch, calibration_hours, buffer_hours)
    train_batch = _select(batch, calibration)
    test_batch = _select(batch, holdout)

    # Mask both values and the realized timestamp of an unavailable target.
    # Multi-horizon heads may share state even when one lead has no label.
    train_batch["target"] = np.where(train_batch["target_mask"], train_batch["target"], np.nan)
    train_batch["actual_horizon"] = np.where(train_batch["target_mask"], train_batch["actual_horizon"],
                                             NOMINAL_HORIZONS)
    train_batch.pop("prediction", None)
    profile = None if reference_scale is None else _prefix_profile(case, reference_scale)
    context = window.make_contexts({**data, "cases": [case]}, training=False)[site]
    training = _coordinates(data, case, train_batch, context, profile)
    truth = physical_targets(case, train_batch)
    training["y"] = (truth if profile is None else _normalize(truth, profile)).astype(np.float32, copy=False)
    assert np.isfinite(training["y"][training["mask"]]).all()
    assert np.isnan(training["y"][~training["mask"]]).all()

    test = _coordinates(data, case, test_batch, context, profile)
    test["y"] = physical_targets(case, test_batch)
    test["issue_ns"] = test_batch["forecast_origin_time_ns"]
    controls = conventional_forecasts(data, case, test_batch)
    from audit_photo_linear_trend import ols_displacement
    controls["Linear-Trend"] = controls["Linear-Trend"].astype(np.float64)
    controls["Linear-Trend"][..., 0] = ols_displacement(data, test["ids"], test_batch["actual_horizon"])
    audit = split | {
        "dataset_sha256": window.sha256(dataset),
        "normalization_profile": profile,
        "calibration_hours": calibration_hours,
        "history_buffer_hours": buffer_hours,
        "time_preprocessing": "Development window coordinates; calibration horizons without released labels use nominal leads.",
    }
    return training, train_batch["forecast_origin_time_ns"], test, controls, audit

