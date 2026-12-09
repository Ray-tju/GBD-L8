"""Derive a regularized ninth-domain context from an external site's early observations."""

from dataclasses import replace
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evaluate_photo_paper_external as paper


MINUTE_NS = 60_000_000_000
SCALE_FIELDS = ("mean", "std", "target_mean", "target_std")


def _early_rows(case, cutoff_string):
    time = np.asarray(case["timestamps_ns"], dtype=np.int64)
    cutoff = datetime.fromisoformat(cutoff_string)
    if cutoff.tzinfo is None:
        raise ValueError("Calibration requires a timezone-aware observation cutoff")
    stop = int(np.searchsorted(time, round(cutoff.timestamp() * 1e9), side="right"))
    if stop < 2:
        raise ValueError("Calibration requires at least two early acquisitions")
    points = np.unique(np.asarray(case["field_skeleton_point_ids"], dtype=np.int64))
    field = case["raw"]
    if not len(points) or points[0] < 0 or points[-1] >= field.shape[1]:
        raise ValueError("Invalid external radar skeleton")
    return time[:stop], np.asarray(field[:stop, points, :3], dtype=np.float64)


def _released_displacements(raw, case, site_index, prefix, calibration):
    """Read physical increments for the prepared released labels from the prefix only."""
    ids = np.asarray(calibration["ids"], dtype=np.int64)
    mask = np.asarray(calibration["mask"], dtype=np.bool_)
    horizons = np.asarray(calibration["h"], dtype=np.float64)
    if ids.ndim != 1 or mask.shape != (len(ids), len(paper.HORIZONS)) or horizons.shape != mask.shape:
        raise ValueError("Prepared calibration masks and lead times are misaligned")
    samples = raw["samples"]
    if np.any((ids < 0) | (ids >= len(samples["source_index"]))):
        raise ValueError("Prepared calibration sample IDs are outside the archive")
    source = samples["source_index"][ids]
    ends = samples["end_index"][ids]
    points = samples["point_id"][ids]
    if np.any(source != site_index) or np.any((ends < 0) | (ends >= len(prefix))):
        raise ValueError("Prepared calibration contains a different site or a post-cutoff anchor")
    clock = prefix[ends]
    field = case["raw"]
    released = []
    for k, nominal in enumerate(paper.HORIZONS):
        take = mask[:, k]
        origin = clock[take]
        lead = horizons[take, k]
        if not np.isfinite(lead).all() or np.any(lead <= 0):
            raise ValueError("A released target requires a positive observation lead")
        elapsed = np.rint(lead * MINUTE_NS).astype(np.int64)
        desired = origin + elapsed
        found = np.searchsorted(prefix, desired).clip(1, len(prefix) - 1)
        left = found - 1
        hit = np.where(np.abs(prefix[left] - desired) <= np.abs(prefix[found] - desired), left, found)
        if (np.any(hit <= ends[take]) or np.any(np.abs(prefix[hit] - desired) > 1_000_000)
                or np.any(np.searchsorted(prefix, origin + round(nominal * MINUTE_NS)) == len(prefix))):
            raise ValueError("Prepared calibration target was unavailable at its recorded cutoff")
        physical = field[hit, points[take], 0].astype(np.float64)
        anchor = field[ends[take], points[take], 0].astype(np.float64)
        released.append(physical - anchor)
    return np.concatenate(released)


def _past_displacements(case, clock, values):
    increments = []
    segment = np.asarray(case.get("segment_ids", np.zeros(len(clock))))[:len(clock)]
    tolerance = max(2., .5 * float(case["native_cadence_min"])) * MINUTE_NS
    rows = np.arange(len(clock))
    for nominal in paper.HORIZONS:
        elapsed = round(nominal * MINUTE_NS)
        wanted = clock + elapsed
        right = np.searchsorted(clock, wanted).clip(1, len(clock) - 1)
        left = right - 1
        target = np.where(np.abs(clock[left] - wanted) <= np.abs(clock[right] - wanted), left, right)
        valid = ((target > rows) & (segment[target] == segment[rows])
                 & (np.abs(clock[target] - wanted) <= tolerance) & (wanted <= clock[-1]))
        increments.append((values[target[valid], :, 0] - values[valid, :, 0]).reshape(-1))
    return np.concatenate(increments)


def _robust_moments(values):
    """Limit the influence of a few highly moving points on the shared context."""
    q01, q99 = np.percentile(values, (1., 99.), axis=0)
    clipped = np.clip(values, q01, q99)
    return clipped.mean(axis=0), clipped.std(axis=0)


def _regularized_scale(site_scale, prior_scale, weight):
    ratio = np.clip(site_scale / np.maximum(prior_scale, 1e-6), .25, 4.)
    return prior_scale * np.power(ratio, weight)


def site_context(context, raw, site, audit, *, calibration=None):
    """Keep eight unchanged contexts and estimate one shrunk unseen-site row.

    At calibration-model selection time the context uses only observations
    through the first forecast issue. When explicitly supplied released
    calibration labels for a later test, it uses the calibration cutoff.
    Displacement targets keep zero mean in increment coordinates, and V/C
    targets use the input moments. The unseen embedding stays fixed at zero.
    """
    sites = [case["source_id"] for case in raw["cases"]]
    if sites.count(site) != 1:
        raise ValueError(f"The external archive does not contain exactly one {site}")
    site_index = sites.index(site)
    case = raw["cases"][site_index]
    cutoff_key = "first_issue_utc" if calibration is None else "calibration_cutoff_utc"
    cutoff = audit[cutoff_key]
    clock, field = _early_rows(case, cutoff)
    valid = np.isfinite(field).all(axis=2)
    if not valid.any():
        raise ValueError("No finite D/V/C observations in the calibration prefix")
    mean, std = _robust_moments(field[valid])
    if calibration is None:
        increment = _past_displacements(case, clock, field)
        increment_source = "historical pre-cutoff acquisition pairs"
    else:
        increment = _released_displacements(raw, case, site_index, clock, calibration)
        increment_source = "prepared released calibration labels"
    increment = increment[np.isfinite(increment)]

    # Shrink by the number of independent acquisitions rather than the
    # number of cells, which would exaggerate evidence for a single slope.
    weight = min(.8, len(clock) / (len(clock) + 32.))
    prior_mean = np.asarray(context.pooled.mean, dtype=np.float64)
    prior_std = np.asarray(context.pooled.std, dtype=np.float64)
    prior_target_std = np.asarray(context.pooled.target_std, dtype=np.float64)
    local_mean = (1. - weight) * prior_mean + weight * mean
    local_std = _regularized_scale(std, prior_std, weight)
    target_mean = local_mean.copy()
    target_mean[0] = 0.
    target_std = local_std.copy()
    target_std[0] = prior_target_std[0]
    if len(increment):
        q25, q75 = np.percentile(increment, [25., 75.])
        _, inc_std = _robust_moments(increment)
        estimate = max(float((q75 - q25) / 1.349), float(inc_std), float(local_std[0] * .015), 1e-3)
        target_std[0] = _regularized_scale(estimate, prior_target_std[0], weight)

    pooled = replace(context.pooled, mean=local_mean.astype(np.float32), std=local_std.astype(np.float32),
                     target_mean=target_mean.astype(np.float32), target_std=target_std.astype(np.float32))
    normalization = paper.append_unseen_context({}, context.registered, pooled)
    for field_name in SCALE_FIELDS:
        np.testing.assert_array_equal(getattr(normalization, field_name)[:-1], getattr(context.registered, field_name))
    metadata = dict(
        rule="early_observation_shrunk_scaling", site=site, cutoff_utc=cutoff,
        last_used_observation_time_ns=int(clock[-1]), acquisition_count=int(len(clock)),
        field_observation_count=int(valid.sum()), displacement_increment_count=int(len(increment)),
        displacement_increment_source=increment_source, pooled_shrinkage=float(1. - weight),
        input_mean=pooled.mean.tolist(), input_std=pooled.std.tolist(), target_mean=pooled.target_mean.tolist(),
        target_std=pooled.target_std.tolist(),
        unseen_embedding="fixed_zero",
    )
    return replace(context, pooled=pooled, normalization=normalization), metadata

