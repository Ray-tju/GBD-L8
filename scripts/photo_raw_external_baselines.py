"""Conventional PHOTO forecasts from a radar cell's physical history."""
import numpy as np

from photo_displacement_candidates import _fit


def _group_forecasts(time, raw, leads):
    """Vectorize the paper's three baselines over cells with the same observation clock."""
    if (len(time) == 0 or time[-1] != 0 or np.any(np.diff(time) <= 0)
            or not np.isfinite(raw[..., (0, 2)]).all()):
        raise ValueError("Expected chronological finite displacement and coherence histories")
    recent = time >= -120.
    if recent.sum() < 2:
        recent[:] = True
    t = time[recent]
    weight = np.exp(t[:, None] / 120.)
    values = raw[recent].astype(np.float64)
    last = raw[-1].copy()
    if not np.isfinite(values[..., 1]).all():
        # A first acquisition can lack a measured velocity. The same cell-local
        # replacement as the window encoder keeps the rate in physical units.
        _, trend = _fit(t, values[..., 0], weight)
        values[..., 1] = np.where(np.isfinite(values[..., 1]), values[..., 1], trend)
        last[:, 1] = values[-1, :, 1]
    _, slopes = _fit(t, values.reshape(len(t), -1), weight)
    slopes = slopes.reshape(last.shape).astype(np.float32)
    speed = values[..., 1]
    centre = np.average(speed, axis=0, weights=weight[:, 0])
    std = np.sqrt(np.average((speed - centre) ** 2, axis=0, weights=weight[:, 0]))
    rate = np.clip(speed[t >= -45.].mean(axis=0), centre - 2.5 * std, centre + 2.5 * std).astype(np.float32)
    acceleration_bound = 2. * np.maximum(std, 1e-6).astype(np.float32) / 120.
    acceleration = np.clip(slopes[:, 1], -acceleration_bound, acceleration_bound)

    persistence = np.broadcast_to(last[:, None, :], (*leads.shape, 3))
    linear = last[:, None, :] + leads[..., None] * slopes[:, None, :]
    floor = last[:, 0, None] - .35
    linear[..., 0] = np.maximum(linear[..., 0], floor)
    damp = 1. / (1. + leads / 120.)
    linear[..., 1] = last[:, 1, None] + leads * slopes[:, 1, None] * damp
    coherence_change = leads * slopes[:, 2, None] * damp
    linear[..., 2] = np.clip(last[:, 2, None] + .35 * coherence_change, 0., 1.)
    physical = np.empty_like(linear)
    physical[..., 0] = np.maximum(last[:, 0, None] + leads * (rate[:, None] + .5 * leads * acceleration[:, None] * damp), floor)
    physical[..., 1] = rate[:, None] + leads * acceleration[:, None] * damp
    physical[..., 2] = np.clip(last[:, 2, None] + .15 * coherence_change, 0., 1.)
    return {"Persistence": persistence, "Physics-Kinematic": physical, "Linear-Trend": linear}


def conventional_forecasts(data, case, batch):
    """Produce raw D/V/C in input row order, accessing only the origin's history and leads."""
    ids = np.asarray(batch["sample_index"])
    leads = np.asarray(batch["actual_horizon"], dtype=np.float32)
    if leads.shape != (len(ids), 3) or not np.isfinite(leads).all() or np.any(leads <= 0):
        raise ValueError("Expected three finite positive leads per origin")
    names = ("Persistence", "Physics-Kinematic", "Linear-Trend")
    predictions = {name: np.empty((*leads.shape, 3), np.float32) for name in names}
    if not len(ids):
        return predictions
    samples = data["samples"]
    starts, ends, points = (samples[k][ids] for k in ("start_index", "end_index", "point_id"))
    clock = np.asarray(case["timestamps_ns"], dtype=np.int64)
    order = np.lexsort((starts, ends))
    cuts = np.flatnonzero((np.diff(starts[order]) != 0) | (np.diff(ends[order]) != 0)) + 1
    for rows in np.split(order, cuts):
        start, end = int(starts[rows[0]]), int(ends[rows[0]])
        time = ((clock[start:end + 1] - clock[end]) / 60e9).astype(np.float32).astype(np.float64)
        keep = time >= -360.
        raw = np.asarray(case["raw"][start:end + 1, points[rows], :3], dtype=np.float32)[keep]
        for name, forecast in _group_forecasts(time[keep], raw, leads[rows]).items():
            predictions[name][rows] = forecast
    return predictions
