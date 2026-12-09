"""Train a displacement extrapolator that compares earlier predictions inside each issue window."""

import numpy as np

SPANS = (30., 90., 180.)

N_EXPERTS = 1 + 2 * len(SPANS)

INPUTS = 3 * N_EXPERTS + 3

def extrapolations(t, d, lead):
    """Displacement increments at a requested physical lead from the last available observation."""
    zero = np.zeros_like(d[-1])
    deltas = [zero]
    for span in SPANS:
        start = min(np.searchsorted(t, t[-1] - span), max(0, len(t) - 2))
        x = t[start:] - t[-1]
        x_mean = x.mean()
        centered = x - x_mean
        values = d[start:] - d[-1]
        slope = (centered[:, None] * values).sum(axis=0) / max(float(centered @ centered), 1e-12)
        deltas.append(slope * lead)
        deltas.append(values.mean(axis=0) + slope * (lead - x_mean))
    return np.stack(deltas, axis=-1)

def historical_inputs(data, case, ids, actual, nominal, *, recent_weighting=False):
    """Group by issue window, keeping past hindcast residuals in physical time."""
    ids = np.asarray(ids)
    samples = data["samples"]
    start, end, point = [samples[k][ids] for k in ("start_index", "end_index", "point_id")]
    order = np.lexsort((start, end))
    cuts = np.flatnonzero((np.diff(start[order]) != 0) | (np.diff(end[order]) != 0)) + 1
    x = np.empty((len(ids), INPUTS), np.float32)
    out = np.empty((len(ids), 2), np.float32)
    for group in np.split(order, cuts):
        a, b = start[group[0]], end[group[0]]
        t = (case["timestamps_ns"][a:b+1] - case["timestamps_ns"][b]) / 60e9
        d = np.asarray(case["raw"][a:b+1, point[group], 0], dtype=np.float64)
        if len(t) < 2 or not np.isfinite(d).all() or (np.diff(t) <= 0).any():
            raise ValueError("Invalid displacement history")
        h = np.asarray(actual)[group]
        delta = extrapolations(t, d, h)
        cadence = np.median(np.diff(t))
        scale = np.maximum.reduce([np.full(len(group), .15), np.abs(delta[:, -2]) * .3,
                                   np.median(np.abs(np.diff(d, axis=0)), axis=0)
                                   * np.sqrt(nominal / cadence)])
        signed, magnitude = np.zeros_like(delta), np.zeros_like(delta)
        count = 0
        if recent_weighting:
            recent_signed, recent_magnitude = np.zeros_like(delta), np.zeros_like(delta)
            weight_total = 0.
        for ago in (0., nominal / 2., nominal):
            target = np.searchsorted(t, -ago, side="right") - 1
            if target < 1:
                continue
            issued = np.searchsorted(t[:target], t[target] - nominal, side="right") - 1
            if issued < 1:
                continue
            historical = extrapolations(t[:issued+1], d[:issued+1], t[target] - t[issued])
            residual = (d[target] - d[issued])[:, None] - historical
            signed += residual
            absolute = np.abs(residual)
            magnitude += absolute
            count += 1
            if recent_weighting:
                # Use the age of the verified acquisition in physical minutes.
                weight = np.exp2(t[target] / (nominal / 2.))
                recent_signed += weight * residual
                recent_magnitude += weight * absolute
                weight_total += weight
        signed /= max(1, count)
        magnitude /= max(1, count)
        if recent_weighting and count > 1:
            # A half-weight uniform prior limits concentration in three
            # overlapping historical trials. A single trial remains unchanged.
            prior = .5
            signed = (recent_signed + prior * signed) / (weight_total + prior)
            magnitude = (recent_magnitude + prior * magnitude) / (weight_total + prior)
        x[group] = np.column_stack((delta / scale[:, None], signed / scale[:, None],
                                   magnitude / scale[:, None], np.full(len(group), count / 3.),
                                   np.full(len(group), np.log1p(cadence) / 4.), h / nominal))
        out[group] = np.column_stack((d[-1], scale))
    return np.clip(x, -12., 12.), out
