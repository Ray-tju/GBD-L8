"""Synchronous error association between distinct monitored cells, without coordinates."""
from __future__ import annotations

import numpy as np


def _synchronous_pairs(errors, point, time):
    """Pearson r over ordered distinct-cell pairs at the same origin.

    Each cell's absolute errors are first standardized over its valid origins.
    Sufficient statistics give the exact pooled pair statistic in linear space.
    """
    _, p = np.unique(point, return_inverse=True)
    n = np.bincount(p)
    avg = np.bincount(p, weights=errors) / n
    centered = errors - avg[p]
    var = np.bincount(p, weights=centered ** 2) / n
    lo = np.full(len(n), np.inf)
    hi = np.full(len(n), -np.inf)
    np.minimum.at(lo, p, errors)
    np.maximum.at(hi, p, errors)
    keep = (n >= 3) & (hi > lo) & (var > 0)
    use = keep[p]
    z = centered[use] / np.sqrt(var[p[use]])
    _, t = np.unique(time[use], return_inverse=True)
    k = np.bincount(t).astype(np.float64)
    sums = np.bincount(t, weights=z)
    squares = np.bincount(t, weights=z*z)
    pairs = int(np.sum(k*(k-1)))
    value = None
    if pairs:
        # Symmetric ordered pairs have identical marginal means and variances.
        mean = np.dot(k-1, sums) / pairs
        variance = np.dot(k-1, squares) / pairs - mean*mean
        if variance > 0:
            cov = np.sum(sums*sums - squares) / pairs - mean*mean
            value = float(np.clip(cov/variance, -1.0, 1.0))
    return dict(eligible_cells=int(keep.sum()), paired_origins=int(np.sum(k>=2)),
                unordered_pair_observations=pairs//2, synchronous_abs_error_r=value)


def spatial_rows(method, target, prediction, mask, sites, points, origins_ns,
                 horizons=(20, 60, 120), channels=("displacement", "speed", "coherence")):
    """Summarize same-date cell association and weighting sensitivity by site and lead."""
    rows = []
    for site in np.unique(sites):
        index = np.flatnonzero(sites == site)
        pt, tm = points[index], origins_ns[index]
        if len(np.unique(np.rec.fromarrays([pt, tm]))) != len(index):
            raise ValueError(f"{site}: repeated cell and forecast origin; inspect window identities")
        for h, lead in enumerate(horizons):
            for c, channel in enumerate(channels):
                valid = mask[index,h] if mask.ndim == 2 else mask[index,h,c]
                ids = index[valid]
                err = np.abs(prediction[ids,h,c].astype(np.float64) - target[ids,h,c])
                if not np.isfinite(err).all():
                    raise ValueError(f"{method}: invalid forecast on the evaluation mask")
                _, ng = np.unique(tm[valid], return_inverse=True)
                cnt = np.bincount(ng)
                origin_mean = np.bincount(ng, weights=err) / cnt if len(cnt) else []
                rows.append(dict(method=method, site=str(site), horizon_minutes=lead,
                                 channel=channel, valid_windows=len(ids), valid_origins=len(cnt),
                                 window_weighted_MAE=float(err.mean()) if len(err) else None,
                                 equal_origin_MAE=float(np.mean(origin_mean)) if len(cnt) else None,
                                 **_synchronous_pairs(err, pt[valid], tm[valid])))
    return rows
