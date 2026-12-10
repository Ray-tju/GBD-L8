"""Summarize observable radar reference cells at each acquisition."""

import numpy as np


def field_context(case, point_ids):
    """Row-by-row D/V/C quartiles over the specified observable reference cells."""
    ids = np.asarray(point_ids, dtype=np.int64)
    raw = np.asarray(case["raw"])
    if ids.ndim != 1 or len(ids) == 0 or len(np.unique(ids)) != len(ids) or ids.min() < 0 or ids.max() >= raw.shape[1]:
        raise ValueError("Invalid set of observable field cells")
    q = np.nanquantile(raw[:, ids, :3], [.25, .5, .75], axis=1)
    return np.nan_to_num(np.stack([q[1], q[2] - q[0]], axis=1)).astype(np.float32)
