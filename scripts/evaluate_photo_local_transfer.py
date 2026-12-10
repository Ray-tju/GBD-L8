"""Recover physical targets at the scored acquisitions."""

import numpy as np

from photo_displacement_candidates import HORIZONS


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
