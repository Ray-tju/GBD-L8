import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from photo_raw_external_baselines import conventional_forecasts
from train_robust_v2_forecast import baseline_predictions


class RawBaselinesTest(unittest.TestCase):
    def test_physical_units_row_order_missing_speed_and_forecast_cutoff(self):
        minutes = np.array([0, 83, 197, 225, 304, 322, 363, 400], dtype=np.int64)
        rng = np.random.default_rng(41)
        raw = rng.normal(size=(len(minutes), 4, 3)).astype(np.float32)
        raw[..., 2] = np.clip(raw[..., 2] * .2 + .5, 0., 1.)
        case = dict(timestamps_ns=minutes * 60_000_000_000, raw=raw)
        samples = dict(start_index=np.array([0, 1, 1]), end_index=np.array([5, 6, 6]),
                       point_id=np.array([1, 2, 0]))
        data = dict(samples=samples)
        batch = dict(sample_index=np.array([2, 0, 1]),
                     actual_horizon=np.array([[18., 59., 121.], [20., 60., 120.], [23., 64., 117.]], np.float32))
        result = conventional_forecasts(data, case, batch)
        for row, idx in enumerate(batch["sample_index"]):
            first, end, p = (samples[k][idx] for k in ("start_index", "end_index", "point_id"))
            history = raw[first:end+1, p]
            elapsed = (minutes[first:end+1] - minutes[end]).astype(np.float32)
            expected = baseline_predictions(torch.from_numpy(history[None]), torch.from_numpy(elapsed[None]),
                                            torch.zeros((1, len(elapsed)), dtype=torch.bool),
                                            torch.from_numpy(batch["actual_horizon"][row:row+1]),
                                            np.zeros((1, 3), np.float32), np.ones((1, 3), np.float32),
                                            torch.zeros(1, dtype=torch.long))
            for name, forecasts in result.items():
                original = "Physics-Linear-Trend" if name == "Linear-Trend" else name
                np.testing.assert_allclose(forecasts[row], expected[original][0], atol=1e-6, rtol=1e-6)

        raw[:7, :, 1] = np.nan
        before = conventional_forecasts(data, case, batch)
        raw[7] = 1e6
        after = conventional_forecasts(data, case, batch)
        for name in before:
            self.assertTrue(np.isfinite(before[name]).all())
            np.testing.assert_array_equal(before[name], after[name])
