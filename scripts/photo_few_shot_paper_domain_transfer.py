"""Transform displacement inputs at the forecast origin for network inference."""

import torch


def gauge_columns(feature_names):
    """Find the local displacement level and the same-scale field median."""
    return tuple(feature_names.index(name) for name in ("displacement", "spatial_global_median_disp_norm"))


def issue_relative_input(x, padding, columns):
    """Shift both displacement levels by the same known-at-issue datum."""
    relative = x.clone()
    offset = x[:, -1:, columns[0]].masked_fill(padding, 0.0)
    for column in columns:
        relative[..., column] -= offset
    return relative


class RelativeInference(torch.nn.Module):
    """Keep the archived displacement datum available to the raw-unit decoder."""

    def __init__(self, model, names):
        super().__init__()
        self.model = model
        self.columns = gauge_columns(names)

    def forward(self, x, time, padding, horizons, domain):
        return self.model(issue_relative_input(x, padding, self.columns), time, padding, horizons, domain)
