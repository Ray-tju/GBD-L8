"""Read penultimate forecast features from the already fitted paper models."""

from contextlib import contextmanager

import torch
from torch import nn

from photo_few_shot_paper_heads import _backbone, _forecast_layers


class _Recorder:
    def __init__(self, horizons, channels, layer_count, projection):
        self.horizons = horizons
        self.channels = channels
        self.layer_count = layer_count
        self.projection = projection
        self.values = {}

    def hook(self, index):
        def store(_layer, args):
            if index in self.values:
                raise RuntimeError("Read the captured features after each forward pass")
            self.values[index] = args[0].detach()

        return store

    def read(self):
        """Return the previous batch in sample, lead, channel, feature order."""
        if len(self.values) != self.layer_count:
            raise RuntimeError("Run the fitted model before reading its forecast features")
        values, self.values = self.values, {}
        features = []
        for index in range(self.layer_count):
            value = values[index]
            if self.projection is not None:
                self.projection = self.projection.to(value)
                value = value @ self.projection
            if value.ndim == 2:
                value = value[:, None, :].expand(-1, self.horizons, -1)
            if value.ndim != 3 or value.shape[1] != self.horizons:
                raise RuntimeError(f"Unexpected forecast feature shape {tuple(value.shape)}")
            features.append(value)
        if len(features) == 1:
            return features[0][:, :, None, :].expand(-1, -1, self.channels, -1)
        return torch.stack(features, dim=2)


@contextmanager
def capture(model, method, *, width=48):
    """Capture the inputs of the final linear heads during evaluation.

    PatchTST and TCN have one history vector per channel. Their heads emit
    several leads from that vector. UniSTK uses one vector per lead and a
    shared head. PINN forecasts each lead and channel with its own vector.
    A fixed, data-independent projection limits the cost of storing features.
    Pass ``width=None`` to retain the native head coordinates.
    """
    if model.training:
        raise ValueError("Put the paper model in evaluation mode before capturing features")
    backbone = _backbone(model)
    layers = _forecast_layers(method, backbone)
    channels = int(backbone.output_channels)
    if len(layers) not in (1, channels) or not all(isinstance(layer, nn.Linear) for layer in layers):
        raise ValueError(f"{method} does not have the expected forecast heads")
    native_width = layers[0].in_features
    if any(layer.in_features != native_width for layer in layers):
        raise ValueError(f"{method} forecast heads have mismatched input widths")
    projection = None
    if width is not None:
        if width <= 0:
            raise ValueError("Forecast feature width must be positive")
        if width < native_width:
            generator = torch.Generator(device="cpu").manual_seed(42)
            basis = torch.randn(native_width, width, generator=generator, device="cpu", dtype=torch.float32)
            projection = torch.linalg.qr(basis, mode="reduced").Q
    recorder = _Recorder(int(backbone.horizons), channels, len(layers), projection)
    handles = []
    try:
        for index, layer in enumerate(layers):
            handles.append(layer.register_forward_pre_hook(recorder.hook(index)))
        yield recorder
    finally:
        for handle in handles:
            handle.remove()
        recorder.values.clear()
