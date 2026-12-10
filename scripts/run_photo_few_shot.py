"""Fine-tune only forecast-head parameters at two held-out monitoring sites."""

from pathlib import Path

import numpy as np

import torch

ROOT = Path(__file__).resolve().parents[1]

from export_tcn_pinn_complete_latex import METRICS

import run_photo_window_transfer as window

from train_robust_v2_forecast import regression_metrics

NATIVE_DATASET = ROOT / "data/processed/gbd_l8_MRK_YA/processed_dataset.pt"

DEVELOPMENT = ROOT / "data/processed/raw_v11_highspatial_8sources/processed_dataset.pt"

CHANNELS = ("D", "V", "C")

BASELINES = ("Persistence", "Physics-Kinematic", "Linear-Trend")

def parse_devices(value):
    devices = [torch.device(part.strip()) for part in value.split(",")]
    if len(set(devices)) != len(devices):
        raise ValueError("Specify each device once")
    for device in devices:
        if device.type == "cpu":
            continue
        if device.type != "cuda" or device.index is None or device.index >= torch.cuda.device_count():
            raise ValueError(f"Device {device} is unavailable; use cpu or an available cuda:<index>")
    return devices

def score(site, method, phase, forecast, test):
    rows = []
    assert forecast.shape == test["y"].shape == (*test["mask"].shape, len(CHANNELS))
    for k, lead in enumerate(window.HORIZONS):
        keep = test["mask"][:, k]
        for c, channel in enumerate(CHANNELS):
            true = test["y"][keep, k, c]
            pred = forecast[keep, k, c]
            if not np.isfinite(true).all() or not np.isfinite(pred).all():
                raise ValueError(f"Nonfinite held-out data for {site}/{method}/{channel}/{lead:g}")
            metrics = regression_metrics(true, pred)
            rows.append(dict(site=site, method=method, setting=phase, horizon_minutes=int(lead), channel=channel,
                             windows=int(keep.sum()), **{key: metrics[key] for key in METRICS}))
    return rows
