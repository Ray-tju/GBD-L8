"""Run zero-shot and few-shot inference with the original eight-site PHOTO models."""

from dataclasses import dataclass

import numpy as np

import torch

import evaluate_photo_paper_external as paper

from torch.utils.data import DataLoader
from landslide_sota.site_names import LEGACY_TO_PAPER

@dataclass
class ForecastPair:
    model: torch.nn.Module
    adapted: torch.nn.Module
    device: torch.device

def check_alignment(batch, selected, start, normalizer):
    x, _, _, y, mask, horizons, domains = batch
    stop = start + len(x)
    rows = slice(start, stop)
    valid = mask.detach().cpu().numpy()
    np.testing.assert_array_equal(valid, selected["mask"][rows])
    np.testing.assert_allclose(horizons.detach().cpu().numpy()[valid], selected["h"][rows][valid],
                               rtol=1e-6, atol=1e-5)
    decode = paper.pinn.benchmark._hybrid_to_raw
    recovered = decode(y, x, normalizer.mean, normalizer.std, normalizer.target_mean,
                       normalizer.target_std, domains).detach().cpu().numpy()
    np.testing.assert_allclose(recovered[valid], selected["y"][rows][valid], rtol=1e-5, atol=1e-4)
    return stop

@torch.inference_mode()
def evaluate_pairs(site, pairs, dataset, selected, norm, workers, *, nominal_leads=False, pinn_physics=None):
    loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=workers,
                        collate_fn=paper.pinn.benchmark.robust_forecast_collate,
                        pin_memory=any(pair.device.type == "cuda" for pair in pairs.values()))
    forecasts = {method: (np.empty_like(selected["y"]), np.empty_like(selected["y"])) for method in pairs}
    devices = tuple(dict.fromkeys(pair.device for pair in pairs.values()))
    decode = paper.pinn.benchmark._hybrid_to_raw
    start = 0
    for index, batch in enumerate(loader):
        stop = check_alignment(batch, selected, start, norm)
        # The same normalized batch, history padding and horizon order are
        # shared by the frozen and adapted versions of each checkpoint.
        transferred = {device: tuple(batch[i].to(device, non_blocking=device.type == "cuda")
                                     for i in (0, 1, 2, 5, 6)) for device in devices}
        pending = {}
        physical_reference = None
        for method, pair in pairs.items():
            x, time, padding, horizons, domains = transferred[pair.device]
            if nominal_leads:
                horizons = horizons.new_tensor(paper.HORIZONS).expand_as(horizons)
            for phase, model in enumerate((pair.model, pair.adapted)):
                if phase == 1 and model is pair.model:
                    pending[method, phase] = pending[method, 0]
                    continue
                prediction = model(x, time, padding, horizons, domains)
                expectation = prediction[0]
                pending[method, phase] = decode(expectation, x, norm.mean, norm.std, norm.target_mean,
                                                norm.target_std, domains)
                if pinn_physics is not None and method == "TCN-PINN" and phase == 0:
                    physical_reference = decode(prediction[-1], x, norm.mean, norm.std, norm.target_mean,
                                                norm.target_std, domains)
        for (method, phase), tensor in pending.items():
            forecasts[method][phase][start:stop] = tensor.cpu().numpy()
        if pinn_physics is not None:
            if physical_reference is None:
                raise ValueError("A TCN-PINN model is required to collect the learned physics forecast")
            pinn_physics[start:stop] = physical_reference.cpu().numpy()
        start = stop
        if index % 50 == 49:
            print(f"[{LEGACY_TO_PAPER.get(site, site)}] scored {start:,}/{len(dataset):,} paper-model test windows", flush=True)
    if start != len(dataset) or start != len(selected["ids"]):
        raise ValueError(f"Paper-model evaluation did not read all test windows for {site}")
    return forecasts
