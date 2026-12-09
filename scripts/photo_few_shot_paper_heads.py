"""Fit original-paper architectures using released target-site labels."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from evaluate_photo_paper_external import HORIZONS
from landslide_sota.data.robust_v2_forecast import robust_forecast_collate
from landslide_sota.training.losses import loss_fn
from landslide_sota.training.time_training import _last_observed_dt_minutes


def _backbone(model):
    # The paper evaluator uses either a clipped-input wrapper or the
    # checkpoint's linear residual decoder. Train through the full wrapper.
    return getattr(model, "backbone", getattr(model, "model", model))


def _forecast_layers(method, backbone):
    if method in ("PatchTST-Fusion", "Time-Aware TCN"):
        return [head[-1] for head in backbone.channel_heads]
    if method == "UniSTK-Net":
        return [backbone.forecast_head[-1]]
    if method == "TCN-PINN":
        return [head[-1] for head in backbone.channel_residual_heads]
    raise ValueError(f"Unknown original forecast method: {method}")


def _loss(model, backbone, cfg, batch, unseen_domain, nominal_leads):
    x, elapsed, padding, target, mask, horizons, domains = batch
    if not mask.any() or not mask.any(dim=1).all() or not torch.isfinite(target[mask]).all():
        raise ValueError("Adaptation requires finite released labels for every sampled window")
    if not (domains == unseen_domain).all():
        raise ValueError("Adaptation must use the fixed unseen-site context")

    # The paper's native target encodes D as the anchor-relative increment,
    # and V/C as normalized future readings. Mask unavailable labels before
    # the complete paper loss, and hide their realized acquisition times.
    target = target.masked_fill(~mask[..., None], 0.0)
    requested = horizons.new_tensor(HORIZONS).expand_as(horizons)
    horizons = requested if nominal_leads else torch.where(mask, horizons, requested)
    mean, log_var, _, _, _, physics_gate, _, physics = model(x, elapsed, padding, horizons, domains)
    return loss_fn(
        mean, log_var, target, mask, cfg, physics.detach(),
        backbone.bayesian_kl() if cfg.lambda_kl > 0.0 else None,
        last_state=x[:, -1, : mean.shape[-1]], physics_constraint_weight=physics_gate,
        horizon_minutes=horizons, norm_mean=backbone.domain_norm_mean, norm_std=backbone.domain_norm_std,
        target_mean=backbone.target_norm_mean, target_std=backbone.target_norm_std, domain_ids=domains,
        last_dt_minutes=_last_observed_dt_minutes(elapsed, padding),
    )


def adapt(method, model, dataset, issue_ns, device, *, cfg, batch_size=128, steps=32,
          learning_rate=2e-4, seed=42, scope="head", nominal_leads=False):
    """Return a site-specific copy fitted only on the causal calibration dataset."""
    if scope not in {"head", "all_except_embeddings"}:
        raise ValueError(f"Unknown original-model adaptation scope: {scope}")
    if batch_size < 1 or steps < 1 or not np.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("Expected a positive batch size, update count and learning rate")
    issue_ns = np.asarray(issue_ns)
    if issue_ns.shape != (len(dataset),) or not len(dataset) or issue_ns.dtype.kind not in "iu":
        raise ValueError("Expected one acquisition clock integer for each calibration row")
    device = torch.device(device)
    issues, origin_index = np.unique(issue_ns, return_inverse=True)
    positions = [np.flatnonzero(origin_index == i) for i in range(len(issues))]
    rng = np.random.default_rng(seed)
    start = int(rng.integers(len(issues)))

    adapted = deepcopy(model).to(device).eval()
    backbone = _backbone(adapted)
    unseen_domain = backbone.domain_embedding.num_embeddings - 1
    if unseen_domain != 8 or torch.count_nonzero(backbone.domain_embedding.weight[unseen_domain]):
        raise ValueError("Expected eight trained site rows and an appended zero unseen-site row")
    if scope == "head":
        adapted.requires_grad_(False)
        for layer in _forecast_layers(method, backbone):
            if not isinstance(layer, nn.Linear):
                raise TypeError(f"{method} does not have the expected original final forecast layer")
            layer.requires_grad_(True)
    backbone.domain_embedding.requires_grad_(False)
    recurrent = {}
    if scope == "all_except_embeddings" and device.type == "cuda":
        # cuDNN needs an RNN training forward to backpropagate. Keep dropout
        # disabled so both initializations use deterministic forecast features.
        for layer in backbone.modules():
            if isinstance(layer, nn.RNNBase):
                recurrent[layer] = layer.dropout
                layer.dropout = 0.0
                layer.train()
    fitted = {name: parameter for name, parameter in adapted.named_parameters() if parameter.requires_grad}
    optimizer = torch.optim.AdamW(fitted.values(), lr=learning_rate, weight_decay=0.0)
    losses = []
    for step in range(steps):
        # Give an equal number of draws to each early forecast origin, even
        # if an origin has fewer radar cells or available forecast horizons.
        groups = (step * batch_size + np.arange(batch_size) + start) % len(issues)
        indices = [int(rng.choice(positions[group])) for group in groups]
        batch = tuple(item.to(device) for item in robust_forecast_collate([dataset[index] for index in indices]))
        optimizer.zero_grad(set_to_none=True)
        loss = _loss(adapted, backbone, cfg, batch, unseen_domain, nominal_leads)
        if not torch.isfinite(loss):
            raise ValueError(f"{method}: nonfinite original-model adaptation loss at update {step + 1}")
        loss.backward()
        nn.utils.clip_grad_norm_(fitted.values(), cfg.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))

    for layer, dropout in recurrent.items():
        layer.dropout = dropout
    adapted.eval()
    old_parameters = dict(model.named_parameters())
    changed = {}
    for name, value in adapted.named_parameters():
        old = old_parameters[name].detach().to(value.device)
        count = int(torch.count_nonzero(value.detach() != old))
        if count and name not in fitted:
            raise RuntimeError(f"{method}: frozen parameter {name} changed during adaptation")
        if count:
            changed[name] = count
    old_buffers = dict(model.named_buffers())
    for name, value in adapted.named_buffers():
        if not torch.equal(value, old_buffers[name].to(value.device)):
            raise RuntimeError(f"{method}: frozen buffer {name} changed during adaptation")
    if not changed:
        raise RuntimeError(f"{method}: adaptation did not change any trainable parameter")
    return adapted, dict(
        protocol="paper_final_forecast_layers" if scope == "head" else "paper_all_except_embeddings",
        scope=scope, loss="checkpoint_paper_loss", optimizer="AdamW",
        updates=int(steps), batch_size=int(batch_size), learning_rate=float(learning_rate), weight_decay=0.0,
        seed=int(seed), draws=int(steps * batch_size), calibration_windows=int(len(dataset)),
        forecast_horizon="nominal_requested" if nominal_leads else "realized_acquisition",
        calibration_origins=int(len(issues)), unseen_domain_index=unseen_domain,
        trainable_parameters={name: p.numel() for name, p in fitted.items()},
        trainable_parameter_count=sum(p.numel() for p in fitted.values()), changed_parameters=changed,
        changed_parameter_count=sum(changed.values()), frozen_state_unchanged=True,
        total_model_parameters=sum(p.numel() for p in adapted.parameters()),
        initial_training_batch_loss=losses[0], last_training_batch_loss=losses[-1],
    )
