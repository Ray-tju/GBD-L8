"""Evaluate the frozen PHOTO benchmark models on the two unseen sites."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

import torch

from scripts import run_gbd_l8_external_sites as external

from scripts import train_standalone_pinn_v11 as pinn

from landslide_sota.data.robust_v2_forecast import RobustForecastWindowDataset

from landslide_sota.models.linear_residual import LinearTrendResidualForecaster

from run_photo_benchmark import PAPER_DATASET_SHA256, PAPER_OPTIMIZATION, RETAINED_BUDGET

HORIZONS = external.HORIZONS

CHECKPOINTS = {
    "PatchTST-Fusion": ("baseline_run", "best_patch_transformer.pt"),
    "Time-Aware TCN": ("baseline_run", "best_time_aware_tcn.pt"),
    "UniSTK-Net": ("baseline_run", "best_unistk_net.pt"),
    "TCN-PINN": ("tcn_run", "best_tcn_pinn.pt"),
}

BASELINE_NAMES = {
    "Persistence": "Persistence",
    "Physics-Kinematic": "Physics-Kinematic",
    "Linear-Trend": "Physics-Linear-Trend",
}

SHARED_CONTEXT = {
    "inference_passes_per_model": 1,
    "embedding_rule": "fixed zero vector",
    "normalization_fit": "joint_all_sources/train",
    "unseen_domain_rule": "one shared unseen context",
    "domain_weights": {},
}

class PaperInput(torch.nn.Module):
    """Keep the checkpoint input clipping while decoding against raw anchors."""

    def __init__(self, model, clip):
        super().__init__()
        self.model = model
        self.clip = clip

    def forward(self, x, *args):
        return self.model(x.clamp(-8.0, 8.0) if self.clip else x, *args)

def make_view(dataset, indices, norm, split, **context):
    return RobustForecastWindowDataset(
        dataset, "joint_all_sources", split, norm, HORIZONS, indices=indices,
        target_row_policy="exact_origin_rows", feature_set="physics",
        spatial_context_radius=0, **context,
    )

def development_view(dataset):
    train = dataset["splits"]["joint_all_sources"]["train"]
    norm = pinn.benchmark.fit_joint_forecast_normalization(
        dataset, "joint_all_sources", train, HORIZONS, source_aware=True,
    )
    support = pinn.benchmark.train_global_context_point_support(dataset, train)
    view = make_view(dataset, train, norm, "train", global_context_point_ids_by_source=support)
    positions = pinn.benchmark.eval_positions(
        view, window_policy="canonical", preferred_window_minutes=360.0,
    )
    duration = dataset["samples"]["window_duration_min"][view.indices[positions]]
    return view, norm, float(np.nanmax(duration))

def restore_model(name, state, norm, view, lookback, device, *, load_weights=True):
    classes = {
        "PatchTST-Fusion": pinn.benchmark.TimeAwarePatchTransformerForecaster,
        "Time-Aware TCN": pinn.benchmark.TimeAwareTCNForecaster,
        "UniSTK-Net": pinn.benchmark.SFVLSTMForecaster,
        "TCN-PINN": pinn.TimeAwareTCNPINNForecaster,
    }
    kwargs = dict(
        input_features=view.input_features, output_channels=3, horizon_minutes=HORIZONS,
        cfg=external.checkpoint_config(state), num_domains=len(norm.source_to_domain),
        norm_mean=norm.mean, norm_std=norm.std,
        target_mean=norm.target_mean, target_std=norm.target_std,
    )
    if name in {"UniSTK-Net", "TCN-PINN"}:
        kwargs["lookback_minutes"] = lookback
    if name == "UniSTK-Net":
        names = pinn.benchmark.forecast_adapter.GLOBAL_SPATIAL_CONTEXT_FEATURES
        kwargs["sfv_feature_indices"] = tuple(
            i for i, name in enumerate(view.input_feature_names) if name in names
        )
    model = classes[name](**kwargs)
    if kwargs["cfg"].linear_residual:
        model = LinearTrendResidualForecaster(model, clip_input=view.is_v6_dual_pool, dual_anchor=kwargs["cfg"].dual_anchor)
        if load_weights:
            model.load_state_dict(state["model"], strict=True)
        return model.to(device)
    if load_weights:
        model.load_state_dict(state["model"], strict=True)
    return PaperInput(model, view.is_v6_dual_pool).to(device)

def validate_checkpoints(checkpoints, norm, diagnostic, batch_sizes=None, *, paper_release=False):
    if len(norm.source_to_domain or {}) != 8:
        raise ValueError("The development dataset must define eight distinct training domains.")
    reference = {
        "domain_norm_mean": norm.mean, "domain_norm_std": norm.std,
        "target_norm_mean": norm.target_mean, "target_norm_std": norm.target_std,
    }
    for name, state in checkpoints.items():
        if not diagnostic:
            expected = PAPER_OPTIMIZATION | {"samples_per_epoch": RETAINED_BUDGET["samples_per_epoch"]}
            if paper_release:
                expected.update(epochs=120, learning_rate=.0002, batch_size=2048 if name == "TCN-PINN" else 7000)
            elif batch_sizes is not None:
                expected["batch_size"] = batch_sizes[CHECKPOINTS[name][1]]
            for key, value in expected.items():
                if state["config"].get(key) != value:
                    raise ValueError(f"{name}: expected paper {key}={value}; found {state['config'].get(key)}")
        params = state["model"]
        prefix = "backbone." if state["config"].get("linear_residual") else ""
        if params[prefix + "domain_embedding.weight"].shape[0] != 8:
            raise ValueError(f"{name}: checkpoint does not have the eight paper domains")
        for key, expected in reference.items():
            if prefix + key in params:
                np.testing.assert_allclose(params[prefix + key].numpy(), expected, rtol=1e-5, atol=1e-6,
                                           err_msg=f"{name}: {key} differs from the development split")
    if len({s["config"]["displacement_backtrack_tolerance"] for s in checkpoints.values()}) != 1:
        raise ValueError("The benchmark checkpoints disagree on the displacement baseline tolerance.")

def external_context(view, development):
    """Apply the paper's site-size descriptors using the development denominators."""
    scale_keys = (("source_extent_log_proxy", "raw_point_count"),
                  ("source_sampled_point_log_proxy", "sampled_point_count"))
    maxima = {
        key: max(meta[count] for meta in development.source_spatial_metadata.values())
        for key, count in scale_keys
    }
    for meta in view.source_spatial_metadata.values():
        for key, count in scale_keys:
            meta[key] = float(np.log1p(meta[count]) / np.log1p(maxima[key]))

def append_unseen_context(models, registered, pooled):
    """Add a zero embedding and pooled scale row for inference, preserving the eight trained rows."""
    fields = {"domain_norm_mean": "mean", "domain_norm_std": "std",
              "target_norm_mean": "target_mean", "target_norm_std": "target_std"}
    combined = {field: np.vstack((getattr(registered, field), getattr(pooled, field)))
                for field in fields.values()}
    for model in models.values():
        backbone = model.model if isinstance(model, PaperInput) else model.backbone
        weights = backbone.domain_embedding.weight.detach()
        if weights.shape[0] != combined["mean"].shape[0] - 1:
            raise ValueError("Inconsistent site embeddings and normalization domains")
        backbone.domain_embedding = torch.nn.Embedding.from_pretrained(
            torch.cat((weights, torch.zeros_like(weights[:1]))), freeze=True)
        for buffer, field in fields.items():
            original = getattr(backbone, buffer)
            extra = original.new_tensor(getattr(pooled, field)).reshape(1, -1)
            setattr(backbone, buffer, torch.cat((original, extra)))
    return replace(pooled, **combined)

def verify_historical_retrain(report, checkpoints):
    """Match each freshly fitted model's configuration to its authenticated recipe."""
    from scripts.photo_historical_recipe import RECIPE_SHA256, check_historical_config, read_release_configs
    from scripts.photo_paper_release import WEIGHT_FILES

    protocol = report["training_protocol"]
    release_hashes = {method: digest for method, (_, digest) in WEIGHT_FILES.items()}
    if protocol.get("release_checkpoint_sha256") != release_hashes:
        raise ValueError("Training did not record the four verified historical recipe sources.")
    if "training_recipe_sha256" in protocol and protocol["training_recipe_sha256"] != RECIPE_SHA256:
        raise ValueError("Training used a different historical recipe manifest")
    if any(protocol.get(k) for k in ("auto_batch", "dual_anchor", "linear_residual")):
        raise ValueError("The historical training recipe uses fixed batches and original model heads.")
    for method, reference in read_release_configs().items():
        actual = checkpoints[method]
        check_historical_config(method, actual["config"], reference)
        filename = CHECKPOINTS[method][1]
        if report["checkpoint_batch_sizes"].get(filename) != actual["config"]["batch_size"]:
            raise ValueError(f"Recorded batch size differs from the fitted checkpoint for {method}.")
