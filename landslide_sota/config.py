from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass
class Config:
    dataset_dir: str = "data/raw"
    output_dir: str = "outputs/single_dataset"
    seed: int = 42
    d_model: int = 64
    transformer_layers: int = 2
    nhead: int = 4
    dropout: float = 0.16
    batch_size: int = 512
    num_workers: int = 0
    samples_per_epoch: int = 30000
    epochs: int = 80
    patience: int = 8
    learning_rate: float = 2e-4
    min_learning_rate: float = 1e-5
    weight_decay: float = 5e-4
    grad_clip: float = 1.0
    huber_delta: float = 0.75
    lambda_nll: float = 0.10
    lambda_trend: float = 0.16
    lambda_corr: float = 0.02
    lambda_coherence: float = 0.03
    lambda_bias: float = 0.12
    lambda_displacement_increment: float = 0.30
    linear_residual: bool = False
    dual_anchor: bool = False
    # Raw-domain auxiliary physics: displacement increment over a horizon
    # should be consistent with the average speed.  Coherence gates the
    # strength of this constraint so low-quality radar observations do not
    # force noisy speed spikes into the displacement forecast.
    lambda_kinematic_consistency: float = 0.00
    # The future speed label is an interval observation at ``t+h`` rather than
    # the exact average speed over ``[t, t+h]``.  For the proposed model we
    # detach it inside the displacement-only kinematic residual so cumulative
    # displacement supervision cannot distort the auxiliary speed forecast.
    kinematic_consistency_detach_speed: bool = False
    kinematic_consistency_min_coherence_weight: float = 0.25
    lambda_monotonic_displacement: float = 0.035
    lambda_speed_smoothness: float = 0.015
    # Forecasting is evaluated primarily on cumulative displacement.  Speed and
    # coherence remain useful physical context / auxiliary supervision, but
    # should not dominate model selection when their normalized variance is
    # small or noisy.
    displacement_loss_weight: float = 6.00
    speed_loss_weight: float = 0.35
    coherence_loss_weight: float = 0.25
    # Speed and coherence are interval observations.  In the present radar
    # sources their 60/120-min persistence is substantially lower than that
    # of cumulative displacement.  Retain them as auxiliary supervision, but
    # gradually reduce their contribution at the longest forecast horizon.
    # ``1`` disables the discount; values in ``(0, 1)`` are the multiplier at
    # the final horizon.
    auxiliary_long_horizon_discount: float = 0.35
    horizon_loss_max: float = 2.20
    long_horizon_selection_boost: float = 1.75
    worst_group_selection_weight: float = 0.35
    risk_sampling_strength: float = 1.50
    target_activity_sampling_strength: float = 2.50
    blend_min: float = 0.12
    blend_max: float = 0.85
    physics_blend_min: float = 0.10
    physics_blend_max: float = 0.75
    warning_horizon_step: int = 6
    warning_train_quantile: float = 0.99
    danger_train_quantile: float = 0.999
    danger_threshold_multiplier: float = 1.5
    spatial_batch_size: int = 1024
    mc_dropout_samples: int = 20
    model_name: str = "gbd_l8_forecast"
    prior_history: int = 12
    prior_history_minutes: float = 120.0
    residual_scale: float = 2.20
    patch_residual_scale: float = 2.00
    coherence_output_temperature: float = 0.25
    displacement_increment_temperature: float = 0.08
    # Raw cumulative displacement is mostly progressive, but both sources
    # contain short radar/noise backtracks (notably QiKe).  A 0.08-unit floor
    # clipped a non-trivial part of valid 20-min targets.  This remains a soft
    # monotonic constraint while allowing the model to match observed values.
    displacement_backtrack_tolerance: float = 0.35
    robust_velocity_clip: float = 2.50
    trend_anchor_strength: float = 0.00
    expert_temperature: float = 0.75
    ns_dropout_sigma: float = 1.0
    dpc_modulation_scale: float = 0.15
    # Explicit architectural switches used only by controlled ablation runs.
    # The formal method keeps both enabled.  They are separate from loss
    # weights so ``w/o DPC`` can remove deep conditioning and replace the
    # dynamic likelihood gate with a fixed physics likelihood.
    use_deep_physics_conditioning: bool = True
    use_dynamic_physics_constraint: bool = True
    auxiliary_disp_fusion_scale: float = 0.00
    # Proposed-model causal posterior innovation branch.  This is a
    # data-adaptive residual pathway inside Adaptive DPC-BPINN, not an ensemble
    # with a comparison method.  It learns fast/accelerating temporal residuals
    # while the DPC gate relaxes the physical likelihood when its experts
    # disagree.
    causal_innovation_strength: float = 0.90
    use_causal_posterior_innovation: bool = True
    physics_disagreement_temperature: float = 1.00
    innovation_physics_relaxation: float = 0.75
    # Ours can consume the causal one-hop message extracted from the ordered
    # radar spatial grid.  This is deliberately a graph-conditioned adapter,
    # not a Fourier operator: the sources have different grids and no shared
    # metric coordinate system for a safe FNO resampling step.
    use_spatial_graph_adapter: bool = True
    spatial_graph_adapter_strength: float = 0.10
    spatial_graph_physics_floor: float = 0.35
    use_network_multiscale_fusion: bool = False
    network_fusion_scales_minutes: str = "360"
    network_uncertainty_fusion_strength: float = 0.15
    lambda_physics: float = 0.04
    # Relative weights for the BPINN physics likelihood on interval auxiliary
    # channels.  Their physical priors are intentionally optional because
    # speed/coherence are measured states, not cumulative conservation laws.
    physics_speed_weight: float = 0.05
    physics_coherence_weight: float = 0.03
    lambda_kl: float = 1e-7
    # Train the data-residual predictor before activating the DPC physics
    # likelihood.  This prevents a strong but imperfect kinematic prior from
    # locking the learned branch to a baseline during early epochs.
    physics_warmup_epochs: int = 0
    physics_noise_std: float = 0.28
    weight_prior_std: float = 1.0
    risk_physics_envelope_strength: float = 0.80
    risk_neural_alpha_floor: float = 0.12
    calibration_displacement_anchor_min_gain: float = 0.015
    calibration_speed_anchor_min_gain: float = 0.060
    calibration_coherence_anchor_min_gain: float = 0.040
    calibration_residual_min_gain: float = 0.025
    device: str = "auto"


def args_config() -> Config:
    parser = argparse.ArgumentParser()
    for name, field in Config.__dataclass_fields__.items():
        value = field.default
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    return Config(**vars(parser.parse_args()))
