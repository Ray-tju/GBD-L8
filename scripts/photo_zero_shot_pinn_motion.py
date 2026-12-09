"""Calibrate TCN-PINN displacement to causal motion support on development sites."""

import numpy as np

from photo_zero_shot_dev_residual import _displacement_scale
from photo_zero_shot_network_policy import _validate_episodes
from photo_zero_shot_pinn_reference import METHOD


GROUP_COUNT = 4
LEADS = np.asarray((20., 60., 120.))
INTERVALS = np.diff(LEADS, prepend=0.)
ANCHOR = "weighted_history"
REFERENCE_NAMES = ("persistence", "physics", "recent_history", "robust_history")
STRENGTHS = (.20, .40, .70)
RULES = ("quiet_consensus", "tail_tapered_drift", "supported_physics", "late_rate_envelope")
CANDIDATES = (("baseline", 0.),) + tuple((rule, strength) for rule in RULES for strength in STRENGTHS)
MIN_MAE_GAIN = .003
MAX_GROUP_P95_RISE = .03
MAX_REGIME_MAE_RISE = .015
MAX_REGIME_P95_RISE = .025
REGIMES = ("lower_motion", "higher_motion")
MIN_REGIME_WINDOWS = 20
MAX_SHIFT = .75


def _motion_threshold(episodes):
    site_medians = [np.median(targets["state"][:, 0, 1]) for _, targets, _, _ in episodes]
    return max(float(np.median(site_medians)), .05)


def _proposals(base, reference, histories, state, scale, motion_threshold):
    forecast = np.asarray(base[..., 0], dtype=np.float64)
    matched = np.asarray(reference[..., 0], dtype=np.float64)
    issue, physics, recent, robust = (np.asarray(histories[name][..., 0], dtype=np.float64)
                                     for name in REFERENCE_NAMES)

    # Retain the common signed component only when both historical rates agree.
    recent_travel = recent - issue
    robust_travel = robust - issue
    agrees = np.sign(recent_travel) == np.sign(robust_travel)
    consensus_travel = np.where(agrees, np.sign(recent_travel)
                                * np.minimum(np.abs(recent_travel), np.abs(robust_travel)), 0.)
    consensus = issue + consensus_travel
    motion = np.maximum(state[..., 1], 0.) / motion_threshold
    trend = np.abs(state[..., 2])
    drift = forecast - issue
    quiet = 1. / (1. + motion**4)
    quiet_consensus = quiet * (consensus - forecast) / (1. + trend**2)

    # Large excursions supported by the causal history are tapered out of pullback.
    support = np.where(np.sign(consensus_travel) == np.sign(drift),
                       np.abs(consensus_travel), 0.) / scale
    tail_risk = np.abs(drift) / scale
    tail_taper = 1. / (1. + (.5 * tail_risk)**2)
    tail_tapered_drift = -quiet * tail_taper * drift / (1. + trend**2 + 4. * support**2)

    # Shift the matched reference only when the kinematic forecast is supported
    # by both history lengths. This keeps the PINN residual around that reference.
    physics_disagreement = np.maximum(np.abs(physics - recent), np.abs(physics - robust)) / scale
    physics_support = (.30 + .70 * (1. - quiet)) / (1. + physics_disagreement**2)
    supported_physics = physics_support * (physics - matched)

    # Late rate is softly limited to the interval spanned by causal rates and
    # the earlier 20-to-60 minute PINN forecast slope.
    earlier_model_rate = (forecast[:, 1] - forecast[:, 0]) / INTERVALS[1]
    recent_rate = (recent[:, 2] - recent[:, 1]) / INTERVALS[2]
    robust_rate = (robust[:, 2] - robust[:, 1]) / INTERVALS[2]
    rates = np.stack((earlier_model_rate, recent_rate, robust_rate), axis=-1)
    target_rate = (forecast[:, 2] - forecast[:, 1]) / INTERVALS[2]
    margin = .10 * scale[2] / INTERVALS[2]
    permitted = np.clip(target_rate, rates.min(axis=-1) - margin, rates.max(axis=-1) + margin)
    uncertainty = INTERVALS[2] * (rates.max(axis=-1) - rates.min(axis=-1)) / scale[2]
    late_rate_envelope = np.zeros_like(forecast)
    late_rate_envelope[:, 2] = INTERVALS[2] * (permitted - target_rate) / (1. + uncertainty)
    return dict(zip(RULES, (quiet_consensus, tail_tapered_drift, supported_physics, late_rate_envelope)))


def _offset(amount, strength, scale):
    limit = MAX_SHIFT * scale
    return limit * np.tanh(strength * amount / limit)


def _metrics(error):
    absolute = np.abs(error)
    return np.stack((absolute.mean(axis=0), np.quantile(absolute, .95, axis=0)), axis=-1)


def _site_scores(base, reference, histories, state, targets, scale, threshold):
    proposals = _proposals(base, reference, histories, state, scale, threshold)
    motion = state[:, 0, 1] >= threshold
    overall, regimes = [], []
    for lead in range(3):
        valid = targets["mask"][:, lead]
        error = targets["y"][valid, lead, 0] - base[valid, lead, 0]
        adjustments = np.stack((np.zeros_like(error), *(
            _offset(proposals[rule][valid, lead], strength, scale[lead]) for rule, strength in CANDIDATES[1:]
        )), axis=-1)
        errors = error[:, None] - adjustments
        overall.append(_metrics(errors))
        pieces = []
        for regime in (False, True):
            cells = motion[valid] == regime
            pieces.append(_metrics(errors[cells]) if cells.sum() >= MIN_REGIME_WINDOWS
                          else np.full((len(CANDIDATES), 2), np.nan))
        regimes.append(np.stack(pieces))
    return np.stack(overall), np.stack(regimes)


def _validate_references(episodes):
    for name, targets, anchor, _ in episodes:
        state = targets.get("state")
        if state is None or state.shape != anchor.shape or not np.isfinite(state).all():
            raise ValueError(f"Motion correction needs aligned causal state for {name}")
        for key in REFERENCE_NAMES:
            reference = targets.get("references", {}).get(key)
            if reference is None or reference.shape != anchor.shape or not np.isfinite(reference[..., 0]).all():
                raise ValueError(f"Motion correction needs aligned {key} displacement for {name}")


def fit(episodes, policy):
    """Choose the rule for each lead on development groups excluded from its replay fit."""
    from photo_zero_shot_joint_base import fit_joint_replay, replay_joint

    episodes = tuple(sorted(episodes, key=lambda episode: episode[0]))
    sites, methods = _validate_episodes(episodes)
    if METHOD not in methods or len(sites) < 2 * GROUP_COUNT:
        raise ValueError("TCN-PINN and at least eight development sites are required")
    _validate_references(episodes)
    groups = [episodes[index::GROUP_COUNT] for index in range(GROUP_COUNT)]
    site_scores, group_scores, regime_scores = [], [], []
    for index, held in enumerate(groups):
        train = [episode for i, group in enumerate(groups) if i != index for episode in group]
        fold_policy = fit_joint_replay(train, policy)
        scale = _displacement_scale(fold_policy, METHOD)
        threshold = _motion_threshold(train)
        group_scores_rows = []
        for _, targets, anchor, neural in held:
            histories = {ANCHOR: anchor, **targets["references"]}
            base, reference = replay_joint(fold_policy, policy, METHOD, histories, neural, targets)
            overall, regimes = _site_scores(base, reference, histories, targets["state"], targets, scale, threshold)
            site_scores.append(overall)
            regime_scores.append(regimes)
            group_scores_rows.append(overall)
        group_scores.append(np.mean(group_scores_rows, axis=0))

    macro = np.mean(site_scores, axis=0)
    grouped = np.stack(group_scores)
    wins = (grouped[..., 0] < grouped[:, :, :1, 0]).sum(axis=0)
    regimes = np.stack(regime_scores)
    count = np.isfinite(regimes).sum(axis=0)
    regime_macro = np.divide(np.nansum(regimes, axis=0), count, out=np.full_like(regimes[0], np.nan), where=count > 0)
    no_regime_risk = ((regime_macro <= regime_macro[:, :, :1] * np.asarray((1. + MAX_REGIME_MAE_RISE,
                                                                           1. + MAX_REGIME_P95_RISE)))
                      | (count < 2)).all(axis=(1, 3))
    accepted = ((macro[..., 0] < (1. - MIN_MAE_GAIN) * macro[:, :1, 0])
                & (macro[..., 1] <= macro[:, :1, 1]) & (2 * wins >= GROUP_COUNT)
                & (grouped[..., 1] <= (1. + MAX_GROUP_P95_RISE) * grouped[:, :, :1, 1]).all(axis=0)
                & no_regime_risk)
    accepted[:, 0] = True
    indices = np.argmin(np.where(accepted, macro[..., 0], np.inf), axis=1)

    scale = _displacement_scale(policy, METHOD)
    leads = []
    for lead, selected in enumerate(indices):
        candidates = []
        for index, (rule, strength) in enumerate(CANDIDATES):
            motion_metrics = {}
            for regime, name in enumerate(REGIMES):
                if count[lead, regime, index, 0]:
                    mae, p95 = regime_macro[lead, regime, index]
                    motion_metrics[name] = dict(sites=int(count[lead, regime, index, 0]),
                                                mae=float(mae), p95ae=float(p95))
            candidates.append(dict(rule=rule, strength=strength, mae=float(macro[lead, index, 0]),
                                   p95ae=float(macro[lead, index, 1]), groups_improved=int(wins[lead, index]),
                                   accepted=bool(accepted[lead, index]), motion_groups=motion_metrics))
        leads.append(dict(candidates[selected], scale=float(scale[lead]),
                          baseline_mae=float(macro[lead, 0, 0]), baseline_p95ae=float(macro[lead, 0, 1]),
                          candidates=candidates))
    return dict(schema="photo_zero_shot_pinn_motion_v1", method=METHOD, leads=leads,
                motion_threshold=_motion_threshold(episodes), external_labels_used=False,
                validation_groups=[[site for site, *_ in group] for group in groups],
                selection="equal-site development MAE with P95AE and motion-regime guards",
                minimum_relative_mae_gain=MIN_MAE_GAIN, maximum_group_relative_p95ae_rise=MAX_GROUP_P95_RISE,
                maximum_regime_relative_mae_rise=MAX_REGIME_MAE_RISE,
                maximum_regime_relative_p95ae_rise=MAX_REGIME_P95_RISE, maximum_displacement_error_scales=MAX_SHIFT)


def predict(fitted, base, matched_reference, histories, state):
    """Apply the locked displacement rules while preserving velocity and coherence."""
    leads = fitted["leads"]
    if all(entry["rule"] == "baseline" for entry in leads):
        return base
    scale = np.asarray([entry["scale"] for entry in leads])
    proposals = _proposals(base, matched_reference, histories, state, scale, fitted["motion_threshold"])
    result = base.copy()
    for lead, entry in enumerate(leads):
        if entry["rule"] != "baseline":
            result[:, lead, 0] += _offset(proposals[entry["rule"]][:, lead], entry["strength"], scale[lead])
    return result
