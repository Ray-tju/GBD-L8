"""Learn a source-only signed residual around the fixed adaptive hindcast forecast."""

import numpy as np

from photo_zero_shot_dev_residual import _displacement_scale
from photo_zero_shot_network_policy import _validate_episodes
from photo_zero_shot_pinn_hindcast import (
    BANK_WIDTH, MAX_GROUP_P95_RISE, MAX_P95_RISE, MAX_REGIME_RISE, MIN_INCREMENTAL_MAE_GAIN, MIN_REGIME_WINDOWS,
    _incremental_comparison, _metrics, _validate_hindcasts, predict as predict_hindcast,
)
from photo_zero_shot_pinn_motion import ANCHOR, GROUP_COUNT, LEADS, METHOD, _motion_threshold, _validate_references


INTERVALS = np.diff(LEADS, prepend=0.)
MAX_SHIFT = .75
MIN_MAE_GAIN = .001
CORE_FEATURES = 7
# The two transition scales distinguish a median-like loss from a more
# tail-sensitive smooth absolute loss, measured in source displacement units.
RECIPES = (("baseline", None, None),) + tuple(
    (name, ridge, transition) for name in ("signed_kinematics", "motion_interactions")
    for ridge, transition in ((.018, .12), (.075, .12), (.075, .35), (.25, .35))
)
ADAPTIVE_RECIPES = RECIPES + tuple(
    (name, ridge, .22) for name in ("signed_kinematics", "motion_interactions") for ridge in (.035, .13)
)
BASE_CHOICES = tuple((index, 1., "none") for index in range(len(RECIPES)))
ADAPTIVE_CHOICES = BASE_CHOICES + tuple(
    (index, 1., "none") for index in range(len(RECIPES), len(ADAPTIVE_RECIPES))
) + tuple(
    (index, gain, "none") for index in range(1, len(ADAPTIVE_RECIPES)) for gain in (1.25, 1.5, 1.75, 2.)
) + tuple(
    (index, gain, gate) for index in range(1, len(ADAPTIVE_RECIPES))
    for gate in ("expert_agreement", "signed_support", "tail_taper") for gain in (1.25, 1.75, 2.)
)


def _expert(bank):
    origin, scale = np.moveaxis(np.asarray(bank[..., :2], dtype=np.float64), -1, 0)
    increment, signed, absolute = np.split(np.asarray(bank[..., 2:-1], dtype=np.float64), 3, axis=-1)
    availability = np.sqrt(np.clip(bank[..., -1], 0., 1.))
    relative_error = (absolute - absolute.min(axis=-1, keepdims=True)) / np.maximum(
        np.median(absolute, axis=-1, keepdims=True), .35)
    weights = np.exp(-2.5 * relative_error)
    weights /= weights.sum(axis=-1, keepdims=True)
    average = (weights * increment).sum(axis=-1)
    expected_error = (weights * absolute).sum(axis=-1)
    agreement = 1. / (1. + np.sqrt((weights * np.square(increment - average[..., None])).sum(axis=-1))
                      / (.25 + expected_error))
    skill = np.clip((absolute[..., 0] - expected_error) / (.15 + absolute[..., 0]), 0., 1.)
    bias = scale * (weights * np.clip(signed, -1., 1.)).sum(axis=-1)
    return origin + scale * average, bias, skill, agreement, availability


def _features(base, reference, histories, state, scale, threshold, *, with_evidence=False):
    banks = histories["hindcast"]
    if banks.shape[-1] != 2 * BANK_WIDTH:
        raise ValueError("Learned hindcast residual requires both causal hindcast banks")
    uniform, uniform_bias, uniform_skill, uniform_agreement, enough = _expert(banks[..., :BANK_WIDTH])
    recent, recent_bias, recent_skill, recent_agreement, recent_enough = _expert(banks[..., BANK_WIDTH:])
    available = np.minimum(enough, recent_enough)
    forecast = np.asarray(base[..., 0], dtype=np.float64)
    matched = np.asarray(reference[..., 0], dtype=np.float64)
    issue = np.asarray(histories["persistence"][..., 0], dtype=np.float64)
    correction = forecast - matched

    # An abrupt change in the rate of the learned trajectory is a signed
    # feature. A consistent observed trend can support the new rate.
    correction_rate = np.diff(correction, axis=1, prepend=0.) / INTERVALS
    prior_rate = np.column_stack((correction_rate[:, 0], correction_rate[:, :-1]))
    rate_tension = (prior_rate - correction_rate) * INTERVALS
    expert_interval_tension = np.diff(recent - forecast, axis=1, prepend=0.)
    quiet = 1. / (1. + np.square(np.maximum(state[..., 1], 0.) / threshold) + np.square(state[..., 2]))
    quality = np.clip(state[..., 0], 0., 1.)
    skill = .5 * (uniform_skill + recent_skill)
    agreement = .5 * (uniform_agreement + recent_agreement)
    rate_conflict = (np.diff(recent - issue, axis=1, prepend=0.)
                     * np.diff(forecast - issue, axis=1, prepend=0.) < 0.)
    core = np.tanh(np.stack((uniform - forecast, recent - uniform, uniform_bias, recent_bias - uniform_bias,
                            rate_tension, expert_interval_tension, correction), axis=-1) / scale[None, :, None])
    interactions = np.stack((core[..., 0] * skill * agreement, core[..., 1] * (1. - quiet),
                             core[..., 2] * agreement * quality, core[..., 3] * recent_skill,
                             core[..., 4] * (1. - agreement) * (1. - quality), core[..., 5] * rate_conflict,
                             core[..., 6] * quiet, np.tanh((issue - forecast) / scale) * quiet,
                             np.tanh((recent - matched) / scale) * agreement * (1. - quiet)), axis=-1)
    # With no observable prior trial, every basis coefficient is inactive.
    design = np.concatenate((core, interactions), axis=-1) * available[..., None]
    if not with_evidence:
        return design
    bank_agreement = 1. / np.sqrt(1. + np.square((recent - uniform) / scale))
    confidence = (.55 + .45 * skill) * agreement * bank_agreement
    signed_bias = .5 * (uniform_bias + recent_bias) / scale
    sign_consensus = np.where(uniform_bias * recent_bias > 0., 1., .5)
    signed_confidence = sign_consensus * np.tanh(np.abs(signed_bias))
    return design, np.stack((confidence, signed_bias, signed_confidence), axis=-1)


def _upstream_view(policy, scale, threshold):
    source = policy["pinn_hindcast"]
    leads = [dict(entry, scale=float(value)) for entry, value in zip(source["leads"], scale)]
    return dict(source, leads=leads, motion_threshold=threshold)


def _examples(episodes, fold, policy, scale, threshold, replay, adaptive):
    upstream = policy["pinn_hindcast"] if fold is policy else _upstream_view(policy, scale, threshold)
    examples = []
    for _, targets, anchor, neural in episodes:
        histories = {ANCHOR: anchor, **targets["references"]}
        native, reference = replay(fold, policy, METHOD, histories, neural, targets)
        base = predict_hindcast(upstream, native, reference, histories, targets["state"])
        design = _features(base, reference, histories, targets["state"], scale, threshold, with_evidence=adaptive)
        features, evidence = design if adaptive else (design, None)
        errors = np.asarray(targets["y"][..., 0], dtype=np.float64) - base[..., 0]
        examples.append((features, errors, targets["mask"], targets["state"][:, 0, 1] >= threshold, evidence))
    return examples


def _fit_coefficients(examples, lead, scale, family, ridge, transition):
    width = examples[0][0].shape[-1]
    if family == "baseline":
        return np.zeros(width)
    active = CORE_FEATURES if family == "signed_kinematics" else width
    x = np.concatenate([features[valid[:, lead], lead, :active] for features, _, valid, _, _ in examples])
    y = np.concatenate([errors[valid[:, lead], lead] for _, errors, valid, _, _ in examples]) / scale
    counts = np.asarray([valid[:, lead].sum() for _, _, valid, _, _ in examples])
    site_weights = np.repeat(1. / (len(counts) * counts), counts)
    coefficients = np.zeros(active)
    penalty = ridge * np.eye(active)
    for _ in range(8):
        remaining = y - x @ coefficients
        weights = site_weights * np.minimum(1., transition / np.maximum(np.abs(remaining), 1.e-12))
        weighted_x = x * weights[:, None]
        coefficients = np.linalg.solve(x.T @ weighted_x + penalty, weighted_x.T @ y)
    return np.pad(coefficients, (0, width - active))


def _offset(normalized, scale):
    return MAX_SHIFT * scale * np.tanh(normalized / MAX_SHIFT)


def _gated_amount(normalized, gain, gate, evidence):
    if gate == "none":
        return gain * normalized
    confidence, signed_bias, signed_confidence = evidence.T
    if gate == "expert_agreement":
        multiplier = .50 + .50 * confidence
    elif gate == "signed_support":
        # Opposing corrections require stronger learned evidence when the
        # causal experts have recently been under- or over-predicting together.
        opposing = np.sign(normalized) * np.sign(signed_bias) < 0.
        multiplier = (.65 + .35 * confidence) * (1. - .65 * opposing * signed_confidence)
    elif gate == "tail_taper":
        multiplier = (.6 + .4 * confidence) / np.sqrt(1. + np.square(normalized / .65))
    else:
        raise ValueError(f"Unknown learned hindcast gate {gate}")
    return gain * multiplier * normalized


def _site_scores(examples, lead, scale, coefficients, choices):
    scores, regimes = [], []
    for features, errors, mask, motion, evidence in examples:
        valid = mask[:, lead]
        x = features[valid, lead]
        # Use the original matrix shape for the legacy comparator even when
        # the expanded candidate grid is present.
        normalized = x @ coefficients[:len(RECIPES)].T
        if len(coefficients) > len(RECIPES):
            normalized = np.column_stack((normalized, x @ coefficients[len(RECIPES):].T))
        evidence = evidence[valid, lead] if evidence is not None else None
        values = np.column_stack([_gated_amount(normalized[:, index], gain, gate, evidence)
                                  for index, gain, gate in choices])
        deviations = errors[valid, lead, None] - _offset(values, scale)
        scores.append(_metrics(deviations))
        regions = [deviations[motion[valid] == active] for active in (False, True)]
        regimes.append(np.stack([_metrics(values) if len(values) >= MIN_REGIME_WINDOWS
                                 else np.full((len(choices), 2), np.nan) for values in regions]))
    return np.stack(scores), np.stack(regimes)


def fit(episodes, policy, *, adaptive=False):
    """Select and refit a robust residual for each lead on development sites."""
    from photo_zero_shot_joint_base import fit_motion_replay, replay_motion

    episodes = tuple(sorted(episodes, key=lambda episode: episode[0]))
    sites, methods = _validate_episodes(episodes)
    if METHOD not in methods or len(sites) < 2 * GROUP_COUNT:
        raise ValueError("TCN-PINN and at least eight development sites are required")
    if policy.get("pinn_hindcast", {}).get("schema") != "photo_zero_shot_pinn_hindcast_v2":
        raise ValueError("Learned hindcast residual requires the frozen adaptive hindcast policy")
    _validate_references(episodes)
    _validate_hindcasts(episodes, recent=True)
    recipes = ADAPTIVE_RECIPES if adaptive else RECIPES
    choices = ADAPTIVE_CHOICES if adaptive else BASE_CHOICES
    groups = [episodes[index::GROUP_COUNT] for index in range(GROUP_COUNT)]
    metrics, grouped, regimes = [], [], []
    for index, held in enumerate(groups):
        training = [episode for j, group in enumerate(groups) if j != index for episode in group]
        fold = fit_motion_replay(training, policy)
        scale = _displacement_scale(fold, METHOD)
        threshold = _motion_threshold(training)
        train = _examples(training, fold, policy, scale, threshold, replay_motion, adaptive)
        validation = _examples(held, fold, policy, scale, threshold, replay_motion, adaptive)
        scores, by_motion = [], []
        for lead in range(len(LEADS)):
            coefficients = np.stack([_fit_coefficients(train, lead, scale[lead], *recipe) for recipe in recipes])
            lead_scores, lead_motion = _site_scores(validation, lead, scale[lead], coefficients, choices)
            scores.append(lead_scores)
            by_motion.append(lead_motion)
        scores = np.stack(scores, axis=1)
        metrics.append(scores)
        grouped.append(scores.mean(axis=0))
        regimes.append(np.stack(by_motion, axis=1))

    macro = np.concatenate(metrics).mean(axis=0)
    grouped = np.stack(grouped)
    wins = (grouped[..., 0] < grouped[:, :, :1, 0]).sum(axis=0)
    regimes = np.concatenate(regimes)
    counts = np.isfinite(regimes).sum(axis=0)
    regime_macro = np.divide(np.nansum(regimes, axis=0), counts, out=np.full_like(regimes[0], np.nan), where=counts > 0)
    regime_guard = ((regime_macro <= regime_macro[:, :, :1] * (1. + np.asarray(MAX_REGIME_RISE)))
                    | (counts < 2)).all(axis=(1, 3))
    accepted = ((macro[..., 0] < (1. - MIN_MAE_GAIN) * macro[:, :1, 0])
                & (macro[..., 1] <= (1. + MAX_P95_RISE) * macro[:, :1, 1])
                & (grouped[..., 1] <= (1. + MAX_GROUP_P95_RISE) * grouped[:, :, :1, 1]).all(axis=0)
                & (2 * wins >= GROUP_COUNT) & regime_guard)
    accepted[:, 0] = True
    if adaptive:
        original = len(BASE_CHOICES)
        original_selected, incremental_wins, improved = _incremental_comparison(
            macro, grouped, regime_macro, counts, accepted, original)
        accepted[:, original:] &= improved[:, original:]
    selected = np.argmin(np.where(accepted, macro[..., 0], np.inf), axis=1)

    scale = _displacement_scale(policy, METHOD)
    threshold = _motion_threshold(episodes)
    # The incoming v2 policy is kept exactly for refitting on all source sites.
    # Its threshold remains part of the locked policy rather than being refitted
    # on the external archive.
    all_examples = (_examples(episodes, policy, policy, scale, threshold, replay_motion, False) if selected.any() else None)
    entries = []
    for lead, chosen in enumerate(selected):
        candidates = []
        for i, (recipe, gain, gate) in enumerate(choices):
            family, ridge, transition = recipes[recipe]
            candidate = dict(rule=family, ridge=ridge, huber_transition=transition, mae=float(macro[lead, i, 0]),
                             p95ae=float(macro[lead, i, 1]), groups_improved=int(wins[lead, i]),
                             accepted=bool(accepted[lead, i]))
            if adaptive:
                candidate.update(gain=gain, gate=gate)
            candidates.append(candidate)
        coefficients = (_fit_coefficients(all_examples, lead, scale[lead], *recipes[choices[chosen][0]]).tolist()
                        if chosen else None)
        entries.append(dict(candidates[chosen], scale=float(scale[lead]), coefficients=coefficients,
                            baseline_mae=float(macro[lead, 0, 0]), baseline_p95ae=float(macro[lead, 0, 1]),
                            candidates=candidates))
        if adaptive:
            entries[-1].update(original_learned=candidates[original_selected[lead]],
                               groups_improved_vs_original=int(incremental_wins[lead, chosen]))
    result = dict(schema="photo_zero_shot_pinn_hindcast_learned_v1", method=METHOD, leads=entries,
                  motion_threshold=threshold, external_labels_used=False, maximum_displacement_error_scales=MAX_SHIFT,
                  minimum_relative_mae_gain=MIN_MAE_GAIN, maximum_relative_p95ae_rise=MAX_P95_RISE,
                  maximum_group_relative_p95ae_rise=MAX_GROUP_P95_RISE,
                  maximum_regime_relative_mae_rise=MAX_REGIME_RISE[0], maximum_regime_relative_p95ae_rise=MAX_REGIME_RISE[1],
                  validation_groups=[[site for site, *_ in group] for group in groups],
                  selection="equal-site held-out development MAE with P95AE and motion-regime guards")
    if adaptive:
        result.update(schema="photo_zero_shot_pinn_hindcast_learned_v2", adaptive=True,
                      minimum_relative_mae_gain_vs_original=MIN_INCREMENTAL_MAE_GAIN)
    return result


def predict(fitted, base, matched_reference, histories, state):
    """Apply the frozen signed residual to displacement only."""
    entries = fitted["leads"]
    if all(entry["coefficients"] is None for entry in entries):
        return base
    scale = np.asarray([entry["scale"] for entry in entries])
    adaptive = any(entry.get("gate", "none") != "none" for entry in entries)
    design = _features(base, matched_reference, histories, state, scale, fitted["motion_threshold"],
                       with_evidence=adaptive)
    features, evidence = design if adaptive else (design, None)
    result = base.copy()
    for lead, entry in enumerate(entries):
        if entry["coefficients"] is not None:
            normalized = features[:, lead] @ entry["coefficients"]
            gated = _gated_amount(normalized, entry.get("gain", 1.), entry.get("gate", "none"),
                                  evidence[:, lead] if evidence is not None else None)
            result[:, lead, 0] += _offset(gated, scale[lead])
    return result
