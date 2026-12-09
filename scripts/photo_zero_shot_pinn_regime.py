"""Calibrate TCN-PINN displacement with causal signed slope kinetics."""

import numpy as np

from photo_zero_shot_dev_residual import _displacement_scale
from photo_zero_shot_network_policy import _validate_episodes
from photo_zero_shot_pinn_motion import ANCHOR, LEADS, METHOD, _validate_references


GROUP_COUNT = 4
MIN_MAE_GAIN = .002
MAX_P95_RISE = .002
MAX_GROUP_P95_RISE = .03
MAX_REGIME_RISE = (.02, .03)
MIN_REGIME_WINDOWS = 20
MAX_SHIFT = .85
DECAY_MINUTES = (30., 60.)
STRENGTHS = (.35, .70)
FIXED_RULES = ("damped_reference", "disagreement_blend", "opposing_innovation", "late_innovation_decay")
RIDGES = (.012, .06, .24)
CANDIDATES = (("baseline", None, None),) + tuple(
    (rule, decay, gain) for rule in FIXED_RULES for decay in DECAY_MINUTES for gain in STRENGTHS
) + tuple(("learned_kinetics", 45., ridge) for ridge in RIDGES)


def _signed_rates(histories):
    recent = np.asarray(histories["recent_history"][..., 0], dtype=np.float64)
    robust = np.asarray(histories["robust_history"][..., 0], dtype=np.float64)
    short = (recent[:, 2] - recent[:, 0]) / (LEADS[2] - LEADS[0])
    long = (robust[:, 2] - robust[:, 0]) / (LEADS[2] - LEADS[0])
    same_direction = short * long > 0.
    common = np.where(same_direction, np.copysign(np.minimum(np.abs(short), np.abs(long)), short), 0.)
    return short[:, None], long[:, None], common[:, None]


def _design(base, reference, histories, state, scale):
    forecast = np.asarray(base[..., 0], dtype=np.float64)
    matched = np.asarray(reference[..., 0], dtype=np.float64)
    issue = np.asarray(histories["persistence"][..., 0], dtype=np.float64)
    short, long, common = _signed_rates(histories)
    disagreement = np.abs(short - long) * LEADS / scale
    steady_motion = np.abs(common) * LEADS / scale
    uncertainty = (1. + steady_motion) ** -1 * disagreement / (1. + disagreement)
    low_coherence = 1. - np.clip(state[..., 0], 0., 1.)
    quiet = 1. / (1. + state[..., 1] ** 2 + state[..., 2] ** 2)
    innovation = forecast - matched
    supported = steady_motion >= disagreement
    proposals = {}
    learned = None
    for decay in (*DECAY_MINUTES, 45.):
        # The common signed rate persists. Only the recent deviation from it decays.
        transient = (short - common) * (-decay * np.expm1(-LEADS / decay))
        travel = common * LEADS + transient
        kinetic = issue + travel
        reference_shift = kinetic - matched
        opposite = innovation * travel < 0.
        overshoot = np.where(opposite, innovation, 0.)
        unsupported = np.maximum(uncertainty, low_coherence * quiet * .5)
        # Propagate the preceding trained-model correction with time decay when
        # the current correction is poorly supported by observed signed rates.
        early_rate = np.column_stack((innovation[:, 0] / LEADS[0],
                                      innovation[:, 0] / LEADS[0],
                                      (innovation[:, 1] - innovation[:, 0]) / (LEADS[1] - LEADS[0])))
        spacing = np.diff(LEADS, prepend=0.)
        previous = np.column_stack((np.zeros(len(innovation)), innovation[:, :2]))
        continued = previous + early_rate * (-decay * np.expm1(-spacing / decay))
        continued[:, 0] = innovation[:, 0]
        innovation_shift = unsupported * (continued - innovation)

        if decay == 45.:
            # No intercept. Every signed feature must vanish when both the
            # kinetic reference and the trained-model correction agree.
            learned = np.tanh(np.stack((reference_shift, reference_shift * quiet,
                                        reference_shift * (1. - uncertainty) * (1. - low_coherence),
                                        (kinetic - forecast) * unsupported, -overshoot * unsupported,
                                        innovation_shift, (kinetic - forecast) * quiet * low_coherence), axis=-1)
                              / scale[None, :, None])
        else:
            proposals[("damped_reference", decay)] = reference_shift
            proposals[("disagreement_blend", decay)] = unsupported * (kinetic - forecast)
            proposals[("opposing_innovation", decay)] = reference_shift - unsupported * overshoot
            proposals[("late_innovation_decay", decay)] = innovation_shift
    return proposals, learned, supported


def _offset(amount, scale):
    limit = MAX_SHIFT * scale
    return limit * np.tanh(amount / limit)


def _examples(episodes, fold, full, scale, replay):
    examples = []
    for _, targets, anchor, neural in episodes:
        histories = {ANCHOR: anchor, **targets["references"]}
        base, reference = replay(fold, full, METHOD, histories, neural, targets)
        proposals, learned, supported = _design(base, reference, histories, targets["state"], scale)
        error = np.asarray(targets["y"][..., 0], dtype=np.float64) - base[..., 0]
        examples.append((proposals, learned, supported, error, targets["mask"]))
    return examples


def _fit_coefficients(examples, lead, scale, ridge):
    design = np.concatenate([features[valid[:, lead], lead] for _, features, _, _, valid in examples])
    residual = np.concatenate([error[valid[:, lead], lead] for _, _, _, error, valid in examples]) / scale
    counts = np.asarray([valid[:, lead].sum() for _, _, _, _, valid in examples])
    cell_weight = np.repeat(1. / (len(counts) * counts), counts)
    coefficients = np.zeros(design.shape[-1])
    penalty = np.eye(len(coefficients)) * ridge
    for _ in range(7):
        remaining = residual - design @ coefficients
        robust_weight = cell_weight * np.minimum(1., .5 / np.maximum(np.abs(remaining), 1.e-12))
        weighted = design * robust_weight[:, None]
        coefficients = np.linalg.solve(design.T @ weighted + penalty, weighted.T @ residual)
    return coefficients


def _metrics(values):
    values = np.abs(values)
    return np.stack((values.mean(axis=0), np.quantile(values, .95, axis=0)), axis=-1)


def _score_lead(examples, lead, scale, fitted):
    scores, strata = [], []
    for proposals, features, supported, errors, mask in examples:
        valid = mask[:, lead]
        error = errors[valid, lead]
        design = features[valid, lead]
        amounts = [np.zeros_like(error)]
        for rule, decay, value in CANDIDATES[1:]:
            if rule == "learned_kinetics":
                amounts.append(scale * (design @ fitted[value]))
            else:
                amounts.append(value * proposals[(rule, decay)][valid, lead])
        deviations = error[:, None] - _offset(np.column_stack(amounts), scale)
        scores.append(_metrics(deviations))
        cells = supported[valid, lead]
        strata.append(np.stack([_metrics(deviations[cells == regime]) if (cells == regime).sum() >= MIN_REGIME_WINDOWS
                                else np.full((len(CANDIDATES), 2), np.nan) for regime in (False, True)]))
    return np.stack(scores), np.stack(strata)


def fit(episodes, policy):
    """Lock each lead's causal rule using held-out development site groups."""
    from photo_zero_shot_joint_base import fit_motion_replay, replay_motion

    episodes = tuple(sorted(episodes, key=lambda episode: episode[0]))
    sites, methods = _validate_episodes(episodes)
    if METHOD not in methods or len(sites) < 2 * GROUP_COUNT:
        raise ValueError("TCN-PINN and at least eight development sites are required")
    _validate_references(episodes)
    groups = [episodes[index::GROUP_COUNT] for index in range(GROUP_COUNT)]
    site_scores, group_scores, regime_scores = [], [], []
    for index, group in enumerate(groups):
        training = [episode for j, other in enumerate(groups) if j != index for episode in other]
        fold = fit_motion_replay(training, policy)
        scale = _displacement_scale(fold, METHOD)
        train = _examples(training, fold, policy, scale, replay_motion)
        held = _examples(group, fold, policy, scale, replay_motion)
        fold_scores, fold_regimes = [], []
        for lead in range(3):
            coefficients = {ridge: _fit_coefficients(train, lead, scale[lead], ridge) for ridge in RIDGES}
            scores, regimes = _score_lead(held, lead, scale[lead], coefficients)
            fold_scores.append(scores)
            fold_regimes.append(regimes)
        fold_scores = np.stack(fold_scores, axis=1)
        group_scores.append(fold_scores.mean(axis=0))
        site_scores.append(fold_scores)
        regime_scores.append(np.stack(fold_regimes, axis=1))

    macro = np.concatenate(site_scores).mean(axis=0)
    grouped = np.stack(group_scores)
    wins = (grouped[..., 0] < grouped[:, :, :1, 0]).sum(axis=0)
    regime = np.concatenate(regime_scores)
    counts = np.isfinite(regime).sum(axis=0)
    regime_macro = np.divide(np.nansum(regime, axis=0), counts, out=np.full_like(regime[0], np.nan), where=counts > 0)
    regime_guard = ((regime_macro <= regime_macro[:, :, :1] * (1. + np.asarray(MAX_REGIME_RISE)))
                    | (counts < 2)).all(axis=(1, 3))
    accepted = ((macro[..., 0] < (1. - MIN_MAE_GAIN) * macro[:, :1, 0])
                & (macro[..., 1] <= (1. + MAX_P95_RISE) * macro[:, :1, 1])
                & (grouped[..., 1] <= (1. + MAX_GROUP_P95_RISE) * grouped[:, :, :1, 1]).all(axis=0)
                & (2 * wins >= GROUP_COUNT) & regime_guard)
    accepted[:, 0] = True
    chosen = np.argmin(np.where(accepted, macro[..., 0], np.inf), axis=1)

    scale = _displacement_scale(policy, METHOD)
    all_examples = (_examples(episodes, policy, policy, scale, replay_motion)
                    if any(CANDIDATES[index][0] == "learned_kinetics" for index in chosen) else None)
    leads = []
    for lead, selected in enumerate(chosen):
        candidates = []
        for index, (rule, decay, value) in enumerate(CANDIDATES):
            metrics_by_regime = {}
            for motion, name in enumerate(("disagreeing", "supported")):
                if counts[lead, motion, index, 0]:
                    mae, p95 = regime_macro[lead, motion, index]
                    metrics_by_regime[name] = dict(sites=int(counts[lead, motion, index, 0]),
                                                   mae=float(mae), p95ae=float(p95))
            candidates.append(dict(rule=rule, decay_minutes=decay, ridge=value if rule == "learned_kinetics" else None,
                                   strength=value if rule != "learned_kinetics" else None,
                                   mae=float(macro[lead, index, 0]), p95ae=float(macro[lead, index, 1]),
                                   groups_improved=int(wins[lead, index]), accepted=bool(accepted[lead, index]),
                                   motion_groups=metrics_by_regime))
        entry = candidates[selected]
        coefficients = (_fit_coefficients(all_examples, lead, scale[lead], entry["ridge"]).tolist()
                        if entry["ridge"] is not None else None)
        leads.append(dict(entry, coefficients=coefficients, scale=float(scale[lead]),
                          baseline_mae=float(macro[lead, 0, 0]), baseline_p95ae=float(macro[lead, 0, 1]),
                          candidates=candidates))
    return dict(schema="photo_zero_shot_pinn_regime_v1", method=METHOD, leads=leads, external_labels_used=False,
                validation_groups=[[site for site, *_ in group] for group in groups],
                selection="equal-site development MAE with development P95 and signed-regime guards",
                minimum_relative_mae_gain=MIN_MAE_GAIN, maximum_relative_p95ae_rise=MAX_P95_RISE,
                maximum_group_relative_p95ae_rise=MAX_GROUP_P95_RISE,
                maximum_regime_relative_mae_rise=MAX_REGIME_RISE[0],
                maximum_regime_relative_p95ae_rise=MAX_REGIME_RISE[1], maximum_displacement_error_scales=MAX_SHIFT)


def predict(fitted, base, matched_reference, histories, state):
    """Update accepted displacement leads while preserving velocity and coherence."""
    entries = fitted["leads"]
    if all(entry["rule"] == "baseline" for entry in entries):
        return base
    scale = np.asarray([entry["scale"] for entry in entries])
    proposals, features, _ = _design(base, matched_reference, histories, state, scale)
    result = base.copy()
    for lead, entry in enumerate(entries):
        rule = entry["rule"]
        if rule == "baseline":
            continue
        if rule == "learned_kinetics":
            amount = scale[lead] * (features[:, lead] @ entry["coefficients"])
        else:
            amount = entry["strength"] * proposals[(rule, entry["decay_minutes"])][:, lead]
        result[:, lead, 0] += _offset(amount, scale[lead])
    return result
