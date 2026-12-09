"""Calibrate a bounded nonlinear displacement residual on development sites."""

import numpy as np

from photo_zero_shot_dev_residual import _displacement_scale
from photo_zero_shot_network_policy import _validate_episodes
from photo_zero_shot_pinn_hindcast import (
    BANK_WIDTH, MAX_GROUP_P95_RISE, MAX_P95_RISE, MAX_REGIME_RISE, MIN_REGIME_WINDOWS,
    _metrics, _validate_hindcasts,
)
from photo_zero_shot_pinn_hindcast_learned import _expert, _fit_coefficients
from photo_zero_shot_pinn_motion import ANCHOR, GROUP_COUNT, LEADS, METHOD, _motion_threshold, _validate_references


INTERVALS = np.diff(LEADS, prepend=0.)
BREAKPOINTS = (.30, .90, 2.50)
BASIC_WIDTH = 6 * len(BREAKPOINTS)
MOTION_WIDTH = BASIC_WIDTH + 7
PHASE_DECAY_MINUTES = 45.
MIN_MAE_GAIN = .0005
MAX_SHIFT = .45
RECIPES = (("baseline", None, None),) + tuple(
    (family, ridge, transition) for family in ("signed_splines", "motion_conditioned_splines", "turning_phase_splines")
    for ridge, transition in ((.012, .10), (.045, .15), (.12, .22), (.30, .35))
)


def _signed_segments(values):
    """Separate small, intermediate, and extreme signed departures."""
    absolute = np.abs(values)
    low, high, maximum = BREAKPOINTS
    segments = np.stack((np.minimum(absolute, low), np.clip(absolute - low, 0., high - low),
                         np.clip(absolute - high, 0., maximum - high)), axis=-1)
    return np.sign(values)[..., None] * segments


def _interval(values, issue):
    return np.diff(values, axis=1, prepend=issue[:, :1])


def _phase_basis(phase, forecast, issue, scale):
    recent_rate, earlier_rate, support = np.asarray(phase, dtype=np.float64).T
    # The rate difference uses two disjoint observed intervals. Propagate
    # the recent rate departure with a decaying contribution to travel.
    rate_change = recent_rate - earlier_rate
    transient = rate_change[:, None] * (-PHASE_DECAY_MINUTES * np.expm1(-LEADS / PHASE_DECAY_MINUTES))
    kinetic = issue + earlier_rate[:, None] * LEADS + transient
    opposite = (recent_rate * earlier_rate < 0.)[:, None]
    recent_path = issue + recent_rate[:, None] * LEADS
    normalized = np.stack((transient, kinetic - forecast, (recent_path - forecast) * opposite), axis=-1)
    spline = _signed_segments(normalized / scale[None, :, None])
    return spline.reshape((*forecast.shape, -1)) * np.clip(support, 0., 1.)[:, None, None]


def _design(base, reference, histories, state, scale, threshold):
    bank = histories["hindcast"]
    if bank.shape[-1] != 2 * BANK_WIDTH:
        raise ValueError("Nonlinear hindcast residual requires both causal banks")
    uniform, bias_u, skill_u, agreement_u, available_u = _expert(bank[..., :BANK_WIDTH])
    recent, bias_r, skill_r, agreement_r, available_r = _expert(bank[..., BANK_WIDTH:])
    observed = np.asarray(histories["persistence"][..., 0], dtype=np.float64)
    forecast = np.asarray(base[..., 0], dtype=np.float64)
    long = np.asarray(histories["robust_history"][..., 0], dtype=np.float64)
    short = np.asarray(histories["recent_history"][..., 0], dtype=np.float64)
    matched = np.asarray(reference[..., 0], dtype=np.float64)
    velocity = np.asarray(base[..., 1], dtype=np.float64)

    # Compare the displacement advance to the neighboring forecast velocities
    # across the same nominal interval, anchored to observed issue velocity.
    issue_velocity = np.asarray(histories["persistence"][:, 0, 1], dtype=np.float64)
    previous_velocity = np.column_stack((issue_velocity, velocity[:, :-1]))
    travel_from_velocity = .5 * (previous_velocity + velocity) * INTERVALS
    predicted_travel = _interval(forecast, observed)
    observed_trend = .5 * (short + long)
    high = np.maximum.reduce((short, long, uniform, recent, matched))
    low = np.minimum.reduce((short, long, uniform, recent, matched))
    outside_envelope = np.clip(forecast, low, high) - forecast
    paired_bias = .5 * (bias_u + bias_r)
    raw = np.stack((.5 * (uniform + recent) - forecast, paired_bias, recent - uniform,
                    travel_from_velocity - predicted_travel, outside_envelope,
                    _interval(observed_trend, observed) - predicted_travel), axis=-1) / scale[None, :, None]
    spline = _signed_segments(raw)
    basic = spline.reshape((*forecast.shape, BASIC_WIDTH))

    expert_agreement = .5 * (agreement_u + agreement_r) / np.sqrt(1. + np.square((recent - uniform) / scale))
    recent_skill = .5 * (skill_u + skill_r)
    motion_ratio = np.maximum(state[..., 1], 0.) / threshold
    motion = motion_ratio / (1. + motion_ratio)
    weak_trend = 1. / (1. + np.square(state[..., 2]))
    observed_confidence = np.clip(state[..., 0], 0., 1.)
    bias_consensus = np.where(bias_u * bias_r > 0., 1., .25)
    misaligned = np.sign(predicted_travel) * np.sign(_interval(observed_trend, observed)) < 0.
    extra = np.stack((spline[..., 0, 1] * expert_agreement * recent_skill,
                      spline[..., 0, 2] * (1. - motion) * weak_trend,
                      spline[..., 1, 1] * bias_consensus * expert_agreement,
                      spline[..., 2, 1] * motion * observed_confidence,
                      spline[..., 3, 1] * expert_agreement * observed_confidence,
                      spline[..., 4, 2] * (1. - motion) * weak_trend,
                      spline[..., 5, 1] * misaligned * (1. - expert_agreement)), axis=-1)
    phase = _phase_basis(histories["motion_phase"], forecast, observed, scale)
    return np.concatenate((basic, extra, phase), axis=-1) * np.minimum(available_u, available_r)[..., None]


def _examples(episodes, fold, policy, scale, threshold, replay):
    examples = []
    for _, targets, anchor, neural in episodes:
        histories = {ANCHOR: anchor, **targets["references"]}
        base, reference = replay(fold, policy, METHOD, histories, neural, targets)
        features = _design(base, reference, histories, targets["state"], scale, threshold)
        errors = np.asarray(targets["y"][..., 0], dtype=np.float64) - base[..., 0]
        active_motion = targets["state"][:, 0, 1] >= threshold
        examples.append((features, errors, targets["mask"], active_motion, None))
    return examples


def _coefficients(examples, lead, scale, family, ridge, transition):
    width = examples[0][0].shape[-1]
    if family == "baseline":
        return np.zeros(width)
    active = {"signed_splines": BASIC_WIDTH, "motion_conditioned_splines": MOTION_WIDTH,
              "turning_phase_splines": width}[family]
    selected = [(features[..., :active], *rest) for features, *rest in examples]
    fitted = _fit_coefficients(selected, lead, scale, family, ridge, transition)
    return np.pad(fitted, (0, width - active))


def _offset(normalized, scale):
    return MAX_SHIFT * scale * np.tanh(normalized / MAX_SHIFT)


def _site_scores(examples, lead, scale, coefficients):
    scores, regimes = [], []
    for features, errors, mask, motion, _ in examples:
        valid = mask[:, lead]
        deviations = errors[valid, lead, None] - _offset(features[valid, lead] @ coefficients.T, scale)
        scores.append(_metrics(deviations))
        errors_by_motion = [deviations[motion[valid] == active] for active in (False, True)]
        regimes.append(np.stack([_metrics(values) if len(values) >= MIN_REGIME_WINDOWS
                                 else np.full((len(RECIPES), 2), np.nan) for values in errors_by_motion]))
    return np.stack(scores), np.stack(regimes)


def fit(episodes, policy):
    """Select spline residuals on held-out development forecasts of the locked policy."""
    from photo_zero_shot_joint_base import fit_learned_replay, replay_learned

    episodes = tuple(sorted(episodes, key=lambda episode: episode[0]))
    sites, methods = _validate_episodes(episodes)
    if METHOD not in methods or len(sites) < 2 * GROUP_COUNT:
        raise ValueError("TCN-PINN and at least eight development sites are required")
    if (policy.get("pinn_hindcast", {}).get("schema") != "photo_zero_shot_pinn_hindcast_v2"
            or policy.get("pinn_hindcast_learned", {}).get("schema") != "photo_zero_shot_pinn_hindcast_learned_v1"):
        raise ValueError("Nonlinear residual requires the frozen adaptive hindcast and learned residual v1")
    _validate_references(episodes)
    _validate_hindcasts(episodes, recent=True)
    for site, targets, anchor, _ in episodes:
        phase = targets["references"].get("motion_phase")
        if (phase is None or phase.shape != (len(anchor), 3) or not np.isfinite(phase).all()
                or (phase[:, 2] < 0.).any() or (phase[:, 2] > 1.).any()):
            raise ValueError(f"Missing or invalid causal motion rates for {site}")
    groups = [episodes[index::GROUP_COUNT] for index in range(GROUP_COUNT)]
    metrics, grouped, regimes = [], [], []
    for index, held in enumerate(groups):
        training = [episode for j, group in enumerate(groups) if j != index for episode in group]
        fold = fit_learned_replay(training, policy)
        scale = _displacement_scale(fold, METHOD)
        threshold = _motion_threshold(training)
        train = _examples(training, fold, policy, scale, threshold, replay_learned)
        validation = _examples(held, fold, policy, scale, threshold, replay_learned)
        scores, groups_of_motion = [], []
        for lead in range(len(LEADS)):
            coefficients = np.stack([_coefficients(train, lead, scale[lead], *recipe) for recipe in RECIPES])
            lead_scores, lead_motion = _site_scores(validation, lead, scale[lead], coefficients)
            scores.append(lead_scores)
            groups_of_motion.append(lead_motion)
        scores = np.stack(scores, axis=1)
        metrics.append(scores)
        grouped.append(scores.mean(axis=0))
        regimes.append(np.stack(groups_of_motion, axis=1))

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
    selected = np.argmin(np.where(accepted, macro[..., 0], np.inf), axis=1)
    scale = _displacement_scale(policy, METHOD)
    threshold = _motion_threshold(episodes)
    all_examples = (_examples(episodes, policy, policy, scale, threshold, replay_learned) if selected.any() else None)
    entries = []
    for lead, chosen in enumerate(selected):
        candidates = [dict(rule=family, ridge=ridge, huber_transition=transition, mae=float(macro[lead, i, 0]),
                           p95ae=float(macro[lead, i, 1]), groups_improved=int(wins[lead, i]),
                           accepted=bool(accepted[lead, i])) for i, (family, ridge, transition) in enumerate(RECIPES)]
        coefficients = (_coefficients(all_examples, lead, scale[lead], *RECIPES[chosen]).tolist() if chosen else None)
        entries.append(dict(candidates[chosen], scale=float(scale[lead]), coefficients=coefficients,
                            baseline_mae=float(macro[lead, 0, 0]), baseline_p95ae=float(macro[lead, 0, 1]),
                            candidates=candidates))
    return dict(schema="photo_zero_shot_pinn_hindcast_nonlinear_v1", method=METHOD, leads=entries,
                breakpoints=list(BREAKPOINTS), phase_decay_minutes=PHASE_DECAY_MINUTES, motion_threshold=threshold,
                maximum_displacement_error_scales=MAX_SHIFT,
                external_labels_used=False, minimum_relative_mae_gain=MIN_MAE_GAIN,
                maximum_relative_p95ae_rise=MAX_P95_RISE, maximum_group_relative_p95ae_rise=MAX_GROUP_P95_RISE,
                maximum_regime_relative_mae_rise=MAX_REGIME_RISE[0], maximum_regime_relative_p95ae_rise=MAX_REGIME_RISE[1],
                validation_groups=[[site for site, *_ in group] for group in groups],
                selection="equal-site held-out development MAE with P95AE and motion-regime guards")


def predict(fitted, base, matched_reference, histories, state):
    """Apply validated nonlinear corrections while preserving velocity and coherence."""
    entries = fitted["leads"]
    if all(entry["coefficients"] is None for entry in entries):
        return base
    scale = np.asarray([entry["scale"] for entry in entries])
    features = _design(base, matched_reference, histories, state, scale, fitted["motion_threshold"])
    result = base.copy()
    for lead, entry in enumerate(entries):
        if entry["coefficients"] is not None:
            result[:, lead, 0] += _offset(features[:, lead] @ entry["coefficients"], scale[lead])
    return result
