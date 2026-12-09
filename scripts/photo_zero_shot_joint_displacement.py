"""Fit development-only displacement corrections from cross-channel disagreement."""

import numpy as np

from photo_zero_shot_dev_residual import _displacement_scale
from photo_zero_shot_network_policy import _validate_episodes


ANCHOR = "weighted_history"
LEADS = np.asarray((20., 60., 120.))
INTERVALS = np.diff(LEADS, prepend=0.)
GROUP_COUNT = 4
MAX_ADJUSTMENT = 1.
MIN_MAE_GAIN = .005
MAX_GROUP_P95_RISE = .03
PHYSICAL_FEATURES = 5
RIDGES = (.035, .15, .60)
CANDIDATES = (("baseline", None), ("quiet_pullback", .35), ("quiet_pullback", .65)) + tuple(
    (features, ridge) for features in ("physics", "state_interactions") for ridge in RIDGES
)


def _increment(displacement):
    return np.diff(displacement, axis=1, prepend=0.)


def _cross_channel_error(forecast, reference):
    velocity = forecast[..., 1] - reference[..., 1]
    edges = np.column_stack((np.zeros(len(velocity)), velocity))
    travel = .5 * (edges[:, :-1] + edges[:, 1:]) * INTERVALS
    return travel - _increment(forecast[..., 0] - reference[..., 0])


def _features(base, reference, absolute, relative, histories, state, scale):
    forecast, matched, raw_absolute, raw_relative = (
        np.asarray(array, dtype=np.float64) for array in (base, reference, absolute, relative)
    )
    # Use interval travel estimates as predictors, with a learned sign and magnitude.
    # The present-time edges are zero because these are corrections to the same issue-time forecast.
    difference = _cross_channel_error(forecast, matched)
    raw_difference = .5 * (_cross_channel_error(raw_absolute, matched) + _cross_channel_error(raw_relative, matched))
    absolute_interval = _increment(raw_absolute[..., 0] - forecast[..., 0])
    relative_interval = _increment(raw_relative[..., 0] - forecast[..., 0])
    delta_velocity = (.5 * (raw_absolute[..., 1] + raw_relative[..., 1]) - forecast[..., 1]) * INTERVALS
    physical = np.tanh(np.stack((difference, raw_difference, absolute_interval, relative_interval, delta_velocity),
                                axis=-1) / scale[None, :, None])

    recent = np.asarray(histories["recent_history"][..., 0], dtype=np.float64)
    robust = np.asarray(histories["robust_history"][..., 0], dtype=np.float64)
    signed_drift = np.tanh((recent - robust) / scale)
    instability = np.abs(signed_drift)
    coherence = 2. * np.clip(state[..., 0], 0., 1.) - 1.
    motion = np.tanh(state[..., 1] - np.log(2.))
    trend = np.tanh(state[..., 2])
    issue_displacement = histories["persistence"][..., 0]
    issue_offset = (forecast[..., 0] - issue_displacement) / scale
    issue_shift = np.tanh(issue_offset)
    quiet_motion = .5 * (1. - motion)
    motion_strength = np.maximum(state[..., 1], 0.) / np.log(2.)
    quiet_gate = 1. / ((1. + motion_strength**4) * (1. + np.square(state[..., 2])))
    interactions = np.stack((physical[..., 0] * instability, physical[..., 1] * coherence,
                             physical[..., 2] * signed_drift, physical[..., 3] * coherence,
                             physical[..., 4] * motion, physical[..., 0] * trend,
                             issue_shift * quiet_motion, issue_shift * instability,
                             -issue_offset * quiet_gate), axis=-1)
    return np.concatenate((physical, interactions), axis=-1)


def _examples(episodes, fold_policy, final_policy, method, scale, replay):
    examples = []
    for _, targets, anchor, neural in episodes:
        histories = {ANCHOR: anchor, **targets["references"]}
        base, reference = replay(fold_policy, final_policy, method, histories, neural, targets)
        design = _features(base, reference, *neural[method], histories, targets["state"], scale)
        error = targets["y"][..., 0] - base[..., 0]
        examples.append((design, np.asarray(error, dtype=np.float64), targets["mask"]))
    return examples


def _fit_coefficients(examples, lead, scale, family, strength):
    width = examples[0][0].shape[-1]
    if family == "quiet_pullback":
        coefficients = np.zeros(width)
        coefficients[-1] = strength
        return coefficients
    n_features = PHYSICAL_FEATURES if family == "physics" else width - 1
    design = np.concatenate([features[valid[:, lead], lead, :n_features] for features, _, valid in examples])
    residual = np.concatenate([error[valid[:, lead], lead] for _, error, valid in examples]) / scale
    count = np.asarray([valid[:, lead].sum() for _, _, valid in examples])
    cell_weight = np.repeat(1. / (len(count) * count), count)
    penalty = np.eye(n_features) * strength
    coefficients = np.zeros(n_features)
    for _ in range(8):
        remaining = residual - design @ coefficients
        weight = cell_weight * np.minimum(1., .5 / np.maximum(np.abs(remaining), 1.e-12))
        weighted = design * weight[:, None]
        coefficients = np.linalg.solve(design.T @ weighted + penalty, weighted.T @ residual)
    return np.pad(coefficients, (0, width - n_features))


def _bounded_offset(normalized, scale):
    return MAX_ADJUSTMENT * scale * np.tanh(normalized / MAX_ADJUSTMENT)


def _score_lead(examples, lead, scale, coefficients):
    scores = []
    for features, error, mask in examples:
        valid = mask[:, lead]
        offsets = _bounded_offset(features[valid, lead] @ coefficients.T, scale)
        deviations = np.abs(error[valid, lead, None] - offsets)
        scores.append(np.stack((deviations.mean(axis=0), np.quantile(deviations, .95, axis=0)), axis=-1))
    return np.stack(scores)


def _check_states(episodes):
    for site, targets, anchor, _ in episodes:
        state = targets.get("state")
        if state is None or state.shape != anchor.shape or not np.isfinite(state).all():
            raise ValueError(f"Joint displacement needs aligned causal observation state for {site}")
        for name in ("recent_history", "robust_history", "persistence"):
            reference = targets.get("references", {}).get(name)
            if reference is None or reference.shape != anchor.shape or not np.isfinite(reference[..., 0]).all():
                raise ValueError(f"Joint displacement needs aligned {name} displacement for {site}")


def fit(episodes, policy):
    """Calibrate method- and lead-specific heads on held-out development groups."""
    from photo_zero_shot_joint_base import fit_replay, replay

    episodes = tuple(sorted(episodes, key=lambda episode: episode[0]))
    sites, methods = _validate_episodes(episodes)
    if len(sites) < 2 * GROUP_COUNT:
        raise ValueError("Joint displacement calibration needs at least eight development sites")
    _check_states(episodes)
    groups = [episodes[i::GROUP_COUNT] for i in range(GROUP_COUNT)]
    group_scores = {method: [] for method in methods}
    for i, held_out in enumerate(groups):
        training = [episode for j, other in enumerate(groups) if j != i for episode in other]
        fold_policy = fit_replay(training, policy)
        for method in methods:
            scale = _displacement_scale(fold_policy, method)
            train = _examples(training, fold_policy, policy, method, scale, replay)
            held = _examples(held_out, fold_policy, policy, method, scale, replay)
            scores = []
            for lead in range(3):
                coefficients = np.stack([np.zeros(train[0][0].shape[-1]), *(
                    _fit_coefficients(train, lead, scale[lead], name, ridge) for name, ridge in CANDIDATES[1:]
                )])
                scores.append(_score_lead(held, lead, scale[lead], coefficients))
            group_scores[method].append(np.stack(scores, axis=1))

    selections = {}
    for method in methods:
        scale = _displacement_scale(policy, method)
        average = np.concatenate(group_scores[method]).mean(axis=0)
        grouped = np.stack([scores.mean(axis=0) for scores in group_scores[method]])
        wins = (grouped[..., 0] < grouped[:, :, :1, 0]).sum(axis=0)
        accepted = ((average[..., 0] < (1. - MIN_MAE_GAIN) * average[:, :1, 0])
                    & (average[..., 1] <= average[:, :1, 1]) & (2 * wins >= GROUP_COUNT)
                    & (grouped[..., 1] <= (1. + MAX_GROUP_P95_RISE) * grouped[:, :, :1, 1]).all(axis=0))
        accepted[:, 0] = True
        selected = np.argmin(np.where(accepted, average[..., 0], np.inf), axis=1)
        whole = _examples(episodes, policy, policy, method, scale, replay) if selected.any() else None
        leads = []
        for lead, index in enumerate(selected):
            family, strength = CANDIDATES[index]
            coefficients = None
            if strength is not None:
                coefficients = _fit_coefficients(whole, lead, scale[lead], family, strength).tolist()
            validation = [dict(rule=name, ridge=value if name != "quiet_pullback" else None,
                               weight=value if name == "quiet_pullback" else None, mae=float(average[lead, i, 0]),
                               p95ae=float(average[lead, i, 1]), groups_improved=int(wins[lead, i]),
                               accepted=bool(accepted[lead, i])) for i, (name, value) in enumerate(CANDIDATES)]
            leads.append(dict(scale=float(scale[lead]), coefficients=coefficients, **validation[index],
                              baseline_mae=float(average[lead, 0, 0]), baseline_p95ae=float(average[lead, 0, 1]),
                              candidates=validation))
        selections[method] = leads
    return dict(schema="photo_zero_shot_joint_displacement_v1", methods=selections, external_labels_used=False,
                validation_groups=[[site for site, *_ in group] for group in groups],
                selection="equal-site held-out development MAE with P95AE guard",
                minimum_relative_mae_gain=MIN_MAE_GAIN, max_group_relative_p95ae_rise=MAX_GROUP_P95_RISE,
                maximum_displacement_error_scales=MAX_ADJUSTMENT)


def predict(fitted, method, base, matched_reference, absolute, relative, histories, state):
    """Adjust accepted displacement leads and leave all other channels unchanged."""
    entries = fitted["methods"][method]
    if all(entry["coefficients"] is None for entry in entries):
        return base
    scale = np.asarray([entry["scale"] for entry in entries])
    design = _features(base, matched_reference, absolute, relative, histories, state, scale)
    result = base.copy()
    for lead, entry in enumerate(entries):
        if entry["coefficients"] is not None:
            adjustment = _bounded_offset(design[:, lead] @ entry["coefficients"], scale[lead])
            result[:, lead, 0] += adjustment
    return result
