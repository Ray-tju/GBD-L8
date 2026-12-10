"""Validate observation-dependent neural correction gains on development sites."""

import numpy as np

import photo_zero_shot_network_policy as fixed


GROUP_COUNT = 4
MIN_RELATIVE_MAE_GAIN = .005
MAX_RELATIVE_P95_INCREASE = .005
MAX_GROUP_RELATIVE_P95_INCREASE = .03
DISAGREEMENT_RULES = ("fixed", "disagreement_taper", "agreement_boost")
STATE_RULES = ("coherence", "motion_scale", "weak_trend")


def _check_state(state, shape):
    if state is None:
        return
    if state.shape != shape or not np.isfinite(state).all():
        raise ValueError("Expected aligned finite coherence, log motion scale, and scaled trend")


def _factor(rule, discrepancy, state):
    if rule == "fixed":
        return 1.
    if rule == "disagreement_taper":
        return .35 + .65 / (1. + np.square(discrepancy))
    if rule == "agreement_boost":
        return .50 + 1. / (1. + np.square(discrepancy))
    if state is None:
        raise ValueError(f"{rule} requires observation state")
    if rule == "coherence":
        return .50 + np.clip(state[..., 0, None], 0., 1.)
    if rule == "motion_scale":
        return .55 + .90 * np.tanh(np.maximum(state[..., 1, None], 0.))
    if rule == "weak_trend":
        return .50 + 1. / (1. + np.square(state[..., 2, None]))
    raise ValueError(f"Unknown correction rule {rule}")


def _network_disagreement(entry, anchor, absolute, relative):
    network = np.where(np.asarray(entry["source"]) == fixed.INPUT_MODES[0], absolute, relative)
    scale = np.asarray(entry["scale"])
    return (network - anchor) / scale, scale


def _predict_with_multiplier(anchor, discrepancy, scale, gain, multiplier):
    adjusted = np.clip(gain * multiplier, fixed.GAINS[0], fixed.GAINS[-1])
    forecast = anchor + adjusted * (scale * np.tanh(discrepancy))
    forecast[..., 2] = np.clip(forecast[..., 2], 0., 1.)
    return forecast


def _site_metrics(prediction, target, mask):
    scores = np.empty((3, 3, 2))
    for lead in range(3):
        valid = mask[:, lead]
        error = np.abs(prediction[valid, lead] - target[valid, lead])
        scores[lead, :, 0] = error.mean(axis=0)
        scores[lead, :, 1] = np.quantile(error, .95, axis=0)
    return scores


def _score_group(held_out, baseline, methods, rules):
    scores = np.empty((len(held_out), len(methods), len(rules), 3, 3, 2))
    for i, (_, targets, anchor, neural) in enumerate(held_out):
        state = targets.get("state")
        for m, method in enumerate(methods):
            entry = baseline["methods"][method]
            discrepancy, scale = _network_disagreement(entry, anchor, *neural[method])
            gain = np.asarray(entry["gain"])
            for j, rule in enumerate(rules):
                prediction = _predict_with_multiplier(anchor, discrepancy, scale, gain,
                                                      _factor(rule, np.abs(discrepancy), state))
                scores[i, m, j] = _site_metrics(prediction, targets["y"], targets["mask"])
    return scores


def _select_rules(by_group, equal_site, rules):
    reference = equal_site[0]
    group_reference = by_group[:, :1]
    win_count = (by_group[..., 0] < group_reference[..., 0]).sum(axis=0)
    valid = (
        (equal_site[..., 0] <= (1. - MIN_RELATIVE_MAE_GAIN) * reference[..., 0])
        & (equal_site[..., 0] < reference[..., 0])
        & (win_count > len(by_group) // 2)
        & (equal_site[..., 1] <= (1. + MAX_RELATIVE_P95_INCREASE) * reference[..., 1])
        & (by_group[..., 1] <= (1. + MAX_GROUP_RELATIVE_P95_INCREASE) * group_reference[..., 1]).all(axis=0)
    )
    valid[0] = True
    chosen = np.argmin(np.where(valid, equal_site[..., 0], np.inf), axis=0)
    lead, channel = np.indices((3, 3))
    return dict(rule=np.asarray(rules)[chosen].tolist(),
                validation_fixed_mae=reference[..., 0].tolist(),
                validation_fixed_p95ae=reference[..., 1].tolist(),
                validation_selected_mae=equal_site[chosen, lead, channel, 0].tolist(),
                validation_selected_p95ae=equal_site[chosen, lead, channel, 1].tolist(),
                validation_groups_improved=win_count[chosen, lead, channel].tolist())


def fit(episodes, fixed_policy):
    """Lock gain rules using out-of-group development forecasts only."""
    episodes = tuple(sorted(episodes, key=lambda episode: episode[0]))
    sites, methods = fixed._validate_episodes(episodes)
    if len(sites) < GROUP_COUNT:
        raise ValueError("At least four development validation sites are needed for the grouped guard")
    if set(sites) != set(fixed_policy["development_sites"]) or set(methods) != set(fixed_policy["methods"]):
        raise ValueError("The fixed policy must be fitted on these same development sites and methods")
    states = [targets.get("state") for _, targets, _, _ in episodes]
    if any(s is None for s in states) and not all(s is None for s in states):
        raise ValueError("Observation state must be supplied consistently on all development sites")
    for state, (_, _, anchor, _) in zip(states, episodes):
        _check_state(state, anchor.shape)
    rules = DISAGREEMENT_RULES if states[0] is None else DISAGREEMENT_RULES + STATE_RULES
    groups = [episodes[i::GROUP_COUNT] for i in range(GROUP_COUNT)]
    scores = []
    for i, group in enumerate(groups):
        training = [episode for j, other in enumerate(groups) if j != i for episode in other]
        scores.append(_score_group(group, fixed.fit(training), methods, rules))
    group_scores = np.stack([group.mean(axis=0) for group in scores])
    site_scores = np.concatenate(scores).mean(axis=0)
    selections = {method: _select_rules(group_scores[:, m], site_scores[m], rules)
                  for m, method in enumerate(methods)}
    return dict(schema="photo_zero_shot_state_policy_v1", fixed_policy=fixed_policy, methods=selections,
                selection="grouped development-only out-of-group forecast errors",
                candidate_rules=list(rules), minimum_relative_MAE_gain=MIN_RELATIVE_MAE_GAIN,
                maximum_relative_P95AE_increase=MAX_RELATIVE_P95_INCREASE,
                maximum_group_relative_P95AE_increase=MAX_GROUP_RELATIVE_P95_INCREASE,
                validation_groups=[[episode[0] for episode in group] for group in groups],
                test_labels_used_for_selection=False)


def predict(policy, method, anchor, absolute, relative, state=None):
    """Apply the fixed network correction with any validated gain adjustments."""
    fixed._check_forecasts(anchor, (absolute, relative))
    _check_state(state, anchor.shape)
    entry = policy["fixed_policy"]["methods"][method]
    discrepancy, scale = _network_disagreement(entry, anchor, absolute, relative)
    rules = np.asarray(policy["methods"][method]["rule"])
    multiplier = 1.
    for rule in np.unique(rules):
        if rule != "fixed":
            multiplier = np.where(rules == rule, _factor(rule, np.abs(discrepancy), state), multiplier)
    return _predict_with_multiplier(anchor, discrepancy, scale, np.asarray(entry["gain"]), multiplier)
