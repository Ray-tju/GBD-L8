"""Validate signed TCN-PINN velocity integration for long-lead displacement."""

import numpy as np

import photo_zero_shot_network_policy as fixed
from photo_zero_shot_dev_residual import (
    GROUP_COUNT,
    MAX_GROUP_P95_RISE,
    MIN_MAE_GAIN,
    _base_prediction,
    _fold_policy,
)


METHOD = "TCN-PINN"
HORIZONS = (20, 60, 120)
HALF_INTERVALS = .5 * np.diff(HORIZONS, prepend=0.)
RECENT_WEIGHTS = (0., .5, 1.)
CANDIDATES = ((0., 0.),) + tuple((mix, recent) for mix in (.25, .5, .75) for recent in RECENT_WEIGHTS)


def _trajectory(velocity, anchor, recent, recent_weight):
    # The history curves are affine in the nominal lead and anchored at issue.
    weighted_slope = (anchor[:, 1, 0] - anchor[:, 0, 0]) / (HORIZONS[1] - HORIZONS[0])
    recent_slope = (recent[:, 1, 0] - recent[:, 0, 0]) / (HORIZONS[1] - HORIZONS[0])
    issue_displacement = anchor[:, 0, 0] - HORIZONS[0] * weighted_slope
    issue_velocity = (1. - recent_weight) * weighted_slope + recent_weight * recent_slope
    knots = np.column_stack((issue_velocity, velocity))
    increments = (knots[:, :-1] + knots[:, 1:]) * HALF_INTERVALS
    return issue_displacement[:, None] + np.cumsum(increments, axis=1)


def _site_errors(episode, policy):
    _, targets, anchor, neural = episode
    base = _base_prediction(policy, METHOD, anchor, *neural[METHOD], targets)
    recent = targets["references"]["recent_history"]
    trajectories = {weight: _trajectory(base[..., 1], anchor, recent, weight) for weight in RECENT_WEIGHTS}
    scores = np.empty((len(HORIZONS), len(CANDIDATES), 2))
    for lead in range(len(HORIZONS)):
        keep = targets["mask"][:, lead]
        y = targets["y"][keep, lead, 0]
        baseline = base[keep, lead, 0]
        baseline_errors = np.abs(baseline - y)
        scores[lead, 0] = (baseline_errors.mean(), np.quantile(baseline_errors, .95))
        if lead == 0:
            scores[lead, 1:] = scores[lead, 0]
            continue
        for index, (mix, recent_weight) in enumerate(CANDIDATES[1:], start=1):
            candidate = (1. - mix) * baseline + mix * trajectories[recent_weight][keep, lead]
            errors = np.abs(candidate - y)
            scores[lead, index] = (errors.mean(), np.quantile(errors, .95))
    return scores


def fit(episodes, policy):
    """Select a trajectory blend using only grouped held-out development scores."""
    episodes = tuple(sorted(episodes, key=lambda episode: episode[0]))
    sites, methods = fixed._validate_episodes(episodes)
    if METHOD not in methods or len(sites) != 2 * GROUP_COUNT:
        raise ValueError("TCN-PINN and all eight development sites are required")
    for _, targets, anchor, _ in episodes:
        fixed._check_forecasts(anchor, (targets["references"]["recent_history"],))
    groups = [episodes[index::GROUP_COUNT] for index in range(GROUP_COUNT)]
    validation = []
    for index, held_out in enumerate(groups):
        training = [episode for j, group in enumerate(groups) if j != index for episode in group]
        baseline = _fold_policy(training, policy)
        validation.append(np.stack([_site_errors(episode, baseline) for episode in held_out]))

    group_scores = np.stack([held_out.mean(axis=0) for held_out in validation])
    equal_site = np.concatenate(validation).mean(axis=0)
    leads = []
    for lead, minutes in enumerate(HORIZONS):
        results = equal_site[lead]
        grouped = group_scores[:, lead]
        mae, p95 = results[0]
        wins = (grouped[..., 0] < grouped[:, :1, 0]).sum(axis=0)
        allowed = ((results[:, 0] < (1. - MIN_MAE_GAIN) * mae)
                   & (results[:, 1] <= p95) & (2 * wins >= GROUP_COUNT)
                   & (grouped[..., 1] <= (1. + MAX_GROUP_P95_RISE) * grouped[:, :1, 1]).all(axis=0))
        allowed[0] = True
        chosen = min(np.flatnonzero(allowed), key=lambda index: (results[index, 0], results[index, 1]))
        mix, recent_weight = CANDIDATES[chosen]
        leads.append(dict(horizon_minutes=minutes, mix=mix, recent_weight=recent_weight,
                          baseline_mae=float(mae), mae=float(results[chosen, 0]),
                          baseline_p95ae=float(p95), p95ae=float(results[chosen, 1]),
                          groups_improved=int(wins[chosen])))
    return dict(schema="photo_zero_shot_pinn_trajectory_v1", leads=leads,
                validation_groups=[[episode[0] for episode in group] for group in groups],
                minimum_relative_mae_gain=MIN_MAE_GAIN, max_group_relative_p95ae_rise=MAX_GROUP_P95_RISE,
                selection="equal-site out-of-group development MAE with a P95AE guard")


def predict(fitted, base, histories, state):
    """Apply only the selected long-lead displacement blends."""
    active = [(i, rule) for i, rule in enumerate(fitted["leads"][1:], start=1) if rule["mix"]]
    if not active:
        return base
    anchor, recent = histories["weighted_history"], histories["recent_history"]
    fixed._check_forecasts(anchor, (base, recent))
    trajectories = {weight: _trajectory(base[..., 1], anchor, recent, weight)
                    for weight in {rule["recent_weight"] for _, rule in active}}
    result = base.copy()
    for i, rule in active:
        mix = rule["mix"]
        result[:, i, 0] = (1. - mix) * base[:, i, 0] + mix * trajectories[rule["recent_weight"]][:, i]
    return result


def history_only(fitted, histories, state):
    """Apply the same trajectory rule with only the observed-history forecasts."""
    return predict(fitted, histories["weighted_history"], histories, state)
