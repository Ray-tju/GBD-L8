"""Validate separate gains for field-wide and cell-specific TCN-PINN corrections."""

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
GAINS = (
    (1., 1.),
    (.25, 1.), (.50, 1.), (.75, 1.), (1.25, 1.),
    (1., .50), (1., .75), (1., 1.25),
    (.50, .50), (.50, 1.25), (.75, .75), (.75, 1.25),
)


def _split_residual(base, anchor, issue_ns):
    """Compute one median for each complete acquisition, using predictions only."""
    issue = np.asarray(issue_ns)
    if issue.shape != (len(base),) or issue.dtype.kind not in "iu":
        raise ValueError("Expected one integer acquisition timestamp per forecast window")
    residual = base[..., 0] - anchor[..., 0]
    common = np.empty_like(residual)
    order = np.argsort(issue, kind="stable")
    cuts = np.flatnonzero(issue[order[1:]] != issue[order[:-1]]) + 1
    for cells in np.split(order, cuts):
        common[cells] = np.median(residual[cells], axis=0)
    return common, residual - common


def _site_errors(episode, policy):
    _, targets, anchor, neural = episode
    base = _base_prediction(policy, METHOD, anchor, *neural[METHOD], targets)
    common, local = _split_residual(base, anchor, targets["issue_ns"])
    scores = np.empty((len(HORIZONS), len(GAINS), 2))
    for lead in range(len(HORIZONS)):
        keep = targets["mask"][:, lead]
        y = targets["y"][keep, lead, 0]
        baseline_errors = np.abs(base[keep, lead, 0] - y)
        scores[lead, 0] = (baseline_errors.mean(), np.quantile(baseline_errors, .95))
        if lead == 0:
            scores[lead, 1:] = scores[lead, 0]
            continue
        a = anchor[keep, lead, 0]
        c, r = common[keep, lead], local[keep, lead]
        for index, (common_gain, cell_gain) in enumerate(GAINS[1:], start=1):
            errors = np.abs(a + common_gain * c + cell_gain * r - y)
            scores[lead, index] = (errors.mean(), np.quantile(errors, .95))
    return scores


def fit(episodes, policy):
    """Select gains from grouped held-out development forecasts only."""
    episodes = tuple(sorted(episodes, key=lambda episode: episode[0]))
    sites, methods = fixed._validate_episodes(episodes)
    if METHOD not in methods or len(sites) != 2 * GROUP_COUNT:
        raise ValueError("TCN-PINN and all eight development sites are required")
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
        common_gain, cell_gain = GAINS[chosen]
        leads.append(dict(horizon_minutes=minutes, common_gain=common_gain, cell_gain=cell_gain,
                          baseline_mae=float(mae), mae=float(results[chosen, 0]),
                          baseline_p95ae=float(p95), p95ae=float(results[chosen, 1]),
                          groups_improved=int(wins[chosen])))
    return dict(schema="photo_zero_shot_pinn_spatial_v1", leads=leads,
                validation_groups=[[episode[0] for episode in group] for group in groups],
                minimum_relative_mae_gain=MIN_MAE_GAIN, max_group_relative_p95ae_rise=MAX_GROUP_P95_RISE,
                selection="equal-site out-of-group development MAE with a P95AE guard")


def predict(fitted, base, anchor, issue_ns):
    """Apply the locked gains to displacement, with exact baseline fallback."""
    active = [(lead, rule) for lead, rule in enumerate(fitted["leads"][1:], start=1)
              if (rule["common_gain"], rule["cell_gain"]) != (1., 1.)]
    if not active:
        return base
    fixed._check_forecasts(anchor, (base,))
    common, local = _split_residual(base, anchor, issue_ns)
    result = base.copy()
    for lead, rule in active:
        result[:, lead, 0] = (anchor[:, lead, 0] + rule["common_gain"] * common[:, lead]
                              + rule["cell_gain"] * local[:, lead])
    return result
