"""Select a causal displacement reference for the frozen TCN-PINN correction."""

import numpy as np

from photo_zero_shot_dev_residual import _base_prediction, _displacement_scale, _fold_policy


METHOD = "TCN-PINN"
ANCHOR = "weighted_history"
REFERENCES = ("recent_history", "robust_history", "physics", "linear")
TRENDS = REFERENCES + ("robust_recent_mean", "trajectory_median")
GROUP_COUNT = 4
MIN_MAE_GAIN = .005
MAX_GROUP_P95_RISE = .03
CANDIDATES = ((ANCHOR, "fixed", 0.),) + tuple(
    (reference, gate, weight)
    for reference in TRENDS
    for gate, weights in (("fixed", (.25, .5, .75, 1.)), ("coherence", (.5, 1.)),
                          ("large_disagreement", (.5, 1.)))
    for weight in weights
)


def _lead_references(histories, lead):
    base = np.asarray(histories[ANCHOR][:, lead, 0], dtype=np.float64)
    alternatives = {name: np.asarray(histories[name][:, lead, 0], dtype=np.float64) for name in REFERENCES}
    alternatives["robust_recent_mean"] = .5 * (alternatives["robust_history"] + alternatives["recent_history"])
    alternatives["trajectory_median"] = np.median(np.stack([base, *(alternatives[name] for name in REFERENCES)]), axis=0)
    return base, alternatives


def _shift(base, alternatives, coherence, scale, reference, gate, weight):
    if weight == 0.:
        return np.zeros_like(base)
    difference = alternatives[reference] - base
    if gate == "coherence":
        weight = weight * (.25 + .75 * np.clip(coherence, 0., 1.))
    elif gate == "large_disagreement":
        # Keep the direction of the alternative forecast while tapering large moves.
        weight = weight / np.hypot(1., difference / scale)
    elif gate != "fixed":
        raise ValueError(f"Unknown causal reference gate: {gate}")
    return weight * difference


def _evaluate_group(held_out, policy):
    scales = _displacement_scale(policy, METHOD)
    sites = []
    for _, targets, anchor, neural in held_out:
        absolute, relative = neural[METHOD]
        old = _base_prediction(policy, METHOD, anchor, absolute, relative, targets)
        histories = {ANCHOR: anchor, **targets["references"]}
        state = targets.get("state")
        leads = []
        for lead in (1, 2):
            valid = targets["mask"][:, lead]
            base, alternatives = _lead_references(histories, lead)
            coherence = state[valid, lead, 0] if state is not None else np.ones(int(valid.sum()))
            base = base[valid]
            alternatives = {name: forecast[valid] for name, forecast in alternatives.items()}
            error = old[valid, lead, 0].astype(np.float64) - targets["y"][valid, lead, 0]
            deviations = np.abs(error[:, None] + np.column_stack([
                _shift(base, alternatives, coherence, scales[lead], *candidate) for candidate in CANDIDATES
            ]))
            leads.append(np.stack((deviations.mean(axis=0), np.quantile(deviations, .95, axis=0)), axis=-1))
        sites.append(np.stack(leads))
    return np.stack(sites)


def _record(candidate, scale, baseline, result, wins):
    reference, gate, weight = candidate
    return dict(reference=reference, gate=gate, weight=weight, scale=float(scale),
                baseline_mae=float(baseline[0]), mae=float(result[0]),
                baseline_p95ae=float(baseline[1]), p95ae=float(result[1]), groups_improved=int(wins))


def _short_lead_record(fold_policies, groups, scale):
    scores = []
    for held_out, policy in zip(groups, fold_policies, strict=True):
        for _, targets, anchor, neural in held_out:
            forecast = _base_prediction(policy, METHOD, anchor, *neural[METHOD], targets)
            mask = targets["mask"][:, 0]
            error = np.abs(forecast[mask, 0, 0].astype(np.float64) - targets["y"][mask, 0, 0])
            scores.append((error.mean(), np.quantile(error, .95)))
    average = np.mean(scores, axis=0)
    return _record(CANDIDATES[0], scale, average, average, 0)


def fit(episodes, policy):
    """Rank candidate reference shifts on held-out groups of development sites."""
    episodes = tuple(sorted(episodes, key=lambda episode: episode[0]))
    if len(episodes) < 2 * GROUP_COUNT or len({row[0] for row in episodes}) != len(episodes):
        raise ValueError("Reference calibration requires at least eight distinct development sites")
    groups = [episodes[index::GROUP_COUNT] for index in range(GROUP_COUNT)]
    fold_policies, scores = [], []
    for index, held_out in enumerate(groups):
        training = [episode for j, group in enumerate(groups) if j != index for episode in group]
        fitted_fold = _fold_policy(training, policy)
        fold_policies.append(fitted_fold)
        scores.append(_evaluate_group(held_out, fitted_fold))

    scales = _displacement_scale(policy, METHOD)
    grouped = np.stack([score.mean(axis=0) for score in scores])
    average = np.concatenate(scores).mean(axis=0)
    winning_groups = (grouped[..., 0] < grouped[:, :, :1, 0]).sum(axis=0)
    accepted = ((average[..., 0] < (1. - MIN_MAE_GAIN) * average[:, :1, 0])
                & (average[..., 1] <= average[:, :1, 1])
                & (2 * winning_groups >= GROUP_COUNT)
                & (grouped[..., 1] <= (1. + MAX_GROUP_P95_RISE) * grouped[:, :, :1, 1]).all(axis=0))
    accepted[:, 0] = True
    selected = np.argmin(np.where(accepted, average[..., 0], np.inf), axis=1)

    leads = [_short_lead_record(fold_policies, groups, scales[0])]
    dev_candidates = []
    for i, index in enumerate(selected):
        checked = [_record(candidate, scales[i + 1], average[i, 0], average[i, j], winning_groups[i, j])
                   | {"accepted": bool(accepted[i, j])} for j, candidate in enumerate(CANDIDATES)]
        dev_candidates.append(checked)
        leads.append(checked[index])
    return dict(schema="photo_zero_shot_pinn_reference_v1", leads=leads,
                fitted_from="grouped_development_validation", validation_groups=[[row[0] for row in group] for group in groups],
                minimum_relative_mae_gain=MIN_MAE_GAIN, max_group_relative_p95ae_rise=MAX_GROUP_P95_RISE,
                candidate_validation=dev_candidates)


def _apply(fitted, base, histories, state):
    result = base.copy()
    for lead, entry in enumerate(fitted["leads"]):
        if entry["weight"] == 0.:
            continue
        reference, alternatives = _lead_references(histories, lead)
        coherence = state[:, lead, 0] if state is not None else np.ones(len(reference))
        result[:, lead, 0] += _shift(reference, alternatives, coherence, entry["scale"],
                                     entry["reference"], entry["gate"], entry["weight"])
    return result


def predict(fitted, base, histories, state):
    """Move the physical reference while retaining the original TCN-PINN residual."""
    return _apply(fitted, base, histories, state)


def history_only(fitted, histories, state):
    """Apply the same reference shift without the TCN-PINN residual."""
    return _apply(fitted, np.asarray(histories[ANCHOR], dtype=np.float64), histories, state)
