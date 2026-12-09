"""Validate bounded network coherence innovations against causal history."""

import numpy as np

from photo_zero_shot_joint_base import fit_replay, replay
from photo_zero_shot_network_policy import _check_forecasts, _validate_episodes
from photo_zero_shot_reliability import ANCHOR, GROUP_COUNT, LEADS, MAX_GROUP_P95_RISE, MIN_MAE_GAIN


BASELINE = ("fixed", 0.)
CANDIDATES = (BASELINE,) + tuple(
    (source, weight)
    for source in ("recent_reference", "robust_reference", "level_reference", "adaptive_reference",
                   "absolute_innovation", "relative_innovation", "agreed_innovation")
    for weight in (.25, .50, .75)
)


def _coherence_scale(policy, method):
    entry = policy.get("fixed_policy", policy)["methods"][method]
    scale = np.asarray(entry["scale"], dtype=np.float64)[:, 2]
    if scale.shape != LEADS.shape or not np.all(np.isfinite(scale) & (scale > 0.)):
        raise ValueError("A positive coherence scale is required at each lead")
    return scale


def _proposals(base, absolute, relative, histories, state, scale):
    current = np.asarray(base[..., 2], dtype=np.float64)
    weighted = np.asarray(histories[ANCHOR][..., 2], dtype=np.float64)
    recent = np.asarray(histories["recent_history"][..., 2], dtype=np.float64)
    robust = np.asarray(histories["robust_history"][..., 2], dtype=np.float64)
    if state is not None:
        last = np.asarray(state[..., 0], dtype=np.float64)
    else:
        last = np.asarray(histories.get("persistence", histories[ANCHOR])[..., 2], dtype=np.float64)

    # Quiet histories favor a longer robust level. A sustained difference
    # between recent and robust history favors the more responsive level.
    responsiveness = -np.expm1(-np.abs(recent - robust) / scale)
    adaptive = robust + responsiveness * (recent - robust)
    history = np.stack((weighted, recent, robust, last))
    lower = np.maximum(0., history.min(axis=0) - .5 * scale)
    upper = np.minimum(1., history.max(axis=0) + .5 * scale)
    native = np.clip(absolute[..., 2], lower, upper)
    centered = np.clip(relative[..., 2], lower, upper)
    agreement = 1. / (1. + np.abs(absolute[..., 2] - relative[..., 2]) / scale)

    return dict(recent_reference=current + (recent - weighted),
                robust_reference=current + (robust - weighted),
                level_reference=current + (last - weighted),
                adaptive_reference=current + (adaptive - weighted),
                absolute_innovation=native, relative_innovation=centered,
                agreed_innovation=current + agreement * (.5 * (native + centered) - current))


def _mix(base, proposed, scale, weight):
    return np.clip(base + weight * scale * np.tanh((proposed - base) / scale), 0., 1.)


def _score_group(episodes, fold_policy, final_policy, methods):
    scores = np.empty((len(episodes), len(methods), len(LEADS), len(CANDIDATES), 2))
    for site, (_, targets, anchor, neural) in enumerate(episodes):
        histories = {ANCHOR: anchor, **targets["references"]}
        for m, method in enumerate(methods):
            base, _ = replay(fold_policy, final_policy, method, histories, neural, targets)
            scale = _coherence_scale(fold_policy, method)
            proposed = _proposals(base, *neural[method], histories, targets.get("state"), scale)
            for lead in range(len(LEADS)):
                valid = targets["mask"][:, lead]
                current = base[valid, lead, 2]
                y = targets["y"][valid, lead, 2]
                values = np.column_stack((current, *(
                    _mix(current, proposed[source][valid, lead], scale[lead], weight)
                    for source, weight in CANDIDATES[1:]
                )))
                errors = np.abs(values - y[:, None])
                scores[site, m, lead] = np.stack((errors.mean(axis=0), np.quantile(errors, .95, axis=0)), axis=-1)
    return scores


def fit(episodes, policy):
    """Select a separate coherence rule for each checkpoint and lead."""
    episodes = tuple(sorted(episodes, key=lambda row: row[0]))
    sites, methods = _validate_episodes(episodes)
    if len(sites) < 2 * GROUP_COUNT:
        raise ValueError("Coherence validation requires at least eight development sites")
    for _, targets, anchor, _ in episodes:
        references = targets.get("references", {})
        if any(name not in references for name in ("recent_history", "robust_history")):
            raise ValueError("Coherence validation requires recent and robust histories")
        _check_forecasts(anchor, (references["recent_history"], references["robust_history"]))

    groups = [episodes[i::GROUP_COUNT] for i in range(GROUP_COUNT)]
    validation = []
    for i, held_out in enumerate(groups):
        training = [episode for j, group in enumerate(groups) if j != i for episode in group]
        fold_policy = fit_replay(training, policy)
        validation.append(_score_group(held_out, fold_policy, policy, methods))

    average = np.concatenate(validation).mean(axis=0)
    grouped = np.stack([values.mean(axis=0) for values in validation])
    wins = (grouped[..., 0] < grouped[..., :1, 0]).sum(axis=0)
    permitted = ((average[..., 0] < (1. - MIN_MAE_GAIN) * average[..., :1, 0])
                 & (average[..., 1] <= average[..., :1, 1]) & (2 * wins >= GROUP_COUNT)
                 & (grouped[..., 1] <= (1. + MAX_GROUP_P95_RISE) * grouped[..., :1, 1]).all(axis=0))
    permitted[..., 0] = True
    chosen = np.argmin(np.where(permitted, average[..., 0], np.inf), axis=-1)
    fitted = {}
    for m, method in enumerate(methods):
        entries = []
        for lead, index in enumerate(chosen[m]):
            source, weight = CANDIDATES[index]
            mae, p95 = average[m, lead, index]
            baseline_mae, baseline_p95 = average[m, lead, 0]
            entries.append(dict(horizon_minutes=int(LEADS[lead]), source=source, weight=weight,
                                baseline_mae=float(baseline_mae), mae=float(mae),
                                baseline_p95ae=float(baseline_p95), p95ae=float(p95),
                                groups_improved=int(wins[m, lead, index])))
        fitted[method] = dict(scale=_coherence_scale(policy, method).tolist(), leads=entries)
    return dict(schema="photo_zero_shot_coherence_innovation_v1", methods=fitted,
                validation_groups=[[episode[0] for episode in group] for group in groups],
                selection="equal-site held-out development MAE with P95AE guard",
                external_labels_used=False, minimum_relative_mae_gain=MIN_MAE_GAIN,
                maximum_group_relative_p95ae_rise=MAX_GROUP_P95_RISE)


def predict(fitted, method, base, absolute, relative, histories, state=None):
    """Apply locked innovations to coherence only, with exact fallback."""
    entry = fitted["methods"][method]
    active = [(i, rule) for i, rule in enumerate(entry["leads"]) if rule["weight"]]
    if not active:
        return base
    scale = np.asarray(entry["scale"], dtype=np.float64)
    proposed = _proposals(base, absolute, relative, histories, state, scale)
    result = base.copy()
    for i, rule in active:
        result[:, i, 2] = _mix(base[:, i, 2], proposed[rule["source"]][:, i], scale[i], rule["weight"])
    return result
