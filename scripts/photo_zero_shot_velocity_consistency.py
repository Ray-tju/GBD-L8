"""Calibrate bounded signed velocity corrections on development sites only."""

import numpy as np

from photo_zero_shot_dev_residual import _displacement_scale, _fold_policy
from photo_zero_shot_network_policy import _check_forecasts, _validate_episodes
from photo_zero_shot_reliability import (
    ANCHOR,
    GROUP_COUNT,
    LEADS,
    MAX_GROUP_P95_RISE,
    MIN_MAE_GAIN,
    _matched_baseline,
    predict as apply_reliability,
)


INTERVALS = np.diff(LEADS, prepend=0.)
BASELINE = ("fixed", 0.)
CANDIDATES = (BASELINE,) + tuple(
    (source, weight)
    for source in ("history", "signed_secant", "history_relative_secant", "consensus")
    for weight in (.25, .50, .75)
)


def _velocity_scale(policy, method):
    entry = policy.get("fixed_policy", policy)["methods"][method]
    return np.asarray(entry["scale"], dtype=np.float64)[:, 1]


def _velocity_proposals(base, histories):
    anchor = np.asarray(histories[ANCHOR], dtype=np.float64)
    # The weighted displacement history forecast is affine in lead time.
    slope = (anchor[:, 1, 0] - anchor[:, 0, 0]) / INTERVALS[1]
    issue_displacement = anchor[:, 0, 0] - LEADS[0] * slope
    displacement = np.asarray(base[..., 0], dtype=np.float64)
    signed_secant = np.diff(displacement, axis=1, prepend=issue_displacement[:, None]) / INTERVALS

    # Neighboring displacement leads yield an interval-average velocity. Use
    # it as a predictor, since observed speed targets use acquisition intervals.
    residual_rate = np.diff(displacement - anchor[..., 0], axis=1, prepend=0.) / INTERVALS
    causal_speed = np.median(np.stack((anchor[..., 1], histories["recent_history"][..., 1],
                                      histories["robust_history"][..., 1])), axis=0)
    relative_secant = causal_speed + residual_rate
    return dict(history=causal_speed, signed_secant=signed_secant, history_relative_secant=relative_secant,
                consensus=.5 * (causal_speed + signed_secant))


def _bounded_offset(velocity, proposed, scale, weight):
    return weight * scale * np.tanh((proposed - velocity) / scale)


def _score_group(episodes, fold_policy, final_policy, methods):
    scores = np.empty((len(episodes), len(methods), len(LEADS), len(CANDIDATES), 2))
    reliability = final_policy.get("reliability")
    if reliability is not None:
        reliability = dict(reliability, methods={
            method: dict(reliability["methods"][method], scale=_displacement_scale(fold_policy, method).tolist())
            for method in methods
        })
    for site, (_, targets, anchor, neural) in enumerate(episodes):
        histories = {ANCHOR: anchor, **targets["references"]}
        for m, method in enumerate(methods):
            base, reference = _matched_baseline(fold_policy, final_policy, method, histories, neural, targets)
            if reliability is not None:
                base = apply_reliability(reliability, method, base, reference, histories)
            scale = _velocity_scale(fold_policy, method)
            velocity = base[..., 1].astype(np.float64)
            proposals = _velocity_proposals(base, histories)
            for lead in range(len(LEADS)):
                valid = targets["mask"][:, lead]
                current = velocity[valid, lead]
                residual = current - targets["y"][valid, lead, 1]
                offsets = np.column_stack((np.zeros_like(current), *(
                    _bounded_offset(current, proposals[src][valid, lead], scale[lead], weight)
                    for src, weight in CANDIDATES[1:]
                )))
                errors = np.abs(residual[:, None] + offsets)
                scores[site, m, lead] = np.stack((errors.mean(axis=0), np.quantile(errors, .95, axis=0)), axis=-1)
    return scores


def fit(episodes, policy):
    """Choose velocity blends from out-of-group development scores."""
    episodes = tuple(sorted(episodes, key=lambda row: row[0]))
    sites, methods = _validate_episodes(episodes)
    if len(sites) < 2 * GROUP_COUNT:
        raise ValueError("Velocity consistency calibration needs at least eight development sites")
    if "model_residual" in policy:
        raise ValueError("Velocity validation requires the original correction or TCN-PINN refinement")
    for _, targets, anchor, _ in episodes:
        refs = targets.get("references", {})
        if any(name not in refs for name in ("recent_history", "robust_history")):
            raise ValueError("Velocity calibration requires recent and robust causal histories")
        _check_forecasts(anchor, (refs["recent_history"], refs["robust_history"]))

    groups = [episodes[index::GROUP_COUNT] for index in range(GROUP_COUNT)]
    scores = []
    for i, held_out in enumerate(groups):
        training = [episode for j, group in enumerate(groups) if i != j for episode in group]
        fold_policy = _fold_policy(training, policy)
        scores.append(_score_group(held_out, fold_policy, policy, methods))

    average = np.concatenate(scores).mean(axis=0)
    grouped = np.stack([values.mean(axis=0) for values in scores])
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
        fitted[method] = dict(scale=_velocity_scale(policy, method).tolist(), leads=entries)
    return dict(schema="photo_zero_shot_velocity_consistency_v1", methods=fitted,
                validation_groups=[[episode[0] for episode in group] for group in groups],
                selection="equal-site held-out development MAE with P95AE guard",
                external_labels_used=False, minimum_relative_mae_gain=MIN_MAE_GAIN,
                maximum_group_relative_p95ae_rise=MAX_GROUP_P95_RISE)


def predict(fitted, method, base, histories):
    """Apply the locked velocity blends to the pre-increment forecast."""
    entry = fitted["methods"][method]
    active = [(i, rule) for i, rule in enumerate(entry["leads"]) if rule["weight"]]
    if not active:
        return base
    proposals = _velocity_proposals(base, histories)
    result = base.copy()
    for i, rule in active:
        result[:, i, 1] += _bounded_offset(base[:, i, 1], proposals[rule["source"]][:, i],
                                           entry["scale"][i], rule["weight"])
    return result
