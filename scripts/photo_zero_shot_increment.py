"""Validate bounded corrections to the final displacement forecast interval."""

import numpy as np

from photo_zero_shot_dev_residual import _displacement_scale, _fold_policy
from photo_zero_shot_network_policy import _validate_episodes
from photo_zero_shot_reliability import ANCHOR, _matched_baseline, predict as reliability_predict


GROUP_COUNT = 4
MIN_MAE_GAIN = .005
MAX_GROUP_P95_RISE = .03
MAX_OFFSET = .5
DURATION_RATIO = 60. / 40.
RIDGES = (.05, .2, .8)
RULES = ("baseline", "short_interval", "supported_interval") + tuple(f"ridge_{value:g}" for value in RIDGES)


def _increment_features(base, reference, absolute, relative, histories, scale):
    baseline = np.asarray(base[..., 0], dtype=np.float64)
    anchor = np.asarray(reference[..., 0], dtype=np.float64)
    correction = baseline - anchor
    late = correction[:, 2] - correction[:, 1]
    early = DURATION_RATIO * (correction[:, 1] - correction[:, 0])
    history_interval = anchor[:, 2] - anchor[:, 1]
    observed = histories["recent_history"][..., 0] - histories["robust_history"][..., 0]
    history_drift = (observed[:, 2] - observed[:, 1]) / scale
    raw_absolute = np.asarray(absolute[..., 0], dtype=np.float64)
    raw_relative = np.asarray(relative[..., 0], dtype=np.float64)
    raw_late = .5 * ((raw_absolute[:, 2] - raw_absolute[:, 1]) + (raw_relative[:, 2] - raw_relative[:, 1]))
    raw_shift = (raw_late - history_interval - late) / scale
    continued = (early - late) / scale
    features = np.column_stack((np.tanh(continued), np.tanh(raw_shift), np.tanh(late / scale),
                                np.tanh(history_drift) * np.tanh(continued)))
    fixed = np.column_stack((np.zeros_like(late), .35 * continued / (1. + np.abs(history_drift)),
                             .35 * (late / scale) * (1. / (1. + np.abs(raw_shift)) - 1.)))
    return features, fixed


def _offset(normalized, scale):
    return MAX_OFFSET * scale * np.tanh(normalized / MAX_OFFSET)


def _locked_reliability(fold, final):
    selected = final.get("reliability")
    if selected is None:
        return None
    methods = {name: dict(entry, scale=_displacement_scale(fold, name).tolist())
               for name, entry in selected["methods"].items()}
    return dict(selected, methods=methods)


def _examples(episodes, method, fold, final, locked, scale):
    examples = []
    for _, targets, anchor, neural in episodes:
        absolute, relative = neural[method]
        histories = {ANCHOR: anchor, **targets["references"]}
        base, reference = _matched_baseline(fold, final, method, histories, neural, targets)
        if locked is not None:
            base = reliability_predict(locked, method, base, reference, histories)
        features, fixed = _increment_features(base, reference, absolute, relative, histories, scale)
        valid = targets["mask"][:, 2]
        remainder = targets["y"][valid, 2, 0] - base[valid, 2, 0]
        examples.append((features[valid], fixed[valid], remainder.astype(np.float64)))
    return examples


def _fit_coefficients(examples, scale, ridge):
    design = np.concatenate([features for features, _, _ in examples])
    target = np.concatenate([remainder for _, _, remainder in examples]) / scale
    count = np.asarray([len(remainder) for _, _, remainder in examples])
    weight = np.repeat(1. / (count * len(count)), count)
    penalty = np.eye(design.shape[1]) * ridge
    coefficients = np.zeros(design.shape[1])
    for _ in range(8):
        residual = target - design @ coefficients
        robust = weight * np.minimum(1., .5 / np.maximum(np.abs(residual), 1.e-12))
        weighted = design * robust[:, None]
        coefficients = np.linalg.solve(design.T @ weighted + penalty, weighted.T @ target)
    return coefficients


def _site_scores(examples, scale, coefficients):
    scores = []
    for features, fixed, remainder in examples:
        leads = np.concatenate((fixed, features @ coefficients.T), axis=1)
        deviations = np.abs(remainder[:, None] - _offset(leads, scale))
        scores.append(np.stack((deviations.mean(axis=0), np.quantile(deviations, .95, axis=0)), axis=-1))
    return np.stack(scores)


def fit(episodes, policy):
    """Choose each method's final-interval adjustment with held-out development sites."""
    episodes = tuple(sorted(episodes, key=lambda episode: episode[0]))
    sites, methods = _validate_episodes(episodes)
    if len(sites) < 2 * GROUP_COUNT:
        raise ValueError("Increment calibration requires at least eight development sites")
    if "model_residual" in policy:
        raise ValueError("Increment validation requires the original correction or locked reliability pipeline")
    for _, targets, anchor, _ in episodes:
        for name in ("recent_history", "robust_history"):
            value = targets.get("references", {}).get(name)
            if value is None or value.shape != anchor.shape or not np.isfinite(value[..., 0]).all():
                raise ValueError(f"Increment calibration requires aligned {name} displacement")

    groups = [episodes[index::GROUP_COUNT] for index in range(GROUP_COUNT)]
    scores = {method: [] for method in methods}
    for index, held_out in enumerate(groups):
        training = [episode for i, group in enumerate(groups) if i != index for episode in group]
        fold = _fold_policy(training, policy)
        locked = _locked_reliability(fold, policy)
        for method in methods:
            scale = _displacement_scale(fold, method)[2]
            train_examples = _examples(training, method, fold, policy, locked, scale)
            coefficients = np.stack([_fit_coefficients(train_examples, scale, ridge) for ridge in RIDGES])
            held_examples = _examples(held_out, method, fold, policy, locked, scale)
            scores[method].append(_site_scores(held_examples, scale, coefficients))

    selection = {}
    for method in methods:
        average = np.concatenate(scores[method]).mean(axis=0)
        grouped = np.stack([group.mean(axis=0) for group in scores[method]])
        wins = (grouped[..., 0] < grouped[:, :1, 0]).sum(axis=0)
        passed = ((average[:, 0] < (1. - MIN_MAE_GAIN) * average[0, 0]) & (average[:, 1] <= average[0, 1])
                  & (2 * wins >= GROUP_COUNT)
                  & (grouped[..., 1] <= (1. + MAX_GROUP_P95_RISE) * grouped[:, :1, 1]).all(axis=0))
        passed[0] = True
        chosen = np.argmin(np.where(passed, average[:, 0], np.inf))
        scale = _displacement_scale(policy, method)[2]
        coef = None
        if chosen >= 3:
            whole = _examples(episodes, method, policy, policy, policy.get("reliability"), scale)
            coef = _fit_coefficients(whole, scale, RIDGES[chosen - 3]).tolist()
        validation = [dict(rule=rule, mae=float(average[i, 0]), p95ae=float(average[i, 1]),
                           groups_improved=int(wins[i]), accepted=bool(passed[i])) for i, rule in enumerate(RULES)]
        selection[method] = dict(scale=float(scale), coefficients=coef, baseline_mae=float(average[0, 0]),
                                 baseline_p95ae=float(average[0, 1]), **validation[chosen], candidates=validation)

    return dict(schema="photo_zero_shot_interval_increment_v1", methods=selection, horizon_minutes=120,
                adjusted_interval_minutes=[60, 120], external_labels_used=False,
                validation_groups=[[row[0] for row in group] for group in groups],
                selection="equal-site held-out development MAE with P95AE guard",
                minimum_relative_mae_gain=MIN_MAE_GAIN, max_group_relative_p95ae_rise=MAX_GROUP_P95_RISE)


def predict(fitted, method, base, matched_reference, absolute, relative, histories):
    """Adjust the final displacement interval, preserving all other outputs."""
    entry = fitted["methods"][method]
    rule = entry["rule"]
    if rule == "baseline":
        return base
    scale = entry["scale"]
    features, fixed = _increment_features(base, matched_reference, absolute, relative, histories, scale)
    normalized = fixed[:, RULES.index(rule)] if entry["coefficients"] is None else features @ entry["coefficients"]
    result = base.copy()
    result[:, 2, 0] += _offset(normalized, scale)
    return result
