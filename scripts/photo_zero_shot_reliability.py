"""Calibrate bounded neural displacement gains by forecast reliability."""

import numpy as np

from photo_zero_shot_dev_residual import _base_prediction, _displacement_scale, _fold_policy
from photo_zero_shot_network_policy import _validate_episodes


ANCHOR = "weighted_history"
METHOD = "TCN-PINN"
LEADS = np.asarray((20., 60., 120.))
GROUP_COUNT = 4
MIN_MAE_GAIN = .005
MAX_GROUP_P95_RISE = .03
BASELINE = ("fixed", 0., 0.)
RELIABILITY_RULES = (BASELINE,) + tuple(
    (signal, boost, shrink)
    for signal in ("history", "network", "joint")
    for boost, shrink in ((0., .30), (0., .60), (.20, 0.), (.20, .35), (.40, .50))
)


def _signals(base, matched_reference, histories, scale):
    # Both historical trajectories and all three neural horizons are available at issue time.
    displacement = np.asarray(base[..., 0], dtype=np.float64)
    correction = displacement - matched_reference[..., 0]
    recent = np.asarray(histories["recent_history"][..., 0], dtype=np.float64)
    robust = np.asarray(histories["robust_history"][..., 0], dtype=np.float64)
    history = 1. / (1. + np.abs(recent - robust) / scale)

    interval = np.diff(correction, axis=1, prepend=0.) / np.diff(LEADS, prepend=0.)
    first_turn, second_turn = np.abs(np.diff(interval, axis=1)).T
    turn = np.column_stack((first_turn, first_turn, second_turn)) * LEADS
    network = 1. / (1. + turn / scale)
    return correction, {"history": history, "network": network, "joint": np.sqrt(history * network)}


def _gain_offset(signal, boost, shrink, reliability):
    if signal == BASELINE[0]:
        return 0.
    quality = reliability[signal]
    return boost * quality - shrink * (1. - quality)


def _matched_baseline(fold_policy, final_policy, method, histories, neural, targets):
    anchor = histories[ANCHOR]
    base = _base_prediction(fold_policy, method, anchor, *neural[method], targets)
    refinement = final_policy.get("tcn_refinement")
    if method == METHOD and refinement is not None:
        from photo_zero_shot_pinn_refinement import predict as refine_tcn

        return refine_tcn(refinement, base, histories, targets.get("state"), targets.get("issue_ns"))
    return base, anchor


def _score_group(episodes, fold_policy, final_policy, methods):
    scores = np.empty((len(episodes), len(methods), 3, len(RELIABILITY_RULES), 2))
    for index, (_, targets, anchor, neural) in enumerate(episodes):
        histories = {ANCHOR: anchor, **targets["references"]}
        for m, method in enumerate(methods):
            base, reference = _matched_baseline(fold_policy, final_policy, method, histories, neural, targets)
            correction, signals = _signals(base, reference, histories, _displacement_scale(fold_policy, method))
            for lead in range(3):
                valid = targets["mask"][:, lead]
                issue_signals = {name: array[valid, lead] for name, array in signals.items()}
                offsets = np.column_stack([
                    correction[valid, lead] * _gain_offset(*rule, issue_signals) for rule in RELIABILITY_RULES
                ])
                errors = base[valid, lead, 0].astype(np.float64) - targets["y"][valid, lead, 0]
                deviations = np.abs(errors[:, None] + offsets)
                scores[index, m, lead] = np.stack((deviations.mean(axis=0), np.quantile(deviations, .95, axis=0)),
                                                  axis=-1)
    return scores


def fit(episodes, policy):
    """Choose gain rules using held-out development-site errors only."""
    episodes = tuple(sorted(episodes, key=lambda row: row[0]))
    sites, methods = _validate_episodes(episodes)
    if len(sites) < 2 * GROUP_COUNT:
        raise ValueError("Reliability calibration needs at least eight development sites")
    if "model_residual" in policy:
        raise ValueError("Reliability validation requires the original correction or TCN-PINN refinement")
    for _, targets, anchor, _ in episodes:
        for name in ("recent_history", "robust_history"):
            reference = targets.get("references", {}).get(name)
            if reference is None or reference.shape != anchor.shape or not np.isfinite(reference[..., 0]).all():
                raise ValueError(f"Reliability calibration requires aligned {name} displacement")

    groups = [episodes[i::GROUP_COUNT] for i in range(GROUP_COUNT)]
    held_out_scores = []
    for index, group in enumerate(groups):
        training = [episode for i, other in enumerate(groups) if i != index for episode in other]
        fold_policy = _fold_policy(training, policy)
        held_out_scores.append(_score_group(group, fold_policy, policy, methods))

    average = np.concatenate(held_out_scores).mean(axis=0)
    grouped = np.stack([scores.mean(axis=0) for scores in held_out_scores])
    wins = (grouped[..., 0] < grouped[..., :1, 0]).sum(axis=0)
    accepted = ((average[..., 0] < (1. - MIN_MAE_GAIN) * average[..., :1, 0])
                & (average[..., 1] <= average[..., :1, 1])
                & (2 * wins >= GROUP_COUNT)
                & (grouped[..., 1] <= (1. + MAX_GROUP_P95_RISE) * grouped[..., :1, 1]).all(axis=0))
    accepted[..., 0] = True
    chosen = np.argmin(np.where(accepted, average[..., 0], np.inf), axis=-1)
    fitted = {}
    for m, method in enumerate(methods):
        leads = []
        for lead, index in enumerate(chosen[m]):
            signal, boost, shrink = RELIABILITY_RULES[index]
            mae, p95 = average[m, lead, index]
            baseline_mae, baseline_p95 = average[m, lead, 0]
            leads.append(dict(signal=signal, boost=boost, shrink=shrink, mae=float(mae), p95ae=float(p95),
                              baseline_mae=float(baseline_mae), baseline_p95ae=float(baseline_p95),
                              groups_improved=int(wins[m, lead, index])))
        fitted[method] = dict(scale=_displacement_scale(policy, method).tolist(), leads=leads)
    return dict(schema="photo_zero_shot_reliability_v1", methods=fitted,
                validation_groups=[[site for site, *_ in group] for group in groups],
                selection="equal-site held-out development MAE with P95AE guard", external_labels_used=False,
                min_relative_mae_gain=MIN_MAE_GAIN, max_group_relative_p95ae_rise=MAX_GROUP_P95_RISE)


def predict(fitted, method, base, matched_reference, histories):
    """Rescale only the network's displacement correction to its matched reference."""
    entry = fitted["methods"][method]
    if all(lead["signal"] == BASELINE[0] for lead in entry["leads"]):
        return base
    correction, signals = _signals(base, matched_reference, histories, np.asarray(entry["scale"]))
    result = base.copy()
    for lead, rule in enumerate(entry["leads"]):
        if rule["signal"] != BASELINE[0]:
            issue_signals = {name: array[:, lead] for name, array in signals.items()}
            result[:, lead, 0] += correction[:, lead] * _gain_offset(rule["signal"], rule["boost"], rule["shrink"],
                                                                    issue_signals)
    return result
