"""Replay locked upstream forecasts within a development calibration fold."""

import numpy as np

from photo_zero_shot_dev_residual import _displacement_scale, _fold_policy
import photo_zero_shot_increment as increment
import photo_zero_shot_reliability as reliability
import photo_zero_shot_velocity_consistency as velocity


def fit_replay(training, policy):
    fold = _fold_policy(training, policy)
    locked = increment._locked_reliability(fold, policy)
    if locked is not None:
        fold["reliability"] = locked
    if "increment_correction" in policy:
        original = policy["increment_correction"]
        methods = {}
        for method, entry in original["methods"].items():
            scale = float(_displacement_scale(fold, method)[2])
            coefficients = entry["coefficients"]
            if coefficients is not None:
                ridge = float(entry["rule"].removeprefix("ridge_"))
                examples = increment._examples(training, method, fold, policy, locked, scale)
                coefficients = increment._fit_coefficients(examples, scale, ridge).tolist()
            methods[method] = dict(entry, coefficients=coefficients, scale=scale)
        fold["increment_correction"] = dict(original, methods=methods)
    if "velocity_consistency" in policy:
        original = policy["velocity_consistency"]
        methods = {method: dict(entry, scale=velocity._velocity_scale(fold, method).tolist())
                   for method, entry in original["methods"].items()}
        fold["velocity_consistency"] = dict(original, methods=methods)
    return fold


def replay(fold, policy, method, histories, neural, targets):
    base, reference = reliability._matched_baseline(fold, policy, method, histories, neural, targets)
    if "reliability" in fold:
        base = reliability.predict(fold["reliability"], method, base, reference, histories)
    displacement = base
    if "increment_correction" in fold:
        displacement = increment.predict(fold["increment_correction"], method, base, reference,
                                         *neural[method], histories)
    if "velocity_consistency" in fold:
        corrected = velocity.predict(fold["velocity_consistency"], method, base, histories)
        if displacement is base:
            return corrected, reference
        displacement[..., 1] = corrected[..., 1]
    return displacement, reference


def fit_joint_replay(training, policy, method="TCN-PINN"):
    from photo_zero_shot_joint_displacement import _examples, _fit_coefficients

    fold = fit_replay(training, policy)
    original = policy.get("joint_displacement")
    if original is not None:
        scale = _displacement_scale(fold, method)
        entries = original["methods"][method]
        fitted = []
        examples = None
        if any(entry["ridge"] is not None for entry in entries):
            examples = _examples(training, fold, policy, method, scale, replay)
        for lead, entry in enumerate(entries):
            coefficients = entry["coefficients"]
            if entry["ridge"] is not None:
                coefficients = _fit_coefficients(examples, lead, scale[lead], entry["rule"], entry["ridge"]).tolist()
            fitted.append(dict(entry, scale=float(scale[lead]), coefficients=coefficients))
        fold["joint_displacement"] = dict(original, methods={**original["methods"], method: fitted})
    return fold


def replay_joint(fold, policy, method, histories, neural, targets):
    from photo_zero_shot_coherence_innovation import predict as adjust_coherence
    from photo_zero_shot_joint_displacement import predict as adjust_displacement

    base, reference = replay(fold, policy, method, histories, neural, targets)
    displacement = base
    if "joint_displacement" in fold:
        displacement = adjust_displacement(fold["joint_displacement"], method, base, reference, *neural[method],
                                            histories, targets.get("state"))
    if "coherence_innovation" in policy:
        corrected = adjust_coherence(policy["coherence_innovation"], method, base, *neural[method], histories,
                                     targets.get("state"))
        if displacement is base:
            return corrected, reference
        displacement[..., 2] = corrected[..., 2]
    return displacement, reference


def fit_motion_replay(training, policy, method="TCN-PINN"):
    from photo_zero_shot_pinn_motion import _motion_threshold

    fold = fit_joint_replay(training, policy, method)
    original = policy.get("pinn_motion")
    if original is not None:
        scales = _displacement_scale(fold, method)
        leads = [dict(entry, scale=float(scale)) for entry, scale in zip(original["leads"], scales, strict=True)]
        fold["pinn_motion"] = dict(original, motion_threshold=_motion_threshold(training), leads=leads)
    return fold


def replay_motion(fold, policy, method, histories, neural, targets):
    from photo_zero_shot_pinn_motion import predict as adjust_motion

    base, reference = replay_joint(fold, policy, method, histories, neural, targets)
    motion = fold.get("pinn_motion")
    if motion is not None and motion["method"] == method:
        base = adjust_motion(motion, base, reference, histories, targets["state"])
    return base, reference


def fit_learned_replay(training, policy, method="TCN-PINN"):
    from photo_zero_shot_pinn_hindcast_learned import _examples, _fit_coefficients
    from photo_zero_shot_pinn_motion import _motion_threshold

    fold = fit_motion_replay(training, policy, method)
    parent = policy["pinn_hindcast_learned"]
    scale = _displacement_scale(fold, method)
    threshold = _motion_threshold(training)
    examples = _examples(training, fold, policy, scale, threshold, replay_motion, False)
    leads = []
    for i, entry in enumerate(parent["leads"]):
        coefficients = entry["coefficients"]
        if coefficients is not None:
            coefficients = _fit_coefficients(examples, i, scale[i], entry["rule"], entry["ridge"],
                                             entry["huber_transition"]).tolist()
        leads.append(dict(entry, scale=float(scale[i]), coefficients=coefficients))
    fold["pinn_hindcast_learned"] = dict(parent, leads=leads, motion_threshold=threshold)
    return fold


def replay_learned(fold, policy, method, histories, neural, targets):
    from photo_zero_shot_pinn_hindcast import predict as apply_hindcast
    from photo_zero_shot_pinn_hindcast_learned import _upstream_view, predict as apply_learned

    base, reference = replay_motion(fold, policy, method, histories, neural, targets)
    learned = fold["pinn_hindcast_learned"]
    hindcast = policy["pinn_hindcast"] if fold is policy else _upstream_view(
        policy, _displacement_scale(fold, method), learned["motion_threshold"]
    )
    state = targets["state"]
    base = apply_hindcast(hindcast, base, reference, histories, state)
    return apply_learned(learned, base, reference, histories, state), reference


def build_motion_phase(data, site, ids):
    """Estimate signed rates in two disjoint intervals before forecast issuance."""
    case, = (case for case in data["cases"] if case["source_id"] == site)
    ids = np.asarray(ids, dtype=np.int64)
    phase = np.zeros((len(ids), 3), dtype=np.float32)
    if not len(ids):
        return phase
    samples = data["samples"]
    start, end, point = [samples[key][ids] for key in ("start_index", "end_index", "point_id")]
    order = np.lexsort((start, end))
    cuts = np.flatnonzero((np.diff(start[order]) != 0) | (np.diff(end[order]) != 0)) + 1
    clock = np.asarray(case["timestamps_ns"], dtype=np.int64)
    for group in np.split(order, cuts):
        a, b = start[group[0]], end[group[0]]
        elapsed = (clock[a:b + 1] - clock[b]) / 60e9
        interval = np.diff(elapsed)
        if np.any(interval <= 0.):
            raise ValueError("Motion phase requires increasing acquisition times")
        center = .5 * (elapsed[:-1] + elapsed[1:])
        recent = center >= -45.
        preceding = (center < -45.) & (center >= -120.)
        if min(int(recent.sum()), int(preceding.sum())) < 2:
            continue
        displacement = np.asarray(case["raw"][a:b + 1, point[group], 0], dtype=np.float64)
        if not np.isfinite(displacement).all():
            raise ValueError("Motion phase requires finite displacement histories")
        rate = np.diff(displacement, axis=0) / interval[:, None]
        fast = np.median(rate[recent], axis=0)
        earlier = np.median(rate[preceding], axis=0)
        scatter = .5 * (np.median(np.abs(rate[recent] - fast), axis=0)
                        + np.median(np.abs(rate[preceding] - earlier), axis=0))
        coverage = min(1., interval[recent].sum() / 40., interval[preceding].sum() / 65.)
        confidence = coverage / (1. + scatter / (.01 + .5 * (np.abs(fast) + np.abs(earlier))))
        phase[group] = np.column_stack((fast, earlier, confidence))
    return phase
