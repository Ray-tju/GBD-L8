"""Validate a kinematically constrained TCN-PINN correction for the 120-minute lead."""

import numpy as np

import photo_zero_shot_network_policy as fixed
import photo_zero_shot_state_policy as adaptive


METHOD = "TCN-PINN"
BASELINE = "adaptive"
GROUP_COUNT = 4
MIN_MAE_GAIN = .005
MAX_GROUP_P95_INCREASE = .03
LONG_LEAD = 2
DISPLACEMENT = 0
VELOCITY = 1
LEADS = np.asarray((20., 60., 120.))
RULES = (
    (BASELINE, 1.),
    ("velocity_integral", .5),
    ("velocity_integral", 1.),
    ("late_velocity_integral", .5),
    ("late_velocity_integral", 1.),
    ("short_rate_decay", .5),
    ("short_rate_decay", 1.),
    ("velocity_agreement", 1.),
    ("displacement_shrink", 1.),
    ("relative_displacement", .5),
    ("relative_displacement", 1.),
)
FIELD_RULES = (("field_median_center", .5), ("field_median_center", 1.))
PHYSICS_RULES = (
    ("native_solver", .25),
    ("native_solver", .5),
    ("native_solver", .75),
    ("native_solver", 1.),
    ("late_native_solver", .5),
    ("late_native_solver", 1.),
    ("solver_agreement_blend", 1.),
    ("solver_agreement", 1.),
)


def _field_center(values, issue_ns):
    issue_ns = np.asarray(issue_ns)
    if issue_ns.shape != values.shape or issue_ns.dtype.kind not in "iu":
        raise ValueError("Field median centering requires one integer acquisition time per window")
    order = np.argsort(issue_ns, kind="stable")
    boundaries = np.flatnonzero(np.diff(issue_ns[order])) + 1
    centered = np.empty_like(values)
    for cells in np.split(order, boundaries):
        centered[cells] = values[cells] - np.median(values[cells])
    return centered


def _candidates(forecast, anchor, relative, scale, gain, issue_ns, physics):
    # All three forecasts are issued from the same history. Integrate only
    # the neural velocity correction, since the reference already has a trend.
    r_d = forecast[..., DISPLACEMENT] - anchor[..., DISPLACEMENT]
    r_v = forecast[..., VELOCITY] - anchor[..., VELOCITY]
    v = np.column_stack((np.zeros(len(r_v)), r_v))
    integral = (0.5 * (v[:, :-1] + v[:, 1:]) * np.diff(LEADS, prepend=0.)).sum(axis=1)
    late_integral = r_d[:, 1] + .5 * (LEADS[2] - LEADS[1]) * (r_v[:, 1] + r_v[:, 2])
    trend = (r_d[:, 1] - r_d[:, 0]) / (LEADS[1] - LEADS[0])
    decayed = r_d[:, 1] + .5 * (LEADS[2] - LEADS[1]) * trend
    long = r_d[:, LONG_LEAD]
    disagreement = (long - integral) / scale
    relative_error = relative[:, LONG_LEAD, DISPLACEMENT] - anchor[:, LONG_LEAD, DISPLACEMENT]
    predictions = {
        BASELINE: long,
        "velocity_integral": integral,
        "late_velocity_integral": late_integral,
        "short_rate_decay": decayed,
        "velocity_agreement": long * (.25 + .75 / (1. + np.square(disagreement))),
        "displacement_shrink": .5 * long,
        "relative_displacement": gain * scale * np.tanh(relative_error / scale),
    }
    if issue_ns is not None:
        predictions["field_median_center"] = _field_center(long, issue_ns)
    if physics is not None:
        solver_residual = physics[..., DISPLACEMENT] - anchor[..., DISPLACEMENT]
        solver_long = solver_residual[:, LONG_LEAD]
        solver_late = r_d[:, 1] + solver_long - solver_residual[:, 1]
        bounded_solver = gain * scale * np.tanh(solver_long / scale)
        # The shorter displacement estimate and observed-history velocity
        # correction provide an independent check on the solver's late motion.
        late_disagreement = (solver_late - late_integral) / scale
        reliability = .75 / (1. + np.square(late_disagreement))
        predictions["native_solver"] = bounded_solver
        predictions["late_native_solver"] = solver_late
        predictions["solver_agreement_blend"] = long + reliability * (bounded_solver - long)
        predictions["solver_agreement"] = long * (.25 + .75 / (1. + np.square((long - solver_long) / scale)))
    return predictions


def _long_forecasts(forecast, anchor, relative, scale, gain, issue_ns, physics, rules):
    candidates = _candidates(forecast, anchor, relative, scale, gain, issue_ns, physics)
    base_d = forecast[:, LONG_LEAD, DISPLACEMENT]
    anchor_d = anchor[:, LONG_LEAD, DISPLACEMENT]
    reference = candidates[BASELINE]
    forecasts = []
    for name, mix in rules:
        if name == BASELINE:
            forecasts.append(base_d)
            continue
        bounded = np.clip(candidates[name], -gain * scale, gain * scale)
        forecasts.append(anchor_d + (1. - mix) * reference + mix * bounded)
    return np.column_stack(forecasts)


def _scale_gain(adaptive_policy):
    entry = adaptive_policy["fixed_policy"]["methods"][METHOD]
    return float(entry["scale"][LONG_LEAD][DISPLACEMENT]), float(entry["gain"][LONG_LEAD][DISPLACEMENT])


def _score_group(held_out, baseline, rules):
    scale, gain = _scale_gain(baseline)
    errors = []
    for _, targets, anchor, neural in held_out:
        absolute, relative = neural[METHOD]
        forecast = adaptive.predict(baseline, METHOD, anchor, absolute, relative, targets.get("state"))
        candidates = _long_forecasts(forecast, anchor, relative, scale, gain, targets.get("issue_ns"),
                                     targets.get("physics"), rules)
        valid = targets["mask"][:, LONG_LEAD]
        deviation = np.abs(candidates[valid] - targets["y"][valid, LONG_LEAD, DISPLACEMENT, None])
        errors.append(np.stack((deviation.mean(axis=0), np.quantile(deviation, .95, axis=0)), axis=-1))
    return np.stack(errors)


def fit(episodes, adaptive_policy, *, objective="mae"):
    """Choose the long-lead rule on held-out groups of development stations."""
    if objective not in {"mae", "p95"}:
        raise ValueError(f"Unknown TCN-PINN development objective: {objective}")
    episodes = tuple(sorted(episodes, key=lambda episode: episode[0]))
    sites, methods = fixed._validate_episodes(episodes)
    if METHOD not in methods or len(sites) < 2 * GROUP_COUNT:
        raise ValueError("The TCN-PINN long-lead check requires eight development sites")
    if set(adaptive_policy["fixed_policy"]["development_sites"]) != set(sites):
        raise ValueError("The baseline and long-lead rule must use the same development sites")

    rules = RULES
    if all(targets.get("issue_ns") is not None for _, targets, _, _ in episodes):
        rules += FIELD_RULES
    if all(targets.get("physics") is not None for _, targets, _, _ in episodes):
        for _, targets, anchor, _ in episodes:
            fixed._check_forecasts(anchor, (targets["physics"],))
        rules += PHYSICS_RULES
    groups = [episodes[i::GROUP_COUNT] for i in range(GROUP_COUNT)]
    scores = []
    for index, held_out in enumerate(groups):
        training = [episode for i, group in enumerate(groups) if i != index for episode in group]
        fold_policy = adaptive.fit(training, fixed.fit(training))
        scores.append(_score_group(held_out, fold_policy, rules))
    grouped = np.stack([score.mean(axis=0) for score in scores])
    site_mean = np.concatenate(scores).mean(axis=0)
    wins = (grouped[..., 0] < grouped[:, :1, 0]).sum(axis=0)
    acceptable = (
        (site_mean[:, 0] < (1. - MIN_MAE_GAIN) * site_mean[0, 0])
        & (site_mean[:, 1] <= site_mean[0, 1])
        & (2 * wins >= GROUP_COUNT)
        & (grouped[..., 1] <= (1. + MAX_GROUP_P95_INCREASE) * grouped[:, :1, 1]).all(axis=0)
    )
    acceptable[0] = True
    primary = 0 if objective == "mae" else 1
    selected = min(np.flatnonzero(acceptable), key=lambda index: (site_mean[index, primary],
                                                               site_mean[index, 1 - primary]))
    scale, gain = _scale_gain(adaptive_policy)
    return dict(
        schema="photo_tcn_pinn_kinematic_v2", horizon_minutes=int(LEADS[LONG_LEAD]),
        rule=rules[selected][0], mix=rules[selected][1], scale=scale, gain=gain,
        development_objective=objective,
        validation_groups=[[site for site, *_ in group] for group in groups],
        selection="out-of-group equal-site MAE and P95AE guard followed by the development objective",
        minimum_relative_MAE_gain=MIN_MAE_GAIN, minimum_validation_groups_improved=(GROUP_COUNT + 1) // 2,
        maximum_relative_P95AE_increase=0.,
        maximum_group_relative_P95AE_increase=MAX_GROUP_P95_INCREASE,
        candidates=[dict(rule=name, mix=mix, MAE=float(mae), P95AE=float(p95),
                         groups_improved=int(wins[i]), accepted=bool(acceptable[i]),
                         group_MAE=grouped[:, i, 0].tolist(), group_P95AE=grouped[:, i, 1].tolist())
                    for i, ((name, mix), (mae, p95)) in enumerate(zip(rules, site_mean))],
        test_labels_used_for_selection=False,
    )


def predict(rule, forecast, anchor, absolute, relative, *, issue_ns=None, physics=None):
    """Apply the selected displacement rule, preserving the other leads and channels."""
    if rule["rule"] == BASELINE:
        return forecast
    fixed._check_forecasts(anchor, (forecast, absolute, relative))
    use_times = issue_ns if rule["rule"] == "field_median_center" else None
    if rule["rule"] == "field_median_center" and use_times is None:
        raise ValueError("Field median centering requires acquisition timestamps")
    use_physics = None
    if any(name == rule["rule"] for name, _ in PHYSICS_RULES):
        use_physics = physics
        if use_physics is None:
            raise ValueError("The selected rule requires the TCN-PINN physics forecast")
        fixed._check_forecasts(anchor, (use_physics,))
    result = forecast.copy()
    selected = ((rule["rule"], rule["mix"]),)
    result[:, LONG_LEAD, DISPLACEMENT] = _long_forecasts(
        forecast, anchor, relative, rule["scale"], rule["gain"], use_times, use_physics, selected,
    )[:, 0]
    return result
