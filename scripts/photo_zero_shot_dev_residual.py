"""Fit bounded model-specific displacement residuals using development sites only."""

import numpy as np

import photo_zero_shot_network_policy as fixed
import photo_zero_shot_pinn_kinematic as kinematic
import photo_zero_shot_state_policy as adaptive


GROUP_COUNT = 4
RIDGE_STRENGTHS = (.04, .16, .64)
MAX_ADJUSTMENT = .50
MIN_MAE_GAIN = .005
MAX_GROUP_P95_RISE = .03


def _base_prediction(policy, method, anchor, absolute, relative, targets):
    if "fixed_policy" in policy:
        forecast = adaptive.predict(policy, method, anchor, absolute, relative, targets.get("state"))
    else:
        forecast = fixed.predict(policy, method, anchor, absolute, relative)
    rule = policy.get("tcn_kinematic")
    if method == kinematic.METHOD and rule is not None:
        forecast = kinematic.predict(rule, forecast, anchor, absolute, relative,
                                    issue_ns=targets.get("issue_ns"), physics=targets.get("physics"))
    return forecast


def _fold_policy(episodes, final_policy):
    policy = fixed.fit(episodes)
    if "fixed_policy" in final_policy:
        policy = adaptive.fit(episodes, policy)
    if "tcn_kinematic" in final_policy:
        scale, gain = kinematic._scale_gain(policy)
        policy["tcn_kinematic"] = dict(final_policy["tcn_kinematic"], scale=scale, gain=gain)
    return policy


def _displacement_scale(policy, method):
    entry = policy.get("fixed_policy", policy)["methods"][method]
    return np.asarray(entry["scale"], dtype=np.float64)[:, 0]


def _features(anchor, absolute, relative, state, scale):
    neural = np.stack((absolute[..., 0] - anchor[..., 0], relative[..., 0] - anchor[..., 0]), axis=-1)
    neural = np.tanh(neural / scale[None, :, None])
    quality = 2. * np.clip(state[..., 0], 0., 1.) - 1.
    variability = np.tanh(state[..., 1] - np.log(2.))
    trend = np.tanh(state[..., 2])
    return np.concatenate((neural, neural * quality[..., None], neural * variability[..., None],
                           neural * trend[..., None]), axis=-1)


def _examples(episodes, policy, method):
    scale = _displacement_scale(policy, method)
    examples = []
    for site, targets, anchor, neural in episodes:
        absolute, relative = neural[method]
        state = targets["state"]
        forecast = _base_prediction(policy, method, anchor, absolute, relative, targets)
        x = _features(anchor, absolute, relative, state, scale)
        examples.append((site, x, targets["y"][..., 0] - forecast[..., 0], targets["mask"]))
    return examples


def _fit_head(training, lead, scale, ridge):
    x = np.concatenate([features[mask[:, lead], lead] for _, features, _, mask in training])
    y = np.concatenate([r[mask[:, lead], lead] for _, _, r, mask in training]) / scale
    count = [int(mask[:, lead].sum()) for _, _, _, mask in training]
    weight = np.repeat(1. / (len(count) * np.asarray(count)), count)
    penalty = np.eye(x.shape[1]) * ridge
    coef = np.zeros(x.shape[1])
    for _ in range(8):
        residual = y - x @ coef
        robust = weight * np.minimum(1., .5 / np.maximum(np.abs(residual), 1e-12))
        weighted_x = x * robust[:, None]
        coef = np.linalg.solve(x.T @ weighted_x + penalty, weighted_x.T @ y)
    return coef


def _offset(x, scale, coef):
    return MAX_ADJUSTMENT * scale * np.tanh((x @ coef) / MAX_ADJUSTMENT)


def _scores(examples, lead, scale, coefficients):
    scores = []
    for _, features, residual, mask in examples:
        keep = mask[:, lead]
        x, y = features[keep, lead], residual[keep, lead]
        errors = np.abs(y[:, None] - _offset(x, scale, coefficients.T))
        scores.append(np.stack((errors.mean(axis=0), np.quantile(errors, .95, axis=0)), axis=-1))
    return np.stack(scores)


def fit(episodes, policy):
    """Fit and select per-method heads with grouped held-out development predictions."""
    episodes = tuple(sorted(episodes, key=lambda episode: episode[0]))
    sites, methods = fixed._validate_episodes(episodes)
    if len(sites) < 2 * GROUP_COUNT:
        raise ValueError("This cross-validation requires at least eight development sites")
    for _, targets, anchor, _ in episodes:
        if targets.get("state") is None:
            raise ValueError("Development residuals require aligned causal observation features")
        adaptive._check_state(targets["state"], anchor.shape)
    groups = [episodes[i::GROUP_COUNT] for i in range(GROUP_COUNT)]
    scores = {method: [] for method in methods}
    for i, held_out in enumerate(groups):
        training = [episode for j, other in enumerate(groups) if j != i for episode in other]
        baseline = _fold_policy(training, policy)
        for method in methods:
            scale = _displacement_scale(baseline, method)
            train = _examples(training, baseline, method)
            valid = _examples(held_out, baseline, method)
            by_lead = []
            for lead in range(3):
                coefficients = np.stack([np.zeros(train[0][1].shape[-1]), *(
                    _fit_head(train, lead, scale[lead], ridge) for ridge in RIDGE_STRENGTHS
                )])
                by_lead.append(_scores(valid, lead, scale[lead], coefficients))
            scores[method].append(np.stack(by_lead, axis=1))

    selections = {}
    for method in methods:
        scale = _displacement_scale(policy, method)
        train = _examples(episodes, policy, method)
        site_mean = np.concatenate(scores[method]).mean(axis=0)
        group_mean = np.stack([x.mean(axis=0) for x in scores[method]])
        baseline = site_mean[:, :1]
        grouped_baseline = group_mean[:, :, :1]
        wins = (group_mean[..., 0] < grouped_baseline[..., 0]).sum(axis=0)
        passed = ((site_mean[..., 0] < (1. - MIN_MAE_GAIN) * baseline[..., 0])
                  & (site_mean[..., 1] <= baseline[..., 1]) & (2 * wins >= GROUP_COUNT)
                  & (group_mean[..., 1] <= (1. + MAX_GROUP_P95_RISE) * grouped_baseline[..., 1]).all(axis=0))
        passed[:, 0] = True
        selected = np.argmin(np.where(passed, site_mean[..., 0], np.inf), axis=1)
        leads = []
        for lead, index in enumerate(selected):
            ridge = None if index == 0 else RIDGE_STRENGTHS[index - 1]
            coef = None if ridge is None else _fit_head(train, lead, scale[lead], ridge).tolist()
            leads.append(dict(scale=float(scale[lead]), ridge=ridge, coefficients=coef,
                              baseline_mae=float(site_mean[lead, 0, 0]), mae=float(site_mean[lead, index, 0]),
                              baseline_p95ae=float(site_mean[lead, 0, 1]), p95ae=float(site_mean[lead, index, 1]),
                              groups_improved=int(wins[lead, index])))
        selections[method] = leads
    return dict(schema="photo_zero_shot_dev_residual_v1", fitted_from="development_validation_only",
                validation_groups=[[site for site, *_ in group] for group in groups],
                minimum_relative_mae_gain=MIN_MAE_GAIN, max_group_relative_p95ae_rise=MAX_GROUP_P95_RISE,
                methods=selections)


def predict(fitted, method, base, anchor, absolute, relative, state):
    """Apply the locked displacement heads. A rejected head reproduces its baseline."""
    entries = fitted["methods"][method]
    if all(entry["coefficients"] is None for entry in entries):
        return base
    adaptive._check_state(state, anchor.shape)
    scale = np.asarray([entry["scale"] for entry in entries])
    x = _features(anchor, absolute, relative, state, scale)
    result = base.copy()
    for lead, entry in enumerate(entries):
        if entry["coefficients"] is not None:
            result[:, lead, 0] += _offset(x[:, lead], scale[lead], np.asarray(entry["coefficients"]))
    return result
