"""Select bounded, method-specific neural corrections on development sites."""

import numpy as np


INPUT_MODES = ("absolute", "issue_relative")
GAINS = np.asarray((.05, .10, .20, .35, .50, .70, 1.00))
SCALE_FLOORS = np.asarray((.05, .002, .01))
SCALE_QUANTILE = .90


def _check_forecasts(anchor, forecasts):
    if anchor.ndim != 3 or anchor.shape[1:] != (3, 3) or not np.isfinite(anchor).all():
        raise ValueError("Expected finite history forecasts by window, lead and channel")
    if any(values.shape != anchor.shape or not np.isfinite(values).all() for values in forecasts):
        raise ValueError("Neural forecasts must be finite and aligned with the history forecast")


def _disagreement(anchor, network, scale):
    return scale * np.tanh((network - anchor) / scale)


def _validate_episodes(episodes):
    if not episodes:
        raise ValueError("Development validation episodes are required")
    names = tuple(episodes[0][3])
    sites = [site for site, _, _, _ in episodes]
    if not names or len(sites) != len(set(sites)):
        raise ValueError("Expected at least one forecast method and unique development sites")
    for _, selected, anchor, outputs in episodes:
        if set(outputs) != set(names) or any(len(pair) != 2 for pair in outputs.values()):
            raise ValueError("The same methods and both input coordinates are required on every development site")
        _check_forecasts(anchor, (values for pair in outputs.values() for values in pair))
        mask, target = selected["mask"], selected["y"]
        if (mask.dtype != np.bool_ or mask.shape != anchor.shape[:2] or target.shape != anchor.shape
                or not mask.any(axis=0).all() or not np.isfinite(target[mask]).all()):
            raise ValueError("Expected finite development targets with valid windows for every lead")
    return sites, names


def fit(episodes):
    """Fit a fixed policy using equal weight per development validation site."""
    episodes = tuple(episodes)
    sites, methods = _validate_episodes(episodes)
    scale = np.empty((3, 3))
    for lead in range(3):
        errors = []
        for _, selected, anchor, _ in episodes:
            keep = selected["mask"][:, lead]
            errors.append(np.quantile(np.abs(anchor[keep, lead] - selected["y"][keep, lead]),
                                      SCALE_QUANTILE, axis=0))
        scale[lead] = np.maximum(np.median(errors, axis=0), SCALE_FLOORS)

    fitted = {}
    for method in methods:
        gain = np.empty((3, 3))
        source = np.empty((3, 3), dtype="<U14")
        settings = ("history_only", "final", "direct_absolute", "direct_relative")
        validation = {name: np.empty((3, 3)) for name in settings}
        site_wins = np.empty((3, 3), dtype=int)
        for lead, channel in np.ndindex(3, 3):
            candidate_mae = np.empty((len(sites), len(INPUT_MODES), len(GAINS)))
            history_mae = np.empty(len(sites))
            direct_mae = np.empty((len(sites), len(INPUT_MODES)))
            for index, (_, selected, anchor, outputs) in enumerate(episodes):
                keep = selected["mask"][:, lead]
                y = selected["y"][keep, lead, channel]
                base = anchor[keep, lead, channel]
                history_mae[index] = np.mean(np.abs(base - y))
                for mode, native in enumerate(outputs[method]):
                    network = native[keep, lead, channel]
                    direct_mae[index, mode] = np.mean(np.abs(network - y))
                    residual = _disagreement(base, network, scale[lead, channel])
                    prediction = base[:, None] + residual[:, None] * GAINS
                    if channel == 2:
                        prediction = np.clip(prediction, 0., 1.)
                    candidate_mae[index, mode] = np.abs(prediction - y[:, None]).mean(axis=0)
            macro = candidate_mae.mean(axis=0)
            mode, choice = np.unravel_index(np.argmin(macro), macro.shape)
            source[lead, channel] = INPUT_MODES[mode]
            gain[lead, channel] = GAINS[choice]
            validation["history_only"][lead, channel] = history_mae.mean()
            validation["final"][lead, channel] = macro[mode, choice]
            validation["direct_absolute"][lead, channel], validation["direct_relative"][lead, channel] = direct_mae.mean(axis=0)
            site_wins[lead, channel] = np.count_nonzero(candidate_mae[:, mode, choice] < history_mae)
        fitted[method] = dict(gain=gain.tolist(), source=source.tolist(), scale=scale.tolist(),
                              validation_mae={name: array.tolist() for name, array in validation.items()},
                              validation_sites_better_than_history=site_wins.tolist())

    return dict(schema="photo_zero_shot_network_policy_v1", development_sites=sites,
                validation_aggregation="equal_site_mae_per_lead_channel",
                correction_scale_quantile=SCALE_QUANTILE, gain_candidates=GAINS.tolist(),
                minimum_network_gain=float(GAINS[0]), test_labels_used_for_selection=False,
                forecast_horizons_minutes=[20, 60, 120], channels=["D", "V", "C"], methods=fitted)


def predict(policy, method, anchor, absolute, relative):
    """Apply the locked correction to prospective forecasts in physical units."""
    _check_forecasts(anchor, (absolute, relative))
    entry = policy["methods"][method]
    source = np.asarray(entry["source"])
    network = np.where(source == INPUT_MODES[0], absolute, relative)
    forecast = anchor + np.asarray(entry["gain"]) * _disagreement(anchor, network, np.asarray(entry["scale"]))
    forecast[..., 2] = np.clip(forecast[..., 2], 0., 1.)
    return forecast
