"""Calibrate TCN-PINN from issue-time backtests of causal trend experts."""

import numpy as np

from photo_zero_shot_dev_residual import _displacement_scale
from photo_zero_shot_network_policy import _validate_episodes
from photo_zero_shot_pinn_motion import ANCHOR, LEADS, METHOD, _motion_threshold, _validate_references


GROUP_COUNT = 4
MAX_SHIFT = 1.
MIN_MAE_GAIN = .002
MAX_P95_RISE = .002
MAX_GROUP_P95_RISE = .03
MAX_REGIME_RISE = (.02, .03)
MIN_REGIME_WINDOWS = 20
STRENGTHS = (.35, .70)
# Extrapolators differ by how sharply absolute hindcast error selects them and
# by whether the observed signed hindcast bias is partially carried forward.
PROFILES = ((1.5, 0.), (1.5, .50), (4., .50))
RULES = ("reference_shift", "hybrid", "supported_motion_hybrid", "signed_bias")
CANDIDATES = (("baseline", 0, 0.),) + tuple(
    (rule, profile, gain) for rule in RULES[:-1] for profile in range(len(PROFILES)) for gain in STRENGTHS
) + tuple(("signed_bias", profile, gain) for profile in (0, 2) for gain in STRENGTHS)
ADAPTIVE_RULES = ("consensus_reference", "tail_guarded_reference", "skilled_reference", "consensus_hybrid")
ADAPTIVE_CANDIDATES = CANDIDATES + tuple(
    (rule, profile, gain) for rule in RULES[:2] for profile in range(len(PROFILES)) for gain in (.20, .50, .85, 1.)
) + tuple((rule, profile, gain) for rule in ADAPTIVE_RULES for profile in range(len(PROFILES)) for gain in (.50, .75, 1.))
MIN_INCREMENTAL_MAE_GAIN = .0005
BANK_WIDTH = 24
RECENT_BLEND_CANDIDATES = tuple(
    (rule, profile, gain) for rule in RULES[:2] for profile in range(len(PROFILES)) for gain in (.70, 1.)
)


def build_hindcasts(data, site, ids, *, recent=False):
    """Build expert forecasts and prior errors at the three nominal lead times."""
    from photo_causal_hindcast_transfer import N_EXPERTS, historical_inputs

    case, = (case for case in data["cases"] if case["source_id"] == site)
    ids = np.asarray(ids)
    modes = (False, True) if recent else (False,)
    if 3 * N_EXPERTS + 3 != BANK_WIDTH:
        raise ValueError("Unexpected number of historical trend experts")
    result = np.empty((len(ids), len(LEADS), len(modes) * BANK_WIDTH), dtype=np.float32)
    for lead, nominal in enumerate(LEADS):
        if len(ids):
            # `actual` is the historical helper's design-lead argument. Use
            # nominal time even when the external dataset has irregular cadence.
            forecast_time = np.full(len(ids), nominal, dtype=np.float64)
            for index, weighted in enumerate(modes):
                features, origin_scale = historical_inputs(data, case, ids, forecast_time, nominal,
                                                            recent_weighting=weighted)
                result[:, lead, index * BANK_WIDTH:(index + 1) * BANK_WIDTH] = np.column_stack(
                    (origin_scale, features[:, :-2]))
    return result


def _proposals(base, reference, hindcast, state, threshold, correction_scale=None):
    origin = np.asarray(hindcast[..., 0], dtype=np.float64)
    scale = np.asarray(hindcast[..., 1], dtype=np.float64)
    increment, signed, absolute = np.split(np.asarray(hindcast[..., 2:-1], dtype=np.float64), 3, axis=-1)
    availability = np.sqrt(np.clip(hindcast[..., -1], 0., 1.))
    forecast = np.asarray(base[..., 0], dtype=np.float64)
    matched = np.asarray(reference[..., 0], dtype=np.float64)
    motion = np.maximum(state[..., 1], 0.) / threshold
    motion_support = motion**2 / (1. + motion**2)

    # The error floor prevents near-perfect in-window fits from making one
    # expert dominate on tiny absolute differences.
    relative_error = (absolute - absolute.min(axis=-1, keepdims=True)) / np.maximum(
        np.median(absolute, axis=-1, keepdims=True), .35)
    proposals = {}
    for profile, (temperature, bias_gain) in enumerate(PROFILES):
        weights = np.exp(-temperature * relative_error)
        weights /= weights.sum(axis=-1, keepdims=True)
        bias = (weights * np.clip(signed, -.75, .75)).sum(axis=-1)
        expert = origin + scale * ((weights * increment).sum(axis=-1) + bias_gain * availability * bias)
        skill = np.clip((absolute[..., 0] - (weights * absolute).sum(axis=-1)) / (.15 + absolute[..., 0]), 0., 1.)
        proposals[("reference_shift", profile)] = availability * (expert - matched)
        proposals[("hybrid", profile)] = availability * (expert - forecast)
        proposals[("supported_motion_hybrid", profile)] = (availability * (.20 + .80 * skill)
                                                            * (.25 + .75 * motion_support) * (expert - forecast))
        proposals[("signed_bias", profile)] = availability * scale * bias
        if correction_scale is not None:
            # Agreement requires multiple credible experts to predict similar
            # travel. Compare their spread to their typical past forecast error.
            average = (weights * increment).sum(axis=-1, keepdims=True)
            spread = np.sqrt((weights * np.square(increment - average)).sum(axis=-1))
            typical_error = .25 + (weights * absolute).sum(axis=-1)
            agreement = 1. / np.sqrt(1. + np.square(spread / typical_error))
            effective_experts = 1. / np.square(weights).sum(axis=-1)
            evidence = agreement * np.clip((effective_experts - 1.) / 2., 0., 1.)
            strength = .55 + .45 * evidence

            reference_shift = proposals[("reference_shift", profile)]
            hybrid = proposals[("hybrid", profile)]
            shift_size = np.abs(reference_shift) / correction_scale
            tail_support = 1. / np.sqrt(1. + np.square(shift_size / 2.))
            proposals[("consensus_reference", profile)] = strength * reference_shift
            proposals[("tail_guarded_reference", profile)] = strength * tail_support * reference_shift
            proposals[("skilled_reference", profile)] = (.35 + .65 * skill) * (.6 + .4 * motion_support) * reference_shift
            proposals[("consensus_hybrid", profile)] = strength * (.75 * reference_shift + .25 * hybrid)
    return proposals


def _offset(amount, strength, scale):
    limit = MAX_SHIFT * scale
    return limit * np.tanh(strength * amount / limit)


def _bank_proposals(base, reference, hindcast, state, threshold, scale, requested):
    proposals = {"uniform": _proposals(base, reference, hindcast[..., :BANK_WIDTH], state, threshold, scale)}
    if "recent" in requested or "blend" in requested:
        if hindcast.shape[-1] != 2 * BANK_WIDTH:
            raise ValueError("Recency policy requires both causal hindcast banks")
        proposals["recent"] = _proposals(base, reference, hindcast[..., BANK_WIDTH:], state, threshold, scale)
    return proposals


def _amount(proposals, bank, rule, profile, lead):
    key = (rule, profile)
    if bank == "blend":
        return .5 * (proposals["uniform"][key][:, lead] + proposals["recent"][key][:, lead])
    return proposals[bank][key][:, lead]


def _metrics(values):
    absolute = np.abs(values)
    return np.stack((absolute.mean(axis=0), np.quantile(absolute, .95, axis=0)), axis=-1)


def _site_scores(base, reference, targets, scale, threshold, candidates, adaptive):
    proposals = _bank_proposals(base, reference, targets["references"]["hindcast"], targets["state"], threshold,
                                scale if adaptive else None, {candidate[3] for candidate in candidates})
    motion = targets["state"][:, 0, 1] >= threshold
    overall, regimes = [], []
    for lead in range(len(LEADS)):
        valid = targets["mask"][:, lead]
        error = np.asarray(targets["y"][valid, lead, 0], dtype=np.float64) - base[valid, lead, 0]
        corrections = [np.zeros_like(error)]
        for rule, profile, gain, bank in candidates[1:]:
            corrections.append(_offset(_amount(proposals, bank, rule, profile, lead)[valid], gain, scale[lead]))
        deviations = error[:, None] - np.column_stack(corrections)
        overall.append(_metrics(deviations))
        cells = motion[valid]
        regimes.append(np.stack([_metrics(deviations[cells == active]) if (cells == active).sum() >= MIN_REGIME_WINDOWS
                                 else np.full((len(candidates), 2), np.nan) for active in (False, True)]))
    return np.stack(overall), np.stack(regimes)


def _validate_hindcasts(episodes, recent):
    for site, targets, anchor, _ in episodes:
        values = targets.get("references", {}).get("hindcast")
        if (values is None or values.ndim != 3 or values.shape[:2] != anchor.shape[:2]
                or values.shape[-1] not in (BANK_WIDTH, 2 * BANK_WIDTH) or not np.isfinite(values).all()
                or (recent and values.shape[-1] != 2 * BANK_WIDTH)
                or (values[..., 1::BANK_WIDTH] <= 0.).any() or (values[..., BANK_WIDTH - 1::BANK_WIDTH] < 0.).any()
                or (values[..., BANK_WIDTH - 1::BANK_WIDTH] > 1.).any()):
            raise ValueError(f"Missing or invalid causal hindcasts for {site}")


def _incremental_comparison(macro, grouped, regime_macro, counts, accepted, benchmark_count):
    best = np.argmin(np.where(accepted[:, :benchmark_count], macro[:, :benchmark_count, 0], np.inf), axis=1)
    leads = np.arange(len(LEADS))
    benchmark = macro[leads, best][:, None, :]
    benchmark_grouped = grouped[:, leads, best][:, :, None, :]
    benchmark_regime = regime_macro[leads, :, best][:, :, None, :]
    wins = (grouped[..., 0] < benchmark_grouped[..., 0]).sum(axis=0)
    regime_guard = ((regime_macro <= benchmark_regime * (1. + np.asarray(MAX_REGIME_RISE)))
                    | (counts < 2)).all(axis=(1, 3))
    improved = ((macro[..., 0] < (1. - MIN_INCREMENTAL_MAE_GAIN) * benchmark[..., 0])
                & (macro[..., 1] <= (1. + MAX_P95_RISE) * benchmark[..., 1])
                & (grouped[..., 1] <= (1. + MAX_GROUP_P95_RISE) * benchmark_grouped[..., 1]).all(axis=0)
                & (2 * wins >= GROUP_COUNT) & regime_guard)
    return best, wins, improved


def fit(episodes, policy, *, adaptive=False, recent=False):
    """Select only on development folds replayed without their scoring sites."""
    from photo_zero_shot_joint_base import fit_motion_replay, replay_motion

    episodes = tuple(sorted(episodes, key=lambda episode: episode[0]))
    sites, methods = _validate_episodes(episodes)
    if METHOD not in methods or len(sites) < 2 * GROUP_COUNT:
        raise ValueError("TCN-PINN and at least eight development sites are required")
    _validate_references(episodes)
    if recent and not adaptive:
        raise ValueError("Recency calibration requires the adaptive hindcast comparator")
    _validate_hindcasts(episodes, recent)
    uniform = ADAPTIVE_CANDIDATES if adaptive else CANDIDATES
    tests = tuple((*candidate, "uniform") for candidate in uniform)
    if recent:
        tests += tuple((*candidate, "recent") for candidate in uniform[1:])
        tests += tuple((*candidate, "blend") for candidate in RECENT_BLEND_CANDIDATES)
    groups = [episodes[index::GROUP_COUNT] for index in range(GROUP_COUNT)]
    metrics, grouped, regimes = [], [], []
    for index, held in enumerate(groups):
        training = [episode for j, group in enumerate(groups) if j != index for episode in group]
        fold = fit_motion_replay(training, policy)
        scale = _displacement_scale(fold, METHOD)
        threshold = _motion_threshold(training)
        sites_in_group = []
        for _, targets, anchor, neural in held:
            histories = {ANCHOR: anchor, **targets["references"]}
            base, reference = replay_motion(fold, policy, METHOD, histories, neural, targets)
            score, regime = _site_scores(base, reference, targets, scale, threshold, tests, adaptive)
            sites_in_group.append(score)
            regimes.append(regime)
        metrics.extend(sites_in_group)
        grouped.append(np.mean(sites_in_group, axis=0))

    macro = np.mean(metrics, axis=0)
    grouped = np.stack(grouped)
    wins = (grouped[..., 0] < grouped[:, :, :1, 0]).sum(axis=0)
    regimes = np.stack(regimes)
    counts = np.isfinite(regimes).sum(axis=0)
    regime_macro = np.divide(np.nansum(regimes, axis=0), counts, out=np.full_like(regimes[0], np.nan), where=counts > 0)
    regime_guard = ((regime_macro <= regime_macro[:, :, :1] * (1. + np.asarray(MAX_REGIME_RISE)))
                    | (counts < 2)).all(axis=(1, 3))
    accepted = ((macro[..., 0] < (1. - MIN_MAE_GAIN) * macro[:, :1, 0])
                & (macro[..., 1] <= (1. + MAX_P95_RISE) * macro[:, :1, 1])
                & (grouped[..., 1] <= (1. + MAX_GROUP_P95_RISE) * grouped[:, :, :1, 1]).all(axis=0)
                & (2 * wins >= GROUP_COUNT) & regime_guard)
    accepted[:, 0] = True
    if adaptive:
        # A larger grid must improve on the original selection as well as the
        # underlying PINN. Assess both comparisons in the same held-out folds.
        original = len(CANDIDATES)
        original_selected, incremental_wins, improved = _incremental_comparison(
            macro, grouped, regime_macro, counts, accepted, original)
        accepted[:, original:len(uniform)] &= improved[:, original:len(uniform)]
    if recent:
        adaptive_selected, recent_wins, recent_improved = _incremental_comparison(
            macro, grouped, regime_macro, counts, accepted, len(uniform))
        accepted[:, len(uniform):] &= recent_improved[:, len(uniform):]
    selected = np.argmin(np.where(accepted, macro[..., 0], np.inf), axis=1)

    scale = _displacement_scale(policy, METHOD)
    leads = []
    for lead, chosen in enumerate(selected):
        candidates = []
        for index, (rule, profile, gain, bank) in enumerate(tests):
            motion_groups = {}
            for regime, name in enumerate(("lower_motion", "higher_motion")):
                if counts[lead, regime, index, 0]:
                    mae, p95 = regime_macro[lead, regime, index]
                    motion_groups[name] = dict(sites=int(counts[lead, regime, index, 0]), mae=float(mae), p95ae=float(p95))
            candidates.append(dict(rule=rule, profile=profile, strength=gain, mae=float(macro[lead, index, 0]),
                                   p95ae=float(macro[lead, index, 1]), accepted=bool(accepted[lead, index]),
                                   groups_improved=int(wins[lead, index]), motion_groups=motion_groups))
            if recent:
                candidates[-1]["hindcast_bank"] = bank
        leads.append(dict(candidates[chosen], scale=float(scale[lead]), baseline_mae=float(macro[lead, 0, 0]),
                          baseline_p95ae=float(macro[lead, 0, 1]), candidates=candidates))
        if adaptive:
            contender = candidates[original_selected[lead]]
            leads[-1].update(original_hindcast=contender, groups_improved_vs_original=int(incremental_wins[lead, chosen]))
        if recent:
            leads[-1].update(adaptive_hindcast=candidates[adaptive_selected[lead]],
                             groups_improved_vs_adaptive=int(recent_wins[lead, chosen]))
    result = dict(schema="photo_zero_shot_pinn_hindcast_v1", method=METHOD, leads=leads, external_labels_used=False,
                  nominal_leads_minutes=LEADS.tolist(), motion_threshold=_motion_threshold(episodes),
                  profiles=[dict(inverse_temperature=temperature, signed_bias_gain=bias) for temperature, bias in PROFILES],
                  validation_groups=[[site for site, *_ in group] for group in groups],
                  selection="equal-site held-out development MAE with P95AE and motion-regime guards",
                  minimum_relative_mae_gain=MIN_MAE_GAIN, maximum_relative_p95ae_rise=MAX_P95_RISE,
                  maximum_group_relative_p95ae_rise=MAX_GROUP_P95_RISE,
                  maximum_regime_relative_mae_rise=MAX_REGIME_RISE[0],
                  maximum_regime_relative_p95ae_rise=MAX_REGIME_RISE[1], maximum_displacement_error_scales=MAX_SHIFT)
    if adaptive:
        result.update(schema="photo_zero_shot_pinn_hindcast_v2", adaptive=True,
                      minimum_relative_mae_gain_vs_original=MIN_INCREMENTAL_MAE_GAIN)
    if recent:
        result.update(schema="photo_zero_shot_pinn_hindcast_v3", recent=True, recent_half_life_fraction=.5,
                      minimum_relative_mae_gain_vs_adaptive=MIN_INCREMENTAL_MAE_GAIN)
    return result


def predict(fitted, base, matched_reference, histories, state):
    """Apply the locked correction only where an issue-time hindcast exists."""
    entries = fitted["leads"]
    if all(entry["rule"] == "baseline" for entry in entries):
        return base
    hindcast = histories["hindcast"]
    adaptive_scale = (np.asarray([entry["scale"] for entry in entries])
                      if any(entry["rule"] in ADAPTIVE_RULES for entry in entries) else None)
    proposals = _bank_proposals(base, matched_reference, hindcast, state, fitted["motion_threshold"], adaptive_scale,
                                {entry.get("hindcast_bank", "uniform") for entry in entries})
    result = base.copy()
    for lead, entry in enumerate(entries):
        if entry["rule"] != "baseline":
            amount = _amount(proposals, entry.get("hindcast_bank", "uniform"), entry["rule"], entry["profile"], lead)
            result[:, lead, 0] += _offset(amount, entry["strength"], entry["scale"])
    return result
