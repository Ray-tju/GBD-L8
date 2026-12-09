"""Calibration-only adaptation and residual forecasting for the original paper models."""

from pathlib import Path

import numpy as np

import photo_few_shot_paper_anchors as known
import photo_few_shot_paper_context_adapt as context_adapt
import photo_few_shot_paper_data as native
import photo_few_shot_paper_residual as residual
from photo_few_shot_data import restore_predictions
import run_photo_window_transfer as window


MAX_CELLS_PER_ORIGIN = 64
SEED = 42
LEADS = tuple(int(h) for h in window.HORIZONS)
CHANNELS = ("D", "V", "C")


def balanced_support(arrays, issues):
    """Keep a fixed cell budget per early acquisition without dropping a scored lead."""
    issues = np.asarray(issues)
    mask = arrays["mask"]
    rng = np.random.default_rng(SEED)
    selected = []
    for time in np.unique(issues):
        candidates = np.flatnonzero(issues == time)
        required = [rng.choice(group) for k in range(mask.shape[1])
                    if len(group := candidates[mask[candidates, k]])]
        required = np.unique(required).astype(np.int64)
        remaining = np.setdiff1d(candidates, required, assume_unique=True)
        take = min(len(remaining), MAX_CELLS_PER_ORIGIN - len(required))
        selected.extend(required.tolist())
        selected.extend(rng.choice(remaining, take, replace=False).tolist())
    rows = np.array(sorted(selected))
    return {k: a[rows] for k, a in arrays.items()}, issues[rows]


def origin_errors(values, labels, issue, valid):
    _, group = np.unique(issue[valid], return_inverse=True)
    return np.bincount(group, weights=np.abs(values[valid] - labels[valid])) / np.bincount(group)


def choose_anchors(candidates, support, issues):
    """Choose shared causal anchors only when their gains repeat across early time blocks."""
    truth, mask = support["y"], support["mask"]
    defaults = ("weighted_history", "physics",
                "development_history" if "development_history" in candidates else "persistence")
    records = []
    rules = {}
    for k, lead in enumerate(LEADS):
        for c, channel in enumerate(CHANNELS):
            baseline = defaults[c]
            valid = mask[:, k]
            errors = {name: origin_errors(a[:, k, c], truth[:, k, c], issues, valid)
                      for name, a in candidates.items()}
            comparator = errors[baseline]
            # Pairs are ordered by time. A replacement needs at least a 3%
            # overall gain and improvement in at least two contiguous blocks.
            blocks = np.array_split(np.arange(len(comparator)), 3)
            scores = {name: float(loss.mean()) for name, loss in errors.items()}
            allowed = [name for name, loss in errors.items()
                       if scores[name] < .97 * scores[baseline]
                       and sum(bool(len(block) and loss[block].mean() < comparator[block].mean())
                               for block in blocks) >= 2]
            # Across the eight development validation sites, choosing D
            # anchors on the early period made later D and its tail worse.
            chosen = baseline if channel == "D" else min(allowed, key=scores.get, default=baseline)
            rules[str(lead), channel] = chosen
            records.append(dict(horizon_minutes=lead, channel=channel, anchor=chosen,
                                default_anchor=baseline, origins=len(comparator), calibration_mae=scores,
                                policy="fixed_development_validated" if channel == "D" else "calibration_time_blocks"))
    return rules, records


def apply_anchors(candidates, rules):
    result = np.empty_like(candidates["physics"], dtype=np.float64)
    for k, lead in enumerate(LEADS):
        for c, channel in enumerate(CHANNELS):
            result[:, k, c] = candidates[rules[str(lead), channel]][:, k, c]
    return result


def frozen_support(site, pairs, view, arrays, audit, context, workers, *, nominal_leads):
    from photo_few_shot_paper_runner import ForecastPair, evaluate_pairs

    dataset = native.make_dataset(view, arrays, role="calibration", audit=audit, nominal_leads=nominal_leads)
    physical = dict(arrays, y=restore_predictions(arrays["y"], audit["normalization_profile"]))
    refs = {name: ForecastPair(pair.model, pair.model, pair.device) for name, pair in pairs.items()}
    predictions = evaluate_pairs(site, refs, dataset, physical, context.normalization, workers,
                                 nominal_leads=nominal_leads)
    return {name: output[0] for name, output in predictions.items()}, physical


def context_evidence(reference, alternative, support, issue):
    """Measure normalized MAE ratios for two frozen inference contexts on early labels."""
    ratios = {}
    for method in reference:
        ratios[method] = {}
        for c, channel in enumerate(CHANNELS):
            by_lead = []
            for k in range(len(LEADS)):
                keep = support["mask"][:, k]
                y = support["y"][:, k, c]
                base = origin_errors(reference[method][:, k, c], y, issue, keep)
                alt = origin_errors(alternative[method][:, k, c], y, issue, keep)
                by_lead.append(float(alt.mean() / max(float(base.mean()), 1e-6)))
            ratios[method][channel] = float(np.mean(by_lead))
    mean_d = float(np.mean([r["D"] for r in ratios.values()]))
    overall = float(np.mean([value for by_metric in ratios.values() for value in by_metric.values()]))
    return bool(mean_d < .97 and overall < .99), dict(method_ratios=ratios, mean_displacement=mean_d, mean_all=overall)


def run_site(args, site, states, raw, external_view, context, train, train_issues, test, audit, pairs, estimates,
             devices, output, source_sha):
    from photo_few_shot_paper_runner import ForecastPair, adapt_site, evaluate_pairs

    support, issue = balanced_support(train, train_issues)
    nominal = args.paper_prospective
    frozen, physical = frozen_support(site, pairs, external_view, support, audit, context, args.paper_num_workers,
                                     nominal_leads=nominal)
    print(f"[{site}] comparing paper normalization on {len(issue):,} released support windows", flush=True)
    alternate, context_info = context_adapt.site_context(context, raw, site, audit)
    alternate_view = native.make_external_view(raw, alternate)
    alternate_pairs = {}
    for i, method in enumerate(window.METHODS):
        device = devices[i % len(devices)]
        model = native.load_model(method, states[method], alternate, device)
        alternate_pairs[method] = ForecastPair(model, model, device)
    alternative, _ = frozen_support(site, alternate_pairs, alternate_view, support, audit, alternate,
                                    args.paper_num_workers, nominal_leads=nominal)
    selected, evidence = context_evidence(frozen, alternative, physical, issue)
    del alternate_pairs
    if selected:
        print(f"[{site}] early support favors station-history normalization", flush=True)
        models, updates = adapt_site(site, states, alternate, alternate_view, train, train_issues, devices,
                                    output / "station_context", source_sha, audit, nominal_leads=nominal)
        test_view = native.make_dataset(alternate_view, test, role="test", audit=audit, nominal_leads=nominal)
        context_predictions = evaluate_pairs(site, models, test_view, test, alternate.normalization,
                                             args.paper_num_workers, nominal_leads=nominal)
        frozen = alternative
    else:
        print(f"[{site}] keeping the development-pooled original normalization", flush=True)
        context_predictions, updates = estimates, {}
    del alternate_view

    support_leads = dict(support, h=known.requested_leads(support)) if nominal else support
    test_leads = dict(test, h=known.requested_leads(test)) if nominal else test
    support_candidates, support_features = known.build_anchors(raw, site, support_leads, audit, history_root=args.paper_history_fit)
    test_candidates, test_features = known.build_anchors(raw, site, test_leads, audit, history_root=args.paper_history_fit)
    if support_candidates.keys() != test_candidates.keys():
        raise ValueError("The calibration and evaluation anchor families differ")
    rules, anchor_audit = choose_anchors(support_candidates, physical, issue)
    anchor_support = apply_anchors(support_candidates, rules)
    anchor_test = apply_anchors(test_candidates, rules)
    location = output / "residual_heads" / site
    location.mkdir(parents=True, exist_ok=False)
    # Match the fitted correction, covariates and calibration budget. The
    # network-disagreement column is zero when both inputs are the anchor.
    history_parameters = residual.fit(physical["y"], physical["mask"], issue, anchor_support, anchor_support,
                                      features=support_features)
    history_path = location / "history_only.json"
    window.save_json(history_path, history_parameters)
    history_only = residual.predict(history_parameters, anchor_test, anchor_test, features=test_features)
    final, residual_audit = {}, {}
    for method in window.METHODS:
        # Frozen forecasts are used here so the inner residual checks do not
        # reuse labels embedded in head-updated predictions.
        parameters = residual.fit(physical["y"], physical["mask"], issue, anchor_support, frozen[method],
                                  features=support_features)
        path = location / f"{window.slug(method)}.json"
        window.save_json(path, parameters)
        final[method] = residual.predict(parameters, anchor_test, context_predictions[method][0], features=test_features)
        residual_audit[method] = dict(path=str(path.relative_to(output)), sha256=window.sha256(path))
    audit = dict(
        calibration_sampled_windows=len(issue), calibration_origins=len(np.unique(issue)),
        normalization=dict(selected=selected, calibration_evidence=evidence, candidate=context_info),
        context_head_updates=updates, anchor_selection=anchor_audit, residual_heads=residual_audit,
        history_only=dict(path=str(history_path.relative_to(output)), sha256=window.sha256(history_path)),
        training_inputs="Frozen original forecasts and causal history anchors; released early labels only.",
    )
    controls = {"Persistence": test_candidates["persistence"], "Physics-Kinematic": test_candidates["physics"],
                "Linear-Trend": test_candidates["linear"]}
    return anchor_test, history_only, {m: v[1] for m, v in context_predictions.items()}, final, audit, controls

