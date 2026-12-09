"""Fit small, bounded forecast corrections on released calibration labels only."""

import numpy as np


SCHEMA = "photo_paper_calibration_residual_v1"
RIDGE_VARIANTS = (.15, .60, 2.0)
MIN_ORIGINS = 10
MAX_CELLS_PER_ORIGIN = 96
BLOCKS = 4
SCALE_FLOOR = (.05, .002, .005)  # D (mm), V (mm/min), coherence.
CORRECTION_CAP = .50  # Relative to the typical calibration anchor error.
HUBER_BETA = .35


def _inputs(anchors, paper_forecasts, features):
    anchors = np.asarray(anchors, dtype=np.float64)
    paper_forecasts = np.asarray(paper_forecasts, dtype=np.float64)
    if anchors.ndim != 3 or anchors.shape[-1] != len(SCALE_FLOOR) or paper_forecasts.shape != anchors.shape:
        raise ValueError("Expected matching physical forecast arrays (sample, horizon, D/V/C)")
    if features is None:
        return anchors, paper_forecasts, None, 0
    features = np.asarray(features, dtype=np.float64)
    if features.ndim not in (3, 4) or features.shape[:2] != anchors.shape[:2]:
        raise ValueError("Expected causal features (sample, horizon, feature) or (sample, horizon, channel, feature)")
    if features.ndim == 4 and features.shape[2] != anchors.shape[2]:
        raise ValueError("Channel-specific causal features must match D/V/C")
    return anchors, paper_forecasts, features, features.shape[-1]


def _slice_features(features, lead, channel):
    if features is None:
        return None
    return features[:, lead] if features.ndim == 3 else features[:, lead, channel]


def _balanced_sample(rows, issues):
    """Return a deterministic sample with bounded cell count and equal weight per origin."""
    clocks, inverse = np.unique(issues[rows], return_inverse=True)
    sampled = []
    for index in range(len(clocks)):
        group = rows[inverse == index]
        keep = min(len(group), MAX_CELLS_PER_ORIGIN)
        cells = np.linspace(0, len(group) - 1, keep, dtype=np.int64)
        sampled.append(group[cells])
    return np.concatenate(sampled) if sampled else np.empty(0, dtype=np.int64)


def _origin_weights(issues):
    _, index, count = np.unique(issues, return_inverse=True, return_counts=True)
    return 1.0 / count[index] / len(count)


def _median_per_origin(values, issues):
    return np.array([np.median(values[issues == origin]) for origin in np.unique(issues)])


def _design(delta, extra, delta_scale, center, spread):
    columns = [np.ones(len(delta)), np.tanh(delta / delta_scale)]
    if extra is not None and extra.shape[1]:
        filled = np.where(np.isfinite(extra), extra, center)
        columns.append(np.tanh((filled - center) / spread))
    return np.column_stack(columns)


def _estimate(error, delta, extra, issues, floor, ridge):
    scale = max(floor, float(np.median(_median_per_origin(np.abs(error), issues))))
    delta_scale = max(scale, float(np.median(_median_per_origin(np.abs(delta), issues))))
    if extra is None or not extra.shape[1]:
        center, spread = np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    else:
        stats = []
        for column in extra.T:
            finite = column[np.isfinite(column)]
            low, mid, high = np.quantile(finite, (.10, .50, .90)) if len(finite) else (0., 0., 0.)
            stats.append((mid, max(float(high - low) / 2., 1e-8)))
        center, spread = np.asarray(stats).T
    design = _design(delta, extra, delta_scale, center, spread)
    unit_error = error / scale
    prior = np.full(design.shape[1], 4. * ridge)
    prior[:2] = (2. * ridge, ridge)
    penalty = np.diag(prior)
    base_weights = _origin_weights(issues)
    coefficients = np.zeros(design.shape[1])
    for _ in range(12):
        weight = base_weights / np.maximum(HUBER_BETA, np.abs(unit_error - design @ coefficients))
        lhs = design.T @ (design * weight[:, None]) + penalty
        rhs = design.T @ (weight * unit_error)
        coefficients = np.linalg.solve(lhs, rhs)
        # An accepted model can learn to attenuate an unreliable paper
        # prediction, while the retained neural contribution has fixed sign.
        if coefficients[1] < 0.:
            active = np.arange(len(coefficients)) != 1
            coefficients[1] = 0.
            coefficients[active] = np.linalg.solve(lhs[np.ix_(active, active)], rhs[active])
    coefficients[0] = np.clip(coefficients[0], -.5, .5)
    coefficients[1] = min(coefficients[1], 1.)
    return dict(scale=scale, delta_scale=delta_scale, center=center.tolist(), spread=spread.tolist(),
                coefficients=coefficients.tolist())


def _correction(delta, extra, fit):
    design = _design(delta, extra, fit["delta_scale"], np.asarray(fit["center"]), np.asarray(fit["spread"]))
    raw = design @ np.asarray(fit["coefficients"])
    # A smooth cap prevents outlying disagreements creating large extrapolations.
    return fit["scale"] * CORRECTION_CAP * np.tanh(raw / CORRECTION_CAP)


def _apply(anchor, delta, extra, fit, channel):
    prediction = anchor + _correction(delta, extra, fit)
    return np.clip(prediction, 0., 1.) if channel == 2 else prediction


def _score(truth, prediction, issues):
    return float(_origin_weights(issues) @ np.abs(truth - prediction))


def _select(y, anchor, delta, extra, issues, channel, variants):
    clocks = np.unique(issues)
    floor = SCALE_FLOOR[channel]
    if len(clocks) < MIN_ORIGINS:
        return {"active": False, "reason": "fewer than ten usable calibration origins"}
    blocks = np.array_split(clocks, BLOCKS)
    candidate_audit = []
    for ridge in variants:
        base, revised, counts = [], [], []
        for clock in blocks:
            valid = np.isin(issues, clock)
            train = ~valid
            train_features = None if extra is None else extra[train]
            valid_features = None if extra is None else extra[valid]
            coefficients = _estimate(y[train] - anchor[train], delta[train], train_features,
                                     issues[train], floor, ridge)
            predicted = _apply(anchor[valid], delta[valid], valid_features, coefficients, channel)
            base.append(_score(y[valid], anchor[valid], issues[valid]))
            revised.append(_score(y[valid], predicted, issues[valid]))
            counts.append(len(clock))
        b = float(np.average(base, weights=counts))
        q = float(np.average(revised, weights=counts))
        wins = int(np.sum(np.asarray(revised) < np.asarray(base)))
        max_block_regression = max((a - b0) / max(b0, floor) for a, b0 in zip(revised, base))
        accepted = (q < b - .01 * max(b, floor) and wins >= 3 and max_block_regression <= .05)
        candidate_audit.append(dict(ridge=ridge, anchor_mae=b, corrected_mae=q, blocks_improved=wins,
                                    max_block_relative_regression=max_block_regression, accepted=accepted))
    passing = [candidate for candidate in candidate_audit if candidate["accepted"]]
    record = dict(active=bool(passing), blocked_candidates=candidate_audit)
    if passing:
        best = min(passing, key=lambda row: (row["corrected_mae"], -row["ridge"]))
        record.update(_estimate(y - anchor, delta, extra, issues, floor, best["ridge"]), ridge=best["ridge"])
    else:
        record["reason"] = "no candidate passed the calibration block guard"
    return record


def fit(y, mask, issues, anchors, paper_forecasts, *, features=None, variants=RIDGE_VARIANTS):
    """Fit using early released labels and frozen paper forecasts for those same rows.

    The guard evaluates contiguous-origin blocks within the calibration set. It
    measures support stability at the final calibration cutoff. Nearby blocks
    can share histories, so their scores are diagnostic rather than an
    independent performance estimate.
    """
    anchors, paper, features, count = _inputs(anchors, paper_forecasts, features)
    y = np.asarray(y, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    issues = np.asarray(issues)
    variants = tuple(float(value) for value in variants)
    if y.shape != anchors.shape or mask.shape != y.shape[:2] or issues.shape != (len(y),):
        raise ValueError("Calibration labels, clocks and masks must align with forecasts")
    if issues.dtype.kind not in "iu" or not variants or not all(np.isfinite(v) and v > 0 for v in variants):
        raise ValueError("Expected acquisition timestamp integers and positive ridge strengths")
    output = []
    for lead in range(y.shape[1]):
        lead_models = []
        for channel in range(y.shape[2]):
            truth, base, network = y[:, lead, channel], anchors[:, lead, channel], paper[:, lead, channel]
            valid = mask[:, lead] & np.isfinite(truth) & np.isfinite(base) & np.isfinite(network)
            rows = _balanced_sample(np.flatnonzero(valid), issues)
            causal = _slice_features(features, lead, channel)
            local = None if causal is None else causal[rows]
            entry = _select(truth[rows], base[rows], network[rows] - base[rows], local, issues[rows], channel, variants)
            entry.update(released_windows=int(valid.sum()), sampled_windows=int(len(rows)),
                         origins=int(len(np.unique(issues[rows]))))
            lead_models.append(entry)
        output.append(lead_models)
    return dict(schema=SCHEMA, feature_count=count, models=output, selection_uses_test_labels=False,
                block_count=BLOCKS, sample_cap_per_origin=MAX_CELLS_PER_ORIGIN, max_correction_units=CORRECTION_CAP,
                selection_rule="Contiguous calibration-origin blocks, equal weight per origin, guarded shrink to anchor")


def predict(model, anchors, paper_forecasts, *, features=None):
    """Apply a frozen calibration fit without accessing observations or targets."""
    anchors, paper, features, count = _inputs(anchors, paper_forecasts, features)
    if (model["schema"] != SCHEMA or model["feature_count"] != count or len(model["models"]) != anchors.shape[1]
            or any(len(lead) != anchors.shape[2] for lead in model["models"])):
        raise ValueError("Residual model and forecast features do not match")
    forecast = anchors.copy()
    for lead, lead_models in enumerate(model["models"]):
        for channel, record in enumerate(lead_models):
            if not record["active"]:
                continue
            anchor = anchors[:, lead, channel]
            network = paper[:, lead, channel]
            apply = np.isfinite(anchor) & np.isfinite(network)
            extra = _slice_features(features, lead, channel)
            local = None if extra is None else extra[apply]
            forecast[apply, lead, channel] = _apply(anchor[apply], network[apply] - anchor[apply], local, record, channel)
    return forecast

