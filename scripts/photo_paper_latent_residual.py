"""Calibrate a bounded forecast residual from frozen network features and local history."""

import numpy as np


SCHEMA = "photo_frozen_latent_residual_v1"
SCALE_FLOOR = (.05, .002, .005)  # D (mm), V (mm/min), C (unitless).
PCA_COMPONENTS = 10
MIN_FIT_ORIGINS = 6
BLOCKS = 4
HUBER_DELTA = .65
MAX_CORRECTION = 1.50  # In units of the typical calibrated error.


def _inputs(anchors, features, latent, scale):
    anchors = np.asarray(anchors, dtype=np.float64)
    features = np.asarray(features, dtype=np.float64)
    if anchors.ndim != 3 or anchors.shape[-1] != 3 or not np.isfinite(anchors).all():
        raise ValueError("Expected finite physical anchors of shape (window, lead, D/V/C)")
    shape = anchors.shape[:2]
    if features.ndim != 3 or features.shape[:2] != shape or not np.isfinite(features).all():
        raise ValueError("Expected finite shared history features of shape (window, lead, feature)")

    by_channel = (None, None, None)
    if latent is not None:
        if isinstance(latent, tuple) and len(latent) == 3:
            by_channel = tuple(np.asarray(x, dtype=np.float64) for x in latent)
        else:
            latent = np.asarray(latent, dtype=np.float64)
            if latent.ndim == 3:
                by_channel = (latent, latent, latent)
            elif latent.ndim == 4 and latent.shape[2] == 3:
                by_channel = tuple(latent[:, :, c] for c in range(3))
            else:
                raise ValueError("Expected one latent per lead or per lead and channel")
        if any(x.ndim != 3 or x.shape[:2] != shape or not x.shape[-1] or not np.isfinite(x).all()
               for x in by_channel):
            raise ValueError("Network features must be finite and aligned with the anchors")

    scales = (None, None, None)
    if scale is not None:
        scale = np.asarray(scale, dtype=np.float64)
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Causal residual scales must be finite and positive")
        if scale.shape == shape:
            scales = (scale, None, None)
        elif scale.shape == anchors.shape:
            scales = tuple(scale[:, :, c] for c in range(3))
        else:
            raise ValueError("Expected physical scales per lead or per lead and channel")
    return anchors, features, by_channel, scales


def _origin_weights(issues):
    _, groups, counts = np.unique(issues, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[groups])


def _center_by_origin(values, issues):
    centered = values.copy()
    if len(issues):
        ordered = np.argsort(issues, kind="stable")
        cuts = np.flatnonzero(issues[ordered[1:]] != issues[ordered[:-1]]) + 1
        for rows in np.split(ordered, cuts):
            centered[rows] -= np.median(values[rows], axis=0)
    return centered


def center_spatial_displacement(prediction, anchors, issue):
    """Remove the common forecast displacement correction at every issue and lead.

    Call after assembling all cells at each issue. Centering uses forecasts
    and their anchors, so predictions do not depend on targets or validity.
    """
    output = np.array(prediction, dtype=np.float64, copy=True)
    anchors = np.asarray(anchors, dtype=np.float64)
    issues = np.asarray(issue)
    if (output.ndim != 3 or output.shape[-1] != 3 or output.shape != anchors.shape
            or issues.shape != (len(output),) or issues.dtype.kind not in "iu"):
        raise ValueError("Expected aligned (window, lead, D/V/C) forecasts and integer issue clocks")
    if not np.isfinite(output[:, :, 0]).all() or not np.isfinite(anchors[:, :, 0]).all():
        raise ValueError("Displacement forecasts and anchors must be finite")
    output[:, :, 0] = anchors[:, :, 0] + _center_by_origin(output[:, :, 0] - anchors[:, :, 0], issues)
    return output


def _slice(array, selector):
    return None if array is None else array[selector]


def _robust_stats(x):
    lo, middle, hi = np.quantile(x, (.10, .50, .90), axis=0)
    return middle, np.maximum((hi - lo) / 2., 1e-6)


def _local_multiplier(causal_scale, reference):
    if causal_scale is None:
        return 1.
    # Shrink the ratio to avoid treating instantaneous volatility as exact.
    return np.sqrt(np.clip(causal_scale / reference, .36, 4.))


def _project(latent, w):
    center, spread = _robust_stats(latent)
    unit = np.tanh((latent - center) / spread)
    midpoint = w @ unit
    xc = unit - midpoint
    eigenvalues, directions = np.linalg.eigh(xc.T @ (xc * w[:, None]))
    keep = np.flatnonzero(eigenvalues > 1e-6)[-PCA_COMPONENTS:][::-1]
    basis = directions[:, keep] / np.sqrt(np.maximum(eigenvalues[keep], .05))
    return dict(center=center.tolist(), spread=spread.tolist(), midpoint=midpoint.tolist(), basis=basis.tolist())


def _design(history, latent, params):
    x = np.tanh((history - params["history_center"]) / params["history_spread"])
    columns = [np.ones(len(history)), x]
    projection = params.get("projection")
    if projection is not None:
        unit = np.tanh((latent - projection["center"]) / projection["spread"])
        components = (unit - projection["midpoint"]) @ np.asarray(projection["basis"])
        columns.append(np.tanh(components / 1.5))
    return np.column_stack(columns)


def _estimate(y, anchors, history, latent, causal_scale, issues, channel, *, spatial):
    weights = _origin_weights(issues)
    center, spread = _robust_stats(history)
    scale_ref = 1. if causal_scale is None else float(np.median(causal_scale))
    local = _local_multiplier(causal_scale, scale_ref)
    delta = y - anchors
    if spatial:
        delta = _center_by_origin(delta, issues)
    origin_magnitude = [np.median(np.abs(delta / local)[issues == t]) for t in np.unique(issues)]
    error_scale = max(SCALE_FLOOR[channel], float(np.median(origin_magnitude)))
    params = dict(history_center=center.tolist(), history_spread=spread.tolist(),
                  error_scale=error_scale, scale_reference=scale_ref)
    if latent is not None:
        params["projection"] = _project(latent, weights)
    x = _design(history, latent, params)
    target = delta / (error_scale * local)
    prior = np.full(x.shape[1], .18)
    prior[0] = .10
    prior[history.shape[1] + 1:] = .28
    regularization = np.diag(prior)
    coefs = np.zeros(x.shape[1])
    for _ in range(8):
        residual = target - x @ coefs
        robust = weights * np.minimum(1., HUBER_DELTA / np.maximum(np.abs(residual), 1e-12))
        coefs = np.linalg.solve(x.T @ (x * robust[:, None]) + regularization, x.T @ (robust * target))
    params["coefficients"] = coefs.tolist()
    return params


def _prediction(anchors, features, latent, scale, params, channel):
    if params is None:
        return anchors
    raw = _design(features, latent, params) @ params["coefficients"]
    bound = params["error_scale"] * _local_multiplier(scale, params["scale_reference"])
    predicted = anchors + bound * MAX_CORRECTION * np.tanh(raw / MAX_CORRECTION)
    return np.clip(predicted, 0., 1.) if channel == 2 else predicted


def _score_blocks(values, reference, counts, minimum):
    values, reference = np.asarray(values), np.asarray(reference)
    if len(values) < 2:
        return False
    margin = reference - values
    # Require a useful mean improvement that repeats across ordered blocks.
    return bool(np.average(margin, weights=counts) >= minimum * np.average(reference, weights=counts)
                and np.count_nonzero(margin > 0.) > len(values) // 2
                and np.all(margin >= -.08 * np.maximum(reference, 1e-6)))


def _select(y, anchors, history, latent, scale, issues, channel, *, spatial):
    clocks = np.unique(issues)
    scores = {key: [] for key in ("anchor", "history", "latent")}
    counts = []
    for block in np.array_split(clocks, BLOCKS):
        if not len(block) or np.count_nonzero(clocks < block[0]) < MIN_FIT_ORIGINS:
            continue
        earlier = issues < block[0]
        valid = np.isin(issues, block)
        weights = _origin_weights(issues[valid])
        observed = y[valid]
        counts.append(len(block))
        scores["anchor"].append(float(weights @ np.abs(observed - anchors[valid])))
        for name, values in (("history", None), ("latent", latent)):
            if name == "latent" and values is None:
                continue
            model = _estimate(y[earlier], anchors[earlier], history[earlier], _slice(values, earlier),
                              _slice(scale, earlier), issues[earlier], channel, spatial=spatial)
            predicted = _prediction(anchors[valid], history[valid], _slice(values, valid), _slice(scale, valid),
                                    model, channel)
            if spatial:
                predicted = anchors[valid] + _center_by_origin(predicted - anchors[valid], issues[valid])
            scores[name].append(float(weights @ np.abs(observed - predicted)))

    history_supported = _score_blocks(scores["history"], scores["anchor"], counts, .01)
    selected = "history" if history_supported else "anchor"
    if (latent is not None and _score_blocks(scores["latent"], scores["history"], counts, .01)
            and _score_blocks(scores["latent"], scores[selected], counts, .01)):
        selected = "latent"
    model = None
    if selected != "anchor":
        model = _estimate(y, anchors, history, latent if selected == "latent" else None, scale, issues, channel,
                          spatial=spatial)
    return dict(selected=selected, parameters=model,
                origins=len(clocks), windows=len(y), validation_origins=counts, origin_block_mae=scores,
                validation_mae={k: float(np.average(v, weights=counts)) for k, v in scores.items() if v})


def fit(y, mask, issues, anchors, features, latent=None, *, residual_scale=None, spatial_residual=False):
    """Fit after the calibration cutoff using only released labels and frozen causal features."""
    anchors, features, latents, scales = _inputs(anchors, features, latent, residual_scale)
    y, mask, issues = np.asarray(y, dtype=np.float64), np.asarray(mask, dtype=bool), np.asarray(issues)
    if y.shape != anchors.shape or mask.shape != y.shape[:2] or issues.shape != (len(y),) or issues.dtype.kind not in "iu":
        raise ValueError("Expected aligned labels, mask and integer acquisition clocks")
    if not np.isfinite(y[mask]).all():
        raise ValueError("Every released label must be finite")
    by_lead = []
    for h in range(y.shape[1]):
        active = mask[:, h]
        per_channel = []
        for c, (enc, scale) in enumerate(zip(latents, scales)):
            per_channel.append(_select(y[active, h, c], anchors[active, h, c], features[active, h],
                                       None if enc is None else enc[active, h],
                                       None if scale is None else scale[active, h], issues[active], c,
                                       spatial=spatial_residual and c == 0))
        by_lead.append(per_channel)
    return dict(schema=SCHEMA, feature_count=features.shape[-1],
                latent_dims=[0 if x is None else x.shape[-1] for x in latents],
                causal_scale_channels=[s is not None for s in scales],
                spatial_displacement_residual=bool(spatial_residual),
                validation_policy="expanding origin blocks within the released calibration prefix", models=by_lead)


def predict(model, anchors, features, latent=None, *, residual_scale=None):
    """Predict in physical units. Apply optional spatial centering after assembling issue groups."""
    anchors, features, latents, scales = _inputs(anchors, features, latent, residual_scale)
    if (model["schema"] != SCHEMA or model["feature_count"] != features.shape[-1]
            or model["latent_dims"] != [0 if x is None else x.shape[-1] for x in latents]
            or model["causal_scale_channels"] != [s is not None for s in scales]
            or len(model["models"]) != anchors.shape[1]):
        raise ValueError("Residual calibration and forecast inputs are incompatible")
    output = anchors.copy()
    for h, entries in enumerate(model["models"]):
        for c, (entry, enc, scale) in enumerate(zip(entries, latents, scales)):
            selected = enc[:, h] if entry["selected"] == "latent" else None
            output[:, h, c] = _prediction(anchors[:, h, c], features[:, h], selected,
                                          None if scale is None else scale[:, h], entry["parameters"], c)
    return output
