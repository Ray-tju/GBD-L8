"""Chronological dev-only episodes for validating few-shot adaptation policies."""

from pathlib import Path

import numpy as np

from audit_photo_linear_trend import ols_displacement
from evaluate_photo_local_transfer import physical_targets
import photo_few_shot_data as few_shot
from photo_window_coordinates import make_contexts
import run_photo_window_transfer as window
from train_robust_v2_forecast import train_global_context_point_support


def verify_fold_checkpoints(directory):
    """Return the verified backbone checkpoint and SHA per held site and method."""
    directory = Path(directory)
    protocol = directory / "protocol.json"
    config = window.read(protocol)
    protocol_sha = window.sha256(protocol)
    sites = set(window.SOURCE_ORDER)
    methods = set(window.METHODS)
    if (config["dataset_sha256"] != window.PAPER_DATASET_SHA256
            or config["external_sites_used"] is not False
            or set(config["sites"]) != sites or set(config["models"]) != methods
            or tuple(config["features"]) != tuple(window.FEATURES)):
        raise ValueError("Expected the archived development-only window-transfer protocol")
    checkpoints, checksums = {}, {}
    for site in window.SOURCE_ORDER:
        checkpoints[site], checksums[site] = {}, {}
        for method in window.METHODS:
            folder = directory / window.slug(method) / site
            model = folder / "model.pt"
            entry = window.read(folder / "scores.json")
            digest = window.sha256(model)
            if (set(entry["donors"]) != sites - {site} or len(entry["donors"]) != len(sites) - 1
                    or entry["protocol_sha256"] != protocol_sha or entry["checkpoint_sha256"] != digest):
                raise ValueError(f"Invalid leave-one-site-out checkpoint provenance: {model}")
            checkpoints[site][method] = model
            checksums[site][method] = digest
    return checkpoints, checksums


def _sample_origins(issue, mask, cells_per_issue, rng):
    """Cap radar cells per origin and retain every available origin/horizon."""
    active = np.flatnonzero(mask.any(axis=1))
    clocks = issue[active]
    order = np.argsort(clocks, kind="stable")
    stops = np.flatnonzero(np.diff(clocks[order])) + 1
    selected = []
    for group in np.split(active[order], stops):
        if len(group) <= cells_per_issue:
            selected.extend(group)
            continue
        order = rng.permutation(group)
        draw = order[:cells_per_issue]
        for lead in range(mask.shape[1]):
            if mask[draw, lead].any() or not mask[group, lead].any():
                continue
            missing = order[mask[order, lead]][0]
            # Preserve the represented horizons when replacing a cell.
            protected = (mask[draw] & (mask[draw].sum(axis=0) == 1)).any(axis=1)
            replaceable = np.flatnonzero(~protected)
            if not len(replaceable):
                replaceable = np.flatnonzero((~mask[draw] | mask[missing]).all(axis=1))
            if not len(replaceable):
                raise ValueError("Radar-cell cap cannot retain all usable horizons")
            draw[replaceable[-1]] = missing
        selected.extend(draw)
    keep = np.sort(np.asarray(selected, dtype=np.int64))
    for lead in range(mask.shape[1]):
        np.testing.assert_array_equal(np.unique(issue[keep][mask[keep, lead]]),
                                      np.unique(issue[mask[:, lead]]))
    return keep


def _subset(batch, phase_mask, rng, cells_per_issue):
    rows = _sample_origins(batch["forecast_origin_time_ns"], phase_mask, cells_per_issue, rng)
    result = {key: values[rows] for key, values in batch.items() if key != "prediction"}
    result["target_mask"] = phase_mask[rows]
    return result


def iter_episodes(dataset, reference=None, cells_per_issue=32, calibration_hours=4., seed=20261206):
    """Yield one fixed calibration and later validation episode per development site.

    Tuple fields are site, training arrays, training clocks, test arrays,
    physical-mm calibration and test OLS anchors, and JSON-ready split audit.
    The training targets use the station affine transform. Test targets remain
    in raw physical units. When reference is omitted, each site's reference uses
    only the seven donor stations' training cells.
    """
    dataset = Path(dataset)
    dataset_sha = window.sha256(dataset)
    if dataset_sha != window.PAPER_DATASET_SHA256:
        raise ValueError("Expected the locked contribution of the eight development sites")
    if cells_per_issue < len(window.HORIZONS):
        raise ValueError("The radar-cell limit must allow one cell per horizon")
    data = window.load_tensor(dataset)
    cases = {case["source_id"]: case for case in data["cases"]}
    if set(cases) != set(window.SOURCE_ORDER):
        raise ValueError("Expected exactly the eight registered development sources")
    source_scales = {}
    if reference is None:
        train_ids = data["splits"]["joint_all_sources"]["train"]
        support = train_global_context_point_support(data, train_ids)
        source_scales = {
            case["source_id"]: few_shot._prefix_profile(case, 1., support[i])["observed_scale_mm"]
            for i, case in enumerate(data["cases"])
        }
    contexts = make_contexts(data, training=False)
    observed = set()
    for site, batch in window.iter_sites(data, "joint_all_sources", "val"):
        observed.add(site)
        case = cases[site]
        calibration, holdout, audit = few_shot._split(data, case, batch, calibration_hours, 0.)
        rng = np.random.default_rng([seed, window.SOURCE_ORDER.index(site)])
        support = _subset(batch, calibration, rng, cells_per_issue)
        test = _subset(batch, holdout, rng, cells_per_issue)

        # The external adaptation pipeline fills unreleased lead slots with their
        # nominal horizon so a forecast's shared state cannot see a matched clock
        # that arrives only after the calibration cutoff.
        support["target"] = np.where(support["target_mask"], support["target"], np.nan)
        support["actual_horizon"] = np.where(support["target_mask"], support["actual_horizon"],
                                             few_shot.NOMINAL_HORIZONS)
        physical_train = physical_targets(case, support)
        physical_test = physical_targets(case, test)
        if np.intersect1d(support["sample_index"], test["sample_index"]).size:
            raise RuntimeError(f"{site} calibration and held-out IDs overlap")
        if support["forecast_origin_time_ns"].max() >= test["forecast_origin_time_ns"].min():
            raise RuntimeError(f"{site} calibration and held-out origins overlap")

        ref = reference if reference is not None else float(np.median(
            [source_scales[other] for other in window.SOURCE_ORDER if other != site]
        ))
        profile = few_shot._prefix_profile(case, ref)
        train_arrays = few_shot._coordinates(data, case, support, contexts[site], profile)
        test_arrays = few_shot._coordinates(data, case, test, contexts[site], profile)
        train_arrays["y"] = few_shot._normalize(physical_train, profile).astype(np.float32)
        test_arrays["y"] = physical_test
        test_arrays["issue_ns"] = test["forecast_origin_time_ns"]
        train_anchor = ols_displacement(data, train_arrays["ids"], train_arrays["h"])
        test_anchor = ols_displacement(data, test_arrays["ids"], test_arrays["h"])
        for arrays, anchor in ((train_arrays, train_anchor), (test_arrays, test_anchor)):
            mask = arrays["mask"]
            if not np.isfinite(arrays["y"][mask]).all() or not np.isfinite(anchor[mask]).all():
                raise ValueError(f"{site} has nonfinite targets or OLS forecasts in the selected split")
        audit.update(
            dataset_sha256=dataset_sha,
            source_partition="development_validation_cells_only",
            radar_cells_per_origin_cap=cells_per_issue,
            radar_sampling_seed=seed,
            normalization_profile=profile,
            normalization_reference_donors=[other for other in window.SOURCE_ORDER if other != site]
            if reference is None else None,
            calibration_selected_windows=int(len(train_arrays["ids"])),
            test_selected_windows=int(len(test_arrays["ids"])),
            calibration_selected_windows_by_horizon=train_arrays["mask"].sum(axis=0).tolist(),
            test_selected_windows_by_horizon=test_arrays["mask"].sum(axis=0).tolist(),
        )
        yield (site, train_arrays, support["forecast_origin_time_ns"], test_arrays,
               train_anchor, test_anchor, audit)
    if observed != set(window.SOURCE_ORDER):
        raise ValueError(f"Missing development validation sites: {sorted(set(window.SOURCE_ORDER) - observed)}")

