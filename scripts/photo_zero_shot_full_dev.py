"""Replay all scoreable development validation origins for zero-shot policy fitting."""

import hashlib
from pathlib import Path

import numpy as np

from evaluate_photo_local_transfer import physical_targets
from photo_few_shot_data import _coordinates, _prefix_profile
from photo_few_shot_dev import _subset
from photo_paper_latent_dev_data import make_dev_view
from photo_zero_shot_full_cohort import _utc
import run_photo_window_transfer as window
from train_robust_v2_forecast import train_global_context_point_support


SAMPLING_SEED = 20261206


def iter_full_replay(dataset, context, *, cells_per_issue=32):
    """Yield a sampled validation batch at every available site issue and lead."""
    dataset = Path(dataset)
    digest = window.sha256(dataset)
    if digest != window.PAPER_DATASET_SHA256:
        raise ValueError("Expected the original eight-site development tensor")
    if cells_per_issue < len(window.HORIZONS):
        raise ValueError("The radar-cell limit must allow at least one cell per forecast horizon")

    data = window.load_tensor(dataset)
    cases = {case["source_id"]: case for case in data["cases"]}
    if set(cases) != set(window.SOURCE_ORDER):
        raise ValueError("Expected exactly the eight registered development sites")
    view = make_dev_view(data, context)
    view.photo_development_validation_replay = True
    train_ids = data["splits"]["joint_all_sources"]["train"]
    support = train_global_context_point_support(data, train_ids)
    source_scales = {
        case["source_id"]: _prefix_profile(case, 1., support[i])["observed_scale_mm"]
        for i, case in enumerate(data["cases"])
    }
    history_contexts = window.make_contexts(data, training=False)
    seen = set()
    for site, batch in window.iter_sites(data, "joint_all_sources", "val"):
        seen.add(site)
        canonical_mask = batch["target_mask"]
        if not len(canonical_mask) or not canonical_mask.any(axis=0).all():
            raise ValueError(f"{site} has no scoreable development validation windows at every horizon")
        rng = np.random.default_rng([SAMPLING_SEED, window.SOURCE_ORDER.index(site)])
        sampled = _subset(batch, canonical_mask, rng, cells_per_issue)
        ids = sampled["sample_index"]
        issue = sampled["forecast_origin_time_ns"]
        mask = sampled["target_mask"]
        _, origin_counts = np.unique(issue, return_counts=True)
        if origin_counts.max() > cells_per_issue:
            raise RuntimeError(f"{site} exceeded the development validation radar-cell cap")
        first_issue = int(batch["forecast_origin_time_ns"].min())
        donors = [other for other in window.SOURCE_ORDER if other != site]
        profile = _prefix_profile(cases[site], float(np.median([source_scales[other] for other in donors])))
        if profile["calibration_end_ns"] > first_issue:
            profile = None  # The complete prefix was unavailable at the first validation issue.

        selected = _coordinates(data, cases[site], sampled, history_contexts[site], profile)
        selected["y"] = physical_targets(cases[site], sampled)
        selected["issue_ns"] = issue
        if not np.isfinite(selected["y"][mask]).all():
            raise ValueError(f"{site} has nonfinite labels in the sampled development validation windows")
        audit = dict(
            dataset_sha256=digest, source_partition="development_validation_cells_only",
            test_origin_policy="sampled_development_validation",
            normalization_profile=profile,
            normalization_reference_donors=donors if profile is not None else [],
            first_issue_ns=first_issue, first_issue_utc=_utc(first_issue),
            earliest_test_issue_utc=_utc(issue.min()), last_issue_utc=_utc(issue.max()),
            radar_cells_per_origin_cap=cells_per_issue, radar_sampling_seed=SAMPLING_SEED,
            canonical_validation_windows=int(len(canonical_mask)),
            canonical_validation_windows_by_horizon=canonical_mask.sum(axis=0).tolist(),
            test_windows=int(len(ids)), test_windows_by_horizon=mask.sum(axis=0).tolist(),
            test_origins_by_horizon=[int(len(np.unique(issue[valid]))) for valid in mask.T],
            test_ids_sha256={
                str(int(lead)): hashlib.sha256(ids[mask[:, i]].astype("<i8").tobytes()).hexdigest()
                for i, lead in enumerate(window.HORIZONS)
            },
        )
        yield site, view, None, None, selected, audit

    if seen != set(window.SOURCE_ORDER):
        raise ValueError(f"Missing development validation sites: {sorted(set(window.SOURCE_ORDER) - seen)}")
