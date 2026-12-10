"""Assemble every scoreable external origin with the original target matching."""

from datetime import datetime, timezone
import hashlib

import numpy as np

from evaluate_photo_local_transfer import physical_targets
from photo_few_shot_data import _coordinates, _prefix_profile
import run_photo_window_transfer as window


def _utc(ns):
    return datetime.fromtimestamp(int(ns) / 1e9, timezone.utc).isoformat()


def iter_sites(view, dataset_sha256, reference_scale_mm):
    """Yield full-period test windows from a harmonized, test-only external view."""
    data = view.dataset
    cases = {str(case["source_id"]): case for case in data["cases"]}
    for site, batch in window.iter_sites(data, "external_sites", "test"):
        ids = batch["sample_index"]
        issue = batch["forecast_origin_time_ns"]
        mask = batch["target_mask"]
        if not len(ids) or not mask.any(axis=0).all():
            raise ValueError(f"{site} needs scoreable windows for every forecast horizon")

        case = cases[site]
        profile = _prefix_profile(case, reference_scale_mm)
        history = window.make_contexts({**data, "cases": [case]}, training=False)[site]
        test = _coordinates(data, case, batch, history, profile)
        test["y"] = physical_targets(case, batch)
        test["issue_ns"] = issue
        test_ids = {str(int(h)): hashlib.sha256(ids[mask[:, i]].astype("<i8").tobytes()).hexdigest()
                    for i, h in enumerate(window.HORIZONS)}
        audit = dict(
            dataset_sha256=dataset_sha256, normalization_profile=profile,
            test_origin_policy="all_valid_origins", first_issue_utc=_utc(issue.min()),
            earliest_test_issue_utc=_utc(issue.min()), last_issue_utc=_utc(issue.max()),
            test_windows=len(ids), test_windows_by_horizon=mask.sum(axis=0).tolist(),
            test_origins_by_horizon=[len(np.unique(issue[valid])) for valid in mask.T],
            test_ids_sha256=test_ids,
        )
        yield site, view, test, audit
