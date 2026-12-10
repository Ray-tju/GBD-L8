"""Expose the development event boundary on an external test-only archive in memory."""
from pathlib import Path

import numpy as np

from scripts.forecast_origin_windows import RobustDatasetConfig, _make_windows


def _add_causal_sample_fields(
    samples: dict[str, np.ndarray], dataset_version: str = "V6"
) -> None:
    count = len(samples["sample_id"])
    missing = np.asarray(samples.get("missing_ratio", np.zeros(count)), dtype=np.float32)
    low_coherence = np.asarray(samples.get("low_coherence_ratio", np.zeros(count)), dtype=np.float32)
    mean_coherence = np.asarray(samples.get("mean_coherence", np.ones(count)), dtype=np.float32)
    max_gap = np.asarray(samples.get("max_gap_minutes", np.zeros(count)), dtype=np.float32)
    cadence = np.maximum(
        np.asarray(samples.get("native_cadence_min", np.ones(count)), dtype=np.float32), 1e-6
    )
    quality = np.clip(
        mean_coherence * (1.0 - missing) * (1.0 - 0.5 * low_coherence), 0.0, 1.0
    ).astype(np.float32)
    samples["quality_score"] = quality
    samples["quality_flag"] = np.where(
        (missing > 0.50) | (mean_coherence < 0.05),
        "reject",
        np.where((missing > 0.20) | (mean_coherence < 0.30), "suspect", "good"),
    ).astype(object)
    samples["quality_reject"] = samples["quality_flag"] == "reject"
    samples["quality_suspect"] = samples["quality_flag"] == "suspect"
    samples["max_gap_ratio_clipped"] = np.clip(max_gap / cadence, 0.0, 8.0).astype(np.float32)
    version_slug = str(dataset_version).strip().lower().replace(" ", "_") or "v6"
    samples["domain_role"] = np.asarray(
        [f"raw_{version_slug}_dual_pool_causal_forecast_window"] * count, dtype=object
    )
    samples["normalization_id"] = np.asarray(
        [f"raw_{version_slug}_train_only_no_full_series_point_statistics"] * count,
        dtype=object,
    )


def _event_windows(case, source, config, event_row):
    """Use the original builder on the one additional eligible origin."""
    points = np.asarray(case["field_skeleton_point_ids"], dtype=np.int64)
    local = dict(case, case_index=source, base={"event_index": event_row},
                 event_time=case.get("event_time", str(np.datetime64(int(case["event_time_ns"]), "ns"))),
                 raw=case["raw"][:event_row + 1, points], timestamps_ns=case["timestamps_ns"][:event_row + 1],
                 segment_ids=case["segment_ids"][:event_row + 1])
    cfg = RobustDatasetConfig(processed_root=Path("."), output_dir=Path("."), point_stride=1,
                              anchor_stride=event_row, row_windows=(),
                              physical_windows_minutes=(float(config["history_minutes"]),),
                              min_physical_coverage=float(config["min_physical_coverage"]),
                              binary_horizons_minutes=tuple(config["horizons_minutes"]))
    rows = _make_windows([local], cfg)
    rows["point_id"] = points[rows["point_id"]]
    finite = np.isfinite(case["raw"][event_row, rows["point_id"], :3]).all(axis=1)
    rows = {key: values[finite] for key, values in rows.items()}
    _add_causal_sample_fields(rows)
    return rows


def development_cutoff_view(archive):
    """Return (dataset, audit); append only missing candidates equal to the cutoff.

    Existing sample IDs stay stable. New event-origin windows have no future
    pre-cutoff target themselves. Their presence makes the observed event row
    an eligible target for earlier windows under the exact-origin-row rule.
    """
    samples = archive["samples"]
    splits = archive["splits"]["external_sites"]
    original = len(samples["sample_id"])
    if len(splits["train"]) or len(splits["val"]):
        raise ValueError("Cutoff harmonization requires a test-only external archive")
    np.testing.assert_array_equal(splits["test"], np.arange(original))
    if archive["config"]["anchor_stride"] != 1:
        raise ValueError("Expected the canonical all-origins external archive")
    appended = []
    next_id = original
    per_site = {}
    for source, case in enumerate(archive["cases"]):
        site = case["source_id"]
        local = np.flatnonzero(samples["source_index"] == source)
        if not len(local):
            raise ValueError(f"No existing external candidates for {site}")
        times = case["timestamps_ns"]
        ends = samples["end_index"][local]
        cutoff = int(case["event_time_ns"])
        if np.any(times[ends] > cutoff):
            raise ValueError(f"External archive contains post-cutoff origins for {site}")
        equality = np.flatnonzero(times == cutoff)
        detail = dict(original_candidates=len(local), event_acquisition_row=None, added_candidates=0)
        per_site[site] = detail
        if not len(equality) or int(equality[0]) == 0:
            continue
        event_row = int(equality[0])
        detail["event_acquisition_row"] = event_row
        present = samples["point_id"][local[ends == event_row]]
        new = _event_windows(case, source, archive["config"], event_row)
        if len(present) != len(np.unique(present)) or not np.isin(present, new["point_id"]).all():
            raise ValueError(f"Unexpected existing event-origin cells for {site}")
        missing = ~np.isin(new["point_id"], present)
        if not missing.any():
            continue
        new = {key: values[missing] for key, values in new.items()}
        count = len(new["sample_id"])
        for key in ("split", "native_split"):
            new[key][:] = "test"
        for key in ("domain_role", "normalization_id"):
            labels = np.unique(samples[key][local])
            if len(labels) != 1:
                raise ValueError(f"External {key} is ambiguous for {site}")
            new[key][:] = labels[0]
        new["sample_id"] = np.arange(next_id, next_id + count, dtype=samples["sample_id"].dtype)
        unsupported = set(samples) - set(new)
        if unsupported:
            raise ValueError(f"Cannot reconstruct extra external sample fields: {sorted(unsupported)}")
        appended.append(new)
        next_id += count
        detail["added_candidates"] = count
    audit = dict(cutoff_rule="origin <= event", original_candidates=original,
                 inclusive_candidates=next_id, added_candidates=next_id-original, sites=per_site)
    if not appended:
        return archive, audit
    extended = {k: np.concatenate([v, *(extra[k] for extra in appended)]) for k, v in samples.items()}
    new_splits = dict(archive["splits"], external_sites=dict(splits, test=np.arange(next_id, dtype=np.int64)))
    return dict(archive, samples=extended, splits=new_splits), audit
