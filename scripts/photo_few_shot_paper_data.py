"""Released Table 4 coordinates for the separately prepared unseen-site splits."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import evaluate_photo_paper_external as paper
from landslide_sota.data.robust_v2_forecast import _nearest_future_index
from photo_external_cutoff import development_cutoff_view
from run_photo_window_transfer import PAPER_DATASET_SHA256, SOURCE_ORDER, load_tensor, sha256


@dataclass(frozen=True)
class DevelopmentContext:
    development_view: SimpleNamespace
    registered: object
    pooled: object
    normalization: object
    lookback_minutes: float
    unknown_domain: int


def development_context(development_dataset: Path) -> DevelopmentContext:
    """Reuse the authentic development fit, retaining only its inference metadata."""
    if sha256(development_dataset) != PAPER_DATASET_SHA256:
        raise ValueError("Original Table 4 development tensor required for paper few-shot evaluation")
    development = load_tensor(development_dataset)
    if {case["source_id"] for case in development["cases"]} != set(SOURCE_ORDER):
        raise ValueError("Original-model normalization requires all eight registered training sites")
    view, registered, lookback = paper.development_view(development)
    pooled = paper.pinn.benchmark.fit_joint_forecast_normalization(
        development, "joint_all_sources", development["splits"]["joint_all_sources"]["train"],
        paper.HORIZONS, source_aware=False,
    )
    context = SimpleNamespace(
        input_features=view.input_features,
        input_feature_names=tuple(view.input_feature_names),
        is_v6_dual_pool=view.is_v6_dual_pool,
        source_spatial_metadata=view.source_spatial_metadata,
    )
    return DevelopmentContext(context, registered, pooled, paper.append_unseen_context({}, registered, pooled),
                              lookback, len(registered.source_to_domain))


def load_model(method, state, context, device):
    """Restore all registered checkpoint parameters before appending the frozen unknown domain."""
    model = paper.restore_model(method, state, context.registered, context.development_view,
                                context.lookback_minutes, torch.device(device))
    paper.append_unseen_context({method: model}, context.registered, context.pooled)
    return model.eval()


def make_external_view(raw_dataset, context):
    """Build the canonical original-feature view once over the exact-origin cohort."""
    source_ids = [case["source_id"] for case in raw_dataset["cases"]]
    if len(source_ids) != len(set(source_ids)) or set(source_ids) & set(SOURCE_ORDER):
        raise ValueError("Paper few-shot evaluation requires distinct sites held out of all eight source domains")
    dataset, _ = development_cutoff_view(raw_dataset)
    ids = paper.external.canonical(dataset, dataset["splits"]["external_sites"]["test"])
    norm = replace(context.normalization, source_to_domain={
        i: context.unknown_domain for i in range(len(dataset["cases"]))
    })
    view = paper.make_view(dataset, ids, norm, "test")
    if tuple(view.input_feature_names) != context.development_view.input_feature_names:
        raise ValueError("External feature order differs from the original paper checkpoint")
    paper.external_context(view, context.development_view)
    # The original model wrapper applies its own clipping after the physical
    # displacement anchor has been retained for decoding.
    view.clip_normalized_inputs = False
    return view


def _matched_targets(view, ids, mask, horizons, cutoff):
    """Check the prepared mask, target timing and physical labels in native row coordinates."""
    source_ids = view.samples["source_index"][ids]
    if not np.all(source_ids == source_ids[0]):
        raise ValueError("Each prepared partition must contain exactly one held-out site")
    source = int(source_ids[0])
    case = view.dataset["cases"][source]
    times = np.asarray(case["timestamps_ns"], dtype=np.int64)
    ends = view.samples["end_index"][ids]
    points = view.samples["point_id"][ids]
    targets = np.full((*mask.shape, 3), np.nan, dtype=np.float32)
    for k, nominal in enumerate(paper.HORIZONS):
        eligible = mask[:, k]
        active_ends = ends[eligible]
        rows, inverse = np.unique(active_ends, return_inverse=True)
        targets_at_row = np.array([
            _nearest_future_index(times, int(row), nominal, case["native_cadence_min"],
                                  view.horizon_tolerance_factor, view.horizon_tolerance_min_minutes)[0]
            for row in rows
        ], dtype=np.int64)
        if np.any(targets_at_row <= rows):
            raise ValueError("A prepared label has no future matching acquisition")
        label_rows = targets_at_row[inverse]
        elapsed = (times[label_rows] - times[active_ends]) / 60e9
        np.testing.assert_allclose(horizons[eligible, k], elapsed, rtol=1e-6, atol=1e-5)
        if cutoff is not None:
            first_nominal = np.searchsorted(times, times[active_ends] + round(nominal * 60e9))
            if (np.any(first_nominal == len(times)) or np.any(times[np.maximum(first_nominal, label_rows)] > cutoff)):
                raise ValueError("A calibration label had not been released at its cutoff")
        targets[eligible, k] = case["raw"][label_rows, points[eligible], :3]
    return source, times[ends], targets


class PreparedPaperDataset(torch.utils.data.Dataset):
    """Translate saved split IDs into official model items without leaking new labels."""

    def __init__(self, view, positions, ids, masks, horizons, *, issued_clock=None):
        self.view = view
        self.positions = positions
        self.indices = ids
        self.target_validity_mask = masks
        self.actual_horizons = horizons
        self.issued_clock = issued_clock

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        features, elapsed, target, raw_mask, horizon, domain = self.view[int(self.positions[index])]
        if self.issued_clock is not None:
            cadence_column, dt_column, cadence, first_dt, first_in_segment = self.issued_clock
            features[:, cadence_column] = cadence
            if first_in_segment[index]:
                features[0, dt_column] = first_dt
        mask = self.target_validity_mask[index]
        if np.any(mask & ~raw_mask):
            raise ValueError(f"An eligible label is absent from the original data view for sample {self.indices[index]}")
        if not np.array_equal(mask, raw_mask):
            target = np.where(mask[:, None], target, np.float32(0))
        return features, elapsed, target, mask, self.actual_horizons[index], domain


def _issued_clock(view, source, ids, first_issue_ns):
    """Replace archives' full-record cadence features with a known-prefix estimate."""
    case = view.dataset["cases"][source]
    clock = np.asarray(case["timestamps_ns"], dtype=np.int64)
    diffs = np.diff(clock[:np.searchsorted(clock, first_issue_ns, side="right")])
    if not len(diffs) or np.any(diffs <= 0):
        raise ValueError("Cannot estimate cadence from the acquisitions available at the first issue")
    cadence = np.float32(np.median(diffs) / 60e9)
    columns = [view.input_feature_names.index(name) for name in ("native_cadence_min", "dt_minutes")]
    extra = np.asarray(columns) - 3
    values = ((cadence - view.extra_median[extra]) / view.extra_scale[extra]
              if view.normalize_extra_features else np.repeat(cadence, 2))
    segments = np.asarray(case["segment_ids"])
    starts = view.samples["start_index"][ids]
    first = (starts == 0) | (segments[starts] != segments[np.maximum(starts - 1, 0)])
    return (*columns, *values, first)


def make_dataset(external_view, arrays, *, role="test", audit=None, nominal_leads=False):
    """Preserve the recorded window order and labels, with the released training mask."""
    if role not in {"calibration", "test"} or audit is None:
        raise ValueError("A prepared calibration/test role and its split audit are required")
    ids = np.asarray(arrays["ids"], dtype=np.int64)
    mask = np.asarray(arrays["mask"], dtype=np.bool_)
    horizons = np.asarray(arrays["h"], dtype=np.float32)
    if (ids.ndim != 1 or not len(ids) or mask.shape != (len(ids), len(paper.HORIZONS))
            or horizons.shape != mask.shape or not mask.any(axis=1).all()
            or len(np.unique(ids)) != len(ids)):
        raise ValueError("Invalid indices, masks or lead times in the prepared split")
    available = external_view.indices
    if np.any(np.diff(available) <= 0):
        raise ValueError("The original external window index is not canonical")
    positions = np.searchsorted(available, ids)
    if np.any(positions == len(available)) or not np.array_equal(available[positions], ids):
        raise ValueError("Prepared window IDs do not match the canonical external archive")
    if np.any(mask & ~external_view.target_validity_mask[positions]):
        raise ValueError("Prepared labels exceed the canonical matcher validity")

    origin_policy = audit.get("test_origin_policy")
    full_period = role == "test" and origin_policy == "all_valid_origins"
    sampled_validation = role == "test" and origin_policy == "sampled_development_validation"
    if sampled_validation and (
        external_view.split != "val" or not getattr(external_view, "photo_development_validation_replay", False)
        or audit.get("source_partition") != "development_validation_cells_only"
    ):
        raise ValueError("Sampled development replay requires the canonical validation view")
    if sampled_validation:
        np.testing.assert_array_equal(mask, external_view.target_validity_mask[positions])
    cutoff = (None if full_period or sampled_validation
              else round(datetime.fromisoformat(audit["calibration_cutoff_utc"]).timestamp() * 1e9))
    source, issues, physical = _matched_targets(
        external_view, ids, mask, horizons, cutoff if role == "calibration" else None,
    )
    expected = np.array(arrays["y"], dtype=np.float64, copy=True)
    view = external_view
    if role == "calibration":
        if np.any(issues >= cutoff) or not np.isnan(expected[~mask]).all():
            raise ValueError("Calibration features or labels cross the recorded cutoff")
        profile = audit["normalization_profile"]
        if profile is not None:
            expected[..., :2] *= profile["divisor"]
            expected[..., 0] += profile["center_mm"]
        # The official feature pipeline is unchanged. Its historical training
        # view may only dereference targets from rows already observed at cutoff.
        view = copy(external_view)
        view.target_rows_by_source = dict(external_view.target_rows_by_source)
        official_rows = view.target_rows_by_source[source]
        clock = view.dataset["cases"][source]["timestamps_ns"]
        view.target_rows_by_source[source] = {row for row in official_rows if clock[row] <= cutoff}
        np.testing.assert_array_equal(horizons[~mask], np.broadcast_to(np.asarray(paper.HORIZONS), horizons.shape)[~mask])
        np.testing.assert_allclose(physical[mask], expected[mask], rtol=1e-6, atol=2e-5)
    else:
        if full_period:
            local = external_view.samples["source_index"][available] == source
            np.testing.assert_array_equal(ids, available[local])
            np.testing.assert_array_equal(mask, external_view.target_validity_mask[local])
        elif cutoff is not None and np.any(issues <= cutoff):
            raise ValueError("An external test issue is at or before the calibration cutoff")
        np.testing.assert_array_equal(physical[mask], expected[mask])
    issued_clock = None
    if nominal_leads:
        first_issue = (audit["first_issue_ns"] if sampled_validation
                       else round(datetime.fromisoformat(audit["first_issue_utc"]).timestamp() * 1e9))
        if np.any(issues < first_issue):
            raise ValueError("Requested forecast precedes the audited first issue")
        issued_clock = _issued_clock(view, source, ids, first_issue)
    return PreparedPaperDataset(view, positions, ids, mask, horizons, issued_clock=issued_clock)


def make_loader(dataset, *, batch_size=512, num_workers=0, pin_memory=False):
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        collate_fn=paper.pinn.benchmark.robust_forecast_collate, pin_memory=pin_memory,
    )
