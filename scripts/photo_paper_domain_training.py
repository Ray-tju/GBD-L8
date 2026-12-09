"""Prepare authentic development windows for shared-context adaptation."""

import hashlib
from dataclasses import replace

import numpy as np
from torch.utils.data import Dataset

import evaluate_photo_paper_external as paper
from run_photo_window_transfer import PAPER_DATASET_SHA256, SOURCE_ORDER, load_tensor, sha256


def gauge_columns(feature_names):
    """Find the local displacement level and the same-scale field median."""
    return tuple(feature_names.index(name) for name in ("displacement", "spatial_global_median_disp_norm"))


class GaugeCentered(Dataset):
    """Center absolute displacement inputs at the local issue observation."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.view = getattr(dataset, "view", dataset)
        self.indices = dataset.indices
        self.input_feature_names = tuple(self.view.input_feature_names)
        self.columns = gauge_columns(self.input_feature_names)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        features, *remaining = self.dataset[index]
        x = features.copy()
        x[:, self.columns] -= x[-1, self.columns[0]]
        return (x, *remaining)


def prepare_training_view(development_dataset, context):
    """Return a gauge-centered training view and one issue clock per row."""
    digest = sha256(development_dataset)
    if digest != PAPER_DATASET_SHA256:
        raise ValueError("Expected the original eight-site development tensor")
    data = load_tensor(development_dataset)
    cases = data["cases"]
    if len(cases) != len(SOURCE_ORDER) or {case["source_id"] for case in cases} != set(SOURCE_ORDER):
        raise ValueError("Expected all eight registered development sites")
    splits = data["splits"]["joint_all_sources"]
    train = np.asarray(splits["train"], dtype=np.int64)
    ids = paper.external.canonical(data, train)
    normalization = replace(context.normalization, source_to_domain={
        i: context.unknown_domain for i in range(len(cases))
    })
    support = paper.pinn.benchmark.train_global_context_point_support(data, train)
    view = paper.make_view(data, ids, normalization, "train", global_context_point_ids_by_source=support)
    view.clip_normalized_inputs = False
    if tuple(view.input_feature_names) != context.development_view.input_feature_names:
        raise ValueError("Development feature order differs from the released model weights")
    if not len(view):
        raise ValueError("No eligible canonical development training windows")

    samples = data["samples"]
    source_indices = samples["source_index"][view.indices]
    end_indices = samples["end_index"][view.indices]
    issues = np.empty(len(view), dtype=np.int64)
    counts = {}
    for index, case in enumerate(cases):
        rows = source_indices == index
        times = np.asarray(case["timestamps_ns"], dtype=np.int64)
        issues[rows] = times[end_indices[rows]]
        counts[case["source_id"]] = dict(windows=int(rows.sum()), origins=len(np.unique(issues[rows])))
    audit = dict(
        dataset_sha256=digest, split="joint_all_sources/train", canonical_lookback_minutes=360,
        raw_train_windows=len(train), canonical_candidates=len(ids), labeled_training_windows=len(view),
        selected_ids_sha256=hashlib.sha256(np.ascontiguousarray(view.indices, dtype="<i8")).hexdigest(),
        target_row_policy="canonical_training_origin_rows", field_support="registered_training_points",
        embedding_domain=int(context.unknown_domain), normalization="pooled_development_training_only",
        input_displacement_datum="at_each_forecast_origin", sites=counts,
    )
    return GaugeCentered(view), issues, audit
