"""Build fixed chronological development-validation episodes for paper-model adapters."""

from dataclasses import replace

import numpy as np

import evaluate_photo_paper_external as paper
import photo_few_shot_dev as episodes
import run_photo_window_transfer as window


def make_dev_view(data, context):
    """Match the external model's unknown-site context on registered validation rows."""
    norm = replace(context.normalization, source_to_domain={
        i: context.unknown_domain for i in range(len(data["cases"]))
    })
    indices = np.sort(paper.external.canonical(data, data["splits"]["joint_all_sources"]["val"]))
    view = paper.make_view(data, indices, norm, "val")
    if tuple(view.input_feature_names) != context.development_view.input_feature_names:
        raise ValueError("Development replay feature order differs from the paper checkpoint")
    paper.external_context(view, context.development_view)
    view.clip_normalized_inputs = False
    return view


def iter_replay(dataset, context, *, cells_per_issue=32, calibration_hours=4.0, seed=20261206):
    """Yield site, view, calibration, clocks, later validation, and audit.

    Each site supplies an early support set and later validation labels. This
    checks the adapter on registered validation cells under a masked site
    context. All eight sites contributed to the frozen checkpoint's training.
    """
    if window.sha256(dataset) != window.PAPER_DATASET_SHA256:
        raise ValueError("Expected the original eight-site development tensor")
    view = make_dev_view(window.load_tensor(dataset), context)
    for site, train, clocks, later, _, _, audit in episodes.iter_episodes(
        dataset, cells_per_issue=cells_per_issue, calibration_hours=calibration_hours, seed=seed,
    ):
        yield site, view, train, clocks, later, audit
