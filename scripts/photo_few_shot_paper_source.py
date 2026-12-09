"""Resolve authenticated eight-station model files for paper-model adaptation."""

from pathlib import Path

import torch

import evaluate_photo_paper_external as paper
import run_photo_window_transfer as window
from scripts.photo_paper_release import WEIGHT_FILES


def _resolve_benchmark_weights(directory, record):
    paths = {}
    for method, (group, name) in paper.CHECKPOINTS.items():
        if "checkpoints" in record:
            expected_path = Path(record["checkpoints"][name])
        else:
            expected_path = Path(record[group]) / name
        candidates = [expected_path, directory / name, directory / "weights" / "development" / name]
        digest = record["checkpoint_sha256"][name]
        for path in candidates:
            if path.is_file() and window.sha256(path) == digest:
                paths[method] = path
                break
        else:
            # The filesystem prefix recorded at training can change on transfer
            # to another server; the original content digest remains authoritative.
            matches = [path for path in directory.rglob(name) if window.sha256(path) == digest]
            if not matches:
                raise FileNotFoundError(f"Cannot find the verified {name} recorded by {directory / 'benchmark_run.json'}")
            paths[method] = sorted(matches)[0]
    return paths


def load_checkpoints(paper_models, benchmark_run, development_dataset):
    """Verify the released Table 4 .pt files, or a recorded eight-site retrain."""
    if window.sha256(development_dataset) != window.PAPER_DATASET_SHA256:
        raise ValueError("Original-model few-shot evaluation requires the eight-station Table 4 dataset")
    if paper_models is not None:
        directory = Path(paper_models)
        if (directory / "models").is_dir():
            directory = directory / "models"
        paths = {method: directory / name for method, (name, _) in WEIGHT_FILES.items()}
        for method, path in paths.items():
            if window.sha256(path) != WEIGHT_FILES[method][1]:
                raise ValueError(f"{method}: {path} is not the original Table 4 release checkpoint")
        profile, record, original = "original_table4_release", {}, True
    else:
        directory = Path(benchmark_run)
        record = window.read(directory / "benchmark_run.json")
        if (record["quick"] or not record["registered_eight_sites"]
                or record["training_dataset_sha256"] != window.PAPER_DATASET_SHA256):
            raise ValueError("Expected an audited full benchmark trained on the eight registered sites")
        paths = _resolve_benchmark_weights(directory, record)
        profile = record["training_protocol"]["profile"]
        original = profile == "historical_retrain"
        if profile not in {"historical_retrain", "paper_documented", "paper_large_batch"}:
            raise ValueError(f"Unexpected original-model benchmark protocol {profile!r}")
    source_sha = {method: window.sha256(path) for method, path in paths.items()}
    states = {method: torch.load(path, weights_only=False, map_location="cpu") for method, path in paths.items()}
    if profile == "historical_retrain":
        paper.verify_historical_retrain(record, states)
    elif benchmark_run is not None:
        for key, value in (paper.PAPER_OPTIMIZATION | paper.RETAINED_BUDGET).items():
            if record["training_protocol"].get(key) != value:
                raise ValueError(f"Benchmark has a different paper recipe for {key}")
    if any(state["config"].get("linear_residual") or state["config"].get("dual_anchor") for state in states.values()):
        raise ValueError("Expected the original four paper model heads")
    return states, paths, dict(profile=profile, paper_release=original,
                               source_checkpoint_sha256=source_sha,
                               widths={method: int(state["config"]["d_model"]) for method, state in states.items()},
                               recorded_batch_sizes=record.get("checkpoint_batch_sizes"))

