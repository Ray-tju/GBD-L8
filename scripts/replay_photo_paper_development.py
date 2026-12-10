"""Replay the four released checkpoints on the native eight-site test partition."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from landslide_sota.site_names import translate_site_names
from scripts import evaluate_frozen_development_sites as printing
from scripts import evaluate_photo_paper_external as frozen
from scripts import export_tcn_pinn_complete_latex as tables
from scripts import run_gbd_l8_external_multigpu as output
from scripts.photo_paper_release import release_checkpoints
from scripts.release_paper_tables import DISPLACEMENT_TABLE, HORIZON_TABLE, horizon_tables
from scripts.run_photo_benchmark import PAPER_DATASET_SHA256
from scripts.run_photo_displacement_transfer import load_tensor


TEST_IDENTITIES = {
    "sample_id_digest": "6d797b131887d3f869ce3413ae0874f7487ceccf520d41f8935ba6d2474bc454",
    "mask_digest": "824f194eb9df95e8f05bb2f0e79b6af6999fb3dd3305bb171e9928d8672b9ed5",
    "actual_horizon_digest": "f10d763fd7f73442dab1b0be2891976d454cb7dc8c637f05b1eb8ea377766c09",
}
RESULT_FILES = ("by_site_horizon.csv", "table4_overall.csv", "table5_sourcewise.csv",
                HORIZON_TABLE, DISPLACEMENT_TABLE)
MANIFEST_NAME = "replay_manifest.json"


def print_complete(directory):
    printing.print_tables(directory, directory / "table4_overall.csv", directory / "table5_sourcewise.csv")
    print(f"\nTable 8 horizon scores: {directory / HORIZON_TABLE}")
    print(f"Cumulative and increment displacement R^2: {directory / DISPLACEMENT_TABLE}")


class InferenceChunks(torch.nn.Module):
    """Split the batch dimension after native left padding to bound activation memory."""

    def __init__(self, model, chunk_size):
        super().__init__()
        self.model = model
        self.chunk_size = chunk_size

    def forward(self, *inputs):
        means, log_variances = [], []
        for start in range(0, inputs[0].shape[0], self.chunk_size):
            chunk = [tensor[start:start + self.chunk_size] for tensor in inputs]
            mean, log_variance, *_ = self.model(*chunk)
            means.append(mean)
            log_variances.append(log_variance)
        return torch.cat(means), torch.cat(log_variances)


def measure(data, view, norm, models, states, device, batch_size, workers):
    benchmark = frozen.pinn.benchmark
    indices = view.indices
    if len(indices) != 222794 or len(np.unique(indices)) != len(indices):
        raise ValueError("Expected all 222,794 distinct native evaluation windows")
    print(f"Replaying all seven methods on {len(indices):,} windows with {device}", flush=True)
    groups = {}
    for method, model in models.items():
        padding_batch = int(states[method]["config"]["batch_size"])
        groups.setdefault(padding_batch, {})[method] = InferenceChunks(model, batch_size)
    result = None
    for padding_batch, methods in groups.items():
        loader, current_ids = benchmark.make_eval_loader(
            view, padding_batch, workers, 0, 42, window_policy="canonical", preferred_window_minutes=360.,
            pin_memory=device.type == "cuda",
        )
        np.testing.assert_array_equal(indices, current_ids)
        print(f"Native padding group {padding_batch}, forward chunks {batch_size}: {', '.join(methods)}", flush=True)
        current = benchmark.collect_predictions(
            methods, loader, device, norm.mean, norm.std, norm.target_mean, norm.target_std,
            next(iter(states.values()))["config"]["displacement_backtrack_tolerance"],
        )
        if result is None:
            result = {key: current[key] for key in ("mask", "actual_horizon", "target")}
            result["predictions"] = {method: current["predictions"][key] for method, key in frozen.BASELINE_NAMES.items()}
        else:
            for key in ("mask", "actual_horizon", "target"):
                np.testing.assert_array_equal(result[key], current[key])
        result["predictions"].update({method: current["predictions"][method] for method in methods})
    mask = result["mask"]
    for method, values in {"target": result["target"], **result["predictions"]}.items():
        if not np.isfinite(values[mask]).all():
            raise ValueError(f"Nonfinite value in valid {method} windows")
    sources = np.asarray(data["samples"]["source_id"])[indices].astype(str)
    if set(sources) != set(tables.SOURCE_ORDER):
        raise ValueError("The native test split does not cover all eight registered sites")
    scores = frozen.pinn.metric_rows(result, frozen.HORIZONS, sources)
    rows = []
    for score in scores:
        if score["source_id"] == "ALL":
            continue
        rows.append(dict(source_id=score["source_id"], horizon_minutes=int(score["horizon_minutes"]),
                         method=score["model"], channel=score["channel"], N=int(score["N"]),
                         **{metric: score[metric] for metric in tables.METRICS}))
    horizon_rows, displacement_rows = horizon_tables(rows, result, sources)
    return rows, horizon_rows, displacement_rows, indices, mask, result["actual_horizon"]


def validate_window_support(rows, path):
    reference = tables.read_csv(path)
    support = {(row["site"], int(row["horizon_min"]), row["variable"], row["method"]): int(row["N"])
               for row in reference}
    if len(support) != len(reference) or len(rows) != len(support) or len(rows) != 504:
        raise ValueError("Expected 504 distinct site/horizon/channel/method rows")
    for row in rows:
        site = tables.SOURCE_LABELS[row["source_id"]]
        variable = "velocity" if row["channel"] == "speed" else row["channel"]
        key = (site, row["horizon_minutes"], variable, row["method"])
        if row["N"] != support.pop(key, None):
            raise ValueError(f"Window support differs from the release for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-package", type=Path, default=ROOT / "data/paper_release")
    parser.add_argument("--dataset", type=Path,
                        default=ROOT / "data/processed/raw_v11_highspatial_8sources/processed_dataset.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--reuse-complete", action="store_true",
                        help="Verify and print a completed replay in the output directory when available.")
    args = parser.parse_args()
    if args.eval_batch_size < 1 or args.num_workers < 0:
        parser.error("Choose a positive batch size and nonnegative worker count")
    paths = release_checkpoints(args.paper_package)
    if output.sha256(args.dataset) != PAPER_DATASET_SHA256:
        raise ValueError("The dataset hash must match the original eight-site development tensor")
    states = {method: torch.load(path, map_location="cpu", weights_only=True) for method, path in paths.items()}
    reference = args.paper_package / "quantitative/by_site_horizon.csv"
    expected = dict(dataset_sha256=PAPER_DATASET_SHA256, reference_sha256=output.sha256(reference),
                    checkpoint_sha256={method: output.sha256(path) for method, path in paths.items()},
                    native_padding_batch_sizes={method: state["config"]["batch_size"] for method, state in states.items()},
                    eligible_windows=222794, **TEST_IDENTITIES)
    if args.output.exists() and any(args.output.iterdir()):
        manifest = args.output / MANIFEST_NAME
        if not manifest.is_file():
            manifest = args.output / "replay_audit.json"
        if not args.reuse_complete or not manifest.is_file():
            parser.error("Use a fresh output directory, or --reuse-complete for a finished replay")
        old = printing.load_json(manifest)
        if any(old.get(key) != value for key, value in expected.items()):
            raise ValueError("The saved replay uses different data, checkpoints, test identities or padding")
        artifacts = old.get("artifacts_sha256", {})
        if any(not (args.output / name).is_file()
               or artifacts.get(name) != output.sha256(args.output / name) for name in RESULT_FILES):
            raise ValueError("The saved result tables do not match the completed replay manifest")
        print_complete(args.output)
        return
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    print("Reconstructing training-site normalization and native field context", flush=True)
    data = load_tensor(args.dataset)
    train, norm, lookback = frozen.development_view(data)
    frozen.validate_checkpoints(states, norm, False, paper_release=True)
    models = {name: frozen.restore_model(name, state, norm, train, lookback, device)
              for name, state in states.items()}
    indices = frozen.external.canonical(data, data["splits"]["joint_all_sources"]["test"])
    test = frozen.make_view(
        data, indices, norm, "test", precomputed_source_spatial_metadata=train.source_spatial_metadata,
        precomputed_global_spatial_context_by_source=train.global_spatial_context_by_source,
    )
    if not test.is_v6_dual_pool or not test.clip_normalized_inputs:
        raise ValueError("The paper development benchmark requires native feature clipping")
    rows, horizon_rows, displacement_rows, ids, mask, leads = measure(
        data, test, norm, models, states, device, args.eval_batch_size, args.num_workers
    )
    identities = dict(sample_id_digest=tables.array_hash(ids), mask_digest=tables.array_hash(mask),
                      actual_horizon_digest=tables.array_hash(leads))
    if identities != TEST_IDENTITIES:
        raise ValueError("Replayed test IDs, masks or actual horizons differ from the original prediction archive")
    validate_window_support(rows, reference)
    summary = printing.summarize(rows, ("method", "channel"))
    per_site = printing.summarize(rows, ("source_id", "method", "channel"))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    output.write_csv(out / "by_site_horizon.csv", translate_site_names(rows))
    output.write_csv(out / "table4_overall.csv", summary)
    output.write_csv(out / "table5_sourcewise.csv", translate_site_names(per_site))
    output.write_csv(out / HORIZON_TABLE, horizon_rows)
    output.write_csv(out / DISPLACEMENT_TABLE, displacement_rows)
    output.write_json(out / MANIFEST_NAME, dict(
        **expected, artifacts_sha256={name: output.sha256(out / name) for name in RESULT_FILES},
    ))
    print_complete(out)


if __name__ == "__main__":
    main()
