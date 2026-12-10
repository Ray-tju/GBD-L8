"""Fit matched Time-Aware TCN models on the original GBD-L8 spatial split."""

from __future__ import annotations

import argparse
from dataclasses import asdict, fields, replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler


ROOT = Path(__file__).resolve().parents[1]
DATASET_HASH = "02c7d78b4daff0f42a57919360bd1bd9c4ffbfe1a3e2903d58221d8643136b82"
HORIZONS = (20, 60, 120)
ARMS = ("uniform_window", "site_balanced")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


class UniformWindowSampler(Sampler[int]):
    """Independent draws with replacement over the full eligible training pool."""

    def __init__(self, size, draws, seed):
        self.size, self.draws, self.seed, self.epoch = size, draws, seed, 0

    def __len__(self):
        return self.draws

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 1009 * self.epoch)
        yield from rng.integers(self.size, size=self.draws).tolist()


class FixedBudgetLoader:
    """Verify that training consumes the prescribed draws in each epoch."""

    def __init__(self, loader):
        self.loader, self.dataset, self.sampler = loader, loader.dataset, loader.sampler
        self.epoch = 0

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        self.epoch += 1
        draws = batches = 0
        for batch in self.loader:
            draws += len(batch[-1])
            batches += 1
            yield batch
        if draws != len(self.sampler) or batches != len(self.loader):
            raise RuntimeError(f"Unexpected training exposure in epoch {self.epoch}")


def normalized_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo-root", type=Path, default=ROOT.parent / "PHOTO_GBD_L8")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "output/GBD-L8-paper/models/Time-Aware-TCN.pt")
    parser.add_argument("--legacy-predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--samples-per-epoch", type=int, default=65_536)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--val-cap", type=int, default=8192)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.samples_per_epoch, args.batch_size, args.eval_batch_size,
           args.cpu_threads) < 1 or min(args.num_workers, args.val_cap) < 0:
        parser.error("Epoch, draw, batch and thread counts must be positive. Caps and workers can be zero.")
    args.dataset = args.dataset or args.photo_root / "data/processed/raw_v11_highspatial_8sources/processed_dataset.pt"
    args.legacy_predictions = args.legacy_predictions or (
        args.photo_root / "GBD-L8-output/runs/local/baselines/merged/"
        "run_20260811_235558_recovered_parallel_merged/test_predictions.npz"
    )
    return args


def verify_test_identity(data, test_ids, legacy):
    order = np.argsort(legacy["sample_index"])
    inverse = np.argsort(test_ids)
    samples = data["samples"]
    if not np.array_equal(test_ids[inverse], legacy["sample_index"][order]):
        raise ValueError("The evaluation rows differ from the original Table 4 prediction archive.")
    for archive_key, samples_key in (
        ("source_id", "source_id"), ("point_id", "point_id"), ("forecast_origin_row", "end_index"),
    ):
        if not np.array_equal(samples[samples_key][test_ids[inverse]], legacy[archive_key][order]):
            raise ValueError(f"Original test identity mismatch in {archive_key}")
    rows = test_ids[inverse]
    times = np.empty(len(rows), dtype=np.int64)
    for source, case in enumerate(data["cases"]):
        at_source = samples["source_index"][rows] == source
        times[at_source] = np.asarray(case["timestamps_ns"])[samples["end_index"][rows[at_source]]]
    if not np.array_equal(times, legacy["forecast_origin_time_ns"][order]):
        raise ValueError("Original test forecast origin timestamps differ.")
    return legacy["target"][order], legacy["target_mask"][order].astype(bool), legacy["actual_horizon"][order], inverse


@torch.inference_mode()
def predict(models, loader, device, norm, bench):
    y_results, mask_results, lead_results = [], [], []
    predictions = {arm: [] for arm in models}
    for model in models.values():
        model.eval()

    def raw(values, x, domain):
        return bench._hybrid_to_raw(values, x, norm.mean, norm.std,
                                    norm.target_mean, norm.target_std, domain).cpu().numpy()

    for batch in loader:
        x, elapsed, pad, y, mask, lead, domain = (
            x.to(device, non_blocking=device.type == "cuda") for x in batch
        )
        y_results.append(raw(y, x, domain))
        for arm, model in models.items():
            mean = model(x, elapsed, pad, lead, domain)[0]
            predictions[arm].append(raw(mean, x, domain))
        mask_results.append(mask.cpu().numpy())
        lead_results.append(lead.cpu().numpy())
    return (np.concatenate(y_results), np.concatenate(mask_results), np.concatenate(lead_results),
            {arm: np.concatenate(values) for arm, values in predictions.items()})


def main():
    args = normalized_args()
    sys.path.insert(0, str(args.photo_root.resolve()))
    from scripts import train_standalone_pinn_v11 as pinnacle
    from landslide_sota.config import Config
    from scripts.export_tcn_pinn_complete_latex import SOURCE_LABELS

    bench = pinnacle.benchmark
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment.")
        torch.cuda.set_device(device)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    print(f"PyTorch {torch.__version__}, device {device}, GPU {gpu}", flush=True)

    loaded_hash = file_hash(args.dataset)
    if loaded_hash != DATASET_HASH:
        raise ValueError("Dataset SHA-256 does not match the GBD-L8 V11 paper dataset.")
    data = torch.load(args.dataset, map_location="cpu", mmap=True, weights_only=False)
    dynamic = data.get("dynamic_point_sampling") or data.get("v6_dynamic_point_sampling", {})
    if dynamic.get("enabled") and "joint_all_sources" in dynamic.get("formal_experiments", ()):
        raise ValueError("The spatial protocol unexpectedly allows dynamic point replacement.")
    archived = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if archived.get("model_class") != "TimeAwareTCNForecaster":
        raise ValueError("The archived common backbone must be Time-Aware TCN.")
    config_keys = {item.name for item in fields(Config)}
    historical = Config(**{k: v for k, v in archived["config"].items() if k in config_keys})
    cfg = replace(historical, batch_size=args.batch_size, epochs=args.epochs,
                  samples_per_epoch=args.samples_per_epoch, patience=args.epochs + 1, device=str(device))
    if cfg.linear_residual or cfg.dual_anchor:
        raise ValueError("Expected the submitted non-residual Time-Aware TCN backbone.")
    shared = bench.parse_args(["--training-preset", "v2_like", "--target-row-policy", "exact_origin_rows"])
    bench.apply_training_preset(shared)
    horizons = np.asarray(HORIZONS, dtype=np.float32)
    print("Building paper train, validation and test views", flush=True)
    train, val, test, norm, split_indices = pinnacle.build_views(data, shared, horizons)
    domains = {domain: SOURCE_LABELS[data["cases"][source]["source_id"]]
               for source, domain in train.source_to_domain.items()}
    if sorted(domains) != list(range(8)) or len(set(domains.values())) != 8:
        raise ValueError("The training site to normalization domain mapping is not one-to-one.")
    loaders, ids = {}, {}
    for name, view, cap in (("val", val, args.val_cap), ("test", test, 0)):
        loaders[name], ids[name] = bench.make_eval_loader(
            view, args.eval_batch_size, args.num_workers, cap, cfg.seed + 1,
            window_policy="canonical", preferred_window_minutes=360.,
            pin_memory=device.type == "cuda",
        )
    with np.load(args.legacy_predictions, allow_pickle=False) as legacy:
        gold_y, gold_mask, gold_lead, order = verify_test_identity(data, ids["test"], legacy)
    output = args.output
    output.mkdir(exist_ok=False, parents=True)
    train_source_id = data["samples"]["source_id"][train.indices]
    val_batches = list(loaders.pop("val"))
    manifest = {
        "dataset": str(args.dataset.resolve()), "dataset_sha256": loaded_hash,
        "backbone_config_checkpoint": str(args.checkpoint.resolve()),
        "backbone_config_checkpoint_sha256": file_hash(args.checkpoint),
        "code": {str(p): file_hash(p) for p in (
            Path(__file__).resolve(), Path(bench.__file__), Path(pinnacle.__file__),
            args.photo_root / "landslide_sota/data/robust_v2_forecast.py",
            args.photo_root / "landslide_sota/training/time_training.py",
        )},
        "torch": torch.__version__, "device": str(device), "gpu": gpu,
        "horizons_minutes": HORIZONS, "history_minutes": 360,
        "point_prediction": "original Time-Aware TCN inference without affine calibration",
        "raw_native_shapes": {
            SOURCE_LABELS[case["source_id"]]: [
                len(case["timestamps_ns"]),
                int(case["metadata"]["raw_excel_shapes"]["common_point_count_before_selection"]),
            ]
            for case in data["cases"]
        },
        "benchmark_windows": {key: len(index) for key, index in split_indices.items()},
        "eligible_fit_windows": {short: int(np.count_nonzero(train_source_id == long))
                                 for long, short in SOURCE_LABELS.items()},
        "effective_indices_sha256": {key: digest_array(index) for key, index in (("train", train.indices), *ids.items())},
        "optimizer_steps_per_epoch": math.ceil(args.samples_per_epoch / args.batch_size),
        "evaluation_batch_size": args.eval_batch_size, "num_workers": args.num_workers,
        "cpu_threads": args.cpu_threads, "config": asdict(cfg),
        "validation_windows": len(ids["val"]), "test_windows": len(ids["test"]),
        "sampling": {
            "uniform_window": "uniform with replacement over eligible training rows",
            "site_balanced": "official ForecastBalancedSampler on the same training rows",
            "time_bins": shared.sampler_time_bins, "max_windows_per_leaf": shared.max_windows_per_point,
        },
    }
    print(f"Eligible fit/validation/test windows {len(train)}/{len(ids['val'])}/{len(ids['test'])}", flush=True)
    trained_models = {}
    for arm in ARMS:
        bench.seed_all(cfg.seed)
        if arm == "uniform_window":
            sampler = UniformWindowSampler(len(train), args.samples_per_epoch, cfg.seed)
        else:
            sampler = bench.ForecastBalancedSampler(
                train, num_samples=args.samples_per_epoch, seed=cfg.seed,
                time_bins=shared.sampler_time_bins, max_windows_per_leaf=shared.max_windows_per_point,
            )
        model = bench.TimeAwareTCNForecaster(
            input_features=train.input_features, output_channels=3, horizon_minutes=horizons,
            cfg=cfg, num_domains=len(domains), norm_mean=norm.mean, norm_std=norm.std,
            target_mean=norm.target_mean, target_std=norm.target_std,
        ).to(device)
        state = model.state_dict()
        if {k: v.shape for k, v in state.items()} != {k: v.shape for k, v in archived["model"].items()}:
            raise ValueError("The experiment model parameter and buffer shapes differ from the released backbone.")
        weights = hashlib.sha256()
        for tensor in model.parameters():
            weights.update(tensor.detach().cpu().numpy().tobytes())
        initial_hash = weights.hexdigest()
        if arm == ARMS[0]:
            manifest["initial_parameters_sha256"] = initial_hash
            manifest["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        elif initial_hash != manifest["initial_parameters_sha256"]:
            raise ValueError("The paired runs did not start from the same random initialization.")
        (output / "protocol.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        dest = output / arm
        dest.mkdir()
        loader = FixedBudgetLoader(DataLoader(
            train, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers,
            collate_fn=pinnacle.robust_forecast_collate, pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
        ))
        print(f"Training {arm} | {cfg.epochs} epochs, {len(sampler)} draws per epoch", flush=True)
        started = time.perf_counter()
        history = pinnacle.train_time_aware(
            model, loader, val_batches, cfg, device, dest, norm.mean, norm.std, horizons,
            model_label="time_aware_tcn", target_mean=norm.target_mean, target_std=norm.target_std,
        )
        if len(history) != cfg.epochs + 1 or loader.epoch != cfg.epochs:
            raise RuntimeError(f"{arm}: the fixed update budget was not completed.")
        checkpoint = torch.load(dest / "best_time_aware_tcn.pt", map_location="cpu", weights_only=False)
        manifest.setdefault("fit", {})[arm] = {
            "epochs": loader.epoch, "selected_epoch": checkpoint["best_epoch"],
            "completed_draws": args.samples_per_epoch * loader.epoch,
            "training_elapsed_seconds": time.perf_counter() - started,
        }
        (output / "protocol.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        trained_models[arm] = model
        del loader, state
        print(f"Fit complete for {arm}", flush=True)

    test_ids = ids["test"]
    print(f"Evaluating both selected checkpoints on {len(test_ids)} shared held-out windows", flush=True)
    started = time.perf_counter()
    y, mask, lead, predictions = predict(trained_models, loaders["test"], device, norm, bench)
    if (not np.array_equal(mask[order], gold_mask)
            or not np.allclose(lead[order][gold_mask], gold_lead[gold_mask], rtol=0, atol=1e-5)
            or not np.allclose(y[order][gold_mask], gold_y[gold_mask], rtol=1e-5, atol=1e-4)):
        raise ValueError("Scored target masks, lead times, or targets differ from the archived benchmark.")
    for arm, predicted in predictions.items():
        if not np.isfinite(predicted[mask]).all():
            raise ValueError(f"{arm} produced nonfinite test predictions on the common mask.")
        np.savez_compressed(output / arm / "test_predictions.npz", sample_index=test_ids,
                            source_id=data["samples"]["source_id"][test_ids].astype(str),
                            target=y, target_mask=mask, actual_horizon=lead, prediction=predicted)
    manifest["test_elapsed_seconds"] = time.perf_counter() - started
    manifest["finished"] = manifest.pop("fit")
    (output / "protocol.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Paired fit and evaluation completed", flush=True)


if __name__ == "__main__":
    main()
