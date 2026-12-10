"""Train and score the seven PHOTO-D-26-03489 GBD-L8 benchmark methods."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "scripts"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import export_tcn_pinn_complete_latex as tables
from landslide_sota.site_names import translate_site_names

PUBLISHED_OVERALL_ERRORS = {
    "displacement": ((1.4568,2.2079),(1.0339,1.5400),(.9494,1.4553),(.4947,1.0978),
                     (.3717,.5719),(.3187,.5422),(.2399,.4495)),
    "speed": ((.0378,.0537),(.0324,.0466),(.0412,.0580),(.0202,.0315),(.0198,.0296),
              (.0241,.0350),(.0217,.0313)),
    "coherence": ((.0603,.1078),(.0611,.1090),(.0624,.1109),(.0439,.0808),
                  (.0458,.0827),(.0479,.0851),(.0496,.0897)),
}

PAPER_OPTIMIZATION = {"epochs": 80, "batch_size": 64, "learning_rate": 0.001, "seed": 42}
RETAINED_BUDGET = {"samples_per_epoch": 640000, "max_val_samples": 8192}

PAPER_DATASET_SHA256 = "02c7d78b4daff0f42a57919360bd1bd9c4ffbfe1a3e2903d58221d8643136b82"
CHECKPOINT_FILES = (
    "best_patch_transformer.pt",
    "best_time_aware_tcn.pt",
    "best_unistk_net.pt",
    "best_tcn_pinn.pt",
)
BASELINE_JOBS = {
    "patch": ("Patch-Transformer", "patch_config"),
    "tcn": ("Time-Aware TCN", "time_aware_tcn_config"),
    "unistk": ("UniSTK-Net", "unistk_sfv_lstm_config"),
}
NEXT_FREE_DEVICE = "next-free-training-device"
COPY_GUARDS = {
    "--dataset-path", "--output-dir", "--experiment", "--learned-models",
    "--horizons-minutes", "--target-row-policy", "--forecast-val-policy",
    "--normalization-scope", "--train-window-policy", "--eval-window-policy",
    "--spatial-context-radius", "--feature-set", "--train-sampler",
    "--train-canonical-window-minutes", "--eval-canonical-window-minutes",
    "--seed", "--eval-subset-seed", "--epochs", "--samples-per-epoch",
    "--batch-size", "--num-workers", "--max-val-samples",
    "--max-eval-samples", "--max-test-samples", "--device", "--quick", "--pilot",
    "--auto-batch", "--gpu-memory-fraction", "--max-auto-batch-size", "--linear-residual", "--dual-anchor",
    "--historical-config",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Trusted V11 processed_dataset.pt")
    parser.add_argument("--baseline-run", type=Path, help="Existing six-method run directory")
    parser.add_argument("--tcn-run", type=Path, help="Existing TCN-PINN run directory")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/photo_benchmark")
    parser.add_argument("--quick", action="store_true", help="Two-epoch diagnostic with a common full test cohort")
    parser.add_argument("--plan-only", action="store_true", help="Print training settings and commands without starting training")
    parser.add_argument("--require-paper-dataset", action="store_true",
                        help="Check the archived Table 4 dataset SHA-256 before training")
    parser.add_argument("--historical-retrain", action="store_true",
                        help="Initialize four new models with the verified released training configuration.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tcn-device", help="Run the independent TCN-PINN trainer concurrently on a second device")
    parser.add_argument("--third-device", help="Schedule four independent model fits on three training devices")
    parser.add_argument("--auto-batch", action="store_true",
                        help="Probe each model's training batch size in the three-device layout")
    parser.add_argument("--dual-anchor", action="store_true",
                        help="Use a hindcast-gated displacement correction and a 120-minute median coherence anchor.")
    parser.add_argument("--linear-residual", action="store_true",
                        help="Train all four learning methods to correct a causal Linear-Trend displacement forecast.")
    parser.add_argument("--gpu-memory-fraction", type=float, default=.90)
    parser.add_argument("--max-auto-batch-size", type=int, default=8192)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float, help="Common initial AdamW learning rate")
    parser.add_argument("--samples-per-epoch", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--seed", type=int, default=PAPER_OPTIMIZATION["seed"])
    for name in ("baseline", "tcn"):
        parser.add_argument(
            f"--{name}-option", action="append", default=[], metavar="--ARG=VALUE",
            help=f"Repeatable {name} model/optimization override, e.g. --{name}-option=--learning-rate=0.0002",
        )
    args = parser.parse_args()
    args.linear_residual = args.linear_residual or args.dual_anchor
    if args.historical_retrain:
        if (args.dataset is None or args.quick or args.auto_batch or args.linear_residual
                or args.seed != 42 or args.baseline_option or args.tcn_option
                or any(getattr(args, k) is not None for k in
                       ("epochs", "batch_size", "learning_rate", "samples_per_epoch", "num_workers", "max_val_samples"))):
            parser.error("--historical-retrain uses the original tensor, architectures, batches and optimizer settings.")
        args.require_paper_dataset = True
        from scripts.photo_historical_recipe import RECIPE_RELATIVE, read_release_configs
        args.release_configs = read_release_configs(ROOT / RECIPE_RELATIVE)
    if args.dataset is None and (args.baseline_run is None or args.tcn_run is None):
        parser.error("Supply --dataset for training, or both --baseline-run and --tcn-run for export.")
    if args.dataset is not None and (args.baseline_run is not None or args.tcn_run is not None):
        parser.error("Choose either fresh training or the two existing runs.")
    if args.plan_only and args.dataset is None:
        parser.error("--plan-only requires --dataset.")
    if args.require_paper_dataset and args.dataset is None:
        parser.error("--require-paper-dataset requires --dataset.")
    if args.linear_residual and args.dataset is None:
        parser.error("--linear-residual requires fresh training on --dataset.")
    devices = [x for x in (args.device, args.tcn_device, args.third_device) if x is not None]
    if args.tcn_device is not None and (args.dataset is None or args.tcn_device == args.device):
        parser.error("--tcn-device requires a training dataset and a separate device from --device.")
    if args.third_device is not None and (len(devices) != 3 or len(set(devices)) != 3):
        parser.error("--third-device needs three distinct training devices.")
    if args.auto_batch and (args.third_device is None or args.quick or
                            any(not x.startswith("cuda:") for x in devices)):
        parser.error("--auto-batch requires three explicit CUDA devices and a full training run.")
    if args.auto_batch and (not .10 <= args.gpu_memory_fraction <= .95 or
                            args.max_auto_batch_size < (args.batch_size or 64)):
        parser.error("Use a GPU memory fraction from 0.10 to 0.95 and an auto-batch ceiling at least as large as the batch size.")
    for option in [*args.baseline_option, *args.tcn_option]:
        key = option.partition("=")[0]
        if not key.startswith("--") or any(guard.startswith(key) for guard in COPY_GUARDS):
            parser.error(f"Use the top-level benchmark options for split, cohort and budget controls: {option}")
    if any(value is not None and value <= 0 for value in
           (args.epochs, args.batch_size, args.samples_per_epoch)):
        parser.error("Epochs, batch size and samples per epoch must be positive.")
    if any(value is not None and value < 0 for value in (args.num_workers, args.max_val_samples, args.seed)):
        parser.error("Workers, validation cap and seed must be non-negative.")
    if args.learning_rate is not None and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("Learning rate must be positive and finite.")
    return args


def training_protocol(args):
    """Describe the manuscript settings and retained repository defaults."""
    quick = args.quick
    settings = {
        "epochs": args.epochs or (2 if quick else PAPER_OPTIMIZATION["epochs"]),
        "batch_size": args.batch_size or PAPER_OPTIMIZATION["batch_size"],
        "learning_rate": args.learning_rate or (0.0002 if quick else PAPER_OPTIMIZATION["learning_rate"]),
        "seed": args.seed,
        "samples_per_epoch": args.samples_per_epoch or (512 if quick else RETAINED_BUDGET["samples_per_epoch"]),
        "num_workers": args.num_workers if args.num_workers is not None else (0 if quick else 8),
        "max_val_samples": args.max_val_samples if args.max_val_samples is not None else (512 if quick else RETAINED_BUDGET["max_val_samples"]),
    }
    paper_settings = all(settings[key] == value for key, value in (PAPER_OPTIMIZATION | RETAINED_BUDGET).items())
    paper_profile = paper_settings and not (args.baseline_option or args.tcn_option)
    profile = "diagnostic" if quick else "paper_documented" if paper_profile else "custom"
    if args.auto_batch and paper_profile:
        profile = "paper_large_batch"
    protocol = {
        "profile": profile,
        "manuscript": "docs/manuscript/main.tex, Implementation Details",
        "optimizer": "AdamW",
        "split": "spatial_dense",
        "history_minutes": 360,
        "horizons_minutes": [20, 60, 120],
        "normalization": "per source, fitted on training rows only",
        "selection": ("equal-weight normalized displacement and coherence MAE over validation site/horizon cells"
                      if args.dual_anchor else "fixed validation cohort; selection rule implemented by each original trainer"),
        "validation_subset_seed": args.seed + 1,
        "test_sample_cap": 0,
        "implementation_defaults": "Sampling budget, validation cap, scheduler and model recipe come from the retained trainers.",
        "historical_replay_verified": False,
        "fit_layout": "independent_model_jobs" if args.third_device else "combined_baseline_trainer",
        "seed_scope": "separate process for each model" if args.third_device else "original trainer processes",
        "auto_batch": args.auto_batch,
        "linear_residual": args.linear_residual,
        "dual_anchor": args.dual_anchor,
        **({"gpu_memory_fraction": args.gpu_memory_fraction, "max_auto_batch_size": args.max_auto_batch_size}
           if args.auto_batch else {}),
        **settings,
    }
    if getattr(args, "historical_retrain", False):
        from scripts.photo_historical_recipe import RECIPE_RELATIVE, RECIPE_SHA256
        from scripts.photo_paper_release import WEIGHT_FILES
        configs = args.release_configs
        patch = configs["PatchTST-Fusion"]
        protocol.update(profile="historical_retrain", initialization="fresh seeded model parameters",
                        fit_layout="independent_model_jobs", seed_scope="separate process for each model",
                        epochs=patch["epochs"], learning_rate=patch["learning_rate"],
                        batch_size={m: cfg["batch_size"] for m, cfg in configs.items()},
                        num_workers={m: cfg["num_workers"] for m, cfg in configs.items()},
                        release_checkpoint_sha256={m: entry[1] for m, entry in WEIGHT_FILES.items()},
                        training_recipe_sha256=RECIPE_SHA256,
                        config_source=RECIPE_RELATIVE.as_posix())
    return protocol


def training_commands(args, output):
    quick = args.quick
    config = training_protocol(args)
    historical = getattr(args, "historical_retrain", False)
    patch = args.release_configs["PatchTST-Fusion"] if historical else config
    common = [
        "--dataset-path", str(args.dataset.resolve(strict=True)),
        "--epochs", str(config["epochs"]),
        "--samples-per-epoch", str(config["samples_per_epoch"]),
        "--batch-size", str(patch["batch_size"]),
        "--learning-rate", str(config["learning_rate"]),
        "--num-workers", str(patch["num_workers"]),
        "--max-val-samples", str(config["max_val_samples"]),
        "--seed", str(config["seed"]),
    ]
    if args.auto_batch:
        common.extend(["--auto-batch", "--gpu-memory-fraction", str(args.gpu_memory_fraction),
                       "--max-auto-batch-size", str(args.max_auto_batch_size)])
    if args.dual_anchor:
        common.append("--dual-anchor")
    elif args.linear_residual:
        common.append("--linear-residual")
    baseline = [
        sys.executable, "-u", str(ROOT / "scripts/train_robust_v2_forecast.py"), *common,
        "--device", args.device,
        "--output-dir", str(output / "baselines"), "--experiment", "spatial_dense",
        "--learned-models", "patch,tcn,unistk", "--training-preset", "v2_like",
        "--forecast-val-policy", "native", "--target-row-policy", "exact_origin_rows",
        "--normalization-scope", "source", "--feature-set", "physics", "--spatial-context-radius", "0",
        "--horizons-minutes", "20,60,120",
        "--train-window-policy", "canonical", "--train-canonical-window-minutes", "360",
        "--eval-window-policy", "canonical", "--eval-canonical-window-minutes", "360",
        "--eval-subset-seed", str(args.seed), "--max-eval-samples", "0",
    ]
    tcn = [
        sys.executable, "-u", str(ROOT / "scripts/train_tcn_pinn_v11.py"), *common,
        "--device", args.tcn_device or args.device,
        "--output-dir", str(output / "tcn_pinn"), "--max-test-samples", "0",
    ]
    if historical:
        baseline.extend(["--capacity-profile", "full", "--patience", str(patch["patience"])])
        for cmd, method in ((tcn, "TCN-PINN"), (baseline, "PatchTST-Fusion")):
            checkpoint = args.release_configs[method]
            for flag in ("batch-size", "num-workers", "samples-per-epoch", "epochs", "learning-rate", "seed"):
                cmd[cmd.index("--" + flag) + 1] = str(checkpoint[flag.replace("-", "_")])
            cmd.extend(["--historical-config", str(output / "historical_model_configs.json")])
    if quick:
        baseline.extend([
            "--d-model", "16", "--layers", "1", "--capacity-profile", "full",
            "--tcn-d-model", "16", "--unistk-d-model", "16", "--unistk-layers", "1",
            "--max-train-eval-samples", "128",
            "--disable-validation-calibration", "--disable-uncertainty-calibration",
        ])
        tcn.extend(["--d-model", "16", "--layers", "1", "--physics-warmup-epochs", "1", "--patience", "2"])
    baseline += args.baseline_option
    tcn += args.tcn_option
    if args.third_device is None and not historical:
        return {"baselines": baseline, "tcn_pinn": tcn}

    jobs = {"tcn_pinn": tcn}
    for name, device in (("unistk", args.device), ("patch", args.third_device or NEXT_FREE_DEVICE), ("tcn", NEXT_FREE_DEVICE)):
        command = baseline.copy()
        command[command.index("--learned-models") + 1] = name
        command[command.index("--output-dir") + 1] = str(output / name)
        command[command.index("--device") + 1] = device
        jobs[name] = command
    return jobs


def run_trainers(jobs, output, parallel):
    if not parallel:
        for command in jobs.values():
            subprocess.run(command, cwd=ROOT, check=True)
        return
    pending = list(jobs)
    devices = [command[command.index("--device") + 1] for command in jobs.values()
               if command[command.index("--device") + 1] != NEXT_FREE_DEVICE]
    running = {}
    try:
        while pending or running:
            for device, (name, process) in tuple(running.items()):
                code = process.poll()
                if code is None:
                    continue
                if code:
                    raise subprocess.CalledProcessError(code, jobs[name])
                del running[device]
            while pending:
                name = pending[0]
                command = jobs[name]
                position = command.index("--device") + 1
                device = command[position]
                if device == NEXT_FREE_DEVICE:
                    device = next((candidate for candidate in devices if candidate not in running), None)
                if device is None or device in running:
                    break
                command[position] = device
                pending.pop(0)
                log = output / f"{name}.log"
                with log.open("wb") as stream:
                    process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                running[device] = name, process
                (output / "training_commands.json").write_text(json.dumps(list(jobs.values()), indent=2) + "\n", encoding="utf-8")
                print(f"Started {name} trainer on {device}: {log}", flush=True)
            if running:
                time.sleep(1)
    finally:
        for _, process in running.values():
            if process.poll() is None:
                process.terminate()
        for _, process in running.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_run(root):
    runs = sorted(root.glob("*/run_*/test_predictions.npz"))
    if len(runs) != 1:
        raise RuntimeError(f"Expected one completed test archive below {root}; found {len(runs)}")
    return runs[0].parent


def prediction_key(method):
    return "pred_" + method.replace(" ", "_").replace("-", "_")


def separate_baseline_scores(baseline, baseline_run, baseline_runs):
    """Combine the three learned forecasts on the same archived test rows."""
    mask = baseline["target_mask"].astype(bool)
    for method, path in baseline_runs.items():
        if path == baseline_run:
            continue
        archive = tables.load_archive(path / "test_predictions.npz")
        tables.validate_test_alignment(archive, baseline)
        for reference in tables.METHOD_ORDER[:3]:
            key = prediction_key(reference)
            if not np.allclose(archive[key][mask], baseline[key][mask], rtol=1e-5, atol=1e-6):
                raise RuntimeError(f"Inconsistent {reference} prediction in {method} run")
        key = prediction_key(method)
        baseline[key] = archive[key]


def separate_metric_rows(baseline_runs, tcn_run):
    physical_methods = tables.METHOD_ORDER[:3]
    rows = []
    for i, (method, path) in enumerate(baseline_runs.items()):
        allowed = (method,) if i else (*physical_methods, method)
        rows.extend(tables.normalize_metric_row(row)
                    for row in tables.read_csv(path / "comparison_metrics_by_source.csv")
                    if row["split"] == "test" and row["source_id"] in tables.SOURCE_ORDER
                    and row["model"] in allowed)
    rows.extend(tables.normalize_metric_row(row)
                for row in tables.read_csv(tcn_run / "test_metrics.csv")
                if row["split"] == "test" and row["source_id"] in tables.SOURCE_ORDER
                and row["model"] == "TCN-PINN")
    return rows


def source_scores(output, baseline_run, tcn_run, quick, baseline_runs=None, *,
                  linear_residual=False, dual_anchor=False, ols_dataset=None):
    baseline = tables.load_archive(baseline_run / "test_predictions.npz")
    tcn = tables.load_archive(tcn_run / "test_predictions.npz")
    alignment = tables.validate_test_alignment(tcn, baseline)
    if baseline_runs is not None:
        separate_baseline_scores(baseline, baseline_run, baseline_runs)
    source = baseline["source_id"].astype(str)
    seen = set(source.tolist())
    registered = set(tables.SOURCE_ORDER)
    report = {
        "baseline_run": str(baseline_run), "tcn_run": str(tcn_run), "alignment": alignment,
        "dataset_sites": sorted(seen), "registered_eight_sites": seen == registered,
        "quick": quick, "paper_claims_allowed": False,
    }
    if baseline_runs is not None:
        report["baseline_runs"] = {m: str(path) for m, path in baseline_runs.items()}
    mask = baseline["target_mask"].astype(bool)
    target = baseline["target"]
    counts = {site: int(np.count_nonzero(source == site)) for site in sorted(seen)}
    report["test_window_counts"] = counts
    scores = []
    for method in tables.METHOD_ORDER:
        pred_key = prediction_key(method)
        archive = tcn if method == "TCN-PINN" else baseline
        pred = archive[pred_key]
        if pred.shape != target.shape or not np.isfinite(pred[mask]).all():
            raise RuntimeError(f"{method}: missing or invalid predictions on valid test forecasts")
        for site in counts:
            in_site = source == site
            for h, minutes in enumerate((20, 60, 120)):
                selected = in_site & mask[:, h]
                if not selected.any():
                    raise RuntimeError(f"{method}: {site} has no forecast at {minutes} minutes.")
                errors = pred[selected, h].astype(np.float64) - target[selected, h]
                for c, channel in enumerate(("displacement", "speed", "coherence")):
                    error = errors[:, c]
                    scores.append({
                        "source_id": site, "horizon_minutes": minutes, "channel": channel,
                        "method": method, "N": len(error),
                        "MAE": np.abs(error).mean(), "RMSE": np.sqrt(np.square(error).mean()),
                    })
    if seen != registered or quick:
        tables.write_csv(output / "paired_core_metrics.csv", translate_site_names(scores))
        report["status"] = "diagnostic"
        return report
    rows = (tables.load_metric_rows(tcn_run, baseline_run) if baseline_runs is None
            else separate_metric_rows(baseline_runs, tcn_run))
    core = {(r["source_id"], r["horizon_minutes"], r["channel"], r["method"]): r for r in scores}
    archived = {(r["source_id"], r["horizon_minutes"], r["channel"], r["model"]) for r in rows}
    if set(core) != archived or len(rows) != len(archived):
        raise RuntimeError("Saved metric rows do not match the complete site/horizon/method grid")
    for row in rows:
        key = (row["source_id"], row["horizon_minutes"], row["channel"], row["model"])
        replay = core[key]
        if row["N"] != replay["N"] or not np.allclose(
            [row["MAE"], row["RMSE"]], [replay["MAE"], replay["RMSE"]], rtol=1e-5, atol=1e-6,
        ):
            raise RuntimeError(f"Saved metrics do not match archived test predictions: {key}")
    if ols_dataset is not None and not dual_anchor:
        from linear_trend import development_ols_scores
        from run_photo_window_transfer import load_tensor

        ols, _ = development_ols_scores(load_tensor(ols_dataset), baseline)
        for row in rows:
            if row["channel"] == "displacement" and row["model"] == "Physics-Linear-Trend":
                key = row["source_id"], int(row["horizon_minutes"])
                new = ols[key]
                if row["N"] != new["N"]:
                    raise ValueError(f"OLS and benchmark test support differ for {key}")
                row.update({metric: new[metric] for metric in tables.METRICS})
                core[(*key, "displacement", "Physics-Linear-Trend")].update(MAE=new["MAE"], RMSE=new["RMSE"])
        report["linear_trend_displacement"] = "ordinary_least_squares_free_intercept"
    tables.write_csv(output / "paired_core_metrics.csv", translate_site_names(scores))
    overall = tables.aggregate(rows)
    by_site = {site: tables.aggregate(rows, source=site) for site in tables.SOURCE_ORDER}
    index = {(r["channel"], r["model"]): r for r in overall}
    match = not linear_residual and all(abs(index[channel, method][metric] - PUBLISHED_OVERALL_ERRORS[channel][i][j]) <= .00005001
                for i, method in enumerate(tables.METHOD_ORDER)
                for j, metric in enumerate(("MAE", "RMSE"))
                for channel in PUBLISHED_OVERALL_ERRORS)
    tables.write_csv(output / "table4_overall.csv", overall)
    site_rows = [row for values in by_site.values() for row in values]
    tables.write_csv(output / "table5_sourcewise.csv", translate_site_names(site_rows))
    if dual_anchor:
        status = "dual_anchor_benchmark_scores"
    elif linear_residual:
        status = "linear_residual_benchmark_scores"
    else:
        status = "published_table4_mae_rmse_reproduced" if match else "paired_benchmark_scores"
    text = tables.overall_table_latex(overall) + "\n\n" + tables.sourcewise_table_latex(by_site)
    (output / "table4_table5.tex").write_text(f"% {status}\n{text}\n", encoding="utf-8")
    report.update(status=status, published_table4_mae_rmse_reproduced=match)
    return report


def main():
    args = parse_args()
    output = args.output.resolve()
    required_hash = None
    if args.require_paper_dataset:
        required_hash = sha256(args.dataset.resolve(strict=True))
        if required_hash != PAPER_DATASET_SHA256:
            raise ValueError(f"Table 4 dataset SHA-256 mismatch: {required_hash}")
    if args.plan_only:
        jobs = training_commands(args, output)
        print(json.dumps({"training_protocol": training_protocol(args),
                          "training_commands": list(jobs.values())}, indent=2))
        return
    output.mkdir(parents=True, exist_ok=not args.historical_retrain)
    if any(output.iterdir()):
        raise ValueError(f"Use a fresh benchmark output directory: {output}")
    commands = []
    provenance = {}
    baseline_runs = None
    if args.dataset is not None:
        jobs = training_commands(args, output)
        if args.historical_retrain:
            (output / "historical_model_configs.json").write_text(json.dumps(args.release_configs, indent=2) + "\n",
                                                                   encoding="utf-8")
        (output / "training_commands.json").write_text(json.dumps(list(jobs.values()), indent=2) + "\n", encoding="utf-8")
        provenance["training_protocol"] = training_protocol(args)
        (output / "training_protocol.json").write_text(
            json.dumps(provenance["training_protocol"], indent=2) + "\n", encoding="utf-8"
        )
        provenance["training_dataset_sha256"] = required_hash or sha256(args.dataset)
        run_trainers(jobs, output, parallel=args.tcn_device is not None or args.historical_retrain)
        commands = list(jobs.values())
        tcn_run = find_run(output / "tcn_pinn")
        if args.third_device is not None or args.historical_retrain:
            baseline_runs = {method: find_run(output / name) for name, (method, _) in BASELINE_JOBS.items()}
            baseline_run = baseline_runs["Patch-Transformer"]
            checkpoint_dirs = (*baseline_runs.values(), tcn_run)
        else:
            baseline_run = find_run(output / "baselines")
            checkpoint_dirs = (baseline_run, baseline_run, baseline_run, tcn_run)
        checkpoints = {name: directory / name for name, directory in zip(CHECKPOINT_FILES, checkpoint_dirs)}
        provenance["checkpoints"] = {name: str(path) for name, path in checkpoints.items()}
        provenance["checkpoint_sha256"] = {
            name: sha256(path) for name, path in checkpoints.items()
        }
        effective_configs = {
            filename: json.loads((directory / "summary.json").read_text(encoding="utf-8"))[config]
            for filename, directory, (_, config) in zip(CHECKPOINT_FILES, checkpoint_dirs, BASELINE_JOBS.values())
        }
        pinn_summary = json.loads((tcn_run / "run_summary.json").read_text(encoding="utf-8"))
        effective_configs[CHECKPOINT_FILES[-1]] = pinn_summary["config"]
        if args.historical_retrain:
            from scripts.photo_historical_recipe import check_historical_config
            names = ("PatchTST-Fusion", "Time-Aware TCN", "UniSTK-Net", "TCN-PINN")
            for name, filename in zip(names, CHECKPOINT_FILES):
                check_historical_config(name, effective_configs[filename], args.release_configs[name])
        if any((bool(cfg.get("linear_residual")), bool(cfg.get("dual_anchor"))) !=
               (args.linear_residual, args.dual_anchor) for cfg in effective_configs.values()):
            raise ValueError("Saved training configurations disagree on the displacement model variant.")
        provenance["checkpoint_batch_sizes"] = {name: cfg["batch_size"] for name, cfg in effective_configs.items()}
        provenance["checkpoint_optimizer_steps_per_epoch"] = {
            name: math.ceil(cfg["samples_per_epoch"] / cfg["batch_size"])
            for name, cfg in effective_configs.items()
        }
    else:
        baseline_run, tcn_run = args.baseline_run.resolve(), args.tcn_run.resolve()
    results = source_scores(output / "tables", baseline_run, tcn_run, args.quick, baseline_runs,
                            linear_residual=args.linear_residual, dual_anchor=args.dual_anchor,
                            ols_dataset=None if args.historical_retrain else args.dataset)
    results.update(provenance)
    results["training_commands"] = commands
    (output / "benchmark_run.json").write_text(
        json.dumps(translate_site_names(results), indent=2) + "\n", encoding="utf-8",
    )
    print(f"{results['status']}: {results['alignment']['sample_count']:,} aligned test windows")
    print(output)


if __name__ == "__main__":
    main()
