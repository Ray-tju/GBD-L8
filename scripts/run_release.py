"""Run an experiment and present only its manuscript tables."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

from landslide_sota.site_names import LEGACY_TO_PAPER

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT = "data/processed/raw_v11_highspatial_8sources/processed_dataset.pt"
EXTERNAL = "data/processed/gbd_l8_MRK_YA/processed_dataset.pt"

COMMANDS = {
    "train": ("run_photo_benchmark.py", ("--dataset", DEVELOPMENT, "--require-paper-dataset", "--historical-retrain")),
    "replay-development": ("replay_photo_paper_development.py", ("--dataset", DEVELOPMENT)),
    "evaluate-unseen": ("run_photo_zero_shot_networks.py", (
        "--development-dataset", DEVELOPMENT, "--full-period", "--tcn-refinement",
        "--tcn-objective", "p95", "--reliability", "--increment-correction",
        "--velocity-consistency", "--joint-calibration", "--pinn-motion", "--pinn-hindcast-nonlinear",
    )),
    "horizon-matching": ("horizon_matching.py", ("--dataset", DEVELOPMENT)),
    "sampling": ("run_gbd_l8_sampler_ablation.py", (
        "--photo-root", str(ROOT), "--dataset", DEVELOPMENT,
        "--checkpoint", "data/paper_release/models/Time-Aware-TCN.pt",
        "--legacy-predictions", "data/paper_release/sampling/legacy_test_identity.npz",
        "--epochs", "12", "--samples-per-epoch", "65536", "--batch-size", "256",
        "--eval-batch-size", "512", "--val-cap", "8192", "--num-workers", "2", "--cpu-threads", "4",
    )),
    "replay-sampling": ("replay_gbd_l8_sampling.py", ()),
}


def sanitize_site_labels(text):
    for name in sorted(LEGACY_TO_PAPER, key=len, reverse=True):
        code = LEGACY_TO_PAPER[name]
        short_name = name.removesuffix("_Dataset")
        for alias in (name, name.replace("_", " "), short_name):
            text = text.replace(alias, code)
    return text


def command_line(name, options):
    script, defaults = COMMANDS[name]
    arguments = [sys.executable, "-u", f"scripts/{script}", *defaults]
    if name == "evaluate-unseen":
        if not any(flag == "--external-dataset" or flag.startswith("--external-dataset=") for flag in options):
            arguments.extend(("--external-dataset", EXTERNAL))
        if not any(flag in {"--reuse-calibration-from", "--paper-benchmark-run", "--paper-models"}
                   or flag.startswith(("--reuse-calibration-from=", "--paper-benchmark-run=", "--paper-models="))
                   for flag in options):
            arguments.extend(("--reuse-calibration-from", "data/paper_release/calibration"))
    return arguments


def output_path(name, options):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--output", type=Path)
    selected, remaining = parser.parse_known_args(options)
    if selected.output is not None:
        path = selected.output
    elif os.environ.get("PHOTO_RUN_DIR"):
        path = Path(os.environ["PHOTO_RUN_DIR"])
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = Path("outputs") / f"{name}-{stamp}"
    path = (ROOT / path).resolve()
    if path == ROOT or not path.is_relative_to(ROOT):
        raise ValueError("The output directory must be inside GBD-L8.")
    return path, remaining


def print_paper_results(name, output):
    if name in {"train", "replay-development"}:
        from print_development_paper_tables import print_development_tables

        print_development_tables(output / "tables" if name == "train" else output,
                                 include_horizon=name == "replay-development")
    else:
        from print_other_paper_tables import print_external_table, print_horizon_table, print_sampling_table

        printer = {
            "evaluate-unseen": print_external_table,
            "horizon-matching": print_horizon_table,
            "sampling": print_sampling_table,
            "replay-sampling": print_sampling_table,
        }[name]
        printer(output)


def run(name, options):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    arguments = command_line(name, options)
    if any(flag in {"--help", "-h"} for flag in options):
        result = subprocess.run([*arguments, "--help"], cwd=ROOT, env=env, capture_output=True,
                                text=True, encoding="utf-8", errors="replace")
        if result.returncode == 0:
            print(sanitize_site_labels(result.stdout), end="")
        else:
            print("Unable to display the command options.", file=sys.stderr)
        return result.returncode

    try:
        output, remaining = output_path(name, options)
        logs = (ROOT / "outputs/logs").resolve()
        if not logs.is_relative_to(ROOT):
            raise ValueError("The log directory must be inside GBD-L8.")
        logs.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError, argparse.ArgumentError):
        print("Choose a writable output directory inside GBD-L8.", file=sys.stderr)
        return 2

    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=logs,
                                     prefix=f"{name}-", suffix=".log", delete=False) as log:
        notice = Path(log.name).relative_to(ROOT).as_posix()
        try:
            with subprocess.Popen([*arguments, *remaining, "--output", str(output)], cwd=ROOT, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace") as process:
                for line in process.stdout:
                    log.write(sanitize_site_labels(line))
                    log.flush()
                status = process.wait()
            if status:
                print(f"Run failed. See {notice}.", file=sys.stderr)
                return status if status > 0 else 1
            if "--plan-only" not in remaining:
                print_paper_results(name, output)
        except KeyboardInterrupt:
            print(f"Run interrupted. See {notice}.", file=sys.stderr)
            return 130
        except Exception:
            log.write(sanitize_site_labels(traceback.format_exc()))
            print(f"Run failed. See {notice}.", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) >= 2 else ""
    if name == "audit-horizons":
        name = "horizon-matching"
    if name not in COMMANDS:
        print("Choose a command from train_test.sh --help.", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(run(name, sys.argv[2:]))
