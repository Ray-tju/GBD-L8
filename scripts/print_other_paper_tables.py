"""Print only the manuscript columns for Tables 4, 7 and 10."""

import csv
from decimal import Decimal
from pathlib import Path

from landslide_sota.site_names import LEGACY_TO_PAPER


METHODS = (
    "Persistence", "Physics-Kinematic", "Linear-Trend", "PatchTST-Fusion",
    "Time-Aware TCN", "UniSTK-Net", "TCN-PINN",
)
HORIZONS = (20, 60, 120)
EXTERNAL_SITES = ("YA", "MRK")
EXTERNAL_COLUMNS = ("D_MAE", "D_P95AE", "V_MAE", "V_P95AE", "C_MAE", "C_P95AE")
SAMPLING_GROUPS = (
    ("All eight sites", "(a) All eight sites"),
    ("Three scarce sites", "(b) Data-scarce sites (YC, DWQ, QK)"),
)
VARIABLES = ("Displacement", "Velocity", "Coherence")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def print_rows(headers, rows):
    widths = [max(map(len, column)) for column in zip(headers, *rows, strict=True)]
    for row in (headers, *rows):
        print("  ".join([row[0].ljust(widths[0]), *(
            value.rjust(width) for value, width in zip(row[1:], widths[1:], strict=True)
        )]))


def print_horizon_table(directory: Path):
    pooled = {
        int(row["horizon_min"]): row
        for row in read_rows(directory / "horizon_matching_summary.csv")
        if row["split"] == "all" and row["site"] == "Pooled"
    }
    rows = []
    for horizon in HORIZONS:
        row = pooled[horizon]
        valid, total = int(row["valid_targets"]), int(row["candidate_windows"])
        unavailable = total - valid
        median = float(row["actual_median_min"])
        low, high = float(row["deviation_p05_min"]), float(row["deviation_p95_min"])
        absolute = float(row["abs_deviation_p95_min"])
        rows.append((
            str(horizon), f"{valid:,} ({100 * valid / total:.2f}%)",
            f"{unavailable:,} ({100 * unavailable / total:.2f}%)", f"{median:.2f}",
            f"[{low:+.2f}, {high:+.2f}]", f"{absolute:.2f}",
        ))
    print("Table 4 | Temporal matching statistics and target availability")
    print_rows(("Nominal (min)", "Valid targets", "Unavail. targets", "Median actual (min)",
                "Signed P5-P95 (min)", "Absolute P95 (min)"), rows)


def print_external_table(directory: Path):
    scores = {
        (LEGACY_TO_PAPER.get(row["site"], row["site"]), row["method"]): row
        for row in read_rows(directory / "sitewise.csv")
    }
    panels = []
    for site in EXTERNAL_SITES:
        panels.append([
            (method, *(f"{float(scores[site, method][column]):.5f}" for column in EXTERNAL_COLUMNS))
            for method in METHODS
        ])
    print("Table 7 | Forecasting performance at YA and MRK")
    for index, (site, rows) in enumerate(zip(EXTERNAL_SITES, panels, strict=True)):
        print(f"({chr(97 + index)}) {site}")
        print_rows(("Method", "D MAE", "D P95AE", "V MAE", "V P95AE", "C MAE", "C P95AE"), rows)


def sampling_rows(directory):
    table = directory / "table10_sampling.csv"
    if table.is_file():
        return read_rows(table)

    import numpy as np
    from scripts.replay_gbd_l8_sampling import ARCHIVE_HASHES, IDENTITY_KEYS, site_horizon_scores, table_rows

    reference = {}
    scores = {}
    for arm in ARCHIVE_HASHES:
        with np.load(directory / arm / "test_predictions.npz", allow_pickle=False) as archive:
            order = np.argsort(archive["sample_index"])
            identity = {key: archive[key][order] for key in IDENTITY_KEYS}
            if reference and any(
                not np.array_equal(identity[key], reference[key], equal_nan=key in {"target", "actual_horizon"})
                for key in IDENTITY_KEYS
            ):
                raise ValueError("Sampling predictions do not share a test identity.")
            reference = identity
            mask = reference["target_mask"]
            prediction = archive["prediction"][order]
            if prediction.shape != reference["target"].shape or not np.isfinite(prediction[mask]).all():
                raise ValueError("Invalid sampling predictions.")
            error = prediction.astype(np.float64) - reference["target"]
            scores[arm] = site_horizon_scores(error, reference["source_id"], mask)
    rows = table_rows(reference, scores)
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def relative_gain(before, after):
    # The manuscript calculates its gains from the four-decimal table values.
    baseline, balanced = Decimal(before), Decimal(after)
    return f"{100 * (baseline - balanced) / baseline:+.2f}" if baseline else "n.a."


def print_sampling_table(directory: Path):
    scores = {(row["scope"], row["variable"]): row for row in sampling_rows(directory)}
    panels = []
    for scope, label in SAMPLING_GROUPS:
        rows = []
        for variable in VARIABLES:
            score = scores[scope, variable]
            uniform_mae, uniform_rmse, balanced_mae, balanced_rmse = (
                f"{float(score[f'{arm}_{metric}']):.4f}"
                for arm in ("uniform", "balanced") for metric in ("MAE", "RMSE")
            )
            rows.append((variable, uniform_mae, uniform_rmse, balanced_mae, balanced_rmse,
                         relative_gain(uniform_mae, balanced_mae), relative_gain(uniform_rmse, balanced_rmse)))
        panels.append((label, rows))
    print("Table 10 | Uniform and site-balanced sampling")
    for label, rows in panels:
        print(label)
        print_rows(("Variable", "Uniform MAE", "Uniform RMSE", "Balanced MAE", "Balanced RMSE",
                    "MAE gain (%)", "RMSE gain (%)"), rows)
