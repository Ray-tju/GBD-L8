"""Aggregate native held-out forecasts at each nominal lead."""

import numpy as np

from scripts.evaluate_frozen_development_sites import CHANNELS, summarize
from scripts.export_tcn_pinn_complete_latex import METHOD_LABELS, METHOD_ORDER, SOURCE_LABELS, SOURCE_ORDER


LEADS = (20, 60, 120)
METHODS = tuple(METHOD_LABELS[name] for name in METHOD_ORDER)
HORIZON_TABLE = "table8_horizon.csv"
DISPLACEMENT_TABLE = "table8_displacement_r2.csv"


def _native_horizon_rows(rows):
    expected = {(site, lead, method, channel) for site in SOURCE_ORDER for lead in LEADS for method in METHODS
                for channel, _ in CHANNELS}
    index = {(row["source_id"], row["horizon_minutes"], row["method"], row["channel"]): row for row in rows}
    if set(index) != expected or len(rows) != len(index) or any(row["N"] <= 0 for row in rows):
        raise ValueError("Expected complete native scores for all eight sites, seven methods and three nominal leads")
    metrics = summarize(rows, ("horizon_minutes", "method", "channel"))
    by_key = {(row["horizon_minutes"], row["method"], row["channel"]): row for row in metrics}
    ordered = [by_key[lead, method, channel] for lead in LEADS for channel, _ in CHANNELS for method in METHODS]
    return ordered, index


def _displacement_rows(result, sources, index, horizon_rows):
    mask = np.asarray(result["mask"], dtype=bool)
    targets = np.asarray(result["target"])[..., 0]
    predictions = {method: np.asarray(result["predictions"][method])[..., 0] for method in METHODS}
    origin = predictions["Persistence"]
    if targets.shape != mask.shape or any(pred.shape != mask.shape for pred in predictions.values()):
        raise ValueError("Expected aligned targets, masks and predictions for displacement scoring")
    for left, right in ((0, 1), (0, 2), (1, 2)):
        use = mask[:, left] & mask[:, right]
        if not np.array_equal(origin[use, left], origin[use, right]):
            raise ValueError("Persistence must return the same issue displacement at every valid lead")

    native = {(row["horizon_minutes"], row["method"]): row for row in horizon_rows
              if row["channel"] == "displacement"}
    output = []
    for column, lead in enumerate(LEADS):
        cell_scores = {method: [] for method in METHODS}
        undefined_level, undefined_increment = [], []
        for site in SOURCE_ORDER:
            keep = mask[:, column] & (sources == site)
            observed = targets[keep, column].astype(np.float64)
            issue = origin[keep, column].astype(np.float64)
            if not len(observed) or not np.isfinite(observed).all() or not np.isfinite(issue).all():
                raise ValueError(f"Missing or invalid displacement targets for {site} at {lead} min")
            increment = observed - issue
            cumulative_sst = np.square(observed - observed.mean()).sum()
            increment_sst = np.square(increment - increment.mean()).sum()
            if cumulative_sst <= 1.e-12:
                undefined_level.append(SOURCE_LABELS[site])
            if increment_sst <= 1.e-12:
                undefined_increment.append(SOURCE_LABELS[site])

            for method, prediction in predictions.items():
                native_row = index[site, lead, method, "displacement"]
                forecast = prediction[keep, column].astype(np.float64)
                if not np.isfinite(forecast).all() or len(forecast) != native_row["N"]:
                    raise ValueError(f"Different displacement support for {site}, {method}, {lead} min")
                squared_error = np.square(forecast - observed)
                sse = squared_error.sum()
                level_r2 = 1. - sse / cumulative_sst if cumulative_sst > 1.e-12 else np.nan
                inc_r2 = 1. - sse / increment_sst if increment_sst > 1.e-12 else np.nan
                if not np.allclose([np.sqrt(squared_error.mean()), level_r2], [native_row["RMSE"], native_row["R2"]],
                                   rtol=1.e-10, atol=1.e-12, equal_nan=True):
                    raise ValueError(f"Displacement errors differ from the native scores for {site}, {method}, {lead} min")
                cell_scores[method].append((level_r2, inc_r2))

        for method in METHODS:
            level, increments = np.asarray(cell_scores[method]).T
            valid_level = level[np.isfinite(level)]
            valid_increment = increments[np.isfinite(increments)]
            row = native[lead, method]
            if row["N_sum"] != int(mask[:, column].sum()):
                raise ValueError(f"Displacement horizon {lead} min does not match the native test mask")
            output.append(dict(horizon_minutes=lead, method=method, N_sum=row["N_sum"], MAE=row["MAE"], RMSE=row["RMSE"],
                               R2_cumulative=float(valid_level.mean()) if len(valid_level) else float("nan"),
                               R2_increment=float(valid_increment.mean()) if len(valid_increment) else float("nan"),
                               cumulative_valid_sites=len(valid_level), increment_valid_sites=len(valid_increment),
                               cumulative_undefined_sites=",".join(undefined_level),
                               increment_undefined_sites=",".join(undefined_increment)))
    return output


def horizon_tables(rows, result, sources):
    """Return equal-site scores and cumulative/increment displacement R²."""
    horizon_rows, index = _native_horizon_rows(rows)
    return horizon_rows, _displacement_rows(result, np.asarray(sources), index, horizon_rows)
