from __future__ import annotations

import math

import numpy as np
import torch

from ..constants import CHANNELS


def raw_metric_summary(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    norm_mean: torch.Tensor,
    norm_std: torch.Tensor,
    target_mean: torch.Tensor | None = None,
    target_std: torch.Tensor | None = None,
    last_state: torch.Tensor | None = None,
) -> dict[str, np.ndarray]:
    w = mask[:, :, None].to(pred.dtype)
    out_mean = norm_mean if target_mean is None else target_mean
    out_std = norm_std if target_std is None else target_std
    pred_raw = pred * out_std + out_mean
    target_raw = target * out_std + out_mean
    if last_state is not None and pred.shape[-1] >= 1:
        last_raw = last_state[:, None, : pred.shape[-1]] * norm_std + norm_mean
        pred_raw = pred_raw.clone()
        target_raw = target_raw.clone()
        pred_raw[..., 0] = last_raw[..., 0] + pred[..., 0] * out_std[..., 0] + out_mean[..., 0]
        target_raw[..., 0] = last_raw[..., 0] + target[..., 0] * out_std[..., 0] + out_mean[..., 0]
    err = (pred_raw - target_raw) * w
    denom_floor = (0.05 * norm_std).clamp_min(1e-6)
    mape_denom = torch.maximum(target_raw.abs(), denom_floor)
    smape_denom = torch.maximum(target_raw.abs() + pred_raw.abs(), denom_floor)
    count = w.sum(dim=0).expand(-1, pred.shape[-1]).clamp_min(1.0)
    names = ("abs", "sq", "ape", "sape", "count", "sum_y", "sum_y2")
    tensors = (
        err.abs().sum(dim=0),
        err.square().sum(dim=0),
        (err.abs() / mape_denom * w).sum(dim=0),
        (2.0 * err.abs() / smape_denom * w).sum(dim=0),
        count,
        (target_raw * w).sum(dim=0),
        (target_raw.square() * w).sum(dim=0),
    )
    shape = tuple(tensors[0].shape)
    elements = int(tensors[0].numel())
    # Fuse seven small D2H copies into one synchronization. This affects only
    # metric transport; every tensor above is identical to the former code.
    packed = torch.cat(
        [tensor.detach().reshape(-1) for tensor in tensors]
    ).cpu().numpy()
    return {
        name: packed[index * elements : (index + 1) * elements].reshape(shape)
        for index, name in enumerate(names)
    }


def merge_metric_summary(total: dict[str, np.ndarray] | None, batch: dict[str, np.ndarray]):
    if total is None:
        return {k: v.astype(np.float64, copy=True) for k, v in batch.items()}
    for key, value in batch.items():
        total[key] += value
    return total


def finalize_raw_metrics(summary: dict[str, np.ndarray], horizons: np.ndarray) -> dict[str, list[dict[str, float]]]:
    out: dict[str, list[dict[str, float]]] = {}
    abs_sum = summary["abs"]
    sq_sum = summary["sq"]
    ape_sum = summary["ape"]
    sape_sum = summary["sape"]
    count = np.maximum(summary["count"], 1.0)
    sum_y = summary["sum_y"]
    sum_y2 = summary["sum_y2"]
    for ci, channel in enumerate(CHANNELS):
        out[channel] = []
        for hi, horizon in enumerate(horizons):
            denom = max(float(sum_y2[hi, ci] - sum_y[hi, ci] ** 2 / count[hi, ci]), 1e-12)
            out[channel].append(
                {
                    "horizon": int(horizon),
                    "MAE": float(abs_sum[hi, ci] / count[hi, ci]),
                    "RMSE": float(math.sqrt(sq_sum[hi, ci] / count[hi, ci])),
                    "R2": float(1.0 - sq_sum[hi, ci] / denom),
                    "MAPE_percent": float(ape_sum[hi, ci] / count[hi, ci] * 100.0),
                    "SMAPE_percent": float(sape_sum[hi, ci] / count[hi, ci] * 100.0),
                }
            )
    return out


def format_displacement_metrics(raw_metrics: dict[str, list[dict[str, float]]]) -> str:
    parts = []
    for item in raw_metrics.get("displacement", []):
        parts.append(
            f"h{item['horizon']}:MAE={item['MAE']:.4f},RMSE={item['RMSE']:.4f},"
            f"MAPE={item['MAPE_percent']:.2f}%,R2={item['R2']:.3f}"
        )
    return "val_disp[" + " | ".join(parts) + "]"


def format_blend_gate(blend: np.ndarray | None, horizons: np.ndarray) -> str:
    if blend is None:
        return "blend[]"
    parts = [f"h{int(horizon)}={float(blend[hi, 0]):.2f}" for hi, horizon in enumerate(horizons)]
    return "blend_disp[" + " | ".join(parts) + "]"


def format_physics_gate(gate: np.ndarray | None, horizons: np.ndarray) -> str:
    if gate is None:
        return "physics[]"
    parts = [f"h{int(horizon)}={float(gate[hi, 0]):.2f}" for hi, horizon in enumerate(horizons)]
    return "physics_disp[" + " | ".join(parts) + "]"


def targets(raw: np.ndarray, split: dict[str, np.ndarray]) -> np.ndarray:
    num_windows = len(split["input_end_indices"])
    num_points, channels = raw.shape[1:]
    horizons = split["target_indices"].shape[1]
    y = np.full((num_windows, num_points, horizons, channels), np.nan, np.float32)
    mask = split["target_valid_mask"].astype(bool)
    for wi in range(num_windows):
        for hi in range(horizons):
            if mask[wi, hi]:
                y[wi, :, hi] = raw[int(split["target_indices"][wi, hi])]
    return y


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[ok].astype(float)
    predicted = predicted[ok].astype(float)
    if not len(actual):
        return {k: float("nan") for k in ("MAE", "RMSE", "R2", "MAPE_percent", "SMAPE_percent", "Bias")}
    err = predicted - actual
    scale = max(float(np.quantile(np.abs(actual), 0.25)), 1e-6)
    denom = np.sum((actual - actual.mean()) ** 2)
    smape = np.mean(2 * np.abs(err) / np.maximum(np.abs(actual) + np.abs(predicted), scale)) * 100
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "R2": float(1 - np.sum(err**2) / denom) if denom else float("nan"),
        "MAPE_percent": float(np.mean(np.abs(err) / np.maximum(np.abs(actual), scale)) * 100),
        "SMAPE_percent": float(smape),
        "Bias": float(np.mean(err)),
    }


def regression_report(raw, splits, preds, mean, std, horizons, extra_raw_preds=None, model_name="patch_transformer"):
    extra_raw_preds = extra_raw_preds or {}
    primary_model_name = model_name
    report = {}
    rows = []
    for name in ("val", "test"):
        pred_raw = preds[name] * std[None, None, None, :] + mean[None, None, None, :]
        yt = targets(raw, splits[name])
        base = np.repeat(raw[splits[name]["input_end_indices"]][:, :, None, :], len(horizons), axis=2)
        model_raw_preds = {primary_model_name: pred_raw}
        model_raw_preds.update({k: v[name] for k, v in extra_raw_preds.items() if name in v})
        report[name] = {}
        for hi, horizon in enumerate(horizons):
            report[name][str(int(horizon))] = {}
            for ci, channel in enumerate(CHANNELS):
                report[name][str(int(horizon))][channel] = {}
                base_metrics = metrics(yt[:, :, hi, ci], base[:, :, hi, ci])
                base_metrics["RMSE_improvement_vs_persistence_percent"] = 0.0
                report[name][str(int(horizon))][channel]["persistence"] = base_metrics
                rows.append({"split": name, "horizon": int(horizon), "channel": channel, "model": "persistence", **base_metrics})
                for candidate_name, model_pred_raw in model_raw_preds.items():
                    model_metrics = metrics(yt[:, :, hi, ci], model_pred_raw[:, :, hi, ci])
                    improvement = (
                        (base_metrics["RMSE"] - model_metrics["RMSE"]) / max(base_metrics["RMSE"], 1e-12) * 100
                        if np.isfinite(base_metrics["RMSE"])
                        else float("nan")
                    )
                    model_metrics["RMSE_improvement_vs_persistence_percent"] = float(improvement)
                    report[name][str(int(horizon))][channel][candidate_name] = model_metrics
                    rows.append({"split": name, "horizon": int(horizon), "channel": channel, "model": candidate_name, **model_metrics})
    return report, rows


def uncertainty_report(y_true, pred_mean, pred_std, horizons):
    rows = []
    for hi, horizon in enumerate(horizons):
        for ci, channel in enumerate(CHANNELS):
            a = y_true[:, :, hi, ci]
            p = pred_mean[:, :, hi, ci]
            s = np.maximum(pred_std[:, :, hi, ci], 1e-8)
            ok = np.isfinite(a) & np.isfinite(p) & np.isfinite(s)
            if not ok.any():
                continue
            err = np.abs(a[ok] - p[ok])
            rows.append(
                {
                    "horizon": int(horizon),
                    "channel": channel,
                    "p50_mae": float(np.mean(err)),
                    "one_sigma_coverage": float(np.mean(err <= s[ok])),
                    "two_sigma_coverage": float(np.mean(err <= 2 * s[ok])),
                    "mean_uncertainty": float(np.mean(s[ok])),
                    "p90_uncertainty": float(np.quantile(s[ok], 0.90)),
                }
            )
    return rows
