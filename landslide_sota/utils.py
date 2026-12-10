from __future__ import annotations

import csv
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def progress(iterable, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, **kwargs)


def has_tqdm() -> bool:
    return tqdm is not None


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    preferred = [
        "split",
        "horizon",
        "channel",
        "model",
        "MAE",
        "RMSE",
        "R2",
        "MAPE_percent",
        "SMAPE_percent",
        "Bias",
        "RMSE_improvement_vs_persistence_percent",
        "threshold",
        "TP",
        "FP",
        "FN",
        "TN",
        "precision",
        "recall",
        "F1",
        "ROC_AUC",
        "average_precision",
        "method",
        "warning_horizon_step",
        "first_pre_event_alarm",
        "lead_time_minutes",
    ]
    seen = set()
    fieldnames = []
    for key in preferred:
        if any(key in row for row in rows):
            fieldnames.append(key)
            seen.add(key)
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_run_output_dir(output_dir: str | Path) -> Path:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = root / f"run_{stamp}"
    suffix = 1
    while out.exists():
        out = root / f"run_{stamp}_{suffix:02d}"
        suffix += 1
    out.mkdir(parents=True)
    (root / "latest_run.txt").write_text(str(out.resolve()) + "\n", encoding="utf-8")
    return out
