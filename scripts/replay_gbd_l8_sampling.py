"""Recompute Table 10 from the published paired sampling experiment predictions."""

import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from landslide_sota.site_names import CORE_SITE_LABELS, PAPER_TO_LEGACY

DEFAULT_DATA = ROOT / "data/paper_release/sampling"
ARCHIVE_HASHES = {
    "uniform_window": "481fc9632c2f5fb3536130d9fd8f81be8632273a26f307df9a5c6fb2c8d67608",
    "site_balanced": "bef1d106005fdf465e147e787ed100dfa61f47a644c6aacb3daa79d040a78b5b",
}
IDENTITY_HASHES = {
    "sample_index": "6d797b131887d3f869ce3413ae0874f7487ceccf520d41f8935ba6d2474bc454",
    "target_mask": "824f194eb9df95e8f05bb2f0e79b6af6999fb3dd3305bb171e9928d8672b9ed5",
    "actual_horizon": "f10d763fd7f73442dab1b0be2891976d454cb7dc8c637f05b1eb8ea377766c09",
    "target": "438c8eaa6693ab1d4941b016fd057341f938391ff7bcb906dee2c8224ead1546",
}
IDENTITY_KEYS = ("sample_index", "source_id", "target_mask", "actual_horizon", "target")
IDENTITY_DTYPES = {"sample_index": "<i8", "target_mask": "|b1", "actual_horizon": "<f4", "target": "<f4"}
SITES = tuple(sorted(CORE_SITE_LABELS))
SCARCE = tuple(PAPER_TO_LEGACY[site] for site in ("YC", "DWQ", "QK"))
CHANNELS = (("Displacement", "mm"), ("Velocity", "mm/min"), ("Coherence", "1"))


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_reference(path):
    with np.load(path, allow_pickle=False) as archive:
        order = np.argsort(archive["sample_index"])
        reference = {key: archive[key][order] for key in IDENTITY_KEYS}
    for key, expected in IDENTITY_HASHES.items():
        reference[key] = np.ascontiguousarray(reference[key], dtype=IDENTITY_DTYPES[key])
        actual = hashlib.sha256(reference[key].tobytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{path}: {key} is not the published test identity")
    if set(reference["source_id"]) != set(SITES):
        raise ValueError(f"{path}: wrong development site registry")
    return reference


def aligned_error(path, expected_sha256, reference):
    if file_sha256(path) != expected_sha256:
        raise ValueError(f"{path}: wrong sampling prediction archive")
    mask = reference["target_mask"]
    with np.load(path, allow_pickle=False) as archive:
        order = np.argsort(archive["sample_index"])
        for key in ("sample_index", "source_id", "target_mask"):
            if not np.array_equal(archive[key][order], reference[key]):
                raise ValueError(f"{path}: test alignment failed for {key}")
        for key in ("actual_horizon", "target"):
            if not np.allclose(archive[key][order][mask], reference[key][mask], atol=1e-4, rtol=1e-5):
                raise ValueError(f"{path}: test alignment failed for {key}")
        prediction = archive["prediction"][order]
    if prediction.shape != reference["target"].shape or not np.isfinite(prediction[mask]).all():
        raise ValueError(f"{path}: invalid predictions on scored windows")
    return prediction.astype(np.float64) - reference["target"]


def site_horizon_scores(error, source, mask):
    scores = {}
    for site in SITES:
        sites = source == site
        cells = [error[sites & mask[:, lead], lead] for lead in range(mask.shape[1])]
        scores[site] = (
            np.array([np.abs(cell).mean(axis=0) for cell in cells]),
            np.array([np.sqrt(np.square(cell).mean(axis=0)) for cell in cells]),
        )
    return scores


def table_rows(reference, scores):
    rows = []
    for scope, sites in (("All eight sites", SITES), ("Three scarce sites", SCARCE)):
        count = int(reference["target_mask"][np.isin(reference["source_id"], sites)].sum())
        uniform, balanced = (
            np.mean([scores[arm][site] for site in sites], axis=(0, 2))
            for arm in ARCHIVE_HASHES
        )
        for index, (channel, unit) in enumerate(CHANNELS):
            before_mae, before_rmse = uniform[:, index]
            after_mae, after_rmse = balanced[:, index]
            rows.append(dict(
                scope=scope, variable=channel, unit=unit, scored_targets=count, site_horizon_cells=3 * len(sites),
                uniform_MAE=before_mae, balanced_MAE=after_mae,
                relative_MAE_reduction_pct=100 * (before_mae - after_mae) / before_mae,
                uniform_RMSE=before_rmse, balanced_RMSE=after_rmse,
                relative_RMSE_reduction_pct=100 * (before_rmse - after_rmse) / before_rmse,
            ))
    return rows


def replay(data_dir, output):
    reference = load_reference(data_dir / "legacy_test_identity.npz")
    scores = {
        arm: site_horizon_scores(
            aligned_error(data_dir / f"{arm}.npz", digest, reference),
            reference["source_id"], reference["target_mask"],
        )
        for arm, digest in ARCHIVE_HASHES.items()
    }
    rows = table_rows(reference, scores)
    output.mkdir(parents=True, exist_ok=True)
    table = output / "table10_sampling.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = replay(args.data_dir, args.output)
    print(f"Table 10 | Time-Aware TCN sampling ablation | {len(SITES)} development sites")
    print(f"{'Scope':20} {'Variable':14} {'Uniform MAE':>12} {'Balanced MAE':>13} {'Gain (%)':>9} "
          f"{'Uniform RMSE':>13} {'Balanced RMSE':>14} {'Gain (%)':>9}")
    for row in rows:
        print(f"{row['scope']:20} {row['variable']:14} {row['uniform_MAE']:12.4f} {row['balanced_MAE']:13.4f} "
              f"{row['relative_MAE_reduction_pct']:9.2f} {row['uniform_RMSE']:13.4f} {row['balanced_RMSE']:14.4f} "
              f"{row['relative_RMSE_reduction_pct']:9.2f}")
    print(f"Saved {args.output / 'table10_sampling.csv'}")


if __name__ == "__main__":
    main()
