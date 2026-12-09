"""Audit the original V11 cell split and whether its sampler can override cell IDs."""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch


EXPERIMENT = "joint_all_sources"


def audit(dataset):
    samples = dataset["samples"]
    splits = dataset["splits"][EXPERIMENT]
    source = np.asarray(samples["source_index"])
    cell = np.asarray(samples["point_id"])
    end = np.asarray(samples["end_index"])
    config = dataset.get("dynamic_point_sampling") or dataset.get("v6_dynamic_point_sampling", {})
    permits_override = bool(config.get("enabled", False) and
                            EXPERIMENT in config.get("formal_experiments", ()))
    weights = [float(config.get(key, default)) for key, default in
               (("uniform_weight", 0), ("hotspot_weight", .8), ("hard_weight", .2))]
    site_rows = []
    for idx, case in enumerate(dataset["cases"]):
        rows = {split: index[source[index] == idx] for split, index in
                ((k, np.asarray(splits[k], dtype=np.int64)) for k in ("train", "val", "test"))}
        cells = {split: set(cell[index].tolist()) for split, index in rows.items()}
        origins = {split: set(end[index].tolist()) for split, index in rows.items()}
        pairs = list(combinations(rows, 2))
        row = dict(site=str(case["source_id"]), windows={k: len(v) for k, v in rows.items()},
                   cell_counts={k: len(v) for k, v in cells.items()},
                   shared_cell_counts={a+"/"+b: len(cells[a] & cells[b]) for a,b in pairs},
                   shared_origin_counts={a+"/"+b: len(origins[a] & origins[b]) for a,b in pairs})
        if permits_override:
            with_candidates = {"val": 0, "test": 0}
            skeleton = np.asarray(case["field_skeleton_point_ids"], dtype=np.int64)
            for origin in origins["train"]:
                hotspot = np.asarray(case["causal_hotspot_pool"][origin], dtype=np.int64)
                hotspot = hotspot[hotspot >= 0]
                if not len(hotspot):
                    hotspot = skeleton
                hard = np.asarray(case["causal_hard_pool"][origin], dtype=np.int64)
                hard = hard[hard >= 0]
                if not len(hard):
                    hard = hotspot
                eligible = set().union(*(pool.tolist() for pool, weight in
                                         zip((skeleton, hotspot, hard), weights) if weight > 0))
                for split in with_candidates:
                    with_candidates[split] += bool(cells[split] & eligible)
            row["train_origins_whose_override_pool_contains_held_cells"] = with_candidates
        site_rows.append(row)
    return dict(dataset_protocol=dataset.get("dataset_protocol"), split=EXPERIMENT,
                manifest_cells_disjoint=all(not any(r["shared_cell_counts"].values()) for r in site_rows),
                dataset_config_allows_dynamic_cell_override=permits_override,
                dynamic_config=config, sites=site_rows,
                scope=("Audits these processed split arrays and the cell override permitted by the local "
                       "V11 trainers. Counts of reachable cells describe sampler eligibility. Historical "
                       "checkpoint behaviour also depends on the actual trainer revision and configuration."))


def check_evaluated_windows(dataset, archive_path):
    """Reconcile every evaluated cell and acquisition with the registered test split."""
    samples = dataset["samples"]
    registered = np.asarray(dataset["splits"][EXPERIMENT]["test"], dtype=np.int64)
    with np.load(archive_path, allow_pickle=False) as archive:
        indices = archive["sample_index"]
        usable = (
            indices.ndim == 1 and indices.dtype.kind in "iu" and len(indices) > 0
            and len(np.unique(indices)) == len(indices)
            and np.all((indices >= 0) & (indices < len(samples["point_id"])))
        )
        if not usable:
            raise ValueError(f"Invalid archive sample identities: {archive_path}")
        checks = {
            "registered_test_ids": bool(np.isin(indices, registered).all()),
            "site": bool(np.array_equal(archive["source_id"].astype(str),
                                        np.asarray(samples["source_id"])[indices].astype(str))),
            "cell": bool(np.array_equal(archive["point_id"], samples["point_id"][indices])),
            "origin_row": bool(np.array_equal(archive["forecast_origin_row"], samples["end_index"][indices])),
            "origin_time": bool(np.array_equal(archive["forecast_origin_time_ns"],
                                               np.asarray(samples["end_time"])[indices].astype("datetime64[ns]").astype(np.int64))),
        }
    return dict(path=str(archive_path), evaluated_windows=len(indices), registered_windows=len(registered),
                all_window_id_checks_pass=all(checks.values()), checks=checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True, help="Trusted original processed_dataset.pt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--overlap-audit", type=Path, help="Optional overlap_audit.json from rescoring")
    args = p.parse_args()
    dataset = torch.load(args.dataset, map_location="cpu", weights_only=False)
    report = audit(dataset)
    if args.overlap_audit:
        paths = json.loads(args.overlap_audit.read_text(encoding="utf-8"))["archives"]
        report["evaluated_archive_id_checks"] = [check_evaluated_windows(dataset, item["path"]) for item in paths]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(f"Manifest cell IDs disjoint: {report['manifest_cells_disjoint']}")
    print(f"Dataset config permits dynamic override: {report['dataset_config_allows_dynamic_cell_override']}")
    print(args.output)


if __name__ == "__main__":
    main()
