"""Evaluate a site-balanced median-regression MLP on eight held-out development sites."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import run_photo_local_transfer as local


METHOD = "Local-history regression + median MLP"


class MedianNet(nn.Sequential):
    def __init__(self, width):
        super().__init__(nn.Linear(width, 48), nn.ReLU(), nn.Linear(48, 24),
                         nn.ReLU(), nn.Linear(24, 1), nn.Tanh())
        nn.init.zeros_(self[-2].weight)
        nn.init.zeros_(self[-2].bias)


def with_horizon(features, h):
    lead = np.zeros((len(features), 3), dtype=np.float32)
    lead[:, h] = 1.
    return np.concatenate((features, lead), axis=1)


def train_model(examples, donors, channel):
    """Each donor and each horizon has the same expected number of draws."""
    torch.manual_seed(42)
    blocks = []
    for site in donors:
        for h in range(3):
            x, scale, base, target = examples[site][h, channel]
            rel = (target - base) / scale
            ref_mae = np.mean(np.abs(target - base))
            weight = np.clip(scale / max(ref_mae, 1e-5), .05, 8.)
            blocks.append((with_horizon(x, h), rel.astype(np.float32), weight.astype(np.float32)))
    x, y, weight = (torch.from_numpy(np.concatenate(a)) for a in zip(*blocks))
    model = MedianNet(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.005)
    rng = np.random.default_rng(42)
    lengths = np.asarray([len(a[0]) for a in blocks])
    starts = np.r_[0, lengths.cumsum()[:-1]]
    for _ in range(10):
        group = np.repeat(np.arange(len(blocks)), 2048)
        rng.shuffle(group)
        indices = torch.from_numpy(starts[group] + rng.integers(lengths[group]))
        for i in indices.split(512):
            pred = 1.5 * model(x[i]).squeeze(1)
            loss = (nn.functional.smooth_l1_loss(pred, y[i], reduction="none", beta=.05) * weight[i]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


@torch.inference_mode()
def predict_candidate(design, old, model, channel, horizon):
    x, scale, base, _ = design
    prior = local.predict(design, old, channel)
    prediction = 1.5 * model(torch.from_numpy(with_horizon(x, horizon))).squeeze(1).numpy()
    nonlinear = base + scale * prediction
    if channel == 1:
        nonlinear = np.clip(nonlinear, 0., 1.)
    return .5 * prior + .5 * nonlinear


def load_candidate(directory, local_lock_file):
    """Load the approved channel fits, verifying their development input and output hashes."""
    folder = Path(directory)
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    if (protocol["dataset_sha256"] != local.PAPER_DATASET_SHA256
            or protocol["script_sha256"] != local.sha256(Path(__file__))
            or protocol["local_lock_sha256"] != local.sha256(Path(local_lock_file))):
        raise ValueError("Median MLP and local regression have different development provenance")
    result = json.loads((folder / "development_result.json").read_text(encoding="utf-8"))
    selected = json.loads((folder / "validation_selection.json").read_text(encoding="utf-8"))
    if result != selected:
        raise ValueError("Channel decisions differ from the pre-test validation selection")
    models = {}
    for i, channel in enumerate(local.CHANNELS):
        row = result[channel]
        if row["passed"]:
            checkpoint = folder / f"{channel}.pt"
            if local.sha256(checkpoint) != row["checkpoint_sha256"]:
                raise ValueError(f"Median MLP weights differ from the completed development run for {channel}")
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
            model = MedianNet(state["width"])
            model.load_state_dict(state["state_dict"])
            models[i] = model.eval()

    return models


def forecast_candidate_site(data, batch, fitted, models):
    """Create displacement and coherence forecasts using only the chosen cell's input history."""
    from evaluate_photo_local_transfer import forecast_site

    def predictor(design, old, channel, horizon):
        if channel in models:
            return predict_candidate(design, old, models[channel], channel, horizon)
        return local.predict(design, old, channel)

    forecast, _ = forecast_site(data, batch, fitted, predictor)
    return forecast


def score_split(data, lock, fold_models, split, selected=None):
    rows = []
    counts = {}
    for site, batch in local.iter_sites(data, "joint_all_sources", split):
        counts[site] = len(batch["sample_index"])
        # Full-cohort feature builder: the split itself is set by iter_sites above.
        designs = local.site_examples(data, site, batch, "test")
        for (h, c), design in designs.items():
            channel = local.CHANNELS[c]
            old = lock["outer_folds"][site][f"{h},{c}"]
            prior = local.predict(design, old, c)
            combined = prior
            if selected is None or selected[channel]["passed"]:
                combined = predict_candidate(design, old, fold_models[site][c], c, h)
            target = design[-1].astype(np.float64)
            for name, prediction in ((local.METHOD, prior), (METHOD, combined)):
                error = np.abs(target - prediction)
                if not np.isfinite(error).all():
                    raise ValueError(f"Non-finite prediction or target for {site}/{channel}")
                rows.append(dict(site=site, channel=channel, horizon=int(local.HORIZONS[h]),
                                 method=name, N=len(error), MAE=float(error.mean()),
                                 P95AE=float(np.quantile(error, .95))))
        print("Scored", split, "on held-out site", site, flush=True)
    if set(counts) != set(local.SOURCE_ORDER) or (split == "test" and sum(counts.values()) != 222794):
        raise ValueError(f"Unexpected {split} cohort")
    return rows, counts


def summarize(rows):
    index = {(r["site"], r["channel"], r["method"], r["horizon"]): r["MAE"] for r in rows}
    report = {}
    for channel in local.CHANNELS:
        old, new = [
            np.array([np.mean([index[s, channel, method, int(h)] for h in local.HORIZONS])
                      for s in local.SOURCE_ORDER])
            for method in (local.METHOD, METHOD)
        ]
        gain = 100 * (1 - new / old)
        report[channel] = dict(macro_gain_percent=100 * (1 - new.mean() / old.mean()),
                               previous_mae=old.mean(), candidate_mae=new.mean(),
                               site_gain_percent=dict(zip(local.SOURCE_ORDER, gain)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=local.ROOT/"data/processed/raw_v11_highspatial_8sources/processed_dataset.pt")
    parser.add_argument("--local-fit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    lock = json.loads((args.local_fit/"development_lock.json").read_text(encoding="utf-8"))
    if (local.sha256(args.dataset) != local.PAPER_DATASET_SHA256 or lock["dataset_sha256"] != local.PAPER_DATASET_SHA256
            or set(lock["outer_folds"]) != set(local.SOURCE_ORDER)
            or lock["script_sha256"] != local.sha256(Path(local.__file__))):
        raise ValueError("Expected matching eight-development-site dataset and local-regression folds")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(dataset_sha256=local.PAPER_DATASET_SHA256, script_sha256=local.sha256(Path(__file__)),
                    local_lock_sha256=local.sha256(args.local_fit/"development_lock.json"),
                    train_draws_per_site_horizon_per_epoch=2048, epochs=10, seed=42,
                    train_cap_per_site_horizon=local.TRAIN_CAP, width=[48, 24], batch_size=512,
                    optimizer="AdamW", learning_rate=.002, weight_decay=.005,
                    numpy_version=np.__version__, torch_version=str(torch.__version__), torch_threads=2,
                    mlp_weight=.5, min_macro_gain_percent=1., min_median_site_gain_percent=0.,
                    max_site_regression_percent=5., selection="all native validation windows of each excluded site")
    (args.output/"protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    data = local.load_tensor(args.dataset)
    examples = {}
    for site,batch in local.iter_sites(data,"joint_all_sources","train"):
        examples[site] = local.site_examples(data,site,batch,"train")
        print("Prepared training examples", site, flush=True)
    fold_models = {}
    for site in local.SOURCE_ORDER:
        donors = [other for other in local.SOURCE_ORDER if other != site]
        fold_models[site] = [train_model(examples, donors, c) for c in range(2)]
    rows, validation_counts = score_split(data, lock, fold_models, "val")
    local.write_csv(args.output / "validation_by_site_horizon.csv", rows)
    selection = summarize(rows)
    for c, channel in enumerate(local.CHANNELS):
        entry = selection[channel]
        gain = list(entry["site_gain_percent"].values())
        entry["passed"] = bool(entry["macro_gain_percent"] >= 1. and np.median(gain) > 0. and min(gain) >= -5.)
        if entry["passed"]:
            model = train_model(examples, local.SOURCE_ORDER, c)
            checkpoint = args.output / f"{channel}.pt"
            torch.save(dict(width=model[0].in_features, state_dict=model.state_dict()), checkpoint)
            entry["checkpoint_sha256"] = local.sha256(checkpoint)
    decisions = json.dumps(selection, indent=2)
    (args.output / "validation_selection.json").write_text(decisions, encoding="utf-8")
    print("Frozen from held-out validation windows", decisions, flush=True)
    rows, test_counts = score_split(data, lock, fold_models, "test", selection)
    local.write_csv(args.output / "by_site_horizon.csv", rows)
    independent = dict(validation_windows=validation_counts, test_windows=test_counts,
                       selected_on="validation", test=summarize(rows))
    (args.output / "native_test_result.json").write_text(json.dumps(independent, indent=2), encoding="utf-8")
    (args.output / "development_result.json").write_text(decisions, encoding="utf-8")
    print(json.dumps(independent, indent=2), flush=True)


if __name__ == "__main__":
    main()
