"""Continue the original paper weights in a site-agnostic forecasting task."""

import numpy as np
import torch

import evaluate_photo_paper_external as paper
import photo_few_shot_paper_data as native
import run_photo_few_shot as core
import run_photo_window_transfer as window
from photo_few_shot_paper_anchors import prospective_controls
from photo_few_shot_paper_heads import adapt
from photo_few_shot_paper_latent import external_episodes, issue_relative_input
from photo_few_shot_paper_runner import ForecastPair, evaluate_pairs
from photo_few_shot_paper_source import load_checkpoints
from photo_paper_domain_training import GaugeCentered, gauge_columns, prepare_training_view


DEVELOPMENT_STEPS = 384
DEVELOPMENT_LR = 8e-5
BATCH_SIZE = 128
SEED = 42


class RelativeInference(torch.nn.Module):
    """Keep the archived displacement datum available to the raw-unit decoder."""

    def __init__(self, model, names):
        super().__init__()
        self.model = model
        self.columns = gauge_columns(names)

    def forward(self, x, time, padding, horizons, domain):
        return self.model(issue_relative_input(x, padding, self.columns), time, padding, horizons, domain)


def save_weight(output, method, model, state, source_digest):
    path = output / f"{window.slug(method)}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".tmp")
    torch.save(dict(method=method, source_checkpoint_sha256=source_digest, config=state["config"],
                    input_coordinates="issue_relative", model={k: v.detach().cpu() for k, v in model.state_dict().items()}),
               staged)
    staged.replace(path)
    return dict(file=str(path), sha256=window.sha256(path))


def continue_development(args, states, context, devices, provenance):
    training, clocks, audit = prepare_training_view(args.development_dataset, context)
    source, continued = {}, {}
    updates = {}
    for i, (method, state) in enumerate(states.items()):
        device = devices[i % len(devices)]
        previous = native.load_model(method, state, context, device)
        source[method] = (previous, device)
        print(f"{method} | continuing on eight-site training windows, {DEVELOPMENT_STEPS} updates on {device}", flush=True)
        model, record = adapt(method, previous, training, clocks, device, cfg=paper.external.checkpoint_config(state),
                              steps=DEVELOPMENT_STEPS, batch_size=BATCH_SIZE, learning_rate=DEVELOPMENT_LR,
                              seed=SEED, scope="all_except_embeddings", nominal_leads=True)
        continued[method] = model
        artifact = save_weight(args.output / "weights" / "development", method, model, state,
                               provenance["source_checkpoint_sha256"][method])
        updates[method] = record | {"artifact": artifact}
    return source, continued, audit | {"updates": updates}


def calibrate_site(args, site, states, source, continued, view, train, issues, split, provenance):
    dataset = GaugeCentered(native.make_dataset(view, train, role="calibration", audit=split, nominal_leads=True))
    pairs, weights = {}, {}
    for method, (model, device) in source.items():
        state = states[method]
        cfg = paper.external.checkpoint_config(state)
        previous, control = adapt(method, model, dataset, issues, device, cfg=cfg, nominal_leads=True)
        updated, record = adapt(method, continued[method], dataset, issues, device, cfg=cfg, nominal_leads=True)
        names = view.input_feature_names
        pairs[method] = ForecastPair(RelativeInference(previous, names).eval(), RelativeInference(updated, names).eval(), device)
        artifact = save_weight(args.output / "weights" / site, method, updated, state,
                               provenance["source_checkpoint_sha256"][method])
        weights[method] = dict(original_start=control, domain_neutral_start=record, artifact=artifact)
    return pairs, weights


def run(args):
    if args.paper_enhance or args.paper_pretraining_ablation or args.paper_history_fit is not None or args.strategy is not None:
        raise ValueError("Select the original-model domain transfer as its own direct-network evaluation mode")
    if args.paper_num_workers < 0:
        raise ValueError("The paper loader worker count cannot be negative")
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.output}")
    devices = core.parse_devices(args.devices)
    states, paths, provenance = load_checkpoints(args.paper_models, args.paper_benchmark_run, args.development_dataset)
    context = native.development_context(args.development_dataset)
    paper.validate_checkpoints(states, context.registered, False, provenance["recorded_batch_sizes"],
                               paper_release=provenance["paper_release"])
    args.output.mkdir(parents=True, exist_ok=False)
    source, continued, development = continue_development(args, states, context, devices, provenance)
    summary, detailed, audits = [], [], {}
    for site, view, train, issues, test, split in external_episodes(args, context):
        print(f"[{site}] updating forecast heads under matched four-hour calibration", flush=True)
        pairs, record = calibrate_site(args, site, states, source, continued, view, train, issues, split, provenance)
        test_view = native.make_dataset(view, test, role="test", audit=split, nominal_leads=True)
        forecasts = evaluate_pairs(site, pairs, test_view, test, context.normalization, args.paper_num_workers, nominal_leads=True)
        controls = prospective_controls(view.dataset, site, test)
        for method in (*core.BASELINES, *window.METHODS):
            before, after = forecasts[method] if method in forecasts else (controls[method], controls[method])
            original = core.score(site, method, "paper_plus_few_shot", before, test)
            neutral = core.score(site, method, "domain_neutral_plus_few_shot", after, test)
            detailed.extend(original + neutral)
            row = dict(site=site, method=method)
            for rows in (original, neutral):
                phase = rows[0]["setting"]
                for channel in core.CHANNELS:
                    scored = [r for r in rows if r["channel"] == channel]
                    for metric in core.METRICS:
                        row[f"{phase}_{channel}_{metric}"] = float(np.mean([r[metric] for r in scored]))
            summary.append(row)
            before_mae = row["paper_plus_few_shot_D_MAE"]
            after_mae = row["domain_neutral_plus_few_shot_D_MAE"]
            print(f"[{site}] {method:20} D MAE {before_mae:.5f} -> {after_mae:.5f}", flush=True)
        audits[site] = split | {"head_updates": record}
    for method, path in paths.items():
        if window.sha256(path) != provenance["source_checkpoint_sha256"][method]:
            raise ValueError(f"Source checkpoint changed during domain transfer: {path}")
    tables = {"domain_transfer_sitewise.csv": summary, "domain_transfer_by_horizon.csv": detailed}
    for name, table in tables.items():
        window.write_csv(args.output / name, table)
    window.save_json(args.output / "domain_transfer_run.json", dict(
        **provenance, source_checkpoints_unchanged=True, development_training=development,
        next_stage="matched forecast head calibration", external_calibration_hours=core.CALIBRATION_HOURS,
        forecast_horizons="nominal_requested", input_coordinates="issue_relative", sites=audits,
        output_sha256={name: window.sha256(args.output / name) for name in tables},
    ))
    print(f"\nSaved domain-neutral transfer weights and score tables in {args.output}", flush=True)
