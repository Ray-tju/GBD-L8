"""Test causal residual calibration on frozen representations from the paper checkpoints."""

from contextlib import ExitStack

import numpy as np
import torch

import evaluate_photo_paper_external as paper
import photo_few_shot_paper_anchors as anchors
import photo_few_shot_paper_context_adapt as site_context
import photo_few_shot_paper_data as native
import photo_few_shot_paper_residual as scalar
import photo_few_shot_storage as storage
import photo_paper_latent_residual as residual
import run_photo_few_shot as core
import run_photo_window_transfer as window
from photo_few_shot_data import restore_predictions
from photo_few_shot_paper_enhance import apply_anchors, balanced_support, choose_anchors, context_evidence
from photo_few_shot_paper_runner import check_alignment
from photo_few_shot_paper_source import load_checkpoints
from photo_paper_latent_features import capture


def model_bank(states, context, devices):
    assignments = [(method, devices[i % len(devices)]) for i, method in enumerate(window.METHODS)]
    return {name: (native.load_model(name, states[name], context, device), device) for name, device in assignments}


def issue_relative_input(x, padding, columns):
    """Shift both displacement levels by the same known-at-issue datum."""
    relative = x.clone()
    offset = x[:, -1:, columns[0]].masked_fill(padding, 0.0)
    for column in columns:
        relative[..., column] -= offset
    return relative


def iter_model_outputs(site, bank, dataset, physical, normalization, workers, *, relative_displacement=False):
    devices = tuple(dict.fromkeys(device for _, device in bank.values()))
    loader = native.make_loader(dataset, num_workers=workers, pin_memory=any(d.type == "cuda" for d in devices))
    decode = paper.pinn.benchmark._hybrid_to_raw
    columns = [dataset.view.input_feature_names.index(name)
               for name in ("displacement", "spatial_global_median_disp_norm")] if relative_displacement else []
    start = 0
    with ExitStack() as stack:
        captures = {method: stack.enter_context(capture(model, method)) for method, (model, _) in bank.items()}
        for index, batch in enumerate(loader):
            with torch.inference_mode():
                stop = check_alignment(batch, physical, start, normalization)
                inputs = {}
                for device in devices:
                    x, time, padding, domains = (batch[i].to(device, non_blocking=device.type == "cuda")
                                                 for i in (0, 1, 2, 6))
                    network_input = issue_relative_input(x, padding, columns) if columns else x
                    inputs[device] = x, network_input, time, padding, domains
                outputs = {}
                for method, (model, device) in bank.items():
                    x, network_input, time, padding, domains = inputs[device]
                    leads = x.new_tensor(paper.HORIZONS).expand(len(x), -1)
                    forecast = model(network_input, time, padding, leads, domains)[0]
                    decoded = decode(forecast, x, normalization.mean, normalization.std,
                                     normalization.target_mean, normalization.target_std, domains)
                    representation = captures[method].read()
                    outputs[method] = (decoded.cpu().numpy(), representation.float().cpu().numpy())
            yield slice(start, stop), outputs
            start = stop
            if index % 50 == 49:
                print(f"[{site}] scored {start:,}/{len(dataset):,} windows with frozen paper features", flush=True)
    if start != len(dataset) or start != len(physical["ids"]):
        raise ValueError(f"Incomplete aligned inference for {site}")


def support_outputs(site, bank, view, context, support, physical, audit, workers, *, relative_displacement):
    dataset = native.make_dataset(view, support, role="calibration", audit=audit, nominal_leads=True)
    batches = {method: [] for method in bank}
    for _, outputs in iter_model_outputs(site, bank, dataset, physical, context.normalization, workers,
                                         relative_displacement=relative_displacement):
        for method, pair in outputs.items():
            batches[method].append(pair)
    raw = {method: np.concatenate([pair[0] for pair in seq]) for method, seq in batches.items()}
    latent = {method: np.concatenate([pair[1] for pair in seq]) for method, seq in batches.items()}
    return raw, latent


def candidates(raw, site, arrays, audit, history_root):
    inputs = dict(arrays, h=anchors.requested_leads(arrays))
    return anchors.build_anchors(raw, site, inputs, audit, history_root=history_root)


def physical_scale(arrays, audit):
    profile = audit["normalization_profile"] or {}
    # Observed dispersion and velocity spread in the lookback window set the
    # local scale for a displacement correction; use physical units in both arms.
    scale = arrays["scale"][:, 0] * profile.get("divisor", 1.0)
    return np.broadcast_to(scale[:, None], arrays["h"].shape)


def neural_features(representation, forecast, anchor):
    return np.concatenate((representation, (forecast - anchor).astype(np.float32)[..., None]), axis=-1)


def issue_times(data, site, array_ids):
    samples = data["samples"]
    sources = np.unique(samples["source_index"][array_ids])
    if len(sources) != 1 or data["cases"][int(sources[0])]["source_id"] != site:
        raise ValueError(f"Cannot assign forecast origins to a single case for {site}")
    clock = np.asarray(data["cases"][int(sources[0])]["timestamps_ns"])
    return clock[samples["end_index"][array_ids]]


def fit_site(args, site, states, context, view, train, issues, test, audit, devices, *, view_builder):
    support, clocks = balanced_support(train, issues)
    physical = dict(support, y=restore_predictions(support["y"], audit["normalization_profile"]))
    print(f"[{site}] calibrating with {len(clocks):,} cells across {len(np.unique(clocks))} early acquisitions", flush=True)
    bank = model_bank(states, context, devices)
    relative = args.paper_relative_displacement
    frozen, latent = support_outputs(site, bank, view, context, support, physical, audit, args.paper_num_workers,
                                      relative_displacement=relative)
    alternative_context, context_info = site_context.site_context(context, view.dataset, site, audit)
    alternate_view = view_builder(view.dataset, alternative_context)
    alternate_bank = model_bank(states, alternative_context, devices)
    alternative, alternate_latent = support_outputs(site, alternate_bank, alternate_view, alternative_context,
                                                    support, physical, audit, args.paper_num_workers,
                                                    relative_displacement=relative)
    use_station, evidence = context_evidence(frozen, alternative, physical, clocks)
    if use_station:
        bank, view, context, frozen, latent = alternate_bank, alternate_view, alternative_context, alternative, alternate_latent
    del alternate_bank, alternate_view, alternate_latent

    candidate_support, features = candidates(view.dataset, site, support, audit, args.paper_history_fit)
    rules, anchor_info = choose_anchors(candidate_support, physical, clocks)
    anchor = apply_anchors(candidate_support, rules)
    y, mask = physical["y"], physical["mask"]
    support_scale = physical_scale(support, audit)
    spatial = args.paper_spatial_residual
    history_model = residual.fit(y, mask, clocks, anchor, features, residual_scale=support_scale,
                                 spatial_residual=spatial)
    fitted, scalar_fitted = {}, {}
    for method in bank:
        deep = neural_features(latent[method], frozen[method], anchor)
        fitted[method] = residual.fit(y, mask, clocks, anchor, features, latent=deep, residual_scale=support_scale,
                                      spatial_residual=spatial)
        scalar_fitted[method] = scalar.fit(y, mask, clocks, anchor, frozen[method], features=features)

    base = args.output / "adapters" / site
    base.mkdir(parents=True)
    artifacts = {"history_only": history_model} | {window.slug(m): fit for m, fit in fitted.items()}
    stored = {}
    for name, payload in artifacts.items():
        path = base / f"{name}.json"
        window.save_json(path, payload)
        stored[name] = dict(file=str(path.relative_to(args.output)), sha256=window.sha256(path))
    del latent, frozen, alternative

    candidate_test, test_features = candidates(view.dataset, site, test, audit, args.paper_history_fit)
    anchor_test = apply_anchors(candidate_test, rules)
    scales = physical_scale(test, audit)
    matched = residual.predict(history_model, anchor_test, test_features, residual_scale=scales)
    evaluation = native.make_dataset(view, test, role="test", audit=audit, nominal_leads=True)
    phases = ("frozen_network", "scalar_residual", "latent_residual")
    forecasts = {method: {phase: np.empty_like(test["y"], dtype=np.float64) for phase in phases} for method in bank}
    for rows, outputs in iter_model_outputs(site, bank, evaluation, test, context.normalization, args.paper_num_workers,
                                            relative_displacement=relative):
        for method, (raw, representation) in outputs.items():
            base_forecast, inputs = anchor_test[rows], test_features[rows]
            forecasts[method]["frozen_network"][rows] = raw
            forecasts[method]["scalar_residual"][rows] = scalar.predict(scalar_fitted[method], base_forecast, raw,
                                                                        features=inputs)
            deep = neural_features(representation, raw, base_forecast)
            forecasts[method]["latent_residual"][rows] = residual.predict(fitted[method], base_forecast, inputs,
                                                                          latent=deep, residual_scale=scales[rows])
    if spatial:
        clock = issue_times(view.dataset, site, test["ids"])
        matched = residual.center_spatial_displacement(matched, anchor_test, clock)
        for predictions in forecasts.values():
            predictions["latent_residual"] = residual.center_spatial_displacement(predictions["latent_residual"],
                                                                                   anchor_test, clock)
    controls = {"Persistence": "persistence", "Physics-Kinematic": "physics", "Linear-Trend": "linear"}
    for method, key in controls.items():
        forecasts[method] = {phase: candidate_test[key] for phase in phases}
    for method, columns in forecasts.items():
        columns["history_anchor"] = anchor_test if method in fitted else candidate_test[controls[method]]
        columns["matched_history"] = matched if method in fitted else candidate_test[controls[method]]
    return forecasts, dict(artifact_sha256=stored, calibration_rows=len(clocks), calibration_origins=len(np.unique(clocks)),
                           context=dict(station_selected=use_station, probe=evidence, candidate=context_info),
                           anchor_selection=anchor_info)


def report(site, forecasts, test):
    summaries, details = [], []
    for method in (*core.BASELINES, *window.METHODS):
        summary = dict(site=site, method=method)
        for phase, forecast in forecasts[method].items():
            scored = core.score(site, method, phase, forecast, test)
            details.extend(scored)
            for channel in core.CHANNELS:
                group = [row for row in scored if row["channel"] == channel]
                for metric in core.METRICS:
                    summary[f"{phase}_{channel}_{metric}"] = float(np.mean([row[metric] for row in group]))
        summaries.append(summary)
    print(f"\n{site} | MAE on {len(test['ids']):,} held-out windows")
    print(f"{'Method':20} {'D anchor':>10} {'D history':>10} {'D scalar':>10} {'D latent':>10} {'V latent':>10} {'C latent':>10}")
    for row in summaries:
        keys = ("history_anchor_D_MAE", "matched_history_D_MAE", "scalar_residual_D_MAE", "latent_residual_D_MAE",
                "latent_residual_V_MAE", "latent_residual_C_MAE")
        print(f"{row['method']:20}" + "".join(f" {row[key]:10.5f}" for key in keys), flush=True)
    return summaries, details


def external_episodes(args, context):
    prepared = core.prepare_dataset(args)
    raw_sources = core.select_site_datasets(args)
    views = {}
    for site in core.SITE_FOLDERS:
        train, issues, test, _, split = storage.load_site(args.prepared_data_dir, site, prepared)
        path = raw_sources[site]
        if window.sha256(path) != split["dataset_sha256"]:
            raise ValueError(f"{site}: raw archive does not match the saved calibration/test split")
        if path not in views:
            views[path] = native.make_external_view(window.load_tensor(path), context)
        yield site, views[path], train, issues, test, split


def run(args):
    if args.paper_enhance or args.paper_pretraining_ablation or args.strategy is not None:
        raise ValueError("Select the original-model latent adapter as its own evaluation mode")
    if args.paper_num_workers < 0:
        raise ValueError("The paper loader worker count cannot be negative")
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.output}")
    devices = core.parse_devices(args.devices)
    states, paths, provenance = load_checkpoints(args.paper_models, args.paper_benchmark_run, args.development_dataset)
    context = native.development_context(args.development_dataset)
    paper.validate_checkpoints(states, context.registered, False, provenance["recorded_batch_sizes"],
                               paper_release=provenance["paper_release"])
    if args.paper_latent_dev_replay:
        from photo_paper_latent_dev_data import iter_replay, make_dev_view

        episodes = iter_replay(args.development_dataset, context, cells_per_issue=16)
        view_builder = make_dev_view
    else:
        episodes = external_episodes(args, context)
        view_builder = native.make_external_view
    args.output.mkdir(parents=True, exist_ok=False)
    audit, sitewise, by_horizon = {}, [], []
    for site, view, train, issues, test, split in episodes:
        predictions, reconstruction = fit_site(args, site, states, context, view, train, issues, test, split, devices,
                                                view_builder=view_builder)
        summary, details = report(site, predictions, test)
        sitewise.extend(summary)
        by_horizon.extend(details)
        audit[site] = split | {"adapter": reconstruction}
    for method, path in paths.items():
        if window.sha256(path) != provenance["source_checkpoint_sha256"][method]:
            raise ValueError(f"Source checkpoint changed while fitting the adapter: {path}")
    tables = {"latent_adapter_sitewise.csv": sitewise, "latent_adapter_by_horizon.csv": by_horizon}
    for name, rows in tables.items():
        window.write_csv(args.output / name, rows)
    window.save_json(args.output / "latent_adapter_run.json", dict(
        **provenance, source_checkpoints_unchanged=True, calibration_hours=core.CALIBRATION_HOURS,
        forecast_horizon="nominal_requested", cadence_input="observations_through_first_issue",
        displacement_input="issue_relative" if args.paper_relative_displacement else "development_coordinates",
        displacement_residual="acquisition_centered" if args.paper_spatial_residual else "unconstrained_location",
        history_fit=str(args.paper_history_fit) if args.paper_history_fit else None,
        prepared_manifest_sha256=None if args.paper_latent_dev_replay else
        window.sha256(args.prepared_data_dir / "manifest.json"),
        test_origin_policy="development_validation_episodes" if args.paper_latent_dev_replay else
        "all_valid_origins_after_cutoff", sites=audit,
        output_sha256={name: window.sha256(args.output / name) for name in tables},
    ))
    print(f"\nSaved residual adapters and score tables in {args.output}", flush=True)
