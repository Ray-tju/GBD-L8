"""Evaluate the original seven PHOTO methods with development-calibrated neural corrections."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path

import numpy as np
import torch

import evaluate_photo_paper_external as paper
import photo_few_shot_paper_data as native
import photo_zero_shot_network_policy as correction
from landslide_sota.site_names import LEGACY_TO_PAPER, PAPER_TO_LEGACY, translate_site_names
import run_photo_few_shot as core
import run_photo_window_transfer as window
from photo_few_shot_paper_domain_transfer import RelativeInference
from photo_few_shot_paper_runner import ForecastPair, evaluate_pairs
from photo_few_shot_paper_source import load_checkpoints
from photo_paper_latent_dev_data import iter_replay
from run_photo_zero_shot_history import DISPLAY_METRICS, history_forecasts_and_features


DEV_CELLS_PER_ISSUE = 32
CONTROL_KEYS = {"Persistence": "persistence", "Physics-Kinematic": "physics", "Linear-Trend": "linear"}


def model_pairs(states, context, devices):
    pairs = {}
    for i, method in enumerate(window.METHODS):
        device = devices[i % len(devices)]
        model = native.load_model(method, states[method], context, device)
        relative = RelativeInference(model, context.development_view.input_feature_names).eval()
        pairs[method] = ForecastPair(model, relative, device)
    return pairs


def predictions(site, view, selected, audit, context, pairs, workers, *, adaptive, capture_physics):
    dataset = native.make_dataset(view, selected, role="test", audit=audit, nominal_leads=True)
    physics = np.empty_like(selected["y"]) if capture_physics else None
    neural = evaluate_pairs(site, pairs, dataset, selected, context.normalization, workers,
                            nominal_leads=True, pinn_physics=physics)
    histories, history_features = history_forecasts_and_features(view.dataset, site, selected, audit)
    state = history_features[..., [2, 1, 6]] if adaptive else None
    return histories, neural, state, physics


def training_episodes(args, context, pairs, *, replay=iter_replay, hindcast=False):
    for site, view, _, _, selected, audit in replay(args.development_dataset, context,
                                                     cells_per_issue=DEV_CELLS_PER_ISSUE):
        print(f"[{LEGACY_TO_PAPER.get(site, site)}] calibrating correction on {len(selected['ids']):,} development validation windows", flush=True)
        histories, neural, state, physics = predictions(site, view, selected, audit, context, pairs, args.paper_num_workers,
                                                         adaptive=args.adaptive_correction, capture_physics=args.tcn_kinematic)
        targets = {key: selected[key] for key in ("y", "mask")}
        if state is not None:
            targets["state"] = state
        if args.tcn_kinematic:
            targets["issue_ns"] = selected["issue_ns"]
            targets["physics"] = physics
        if (args.tcn_refinement or args.reliability or args.increment_correction or args.velocity_consistency
                or args.joint_calibration or args.pinn_motion):
            reference_keys = ("recent_history", "robust_history", "physics", "linear", "persistence")
            targets["references"] = {key: histories[key] for key in reference_keys}
        if hindcast:
            from photo_zero_shot_pinn_hindcast import build_hindcasts

            targets["references"]["hindcast"] = build_hindcasts(
                view.dataset, site, selected["ids"], recent=args.pinn_hindcast_recent or args.pinn_hindcast_learned
            )
            if args.pinn_hindcast_nonlinear:
                from photo_zero_shot_joint_base import build_motion_phase

                targets["references"]["motion_phase"] = build_motion_phase(view.dataset, site, selected["ids"])
        yield site, targets, histories["weighted_history"], neural


def macro(rows):
    return {f"{channel}_{metric}": float(np.mean([row[metric] for row in rows if row["channel"] == channel]))
            for channel in core.CHANNELS for metric in core.METRICS}


def score_site(site, selected, histories, neural, policy, state=None, physics=None):
    summaries, details = [], []
    anchor = histories["weighted_history"]
    if state is not None:
        from photo_zero_shot_state_policy import predict
    else:
        predict = correction.predict
    kinematic = policy.get("tcn_kinematic")
    if kinematic is not None:
        from photo_zero_shot_pinn_kinematic import predict as reconcile
    model_residual = policy.get("model_residual")
    if model_residual is not None:
        from photo_zero_shot_dev_residual import predict as adjust_displacement
    tcn_refinement = policy.get("tcn_refinement")
    if tcn_refinement is not None:
        from photo_zero_shot_pinn_refinement import predict as refine_tcn
    reliability = policy.get("reliability")
    if reliability is not None:
        from photo_zero_shot_reliability import predict as reliability_adjust
    increment = policy.get("increment_correction")
    if increment is not None:
        from photo_zero_shot_increment import predict as increment_adjust
    velocity = policy.get("velocity_consistency")
    if velocity is not None:
        from photo_zero_shot_velocity_consistency import predict as velocity_adjust
    joint_displacement = policy.get("joint_displacement")
    coherence = policy.get("coherence_innovation")
    if joint_displacement is not None:
        from photo_zero_shot_joint_displacement import predict as joint_displacement_adjust
    if coherence is not None:
        from photo_zero_shot_coherence_innovation import predict as coherence_adjust
    pinn_motion = policy.get("pinn_motion")
    if pinn_motion is not None:
        from photo_zero_shot_pinn_motion import predict as pinn_motion_adjust
    pinn_regime = policy.get("pinn_regime")
    if pinn_regime is not None:
        from photo_zero_shot_pinn_regime import predict as pinn_regime_adjust
    pinn_hindcast = policy.get("pinn_hindcast")
    if pinn_hindcast is not None:
        from photo_zero_shot_pinn_hindcast import predict as pinn_hindcast_adjust
    pinn_hindcast_learned = policy.get("pinn_hindcast_learned")
    if pinn_hindcast_learned is not None:
        from photo_zero_shot_pinn_hindcast_learned import predict as pinn_hindcast_learned_adjust
    pinn_hindcast_nonlinear = policy.get("pinn_hindcast_nonlinear")
    if pinn_hindcast_nonlinear is not None:
        from photo_zero_shot_pinn_hindcast_nonlinear import predict as pinn_hindcast_nonlinear_adjust
    for method in (*core.BASELINES, *window.METHODS):
        if method in neural:
            absolute, relative = neural[method]
            args = (policy, method, anchor, absolute, relative)
            forecast = predict(*args, state) if state is not None else predict(*args)
            matched_reference = anchor
            if method == "TCN-PINN" and kinematic is not None:
                forecast = reconcile(kinematic, forecast, anchor, absolute, relative, issue_ns=selected["issue_ns"],
                                     physics=physics)
            if model_residual is not None:
                forecast = adjust_displacement(model_residual, method, forecast, anchor, absolute, relative, state)
            if method == "TCN-PINN" and tcn_refinement is not None:
                previous = forecast
                forecast, matched_reference = refine_tcn(tcn_refinement, previous, histories, state, selected["issue_ns"])
            if reliability is not None:
                previous = forecast
                forecast = reliability_adjust(reliability, method, previous, matched_reference, histories)
            if increment is not None or velocity is not None:
                previous = forecast
                forecast = previous.copy()
                if increment is not None:
                    adjusted = increment_adjust(increment, method, previous, matched_reference, absolute, relative,
                                                histories)
                    forecast[..., 0] = adjusted[..., 0]
                if velocity is not None:
                    adjusted = velocity_adjust(velocity, method, previous, histories)
                    forecast[..., 1] = adjusted[..., 1]
            if joint_displacement is not None or coherence is not None:
                previous = forecast
                forecast = previous.copy()
                if joint_displacement is not None:
                    adjusted = joint_displacement_adjust(joint_displacement, method, previous, matched_reference,
                                                         absolute, relative, histories, state)
                    forecast[..., 0] = adjusted[..., 0]
                if coherence is not None:
                    adjusted = coherence_adjust(coherence, method, previous, absolute, relative, histories, state)
                    forecast[..., 2] = adjusted[..., 2]
            if method == "TCN-PINN" and pinn_motion is not None:
                previous = forecast
                forecast = pinn_motion_adjust(pinn_motion, previous, matched_reference, histories, state)
            if method == "TCN-PINN" and pinn_regime is not None:
                previous = forecast
                forecast = pinn_regime_adjust(pinn_regime, previous, matched_reference, histories, state)
            if method == "TCN-PINN" and pinn_hindcast is not None:
                previous = forecast
                forecast = pinn_hindcast_adjust(pinn_hindcast, previous, matched_reference, histories, state)
            if method == "TCN-PINN" and pinn_hindcast_learned is not None:
                previous = forecast
                forecast = pinn_hindcast_learned_adjust(pinn_hindcast_learned, previous, matched_reference,
                                                       histories, state)
            if method == "TCN-PINN" and pinn_hindcast_nonlinear is not None:
                previous = forecast
                forecast = pinn_hindcast_nonlinear_adjust(pinn_hindcast_nonlinear, previous, matched_reference,
                                                         histories, state)
        else:
            forecast = histories[CONTROL_KEYS[method]]
        rows = core.score(site, method, "zero_shot", forecast, selected)
        metrics = macro(rows)
        summaries.append(dict(site=site, method=method, windows=len(selected["ids"])) | metrics)
        details.extend(rows)
    return summaries, details


def print_site(site, rows):
    columns = [f"{channel}_{metric}" for channel in core.CHANNELS for metric in DISPLAY_METRICS]
    print(f"\n{LEGACY_TO_PAPER.get(site, site)} | zero-shot | {rows[0]['windows']:,} windows | D (mm), V (mm/min), C (1)")
    print(f"{'Method':20}" + "".join(f" {column:>10}" for column in columns))
    for row in rows:
        print(f"{row['method']:20}" + "".join(f" {row[column]:10.5f}" for column in columns))


def full_test_cases(args, context):
    from photo_few_shot_data import reference_scale_from_development
    from photo_zero_shot_full_cohort import iter_sites

    reference_scale = reference_scale_from_development(args.development_dataset)
    seen = set()
    for path in args.external_dataset or [core.NATIVE_DATASET]:
        digest = window.sha256(path)
        view = native.make_external_view(window.load_tensor(path), context)
        for site, external_view, test, audit in iter_sites(view, digest, reference_scale):
            if site in seen:
                raise ValueError(f"Multiple external archives supply {site}")
            seen.add(site)
            yield site, external_view, test, audit


def fit_upstream(args, episodes):
    policy = correction.fit(episodes)
    if args.adaptive_correction:
        from photo_zero_shot_state_policy import fit

        policy = fit(episodes, policy)
    if args.tcn_kinematic:
        from photo_zero_shot_pinn_kinematic import fit as fit_kinematic

        policy["tcn_kinematic"] = fit_kinematic(episodes, policy, objective=args.tcn_objective)
    if args.tcn_refinement:
        from photo_zero_shot_pinn_refinement import fit as fit_refinement

        policy["tcn_refinement"] = fit_refinement(episodes, policy)
    if args.model_residual:
        from photo_zero_shot_dev_residual import fit as fit_model_residual

        policy["model_residual"] = fit_model_residual(episodes, policy)
    if args.reliability:
        from photo_zero_shot_reliability import fit as fit_reliability

        print("Validating displacement correction gains in development site groups.", flush=True)
        policy["reliability"] = fit_reliability(episodes, policy)
    if args.increment_correction:
        from photo_zero_shot_increment import fit as fit_increment

        print("Validating the 60-to-120-minute displacement increment.", flush=True)
        policy["increment_correction"] = fit_increment(episodes, policy)
    if args.velocity_consistency:
        from photo_zero_shot_velocity_consistency import fit as fit_velocity

        print("Validating velocity corrections against the forecast trajectory.", flush=True)
        policy["velocity_consistency"] = fit_velocity(episodes, policy)
    if args.joint_calibration:
        from photo_zero_shot_coherence_innovation import fit as fit_coherence
        from photo_zero_shot_joint_displacement import fit as fit_joint_displacement

        print("Validating cross-channel displacement and causal coherence corrections.", flush=True)
        policy["joint_displacement"] = fit_joint_displacement(episodes, policy)
        policy["coherence_innovation"] = fit_coherence(episodes, policy)
    if args.pinn_motion:
        from photo_zero_shot_pinn_motion import fit as fit_pinn_motion

        print("Validating motion-dependent TCN-PINN displacement refinements.", flush=True)
        policy["pinn_motion"] = fit_pinn_motion(episodes, policy)
    return policy


def load_locked_upstream(args, provenance):
    directory = args.reuse_calibration_from
    audit = window.read(directory / "run.json")
    path = directory / "correction_policy.json"
    digest = window.sha256(path)
    expected = dict(
        source_checkpoint_sha256=provenance["source_checkpoint_sha256"],
        selection_partition="registered_development_validation",
        external_calibration_labels_used=False,
        validation_cells_per_issue=DEV_CELLS_PER_ISSUE,
        forecast_horizons_minutes=[int(h) for h in window.HORIZONS],
        tcn_objective=args.tcn_objective if args.tcn_kinematic else None,
    )
    for name in ("adaptive_correction", "tcn_kinematic", "tcn_refinement", "model_residual", "reliability",
                 "increment_correction", "velocity_consistency", "joint_calibration", "pinn_motion"):
        expected[name] = getattr(args, name)
    if audit.get("policy_sha256") != digest or any(audit.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Locked policy does not match source checkpoints and calibration flags: {directory}")
    policy = translate_site_names(window.read(path), PAPER_TO_LEGACY)
    if args.pinn_hindcast_learned:
        hindcast = policy.get("pinn_hindcast", {})
        if hindcast.get("schema") != "photo_zero_shot_pinn_hindcast_v2" or hindcast.get("external_labels_used") is not False:
            raise ValueError("Learned residual replay needs the adaptive source-only hindcast policy")
    else:
        policy.pop("pinn_hindcast", None)
    if args.pinn_hindcast_nonlinear:
        learned = policy.get("pinn_hindcast_learned", {})
        if (learned.get("schema") != "photo_zero_shot_pinn_hindcast_learned_v1"
                or learned.get("external_labels_used") is not False):
            raise ValueError("Nonlinear residual replay requires the learned source-only hindcast policy")
    else:
        policy.pop("pinn_hindcast_learned", None)
    policy.pop("pinn_hindcast_nonlinear", None)
    policy.pop("pinn_regime", None)
    print(f"Reusing verified development calibration from {directory}.", flush=True)
    return policy, digest


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.output}")
    if args.paper_num_workers < 0:
        raise ValueError("The paper loader worker count cannot be negative")
    torch.set_num_threads(2)
    devices = core.parse_devices(args.devices)
    states, paths, provenance = load_checkpoints(args.paper_models, args.paper_benchmark_run, args.development_dataset)
    context = native.development_context(args.development_dataset)
    paper.validate_checkpoints(states, context.registered, False, provenance["recorded_batch_sizes"],
                               paper_release=provenance["paper_release"])
    pairs = model_pairs(states, context, devices)
    parent_digest = None
    if args.reuse_calibration_from is None:
        print("Preparing eight-site validation replays for the frozen models.", flush=True)
        policy = fit_upstream(args, list(training_episodes(args, context, pairs)))
    else:
        policy, parent_digest = load_locked_upstream(args, provenance)
    if args.pinn_regime or args.pinn_hindcast:
        from photo_zero_shot_full_dev import iter_full_replay

        if args.pinn_hindcast:
            from photo_zero_shot_pinn_hindcast import fit as fit_trend
            stage = "pinn_hindcast"
            fit_options = {"adaptive": args.pinn_hindcast_adaptive, "recent": args.pinn_hindcast_recent}
        else:
            from photo_zero_shot_pinn_regime import fit as fit_trend
            stage = "pinn_regime"
            fit_options = {}
        print("Replaying complete registered validation periods for TCN-PINN trend calibration.", flush=True)
        full_validation = list(training_episodes(args, context, pairs, replay=iter_full_replay,
                                                 hindcast=args.pinn_hindcast))
        if stage not in policy:
            policy[stage] = fit_trend(full_validation, policy, **fit_options)
        development_windows = {
            site: len(targets["mask"]) for site, targets, _, _ in full_validation
        }
        if args.pinn_hindcast_learned:
            from photo_zero_shot_pinn_hindcast_learned import fit as fit_residual

            if "pinn_hindcast_learned" not in policy:
                print("Validating the learned TCN-PINN hindcast residual.", flush=True)
                policy["pinn_hindcast_learned"] = fit_residual(
                    full_validation, policy, adaptive=args.pinn_hindcast_learned_adaptive
                )
                policy["pinn_hindcast_learned"]["development_windows_by_site"] = development_windows
            if args.pinn_hindcast_nonlinear:
                from photo_zero_shot_pinn_hindcast_nonlinear import fit as fit_nonlinear

                print("Validating a nonlinear TCN-PINN residual.", flush=True)
                policy["pinn_hindcast_nonlinear"] = fit_nonlinear(full_validation, policy)
                policy["pinn_hindcast_nonlinear"]["development_windows_by_site"] = development_windows
        else:
            policy[stage]["development_windows_by_site"] = development_windows
    args.output.mkdir(parents=True, exist_ok=False)
    policy_path = args.output / "correction_policy.json"
    window.save_json(policy_path, translate_site_names(policy))
    policy_digest = window.sha256(policy_path)
    print("Development correction locked. Scoring every eligible external origin.", flush=True)
    cohorts = full_test_cases(args, context)
    prepared_digest = None
    summaries, by_horizon, audits = [], [], {}
    for site, view, test, audit in cohorts:
        histories, neural, state, physics = predictions(site, view, test, audit, context, pairs, args.paper_num_workers,
                                                         adaptive=args.adaptive_correction, capture_physics=args.tcn_kinematic)
        if args.pinn_hindcast:
            from photo_zero_shot_pinn_hindcast import build_hindcasts

            histories["hindcast"] = build_hindcasts(
                view.dataset, site, test["ids"], recent=args.pinn_hindcast_recent or args.pinn_hindcast_learned
            )
            if args.pinn_hindcast_nonlinear:
                from photo_zero_shot_joint_base import build_motion_phase

                histories["motion_phase"] = build_motion_phase(view.dataset, site, test["ids"])
        metrics, details = score_site(site, test, histories, neural, policy, state, physics)
        summaries.extend(metrics)
        by_horizon.extend(details)
        audits[site] = dict(test_windows=len(test["ids"]), test_windows_by_horizon=audit["test_windows_by_horizon"],
                            dataset_sha256=audit["dataset_sha256"], test_ids_sha256=audit["test_ids_sha256"])
        if args.full_period:
            for key in ("first_issue_utc", "last_issue_utc", "test_origins_by_horizon", "test_origin_policy"):
                audits[site][key] = audit[key]
        print_site(site, metrics)

    if window.sha256(policy_path) != policy_digest:
        raise ValueError("The development correction changed during external testing")
    for method, path in paths.items():
        if window.sha256(path) != provenance["source_checkpoint_sha256"][method]:
            raise ValueError(f"The original checkpoint changed for {method}: {path}")
    tables = {"sitewise.csv": summaries, "by_horizon.csv": by_horizon}
    for name, rows in tables.items():
        window.write_csv(args.output / name, translate_site_names(rows))
    window.save_json(args.output / "run.json", dict(
        **provenance, policy_sha256=policy_digest, selection_partition="registered_development_validation",
        validation_cells_per_issue=DEV_CELLS_PER_ISSUE, external_calibration_labels_used=False,
        adaptive_correction=args.adaptive_correction,
        model_residual=args.model_residual,
        tcn_kinematic=args.tcn_kinematic, tcn_objective=args.tcn_objective if args.tcn_kinematic else None,
        tcn_refinement=args.tcn_refinement,
        reliability=args.reliability,
        increment_correction=args.increment_correction, velocity_consistency=args.velocity_consistency,
        joint_calibration=args.joint_calibration,
        pinn_motion=args.pinn_motion,
        pinn_regime=args.pinn_regime,
        pinn_hindcast=args.pinn_hindcast,
        pinn_hindcast_adaptive=args.pinn_hindcast_adaptive,
        pinn_hindcast_recent=args.pinn_hindcast_recent,
        pinn_hindcast_learned=args.pinn_hindcast_learned,
        pinn_hindcast_learned_adaptive=args.pinn_hindcast_learned_adaptive,
        pinn_hindcast_nonlinear=args.pinn_hindcast_nonlinear,
        calibration_parent_sha256=parent_digest,
        test_scope="full_period" if args.full_period else "prepared_holdout",
        forecast_horizons_minutes=[int(h) for h in window.HORIZONS],
        cadence_input="observations_through_first_issue", aggregation="equal_horizons_within_site",
        prepared_manifest_sha256=prepared_digest, sites=translate_site_names(audits),
        output_sha256={name: window.sha256(args.output / name) for name in tables},
    ))
    print(f"\nSaved seven-method results in {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--paper-models", type=Path, help="Directory holding the four original Table 4 checkpoints")
    models.add_argument("--paper-benchmark-run", type=Path, help="Audited eight-site retrain with original architecture")
    parser.add_argument("--development-dataset", type=Path, default=core.DEVELOPMENT)
    parser.add_argument("--external-dataset", action="append", type=Path, help="Raw external archive; repeat for separate tensors")
    parser.add_argument("--full-period", action="store_true",
                        help="Evaluate every eligible original external window before the event boundary")
    parser.add_argument("--devices", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--paper-num-workers", type=int, default=0)
    parser.add_argument("--adaptive-correction", action="store_true",
                        help="Test development-validated changes to gain according to the issuing window")
    parser.add_argument("--model-residual", action="store_true",
                        help="Apply a held-out-development-validated, method-specific displacement correction")
    parser.add_argument("--reliability", action="store_true",
                        help="Validate displacement correction gains based on the issuing trajectory")
    parser.add_argument("--increment-correction", action="store_true",
                        help="Validate a bounded correction to the 60-to-120-minute displacement increment")
    parser.add_argument("--velocity-consistency", action="store_true",
                        help="Validate velocity corrections using the predicted displacement trajectory")
    parser.add_argument("--joint-calibration", action="store_true",
                        help="Validate cross-channel displacement and causal coherence corrections")
    parser.add_argument("--pinn-motion", action="store_true",
                        help="Validate motion-dependent TCN-PINN displacement corrections")
    trend = parser.add_mutually_exclusive_group()
    trend.add_argument("--pinn-regime", action="store_true",
                       help="Validate TCN-PINN trend corrections across complete development validation periods")
    trend.add_argument("--pinn-hindcast", action="store_true",
                       help="Validate TCN-PINN corrections informed by hindcasts within the observation window")
    trend.add_argument("--pinn-hindcast-adaptive", action="store_true",
                       help="Also validate reliability-dependent corrections using nominal-lead hindcasts")
    trend.add_argument("--pinn-hindcast-recent", action="store_true",
                       help="Validate recency-weighted hindcasts against the original and adaptive candidates")
    trend.add_argument("--pinn-hindcast-learned", action="store_true",
                       help="Validate a learned TCN-PINN residual over the adaptive hindcast")
    trend.add_argument("--pinn-hindcast-learned-adaptive", action="store_true",
                       help="Validate evidence-dependent gains for the learned TCN-PINN residual")
    trend.add_argument("--pinn-hindcast-nonlinear", action="store_true",
                       help="Validate a bounded nonlinear residual over the learned TCN-PINN forecast")
    parser.add_argument("--reuse-calibration-from", type=Path,
                        help="Reuse the verified upstream correction policy from a previous run directory")
    parser.add_argument("--tcn-kinematic", action="store_true",
                        help="Validate a kinematic correction to TCN-PINN displacement at the longest lead")
    parser.add_argument("--tcn-refinement", action="store_true",
                        help="Validate TCN-PINN's long-lead reference and spatial refinements")
    parser.add_argument("--tcn-objective", choices=("mae", "p95"), default="mae",
                        help="Rank passing TCN-PINN candidates by development MAE or P95AE")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = core.ROOT / "outputs" / f"zero_shot_networks_{stamp}"
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("PHOTO_RUN_DIR") or output))
    args = parser.parse_args()
    args.full_period = True
    if args.pinn_hindcast_learned_adaptive or args.pinn_hindcast_nonlinear:
        args.pinn_hindcast_learned = True
    if args.pinn_hindcast_recent or args.pinn_hindcast_learned:
        args.pinn_hindcast_adaptive = True
    if args.pinn_hindcast_adaptive:
        args.pinn_hindcast = True
    if args.reuse_calibration_from is not None and not (args.pinn_regime or args.pinn_hindcast):
        parser.error("--reuse-calibration-from requires a TCN-PINN trend calibration")
    if (args.pinn_regime or args.pinn_hindcast) and not args.pinn_motion:
        parser.error("--pinn-regime and --pinn-hindcast require --pinn-motion")
    if args.paper_models is None and args.paper_benchmark_run is None:
        args.paper_models = core.ROOT / "data/paper_release/models"
    if args.tcn_refinement:
        if args.model_residual:
            parser.error("Choose one of --tcn-refinement and --model-residual")
        args.tcn_kinematic = True
    if args.tcn_kinematic:
        args.adaptive_correction = True
    elif args.tcn_objective != "mae":
        parser.error("--tcn-objective requires --tcn-kinematic")
    if args.model_residual:
        if (args.reliability or args.increment_correction or args.velocity_consistency
                or args.joint_calibration or args.pinn_motion):
            parser.error("--model-residual cannot be stacked with reliability or trajectory corrections")
        args.adaptive_correction = True
    if args.reliability or args.joint_calibration or args.pinn_motion:
        args.adaptive_correction = True
    run(args)


if __name__ == "__main__":
    main()
