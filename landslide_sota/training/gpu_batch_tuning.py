"""Measure a useful CUDA batch size without changing the training model.

Only development/training windows may be supplied here. The probe uses the
native FP32 objective, full physics terms and two AdamW steps on a disposable
model copy. There is no gradient accumulation or artificial memory padding.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import gc
import json
import math
from pathlib import Path
import random
from typing import Callable

import numpy as np
import torch

from ..data.robust_v2_forecast import robust_forecast_collate
from .losses import loss_fn
from .time_training import _domain_stat_tensor, _last_observed_dt_minutes


def add_batch_probe_options(parser):
    parser.add_argument("--auto-batch", action="store_true",
                        help="Measure and choose a training batch on the assigned CUDA device.")
    parser.add_argument("--gpu-memory-fraction", type=float, default=.90,
                        help="Maximum fraction of total GPU memory targeted by the probe.")
    parser.add_argument("--max-auto-batch-size", type=int, default=8192,
                        help="Largest training batch the probe may choose.")


def tune_training_batch(args, model, dataset, cfg, device, normalization, horizons, output):
    """Tune activation memory with real history while preserving the optimizer recipe."""
    if device.type != "cuda":
        raise ValueError("--auto-batch requires a CUDA device")
    if not .1 <= args.gpu_memory_fraction <= .95:
        raise ValueError("--gpu-memory-fraction must be between 0.10 and 0.95")
    maximum = min(args.max_auto_batch_size, cfg.samples_per_epoch)
    if maximum < 32:
        raise ValueError("Automatic batching requires a batch limit and a sampling budget of at least 32")
    report = probe_model_batch_sizes(
        model, dataset, cfg, device, normalization.mean, normalization.std, horizons,
        target_mean=normalization.target_mean, target_std=normalization.target_std,
        reference_batch_size=max(512, cfg.batch_size), max_batch_size=maximum,
        target_fraction=args.gpu_memory_fraction, max_trials=12,
    )
    batch_size = report["selected_batch_size"]
    steps = math.ceil(cfg.samples_per_epoch / batch_size)
    report.update(formal_reference_batch_size=cfg.batch_size, samples_per_epoch=cfg.samples_per_epoch,
                  optimizer_steps_per_epoch=steps)
    (Path(output) / "batch_probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    selected = report["selected_measurement"]
    print(f"auto_batch_selected device={device} batch_size={batch_size} "
          f"peak_reserved_plus_other_GiB={selected['peak_used_bytes'] / 1024**3:.2f} "
          f"samples_per_epoch={cfg.samples_per_epoch} optimizer_steps_per_epoch={steps}", flush=True)
    return batch_size


@contextmanager
def preserve_random_state(device: torch.device | None = None):
    """Keep probing from consuming the real run's random-number streams."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = None
    if device is not None and device.type == "cuda":
        cuda_state = torch.cuda.get_rng_state(device)
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)


def choose_batch_size(
    probe: Callable[[int], dict],
    *,
    memory_budget_bytes: int,
    reference_batch_size: int,
    max_batch_size: int,
    min_batch_size: int = 32,
    max_trials: int = 8,
    alignment: int = 32,
) -> dict:
    """Bounded monotone search over measured total-device memory usage.

    ``probe`` returns ``peak_used_bytes`` including any other GPU occupants.
    Only CUDA out-of-memory errors are recoverable; unrelated failures surface
    immediately. The search does not reserve unused memory to meet its target.
    """
    if min(reference_batch_size, max_batch_size, min_batch_size, max_trials, alignment) < 1:
        raise ValueError("Batch sizes, alignment and trial count must be positive")
    if memory_budget_bytes < 1:
        raise ValueError("Memory budget must be positive")
    minimum = min(int(min_batch_size), int(max_batch_size))
    maximum = int(max_batch_size)
    candidate = min(max(int(reference_batch_size), minimum), maximum)
    trials: list[dict] = []
    best = None
    lower = 0
    upper = None
    seen = set()
    for _ in range(int(max_trials)):
        if candidate in seen:
            break
        seen.add(candidate)
        try:
            measurement = dict(probe(candidate))
            peak = int(measurement["peak_used_bytes"])
            if peak < 0:
                raise ValueError("Probe returned a negative memory measurement")
            accepted = peak <= int(memory_budget_bytes)
            trial = dict(measurement, batch_size=candidate,
                         status="accepted" if accepted else "above_memory_target")
        except torch.OutOfMemoryError as error:
            accepted = False
            trial = dict(batch_size=candidate, status="cuda_out_of_memory", error=str(error))
        trials.append(trial)
        # Clear traceback-owned tensors before the next attempt after an OOM.
        gc.collect()
        if accepted:
            best = trial
            lower = candidate
            if candidate == maximum:
                break
        else:
            upper = candidate if upper is None else min(upper, candidate)
        if best is None:
            if candidate <= minimum:
                break
            candidate = max(minimum, candidate // 2)
            continue
        if upper is None:
            candidate = min(maximum, max(candidate + alignment, candidate * 2))
            continue
        if upper - lower <= alignment:
            break
        candidate = ((lower + upper) // 2 // alignment) * alignment
        if candidate <= lower:
            break
    if best is None:
        raise RuntimeError(
            f"No measured batch fitted the memory budget; tried {[r['batch_size'] for r in trials]}"
        )
    return dict(selected_batch_size=int(best["batch_size"]), selected_measurement=best, trials=trials)


def longest_window_positions(dataset, maximum: int) -> np.ndarray:
    """Choose deterministic real windows with the largest padding requirement."""
    count = len(dataset)
    if count < 1:
        raise ValueError("Cannot probe an empty training dataset")
    maximum = min(max(1, int(maximum)), count)
    samples = getattr(dataset, "samples", {})
    ids = np.asarray(getattr(dataset, "indices", np.arange(count)), dtype=np.int64)
    if "window_length_rows" in samples:
        lengths = np.asarray(samples["window_length_rows"])[ids]
    elif "start_index" in samples and "end_index" in samples:
        lengths = np.asarray(samples["end_index"])[ids] - np.asarray(samples["start_index"])[ids] + 1
    else:
        # The production adapter supplies lengths. Small custom/test datasets
        # can be inspected without changing the selection into synthetic data.
        lengths = np.asarray([len(dataset[i][0]) for i in range(count)])
    return np.argsort(-np.asarray(lengths, dtype=np.int64), kind="stable")[:maximum]


def _probe_loss(model, batch, cfg, norm_mean, norm_std, target_mean, target_std):
    x, elapsed, padding_mask, y, target_mask, actual_horizons, domains = batch
    mean, log_var, _, _, _, physics_gate, _, physics = model(
        x, elapsed, padding_mask, actual_horizons, domains
    )
    return loss_fn(
        mean, log_var, y, target_mask, cfg, physics.detach(),
        model.bayesian_kl() if float(getattr(cfg, "lambda_kl", 0.0)) > 0.0 else None,
        last_state=x[:, -1, :mean.shape[-1]], physics_constraint_weight=physics_gate,
        horizon_minutes=actual_horizons, norm_mean=norm_mean, norm_std=norm_std,
        target_mean=target_mean, target_std=target_std, domain_ids=domains,
        last_dt_minutes=_last_observed_dt_minutes(elapsed, padding_mask),
    )


def probe_model_batch_sizes(
    model,
    dataset,
    cfg,
    device,
    norm_mean,
    norm_std,
    horizons,
    *,
    target_mean=None,
    target_std=None,
    reference_batch_size: int = 2048,
    max_batch_size: int = 8192,
    target_fraction: float = 0.90,
    min_batch_size: int = 32,
    max_trials: int = 8,
) -> dict:
    """Probe native training memory and return a JSON-serializable report.

    ``max_batch_size`` may exceed the reference batch only when a changed
    training recipe is intended. More draws can preserve the number of AdamW
    updates, but do not make large-batch training equivalent to the reference.
    On CPU the reference is retained without performing a memory probe.
    """
    del horizons  # Horizon tensors come from the actual adapter batch.
    device = torch.device(device)
    if not 0.0 < float(target_fraction) < 1.0:
        raise ValueError("target_fraction must be between zero and one")
    if min(reference_batch_size, max_batch_size, min_batch_size, max_trials) < 1:
        raise ValueError("Batch sizes and trial count must be positive")
    report = dict(
        reference_batch_size=int(reference_batch_size), max_batch_size=int(max_batch_size),
        target_memory_fraction=float(target_fraction), device=str(device),
        precision="native_fp32", training_only=True,
        method="two full-objective AdamW steps on a disposable model; longest real windows",
        original_model_and_rng_preserved=True,
    )
    if device.type != "cuda":
        return dict(report, status="cpu_reference_batch_no_cuda_probe",
                    selected_batch_size=min(int(reference_batch_size), int(max_batch_size)),
                    device_total_bytes=None, observed_foreign_bytes=None, trials=[])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA batch probing requested but CUDA is unavailable")

    with preserve_random_state(device), torch.cuda.device(device):
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        original_allocated = int(torch.cuda.memory_allocated(device))
        foreign = max(0, int(total - free - torch.cuda.memory_reserved(device)))
        budget = int(int(total) * float(target_fraction))
        if foreign >= budget:
            raise RuntimeError("Other GPU occupants already exceed the requested memory target")
        # The original model stays untouched. Its extra resident parameters make
        # this estimate slightly conservative relative to the final training run.
        probe_model = copy.deepcopy(model).to(device)
        original_state = model.state_dict()
        positions = longest_window_positions(dataset, int(max_batch_size))
        stats = [
            _domain_stat_tensor(value, device) for value in
            (norm_mean, norm_std, norm_mean if target_mean is None else target_mean,
             norm_std if target_std is None else target_std)
        ]

        def run_probe(size: int) -> dict:
            print(f"batch_probe device={device} model={type(model).__name__} batch={size} status=starting", flush=True)
            # An earlier failed attempt may have left allocator cache blocks.
            gc.collect()
            torch.cuda.empty_cache()
            probe_model.load_state_dict(original_state)
            probe_model.train()
            probe_model.zero_grad(set_to_none=True)
            chosen = np.resize(positions, int(size))
            host_batch = robust_forecast_collate([dataset[int(i)] for i in chosen])
            batch = tuple(value.to(device) for value in host_batch)
            del host_batch
            optimizer = torch.optim.AdamW(
                probe_model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
            torch.cuda.reset_peak_memory_stats(device)
            try:
                # Step 2 measures activation memory with Adam's first/second
                # moments already resident, unlike a forward/backward-only probe.
                for _ in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    loss = _probe_loss(probe_model, batch, cfg, *stats)
                    if not bool(torch.isfinite(loss).item()):
                        raise FloatingPointError("Nonfinite loss during training-only batch probe")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(probe_model.parameters(), cfg.grad_clip)
                    optimizer.step()
                    del loss
                torch.cuda.synchronize(device)
                peak_allocated = int(torch.cuda.max_memory_allocated(device))
                peak_reserved = int(torch.cuda.max_memory_reserved(device))
                print(f"batch_probe device={device} batch={size} peak_GiB="
                      f"{(foreign + peak_reserved) / 1024**3:.2f} "
                      f"target_GiB={budget / 1024**3:.2f}", flush=True)
                return dict(
                    peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
                    peak_used_bytes=foreign + peak_reserved,
                    device_memory_fraction=float((foreign + peak_reserved) / total),
                    maximum_window_rows=int(batch[0].shape[1]),
                )
            finally:
                probe_model.zero_grad(set_to_none=True)
                optimizer.state.clear()
                del optimizer, batch

        try:
            result = choose_batch_size(
                run_probe, memory_budget_bytes=budget,
                reference_batch_size=int(reference_batch_size), max_batch_size=int(max_batch_size),
                min_batch_size=int(min_batch_size), max_trials=int(max_trials),
            )
            selected = int(result["selected_batch_size"])
            status = "max_batch_limit_reached" if selected == int(max_batch_size) else "measured_memory_target"
            report.update(result, status=status, device_total_bytes=int(total),
                          observed_foreign_bytes=foreign, memory_budget_bytes=budget,
                          original_model_allocated_bytes=original_allocated)
        finally:
            del probe_model, original_state, stats
            gc.collect()
            torch.cuda.empty_cache()
    return report
