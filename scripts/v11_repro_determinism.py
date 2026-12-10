"""Opt-in deterministic execution for the V11 independent scratch reruns."""
import os


def enable_if_requested():
    if os.environ.get("V11_REPRO_DETERMINISTIC") != "1":
        return
    import torch

    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":16:8", ":4096:8"}:
        raise ValueError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting the V11 worker")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
