"""Load the trusted benchmark tensor without copying it into memory."""

import torch


def load_tensor(path):
    return torch.load(path, weights_only=False, mmap=True, map_location="cpu")
