"""Select canonical forecast windows and restore recorded model configuration."""

from dataclasses import fields

import numpy as np

from landslide_sota.config import Config

HORIZONS = np.asarray([20., 60., 120.], dtype=np.float32)


def canonical(data, ids):
    ids = np.asarray(ids, dtype=np.int64)
    samples = data["samples"]
    keep = (np.char.startswith(np.asarray(samples["window_type"][ids], dtype=str), "physical")
            & np.isclose(samples["window_size"][ids], 360.))
    return ids[keep]


def checkpoint_config(checkpoint):
    names = {item.name for item in fields(Config)}
    return Config(**{k:v for k,v in checkpoint["config"].items() if k in names})
