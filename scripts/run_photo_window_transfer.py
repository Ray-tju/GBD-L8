"""Shared data, coordinate and output helpers for the external evaluation."""

import json
import os

from export_tcn_pinn_complete_latex import SOURCE_ORDER, write_csv
from photo_displacement_candidates import iter_sites
from photo_window_coordinates import FEATURES, make_contexts, prepare_site
from run_photo_benchmark import PAPER_DATASET_SHA256, sha256
from run_photo_displacement_transfer import load_tensor
from run_gbd_l8_external_multigpu import METHODS, slug

HORIZONS = (20., 60., 120.)
CHANNELS = ("displacement", "speed", "coherence")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
