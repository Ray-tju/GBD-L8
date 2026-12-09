"""Materialize a portable, verified calibration and test package for each site."""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch

import photo_few_shot_data as source
import run_photo_window_transfer as window


SCHEMA = "photo_few_shot_dataset_v1"
HORIZONS = [int(lead) for lead in window.HORIZONS]
BASELINES = {"Persistence", "Physics-Kinematic", "Linear-Trend"}
ROLES = ("calibration", "test")


def _usable_site(site):
    return (isinstance(site, str) and re.fullmatch(r"[A-Za-z0-9_-]+", site)
            and site not in window.SOURCE_ORDER)


def _partition_paths(directory, site):
    if not _usable_site(site):
        raise ValueError(f"Expected a safe external site identifier, got {site!r}")
    return {role: directory / site / f"{role}.pt" for role in ROLES}


def _validate_split(arrays, issue, role, audit):
    mask, ids, y = arrays["mask"], arrays["ids"], arrays["y"]
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or issue.shape != ids.shape or issue.dtype.kind not in "iu"
            or mask.shape != (len(ids), len(HORIZONS)) or mask.dtype != np.bool_
            or y.shape != (*mask.shape, 3) or len(ids) != len(np.unique(ids))
            or not mask.any(axis=1).all() or not np.isfinite(y[mask]).all()):
        raise ValueError(f"Invalid {role} windows, issue times, or labels")
    if role == "calibration" and not np.isnan(y[~mask]).all():
        raise ValueError("Calibration split contains an unreleased target")
    digests = {str(h): hashlib.sha256(ids[mask[:, i]].astype("<i8").tobytes()).hexdigest()
               for i, h in enumerate(HORIZONS)}
    if (audit[f"{role}_windows"] != len(ids) or audit[f"{role}_windows_by_horizon"] != mask.sum(axis=0).tolist()
            or audit[f"{role}_origins_by_horizon"] != [len(np.unique(issue[keep])) for keep in mask.T]
            or audit[f"{role}_ids_sha256"] != digests):
        raise ValueError(f"{role} windows differ from the recorded split")


def _validate_pair(train, train_issue, test, controls, audit):
    test_issue = test["issue_ns"]
    _validate_split(train, train_issue, "calibration", audit)
    _validate_split(test, test_issue, "test", audit)
    if (np.intersect1d(train["ids"], test["ids"], assume_unique=True).size
            or train_issue.max() >= test_issue.min()):
        raise ValueError("Calibration and test must use disjoint chronological windows")
    if controls.keys() != BASELINES or any(
        prediction.shape != test["y"].shape or not np.isfinite(prediction[test["mask"]]).all()
        for prediction in controls.values()
    ):
        raise ValueError("Frozen baseline predictions do not match the test split")


def _tensor_arrays(arrays):
    return {key: torch.from_numpy(np.ascontiguousarray(value)) for key, value in arrays.items()}


def _numpy_arrays(tensors):
    return {key: value.numpy() for key, value in tensors.items()}


def _checked_path(directory, site, role, record):
    path = _partition_paths(directory, site)[role]
    if (record["path"] != path.relative_to(directory).as_posix() or not path.is_file()
            or window.sha256(path) != record["sha256"]):
        raise ValueError(f"Prepared dataset file fails its manifest digest: {path}")
    return path


def read_manifest(directory, *, verify_calibration=True):
    """Verify a prepared package without accessing source datasets."""
    directory = Path(directory)
    manifest = window.read(directory / "manifest.json")
    if (manifest["schema"] != SCHEMA or manifest["development_dataset_sha256"] != window.PAPER_DATASET_SHA256
            or manifest["horizons_minutes"] != HORIZONS or not manifest["sites"]
            or not math.isfinite(manifest["reference_scale_mm"]) or manifest["reference_scale_mm"] <= 0.
            or not math.isfinite(manifest["calibration_hours"]) or manifest["calibration_hours"] <= 0.
            or not math.isfinite(manifest["buffer_hours"]) or manifest["buffer_hours"] < 0.):
        raise ValueError(f"Unsupported prepared dataset protocol in {directory}")
    for site, entry in manifest["sites"].items():
        audit = entry["audit"]
        if (entry["source_dataset_sha256"] != audit["dataset_sha256"]
                or audit["normalization_profile"]["reference_scale_mm"] != manifest["reference_scale_mm"]
                or audit["calibration_hours"] != manifest["calibration_hours"]
                or audit["history_buffer_hours"] != manifest["buffer_hours"]
                or set(entry["files"]) != set(ROLES)):
            raise ValueError(f"Prepared metadata is inconsistent for {site}")
        for role, record in entry["files"].items():
            if role == "test" or verify_calibration:
                _checked_path(directory, site, role, record)
    return manifest


def prepare(directory, site_datasets, reference, calibration_hours, buffer_hours):
    """Create or verify a package for the specified sources and split timings."""
    directory = Path(directory).resolve()
    if not site_datasets or not all(_usable_site(site) for site in site_datasets):
        raise ValueError("Expected unseen sites with valid site identifiers")
    if (not math.isfinite(reference) or reference <= 0. or not math.isfinite(calibration_hours)
            or calibration_hours <= 0. or not math.isfinite(buffer_hours) or buffer_hours < 0.):
        raise ValueError("Expected a positive reference and calibration time and a nonnegative embargo")
    sources = {site: Path(path).resolve(strict=True) for site, path in site_datasets.items()}
    hashes = {path: window.sha256(path) for path in set(sources.values())}
    expected = dict(schema=SCHEMA, development_dataset_sha256=window.PAPER_DATASET_SHA256,
                    horizons_minutes=HORIZONS, reference_scale_mm=reference, calibration_hours=calibration_hours,
                    buffer_hours=buffer_hours)

    def verify_existing():
        saved = read_manifest(directory)
        digests = {site: entry["source_dataset_sha256"] for site, entry in saved["sites"].items()}
        if (any(saved[key] != value for key, value in expected.items())
                or digests != {site: hashes[path] for site, path in sources.items()}):
            raise ValueError(f"Prepared dataset does not match these sources or timings. Choose a new directory: {directory}")
        return saved

    if directory.exists():
        return verify_existing()
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".few-shot-", dir=directory.parent) as staging:
        staged = Path(staging)
        if staged.resolve().parent != directory.parent:
            raise ValueError("Prepared dataset staging must be beside its destination")
        sites = {}
        for site, path in sources.items():
            print(f"[{site}] materializing independent calibration and test files", flush=True)
            train, issue, test, controls, audit = source.load_site(
                path, site, calibration_hours=calibration_hours, buffer_hours=buffer_hours, reference_scale=reference,
            )
            if audit["dataset_sha256"] != hashes[path]:
                raise ValueError(f"The source archive changed while reading {site}")
            _validate_pair(train, issue, test, controls, audit)
            paths = _partition_paths(staged, site)
            paths["calibration"].parent.mkdir()
            torch.save(dict(site=site, role="calibration", arrays=_tensor_arrays(train), issue_ns=torch.from_numpy(issue)),
                       paths["calibration"])
            torch.save(dict(site=site, role="test", arrays=_tensor_arrays(test), controls=_tensor_arrays(controls)),
                       paths["test"])
            sites[site] = dict(source_dataset_sha256=hashes[path], audit=audit,
                               files={role: dict(path=file.relative_to(staged).as_posix(), sha256=window.sha256(file))
                                      for role, file in paths.items()})
        (staged / "manifest.json").write_text(json.dumps(expected | {"sites": sites}, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
        try:
            staged.rename(directory)
        except OSError:
            if not (directory / "manifest.json").is_file():
                raise
    return verify_existing()


def _load_partition(directory, site, role, record):
    path = _checked_path(directory, site, role, record)
    packet = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if packet["site"] != site or packet["role"] != role:
        raise ValueError(f"Prepared dataset identity mismatch: {path}")
    return packet


def load_test(directory, site, manifest):
    """Open only the test partition and verify its recorded cohort."""
    directory = Path(directory)
    entry = manifest["sites"][site]
    packet = _load_partition(directory, site, "test", entry["files"]["test"])
    test = _numpy_arrays(packet["arrays"])
    audit = deepcopy(entry["audit"])
    _validate_split(test, test["issue_ns"], "test", audit)
    return test, audit


def load_site(directory, site, manifest):
    """Read one site's independently stored calibration and test splits."""
    directory = Path(directory)
    entry = manifest["sites"][site]
    partitions = {role: _load_partition(directory, site, role, entry["files"][role]) for role in ROLES}
    train = _numpy_arrays(partitions["calibration"]["arrays"])
    issue = partitions["calibration"]["issue_ns"].numpy()
    test = _numpy_arrays(partitions["test"]["arrays"])
    controls = _numpy_arrays(partitions["test"]["controls"])
    audit = deepcopy(entry["audit"])
    _validate_pair(train, issue, test, controls, audit)
    return train, issue, test, controls, audit
