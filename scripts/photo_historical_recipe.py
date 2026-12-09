"""Configuration-only reconstruction of the released four-model training run."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path


RECIPE_SHA256 = "c5389b72787119a35555351011129ff5385ea00e386a738cb567aec816563b4f"
RECIPE_RELATIVE = Path("configs/photo_paper_training.json")


def check_historical_config(method, actual, reference):
    """A CUDA ordinal and filesystem paths can change when a run is relocated."""
    ignored = {"device", "dataset_dir", "output_dir"}
    expected = dict(reference, linear_residual=False, dual_anchor=False)
    differences = {k: (actual.get(k), expected.get(k))
                   for k in (set(actual) | set(expected)) - ignored
                   if actual.get(k) != expected.get(k)}
    if differences:
        raise ValueError(f"{method}: training configuration differs from the release: {differences}")


def validate_training_config(method, cfg, config_file):
    reference = json.loads(Path(config_file).read_text(encoding="utf-8"))[method]
    # Model classes are selected by the trainer, independently of the legacy
    # model_name label. The original networks also stored a mixture parameter
    # for an optional multiscale branch which is inactive for these models.
    cfg = replace(cfg, model_name=reference["model_name"],
                  network_uncertainty_fusion_strength=reference["network_uncertainty_fusion_strength"])
    check_historical_config(method, asdict(cfg), reference)
    return cfg


def read_release_configs(source=None):
    """Return checkpoint-exported hyperparameters without reading parameter tensors."""
    from scripts.photo_paper_release import WEIGHT_FILES

    path = Path(source) if source is not None else Path(__file__).resolve().parents[1] / RECIPE_RELATIVE
    if path.is_dir() or path.name == "paper_release":
        legacy = path / "training_recipe.json"
        project_recipe = path.parents[1] / RECIPE_RELATIVE if path.parent.name == "data" else None
        if legacy.is_file():
            path = legacy
        elif project_recipe is not None and project_recipe.is_file():
            path = project_recipe
        else:
            # Callers that explicitly supply another release directory may
            # still recover a verified recipe from its original model files.
            import torch
            from scripts.photo_paper_release import release_checkpoints
            return {name: torch.load(file, weights_only=True, mmap=True, map_location="cpu")["config"]
                    for name, file in release_checkpoints(path).items()}
    recipe = json.loads(path.read_text(encoding="utf-8"))
    canonical = json.dumps(recipe, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != RECIPE_SHA256:
        raise ValueError(f"Unrecognized historical training recipe at {path}")
    sources = {method: data["source_checkpoint_sha256"] for method, data in recipe["models"].items()}
    if sources != {method: entry[1] for method, entry in WEIGHT_FILES.items()} or recipe["schema"] != 1:
        raise ValueError("Historical training parameters do not identify the four original model sources")
    return {method: item["config"] for method, item in recipe["models"].items()}
