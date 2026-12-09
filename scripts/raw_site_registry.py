"""Resolve paper site codes to the identifiers in the archived tensors."""

from pathlib import Path

from landslide_sota.site_names import LEGACY_TO_PAPER, PAPER_TO_LEGACY


def legacy_source_id(value: str) -> str:
    source = str(value).strip().replace(" ", "_")
    return PAPER_TO_LEGACY.get(source, source)


def resolve_raw_registry(registry: dict, raw_root: Path) -> dict:
    """Read site workbooks from abbreviated or historical folder names."""
    sources = []
    for item in registry["sources"]:
        source = legacy_source_id(item["source_id"])
        folder = str(item["folder"])
        label = LEGACY_TO_PAPER.get(source)
        if label and legacy_source_id(folder) == source:
            candidates = dict.fromkeys((folder, label, source, source.replace("_", " ")))
            found = [name for name in candidates if (raw_root / name).is_dir()]
            if len(found) > 1:
                raise ValueError(f"Multiple raw folders for {label}: {found}")
            if found:
                folder = found[0]
        sources.append({**item, "source_id": source, "folder": folder})

    resolved = {**registry, "sources": sources}
    if "training_source_ids" in registry:
        resolved["training_source_ids"] = [legacy_source_id(site) for site in registry["training_source_ids"]]
    return resolved
