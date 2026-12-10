from __future__ import annotations

CHANNELS = ("displacement", "speed", "coherence")
FEATURES = tuple(
    f"{scope}_{ch}"
    for scope in (
        "local",
        "spatial_mean",
        "spatial_std",
        "spatial_p10",
        "spatial_median",
        "spatial_p90",
    )
    for ch in CHANNELS
)
