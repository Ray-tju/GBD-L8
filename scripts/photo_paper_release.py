"""Identify the four published model files and their exported development scores."""
from pathlib import Path

from scripts.run_photo_benchmark import sha256


WEIGHT_FILES = {
    "PatchTST-Fusion": ("PatchTST-Fusion.pt", "00bada7fec79df32f5eb5308b81c1594dd66a7938d00fa62084060c287eef543"),
    "Time-Aware TCN": ("Time-Aware-TCN.pt", "3a1be9080eec279866ee85f6efadd46d31c16c84a71eec6103435a64f47bc905"),
    "UniSTK-Net": ("UniSTK-Net.pt", "5f0785be01f8d291271c4936f84bf6455620897cd21c3eb5d2616b340f95a824"),
    "TCN-PINN": ("TCN-PINN.pt", "a322d33dc376c17a332592125951293f47def8914d38be7e9e783303d20cb654"),
}
SCORE_FILES = {
    "by_site_horizon.csv": "6e79318a11c2744f27d0c62854fe50232e0b7487c2272b9523e20203c6e0c340",
    "table4_overall.csv": "19ade415555291445d0bfcaabcdd46702ec66cb4d2b0e3d833956b6c47821f42",
    "table5_sites.csv": "35fe64acd5c8ebe89d6f91844a7e419c899e063dc35c7f806a6f67bdd592c3ca",
}


def release_checkpoints(package):
    package = Path(package)
    files = {name: package / "models" / filename for name, (filename, _) in WEIGHT_FILES.items()}
    expected = {files[name]: digest for name, (_, digest) in WEIGHT_FILES.items()}
    expected.update({package / "quantitative" / name: digest for name, digest in SCORE_FILES.items()})
    for path, digest in expected.items():
        if sha256(path) != digest:
            raise ValueError(f"File differs from the recovered paper release: {path}")
    return files
