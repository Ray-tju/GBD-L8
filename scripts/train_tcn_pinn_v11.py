#!/usr/bin/env python3
"""Canonical entry point for formal GBD-L8 TCN-PINN training and Table II."""
from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_standalone_pinn_v11 import main  # noqa: E402


if __name__ == "__main__":
    main()
