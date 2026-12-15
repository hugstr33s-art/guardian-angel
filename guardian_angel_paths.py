#!/usr/bin/env python3
"""
Shared engine, binary, and subtool path auto-discovery for Guardian-Angel v1.2.0.

Automatically locates sealed Chronostic Astrarium v2.3.0 (`astrarium_v2`, `watchmaker_v92_core`)
and Chronostic Astrarium v4 — Helic Edition (`gears`, `members`, `field_summary`, `conditioning`)
from environment variables, local `binaries/`, or standard sibling repository checkouts.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def ensure_engine_paths() -> None:
    """Add subtool directories and any discovered sealed v2.3.0 / Watchmaker v9.2 engine paths to sys.path."""
    plat = "windows-py312" if sys.platform.startswith("win") else "linux-py311"
    candidates = [
        ROOT / "binaries" / plat,
        ROOT,
        ROOT / "subtools" / "nightwatch_pediatric",
        ROOT / "subtools" / "heartwatch_cardiac",
        ROOT / "subtools" / "breathwatch_apnea",
        ROOT / "subtools" / "sepsiswatch_icu",
    ]

    env_v2 = os.environ.get("ASTRARIUM_V2_DIR")
    if env_v2:
        p = Path(env_v2)
        candidates.extend([p, p / "binaries" / plat, p / "engine"])

    env_v4 = os.environ.get("ASTRARIUM_V4_DIR")
    if env_v4:
        candidates.append(Path(env_v4) / "engine")

    for base in (ROOT.parent, ROOT.parent.parent, Path.home()):
        candidates.extend([
            base / "chronostic-astrarium-v4" / "engine",
            base / "Chronostic-Astrarium-v4-Helic-Edition-Linux-CPU" / "engine",
            base / "chronostic-astrarium-v2" / "binaries" / plat,
            base / "chronostic-astrarium-v2",
            base / "watchmaker-time-irreversibility",
        ])

    for p in candidates:
        s = str(p)
        if p.is_dir() and s not in sys.path:
            sys.path.insert(0, s)


def safe_ecg_rg_factor(fs_hz: float, requested_rg: int = 2, min_fs_hz: float = 30.0) -> int:
    """Enforce the verified >= 30 Hz per-sphere QRS sampling floor for Heart-Watch ECG."""
    req = max(1, int(requested_rg))
    if not fs_hz or fs_hz <= 0:
        return req
    max_rg = max(1, int(fs_hz // float(min_fs_hz)))
    return min(req, max_rg)
