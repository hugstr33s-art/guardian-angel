#!/usr/bin/env python3
"""
Shared engine, binary, and subtool path auto-discovery for Guardian-Angel v1.6.0.

Automatically locates sealed Chronostic Astrarium v2.3.0-final (`astrarium_v2`, `watchmaker_v92_core`),
Chronostic Astrarium v4.0.0-final — Helic Edition (`gears`, `members`, `field_summary`, `conditioning`),
and Watchmaker v9.2 Final Release from:
  1. Environment variables (`ASTRARIUM_V4_DIR`, `ASTRARIUM_V2_DIR`, `WATCHMAKER_V92_DIR`),
  2. Official compiled Final Release bundles (`runtime/linux.bin` or `runtime/windows.bin`),
  3. Local `binaries/<plat>` or legacy `engine/` folders and sibling repository checkouts.

Guardian-Angel remains 100% standalone (zero dependency on Horolog).
RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

import hashlib
import os
import sys
import zipfile
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent


def _bundle_name() -> Optional[str]:
    """Return the matching Final Release runtime bundle filename for this platform, or None."""
    if sys.platform == "win32" and sys.version_info[:2] == (3, 12):
        return "windows.bin"
    if sys.platform == "linux" and sys.version_info[:2] == (3, 11):
        return "linux.bin"
    return None


def _extract_runtime_bundle(bundle_path: Path) -> Optional[Path]:
    """Safely extract an official Final Release runtime bundle into a content-hashed local cache."""
    if not bundle_path.is_file():
        return None
    try:
        raw = bundle_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()[:12]
        cache_dir = ROOT / ".runtime_cache" / f"{bundle_path.stem}-{digest}"
        marker = cache_dir / ".ready"
        if not marker.is_file():
            cache_dir.mkdir(parents=True, exist_ok=True)
            resolved_root = cache_dir.resolve()
            with zipfile.ZipFile(bundle_path, "r") as zf:
                for info in zf.infolist():
                    dest = (cache_dir / info.filename).resolve()
                    if not dest.is_relative_to(resolved_root):
                        raise ValueError(f"Unsafe archive path: {info.filename}")
                zf.extractall(cache_dir)
            marker.write_text(digest, encoding="utf-8")
        return cache_dir
    except Exception:
        return None


def ensure_engine_paths() -> None:
    """Add subtool directories and any discovered sealed v2.3.0 / v4 Helic / Watchmaker v9.2 paths to sys.path."""
    plat = "windows-py312" if sys.platform.startswith("win") else "linux-py311"
    bname = _bundle_name()

    candidates = [
        ROOT / "binaries" / plat,
        ROOT,
        ROOT / "subtools" / "nightwatch_pediatric",
        ROOT / "subtools" / "heartwatch_cardiac",
        ROOT / "subtools" / "breathwatch_apnea",
        ROOT / "subtools" / "sepsiswatch_icu",
    ]

    bundle_roots = [ROOT]
    for env_key in ("ASTRARIUM_V4_DIR", "ASTRARIUM_V2_DIR", "WATCHMAKER_V92_DIR"):
        env_val = os.environ.get(env_key)
        if env_val:
            p = Path(env_val)
            bundle_roots.append(p)
            candidates.extend([p, p / "engine", p / "binaries" / plat])

    for base in (ROOT.parent, ROOT.parent.parent, Path.home()):
        for name in (
            "chronostic-astrarium-v4",
            "Astrarium-4-Helic-Final",
            "Chronostic-Astrarium-v4-Helic-Edition-Linux-CPU",
            "chronostic-astrarium-v2",
            "Astrarium-2.3-Final",
            "watchmaker-v9-2",
            "Watchmaker-9.2-Final",
            "watchmaker-time-irreversibility",
        ):
            p = base / name
            bundle_roots.append(p)
            candidates.extend([p / "engine", p / "binaries" / plat, p])

    extracted_dirs = []
    bundle_outer_roots = set()
    if bname:
        seen_bundles = set()
        for r in bundle_roots:
            bp = r / "runtime" / bname
            try:
                key = str(bp.resolve())
            except OSError:
                continue
            if key in seen_bundles or not bp.is_file():
                continue
            seen_bundles.add(key)
            extracted = _extract_runtime_bundle(bp)
            if extracted is not None:
                extracted_dirs.append(extracted)
                try:
                    bundle_outer_roots.add(str(r.resolve()))
                except OSError:
                    pass

    # Filter out outer Final Release launcher roots (whose outer run.py shadows inner run.pyc)
    ordered = extracted_dirs + [
        c for c in candidates
        if not (c.is_dir() and str(c.resolve()) in bundle_outer_roots and c.resolve() != ROOT.resolve())
    ]

    for p in reversed(ordered):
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
