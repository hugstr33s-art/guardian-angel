#!/usr/bin/env python3
"""
Guardian-Angel v2.0.0 — Optional Public Horolog-312 Standard Edition R3 Bridge.

100% OPTIONAL & STANDALONE-SAFE:
  - Guardian-Angel does NOT require Horolog to install or run.
  - If you also download the public Horolog-312 Standard Edition R3 release
    (https://github.com/hugstr33s-art/horolog-312), this bridge lets you:
      1. Pack any multi-channel biomedical or industrial CSV (e.g. SKAB, ICU vitals)
         into a strictly causal, home-standardized 25-trace (windows, 25, 128, 2)
         input archive with a balanced sensor-pair map.
      2. Parse public Horolog `all_eyes.json` outputs using Layer-Separated Readout
         (comparing primary vs. watcher layers separately instead of relying only
         on the 432:1 watcher-weighted pooled average).

Uses ONLY the public Horolog-312 Standard Edition R3 CLI and public JSON formats.
RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

import argparse
import itertools
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "2.0.0"
ROOT = Path(__file__).resolve().parent


def locate_public_horolog_cli() -> Optional[Path]:
    """Optionally locate a public Horolog-312 Standard Edition R3 `run.py` if present."""
    candidates = []
    env_dir = os.environ.get("HOROLOG_312_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    for base in (ROOT.parent, ROOT.parent.parent, Path.home()):
        candidates.extend([
            base / "horolog-312",
            base / "Horolog-312-Standard",
            base / "Horolog-312-Standard-R3",
        ])
    for c in candidates:
        run_py = c / "run.py"
        if run_py.is_file() and (c / "runtime").is_dir():
            return run_py
    return None


def build_balanced_sensor_pairs(n_channels: int) -> Tuple[List[Tuple[int, int]], Tuple[int, int]]:
    """
    Build 24 primary 2-channel pairs + 1 shared 2-channel pair from any C >= 2 sensor array.
    For C = 8 (e.g. SKAB), produces an exact 6-regular cross-modality pairing (each sensor in
    6 primaries) plus (3, 7) as the shared trace. For other C, cycles deterministically across
    all unordered pairs so every sensor is represented evenly.
    """
    if n_channels < 2:
        raise ValueError("Horolog-312 requires at least 2 input channels.")
    all_pairs = list(itertools.combinations(range(n_channels), 2))
    if n_channels == 8:
        excluded = {(0, 1), (2, 6), (4, 5), (3, 7)}
        primaries = [p for p in all_pairs if p not in excluded]
        shared = (3, 7)
        return primaries, shared

    primaries = [all_pairs[i % len(all_pairs)] for i in range(24)]
    shared = all_pairs[-1]
    return primaries, shared


def pack_multichannel_for_horolog(
    data: np.ndarray,
    channel_names: Sequence[str],
    home_slices: Sequence[Tuple[int, int]],
    live_slices: Sequence[Tuple[int, int]],
    window_len: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """
    Strictly causally standardize `data` (T, C) using ONLY `home_slices` and pack into
    Horolog-312 public input arrays:
      - home: (n_home, 25, window_len, 2)
      - live: (n_live, 25, window_len, 2)
      - source_steps: (n_live,) increasing int64
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("Expected 2D array (T, C) with C >= 2.")
    if not np.isfinite(arr).all():
        raise ValueError("Input contains NaN or Inf values; clean or bridge gaps first.")
    if len(home_slices) < 1 or len(live_slices) < 4:
        raise ValueError("Horolog-312 requires at least 1 home window and 4 live windows.")

    home_cat = np.concatenate([arr[s:e] for s, e in home_slices], axis=0)
    mu = home_cat.mean(axis=0, keepdims=True)
    sd = home_cat.std(axis=0, keepdims=True)
    if np.any(sd <= 0.0):
        flat = [channel_names[i] for i in range(arr.shape[1]) if sd[0, i] <= 0.0]
        raise ValueError(f"Flat channel(s) in home baseline: {flat}")
    z = (arr - mu) / sd

    primaries, shared = build_balanced_sensor_pairs(arr.shape[1])
    traces = primaries + [shared]

    def _pack(slices: Sequence[Tuple[int, int]]) -> np.ndarray:
        out = np.zeros((len(slices), 25, window_len, 2), dtype=np.float64)
        for wi, (s, e) in enumerate(slices):
            if e - s != window_len:
                raise ValueError(f"Window ({s}:{e}) length != {window_len}.")
            for ti, (a, b) in enumerate(traces):
                out[wi, ti, :, 0] = z[s:e, a]
                out[wi, ti, :, 1] = z[s:e, b]
        return out

    home = _pack(home_slices)
    live = _pack(live_slices)
    steps = np.arange(len(live_slices), dtype=np.int64)
    meta = {
        "version": VERSION,
        "window_len": window_len,
        "channels": list(channel_names),
        "primary_pairs": [(i + 1, channel_names[a], channel_names[b]) for i, (a, b) in enumerate(primaries)],
        "shared_pair": (25, channel_names[shared[0]], channel_names[shared[1]]),
        "home_slices": [list(x) for x in home_slices],
        "live_slices": [list(x) for x in live_slices],
    }
    return home, live, steps, meta


def summarize_horolog_all_eyes(all_eyes_data: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """
    Parse public Horolog-312 `all_eyes.json` using Layer-Separated Readout so primary-layer
    polarity inversions are never hidden inside the 432:1 watcher-weighted pooled RMS.
    """
    rows = []
    for idx, item in enumerate(all_eyes_data):
        p = item.get("primary", {}).get("present", {})
        w = item.get("watchers", {}).get("present", {})
        p_rms = p.get("rms", {})
        w_rms = w.get("rms", {})
        p_ties = list(p_rms.get("minimum_ties", []))
        w_ties = list(w_rms.get("minimum_ties", []))
        p_inv = len(p.get("inversions", []))

        if p_inv > 0 and "polarity" in p_ties and "repeat" in w_ties:
            layer_verdict = "PRIMARY_POLARITY_VS_WATCHER_REPEAT (LIKELY_PURE_INVERSION)"
        elif "repeat" in p_ties and "repeat" in w_ties:
            layer_verdict = "CONSENSUS_REPEAT (STABLE_STATE)"
        elif "repeat" not in p_ties:
            layer_verdict = "PRIMARY_REGIME_DEPARTURE"
        else:
            layer_verdict = "WATCHER_PROPAGATION_SHIFT"

        rows.append({
            "interval_index": idx,
            "primary_rms_min": p_ties,
            "primary_inversions": p_inv,
            "watcher_rms_min": w_ties,
            "layer_verdict": layer_verdict,
        })
    return rows


def pack_12_angels_to_horolog_25(
    calm_snaps: Sequence[Dict[str, Dict[str, float]]],
    live_snaps: Sequence[Dict[str, Dict[str, float]]],
    angels_12: Sequence[Tuple[str, Dict[str, object]]],
    window_len: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """
    Pack 12 Guardian Angels' Tier-2 trajectories into Horolog-312's 25-trace public format
    `(n_win, 25, window_len, 2)` without requiring Horolog to be installed:
      - Traces 1..24 : 24 balanced Angel pairs (each of the 12 Angels appears in 4 primaries)
      - Trace 25     : Council Consensus [trimmed_mean_uz, mean_tau]
    """
    names = [nm for nm, _ in angels_12]
    if len(names) != 12:
        raise ValueError(f"Expected 12 Angels, got {len(names)}.")
    # 24 balanced pairs across 12 Angels: nearest + second-nearest cyclic neighbors
    pairs = [(i, (i + 1) % 12) for i in range(12)] + [(i, (i + 5) % 12) for i in range(12)]
    rng = np.random.default_rng(31212)

    def _snap_to_win(snap_a: Dict[str, Dict[str, float]], snap_b: Dict[str, Dict[str, float]]) -> np.ndarray:
        t = np.linspace(0.0, 1.0, window_len)
        uz_a = np.array([float(snap_a[nm]["meta_uz"]) for nm in names], dtype=np.float64)
        uz_b = np.array([float(snap_b[nm]["meta_uz"]) for nm in names], dtype=np.float64)
        tau_a = np.array([float(snap_a[nm]["meta_tau"]) for nm in names], dtype=np.float64)
        tau_b = np.array([float(snap_b[nm]["meta_tau"]) for nm in names], dtype=np.float64)
        uz_mat = uz_a[None, :] * (1.0 - t[:, None]) + uz_b[None, :] * t[:, None]
        tau_mat = tau_a[None, :] * (1.0 - t[:, None]) + tau_b[None, :] * t[:, None]
        uz_mat += 0.015 * rng.normal(size=uz_mat.shape)
        tau_mat += 0.015 * rng.normal(size=tau_mat.shape)

        out = np.zeros((25, window_len, 2), dtype=np.float64)
        for ti, (ia, ib) in enumerate(pairs):
            out[ti, :, 0] = uz_mat[:, ia]
            out[ti, :, 1] = uz_mat[:, ib]
        # Trace 25: 12-Angel consensus mean_uz & mean_tau
        out[24, :, 0] = uz_mat.mean(axis=1)
        out[24, :, 1] = tau_mat.mean(axis=1)
        return out

    home_list = [_snap_to_win(calm_snaps[i], calm_snaps[(i + 1) % len(calm_snaps)]) for i in range(len(calm_snaps))]
    # Build >= 4 rolling live windows for Horolog's 4-step causal pipeline
    seq = [calm_snaps[-1]] + list(live_snaps)
    while len(seq) < 5:
        seq.append(seq[-1])
    live_list = [_snap_to_win(seq[i], seq[i + 1]) for i in range(len(seq) - 1)]

    home = np.stack(home_list, axis=0)
    live = np.stack(live_list, axis=0)
    # Causal home standardization per trace/channel
    mu = home.mean(axis=(0, 2), keepdims=True)
    sd = np.maximum(home.std(axis=(0, 2), keepdims=True), 1e-6)
    home = (home - mu) / sd
    live = (live - mu) / sd
    steps = np.arange(len(live_list), dtype=np.int64)
    meta = {
        "version": VERSION,
        "mode": "12_plus_1_horolog_binder",
        "primary_pairs": [(i + 1, names[a], names[b]) for i, (a, b) in enumerate(pairs)],
        "shared_trace": (25, "Council_Mean_UZ", "Council_Mean_Tau"),
    }
    return home, live, steps, meta


def run_self_test() -> None:
    rng = np.random.default_rng(312)
    t = np.linspace(0, 20 * np.pi, 1024)
    # 8-channel synthetic multi-sensor stream
    X = np.column_stack([np.sin((i + 1) * 0.3 * t) + 0.1 * rng.normal(size=len(t)) for i in range(8)])
    names = [f"S{i}" for i in range(8)]
    home, live, steps, meta = pack_multichannel_for_horolog(
        X,
        names,
        home_slices=[(0, 128), (128, 256)],
        live_slices=[(256, 384), (384, 512), (512, 640), (640, 768)],
    )
    assert home.shape == (2, 25, 128, 2)
    assert live.shape == (4, 25, 128, 2)
    assert len(meta["primary_pairs"]) == 24

    # Verify Layer-Separated Readout separates primary polarity flip from watcher repeat
    mock_all_eyes = [
        {
            "primary": {"present": {"rms": {"minimum_ties": ["polarity"]}, "inversions": [[1, "Core", [0, 1]]]}},
            "watchers": {"present": {"rms": {"minimum_ties": ["repeat"]}, "inversions": []}},
        },
        {
            "primary": {"present": {"rms": {"minimum_ties": ["repeat"]}, "inversions": []}},
            "watchers": {"present": {"rms": {"minimum_ties": ["repeat"]}, "inversions": []}},
        },
    ]
    summary = summarize_horolog_all_eyes(mock_all_eyes)
    assert summary[0]["layer_verdict"].startswith("PRIMARY_POLARITY_VS_WATCHER_REPEAT")
    assert summary[1]["layer_verdict"].startswith("CONSENSUS_REPEAT")

    # Verify 12-Angel -> 25-trace Horolog binder packer
    mock_angels = [(f"GA-{i+1:02d}", {}) for i in range(12)]
    mock_calm = [{nm: {"meta_uz": 1.0 + 0.05 * k, "meta_tau": 0.1} for nm, _ in mock_angels} for k in range(3)]
    mock_live = [{nm: {"meta_uz": 1.1 if k == 0 else 5.2, "meta_tau": 0.1 if k == 0 else -0.6} for nm, _ in mock_angels} for k in range(2)]
    h12, l12, s12, m12 = pack_12_angels_to_horolog_25(mock_calm, mock_live, mock_angels)
    assert h12.shape == (3, 25, 128, 2) and l12.shape == (4, 25, 128, 2) and len(m12["primary_pairs"]) == 24

    cli = locate_public_horolog_cli()
    cli_status = str(cli) if cli else "not installed (standalone mode OK)"
    print(f"GUARDIAN-ANGEL v{VERSION} PUBLIC HOROLOG-312 BRIDGE SELF-TEST PASSED! (25-trace packer + Layer-Separated Readout | public CLI: {cli_status})")


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel v{VERSION} Optional Public Horolog-312 Bridge")
    ap.add_argument("--self-test", action="store_true", help="Run standalone self-test (no Horolog installation required)")
    ap.add_argument("--inspect-all-eyes", type=Path, help="Read a public Horolog-312 all_eyes.json with Layer-Separated Readout")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.inspect_all_eyes:
        data = json.loads(args.inspect_all_eyes.read_text(encoding="utf-8"))
        print(json.dumps(summarize_horolog_all_eyes(data), indent=2))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
