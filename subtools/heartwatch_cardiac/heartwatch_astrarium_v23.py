#!/usr/bin/env python3
"""
================================================================================
HEART-WATCH × ASTRARIUM v2.3.0 (v0.2 — UNIFIED ZERO-PRESET 84-CLOCK ECG MONITOR)
Zero-Training, Zero-GPU, Offline Causal Arrhythmia Research Monitor
Authors: Christopher Daniel Kelley, Soren, & Kestrel

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
Do NOT use for clinical diagnosis, telemetry, or emergency care without formal
clinical validation and regulatory approval (FDA / CE).

ARCHITECTURE (Zero-Preset Unified Multi-Channel Geometry):
  - 7-Sphere Centered Octahedron (84 clocks) on a strictly T-even, ZERO-LAG-SKEW
    synchronized cardiac filterbank (Core = raw leads; ±X = QRS detail vs P-T envelope;
    ±Y = beat energy vs cross-lead coupling; ±Z = lead sum/diff & squared energy).
  - Unbiased Leave-One-Out (LOO) sinus calibration across ALL orthogonal channels
    simultaneously: flow_alignment (fa_drop), fleet_radius (fleet_R), and energy_ratio (E/S).
  - Pure-geometry unified departure: unified_z = sqrt(sum(max(0, z_k)^2)) — no preset
    switching and no arbitrary fixed weights that dilute single-channel excursions.
  - Reports all severity tiers simultaneously (CALM / WATCH / ELEVATED / HIGH /
    ARTIFACT_GUARDRAIL) plus which physical channels fired.
  - Keep per-sphere sampling >= 30 Hz (e.g. 60 Hz with rg_factor=2 -> 300 rows/sphere)
    so QRS morphology is preserved.

Usage:
  python3 subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py --self-test
  python3 subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py --csv ecg_2lead.csv --html-report hw.html
================================================================================
"""

import argparse
import json
import os
import sys
import time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_REPO_ROOT, _HERE):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
from guardian_angel_paths import ensure_engine_paths
ensure_engine_paths()

from astrarium_v2 import AstrariumV2
from guardian_angel_astrarium_v23 import (
    _teven_smooth,
    compute_unified_severity,
    load_recording,
    prep_teven_window,
    write_trajectory_html,
)


def map_ecg_to_hepta_synced(ecg_win: np.ndarray) -> dict:
    """Zero-lag-skew, strictly T-even 7-Sphere cardiac filterbank for 1-lead, 2-lead, or multi-lead ECG."""
    W = np.asarray(ecg_win, dtype=np.float64)
    if W.ndim == 1:
        W = W[:, None]
    l1 = W[:, 0]
    l2 = W[:, 1] if W.shape[1] >= 2 else _teven_smooth(l1, 7)

    l1_s1 = _teven_smooth(l1, 9)
    l1_s2 = _teven_smooth(l1, 31)
    l2_s1 = _teven_smooth(l2, 9)
    l1_hf = l1 - l1_s1
    l2_hf = l2 - l2_s1
    env1 = _teven_smooth(l1_hf ** 2, 19)
    env2 = _teven_smooth(l2_hf ** 2, 19)

    return {
        "Core": W[:, :min(4, W.shape[1])] if W.shape[1] >= 2 else np.column_stack([l1, l1_s1]),
        "+X":   np.column_stack([l1_hf, l2_hf]),
        "-X":   np.column_stack([l1_s1, l1_s2]),
        "+Y":   np.column_stack([env1, np.abs(l1_hf)]),
        "-Y":   np.column_stack([l1 * l2, l1_s1 * l2_s1]),
        "+Z":   np.column_stack([l1 + l2, l1 - l2]),
        "-Z":   np.column_stack([l1 ** 2, env2]),
    }


def _extract_cardiac_raw(r2: dict) -> dict:
    gs = r2["grand_outer_shell"]
    tf = gs["time_field"]
    ne = gs["nonlinear_and_energy"]
    spec = gs.get("spectrum_vs_home") or {}
    fa_mean = float(spec.get("fa_mean") if spec.get("fa_mean") is not None else 1.0)
    flow_align = float(spec.get("flow_align") if spec.get("flow_align") is not None else 1.0)
    return {
        "fa_drop": max(0.0, 1.0 - 0.5 * (fa_mean + flow_align)),
        "fleet_R": float(tf.get("fleet_R") or 0.0),
        "es_ratio": float(ne.get("max_energy_signed_ratio") or 1.0),
    }


class HeartWatchAstrariumV23:
    """Unified Zero-Preset 7-Sphere (84-Clock) Causal Cardiac Arrhythmia Research Monitor."""

    def to_v4_member_frame(self, window: np.ndarray, seed: int = 0) -> np.ndarray:
        """Export this organ window as a v4 Helic Edition compliant (12, 7, 128, 2) float64 tensor."""
        from guardian_angel_v4_helic import to_v4_member_frame as _to_v4
        return _to_v4(window, modality="cardiac", seed=seed)

    @staticmethod
    def safe_rg_factor(fs_hz: float, requested_rg: int = 2) -> int:
        from guardian_angel_paths import safe_ecg_rg_factor
        return safe_ecg_rg_factor(fs_hz, requested_rg=requested_rg, min_fs_hz=30.0)

    def __init__(self, rg_factor: int = 2, mode: str = "unified"):
        # `mode` accepted only for backwards compatibility; all severity tiers are always computed simultaneously.
        self.mode = "unified"
        self.rg_factor = int(rg_factor)
        self.v2 = AstrariumV2()
        self._base_stats = {}
        self._consec_watch = 0
        self._step_idx = 0

    def reset_causal_state(self):
        self.v2.reset_causal_state()
        self._consec_watch = 0
        self._step_idx = 0

    def lock_baseline(self, sinus_windows: list) -> dict:
        if len(sinus_windows) < 3:
            raise ValueError("Provide at least 3 clean normal-sinus windows (4–5 recommended) for LOO calibration.")
        maps = [map_ecg_to_hepta_synced(prep_teven_window(w, rg_factor=self.rg_factor)) for w in sinus_windows]
        info = self.v2.set_baselines({k: [m[k] for m in maps] for k in self.v2.sphere_names})

        # Unbiased Leave-One-Out (LOO) calibration across all orthogonal cardiac channels
        loo_rows = []
        M = len(maps)
        for i in range(M):
            v2_loo = AstrariumV2()
            others = [maps[j] for j in range(M) if j != i]
            v2_loo.set_baselines({k: [m[k] for m in others] for k in v2_loo.sphere_names})
            loo_rows.append(_extract_cardiac_raw(v2_loo.step(maps[i], label=f"loo_{i}")))

        floors = {"fa_drop": 0.25, "fleet_R": 0.25, "es_ratio": 0.15}
        self._base_stats = {}
        for k, fl in floors.items():
            vals = np.array([row[k] for row in loo_rows], dtype=np.float64)
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) + fl
            self._base_stats[k] = (med, mad)

        self.reset_causal_state()
        info["sinus_loo_medians"] = {k: round(v[0], 4) for k, v in self._base_stats.items()}
        return info

    def step(self, ecg_window: np.ndarray, label: str = "") -> dict:
        W = prep_teven_window(ecg_window, rg_factor=self.rg_factor)
        r2 = self.v2.step(map_ecg_to_hepta_synced(W), label=label, reuse_last_as_past=(self._step_idx > 0))
        self._step_idx += 1

        gs = r2["grand_outer_shell"]
        tf = gs["time_field"]
        hg = gs["hepta_geometry"]
        st = gs["spatial_topology"]
        ne = gs["nonlinear_and_energy"]
        raw = _extract_cardiac_raw(r2)
        guardrails = list(gs.get("guardrail_alerts") or [])

        def _z(key):
            med, mad = self._base_stats.get(key, (0.0, 1.0))
            return (raw[key] - med) / (mad * 1.4826 + 1e-6)

        core_guardrails = [a for a in guardrails if a.startswith("Core:") and ("Flatline" in a or "DC Step" in a)]
        sev = compute_unified_severity(
            {
                "flow_alignment": _z("fa_drop"),
                "fleet_radius": _z("fleet_R"),
                "signed_polarity_shift": -_z("es_ratio"),
            },
            core_guardrails,
            self._consec_watch,
        )
        self._consec_watch = sev["consec_watch"]

        dip = hg.get("dipole_xyz") or [0.0, 0.0, 0.0]
        return {
            "mode": "heartwatch_v02_unified",
            "label": label,
            "tier": sev["tier"],
            "alert": sev["alert"],
            "unified_z": sev["unified_z"],
            "channels_fired": sev["channels_fired"],
            "channel_z": sev["channel_z"],
            "grand_verdict": r2.get("grand_verdict", ""),
            "most_divergent_sphere": st.get("most_divergent", ""),
            "propagation_mode": hg.get("propagation_mode", ""),
            "common_mode_rejected": bool(hg.get("common_mode_rejected", False)),
            "guardrail_alerts": guardrails,
            "v23_fleet_R": round(raw["fleet_R"], 4),
            "v23_fleet_tau": round(float(tf.get("fleet_tau") or 0.0), 4),
            "v23_fa_drop": round(raw["fa_drop"], 4),
            "v23_dipole_norm": round(float(np.linalg.norm(dip)), 4),
            "v23_asymmetry": round(float(st.get("asymmetry_ratio") or 0.0), 3),
            "v23_max_E_S": round(raw["es_ratio"], 3),
            "v23_max_nl_lock": round(float(ne.get("max_nonlinear_lock") or 0.0), 4),
        }


def _sim_sinus(n: int, rng: np.random.Generator, hr_hz: float = 1.15) -> np.ndarray:
    t = np.linspace(0.0, n / 120.0, n)
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    phase = 2 * np.pi * hr_hz * t + phi
    l1 = np.exp(-35.0 * (np.sin(phase / 2.0) ** 2)) + 0.25 * np.sin(phase - 0.8) + 0.06 * rng.normal(size=n)
    l2 = 0.8 * np.exp(-35.0 * (np.sin(phase / 2.0 + 0.05) ** 2)) - 0.2 * np.sin(phase - 0.6) + 0.06 * rng.normal(size=n)
    return np.column_stack([l1, l2])


def run_self_test():
    t0 = time.time()
    print("=== HEART-WATCH × ASTRARIUM v2.3.0 (v0.2 UNIFIED) — SELF-TEST (RESEARCH PROTOTYPE ONLY) ===")
    rng = np.random.default_rng(334)
    hw = HeartWatchAstrariumV23(rg_factor=2)
    hw.lock_baseline([_sim_sinus(512, rng) for _ in range(3)])

    r_sinus = hw.step(_sim_sinus(512, rng), label="normal_sinus")
    print(f"  [1/4 Normal Sinus]  tier={r_sinus['tier']:<10s} uz={r_sinus['unified_z']:5.2f} "
          f"fired={r_sinus['channels_fired']} | {r_sinus['grand_verdict']}")

    arr = _sim_sinus(512, rng, hr_hz=2.6)
    t = np.linspace(0, 4.2, 512)
    arr[:, 0] += 1.8 * np.sin(2 * np.pi * 4.5 * t) * np.exp(0.35 * t)
    arr[:, 1] -= 1.4 * np.cos(2 * np.pi * 7.2 * t)
    r_arr = hw.step(arr, label="arrhythmia_burst")
    assert r_arr["v23_fa_drop"] > r_sinus["v23_fa_drop"] and r_arr["v23_fa_drop"] >= 0.80
    print(f"  [2/4 Arrhythmia]    tier={r_arr['tier']:<10s} uz={r_arr['unified_z']:5.2f} "
          f"fired={r_arr['channels_fired']} | {r_arr['grand_verdict']}")

    dc_pop = _sim_sinus(512, rng)
    dc_pop[256:, :] += 25.0
    r_dc = hw.step(dc_pop, label="electrode_dc_step")
    print(f"  [3/4 DC-Step Pop]   tier={r_dc['tier']:<18s} guardrails={len(r_dc['guardrail_alerts'])} | {r_dc['grand_verdict']}")

    r_rec = hw.step(_sim_sinus(512, rng), label="sinus_recovery")
    assert np.isfinite(r_rec["v23_fleet_tau"])
    print(f"  [4/4 Recovery]      tier={r_rec['tier']:<10s} tau={r_rec['v23_fleet_tau']:+.3f} | {r_rec['grand_verdict']}")

    print(f"ALL 4 HEART-WATCH × ASTRARIUM v2.3.0 SELF-TESTS PASSED in {time.time() - t0:.2f}s!")


def main():
    ap = argparse.ArgumentParser(description="Heart-Watch × Astrarium v2.3.0 (Unified Zero-Preset Cardiac ECG Monitor)")
    ap.add_argument("--self-test", action="store_true", help="Run 4-scenario self-test")
    ap.add_argument("--csv", "--npy", dest="input_path", help="Path to CSV/TXT/NPY/NPZ ECG recording")
    ap.add_argument("--window", type=int, default=512, help="Window length in samples")
    ap.add_argument("--stride", type=int, default=256, help="Stride length in samples")
    ap.add_argument("--rg", type=int, default=2, help="T-even coarse-grain factor (keep >= 30 Hz per sphere)")
    ap.add_argument("--baseline-windows", type=int, default=3, help="Initial sinus windows for LOO baseline lock")
    ap.add_argument("--html-report", dest="html_report", help="Optional offline HTML report path")
    ap.add_argument("--json-out", dest="json_out", help="Optional JSON output path")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.input_path:
        ap.print_help()
        return

    data, _, _ = load_recording(args.input_path)
    starts = list(range(0, max(1, data.shape[0] - args.window + 1), args.stride))
    hw = HeartWatchAstrariumV23(rg_factor=args.rg)
    hw.lock_baseline([data[s : s + args.window] for s in starts[:args.baseline_windows]])

    frames = []
    for idx, s in enumerate(starts):
        out = hw.step(data[s : s + args.window], label=f"hw_{idx}[{s}:{s + args.window}]")
        out["frame_idx"] = idx
        out["is_baseline"] = idx < args.baseline_windows
        frames.append(out)
        print(f"  [{idx:03d}] {out['tier']:<10s} uz={out['unified_z']:5.2f} fired={out['channels_fired']} | {out['grand_verdict']}")

    if args.html_report:
        write_trajectory_html(frames, args.html_report, title=f"Heart-Watch v0.2 Unified — {os.path.basename(args.input_path)}")
        print(f"Saved HTML report: {args.html_report}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(frames, f, indent=2)


if __name__ == "__main__":
    main()
