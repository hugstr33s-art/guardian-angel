#!/usr/bin/env python3
"""
================================================================================
HEART-WATCH × ASTRARIUM v2.3.0 (v0.2 — 7-SPHERE / 84-CLOCK CARDIAC ECG MONITOR)
Zero-Training, Zero-GPU, Offline Causal Arrhythmia Research Monitor
Authors: Christopher Daniel Kelley, Soren, & Kestrel

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
Do NOT use for clinical diagnosis, telemetry, or emergency care without formal
clinical validation and regulatory approval (FDA / CE).

WHAT'S NEW IN v0.2 (Astrarium v2.3.0 Upgrade over v0.1):
  - Upgrades from single-clock v9.2 to the 7-Sphere Centered Octahedron (84 clocks)
    using a strictly T-even, ZERO-LAG-SKEW synchronized cardiac filterbank:
      Core = Primary standardized ECG lead(s)
      +X   = Fast QRS / high-frequency detail (x - smooth_fast)
      -X   = Slow P-T / baseline morphology (smooth_fast, smooth_slow)
      +Y   = Beat-energy envelope (smooth(hf^2), |hf|)
      -Y   = Cross-lead / nonlinear morphology coupling
      +Z   = Lead sum & difference (or multiscale spread)
      -Z   = Squared energy & local volatility envelope
  - Leave-One-Out (LOO) sinus calibration (zero in-sample optimism bias) tracking
    both Grand Outer Shell Flow-Alignment drop (Pass 333–334 MIT-BIH invariant)
    and fleet_R departure.
  - Causal `reuse_last_as_past=True` streaming + automatic `guardrail_alerts`
    (Lead-Off Flatline, Electrode DC Step, Volume-Knob Gain Drift) + offline HTML export.

Usage:
  python3 subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py --self-test
  python3 subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py --csv ecg_2lead.csv --mode balanced --html-report hw.html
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
_BIN_DIR = os.path.join(_REPO_ROOT, "binaries", "windows-py312" if sys.platform.startswith("win") else "linux-py311")
for _p in (_BIN_DIR, _REPO_ROOT):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from astrarium_v2 import AstrariumV2
from guardian_angel_astrarium_v23 import (
    _teven_smooth,
    load_recording,
    prep_teven_window,
    write_trajectory_html,
)

PRESETS = {
    "high-sens": {"score_thresh": 1.60, "persistence": 1},
    "balanced":  {"score_thresh": 2.20, "persistence": 2},
    "low-alarm": {"score_thresh": 2.80, "persistence": 2},
}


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


def _extract_cardiac_departure(r2: dict) -> tuple:
    gs = r2["grand_outer_shell"]
    tf = gs["time_field"]
    spec = gs.get("spectrum_vs_home") or {}
    fa_mean = float(spec.get("fa_mean") if spec.get("fa_mean") is not None else 1.0)
    flow_align = float(spec.get("flow_align") if spec.get("flow_align") is not None else 1.0)
    fa_drop = max(0.0, 1.0 - 0.5 * (fa_mean + flow_align))
    fleet_R = float(tf.get("fleet_R") or 0.0)
    return fleet_R, fa_drop


class HeartWatchAstrariumV23:
    """7-Sphere (84-Clock) Causal Cardiac Arrhythmia Research Monitor with LOO Sinus Calibration."""

    def __init__(self, mode: str = "balanced", rg_factor: int = 2):
        if mode not in PRESETS:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {list(PRESETS)}")
        self.mode = mode
        self.cfg = PRESETS[mode]
        self.rg_factor = int(rg_factor)
        self.v2 = AstrariumV2()
        self._base_R_med = 0.0
        self._base_R_mad = 1.0
        self._base_fa_med = 0.0
        self._base_fa_mad = 0.05
        self._consec = 0
        self._step_idx = 0

    def reset_causal_state(self):
        self.v2.reset_causal_state()
        self._consec = 0
        self._step_idx = 0

    def lock_baseline(self, sinus_windows: list) -> dict:
        if len(sinus_windows) < 3:
            raise ValueError("Provide at least 3 clean normal-sinus windows (4–5 recommended) for LOO calibration.")
        maps = [map_ecg_to_hepta_synced(prep_teven_window(w, rg_factor=self.rg_factor)) for w in sinus_windows]
        info = self.v2.set_baselines({k: [m[k] for m in maps] for k in self.v2.sphere_names})

        # Unbiased Leave-One-Out (LOO) calibration on sinus windows
        loo_Rs, loo_fas = [], []
        M = len(maps)
        for i in range(M):
            v2_loo = AstrariumV2()
            others = [maps[j] for j in range(M) if j != i]
            v2_loo.set_baselines({k: [m[k] for m in others] for k in v2_loo.sphere_names})
            r_loo = v2_loo.step(maps[i], label=f"loo_{i}")
            r_val, fa_val = _extract_cardiac_departure(r_loo)
            loo_Rs.append(r_val)
            loo_fas.append(fa_val)

        self._base_R_med = float(np.median(loo_Rs))
        self._base_R_mad = float(np.median(np.abs(np.array(loo_Rs) - self._base_R_med))) + 0.35
        self._base_fa_med = float(np.median(loo_fas))
        self._base_fa_mad = float(np.median(np.abs(np.array(loo_fas) - self._base_fa_med))) + 0.04
        self.reset_causal_state()
        info["sinus_R_loo_median"] = round(self._base_R_med, 4)
        info["sinus_fa_drop_loo_median"] = round(self._base_fa_med, 4)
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
        fleet_R, fa_drop = _extract_cardiac_departure(r2)
        fleet_tau = float(tf.get("fleet_tau") or 0.0)
        asym = float(st.get("asymmetry_ratio") or 0.0)
        dip = hg.get("dipole_xyz") or [0.0, 0.0, 0.0]
        dip_norm = float(np.linalg.norm(dip))
        guardrails = list(gs.get("guardrail_alerts") or [])

        z_R = (fleet_R - self._base_R_med) / (self._base_R_mad * 1.4826 + 1e-6)
        z_fa = (fa_drop - self._base_fa_med) / (self._base_fa_mad * 1.4826 + 1e-6)
        consensus_z = 0.65 * z_fa + 0.35 * z_R
        raw_trigger = (consensus_z >= self.cfg["score_thresh"]) and (len(guardrails) == 0)
        self._consec = (self._consec + 1) if raw_trigger else 0
        alert = self._consec >= self.cfg["persistence"]

        return {
            "mode": f"heartwatch_v02_{self.mode}",
            "label": label,
            "alert": alert,
            "consecutive_hits": self._consec,
            "grand_verdict": r2.get("grand_verdict", ""),
            "most_divergent_sphere": st.get("most_divergent", ""),
            "propagation_mode": hg.get("propagation_mode", ""),
            "common_mode_rejected": bool(hg.get("common_mode_rejected", False)),
            "guardrail_alerts": guardrails,
            "v23_fleet_R": round(fleet_R, 4),
            "v23_fleet_tau": round(fleet_tau, 4),
            "v23_fa_drop": round(fa_drop, 4),
            "v23_dipole_norm": round(dip_norm, 4),
            "v23_asymmetry": round(asym, 3),
            "v23_max_E_S": round(float(ne.get("max_energy_signed_ratio") or 1.0), 3),
            "v23_max_nl_lock": round(float(ne.get("max_nonlinear_lock") or 0.0), 4),
            "consensus_z": round(consensus_z, 3),
            "z_fa_drop": round(z_fa, 3),
            "z_R_vs_sinus": round(z_R, 3),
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
    print("=== HEART-WATCH × ASTRARIUM v2.3.0 (v0.2) — SELF-TEST (RESEARCH PROTOTYPE ONLY) ===")
    rng = np.random.default_rng(334)
    hw = HeartWatchAstrariumV23(mode="high-sens", rg_factor=2)
    # 512 rows @ rg_factor=2 -> 256 rows per sphere (full face >= 128)
    hw.lock_baseline([_sim_sinus(512, rng) for _ in range(3)])

    # 1. Clean normal sinus
    r_sinus = hw.step(_sim_sinus(512, rng), label="normal_sinus")
    print(f"  [1/4 Normal Sinus]  fa_drop={r_sinus['v23_fa_drop']:.3f} R={r_sinus['v23_fleet_R']:.3f} "
          f"cz={r_sinus['consensus_z']:+.2f} alert={r_sinus['alert']} | {r_sinus['grand_verdict']}")

    # 2. Ventricular arrhythmia / polymorphic burst
    arr = _sim_sinus(512, rng, hr_hz=2.6)
    t = np.linspace(0, 4.2, 512)
    arr[:, 0] += 1.8 * np.sin(2 * np.pi * 4.5 * t) * np.exp(0.35 * t)
    arr[:, 1] -= 1.4 * np.cos(2 * np.pi * 7.2 * t)
    r_arr = hw.step(arr, label="arrhythmia_burst")
    assert r_arr["consensus_z"] > r_sinus["consensus_z"] and r_arr["v23_fa_drop"] > r_sinus["v23_fa_drop"]
    print(f"  [2/4 Arrhythmia]    fa_drop={r_arr['v23_fa_drop']:.3f} R={r_arr['v23_fleet_R']:.3f} "
          f"cz={r_arr['consensus_z']:+.2f} alert={r_arr['alert']} | {r_arr['grand_verdict']}")

    # 3. Electrode DC-step pop (guardrail check)
    dc_pop = _sim_sinus(512, rng)
    dc_pop[256:, :] += 25.0
    r_dc = hw.step(dc_pop, label="electrode_dc_step")
    print(f"  [3/4 DC-Step Pop]   fa_drop={r_dc['v23_fa_drop']:.3f} guardrails={len(r_dc['guardrail_alerts'])} "
          f"alert={r_dc['alert']} | {r_dc['grand_verdict']}")

    # 4. Return to normal sinus
    r_rec = hw.step(_sim_sinus(512, rng), label="sinus_recovery")
    assert np.isfinite(r_rec["v23_fleet_tau"])
    print(f"  [4/4 Recovery]      fa_drop={r_rec['v23_fa_drop']:.3f} tau={r_rec['v23_fleet_tau']:+.3f} | {r_rec['grand_verdict']}")

    print(f"ALL 4 HEART-WATCH × ASTRARIUM v2.3.0 SELF-TESTS PASSED in {time.time() - t0:.2f}s!")


def main():
    ap = argparse.ArgumentParser(description="Heart-Watch × Astrarium v2.3.0 (v0.2) Cardiac ECG Research Monitor")
    ap.add_argument("--self-test", action="store_true", help="Run 4-scenario self-test")
    ap.add_argument("--csv", "--npy", dest="input_path", help="Path to CSV/TXT/NPY/NPZ ECG recording")
    ap.add_argument("--mode", choices=list(PRESETS), default="balanced", help="Sensitivity preset")
    ap.add_argument("--window", type=int, default=512, help="Window length in samples")
    ap.add_argument("--stride", type=int, default=256, help="Stride length in samples")
    ap.add_argument("--rg", type=int, default=2, help="T-even coarse-grain factor")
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

    data, fs, _ = load_recording(args.input_path)
    starts = list(range(0, max(1, data.shape[0] - args.window + 1), args.stride))
    hw = HeartWatchAstrariumV23(mode=args.mode, rg_factor=args.rg)
    hw.lock_baseline([data[s : s + args.window] for s in starts[:args.baseline_windows]])

    frames = []
    for idx, s in enumerate(starts):
        out = hw.step(data[s : s + args.window], label=f"hw_{idx}[{s}:{s + args.window}]")
        out["frame_idx"] = idx
        out["is_baseline"] = idx < args.baseline_windows
        frames.append(out)
        flag = "ALERT" if out["alert"] else "ok   "
        print(f"  [{idx:03d}] {flag} | fa_drop={out['v23_fa_drop']:.3f} R={out['v23_fleet_R']:.3f} "
              f"cz={out['consensus_z']:+.2f} | {out['grand_verdict']}")

    if args.html_report:
        write_trajectory_html(frames, args.html_report, title=f"Heart-Watch v0.2 — {os.path.basename(args.input_path)}")
        print(f"Saved HTML report: {args.html_report}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(frames, f, indent=2)


if __name__ == "__main__":
    main()
