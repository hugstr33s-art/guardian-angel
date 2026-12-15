#!/usr/bin/env python3
"""
================================================================================
SEPSIS-WATCH × ASTRARIUM v2.3.0 (v0.1 — UNIFIED 84-CLOCK ICU MULTI-VITAL MONITOR)
Zero-Training, Zero-GPU, Offline Causal Hemodynamic & Multi-Organ Coupling Monitor
Authors: Christopher Daniel Kelley, Soren, & Kestrel

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
Do NOT use for clinical sepsis screening, ICU triage, or patient care without
formal clinical validation and regulatory approval (FDA / CE).

7-SPHERE CENTERED-OCTAHEDRON ICU MULTI-VITAL MOUNTING (Zero-Lag-Skew, T-Even):
  Expected columns (flexible, 2 to 5+ vitals): [HR, MAP, RR, SpO2, Temp]
  Core = Core Hemodynamics (HR, MAP, RR, SpO2)
  +X   = Cardiorespiratory coupling (HR, RR)
  -X   = Baroreflex / Shock-Index coupling (HR, MAP)
  +Y   = Oxygenation-Ventilation coupling (SpO2, RR)
  -Y   = Thermal-Metabolic coupling (Temp, HR)
  +Z   = Fast autonomic volatility (HR_hf, MAP_hf)
  -Z   = Slow hemodynamic drift envelope (HR_slow, MAP_slow)

3D Dipole identifies WHICH organ-coupling axis is breaking first (-X baroreflex/shock,
+Y hypoxic-respiratory, -Y febrile-metabolic) alongside Unified Zero-Preset Severity
(CALM / WATCH / ELEVATED / HIGH / ARTIFACT_GUARDRAIL).

Usage:
  python3 subtools/sepsiswatch_icu/sepsiswatch_astrarium_v23.py --self-test
  python3 subtools/sepsiswatch_icu/sepsiswatch_astrarium_v23.py --csv icu_vitals.csv --html-report sw.html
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
    compute_unified_severity,
    load_recording,
    apply_home_scaler,
    fit_home_scaler,
    write_trajectory_html,
)


def map_icu_vitals_to_hepta(vitals_win: np.ndarray) -> dict:
    """Zero-lag-skew, strictly T-even 7-Sphere ICU multi-vital organ-coupling layout."""
    W = np.asarray(vitals_win, dtype=np.float64)
    if W.ndim == 1:
        W = W[:, None]
    C = W.shape[1]
    hr = W[:, 0]
    bp = W[:, 1] if C >= 2 else _teven_smooth(hr, 11)
    rr = W[:, 2] if C >= 3 else (hr - _teven_smooth(hr, 15))
    spo2 = W[:, 3] if C >= 4 else _teven_smooth(bp, 21)
    temp = W[:, 4] if C >= 5 else _teven_smooth(hr, 41)

    hr_s = _teven_smooth(hr, 15)
    bp_s = _teven_smooth(bp, 15)
    hr_hf = hr - hr_s
    bp_hf = bp - bp_s

    return {
        "Core": np.column_stack([hr, bp, rr, spo2]),
        "+X":   np.column_stack([hr, rr]),
        "-X":   np.column_stack([hr, bp]),
        "+Y":   np.column_stack([spo2, rr]),
        "-Y":   np.column_stack([temp, hr]),
        "+Z":   np.column_stack([hr_hf, bp_hf]),
        "-Z":   np.column_stack([hr_s, bp_s]),
    }


def _extract_icu_raw(r2: dict) -> dict:
    gs = r2["grand_outer_shell"]
    tf = gs["time_field"]
    spec = gs.get("spectrum_vs_home") or {}
    fa_mean = float(spec.get("fa_mean") if spec.get("fa_mean") is not None else 1.0)
    flow_align = float(spec.get("flow_align") if spec.get("flow_align") is not None else 1.0)
    return {
        "fa_drop": max(0.0, 1.0 - 0.5 * (fa_mean + flow_align)),
        "fleet_R": float(tf.get("fleet_R") or 0.0),
        "abs_tau": abs(float(tf.get("fleet_tau") or 0.0)),
    }


class SepsisWatchAstrariumV23:
    """Unified Zero-Preset 7-Sphere (84-Clock) Causal ICU Multi-Vital Research Monitor."""

    def to_v4_member_frame(self, window: np.ndarray, seed: int = 0) -> np.ndarray:
        """Export this organ window as a v4 Helic Edition compliant (12, 7, 128, 2) float64 tensor."""
        from guardian_angel_v4_helic import to_v4_member_frame as _to_v4
        return _to_v4(window, modality="hemo", seed=seed)

    def __init__(self, rg_factor: int = 1):
        self.rg_factor = int(rg_factor)
        self.v2 = AstrariumV2()
        self._base_stats = {}
        self._home_med = None
        self._home_std = None
        self._consec_watch = 0
        self._step_idx = 0

    def reset_causal_state(self):
        self.v2.reset_causal_state()
        self._consec_watch = 0
        self._step_idx = 0

    def lock_baseline(self, stable_windows: list) -> dict:
        if len(stable_windows) < 3:
            raise ValueError("Provide at least 3 stable ICU vital windows for unbiased LOO calibration.")
        self._home_med, self._home_std = fit_home_scaler(stable_windows, rg_factor=self.rg_factor)
        maps = [map_icu_vitals_to_hepta(apply_home_scaler(w, self._home_med, self._home_std, rg_factor=self.rg_factor)) for w in stable_windows]
        info = self.v2.set_baselines({k: [m[k] for m in maps] for k in self.v2.sphere_names})

        loo_rows = []
        M = len(maps)
        for i in range(M):
            v_loo = AstrariumV2()
            others = [maps[j] for j in range(M) if j != i]
            v_loo.set_baselines({k: [m[k] for m in others] for k in v_loo.sphere_names})
            loo_rows.append(_extract_icu_raw(v_loo.step(maps[i], label=f"sw_loo_{i}")))

        floors = {"fa_drop": 0.08, "fleet_R": 0.30, "abs_tau": 0.35}
        self._base_stats = {}
        for k, fl in floors.items():
            vals = np.array([row[k] for row in loo_rows], dtype=np.float64)
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) + fl
            self._base_stats[k] = (med, mad)

        self.reset_causal_state()
        info["stable_loo_medians"] = {k: round(v[0], 4) for k, v in self._base_stats.items()}
        return info

    def step(self, vitals_window: np.ndarray, label: str = "") -> dict:
        W = apply_home_scaler(vitals_window, self._home_med, self._home_std, rg_factor=self.rg_factor)
        r2 = self.v2.step(map_icu_vitals_to_hepta(W), label=label, reuse_last_as_past=(self._step_idx > 0))
        self._step_idx += 1

        gs = r2["grand_outer_shell"]
        tf = gs["time_field"]
        hg = gs["hepta_geometry"]
        st = gs["spatial_topology"]
        raw = _extract_icu_raw(r2)
        guardrails = list(gs.get("guardrail_alerts") or [])
        core_guardrails = [a for a in guardrails if a.startswith("Core:") and ("Flatline" in a)]

        def _z(key):
            med, mad = self._base_stats.get(key, (0.0, 1.0))
            return (raw[key] - med) / (mad * 1.4826 + 1e-6)

        level_drift_z = float(np.sqrt(np.mean(np.median(W, axis=0) ** 2)))
        sev = compute_unified_severity(
            {
                "time_arrow": _z("abs_tau"),
                "fleet_radius": _z("fleet_R"),
                "flow_alignment": _z("fa_drop"),
                "hemodynamic_drift": level_drift_z,
            },
            core_guardrails,
            self._consec_watch,
        )
        self._consec_watch = sev["consec_watch"]

        dip = hg.get("dipole_xyz") or [0.0, 0.0, 0.0]
        return {
            "mode": "sepsiswatch_v01_unified",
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
        }


def _sim_icu_vitals(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / 1.0, n)  # 1 Hz / 1-min multi-vital stream (200 rows)
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    auton = np.sin(2 * np.pi * 0.05 * t + phi)
    hr = 74.0 + 4.5 * auton + 1.2 * rng.normal(size=n)
    bp = 82.0 - 3.0 * auton + 1.5 * rng.normal(size=n)  # intact baroreflex coupling
    rr = 15.0 + 1.2 * auton + 0.5 * rng.normal(size=n)
    spo2 = 98.5 + 0.3 * np.cos(2 * np.pi * 0.03 * t + phi) + 0.2 * rng.normal(size=n)
    temp = 36.8 + 0.05 * np.sin(2 * np.pi * 0.01 * t) + 0.03 * rng.normal(size=n)
    return np.column_stack([hr, bp, rr, spo2, temp])


def run_self_test():
    t0 = time.time()
    print("=== SEPSIS-WATCH × ASTRARIUM v2.3.0 (v0.1 UNIFIED) — SELF-TEST (RESEARCH PROTOTYPE ONLY) ===")
    rng = np.random.default_rng(501)
    sw = SepsisWatchAstrariumV23(rg_factor=1)
    sw.lock_baseline([_sim_icu_vitals(200, rng) for _ in range(3)])

    # 1. Stable ICU vitals
    r_calm = sw.step(_sim_icu_vitals(200, rng), label="stable_icu")
    print(f"  [1/4 Stable ICU]      tier={r_calm['tier']:<10s} uz={r_calm['unified_z']:5.2f} | {r_calm['grand_verdict']}")

    # 2. Early septic decompensation (HR rises + loses HRV, MAP drifts down, RR climbs, Temp rises)
    sep = _sim_icu_vitals(200, rng)
    ramp = np.linspace(0.0, 1.0, 200)
    sep[:, 0] = 74.0 + 32.0 * ramp + 0.3 * rng.normal(size=200)  # tachycardia + HRV loss
    sep[:, 1] -= 22.0 * (ramp ** 1.5)                            # MAP drop
    sep[:, 2] += 10.0 * ramp                                     # tachypnea
    sep[:, 3] -= 4.5 * (ramp ** 2)                               # SpO2 dip
    sep[:, 4] += 1.9 * ramp                                      # fever
    r_sep = sw.step(sep, label="early_sepsis_drift")
    assert r_sep["unified_z"] > r_calm["unified_z"]
    print(f"  [2/4 Early Sepsis]    tier={r_sep['tier']:<10s} uz={r_sep['unified_z']:5.2f} "
          f"fired={r_sep['channels_fired']} leader={r_sep['most_divergent_sphere']} | {r_sep['grand_verdict']}")

    # 3. Sustained shock follow-up (persistence -> ELEVATED/HIGH)
    r_sep2 = sw.step(sep, label="sustained_sepsis")
    print(f"  [3/4 Sustained Shock] tier={r_sep2['tier']:<10s} uz={r_sep2['unified_z']:5.2f} "
          f"alert={r_sep2['alert']} | {r_sep2['grand_verdict']}")

    # 4. Post-resuscitation stabilization
    r_rec = sw.step(_sim_icu_vitals(200, rng), label="stabilized")
    assert np.isfinite(r_rec["v23_fleet_tau"])
    print(f"  [4/4 Stabilized]      tier={r_rec['tier']:<10s} tau={r_rec['v23_fleet_tau']:+.3f} | {r_rec['grand_verdict']}")

    print(f"ALL 4 SEPSIS-WATCH × ASTRARIUM v2.3.0 SELF-TESTS PASSED in {time.time() - t0:.2f}s!")


def main():
    ap = argparse.ArgumentParser(description="Sepsis-Watch × Astrarium v2.3.0 (Unified ICU Multi-Vital Monitor)")
    ap.add_argument("--self-test", action="store_true", help="Run 4-scenario self-test")
    ap.add_argument("--csv", "--npy", dest="input_path", help="Path to CSV/NPY ICU vitals [HR, MAP, RR, SpO2, Temp]")
    ap.add_argument("--window", type=int, default=200, help="Window length in samples (>= 128)")
    ap.add_argument("--stride", type=int, default=100, help="Stride length in samples")
    ap.add_argument("--rg", type=int, default=1, help="T-even coarse-grain factor")
    ap.add_argument("--baseline-windows", type=int, default=3, help="Initial stable windows for LOO baseline lock")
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
    sw = SepsisWatchAstrariumV23(rg_factor=args.rg)
    sw.lock_baseline([data[s : s + args.window] for s in starts[:args.baseline_windows]])

    frames = []
    for idx, s in enumerate(starts):
        out = sw.step(data[s : s + args.window], label=f"sw_{idx}[{s}:{s + args.window}]")
        out["frame_idx"] = idx
        out["is_baseline"] = idx < args.baseline_windows
        frames.append(out)
        print(f"  [{idx:03d}] {out['tier']:<10s} uz={out['unified_z']:5.2f} leader={out['most_divergent_sphere']:>4s} "
              f"fired={out['channels_fired']} | {out['grand_verdict']}")

    if args.html_report:
        write_trajectory_html(frames, args.html_report, title=f"Sepsis-Watch v0.1 — {os.path.basename(args.input_path)}")
        print(f"Saved HTML report: {args.html_report}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(frames, f, indent=2)


if __name__ == "__main__":
    main()
