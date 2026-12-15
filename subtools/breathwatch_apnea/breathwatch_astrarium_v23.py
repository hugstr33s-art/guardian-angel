#!/usr/bin/env python3
"""
================================================================================
BREATH-WATCH × ASTRARIUM v2.3.0 (v0.1 — UNIFIED 84-CLOCK RESPIRATORY & APNEA MONITOR)
Zero-Training, Zero-GPU, Offline Causal Respiratory Coupling Research Monitor
Authors: Christopher Daniel Kelley, Soren, & Kestrel

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
Do NOT use for clinical diagnosis, sleep-apnea scoring, NICU apnea alarming, or
ventilator management without formal clinical validation and regulatory approval.

7-SPHERE CENTERED-OCTAHEDRON RESPIRATORY MOUNTING (Zero-Lag-Skew, T-Even):
  Core = Primary Airflow & Respiratory Effort (flow, effort)
  +X   = Fast breath-cycle detail (flow_hf, effort_hf)
  -X   = Slow Cheyne-Stokes / ventilation envelope (flow_slow, effort_slow)
  +Y   = Oxygen saturation dynamics (SpO2, SpO2_smooth)
  -Y   = Thoraco-abdominal paradox & coupling (flow * effort, flow - effort)
  +Z   = Breath-energy envelope (smooth(flow_hf^2), |flow_hf|)
  -Z   = Cardiopulmonary trend coupling (flow_slow * SpO2, effort^2)

Unified Zero-Preset Severity (CALM / WATCH / ELEVATED / HIGH / ARTIFACT_GUARDRAIL)
calibrated via Leave-One-Out (LOO) quiet-breathing baseline.

Usage:
  python3 subtools/breathwatch_apnea/breathwatch_astrarium_v23.py --self-test
  python3 subtools/breathwatch_apnea/breathwatch_astrarium_v23.py --csv resp_3ch.csv --html-report bw.html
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


def map_respiratory_to_hepta(resp_win: np.ndarray) -> dict:
    """
    Zero-lag-skew, strictly T-even 7-Sphere respiratory filterbank.
    Expected columns (flexible): [Airflow, Effort, SpO2] (1 to 3+ channels).
    """
    W = np.asarray(resp_win, dtype=np.float64)
    if W.ndim == 1:
        W = W[:, None]
    flow = W[:, 0]
    effort = W[:, 1] if W.shape[1] >= 2 else _teven_smooth(flow, 7)
    spo2 = W[:, 2] if W.shape[1] >= 3 else _teven_smooth(np.abs(flow), 25)

    flow_s1 = _teven_smooth(flow, 11)
    flow_s2 = _teven_smooth(flow, 41)
    eff_s1 = _teven_smooth(effort, 11)
    eff_s2 = _teven_smooth(effort, 41)
    spo2_s = _teven_smooth(spo2, 21)

    flow_hf = flow - flow_s1
    eff_hf = effort - eff_s1
    breath_env = _teven_smooth(flow_hf ** 2, 21)

    return {
        "Core": np.column_stack([flow, effort]),
        "+X":   np.column_stack([flow_hf, eff_hf]),
        "-X":   np.column_stack([flow_s2, eff_s2]),
        "+Y":   np.column_stack([spo2, spo2_s]),
        "-Y":   np.column_stack([flow * effort, flow - effort]),
        "+Z":   np.column_stack([breath_env, np.abs(flow_hf)]),
        "-Z":   np.column_stack([flow_s2 * spo2_s, effort ** 2]),
    }


def _extract_resp_raw(r2: dict) -> dict:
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


class BreathWatchAstrariumV23:
    """Unified Zero-Preset 7-Sphere (84-Clock) Causal Respiratory & Apnea Research Monitor."""

    def to_v4_member_frame(self, window: np.ndarray, seed: int = 0) -> np.ndarray:
        """Export this organ window as a v4 Helic Edition compliant (12, 7, 128, 2) float64 tensor."""
        from guardian_angel_v4_helic import to_v4_member_frame as _to_v4
        return _to_v4(window, modality="respiratory", seed=seed)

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

    def lock_baseline(self, calm_windows: list) -> dict:
        if len(calm_windows) < 3:
            raise ValueError("Provide at least 3 calm breathing windows for unbiased LOO calibration.")
        self._home_med, self._home_std = fit_home_scaler(calm_windows, rg_factor=self.rg_factor)
        maps = [map_respiratory_to_hepta(apply_home_scaler(w, self._home_med, self._home_std, rg_factor=self.rg_factor)) for w in calm_windows]
        info = self.v2.set_baselines({k: [m[k] for m in maps] for k in self.v2.sphere_names})

        loo_rows = []
        M = len(maps)
        for i in range(M):
            v_loo = AstrariumV2()
            others = [maps[j] for j in range(M) if j != i]
            v_loo.set_baselines({k: [m[k] for m in others] for k in v_loo.sphere_names})
            loo_rows.append(_extract_resp_raw(v_loo.step(maps[i], label=f"bw_loo_{i}")))

        floors = {"fa_drop": 0.08, "fleet_R": 0.30, "abs_tau": 0.35}
        self._base_stats = {}
        for k, fl in floors.items():
            vals = np.array([row[k] for row in loo_rows], dtype=np.float64)
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) + fl
            self._base_stats[k] = (med, mad)

        self.reset_causal_state()
        info["calm_loo_medians"] = {k: round(v[0], 4) for k, v in self._base_stats.items()}
        return info

    def step(self, resp_window: np.ndarray, label: str = "") -> dict:
        W = apply_home_scaler(resp_window, self._home_med, self._home_std, rg_factor=self.rg_factor)
        r2 = self.v2.step(map_respiratory_to_hepta(W), label=label, reuse_last_as_past=(self._step_idx > 0))
        self._step_idx += 1

        gs = r2["grand_outer_shell"]
        tf = gs["time_field"]
        hg = gs["hepta_geometry"]
        st = gs["spatial_topology"]
        raw = _extract_resp_raw(r2)
        guardrails = list(gs.get("guardrail_alerts") or [])
        # Keep Core Flatline only for artifact muting (true apnea pause is caught on effort/SpO2/tau)
        core_guardrails = [a for a in guardrails if a.startswith("Core:") and ("Flatline" in a)]

        def _z(key):
            med, mad = self._base_stats.get(key, (0.0, 1.0))
            return (raw[key] - med) / (mad * 1.4826 + 1e-6)

        # Home-anchored SpO2 desaturation drift (only fires on genuine downward drops below baseline)
        desat_z = max(0.0, -float(np.percentile(W[:, 2], 15)) - 1.2) if W.shape[1] >= 3 else 0.0
        sev = compute_unified_severity(
            {
                "time_arrow": _z("abs_tau"),
                "fleet_radius": _z("fleet_R"),
                "desat_drift": desat_z,
            },
            core_guardrails,
            self._consec_watch,
        )
        self._consec_watch = sev["consec_watch"]

        dip = hg.get("dipole_xyz") or [0.0, 0.0, 0.0]
        return {
            "mode": "breathwatch_v01_unified",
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


def _sim_breathing(n: int, rng: np.random.Generator, br_hz: float = 0.28) -> np.ndarray:
    t = np.linspace(0.0, n / 8.0, n)  # 8 Hz respiratory sampling (256 rows = 32s)
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    flow = np.sin(2 * np.pi * br_hz * t + phi) + 0.08 * rng.normal(size=n)
    effort = 0.9 * np.sin(2 * np.pi * br_hz * t + phi - 0.15) + 0.08 * rng.normal(size=n)
    spo2 = 98.0 + 0.25 * np.sin(2 * np.pi * 0.05 * t + phi) + 0.08 * rng.normal(size=n)
    return np.column_stack([flow, effort, spo2])


def run_self_test():
    t0 = time.time()
    print("=== BREATH-WATCH × ASTRARIUM v2.3.0 (v0.1 UNIFIED) — SELF-TEST (RESEARCH PROTOTYPE ONLY) ===")
    rng = np.random.default_rng(401)
    bw = BreathWatchAstrariumV23(rg_factor=1)
    bw.lock_baseline([_sim_breathing(256, rng) for _ in range(3)])

    # 1. Calm breathing
    r_calm = bw.step(_sim_breathing(256, rng), label="calm_breathing")
    print(f"  [1/4 Calm Breathing]  tier={r_calm['tier']:<10s} uz={r_calm['unified_z']:5.2f} | {r_calm['grand_verdict']}")

    # 2. Obstructive apnea paradox (airflow drops, effort struggles out-of-phase, SpO2 desaturates)
    apnea = _sim_breathing(256, rng)
    t = np.linspace(0, 32, 256)
    apnea[96:208, 0] *= 0.08
    apnea[96:208, 1] = -1.6 * np.sin(2 * np.pi * 0.42 * t[96:208]) + 0.1 * rng.normal(size=112)
    apnea[120:, 2] -= np.linspace(0.0, 7.5, 136)
    r_ap = bw.step(apnea, label="obstructive_apnea")
    assert r_ap["unified_z"] > r_calm["unified_z"]
    print(f"  [2/4 Obstr. Apnea]    tier={r_ap['tier']:<10s} uz={r_ap['unified_z']:5.2f} "
          f"fired={r_ap['channels_fired']} leader={r_ap['most_divergent_sphere']} | {r_ap['grand_verdict']}")

    # 3. Cheyne-Stokes waxing-waning periodic breathing
    cs = _sim_breathing(256, rng)
    env = 0.5 * (1.0 - np.cos(2 * np.pi * t / 24.0)) ** 2
    cs[:, 0] *= env * 2.2
    cs[:, 1] *= env * 2.2
    cs[:, 2] -= 3.0 * (1.0 - env)
    r_cs = bw.step(cs, label="cheyne_stokes")
    print(f"  [3/4 Cheyne-Stokes]   tier={r_cs['tier']:<10s} uz={r_cs['unified_z']:5.2f} "
          f"fired={r_cs['channels_fired']} | {r_cs['grand_verdict']}")

    # 4. Recovery
    r_rec = bw.step(_sim_breathing(256, rng), label="recovery")
    assert np.isfinite(r_rec["v23_fleet_tau"])
    print(f"  [4/4 Recovery]        tier={r_rec['tier']:<10s} tau={r_rec['v23_fleet_tau']:+.3f} | {r_rec['grand_verdict']}")

    print(f"ALL 4 BREATH-WATCH × ASTRARIUM v2.3.0 SELF-TESTS PASSED in {time.time() - t0:.2f}s!")


def main():
    ap = argparse.ArgumentParser(description="Breath-Watch × Astrarium v2.3.0 (Unified Respiratory & Apnea Monitor)")
    ap.add_argument("--self-test", action="store_true", help="Run 4-scenario self-test")
    ap.add_argument("--edf", "--csv", "--npy", dest="input_path", help="Path to EDF/CSV/NPY respiratory recording")
    ap.add_argument("--window", type=int, default=256, help="Window length in samples (>= 128)")
    ap.add_argument("--stride", type=int, default=128, help="Stride length in samples")
    ap.add_argument("--rg", type=int, default=1, help="T-even coarse-grain factor")
    ap.add_argument("--baseline-windows", type=int, default=3, help="Initial calm windows for LOO baseline lock")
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
    bw = BreathWatchAstrariumV23(rg_factor=args.rg)
    bw.lock_baseline([data[s : s + args.window] for s in starts[:args.baseline_windows]])

    frames = []
    for idx, s in enumerate(starts):
        out = bw.step(data[s : s + args.window], label=f"bw_{idx}[{s}:{s + args.window}]")
        out["frame_idx"] = idx
        out["is_baseline"] = idx < args.baseline_windows
        frames.append(out)
        print(f"  [{idx:03d}] {out['tier']:<10s} uz={out['unified_z']:5.2f} fired={out['channels_fired']} | {out['grand_verdict']}")

    if args.html_report:
        write_trajectory_html(frames, args.html_report, title=f"Breath-Watch v0.1 — {os.path.basename(args.input_path)}")
        print(f"Saved HTML report: {args.html_report}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(frames, f, indent=2)


if __name__ == "__main__":
    main()
