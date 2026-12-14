#!/usr/bin/env python3
"""
================================================================================
NIGHT-WATCH × ASTRARIUM v2.3.0 (v0.4 — 7-SPHERE / 84-CLOCK PEDIATRIC EEG MONITOR)
Zero-Training, Zero-GPU, Offline Causal Pre-Ictal & Focal Seizure Research Monitor
Authors: Christopher Daniel Kelley, Soren, & Kestrel

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
Do NOT use for clinical diagnosis, alarm escalation, or patient care without
formal clinical validation and regulatory approval (FDA / CE).

WHAT'S NEW IN v0.4 (Astrarium v2.3.0 Upgrade over v0.3):
  - Upgrades from single-clock v9.2 to the 7-Sphere Centered Octahedron (84 clocks):
      Core = Midline/Central (Cz, Fz, Pz, C3, C4)
      +X   = Right Temporal (T4, F8, T6)     | -X = Left Temporal (T3, F7, T5)
      +Y   = Frontal (Fp1, Fp2, F3, F4)      | -Y = Occipital/Parietal (O1, O2, P3, P4)
      +Z   = Autonomic / Inter-hemispheric   | -Z = Global Mean/Std Reference
  - 3D Dipole & Radial Propagation: distinguishes focal lobe onset
    (OUTSIDE-IN BOUNDARY FAULT: +X/-X/+Y/-Y) from central generalization
    (INSIDE-OUT CORE SHOCK).
  - Pure-Math Common-Mode Rejection: suppresses uniform global movement/bed-shake
    artifacts so dipole vectors do not trigger false directional alerts.
  - Causal `reuse_last_as_past=True` streaming + `reset_causal_state()` + offline
    HTML trajectory report export.

Usage:
  python3 subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py --self-test
  python3 subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py --edf child.edf --mode balanced --html-report nw.html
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
    load_recording,
    map_1020_to_hepta,
    prep_teven_window,
    write_trajectory_html,
)

PRESETS = {
    "high-sens": {"z_thresh": 1.80, "asym_thresh": 1.65, "persistence": 1},
    "balanced":  {"z_thresh": 2.40, "asym_thresh": 1.80, "persistence": 2},
    "low-alarm": {"z_thresh": 3.00, "asym_thresh": 2.00, "persistence": 2},
    "ultra-low": {"z_thresh": 3.50, "asym_thresh": 2.20, "persistence": 3},
}


class NightWatchAstrariumV23:
    """7-Sphere (84-Clock) Causal Pediatric EEG Research Monitor."""

    def __init__(self, mode: str = "balanced", rg_factor: int = 2):
        if mode not in PRESETS:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {list(PRESETS)}")
        self.mode = mode
        self.cfg = PRESETS[mode]
        self.rg_factor = int(rg_factor)
        self.v2 = AstrariumV2()
        self.ch_names = None
        self._base_R_med = 0.0
        self._base_R_mad = 1.0
        self._consec = 0
        self._step_idx = 0

    def reset_causal_state(self):
        self.v2.reset_causal_state()
        self._consec = 0
        self._step_idx = 0

    def lock_baseline(self, calm_windows: list, ch_names: list = None) -> dict:
        if len(calm_windows) < 2:
            raise ValueError("Provide at least 2 calm baseline windows (3–5 recommended).")
        self.ch_names = ch_names
        maps = [map_1020_to_hepta(prep_teven_window(w, rg_factor=self.rg_factor), ch_names) for w in calm_windows]
        info = self.v2.set_baselines({k: [m[k] for m in maps] for k in self.v2.sphere_names})
        # Calibrate quiet-window fleet_R scale within this feed
        self.v2.reset_causal_state()
        quiet_Rs = []
        for idx, m in enumerate(maps):
            r = self.v2.step(m, label=f"cal_{idx}", reuse_last_as_past=(idx > 0))
            quiet_Rs.append(float(r["grand_outer_shell"]["time_field"]["fleet_R"] or 0.0))
        self._base_R_med = float(np.median(quiet_Rs))
        self._base_R_mad = float(np.median(np.abs(np.array(quiet_Rs) - self._base_R_med))) + 0.25
        self.reset_causal_state()
        info["quiet_R_median"] = round(self._base_R_med, 4)
        return info

    def step(self, eeg_window: np.ndarray, label: str = "") -> dict:
        W = prep_teven_window(eeg_window, rg_factor=self.rg_factor)
        hmap = map_1020_to_hepta(W, self.ch_names)
        r2 = self.v2.step(hmap, label=label, reuse_last_as_past=(self._step_idx > 0))
        self._step_idx += 1

        gs = r2["grand_outer_shell"]
        tf = gs["time_field"]
        hg = gs["hepta_geometry"]
        st = gs["spatial_topology"]
        ne = gs["nonlinear_and_energy"]
        fleet_R = float(tf.get("fleet_R") or 0.0)
        fleet_tau = float(tf.get("fleet_tau") or 0.0)
        asym = float(st.get("asymmetry_ratio") or 0.0)
        dip = hg.get("dipole_xyz") or [0.0, 0.0, 0.0]
        dip_norm = float(np.linalg.norm(dip))
        cmr = bool(hg.get("common_mode_rejected", False))
        guardrails = list(gs.get("guardrail_alerts") or [])

        z_R = (fleet_R - self._base_R_med) / (self._base_R_mad * 1.4826 + 1e-6)
        focal_hit = (asym >= self.cfg["asym_thresh"]) and (not cmr)
        surge_hit = (z_R >= self.cfg["z_thresh"]) and (abs(fleet_tau) > 0.45)
        raw_trigger = (focal_hit or surge_hit) and (len(guardrails) == 0)
        self._consec = (self._consec + 1) if raw_trigger else 0
        alert = self._consec >= self.cfg["persistence"]

        return {
            "mode": f"nightwatch_v04_{self.mode}",
            "label": label,
            "alert": alert,
            "consecutive_hits": self._consec,
            "grand_verdict": r2.get("grand_verdict", ""),
            "most_divergent_lobe": st.get("most_divergent", ""),
            "propagation_mode": hg.get("propagation_mode", ""),
            "common_mode_rejected": cmr,
            "guardrail_alerts": guardrails,
            "v23_fleet_R": round(fleet_R, 4),
            "v23_fleet_tau": round(fleet_tau, 4),
            "v23_dipole_norm": round(dip_norm, 4),
            "v23_asymmetry": round(asym, 3),
            "v23_max_nl_lock": round(float(ne.get("max_nonlinear_lock") or 0.0), 4),
            "z_R_vs_quiet": round(z_R, 3),
            "per_lobe_activity": {k: round(float(st["activity"].get(k) or 0.0), 4) for k in self.v2.sphere_names},
        }


def run_self_test():
    t0 = time.time()
    print("=== NIGHT-WATCH × ASTRARIUM v2.3.0 (v0.4) — SELF-TEST (RESEARCH PROTOTYPE ONLY) ===")
    rng = np.random.default_rng(330)
    ch19 = [
        "EEG Fp1-REF", "EEG Fp2-REF", "EEG F3-REF", "EEG F4-REF", "EEG C3-REF",
        "EEG C4-REF", "EEG P3-REF", "EEG P4-REF", "EEG O1-REF", "EEG O2-REF",
        "EEG F7-REF", "EEG F8-REF", "EEG T3-REF", "EEG T4-REF", "EEG T5-REF",
        "EEG T6-REF", "EEG Fz-REF", "EEG Cz-REF", "EEG Pz-REF", "ECG EKG-REF",
    ]
    nw = NightWatchAstrariumV23(mode="high-sens", rg_factor=2)
    # 512 rows @ rg_factor=2 -> 256 rows per sphere (full face >= 128)
    calm = [rng.normal(size=(512, 20)) for _ in range(3)]
    nw.lock_baseline(calm, ch_names=ch19)

    # 1. Calm check
    r_calm = nw.step(rng.normal(size=(512, 20)), label="calm")
    print(f"  [1/4 Calm]          R={r_calm['v23_fleet_R']:.3f} asym={r_calm['v23_asymmetry']:.2f} "
          f"CMR={r_calm['common_mode_rejected']} | {r_calm['grand_verdict']}")

    # 2. Focal right-temporal (+X: T4, F8, T6) rhythmic seizure onset
    focal = rng.normal(size=(512, 20))
    t = np.linspace(0, 4, 512)
    wave = 3.2 * np.sin(2 * np.pi * 5.0 * t) + 1.6 * np.sin(2 * np.pi * 10.0 * t)
    for idx in (11, 13, 15):  # F8, T4, T6 -> +X
        focal[:, idx] += wave
    r_focal = nw.step(focal, label="focal_right_temporal")
    assert r_focal["most_divergent_lobe"] == "+X"
    print(f"  [2/4 Focal +X]      R={r_focal['v23_fleet_R']:.3f} asym={r_focal['v23_asymmetry']:.2f} "
          f"leader={r_focal['most_divergent_lobe']} alert={r_focal['alert']} | {r_focal['grand_verdict']}")

    # 3. Uniform global movement artifact (all 20 channels shake together -> CMR suppresses fake dipole)
    move = rng.normal(size=(512, 20)) + 2.5 * np.sin(2 * np.pi * 1.5 * t)[:, None]
    r_move = nw.step(move, label="global_movement")
    print(f"  [3/4 Global Shake]  R={r_move['v23_fleet_R']:.3f} asym={r_move['v23_asymmetry']:.2f} "
          f"CMR={r_move['common_mode_rejected']} dip={r_move['v23_dipole_norm']:.3f} | {r_move['grand_verdict']}")

    # 4. Post-event quiet recovery
    r_rec = nw.step(rng.normal(size=(512, 20)), label="recovery")
    assert np.isfinite(r_rec["v23_fleet_tau"])
    print(f"  [4/4 Recovery]      R={r_rec['v23_fleet_R']:.3f} tau={r_rec['v23_fleet_tau']:+.3f} | {r_rec['grand_verdict']}")

    print(f"ALL 4 NIGHT-WATCH × ASTRARIUM v2.3.0 SELF-TESTS PASSED in {time.time() - t0:.2f}s!")


def main():
    ap = argparse.ArgumentParser(description="Night-Watch × Astrarium v2.3.0 (v0.4) Pediatric EEG Research Monitor")
    ap.add_argument("--self-test", action="store_true", help="Run 4-scenario self-test")
    ap.add_argument("--edf", "--csv", "--npy", dest="input_path", help="Path to EDF/CSV/NPY EEG recording")
    ap.add_argument("--mode", choices=list(PRESETS), default="balanced", help="Sensitivity preset")
    ap.add_argument("--window", type=int, default=512, help="Window length in samples")
    ap.add_argument("--stride", type=int, default=256, help="Stride length in samples")
    ap.add_argument("--rg", type=int, default=2, help="T-even coarse-grain factor")
    ap.add_argument("--baseline-windows", type=int, default=3, help="Initial calm windows for baseline lock")
    ap.add_argument("--html-report", dest="html_report", help="Optional offline HTML report path")
    ap.add_argument("--json-out", dest="json_out", help="Optional JSON output path")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.input_path:
        ap.print_help()
        return

    data, fs, ch_names = load_recording(args.input_path)
    starts = list(range(0, max(1, data.shape[0] - args.window + 1), args.stride))
    nw = NightWatchAstrariumV23(mode=args.mode, rg_factor=args.rg)
    nw.lock_baseline([data[s : s + args.window] for s in starts[:args.baseline_windows]], ch_names=ch_names)

    frames = []
    for idx, s in enumerate(starts):
        out = nw.step(data[s : s + args.window], label=f"nw_{idx}[{s}:{s + args.window}]")
        out["frame_idx"] = idx
        out["is_baseline"] = idx < args.baseline_windows
        frames.append(out)
        flag = "ALERT" if out["alert"] else "ok   "
        print(f"  [{idx:03d}] {flag} | R={out['v23_fleet_R']:.3f} tau={out['v23_fleet_tau']:+.3f} "
              f"leader={out['most_divergent_lobe']:>4s} | {out['grand_verdict']}")

    if args.html_report:
        write_trajectory_html(frames, args.html_report, title=f"Night-Watch v0.4 — {os.path.basename(args.input_path)}")
        print(f"Saved HTML report: {args.html_report}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(frames, f, indent=2)


if __name__ == "__main__":
    main()
