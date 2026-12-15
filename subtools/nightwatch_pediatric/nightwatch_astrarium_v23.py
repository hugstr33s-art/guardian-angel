#!/usr/bin/env python3
"""
================================================================================
NIGHT-WATCH × ASTRARIUM v2.3.0 (v0.4 — UNIFIED ZERO-PRESET 84-CLOCK EEG MONITOR)
Zero-Training, Zero-GPU, Offline Causal Pre-Ictal & Focal Seizure Research Monitor
Authors: Christopher Daniel Kelley, Soren, & Kestrel

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
Do NOT use for clinical diagnosis, alarm escalation, or patient care without
formal clinical validation and regulatory approval (FDA / CE).

ARCHITECTURE (Zero-Preset Unified Multi-Channel Geometry):
  - 7-Sphere Centered Octahedron (84 clocks) on 10-20 pediatric EEG lobes:
      Core = Midline/Central (Cz, Fz, Pz, C3, C4)
      +X   = Right Temporal (T4, F8, T6)     | -X = Left Temporal (T3, F7, T5)
      +Y   = Frontal (Fp1, Fp2, F3, F4)      | -Y = Occipital/Parietal (O1, O2, P3, P4)
      +Z   = Autonomic / Inter-hemispheric   | -Z = Global Mean/Std Reference
  - Unbiased Leave-One-Out (LOO) calm-EEG calibration across ALL orthogonal channels
    simultaneously: fleet_radius, focal_asymmetry (Common-Mode Rejected), and nonlinear_lock.
  - Pure-geometry unified departure: unified_z = sqrt(sum(max(0, z_k)^2)) — reports
    all severity tiers at once (CALM / WATCH / ELEVATED / HIGH / ARTIFACT_GUARDRAIL)
    plus which lobe leads and which physical channels fired.

Usage:
  python3 subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py --self-test
  python3 subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py --edf child.edf --html-report nw.html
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
    compute_unified_severity,
    load_recording,
    map_1020_to_hepta,
    prep_teven_window,
    write_trajectory_html,
)


def _extract_eeg_raw(r2: dict) -> dict:
    gs = r2["grand_outer_shell"]
    tf = gs["time_field"]
    hg = gs["hepta_geometry"]
    st = gs["spatial_topology"]
    ne = gs["nonlinear_and_energy"]
    cmr = bool(hg.get("common_mode_rejected", False))
    asym = 0.0 if cmr else float(st.get("asymmetry_ratio") or 0.0)
    return {
        "fleet_R": float(tf.get("fleet_R") or 0.0),
        "focal_asym": asym,
        "nl_lock": float(ne.get("max_nonlinear_lock") or 0.0),
    }


class NightWatchAstrariumV23:
    """Unified Zero-Preset 7-Sphere (84-Clock) Causal Pediatric EEG Research Monitor."""

    def to_v4_member_frame(self, window: np.ndarray, seed: int = 0) -> np.ndarray:
        """Export this organ window as a v4 Helic Edition compliant (12, 7, 128, 2) float64 tensor."""
        from guardian_angel_v4_helic import to_v4_member_frame as _to_v4
        return _to_v4(window, modality="neuro", seed=seed)

    def __init__(self, rg_factor: int = 2, mode: str = "unified"):
        self.mode = "unified"
        self.rg_factor = int(rg_factor)
        self.v2 = AstrariumV2()
        self.ch_names = None
        self._base_stats = {}
        self._consec_watch = 0
        self._step_idx = 0

    def reset_causal_state(self):
        self.v2.reset_causal_state()
        self._consec_watch = 0
        self._step_idx = 0

    def lock_baseline(self, calm_windows: list, ch_names: list = None) -> dict:
        if len(calm_windows) < 3:
            raise ValueError("Provide at least 3 calm baseline windows (4–5 recommended) for LOO calibration.")
        self.ch_names = ch_names
        maps = [map_1020_to_hepta(prep_teven_window(w, rg_factor=self.rg_factor), ch_names) for w in calm_windows]
        info = self.v2.set_baselines({k: [m[k] for m in maps] for k in self.v2.sphere_names})

        # Unbiased Leave-One-Out (LOO) calm-EEG calibration
        loo_rows = []
        M = len(maps)
        for i in range(M):
            v2_loo = AstrariumV2()
            others = [maps[j] for j in range(M) if j != i]
            v2_loo.set_baselines({k: [m[k] for m in others] for k in v2_loo.sphere_names})
            loo_rows.append(_extract_eeg_raw(v2_loo.step(maps[i], label=f"nw_loo_{i}")))

        floors = {"fleet_R": 0.35, "focal_asym": 0.30, "nl_lock": 0.12}
        self._base_stats = {}
        for k, fl in floors.items():
            vals = np.array([row[k] for row in loo_rows], dtype=np.float64)
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) + fl
            self._base_stats[k] = (med, mad)

        self.reset_causal_state()
        info["calm_loo_medians"] = {k: round(v[0], 4) for k, v in self._base_stats.items()}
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
        raw = _extract_eeg_raw(r2)
        guardrails = list(gs.get("guardrail_alerts") or [])

        def _z(key):
            med, mad = self._base_stats.get(key, (0.0, 1.0))
            return (raw[key] - med) / (mad * 1.4826 + 1e-6)

        sev = compute_unified_severity(
            {
                "fleet_radius": _z("fleet_R"),
                "focal_asymmetry": _z("focal_asym"),
                "nonlinear_lock": _z("nl_lock"),
            },
            guardrails,
            self._consec_watch,
        )
        self._consec_watch = sev["consec_watch"]

        dip = hg.get("dipole_xyz") or [0.0, 0.0, 0.0]
        return {
            "mode": "nightwatch_v04_unified",
            "label": label,
            "tier": sev["tier"],
            "alert": sev["alert"],
            "unified_z": sev["unified_z"],
            "channels_fired": sev["channels_fired"],
            "channel_z": sev["channel_z"],
            "grand_verdict": r2.get("grand_verdict", ""),
            "most_divergent_lobe": st.get("most_divergent", ""),
            "propagation_mode": hg.get("propagation_mode", ""),
            "common_mode_rejected": bool(hg.get("common_mode_rejected", False)),
            "guardrail_alerts": guardrails,
            "v23_fleet_R": round(raw["fleet_R"], 4),
            "v23_fleet_tau": round(float(tf.get("fleet_tau") or 0.0), 4),
            "v23_dipole_norm": round(float(np.linalg.norm(dip)), 4),
            "v23_asymmetry": round(float(st.get("asymmetry_ratio") or 0.0), 3),
            "v23_max_nl_lock": round(raw["nl_lock"], 4),
            "per_lobe_activity": {k: round(float(st["activity"].get(k) or 0.0), 4) for k in self.v2.sphere_names},
        }


def run_self_test():
    t0 = time.time()
    print("=== NIGHT-WATCH × ASTRARIUM v2.3.0 (v0.4 UNIFIED) — SELF-TEST (RESEARCH PROTOTYPE ONLY) ===")
    rng = np.random.default_rng(330)
    ch19 = [
        "EEG Fp1-REF", "EEG Fp2-REF", "EEG F3-REF", "EEG F4-REF", "EEG C3-REF",
        "EEG C4-REF", "EEG P3-REF", "EEG P4-REF", "EEG O1-REF", "EEG O2-REF",
        "EEG F7-REF", "EEG F8-REF", "EEG T3-REF", "EEG T4-REF", "EEG T5-REF",
        "EEG T6-REF", "EEG Fz-REF", "EEG Cz-REF", "EEG Pz-REF", "ECG EKG-REF",
    ]
    nw = NightWatchAstrariumV23(rg_factor=2)
    calm = [rng.normal(size=(512, 20)) for _ in range(3)]
    nw.lock_baseline(calm, ch_names=ch19)

    r_calm = nw.step(rng.normal(size=(512, 20)), label="calm")
    print(f"  [1/4 Calm]          tier={r_calm['tier']:<10s} uz={r_calm['unified_z']:5.2f} "
          f"CMR={r_calm['common_mode_rejected']} | {r_calm['grand_verdict']}")

    focal = rng.normal(size=(512, 20))
    t = np.linspace(0, 4, 512)
    wave = 3.2 * np.sin(2 * np.pi * 5.0 * t) + 1.6 * np.sin(2 * np.pi * 10.0 * t)
    for idx in (11, 13, 15):  # F8, T4, T6 -> +X
        focal[:, idx] += wave
    r_focal = nw.step(focal, label="focal_right_temporal")
    assert r_focal["most_divergent_lobe"] == "+X" and r_focal["unified_z"] > r_calm["unified_z"]
    print(f"  [2/4 Focal +X]      tier={r_focal['tier']:<10s} uz={r_focal['unified_z']:5.2f} "
          f"leader={r_focal['most_divergent_lobe']} fired={r_focal['channels_fired']} | {r_focal['grand_verdict']}")

    move = rng.normal(size=(512, 20)) + 2.5 * np.sin(2 * np.pi * 1.5 * t)[:, None]
    r_move = nw.step(move, label="global_movement")
    print(f"  [3/4 Global Shake]  tier={r_move['tier']:<10s} CMR={r_move['common_mode_rejected']} "
          f"dip={r_move['v23_dipole_norm']:.3f} | {r_move['grand_verdict']}")

    r_rec = nw.step(rng.normal(size=(512, 20)), label="recovery")
    assert np.isfinite(r_rec["v23_fleet_tau"])
    print(f"  [4/4 Recovery]      tier={r_rec['tier']:<10s} tau={r_rec['v23_fleet_tau']:+.3f} | {r_rec['grand_verdict']}")

    print(f"ALL 4 NIGHT-WATCH × ASTRARIUM v2.3.0 SELF-TESTS PASSED in {time.time() - t0:.2f}s!")


def main():
    ap = argparse.ArgumentParser(description="Night-Watch × Astrarium v2.3.0 (Unified Zero-Preset Pediatric EEG Monitor)")
    ap.add_argument("--self-test", action="store_true", help="Run 4-scenario self-test")
    ap.add_argument("--edf", "--csv", "--npy", dest="input_path", help="Path to EDF/CSV/NPY EEG recording")
    ap.add_argument("--window", type=int, default=512, help="Window length in samples")
    ap.add_argument("--stride", type=int, default=256, help="Stride length in samples")
    ap.add_argument("--rg", type=int, default=2, help="T-even coarse-grain factor")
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

    data, _, ch_names = load_recording(args.input_path)
    starts = list(range(0, max(1, data.shape[0] - args.window + 1), args.stride))
    nw = NightWatchAstrariumV23(rg_factor=args.rg)
    nw.lock_baseline([data[s : s + args.window] for s in starts[:args.baseline_windows]], ch_names=ch_names)

    frames = []
    for idx, s in enumerate(starts):
        out = nw.step(data[s : s + args.window], label=f"nw_{idx}[{s}:{s + args.window}]")
        out["frame_idx"] = idx
        out["is_baseline"] = idx < args.baseline_windows
        frames.append(out)
        print(f"  [{idx:03d}] {out['tier']:<10s} uz={out['unified_z']:5.2f} leader={out['most_divergent_lobe']:>4s} "
              f"fired={out['channels_fired']} | {out['grand_verdict']}")

    if args.html_report:
        write_trajectory_html(frames, args.html_report, title=f"Night-Watch v0.4 Unified — {os.path.basename(args.input_path)}")
        print(f"Saved HTML report: {args.html_report}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(frames, f, indent=2)


if __name__ == "__main__":
    main()
