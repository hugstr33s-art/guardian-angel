#!/usr/bin/env python3
"""
================================================================================
WATCHMAKER HEART-WATCH v0.1 (OPEN-SOURCE RESEARCH MONITOR FOR CONTINUOUS ECG)
Zero-Training, Zero-GPU, Offline Whole-Clock Cardiac Arrhythmia Research Monitor
Built on Watchmaker v9.2 ("God's Clock Edition" — Christopher Daniel Kelley, Soren, & Kestrel)

VERIFIED BENCHMARK FOUNDATION (Passes 333–334 on PhysioNet MIT-BIH Arrhythmia):
  - Pass 333 (8 qualifying patients, 60 Hz + RG2 30 Hz, 50s sinus baseline):
      flow_align drop = 0.906 (8/8), fa_oct0 drop = 0.847 (8/8),
      rg2_coh_arcsinh rise = 0.809 (8/8, +0.118 above spectral clones).
  - Pass 334 on watchmaker_v92_core.py (14 continuous MIT-BIH recordings, ~6.8 hours):
      Mean AUROC = 0.833 (Blind 114: 0.985 / 100% Sens; Blind 205: 0.842 / 100% Sens;
      Discovery 201: 0.964 / 100% Spec; 119: 0.949 / 100% Spec; 106: 0.939 / 97.9% Sens).
  - Powered by Face 8 Algebraic Reference Manifold (prepare_baseline_v86) for O(1)
    streaming independent of baseline size M, paired with Timeline Compass (TL, Chrp11)
    and Unified Core Compass (whole_clock_regime_summary_v92).

IMPORTANT RESEARCH DISCLAIMER:
  Watchmaker Heart-Watch v0.1 is an open-source scientific research prototype for
  academic evaluation and algorithm benchmarking ONLY. It is NOT an FDA-cleared
  or CE-marked medical device and must NEVER be used to diagnose, treat, prevent,
  or replace clinical cardiac telemetry, physician advice, or emergency care.

WHOLE-CLOCK-ONLY RULE:
  Watchmaker operates strictly as one integrated whole clock (watchmaker_v92_core.py).
  Never extract or evaluate individual gears as standalone pass/fail detectors.

Usage:
  python3 research/heartwatch_cardiac/watchmaker_heartwatch_v01.py --self-test
  python3 research/heartwatch_cardiac/watchmaker_heartwatch_v01.py --csv ecg_2lead.csv --fs 360 --mode balanced
================================================================================
"""
import argparse
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for candidate in (
    os.path.abspath(os.path.join(HERE, "..", "..")),
    HERE,
    ".",
    "downloads",
):
    if os.path.exists(os.path.join(candidate, "watchmaker_v92_core.py")):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
        break


import os as _ga_os, sys as _ga_sys
_ga_repo_root = _ga_os.path.abspath(_ga_os.path.join(_ga_os.path.dirname(_ga_os.path.abspath(__file__)), '..', '..'))
_ga_bin_dir = _ga_os.path.join(_ga_repo_root, 'binaries', 'windows-py312' if _ga_sys.platform.startswith('win') else 'linux-py311')
if _ga_os.path.isdir(_ga_bin_dir) and _ga_bin_dir not in _ga_sys.path:
    _ga_sys.path.insert(0, _ga_bin_dir)

import watchmaker_v92_core as wm

PRESETS = {
    "high-sens": {"threshold": 0.65, "persistence": 1, "quorum_min": 2, "quorum_z": 0.45},
    "balanced":  {"threshold": 0.90, "persistence": 2, "quorum_min": 2, "quorum_z": 0.50},
    "low-alarm": {"threshold": 1.15, "persistence": 2, "quorum_min": 2, "quorum_z": 0.60},
}


class WatchmakerHeartWatchV01:
    """
    Stateful offline whole-clock cardiac arrhythmia research monitor (v0.1 — Watchmaker v9.2).
    - Calibrates on M=5 clean normal-sinus 10-second windows (50s total) at 60 Hz (+ RG2 30 Hz)
      via Face 8 Algebraic Reference Manifold (prepare_baseline_v86) + LOO baseline scaling.
    - Uses 3-Face Whole-Clock Consensus (-flow_align, -fa_oct0, +rg2_coh_arcsinh) with
      causal rolling quiet-baseline + 2-face whole-clock quorum + v9.2 Timeline Compass.
    """

    def __init__(
        self,
        alert_threshold: float = 0.90,
        persistence: int = 2,
        quorum_min: int = 2,
        quorum_z: float = 0.50,
        roll_win: int = 8,
        quiet_gate_z: float = 1.40,
    ):
        self.alert_threshold = float(alert_threshold)
        self.persistence = max(1, int(persistence))
        self.quorum_min = max(1, int(quorum_min))
        self.quorum_z = float(quorum_z)
        self.roll_win = max(5, int(roll_win))
        self.quiet_gate_z = float(quiet_gate_z)
        self.pb1 = None
        self.pb2 = None
        self.quiet_buf = []
        self.consec_above = 0

    def lock_baseline(self, sinus_windows):
        if len(sinus_windows) < 3:
            raise ValueError("Provide at least 3 clean normal-sinus 10-second windows (5 recommended).")
        b1 = [np.asarray(w, dtype=np.float64) for w in sinus_windows]
        b2 = [wm.rg_coarse_grain_teven(w, 2) for w in b1]
        self.pb1 = wm.prepare_baseline_v86(b1, idxs=wm.SN_INV_96)
        self.pb2 = wm.prepare_baseline_v86(b2, idxs=wm.SN_INV_96)
        self.quiet_buf = []
        M = len(b1)
        for i in range(M):
            pb1_loo = wm.prepare_baseline_v86([b1[j] for j in range(M) if j != i], idxs=wm.SN_INV_96)
            pb2_loo = wm.prepare_baseline_v86([b2[j] for j in range(M) if j != i], idxs=wm.SN_INV_96)
            f, _ = self._eval_raw_faces(b1[i], pb1_loo, pb2_loo)
            self.quiet_buf.append(np.array([-f["flow_align"], -f["fa_oct0"], f["rg2_coh_arcsinh"]], dtype=np.float64))
        self.consec_above = 0

    def _eval_raw_faces(self, window: np.ndarray, pb1=None, pb2=None):
        w1 = np.asarray(window, dtype=np.float64)
        w2 = wm.rg_coarse_grain_teven(w1, 2)
        D_q1 = wm.eval_sym116_v605(w1)[None, :]
        D_q2 = wm.eval_sym116_v605(w2)[None, :]
        p1 = self.pb1 if pb1 is None else pb1
        p2 = self.pb2 if pb2 is None else pb2
        r1 = wm.whole_clock_state_distance(
            p1["D_base"], D_q1, idxs=wm.SN_INV_96, prepared_baseline=p1, query_recordings=[w1],
        )
        r2 = wm.whole_clock_state_distance(
            p2["D_base"], D_q2, idxs=wm.SN_INV_96, prepared_baseline=p2, query_recordings=[w2],
        )
        faces = {
            "flow_align": float(r1["face6_flow_align"][0]),
            "fa_oct0": float(r1["face6_flow_align_octaves"][0]["fa_oct0"]),
            "rg2_coh_arcsinh": float(r2["face6_coh_arcsinh"][0]),
            "coh_concentration": float(r1["face6_coh_concentration"][0]),
            "timeline_arrow": float(r1["face7_timeline"][0]["timeline_arrow"]),
            "spec_chirp": float(r1["face7_chirp"][0]["spec_chirp"]),
            "rec_lyap": float(r1["face7_rec_lyap"][0]["rec_lyap"]),
        }
        return faces, wm.whole_clock_regime_summary_v92(r1)

    def step(self, window: np.ndarray, timestamp_s: float = 0.0) -> dict:
        if self.pb1 is None:
            raise RuntimeError("Call lock_baseline() before step().")
        t0 = time.time()
        faces, compass = self._eval_raw_faces(window)
        vec = np.array([-faces["flow_align"], -faces["fa_oct0"], faces["rg2_coh_arcsinh"]], dtype=np.float64)

        ref = np.column_stack(self.quiet_buf[-self.roll_win:])
        med = np.median(ref, axis=1)
        mad = np.median(np.abs(ref - med[:, None]), axis=1) * 1.4826
        sd = np.std(ref, axis=1)
        sc = np.maximum.reduce([mad, 0.5 * sd, np.full(3, 0.08)])
        z = np.arcsinh((vec - med) / sc)
        pos = np.maximum(0.0, z)
        wc_index = float(np.sqrt(np.mean(pos ** 2)))
        quorum = int(np.sum(pos >= self.quorum_z))

        baseline_updated = False
        if wc_index < self.quiet_gate_z and quorum < 2:
            self.quiet_buf.append(vec.copy())
            baseline_updated = True

        if wc_index >= self.alert_threshold and quorum >= self.quorum_min:
            self.consec_above += 1
        else:
            self.consec_above = 0

        alert = bool(self.consec_above >= self.persistence)
        return {
            "timestamp_s": round(float(timestamp_s), 1),
            "wc_index": round(wc_index, 4),
            "quorum": quorum,
            "alert": alert,
            "consec_above": self.consec_above,
            "baseline_updated": baseline_updated,
            "latency_ms": round(1000.0 * (time.time() - t0), 1),
            "regime_summary_v90": compass,
            "faces": {k: round(v, 4) for k, v in faces.items()},
        }


def run_self_test():
    print("=== WATCHMAKER HEART-WATCH v0.1 (v9.2 GOD'S CLOCK + FACE 8 O(1) CACHE) — LIVE SELF-TEST ===")
    fs, T = 60.0, 600
    t = np.arange(T, dtype=np.float64) / fs

    def _mk_sinus(seed):
        g = np.random.default_rng(seed)
        hr = 1.15 + g.uniform(-0.04, 0.04)
        ph = 2.0 * np.pi * hr * t + g.uniform(0, 6.28)
        # Asymmetric P-QRS-T morphology with consistent Lead I -> Lead II phase lag
        l1 = np.exp(-((np.sin(ph / 2.0)) ** 2) / 0.015) - 0.35 * np.exp(-((np.sin((ph - 0.35) / 2.0)) ** 2) / 0.06)
        l2 = np.exp(-((np.sin((ph - 0.14) / 2.0)) ** 2) / 0.015) - 0.30 * np.exp(-((np.sin((ph - 0.50) / 2.0)) ** 2) / 0.06)
        x = np.column_stack([l1, l2]) + g.standard_normal((T, 2)) * 0.04
        return x

    def _mk_arrhythmia(seed):
        g = np.random.default_rng(seed)
        x = _mk_sinus(seed)
        # Reversed inter-lead ectopic conduction + broad asymmetric PVC/VT runs
        ph_ect = 2.0 * np.pi * 2.1 * t + g.uniform(0, 6.28)
        ect2 = 1.6 * np.sin(ph_ect) + 0.7 * np.sin(2.0 * ph_ect + 0.8)
        ect1 = np.roll(ect2, 3) * 0.9
        mask = (np.sin(2.0 * np.pi * 0.35 * t) > -0.2).astype(np.float64)
        x[:, 0] += mask * ect1
        x[:, 1] += mask * ect2
        return x

    hw = WatchmakerHeartWatchV01(alert_threshold=0.90, persistence=2, quorum_min=2, quorum_z=0.50)
    t_cal = time.time()
    hw.lock_baseline([_mk_sinus(i) for i in range(5)])
    cal_ms = 1000.0 * (time.time() - t_cal)

    r_sin = hw.step(_mk_sinus(99), timestamp_s=60.0)
    pop = _mk_sinus(100)
    pop[250:253, 0] += 50.0
    r_pop = hw.step(pop, timestamp_s=70.0)
    r_arr1 = hw.step(_mk_arrhythmia(201), timestamp_s=80.0)
    r_arr2 = hw.step(_mk_arrhythmia(202), timestamp_s=90.0)

    print(f"  Face 8 Baseline Calibration (M=5 + LOO): {cal_ms:.1f} ms")
    for label, r in [("Normal Sinus", r_sin), ("50-sig Pop", r_pop), ("Arrhythmia #1", r_arr1), ("Arrhythmia #2", r_arr2)]:
        print(
            f"  {label:14s} | wc_idx={r['wc_index']:.3f} | quorum={r['quorum']}/3 "
            f"| alert={str(r['alert']):5s} | FA={r['faces']['flow_align']:+.3f} "
            f"| TL={r['faces']['timeline_arrow']:+.3f} | lat={r['latency_ms']} ms"
        )

    assert not r_sin["alert"]
    assert not r_pop["alert"]
    assert r_arr2["alert"]
    print("HEART-WATCH v0.1 SELF-TEST PASSED! (Watchmaker v9.2 + Face 8 O(1) cache + 3-Face Consensus)")


def main():
    ap = argparse.ArgumentParser(description="Watchmaker Heart-Watch v0.1 — Zero-Training Continuous ECG Research Monitor (v9.2)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in latency, quorum, and glitch-suppression test")
    ap.add_argument("--csv", type=str, help="Path to 2-lead (or multi-lead) ECG CSV file (rows=samples, cols=leads)")
    ap.add_argument("--npy", type=str, help="Path to 2-lead (or multi-lead) ECG .npy file")
    ap.add_argument("--fs", type=float, default=360.0, help="Input sampling rate in Hz (default: 360 Hz; T-even decimated to 60 Hz)")
    ap.add_argument("--skip-header", type=int, default=1, help="Header rows to skip in CSV (default: 1)")
    ap.add_argument("--mode", choices=list(PRESETS.keys()), default="balanced", help="Operating preset (default: balanced)")
    ap.add_argument("--baseline-sec", type=int, default=50, help="Initial normal-sinus baseline seconds (default: 50s = M=5)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.csv and not args.npy:
        ap.print_help()
        return

    X = np.load(args.npy).astype(np.float64) if args.npy else np.loadtxt(args.csv, delimiter=",", skiprows=args.skip_header)
    if X.ndim == 1:
        X = X[:, None]
    dec = max(1, int(round(args.fs / 60.0)))
    if dec > 1:
        X = wm.rg_coarse_grain_teven(X, factor=dec)
    fs_eff = args.fs / dec
    win = int(round(10.0 * fs_eff))
    n_base = max(3, args.baseline_sec // 10)
    cfg = PRESETS[args.mode]
    print(f"Loaded ECG: shape={X.shape}, fs_eff={fs_eff:.1f} Hz, preset={args.mode} ({cfg})")
    hw = WatchmakerHeartWatchV01(
        alert_threshold=cfg["threshold"],
        persistence=cfg["persistence"],
        quorum_min=cfg["quorum_min"],
        quorum_z=cfg["quorum_z"],
    )
    hw.lock_baseline([X[i * win : (i + 1) * win] for i in range(n_base)])
    alerts = 0
    for i in range(n_base, len(X) // win):
        r = hw.step(X[i * win : (i + 1) * win], timestamp_s=i * 10.0)
        if r["alert"]:
            alerts += 1
            print(
                f"  [RESEARCH ALERT] t={r['timestamp_s']}s | wc_idx={r['wc_index']:.3f} "
                f"| quorum={r['quorum']}/3 | compass={r['regime_summary_v90']}"
            )
    print(f"Done. Windows scanned: {len(X)//win - n_base}, persistent alerts: {alerts}")


if __name__ == "__main__":
    main()
