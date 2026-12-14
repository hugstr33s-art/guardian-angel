#!/usr/bin/env python3
"""
================================================================================
WATCHMAKER NIGHT-WATCH v0.3 (OPEN-SOURCE RESEARCH MONITOR FOR PEDIATRIC EEG)
Zero-Training, Zero-GPU, Offline Whole-Clock Pre-Ictal Horizon Monitor
Built on Watchmaker v9.2 ("God's Clock Edition" — Christopher Daniel Kelley, Soren, & Kestrel)

WHAT'S NEW IN v0.3 (Powered by watchmaker_v92_core.py):
  - Face 8 Algebraic Reference Manifold (prepare_baseline_v86): O(1) baseline
    scaling independent of M, bit-exact abelian monoid caching for both RG1
    (64 Hz) and RG2 (32 Hz), drastically cutting per-window CPU latency!
  - Reflection-Padded FFTs (Pillars 4, 6, 7) + T-Equivariant Linear-Bridge
    Detrending (Pillar 9): eliminates boundary Gibbs ringing on drifting
    real-world EEG windows (X[0] != X[-1]).
  - Timeline Compass & Pillar 11 (TL, Chrp11) + Unified Core Compass
    (whole_clock_regime_summary_v92): surfaces approaching tipping/reddening
    vs. post-event recovery/ringdown vs. broadband gain drift alongside the
    verified Pass 330 causal rolling quiet-baseline + 2-face whole-clock quorum.

IMPORTANT RESEARCH DISCLAIMER:
  Watchmaker Night-Watch is an open-source scientific research prototype for
  academic evaluation and algorithm benchmarking ONLY. It is NOT an FDA-cleared
  or CE-marked medical device and must NEVER be used to replace clinical
  monitoring, physician advice, or emergency medical care.

WHOLE-CLOCK-ONLY RULE:
  Watchmaker operates strictly as one integrated whole clock. Never extract or
  evaluate individual gears as standalone pass/fail detectors.

Usage:
  python3 research/nightwatch_pediatric/watchmaker_nightwatch_v03.py --self-test
  python3 research/nightwatch_pediatric/watchmaker_nightwatch_v03.py --edf recording.edf --mode balanced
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
    "high-sens": {"threshold": 0.50, "persistence": 3, "quorum_min": 2, "quorum_z": 0.50},
    "balanced":  {"threshold": 1.15, "persistence": 2, "quorum_min": 2, "quorum_z": 0.50},
    "low-alarm": {"threshold": 0.90, "persistence": 3, "quorum_min": 2, "quorum_z": 0.50},
    "ultra-low": {"threshold": 1.10, "persistence": 3, "quorum_min": 2, "quorum_z": 0.50},
}


def read_local_edf(path: str, n_ch: int = 6, target_hz: int = 64):
    """Pure-Python standard EDF reader (zero external EDF dependencies)."""
    with open(path, "rb") as f:
        hdr = f.read(256)
        hdr_bytes = int(hdr[184:192].decode("ascii").strip())
        n_records = int(hdr[236:244].decode("ascii").strip())
        rec_dur = float(hdr[244:252].decode("ascii").strip())
        ns = int(hdr[252:256].decode("ascii").strip())
        sh = f.read(hdr_bytes - 256)

        def _field(offset, width):
            return [sh[offset + i * width : offset + (i + 1) * width].decode("ascii", "ignore").strip() for i in range(ns)]

        labels = _field(0, 16)
        phys_min = [float(x) for x in _field(104 * ns, 8)]
        phys_max = [float(x) for x in _field(112 * ns, 8)]
        dig_min = [float(x) for x in _field(120 * ns, 8)]
        dig_max = [float(x) for x in _field(128 * ns, 8)]
        n_samp = [int(x) for x in _field(216 * ns, 8)]
        raw = np.frombuffer(f.read(), dtype="<i2")

    ch_offsets = np.cumsum([0] + n_samp)
    rec_tot = sum(n_samp)
    use_ch = min(n_ch, ns)
    sps = n_samp[0]
    fs_raw = sps / rec_dur
    out = np.zeros((n_records * sps, use_ch), dtype=np.float64)
    for r_i in range(n_records):
        base = r_i * rec_tot
        for c in range(use_ch):
            seg = raw[base + ch_offsets[c] : base + ch_offsets[c + 1]].astype(np.float64)
            scale = (phys_max[c] - phys_min[c]) / (dig_max[c] - dig_min[c] + 1e-12)
            out[r_i * sps : (r_i + 1) * sps, c] = (seg - dig_min[c]) * scale + phys_min[c]

    dec = max(1, int(round(fs_raw / float(target_hz))))
    if dec > 1:
        out = wm.rg_coarse_grain_teven(out, factor=dec)
    return out, fs_raw / dec, labels[:use_ch]


class WatchmakerNightWatchV03:
    """
    Stateful offline whole-clock pre-ictal horizon monitor (v0.3 — Watchmaker v9.2).
    - Calibrates on M=5 calm 10s windows (50s total) via Face 8 Algebraic Reference
      Manifold (prepare_baseline_v86) + Leave-One-Out calibration (zero bias).
    - Uses Causal Rolling Quiet-Baseline (roll_win=8) + Whole-Clock Multi-Face Quorum
      (>= 2 of 3 orthogonal physical faces: -fa_oct1, +pac_innov, +rg2_coh_arcsinh)
      paired with v9.2 Timeline Compass + Pillar 12 SpNR12 (TL, Chrp11) and Unified Core Compass.
    """

    def __init__(
        self,
        alert_threshold: float = 1.15,
        persistence: int = 2,
        quorum_min: int = 2,
        quorum_z: float = 0.50,
        roll_win: int = 8,
        quiet_gate_z: float = 1.50,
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

    def lock_baseline(self, calm_windows):
        if len(calm_windows) < 3:
            raise ValueError("Provide at least 3 calm 10-second windows (5 recommended).")
        b1 = [np.asarray(w, dtype=np.float64) for w in calm_windows]
        b2 = [wm.rg_coarse_grain_teven(w, 2) for w in b1]
        self.pb1 = wm.prepare_baseline_v86(b1, idxs=wm.SN_INV_96)
        self.pb2 = wm.prepare_baseline_v86(b2, idxs=wm.SN_INV_96)
        self.quiet_buf = []
        M = len(b1)
        for i in range(M):
            pb1_loo = wm.prepare_baseline_v86([b1[j] for j in range(M) if j != i], idxs=wm.SN_INV_96)
            pb2_loo = wm.prepare_baseline_v86([b2[j] for j in range(M) if j != i], idxs=wm.SN_INV_96)
            f, _ = self._eval_raw_faces(b1[i], pb1_loo, pb2_loo)
            self.quiet_buf.append(np.array([-f["fa_oct1"], f["pac_innov"], f["rg2_coh_arcsinh"]], dtype=np.float64))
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
            "fa_oct1": float(r1["face6_flow_align_octaves"][0]["fa_oct1"]),
            "pac_innov": float(r1["face6_pac"][0]["pac_innov"]),
            "rg2_coh_arcsinh": float(r2["face6_coh_arcsinh"][0]),
            "efa_mean": float(r1["face6_energy_flow_align"][0]["efa_mean"]),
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
        vec = np.array([-faces["fa_oct1"], faces["pac_innov"], faces["rg2_coh_arcsinh"]], dtype=np.float64)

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
    print("=== WATCHMAKER NIGHT-WATCH v0.3 (v9.2 GOD'S CLOCK + FACE 8 O(1) CACHE) — LIVE SELF-TEST ===")
    T, N = 640, 6
    t = np.arange(T, dtype=np.float64) / 64.0

    def _mk_calm(seed):
        g = np.random.default_rng(seed)
        x = g.standard_normal((T, N)) * 0.45
        for i in range(6, T):
            x[i] += 0.55 * x[i - 1]
            for c in range(1, N):
                x[i, c] += 0.45 * x[i - 5, c - 1]
        return x

    def _mk_preictal(seed):
        g = np.random.default_rng(seed)
        x = g.standard_normal((T, N)) * 0.35
        theta = np.sin(2 * np.pi * 4.5 * t + g.uniform(0, 6.28))
        saw = (t * 3.0) % 1.0 - 0.5
        for i in range(6, T):
            x[i] += 0.50 * x[i - 1]
            for c in range(N - 1):
                x[i, c] += 0.50 * x[i - 5, c + 1]
        for c in range(N):
            burst = np.maximum(0.0, theta) ** 2 * g.standard_normal(T) * 1.6
            x[:, c] += 0.9 * theta + burst + 0.8 * saw
        return x

    nw = WatchmakerNightWatchV03(alert_threshold=0.80, persistence=2, quorum_min=2, quorum_z=0.50)
    t_cal = time.time()
    nw.lock_baseline([_mk_calm(i) for i in range(5)])
    cal_ms = 1000.0 * (time.time() - t_cal)

    r_calm = nw.step(_mk_calm(99), timestamp_s=60.0)
    pop = _mk_calm(100)
    pop[300:303, 0] += 50.0
    r_pop = nw.step(pop, timestamp_s=70.0)
    r_pre1 = nw.step(_mk_preictal(201), timestamp_s=80.0)
    r_pre2 = nw.step(_mk_preictal(202), timestamp_s=90.0)

    print(f"  Face 8 Baseline Calibration (M=5 + LOO): {cal_ms:.1f} ms")
    for label, r in [("Calm", r_calm), ("50-sig Pop", r_pop), ("Pre-Ictal #1", r_pre1), ("Pre-Ictal #2", r_pre2)]:
        print(
            f"  {label:12s} | wc_idx={r['wc_index']:.3f} | quorum={r['quorum']}/3 "
            f"| alert={str(r['alert']):5s} | TL={r['faces']['timeline_arrow']:+.3f} "
            f"| Chrp={r['faces']['spec_chirp']:+.3f} | lat={r['latency_ms']} ms"
        )

    assert not r_calm["alert"]
    assert not r_pop["alert"]
    assert r_pre2["alert"]
    print("NIGHT-WATCH v0.3 SELF-TEST PASSED! (Watchmaker v9.2 + Face 8 O(1) cache + Timeline Compass)")


def main():
    ap = argparse.ArgumentParser(description="Watchmaker Night-Watch v0.3 — Zero-Training Pediatric EEG Research Monitor (v9.2)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in latency, quorum, and glitch-suppression test")
    ap.add_argument("--edf", type=str, help="Path to local multi-channel EDF file")
    ap.add_argument("--mode", choices=list(PRESETS.keys()), default="balanced", help="Operating preset (default: balanced)")
    ap.add_argument("--baseline-sec", type=int, default=50, help="Initial calm baseline seconds (default: 50s = M=5)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.edf:
        ap.print_help()
        return

    cfg = PRESETS[args.mode]
    X, fs, labels = read_local_edf(args.edf, n_ch=6, target_hz=64)
    win = int(round(10.0 * fs))
    n_base = max(3, args.baseline_sec // 10)
    print(f"Loaded {args.edf}: shape={X.shape}, fs={fs:.1f} Hz, channels={labels}, preset={args.mode} ({cfg})")
    nw = WatchmakerNightWatchV03(
        alert_threshold=cfg["threshold"],
        persistence=cfg["persistence"],
        quorum_min=cfg["quorum_min"],
        quorum_z=cfg["quorum_z"],
    )
    nw.lock_baseline([X[i * win : (i + 1) * win] for i in range(n_base)])
    alerts = 0
    for i in range(n_base, len(X) // win):
        r = nw.step(X[i * win : (i + 1) * win], timestamp_s=i * 10.0)
        if r["alert"]:
            alerts += 1
            print(
                f"  [RESEARCH ALERT] t={r['timestamp_s']}s | wc_idx={r['wc_index']:.3f} "
                f"| quorum={r['quorum']}/3 | compass={r['regime_summary_v90']}"
            )
    print(f"Done. Windows scanned: {len(X)//win - n_base}, persistent alerts: {alerts}")


if __name__ == "__main__":
    main()
