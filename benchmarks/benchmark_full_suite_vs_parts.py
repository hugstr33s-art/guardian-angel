#!/usr/bin/env python3
"""
Full Guardian-Angel Suite vs. Individual Parts — Integrated Live Verification
=============================================================================
Tests the entire updated Guardian-Angel × Astrarium v2.3.0 (84-Clock) suite
as ONE integrated system against its individual parts:

  1. Whole-Suite Orchestration & Zero-Cross-Talk Audit:
     Runs NICU EEG Hepta-Sphere, Night-Watch v0.4 Unified, Birth-Watch CTG Unified,
     and Heart-Watch v0.2 Unified standalone vs. together in one session, verifying
     bit-exact (0.000000 drift) causal isolation.
  2. Real PhysioNet MIT-BIH Cardiac ECG (106, 119, 201):
     Compares Unified Whole (unified_z) vs. individual parts (fa_drop, fleet_R, -E/S).
  3. Real PhysioNet CTU-UHB Intrapartum Labor CTG (1002 pH=7.00, 1001 pH=7.14, 1004 pH=7.30):
     Compares Unified Whole Birth-Watch v2.3 vs. individual parts (fa_drop, fleet_R,
     |fleet_tau|, dipole_norm) across early-to-late labor trajectories.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "subtools", "nightwatch_pediatric"))
sys.path.insert(0, os.path.join(ROOT, "subtools", "heartwatch_cardiac"))

from guardian_angel_astrarium_v23 import GuardianAngelAstrariumV23, write_trajectory_html
from nightwatch_astrarium_v23 import NightWatchAstrariumV23
from heartwatch_astrarium_v23 import HeartWatchAstrariumV23, _sim_sinus
import watchmaker_v92_core as wm


def auroc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos, neg = y_score[y_true == 1], y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def read_ctgdb_16(dat_path: str) -> np.ndarray:
    """Pure-Python WFDB Format-16 2-channel reader (FHR, UC) for PhysioNet ctu-uhb-ctgdb."""
    raw = np.fromfile(dat_path, dtype="<i2").reshape(-1, 2).astype(np.float64) / 100.0
    # Linearly interpolate brief 0-value FHR sensor dropouts (standard CTG preprocessing)
    for c in range(2):
        col = raw[:, c]
        valid = col > 0.0
        if np.any(valid) and not np.all(valid):
            idx = np.arange(len(col))
            raw[:, c] = np.interp(idx, idx[valid], col[valid])
    return raw


def test_orchestration_and_isolation():
    print("\n[PART 1] WHOLE-SUITE ORCHESTRATION & ZERO-CROSS-TALK AUDIT (4 UPDATED MODULES)", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(2026)

    # Shared test payloads
    ch19 = [
        "EEG Fp1-REF", "EEG Fp2-REF", "EEG F3-REF", "EEG F4-REF", "EEG C3-REF",
        "EEG C4-REF", "EEG P3-REF", "EEG P4-REF", "EEG O1-REF", "EEG O2-REF",
        "EEG F7-REF", "EEG F8-REF", "EEG T3-REF", "EEG T4-REF", "EEG T5-REF",
        "EEG T6-REF", "EEG Fz-REF", "EEG Cz-REF", "EEG Pz-REF", "ECG EKG-REF",
    ]
    eeg_calm = [rng.normal(size=(512, 20)) for _ in range(3)]
    eeg_focal = rng.normal(size=(512, 20))
    tt = np.linspace(0, 4, 512)
    for idx in (11, 13, 15):
        eeg_focal[:, idx] += 3.0 * np.sin(2 * np.pi * 5.0 * tt)

    ctg_base = [rng.normal(size=(1200, 2)) for _ in range(3)]
    ctg_late = rng.normal(size=(1200, 2))
    ctg_late[:, 0] -= np.linspace(0, 2.5, 1200)

    ecg_base = [_sim_sinus(512, rng) for _ in range(3)]
    ecg_arr = _sim_sinus(512, rng, hr_hz=2.5)
    ecg_arr[:, 0] += 1.6 * np.sin(2 * np.pi * 4.5 * tt)

    # A. Run each part standalone
    ga_solo = GuardianAngelAstrariumV23()
    ga_solo.fit_nicu_baseline(eeg_calm[:2], ch_names=ch19, rg_factor=2)
    r_nicu_solo = ga_solo.step_nicu_window(eeg_focal, rg_factor=2, label="solo_nicu")

    ga_ctg_solo = GuardianAngelAstrariumV23()
    ga_ctg_solo.fit_ctg_baseline(ctg_base)
    r_ctg_solo = ga_ctg_solo.step_ctg_window(ctg_late, label="solo_ctg")

    nw_solo = NightWatchAstrariumV23(rg_factor=2)
    nw_solo.lock_baseline(eeg_calm, ch_names=ch19)
    r_nw_solo = nw_solo.step(eeg_focal, label="solo_nw")

    hw_solo = HeartWatchAstrariumV23(rg_factor=2)
    hw_solo.lock_baseline(ecg_base)
    r_hw_solo = hw_solo.step(ecg_arr, label="solo_hw")

    # B. Run all 4 together in ONE unified suite session (shared GuardianAngelAstrariumV23 + subtools)
    ga_all = GuardianAngelAstrariumV23()
    ga_all.fit_nicu_baseline(eeg_calm[:2], ch_names=ch19, rg_factor=2)
    ga_all.fit_ctg_baseline(ctg_base)
    nw_all = NightWatchAstrariumV23(rg_factor=2)
    nw_all.lock_baseline(eeg_calm, ch_names=ch19)
    hw_all = HeartWatchAstrariumV23(rg_factor=2)
    hw_all.lock_baseline(ecg_base)

    r_nicu_all = ga_all.step_nicu_window(eeg_focal, rg_factor=2, label="all_nicu")
    r_ctg_all = ga_all.step_ctg_window(ctg_late, label="all_ctg")
    r_nw_all = nw_all.step(eeg_focal, label="all_nw")
    r_hw_all = hw_all.step(ecg_arr, label="all_hw")

    # Verify bit-exact match (zero cross-talk)
    d_nicu = abs(r_nicu_solo["scores"]["high_sensitivity_composite"] - r_nicu_all["scores"]["high_sensitivity_composite"])
    d_ctg = abs(r_ctg_solo["unified_z"] - r_ctg_all["unified_z"])
    d_nw = abs(r_nw_solo["unified_z"] - r_nw_all["unified_z"])
    d_hw = abs(r_hw_solo["unified_z"] - r_hw_all["unified_z"])
    max_drift = max(d_nicu, d_ctg, d_nw, d_hw)
    assert max_drift < 1e-9, f"Unexpected cross-talk drift: {max_drift}"

    print(f"  NICU Hepta-Sphere : solo={r_nicu_solo['scores']['high_sensitivity_composite']:+.4f} vs whole={r_nicu_all['scores']['high_sensitivity_composite']:+.4f} (drift={d_nicu:.1e})")
    print(f"  Birth-Watch CTG   : solo={r_ctg_solo['unified_z']:.3f} ({r_ctg_solo['tier']}) vs whole={r_ctg_all['unified_z']:.3f} ({r_ctg_all['tier']}) (drift={d_ctg:.1e})")
    print(f"  Night-Watch v0.4  : solo={r_nw_solo['unified_z']:.3f} ({r_nw_solo['tier']}, leader={r_nw_solo['most_divergent_lobe']}) vs whole={r_nw_all['unified_z']:.3f} (drift={d_nw:.1e})")
    print(f"  Heart-Watch v0.2  : solo={r_hw_solo['unified_z']:.3f} ({r_hw_solo['tier']}) vs whole={r_hw_all['unified_z']:.3f} (drift={d_hw:.1e})")
    print(f"  PASS: Zero cross-talk across all 4 updated engines (max_drift={max_drift:.1e}, {time.time()-t0:.1f}s)", flush=True)


def test_real_ctgdb_whole_vs_parts():
    print("\n[PART 2] REAL PHYSIONET CTU-UHB INTRAPARTUM LABOR CTG — BIRTH-WATCH WHOLE VS. PARTS", flush=True)
    ctgdb_dir = "/tmp/ctgdb"
    recs = [("1002", "Acidemic pH=7.00"), ("1001", "Borderline pH=7.14"), ("1004", "Healthy pH=7.30")]
    if not all(os.path.exists(os.path.join(ctgdb_dir, f"{r}.dat")) for r, _ in recs):
        print("  (Skipping CTU-UHB real-data section: /tmp/ctgdb not found)")
        return

    t0 = time.time()
    ga = GuardianAngelAstrariumV23()
    for rec, desc in recs:
        sig = read_ctgdb_16(os.path.join(ctgdb_dir, f"{rec}.dat"))
        # 5-min windows (1200 rows @ 4 Hz), 5-min stride (1200 rows), first 3 windows = 15-min early labor baseline
        frames = ga.stream_ctg_recording(sig, window=1200, stride=1200, n_baseline_windows=3)
        live = [f for f in frames if not f["is_baseline"]]
        late = live[-4:]  # final 20 minutes before delivery
        mean_uz = float(np.mean([f["unified_z"] for f in late]))
        max_uz = float(np.max([f["unified_z"] for f in late]))
        mean_fa = float(np.mean([f["v23_fa_drop"] for f in late]))
        mean_R = float(np.mean([f["v23_fleet_R"] for f in late]))
        mean_tau = float(np.mean([abs(f["v23_fleet_tau"]) for f in late]))
        mean_dip = float(np.mean([f["v23_dipole_norm"] for f in late]))
        tiers = [f["tier"] for f in late]
        print(
            f"  Record {rec} ({desc:<18s}) | Late-Labor Whole unified_z: mean={mean_uz:.2f} max={max_uz:.2f} tiers={tiers}\n"
            f"      Parts -> fa_drop={mean_fa:.3f} | fleet_R={mean_R:.3f} | |tau|={mean_tau:.3f} | dipole={mean_dip:.3f}",
            flush=True,
        )
        if rec == "1002":
            html_out = "/tmp/birthwatch_1002_real_ctgdb.html"
            write_trajectory_html(frames, html_out, title="Birth-Watch v2.3 Unified — Real PhysioNet CTU-UHB 1002 (pH=7.00)")
            print(f"      Saved real-labor HTML trajectory: {html_out} ({os.path.getsize(html_out)} bytes)", flush=True)
    print(f"  Completed CTU-UHB real-labor audit in {time.time()-t0:.1f}s", flush=True)


def test_real_mitbih_whole_vs_parts():
    print("\n[PART 3] REAL PHYSIONET MIT-BIH CARDIAC ECG — HEART-WATCH WHOLE VS. PARTS", flush=True)
    if not os.path.exists("/tmp/mitdb/106.dat"):
        print("  (Skipping MIT-BIH section: /tmp/mitdb not found)")
        return
    sys.path.insert(0, "/tmp")
    import bench_heartwatch_v02_mitbih as B

    t0 = time.time()
    recs = ["106", "119", "201"]
    rows = []
    for rec in recs:
        sig = B.read_mitbih_212(rec)
        anns = B.read_mitbih_atr(rec)
        sig60 = wm.rg_coarse_grain_teven(sig, 6)
        win60, stride60 = 600, 2400
        ann_t = np.array([a[0] for a in anns], dtype=np.int64)
        ann_c = np.array([a[1] for a in anns], dtype=np.int32)
        windows, labels = [], []
        for s60 in range(0, len(sig60) - win60 + 1, stride60):
            s360, e360 = s60 * 6, (s60 + win60) * 6
            codes = ann_c[(ann_t >= s360) & (ann_t < e360)]
            n_norm = int(np.sum(codes == B.NORMAL_BEAT_CODE))
            n_arr = int(np.sum(np.isin(codes, list(B.ARR_BEAT_CODES))))
            if n_norm + n_arr == 0:
                continue
            windows.append(sig60[s60 : s60 + win60])
            labels.append(1 if n_arr >= 1 else 0)
        sinus_idx = [i for i, y in enumerate(labels) if y == 0]
        last_base = max(sinus_idx[:5])
        hw = HeartWatchAstrariumV23(rg_factor=2)
        hw.lock_baseline([windows[i] for i in sinus_idx[:5]])
        ey, uz, fa, R, esd = [], [], [], [], []
        for i in range(last_base + 1, len(windows)):
            out = hw.step(windows[i], label=f"{rec}_{i}")
            ey.append(labels[i])
            uz.append(out["unified_z"])
            fa.append(out["v23_fa_drop"])
            R.append(out["v23_fleet_R"])
            esd.append(-out["v23_max_E_S"])
        r_tuple = (rec, auroc(ey, uz), auroc(ey, fa), auroc(ey, R), auroc(ey, esd))
        rows.append(r_tuple)
        print(f"  Record {rec} | Whole unified_z={r_tuple[1]:.3f} | Parts: fa_drop={r_tuple[2]:.3f}, fleet_R={r_tuple[3]:.3f}, -E/S={r_tuple[4]:.3f}", flush=True)

    print(
        f"  3-Record Mean (106/119/201) | Whole unified_z={np.mean([r[1] for r in rows]):.4f} (min={np.min([r[1] for r in rows]):.3f}) | "
        f"fa_drop={np.mean([r[2] for r in rows]):.4f} | fleet_R={np.mean([r[3] for r in rows]):.4f} (min={np.min([r[3] for r in rows]):.3f}) | "
        f"-E/S={np.mean([r[4] for r in rows]):.4f} (min={np.min([r[4] for r in rows]):.3f}) ({time.time()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    t_start = time.time()
    print("=== FULL GUARDIAN-ANGEL × ASTRARIUM v2.3.0 INTEGRATED SUITE VS. PARTS BENCHMARK ===")
    test_orchestration_and_isolation()
    test_real_ctgdb_whole_vs_parts()
    test_real_mitbih_whole_vs_parts()
    print(f"\n=== INTEGRATED SUITE BENCHMARK COMPLETE in {time.time() - t_start:.1f}s ===")
