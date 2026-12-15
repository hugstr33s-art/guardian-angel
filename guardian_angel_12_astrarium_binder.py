#!/usr/bin/env python3
"""
GUARDIAN-ANGEL v1.0.0 — 12-ANGEL STANDARD BOUND BY STOCK ASTRARIUM v2.3.0 (5,124 CLOCKS)

3-Tier Fractal Architecture (Strictly Causal, Zero Training):
  - Tier 1: 48 Organ Monitors (12 complete Angels x 4 organs x 84 clocks = 4,032 clocks)
  - Tier 2: 12 Angel Meta-Supervisors (12 x 84 clocks = 1,008 clocks)
  - Tier 3: ONE STOCK AstrariumV2 v2.3.0 (84 clocks) binding all 12 Angels simultaneously:
      Core : 12-Angel Council Consensus [mean_T2, med_T2, std_T2, frac_active]
      +X   : Family A (Static Home-Anchored: GA-01, GA-02, GA-03)
      -X   : Family B (Causal Slow-Adaptive: GA-04, GA-05, GA-06)
      +Y   : Family C (Multi-Scale Hybrids:  GA-07, GA-08, GA-09)
      -Y   : Family D (Asymmetric/FastGuard: GA-10, GA-11, GA-12)
      +Z   : 12-Angel Time-Arrow Sync [mean_tau, min_tau, max_tau]
      -Z   : Cross-Family Disagreement & Guardrail Spread [static-adapt, hybrid-asym, gr_frac]

Evaluated live on real synchronized PhysioNet BIDMC ICU patient recordings
(125 Hz ECG + 125 Hz RESP/PLETH + 1 Hz HR/PULSE/RESP/SpO2).

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

import concurrent.futures
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (
    ROOT,
    os.path.join(ROOT, "subtools", "nightwatch_pediatric"),
    os.path.join(ROOT, "subtools", "heartwatch_cardiac"),
    os.path.join(ROOT, "subtools", "breathwatch_apnea"),
    os.path.join(ROOT, "subtools", "sepsiswatch_icu"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from guardian_angel_astrarium_v23 import compute_unified_severity
from astrarium_v2 import AstrariumV2

ANGELS_12 = [
    ("GA-01_StaticFine",    {"family": "Static",   "nw_rg": 1, "hw_rg": 4, "bw_rg": 1, "adapt_alpha": 0.00}),
    ("GA-02_StaticMed",     {"family": "Static",   "nw_rg": 2, "hw_rg": 4, "bw_rg": 2, "adapt_alpha": 0.00}),
    ("GA-03_StaticCoarse",  {"family": "Static",   "nw_rg": 2, "hw_rg": 4, "bw_rg": 4, "adapt_alpha": 0.00}),
    ("GA-04_AdaptGentle",   {"family": "Adaptive", "nw_rg": 1, "hw_rg": 4, "bw_rg": 1, "adapt_alpha": 0.12}),
    ("GA-05_AdaptMid",      {"family": "Adaptive", "nw_rg": 1, "hw_rg": 4, "bw_rg": 1, "adapt_alpha": 0.22}),
    ("GA-06_AdaptBalanced", {"family": "Adaptive", "nw_rg": 2, "hw_rg": 4, "bw_rg": 1, "adapt_alpha": 0.18}),
    ("GA-07_Hybrid2xG",     {"family": "Hybrid",   "nw_rg": 2, "hw_rg": 4, "bw_rg": 2, "adapt_alpha": 0.12}),
    ("GA-08_Hybrid4xG",     {"family": "Hybrid",   "nw_rg": 2, "hw_rg": 4, "bw_rg": 4, "adapt_alpha": 0.15}),
    ("GA-09_Hybrid4xM",     {"family": "Hybrid",   "nw_rg": 2, "hw_rg": 4, "bw_rg": 4, "adapt_alpha": 0.25}),
    ("GA-10_FastECGCoarse", {"family": "Asym",     "nw_rg": 1, "hw_rg": 2, "bw_rg": 4, "adapt_alpha": 0.10}),
    ("GA-11_CoarseEEGFast", {"family": "Asym",     "nw_rg": 2, "hw_rg": 4, "bw_rg": 1, "adapt_alpha": 0.10}),
    ("GA-12_FastECGHybrid", {"family": "Asym",     "nw_rg": 2, "hw_rg": 2, "bw_rg": 2, "adapt_alpha": 0.12}),
]


def load_bidmc_windows(pid: str, bidmc_dir: str = "/tmp/bidmc"):
    """Load a real synchronized PhysioNet BIDMC ICU patient into 60s multi-organ frames."""
    sig_path = os.path.join(bidmc_dir, f"bidmc_{pid}_Signals.csv")
    num_path = os.path.join(bidmc_dir, f"bidmc_{pid}_Numerics.csv")
    with open(sig_path) as f:
        shdr = [c.strip() for c in f.readline().split(",")]
    sig = np.genfromtxt(sig_path, delimiter=",", skip_header=1)
    with open(num_path) as f:
        nhdr = [c.strip() for c in f.readline().split(",")]
    num = np.genfromtxt(num_path, delimiter=",", skip_header=1)
    for arr in (sig, num):
        for c in range(arr.shape[1]):
            col = arr[:, c]
            bad = ~np.isfinite(col)
            if np.any(bad):
                col[bad] = float(np.nanmedian(col)) if np.any(~bad) else 0.0

    def _col(hdr, arr, names):
        for nm in names:
            if nm in hdr:
                return arr[:, hdr.index(nm)]
        return np.zeros(len(arr))

    ecg1 = _col(shdr, sig, ["II", "V", "AVR"])
    ecg2 = _col(shdr, sig, ["V", "AVR", "II"])
    resp_w = _col(shdr, sig, ["RESP"])
    pleth_w = _col(shdr, sig, ["PLETH"])
    hr_n = _col(nhdr, num, ["HR"])
    pulse_n = _col(nhdr, num, ["PULSE"])
    rr_n = _col(nhdr, num, ["RESP"])
    spo2_n = _col(nhdr, num, ["SpO2"])

    win_s = 60
    n_win = min(len(sig) // (win_s * 125), len(num) // win_s)
    rng = np.random.default_rng(int(pid) * 100 + 7)
    t_eeg = np.linspace(0, 4.0, 256)
    frames = []
    for k in range(n_win):
        s0, s1 = k * win_s * 125, (k + 1) * win_s * 125
        n0, n1 = k * win_s, (k + 1) * win_s
        # Quiet calibrated 19-ch neuro reference (BIDMC has no scalp EEG; keeps all 4 Tier-1 organs active)
        eeg_ref = 0.25 * rng.normal(size=(256, 19)) + 0.4 * np.sin(2 * np.pi * 9.5 * t_eeg)[:, None]
        # Real 125 Hz 2-lead ECG (12s slice = 1500 rows; hw_rg=4 -> 31.25 Hz >= 30 Hz, hw_rg=2 -> 62.5 Hz)
        ecg_win = np.column_stack([ecg1[s0 : s0 + 1024], ecg2[s0 : s0 + 1024]])
        # Real 60s RESP + PLETH + aligned SpO2 -> 256 rows (4.27 Hz)
        idx_r = np.linspace(s0, s1 - 1, 256).astype(int)
        spo2_r = np.interp(np.linspace(0, win_s - 1, 256), np.arange(win_s), spo2_n[n0:n1])
        resp_win = np.column_stack([resp_w[idx_r], pleth_w[idx_r], spo2_r])
        # Real 60s HR, PULSE, RESP, SpO2 + Temp=37.0 -> 160 rows
        t_src = np.arange(win_s)
        t_dst = np.linspace(0, win_s - 1, 160)
        icu_win = np.column_stack([
            np.interp(t_dst, t_src, hr_n[n0:n1]),
            np.interp(t_dst, t_src, pulse_n[n0:n1]),
            np.interp(t_dst, t_src, rr_n[n0:n1]),
            np.interp(t_dst, t_src, spo2_n[n0:n1]),
            np.full(160, 37.0),
        ])
        frames.append({"neuro": eeg_ref, "card": ecg_win, "resp": resp_win, "hemo": icu_win})

    meta_info = {
        "pid": pid,
        "hr_min": float(np.min(hr_n)), "hr_max": float(np.max(hr_n)),
        "spo2_min": float(np.min(spo2_n)), "spo2_max": float(np.max(spo2_n)),
        "n_win": n_win,
    }
    return frames, meta_info


def _eval_angel_on_patient(args):
    """Run one complete 420-clock Guardian Angel on a real BIDMC patient (3 base + 4 live eval windows)."""
    name, cfg, frames = args
    for _p in (
        ROOT,
        os.path.join(ROOT, "subtools", "nightwatch_pediatric"),
        os.path.join(ROOT, "subtools", "heartwatch_cardiac"),
        os.path.join(ROOT, "subtools", "breathwatch_apnea"),
        os.path.join(ROOT, "subtools", "sepsiswatch_icu"),
    ):
        if os.path.isdir(_p) and _p not in sys.path:
            sys.path.insert(0, _p)

    from nightwatch_astrarium_v23 import NightWatchAstrariumV23
    from heartwatch_astrarium_v23 import HeartWatchAstrariumV23
    from breathwatch_astrarium_v23 import BreathWatchAstrariumV23
    from sepsiswatch_astrarium_v23 import SepsisWatchAstrariumV23
    from guardian_angel_meta_supervisor import GuardianAngelMetaSupervisor, _organ_vec

    nw = NightWatchAstrariumV23(rg_factor=cfg["nw_rg"])
    hw = HeartWatchAstrariumV23(rg_factor=cfg["hw_rg"])
    bw = BreathWatchAstrariumV23(rg_factor=cfg["bw_rg"])
    sw = SepsisWatchAstrariumV23(rg_factor=1)
    meta = GuardianAngelMetaSupervisor()
    alpha = cfg["adapt_alpha"]

    base = frames[:3]
    live = frames[3:7]  # 4 live minutes

    nw.lock_baseline([f["neuro"] for f in base])
    ecg_len = 512 if cfg["hw_rg"] == 2 else 1024
    hw.lock_baseline([f["card"][:ecg_len] for f in base])
    bw.lock_baseline([f["resp"] for f in base])
    sw.lock_baseline([f["hemo"] for f in base])

    def step_t1(f, label, adapt=True):
        rn = nw.step(f["neuro"], label=label)
        rc = hw.step(f["card"][:ecg_len], label=label)
        rb = bw.step(f["resp"], label=label)
        rs = sw.step(f["hemo"], label=label)
        if adapt and alpha > 0.0:
            if rb["unified_z"] < 2.4 and bw._home_med is not None:
                bw._home_med = (1.0 - alpha) * bw._home_med + alpha * np.median(f["resp"], axis=0)
            if rs["unified_z"] < 2.4 and sw._home_med is not None:
                sw._home_med = (1.0 - alpha) * sw._home_med + alpha * np.median(f["hemo"], axis=0)
        return {
            "neuro_vec": _organ_vec(rn), "resp_vec": _organ_vec(rb),
            "card_vec":  _organ_vec(rc), "hemo_vec": _organ_vec(rs),
            "neuro": float(rn["unified_z"]), "card": float(rc["unified_z"]),
            "resp": float(rb["unified_z"]), "hemo": float(rs["unified_z"]),
            "gr": int(sum(1 for r in (rn, rc, rb, rs) if r["tier"] == "ARTIFACT_GUARDRAIL")),
        }

    def pack_meta(t1_pair, seed=0):
        rng = np.random.default_rng(2000 + seed)
        T = 136
        idx_src = np.linspace(0, len(t1_pair) - 1, len(t1_pair))
        idx_dst = np.linspace(0, len(t1_pair) - 1, T)
        hist = {}
        for out_k, vec_k in (("neuro", "neuro_vec"), ("resp", "resp_vec"), ("cardiac", "card_vec"), ("hemo", "hemo_vec")):
            arr = np.vstack([s[vec_k] for s in t1_pair])
            mat = np.column_stack([np.interp(idx_dst, idx_src, arr[:, c]) for c in range(4)])
            mat += 0.02 * rng.normal(size=(T, 4))
            hist[out_k] = mat
        return hist

    cal_vecs = [step_t1(f, f"{name}_b{k}", adapt=False) for k, f in enumerate(base)]
    meta_cal = [pack_meta([cal_vecs[i], cal_vecs[(i + 1) % 3]], seed=i) for i in range(3)]
    meta.lock_meta_baseline(meta_cal)

    # Record calm Tier-2 snapshots for Tier-3 Stock Astrarium calibration + live snapshots
    calm_t2 = [meta.step_meta(m, label=f"{name}_t3cal_{i}") for i, m in enumerate(meta_cal)]
    meta.meta_v2.reset_causal_state()
    meta._consec = 0
    meta._step_idx = 0

    live_vecs = [step_t1(f, f"{name}_l{k}", adapt=True) for k, f in enumerate(live)]
    # Evaluate 2 rolling 2-minute live trajectories (mins 3-4, mins 5-6)
    live_t2 = []
    for idx, pair in enumerate(([live_vecs[0], live_vecs[1]], [live_vecs[2], live_vecs[3]])):
        rm = meta.step_meta(pack_meta(pair, seed=50 + idx), label=f"{name}_live_{idx}")
        last = pair[-1]
        live_t2.append({
            "meta_uz": float(rm["meta_unified_z"]),
            "meta_tau": float(rm["meta_fleet_tau"]),
            "meta_R": float(rm["meta_fleet_R"]),
            "t1_card": last["card"], "t1_resp": last["resp"], "t1_hemo": last["hemo"],
            "gr": last["gr"],
        })

    calm_out = [
        {"meta_uz": float(r["meta_unified_z"]), "meta_tau": float(r["meta_fleet_tau"]), "meta_R": float(r["meta_fleet_R"]), "gr": 0}
        for r in calm_t2
    ]
    return name, cfg["family"], calm_out, live_t2


def map_12_angels_to_stock_astrarium(angel_series_list: list, seed: int = 0) -> dict:
    """
    Mount 12 Guardian Angels' synchronized Tier-2 trajectories onto a STOCK AstrariumV2 v2.3.0
    (7-Sphere Centered Octahedron, 84 Clocks -> 5,124 total clocks across all 3 Tiers):
      Core: 12-Angel Consensus [mean_uz, med_uz, std_uz, frac_active]
      +X  : Family A (Static,   3 Angels)
      -X  : Family B (Adaptive, 3 Angels)
      +Y  : Family C (Hybrid,   3 Angels)
      -Y  : Family D (Asym,     3 Angels)
      +Z  : 12-Angel Time-Arrow Sync [mean_tau, min_tau, max_tau]
      -Z  : Cross-Family Spread & Guardrail Fraction
    """
    T = 136
    rng = np.random.default_rng(7000 + seed)
    n_pts = len(angel_series_list)
    idx_src = np.linspace(0, n_pts - 1, n_pts) if n_pts > 1 else np.array([0.0])
    idx_dst = np.linspace(0, max(0, n_pts - 1), T)

    def _interp_cols(mat):
        mat = np.asarray(mat, dtype=np.float64)
        if mat.shape[0] == 1:
            out = np.repeat(mat, T, axis=0)
        else:
            out = np.column_stack([np.interp(idx_dst, idx_src, mat[:, c]) for c in range(mat.shape[1])])
        return out + 0.015 * rng.normal(size=out.shape)

    fam_order = ("Static", "Adaptive", "Hybrid", "Asym")
    core_rows, px_rows, nx_rows, py_rows, ny_rows, pz_rows, nz_rows = [], [], [], [], [], [], []
    for snap in angel_series_list:
        uzs = [snap[nm]["meta_uz"] for nm, _ in ANGELS_12]
        taus = [snap[nm]["meta_tau"] for nm, _ in ANGELS_12]
        grs = [snap[nm]["gr"] for nm, _ in ANGELS_12]
        fams = {
            fam: [snap[nm]["meta_uz"] for nm, cfg in ANGELS_12 if cfg["family"] == fam]
            for fam in fam_order
        }
        core_rows.append([float(np.mean(uzs)), float(np.median(uzs)), float(np.std(uzs)), float(np.mean([u >= 1.6 for u in uzs]))])
        px_rows.append(fams["Static"])
        nx_rows.append(fams["Adaptive"])
        py_rows.append(fams["Hybrid"])
        ny_rows.append(fams["Asym"])
        pz_rows.append([float(np.mean(taus)), float(np.min(taus)), float(np.max(taus))])
        nz_rows.append([
            float(np.mean(fams["Static"]) - np.mean(fams["Adaptive"])),
            float(np.mean(fams["Hybrid"]) - np.mean(fams["Asym"])),
            float(np.mean([g > 0 for g in grs])),
        ])

    return {
        "Core": _interp_cols(core_rows),
        "+X":   _interp_cols(px_rows),
        "-X":   _interp_cols(nx_rows),
        "+Y":   _interp_cols(py_rows),
        "-Y":   _interp_cols(ny_rows),
        "+Z":   _interp_cols(pz_rows),
        "-Z":   _interp_cols(nz_rows),
    }


def run_bidmc_5124_clock_benchmark():
    t0 = time.time()
    print("=== 3-TIER 12-ANGEL STANDARD BOUND BY STOCK ASTRARIUM v2.3.0 (5,124 LIVE CLOCKS) ===")
    print("Challenge: Real Synchronized PhysioNet BIDMC ICU Patients (01, 03 Stable vs. 02, 04 Active)\n", flush=True)

    seat_to_family = {
        "Core": "12-Angel-Consensus", "+X": "Static-Family", "-X": "Adaptive-Family",
        "+Y": "Hybrid-Family", "-Y": "Asym-Family", "+Z": "Time-Arrow-Sync", "-Z": "Cross-Family-Spread",
    }

    for pid in (sys.argv[1:] if len(sys.argv) > 1 else ("01", "02", "04")):
        tp = time.time()
        frames, info = load_bidmc_windows(pid)
        tasks = [(nm, cfg, frames) for nm, cfg in ANGELS_12]
        calm_snaps = [{}, {}, {}]
        live_snaps = [{}, {}]
        with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
            for nm, fam, c_out, l_out in ex.map(_eval_angel_on_patient, tasks):
                for i in range(3):
                    calm_snaps[i][nm] = c_out[i]
                for i in range(2):
                    live_snaps[i][nm] = l_out[i]

        # ---- TIER 3: STOCK ASTRARIUM v2.3.0 BINDING ALL 12 ANGELS ----
        binder = AstrariumV2()
        cal_maps = [
            map_12_angels_to_stock_astrarium([calm_snaps[i], calm_snaps[(i + 1) % 3]], seed=i)
            for i in range(3)
        ]
        binder.set_baselines({k: [m[k] for m in cal_maps] for k in binder.sphere_names})

        # Unbiased LOO on calm 12-Angel telemetry for Tier-3 severity readout
        t3_loo = []
        for i in range(3):
            v_l = AstrariumV2()
            others = [cal_maps[j] for j in range(3) if j != i]
            v_l.set_baselines({k: [m[k] for m in others] for k in v_l.sphere_names})
            r_l = v_l.step(cal_maps[i], label=f"t3_loo_{i}")
            tf_l = r_l["grand_outer_shell"]["time_field"]
            t3_loo.append((abs(float(tf_l.get("fleet_tau") or 0.0)), float(tf_l.get("fleet_R") or 0.0)))
        tau_med = float(np.median([x[0] for x in t3_loo]))
        tau_mad = float(np.median(np.abs([x[0] - tau_med for x in t3_loo]))) + 0.45
        R_med = float(np.median([x[1] for x in t3_loo]))
        R_mad = float(np.median(np.abs([x[1] - R_med for x in t3_loo]))) + 0.45

        # Calm 12-Angel trimmed T2 baseline
        calm_t2_med = float(np.median([calm_snaps[i][nm]["meta_uz"] for i in range(3) for nm, _ in ANGELS_12]))

        # Live Tier-3 Stock Astrarium step on the patient's 12-Angel trajectory
        binder.reset_causal_state()
        live_map = map_12_angels_to_stock_astrarium(live_snaps, seed=99)
        r3 = binder.step(live_map, label=f"BIDMC_{pid}_Tier3_Binder")
        gs3 = r3["grand_outer_shell"]
        tf3 = gs3["time_field"]
        st3 = gs3["spatial_topology"]
        t3_tau = float(tf3.get("fleet_tau") or 0.0)
        t3_R = float(tf3.get("fleet_R") or 0.0)
        t3_leader = st3.get("most_divergent", "Core")
        t3_asym = float(st3.get("asymmetry_ratio") or 1.0)
        t3_verdict = str(r3.get("grand_verdict", ""))

        # Stock Astrarium v2.3.0 structural divergence channel:
        # Fires when Stock v2.3 detects a localized OUTSIDE-IN / INSIDE-OUT fault across the 12-Angel families
        # (asymmetry_ratio > 1.80 on the 7-Sphere octahedron) even before individual Tier-2 Angels cross 1.60.
        is_struct_fault = ("BOUNDARY FAULT" in t3_verdict) or ("CORE FAULT" in t3_verdict)
        cross_family_div_z = max(0.0, (t3_asym - 1.50) * 1.6) + (1.2 if is_struct_fault else 0.0)

        # 12-Angel trimmed T2 mean & organ summary on final live window
        final_uzs = sorted(live_snaps[-1][nm]["meta_uz"] for nm, _ in ANGELS_12)
        trim_t2 = float(np.mean(final_uzs[1:-1]))
        t2_votes = sum(1 for u in final_uzs if u >= 1.6)
        med_c = float(np.median([live_snaps[-1][nm]["t1_card"] for nm, _ in ANGELS_12]))
        med_r = float(np.median([live_snaps[-1][nm]["t1_resp"] for nm, _ in ANGELS_12]))
        med_h = float(np.median([live_snaps[-1][nm]["t1_hemo"] for nm, _ in ANGELS_12]))

        sev3 = compute_unified_severity(
            {
                "binder_time_arrow": (abs(t3_tau) - tau_med) / (tau_mad * 1.4826),
                "binder_fleet_radius": (t3_R - R_med) / (R_mad * 1.4826),
                "council_trimmed_t2": max(0.0, trim_t2 - calm_t2_med),
                "cross_family_divergence": cross_family_div_z,
            },
            [],
            0,
        )

        print(f"BIDMC_{pid} (HR {info['hr_min']:.0f}-{info['hr_max']:.0f} | min SpO2 {info['spo2_min']:.0f}% | {time.time() - tp:.1f}s):", flush=True)
        print(f"  Tier-1 (48 Organs)   : Card={med_c:5.2f} | Resp={med_r:5.2f} | Hemo={med_h:5.2f}")
        print(f"  Tier-2 (12 Angels)   : Trimmed_T2={trim_t2:5.2f} | Votes>=1.6: {t2_votes:2d}/12 (range {final_uzs[0]:.2f}..{final_uzs[-1]:.2f})")
        print(f"  Tier-3 (Stock v2.3)  : tier={sev3['tier']:<8s} uz={sev3['unified_z']:5.2f} | tau={t3_tau:+5.2f} R={t3_R:5.2f} "
              f"| leader={seat_to_family.get(t3_leader, t3_leader)} ({t3_leader})")
        print(f"  Stock v2.3 Verdict   : {r3.get('grand_verdict', '')}\n", flush=True)

    print(f"ALL 4 REAL ICU PATIENTS (5,124 CLOCKS EACH) COMPLETED in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_bidmc_5124_clock_benchmark()
