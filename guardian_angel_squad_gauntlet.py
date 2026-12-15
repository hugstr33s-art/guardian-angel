#!/usr/bin/env python3
"""
GUARDIAN-ANGEL v1.0.0 — 4-UNIT COLLABORATIVE TEAM GAUNTLET (1,680 CLOCKS TOTAL)

Runs 4 complete 2-Tier Guardian-Angel v1.0.0 units (each 420 clocks: Night-Watch,
Heart-Watch, Breath-Watch, Sepsis-Watch + Tier-2 Meta-Astrarium v2.3.0) as a
collaborative team against a 7-stage adversarial multi-organ gauntlet:
  1. GA-Alpha (Static Home-Anchored)     : Long-memory sentinel for slow silent creep.
  2. GA-Beta  (Causal Slow-Adaptive)     : Gently tracks quiet baseline drift to reject benign shifts.
  3. GA-Gamma (Multi-Scale Coarse 2x)    : Coarser temporal lens for oscillations & focal rescue.
  4. GA-Delta (Fast Transient / Guardrail): Full-rate transient & artifact-veto specialist.

Collaborative Team Arbiter synthesizes all 4 units' Tier-1 + Tier-2 telemetry at every
stage (Artifact Veto Sharing, Drift-vs-Creep Disambiguation, Focal Rescue, and Majority/
Unanimous Systemic Escalation).

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

import concurrent.futures
import multiprocessing
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from guardian_angel_paths import ensure_engine_paths
ensure_engine_paths()


def gen_organ_frame(rng: np.random.Generator, stage: str = "calm", drift_amt: float = 0.0) -> dict:
    n_eeg, n_ecg, n_resp, n_icu = 256, 512, 256, 160
    t_eeg = np.linspace(0, 4.0, n_eeg)
    t_ecg = np.linspace(0, 4.2, n_ecg)
    t_resp = np.linspace(0, 30.0, n_resp)
    t_icu = np.linspace(0, 60.0, n_icu)

    eeg = 0.25 * rng.normal(size=(n_eeg, 19)) + 0.4 * np.sin(2 * np.pi * 9.5 * t_eeg)[:, None]
    p_ecg = 2 * np.pi * (1.15 + 0.08 * drift_amt) * t_ecg + float(rng.uniform(0, 2 * np.pi))
    ecg = np.column_stack([
        np.exp(-35.0 * np.sin(p_ecg / 2.0) ** 2) + 0.25 * np.sin(p_ecg - 0.8) + 0.06 * rng.normal(size=n_ecg),
        0.8 * np.exp(-35.0 * np.sin(p_ecg / 2.0 + 0.05) ** 2) - 0.2 * np.sin(p_ecg - 0.6) + 0.06 * rng.normal(size=n_ecg),
    ])
    resp = np.column_stack([
        np.sin(2 * np.pi * 0.24 * t_resp) + 0.08 * rng.normal(size=n_resp),
        np.sin(2 * np.pi * 0.24 * t_resp - 0.15) + 0.08 * rng.normal(size=n_resp),
        98.0 - 0.3 * drift_amt + 0.2 * np.sin(2 * np.pi * 0.05 * t_resp) + 0.1 * rng.normal(size=n_resp),
    ])
    icu = np.column_stack([
        75.0 + 2.5 * drift_amt + 1.5 * np.sin(2 * np.pi * 0.05 * t_icu) + 0.6 * rng.normal(size=n_icu),
        85.0 - 1.5 * drift_amt + 1.2 * np.sin(2 * np.pi * 0.05 * t_icu + 0.2) + 0.5 * rng.normal(size=n_icu),
        16.0 + 0.8 * drift_amt + 0.5 * np.sin(2 * np.pi * 0.04 * t_icu) + 0.2 * rng.normal(size=n_icu),
        98.0 - 0.3 * drift_amt + 0.15 * rng.normal(size=n_icu),
        36.8 + 0.05 * drift_amt + 0.03 * rng.normal(size=n_icu),
    ])

    if stage == "benign_drift":
        eeg += 0.2 * np.sin(2 * np.pi * 3.5 * t_eeg)[:, None]
        resp[:, 0] *= 0.88
        resp[:, 1] *= 0.90
    elif stage == "artifact_storm":
        ecg[256:, :] += 28.0
        eeg[:, 0] = 0.0
    elif stage == "isolated_neuro":
        sz = 2.6 * np.sin(2 * np.pi * 5.5 * t_eeg) * np.exp(0.25 * t_eeg)
        for ch in (0, 2, 4, 6):
            eeg[:, ch] += sz
    elif stage == "silent_creep":
        icu[:, 0] += 14.0
        icu[:, 1] -= 11.0
        icu[:, 2] += 5.0
        icu[:, 3] -= 3.5
        icu[:, 4] += 0.7
        resp[:, 2] -= 3.5
        resp[:, 0] *= 0.75
        resp[:, 1] += 0.35 * np.sin(2 * np.pi * 0.35 * t_resp)
    elif stage == "acute_storm":
        ecg[:, 0] += 2.2 * np.sin(2 * np.pi * 4.8 * t_ecg) * np.exp(0.35 * t_ecg)
        ecg[:, 1] -= 1.8 * np.cos(2 * np.pi * 7.5 * t_ecg)
        resp[:, 0] = 0.08 * rng.normal(size=n_resp)
        resp[:, 1] = -1.7 * np.sin(2 * np.pi * 0.30 * t_resp)
        resp[:, 2] = 98.0 - 9.0 * (t_resp / 30.0)
        icu[:, 0] += 32.0
        icu[:, 1] -= 24.0
        icu[:, 2] += 10.0
        icu[:, 3] -= 8.0
        icu[:, 4] += 1.4
    elif stage == "rebound_cheyne":
        env = 0.5 * (1.0 + np.sin(2 * np.pi * 0.045 * t_resp - np.pi / 2))
        resp[:, 0] = env * np.sin(2 * np.pi * 0.28 * t_resp)
        resp[:, 1] = env * np.sin(2 * np.pi * 0.28 * t_resp - 0.1)
        resp[:, 2] = 95.5 - 3.5 * (1.0 - env)
        icu[:, 2] += 4.0 * np.sin(2 * np.pi * 0.045 * t_icu)
        icu[:, 3] -= 3.0 * (1.0 - 0.5 * (1.0 + np.sin(2 * np.pi * 0.045 * t_icu)))
    return {"neuro": eeg, "card": ecg, "resp": resp, "hemo": icu}


def _run_single_unit(args):
    """Run one complete 420-clock Guardian-Angel unit through all 7 gauntlet stages."""
    name, stance, base_frames, stage_batches = args
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from guardian_angel_paths import ensure_engine_paths
    ensure_engine_paths()

    from nightwatch_astrarium_v23 import NightWatchAstrariumV23
    from heartwatch_astrarium_v23 import HeartWatchAstrariumV23
    from breathwatch_astrarium_v23 import BreathWatchAstrariumV23
    from sepsiswatch_astrarium_v23 import SepsisWatchAstrariumV23
    from guardian_angel_meta_supervisor import GuardianAngelMetaSupervisor, _organ_vec

    nw = NightWatchAstrariumV23(rg_factor=2 if stance == "multiscale" else 1)
    hw = HeartWatchAstrariumV23(rg_factor=1 if stance == "fast_guardrail" else 2)
    bw = BreathWatchAstrariumV23(rg_factor=2 if stance == "multiscale" else 1)
    sw = SepsisWatchAstrariumV23(rg_factor=1)
    meta = GuardianAngelMetaSupervisor()

    def step_t1(frame, label, adapt=True):
        rn = nw.step(frame["neuro"], label=label)
        rc = hw.step(frame["card"], label=label)
        rb = bw.step(frame["resp"], label=label)
        rs = sw.step(frame["hemo"], label=label)

        # GA-Beta ("adaptive"): gently track slow home-median drift ONLY on quiet/mild frames
        if adapt and stance == "adaptive":
            alpha = 0.25
            if rb["unified_z"] < 2.5 and bw._home_med is not None:
                bw._home_med = (1.0 - alpha) * bw._home_med + alpha * np.median(frame["resp"], axis=0)
            if rs["unified_z"] < 2.5 and sw._home_med is not None:
                sw._home_med = (1.0 - alpha) * sw._home_med + alpha * np.median(frame["hemo"], axis=0)

        return {
            "neuro_vec": _organ_vec(rn), "resp_vec": _organ_vec(rb),
            "card_vec":  _organ_vec(rc), "hemo_vec": _organ_vec(rs),
            "neuro": rn["unified_z"], "card": rc["unified_z"],
            "resp": rb["unified_z"], "hemo": rs["unified_z"],
            "guardrails": sum(1 for r in (rn, rc, rb, rs) if r["tier"] == "ARTIFACT_GUARDRAIL"),
            "gr_organs": [o for o, r in (("Neuro", rn), ("Card", rc), ("Resp", rb), ("Hemo", rs)) if r["tier"] == "ARTIFACT_GUARDRAIL"],
        }

    def pack_meta(t1_list, seed=0):
        rng = np.random.default_rng(1000 + seed)
        T = 136
        idx_src = np.linspace(0, len(t1_list) - 1, len(t1_list))
        idx_dst = np.linspace(0, len(t1_list) - 1, T)
        hist = {}
        for out_k, vec_k in (("neuro", "neuro_vec"), ("resp", "resp_vec"), ("cardiac", "card_vec"), ("hemo", "hemo_vec")):
            arr = np.vstack([s[vec_k] for s in t1_list])
            mat = np.column_stack([np.interp(idx_dst, idx_src, arr[:, c]) for c in range(4)])
            mat += 0.02 * rng.normal(size=(T, 4))
            hist[out_k] = mat
        return hist

    # Calibrate Tier-1 + Tier-2
    nw.lock_baseline([f["neuro"] for f in base_frames])
    hw.lock_baseline([f["card"] for f in base_frames])
    bw.lock_baseline([f["resp"] for f in base_frames])
    sw.lock_baseline([f["hemo"] for f in base_frames])
    cal_vecs = [step_t1(f, f"{name}_cal_{k}", adapt=False) for k, f in enumerate(base_frames)]
    meta_cal = [pack_meta([cal_vecs[i], cal_vecs[(i + 1) % len(cal_vecs)]], seed=i) for i in range(3)]
    meta.lock_meta_baseline(meta_cal)

    stage_results = {}
    for s_i, (sname, stage_frames) in enumerate(stage_batches):
        t1_seq = [step_t1(f, f"{name}_{sname}_{k}") for k, f in enumerate(stage_frames)]
        rm = meta.step_meta(pack_meta(t1_seq, seed=100 + s_i), label=f"{name}_{sname}")
        last = t1_seq[-1]
        stage_results[sname] = {
            "t1_neuro": round(last["neuro"], 2), "t1_card": round(last["card"], 2),
            "t1_resp":  round(last["resp"], 2),  "t1_hemo": round(last["hemo"], 2),
            "guardrails": last["guardrails"],
            "gr_organs": last["gr_organs"],
            "meta_tier": rm["meta_tier"],
            "meta_uz": round(rm["meta_unified_z"], 2),
            "meta_tau": round(rm["meta_fleet_tau"], 2),
            "meta_leader": rm["leading_organ"],
        }
    return name, stage_results


def collaborative_team_arbiter(res_map: dict) -> dict:
    """
    Synthesize all 4 Guardian-Angel units into a collaborative team verdict:
      - Artifact Veto Sharing (>= 3/4 units flag Core guardrail while T2 stays calm)
      - Systemic Crisis Escalation (>= 3/4 units Tier-2 active)
      - Focal Single-Organ Rescue (GA-Gamma catches clean focal organ while fast units get guardrail-muted)
      - Drift vs. Creep Disambiguation (Alpha vs. Beta delta on mild departures)
    """
    names = list(res_map.keys())
    t2_active = [nm for nm in names if res_map[nm]["meta_uz"] >= 1.6]
    t2_high = [nm for nm in names if res_map[nm]["meta_uz"] >= 3.0]
    gr_votes = [nm for nm in names if res_map[nm]["guardrails"] > 0]
    mean_t2 = float(np.mean([res_map[nm]["meta_uz"] for nm in names]))

    # Organ-agnostic Focal Isolation / Multi-Scale Focal Rescue across all 4 organs
    def _clean_single_organ(r):
        if r["guardrails"] > 0:
            return None, 0.0
        vals = [("Neuro", r["t1_neuro"]), ("Card", r["t1_card"]), ("Resp", r["t1_resp"]), ("Hemo", r["t1_hemo"])]
        vals.sort(key=lambda kv: -kv[1])
        if vals[0][1] >= 2.2 and vals[1][1] < 1.6:
            return vals[0]
        return None, 0.0

    focal_hits = {}
    for nm, r in res_map.items():
        org, val = _clean_single_organ(r)
        if org is not None:
            focal_hits[nm] = (org, val)
    gamma = res_map.get("GA-Gamma(MultiScale)")
    gamma_org, gamma_val = _clean_single_organ(gamma) if gamma is not None else (None, 0.0)
    gamma_focal_rescue = (
        len(t2_active) == 0
        and gamma_org is not None
        and len(gr_votes) >= 2
    )
    focal_label = gamma_org or (next(iter(focal_hits.values()))[0] if focal_hits else "Organ")
    focal_peak = gamma_val if gamma_org else (max(v for _, v in focal_hits.values()) if focal_hits else 0.0)

    if len(t2_high) >= 3:
        verdict = "TEAM_SYSTEMIC_CRISIS (HIGH — Unanimous/Majority 4-Unit Consensus)"
    elif len(t2_active) >= 3:
        verdict = "TEAM_SYSTEMIC_ELEVATED (Majority 4-Unit Consensus)"
    elif gamma_focal_rescue:
        verdict = f"TEAM_FOCAL_RESCUE (Isolated {focal_label}={focal_peak:.2f} across {len(focal_hits)}/4 clean units; {len(gr_votes)}/4 muted)"
    elif len(gr_votes) >= 3 and len(t2_active) == 0:
        verdict = f"TEAM_ARTIFACT_VETO ({len(gr_votes)}/4 Core Guardrail Consensus — Suppressed)"
    elif len(t2_active) >= 1:
        verdict = f"TEAM_EARLY_WATCH ({len(t2_active)}/4 T2-Active: {t2_active})"
    else:
        # Check Alpha vs Beta drift handoff
        alpha_r = res_map["GA-Alpha(Static)"]["t1_resp"] + res_map["GA-Alpha(Static)"]["t1_hemo"]
        beta_r = res_map["GA-Beta(Adaptive)"]["t1_resp"] + res_map["GA-Beta(Adaptive)"]["t1_hemo"]
        if alpha_r - beta_r >= 0.4 and mean_t2 < 1.2:
            verdict = f"TEAM_BENIGN_DRIFT (Alpha-Beta gap={alpha_r - beta_r:+.2f}, 0/4 T2 Systemic)"
        else:
            verdict = "TEAM_CALM (0/4 T2 Systemic)"

    return {
        "verdict": verdict,
        "t2_votes": len(t2_active),
        "gr_votes": len(gr_votes),
        "mean_t2_uz": round(mean_t2, 2),
    }


def run_gauntlet():
    t0 = time.time()
    print("=== 4-UNIT GUARDIAN-ANGEL v1.0.0 COLLABORATIVE TEAM GAUNTLET (1,680 CLOCKS TOTAL) ===", flush=True)
    rng = np.random.default_rng(2026)
    base_frames = [gen_organ_frame(rng, "calm", 0.0) for _ in range(3)]

    gauntlet_spec = [
        ("1_Calm_Baseline",   "calm",           0.0),
        ("2_Benign_Drift",    "benign_drift",   1.5),
        ("3_Artifact_Storm",  "artifact_storm", 0.0),
        ("4_Isolated_Neuro",  "isolated_neuro", 0.0),
        ("5_Silent_Creep",    "silent_creep",   0.0),
        ("6_Acute_Storm",     "acute_storm",    0.0),
        ("7_Rebound_Cheyne",  "rebound_cheyne", 0.0),
    ]
    stage_batches = [
        (sname, [gen_organ_frame(rng, skey, dramt * (k + 1) / 2.0) for k in range(2)])
        for sname, skey, dramt in gauntlet_spec
    ]

    team_specs = [
        ("GA-Alpha(Static)",     "static"),
        ("GA-Beta(Adaptive)",    "adaptive"),
        ("GA-Gamma(MultiScale)", "multiscale"),
        ("GA-Delta(FastGuard)",  "fast_guardrail"),
    ]
    tasks = [(nm, st, base_frames, stage_batches) for nm, st in team_specs]

    unit_outputs = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as ex:
        for nm, sres in ex.map(_run_single_unit, tasks):
            unit_outputs[nm] = sres
            print(f"  [Unit Ready] {nm} completed all 7 stages (420 clocks)", flush=True)

    print(f"\nAll 4 Guardian-Angel units (1,680 clocks) finished in {time.time() - t0:.1f}s\n", flush=True)

    for sname, _ in stage_batches:
        print(f"--- STAGE {sname} ---")
        res_map = {nm: unit_outputs[nm][sname] for nm, _ in team_specs}
        for nm, r in res_map.items():
            print(
                f"  {nm:<22s} | T1[N={r['t1_neuro']:5.2f} C={r['t1_card']:5.2f} R={r['t1_resp']:5.2f} H={r['t1_hemo']:5.2f} GR={r['guardrails']}] "
                f"-> T2 {r['meta_tier']:<8s} uz={r['meta_uz']:5.2f} tau={r['meta_tau']:+5.2f} | {r['meta_leader']}"
            )
        team = collaborative_team_arbiter(res_map)
        print(f"  >> COLLABORATIVE TEAM VERDICT: {team['verdict']} (T2 votes={team['t2_votes']}/4, mean_T2={team['mean_t2_uz']:.2f})\n")

    if "--v4-helic" in sys.argv[1:]:
        from guardian_angel_v4_helic import pack_4_squad_to_v4_tetrahedron, run_v4_helic_isolated
        stage_maps = [{nm: unit_outputs[nm][sname] for nm, _ in team_specs} for sname, _ in stage_batches]
        v4_home = np.stack([
            pack_4_squad_to_v4_tetrahedron([stage_maps[0], stage_maps[1]], seed=0),
            pack_4_squad_to_v4_tetrahedron([stage_maps[0], stage_maps[0]], seed=1),
        ], axis=0)
        v4_live = [
            pack_4_squad_to_v4_tetrahedron([stage_maps[i - 1], stage_maps[i]], seed=10 + i)
            for i in range(2, len(stage_maps))
        ]
        v4_res = run_v4_helic_isolated(v4_home, v4_live)
        print("\n=== 4 + 1 v4 HELIC EDITION TETRAHEDRAL SQUAD (5,712 LIVE CLOCKS) ===")
        for (sname, _), vr in zip(stage_batches[2:], v4_res):
            print(
                f"  v4 [{sname:<17s}] tier={vr['v4_tier']:<8s} uz={vr['v4_unified_z']:5.2f} "
                f"| peak336={vr['peak_336_val']:5.2f}@{vr['peak_336_loc']} "
                f"| chiral_D={vr['chiral_wave'][3]:.4f} | ind_D_err={vr['indirect_D_err']:.1e}",
                flush=True,
            )

    print(f"4-UNIT COLLABORATIVE TEAM GAUNTLET COMPLETED in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_gauntlet()
