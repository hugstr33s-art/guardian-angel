#!/usr/bin/env python3
"""
GUARDIAN-ANGEL v1.0.0 — 12-ANGEL FULLY COLLABORATIVE COUNCIL (5,040 LIVE CLOCKS)

Runs all 12 complete 2-Tier Guardian-Angel v1.0.0 units (12 x 420 = 5,040 clocks)
simultaneously in ONE unified collaborative batch with LIVE stage-by-stage
cross-unit feedback:
  - 4 persistent worker shards x 3 Angels each (all 12 stay live in memory).
  - Every Angel respects the verified >= 30 Hz cardiac QRS floor (hw_rg <= 2).
  - After EVERY stage, all 12 Angels report to the Collaborative Council, which
    computes an outlier-tolerant trimmed-majority verdict and broadcasts live
    control directives back to all 12 Angels for the next stage:
      * FREEZE_ADAPTATION during Artifact Veto or Systemic Crisis Lock
        (preventing adaptive Angels from absorbing electrode pops or sustained shock).
      * MULTI-SCALE FOCAL RESCUE when coarse-EEG Angels catch a clean focal event
        while fine-EEG Angels are guardrail-muted and systemic T2 is quiet (<3/12).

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

from guardian_angel_squad_gauntlet import gen_organ_frame

# Worker-local persistent shard of 3 Guardian Angels (stays alive across all 7 stages)
_SHARD_UNITS = {}


def _init_shard(shard_specs, base_frames):
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from guardian_angel_paths import ensure_engine_paths
    ensure_engine_paths()

    from nightwatch_astrarium_v23 import NightWatchAstrariumV23
    from heartwatch_astrarium_v23 import HeartWatchAstrariumV23
    from breathwatch_astrarium_v23 import BreathWatchAstrariumV23
    from sepsiswatch_astrarium_v23 import SepsisWatchAstrariumV23
    from guardian_angel_meta_supervisor import GuardianAngelMetaSupervisor, _organ_vec

    global _SHARD_UNITS
    _SHARD_UNITS = {}
    ready = []
    for name, cfg in shard_specs:
        nw = NightWatchAstrariumV23(rg_factor=cfg["nw_rg"])
        hw = HeartWatchAstrariumV23(rg_factor=cfg["hw_rg"])
        bw = BreathWatchAstrariumV23(rg_factor=cfg["bw_rg"])
        sw = SepsisWatchAstrariumV23(rg_factor=1)
        meta = GuardianAngelMetaSupervisor()

        nw.lock_baseline([f["neuro"] for f in base_frames])
        hw.lock_baseline([f["card"] for f in base_frames])
        bw.lock_baseline([f["resp"] for f in base_frames])
        sw.lock_baseline([f["hemo"] for f in base_frames])

        unit = {"nw": nw, "hw": hw, "bw": bw, "sw": sw, "meta": meta, "cfg": cfg}
        cal_vecs = [_step_t1(unit, f, f"{name}_cal_{k}", adapt_allowed=False) for k, f in enumerate(base_frames)]
        meta_cal = [_pack_meta([cal_vecs[i], cal_vecs[(i + 1) % len(cal_vecs)]], seed=i) for i in range(3)]
        meta.lock_meta_baseline(meta_cal)
        meta.lock_organ_integrity_baselines(
            {"cardiac": [f["card"] for f in base_frames], "resp": [f["resp"] for f in base_frames]},
            channel_names={"cardiac": ["ECG_II", "ECG_V"], "resp": ["FLOW", "EFFORT", "SpO2"]},
        )
        _SHARD_UNITS[name] = unit
        ready.append(name)
    return ready


def _step_t1(unit, frame, label, adapt_allowed=True):
    from guardian_angel_meta_supervisor import _organ_vec
    rn = unit["nw"].step(frame["neuro"], label=label)
    rc = unit["hw"].step(frame["card"], label=label)
    rb = unit["bw"].step(frame["resp"], label=label)
    rs = unit["sw"].step(frame["hemo"], label=label)

    alpha = unit["cfg"]["adapt_alpha"]
    if adapt_allowed and alpha > 0.0:
        if rb["unified_z"] < 2.4 and unit["bw"]._home_med is not None:
            unit["bw"]._home_med = (1.0 - alpha) * unit["bw"]._home_med + alpha * np.median(frame["resp"], axis=0)
        if rs["unified_z"] < 2.4 and unit["sw"]._home_med is not None:
            unit["sw"]._home_med = (1.0 - alpha) * unit["sw"]._home_med + alpha * np.median(frame["hemo"], axis=0)

    return {
        "neuro_vec": _organ_vec(rn), "resp_vec": _organ_vec(rb),
        "card_vec":  _organ_vec(rc), "hemo_vec": _organ_vec(rs),
        "neuro": float(rn["unified_z"]), "card": float(rc["unified_z"]),
        "resp": float(rb["unified_z"]), "hemo": float(rs["unified_z"]),
        "guardrails": int(sum(1 for r in (rn, rc, rb, rs) if r["tier"] == "ARTIFACT_GUARDRAIL")),
    }


def _pack_meta(t1_list, seed=0):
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


def _step_shard_stage(stage_name, stage_frames, seed, adapt_allowed):
    out = {}
    for name, unit in _SHARD_UNITS.items():
        t1_seq = [_step_t1(unit, f, f"{name}_{stage_name}_{k}", adapt_allowed=adapt_allowed) for k, f in enumerate(stage_frames)]
        rm = unit["meta"].step_meta(_pack_meta(t1_seq, seed=seed), label=f"{name}_{stage_name}", raw_organs={"cardiac": stage_frames[-1]["card"], "resp": stage_frames[-1]["resp"]})
        last = t1_seq[-1]
        out[name] = {
            "t1_neuro": round(last["neuro"], 2), "t1_card": round(last["card"], 2),
            "t1_resp":  round(last["resp"], 2),  "t1_hemo": round(last["hemo"], 2),
            "guardrails": last["guardrails"],
            "meta_uz": round(float(rm["meta_unified_z"]), 2),
            "meta_tier": rm["meta_tier"],
            "meta_leader": rm["leading_organ"],
            "family": unit["cfg"]["family"],
            "lead_inversions": rm.get("organ_lead_inversions", {}),
            "flatlines": rm.get("organ_flatlines", {}),
            "event_natures": rm.get("organ_event_natures", {}),
            "top_channels": rm.get("organ_top_channels", {}),
            "fast_surge_z": rm.get("fast_surge_z", 0.0),
        }
    return out


def council_arbiter_12(res_map: dict) -> dict:
    """
    Outlier-tolerant 12-Angel Collaborative Council:
      - Uses trimmed mean (dropping highest & lowest Angel) + >= 7/12 majority voting
      - Broadcasts live adapt_allowed directive to all 12 Angels for the next stage
    """
    rs = list(res_map.values())
    N = len(rs)
    vals = sorted(r["meta_uz"] for r in rs)
    trimmed_t2 = float(np.mean(vals[1:-1])) if N >= 4 else float(np.mean(vals))
    med_t2 = float(np.median(vals))
    t2_act = sum(1 for v in vals if v >= 1.6)
    t2_hi = sum(1 for v in vals if v >= 3.0)
    gr_votes = sum(1 for r in rs if r["guardrails"] > 0)
    inv_votes = sum(1 for r in rs if r.get("lead_inversions"))
    flat_votes = sum(1 for r in rs if r.get("flatlines"))
    maj = (N // 2) + 1  # 7/12

    # Organ-agnostic Multi-Scale Focal Isolation / Rescue across all 4 organs (Neuro, Card, Resp, Hemo)
    clean_focal_angels = []
    focal_organs = []
    for nm, r in res_map.items():
        if r["guardrails"] == 0:
            vals = sorted([("Neuro", r["t1_neuro"]), ("Card", r["t1_card"]), ("Resp", r["t1_resp"]), ("Hemo", r["t1_hemo"])], key=lambda kv: -kv[1])
            if vals[0][1] >= 2.2 and vals[1][1] < 1.6:
                clean_focal_angels.append(nm)
                focal_organs.append(vals[0][0])
    focal_organ_name = max(set(focal_organs), key=focal_organs.count) if focal_organs else "Organ"
    focal_rescue = (t2_act < 3 and gr_votes >= 3 and len(clean_focal_angels) >= 3)

    # Generalized 2-organ coupled rebound catch: >= 7/12 Angels see any 2+ organs >= 2.5 with trimmed T2 >= 1.35
    def _two_organs_active(r):
        s = sorted([r["t1_neuro"], r["t1_card"], r["t1_resp"], r["t1_hemo"]], reverse=True)
        return s[1] >= 2.5

    rebound_votes = sum(1 for r in rs if _two_organs_active(r))
    rebound_catch = (rebound_votes >= maj and trimmed_t2 >= 1.35)

    # Live collaborative control signal broadcast to all 12 Angels for next stage
    broadcast = "ALLOW_ADAPT"
    if t2_hi >= maj:
        verdict = f"COUNCIL_SYSTEMIC_CRISIS ({t2_hi}/12 HIGH)"
        broadcast = "CRISIS_LOCK (FREEZE_ADAPT)"
    elif t2_act >= maj:
        verdict = f"COUNCIL_SYSTEMIC_ELEVATED ({t2_act}/12 ACTIVE)"
        broadcast = "CRISIS_LOCK (FREEZE_ADAPT)"
    elif focal_rescue:
        verdict = f"COUNCIL_FOCAL_RESCUE ({len(clean_focal_angels)}/12 clean {focal_organ_name} vs {gr_votes}/12 muted)"
        broadcast = "FOCAL_ISOLATION (KEEP_SYSTEMIC_CALM)"
    elif flat_votes >= maj and t2_act < 3:
        verdict = f"COUNCIL_LEAD_OFF_FLATLINE ({flat_votes}/12 Lead-Off Consensus)"
        broadcast = "SENSOR_INTEGRITY_GUARD (FREEZE_ADAPT)"
    elif gr_votes >= maj and t2_act < 3:
        verdict = f"COUNCIL_ARTIFACT_VETO ({gr_votes}/12 Core Guardrail Consensus)"
        broadcast = "ARTIFACT_VETO (FREEZE_ADAPT)"
    elif rebound_catch:
        verdict = f"COUNCIL_REBOUND_WATCH ({rebound_votes}/12 Multi-Organ Rebound)"
        broadcast = "REBOUND_WATCH (FREEZE_ADAPT)"
    elif inv_votes >= maj:
        _pure_v = sum(1 for r in rs if "PURE_POLARITY_FLIP" in r.get("event_natures", {}).values())
        _mixed_v = sum(1 for r in rs if "MIXED_FLIP_AND_REGIME" in r.get("event_natures", {}).values())
        if _mixed_v >= 3:
            verdict = f"COUNCIL_MIXED_FLIP_AND_REGIME ({_mixed_v}/12 Flip + Real Shift)"
        elif _pure_v >= maj:
            verdict = f"COUNCIL_PURE_LEAD_INVERSION ({_pure_v}/12 Pure Lead-Flip Consensus)"
        else:
            verdict = f"COUNCIL_LEAD_INVERSION_ALERT ({inv_votes}/12 Silent Lead-Flip Consensus)"
        broadcast = "SENSOR_INTEGRITY_GUARD (FREEZE_ADAPT)"
    else:
        verdict = f"COUNCIL_CALM ({t2_act}/12 T2 active)"
        broadcast = "ALLOW_ADAPT"

    return {
        "verdict": verdict,
        "broadcast": broadcast,
        "adapt_next": broadcast == "ALLOW_ADAPT",
        "trimmed_t2": round(trimmed_t2, 2),
        "med_t2": round(med_t2, 2),
        "t2_act": t2_act,
        "gr_votes": gr_votes,
        "inv_votes": inv_votes,
        "flat_votes": flat_votes,
        "pure_flip_votes": sum(1 for r in rs if "PURE_POLARITY_FLIP" in r.get("event_natures", {}).values()),
        "mixed_flip_votes": sum(1 for r in rs if "MIXED_FLIP_AND_REGIME" in r.get("event_natures", {}).values()),
    }


def run_12_angel_council():
    t0 = time.time()
    n_workers = min(4, os.cpu_count() or 2)
    print(f"=== ONE 12-ANGEL FULLY COLLABORATIVE BATCH (5,040 LIVE CLOCKS | {n_workers} PERSISTENT SHARDS) ===", flush=True)

    # 12 well-conditioned orthogonal Angels (ALL respect >= 30 Hz ECG QRS floor: hw_rg <= 2)
    angels_12 = [
        # Family A: Static Home-Anchored (3)
        ("GA-01_StaticFine",     {"family": "Static",    "nw_rg": 1, "hw_rg": 2, "bw_rg": 1, "adapt_alpha": 0.00}),
        ("GA-02_StaticMed",      {"family": "Static",    "nw_rg": 2, "hw_rg": 2, "bw_rg": 2, "adapt_alpha": 0.00}),
        ("GA-03_StaticCoarse",   {"family": "Static",    "nw_rg": 2, "hw_rg": 2, "bw_rg": 4, "adapt_alpha": 0.00}),
        # Family B: Causal Slow-Adaptive (3)
        ("GA-04_AdaptGentle",    {"family": "Adaptive",  "nw_rg": 1, "hw_rg": 2, "bw_rg": 1, "adapt_alpha": 0.12}),
        ("GA-05_AdaptMid",       {"family": "Adaptive",  "nw_rg": 1, "hw_rg": 2, "bw_rg": 1, "adapt_alpha": 0.22}),
        ("GA-06_AdaptBalanced",  {"family": "Adaptive",  "nw_rg": 2, "hw_rg": 2, "bw_rg": 1, "adapt_alpha": 0.18}),
        # Family C: Multi-Scale Hybrids (3)
        ("GA-07_Hybrid2xG",      {"family": "Hybrid",    "nw_rg": 2, "hw_rg": 2, "bw_rg": 2, "adapt_alpha": 0.12}),
        ("GA-08_Hybrid4xG",      {"family": "Hybrid",    "nw_rg": 2, "hw_rg": 2, "bw_rg": 4, "adapt_alpha": 0.15}),
        ("GA-09_Hybrid4xM",      {"family": "Hybrid",    "nw_rg": 2, "hw_rg": 2, "bw_rg": 4, "adapt_alpha": 0.25}),
        # Family D: Asymmetric / Fast-Guard Specialists (3)
        ("GA-10_FastECGCoarse",  {"family": "Asym",      "nw_rg": 1, "hw_rg": 1, "bw_rg": 4, "adapt_alpha": 0.10}),
        ("GA-11_CoarseEEGFast",  {"family": "Asym",      "nw_rg": 2, "hw_rg": 2, "bw_rg": 1, "adapt_alpha": 0.10}),
        ("GA-12_FastECGHybrid",  {"family": "Asym",      "nw_rg": 2, "hw_rg": 1, "bw_rg": 2, "adapt_alpha": 0.12}),
    ]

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
    # Stage 8: Silent 1-Lead ECG Polarity Inversion (previously invisible to magnitude-only T2!)
    s8_frames = []
    for _ in range(2):
        f8 = gen_organ_frame(rng, "calm", 0.0)
        f8["card"] = f8["card"].copy()
        f8["card"][:, 0] *= -1.0
        s8_frames.append(f8)
    stage_batches.append(("8_Silent_ECG_Flip", s8_frames))
    # Stage 9: Sudden Cardiac ECG Lead-Off Flatline
    s9_frames = []
    for _ in range(2):
        f9 = gen_organ_frame(rng, "calm", 0.0)
        f9["card"] = f9["card"].copy()
        f9["card"][:, 0] = f9["card"][0, 0]
        s9_frames.append(f9)
    stage_batches.append(("9_ECG_Lead_Off", s9_frames))

    # Split 12 Angels across persistent worker shards (each shard stays alive for the whole batch)
    shards = [angels_12[i::n_workers] for i in range(n_workers)]
    executors = [concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) for _ in range(n_workers)]
    try:
        # Phase 1: Calibrate all 12 Angels simultaneously (5,040 clocks)
        futs = [ex.submit(_init_shard, sh, base_frames) for ex, sh in zip(executors, shards)]
        ready_names = []
        for f in futs:
            ready_names.extend(f.result())
        print(f"All {len(ready_names)} Guardian Angels calibrated simultaneously (5,040 clocks) in {time.time() - t0:.1f}s\n", flush=True)

        # Phase 2: Live stage-by-stage collaborative execution with real cross-unit feedback
        adapt_allowed = True
        stage_summaries = {}
        for s_i, (sname, stage_frames) in enumerate(stage_batches):
            sfuts = [ex.submit(_step_shard_stage, sname, stage_frames, 100 + s_i, adapt_allowed) for ex in executors]
            res_map = {}
            for f in sfuts:
                res_map.update(f.result())

            council = council_arbiter_12(res_map)
            stage_summaries[sname] = council

            # Family-level averages for crisp live telemetry
            fam_str = []
            for fam in ("Static", "Adaptive", "Hybrid", "Asym"):
                fvals = [r["meta_uz"] for r in res_map.values() if r["family"] == fam]
                fam_str.append(f"{fam}={np.mean(fvals):.2f}")

            print(
                f"STAGE {sname:<17s} | in_adapt={str(adapt_allowed):<5s} | "
                f"TrimT2={council['trimmed_t2']:5.2f} MedT2={council['med_t2']:5.2f} "
                f"| T2>=1.6: {council['t2_act']:2d}/12 | GR: {council['gr_votes']:2d}/12 "
                f"| [{' '.join(fam_str)}]",
                flush=True,
            )
            print(f"   >> VERDICT: {council['verdict']}  ==>  BROADCAST TO 12 ANGELS: {council['broadcast']}\n", flush=True)

            # Live feedback loop: Council broadcast governs next stage's adaptation across all 12 Angels
            adapt_allowed = council["adapt_next"]

        # Final 7/7 Verification & SNR Summary
        checks = {
            "1_Calm_Baseline":   stage_summaries["1_Calm_Baseline"]["verdict"].startswith("COUNCIL_CALM"),
            "2_Benign_Drift":    stage_summaries["2_Benign_Drift"]["verdict"].startswith("COUNCIL_CALM"),
            "3_Artifact_Storm":  stage_summaries["3_Artifact_Storm"]["verdict"].startswith("COUNCIL_ARTIFACT_VETO"),
            "4_Isolated_Neuro":  stage_summaries["4_Isolated_Neuro"]["verdict"].startswith("COUNCIL_FOCAL_RESCUE"),
            "5_Silent_Creep":    stage_summaries["5_Silent_Creep"]["verdict"].startswith("COUNCIL_SYSTEMIC_"),
            "6_Acute_Storm":     stage_summaries["6_Acute_Storm"]["verdict"].startswith("COUNCIL_SYSTEMIC_"),
            "7_Rebound_Cheyne":  stage_summaries["7_Rebound_Cheyne"]["verdict"].startswith(("COUNCIL_REBOUND_", "COUNCIL_SYSTEMIC_")),
            "8_Silent_ECG_Flip": stage_summaries["8_Silent_ECG_Flip"]["verdict"].startswith("COUNCIL_LEAD_INVERSION_ALERT"),
            "9_ECG_Lead_Off":    stage_summaries["9_ECG_Lead_Off"]["verdict"].startswith("COUNCIL_LEAD_OFF_FLATLINE"),
        }
        crisis_t2 = 0.5 * (stage_summaries["5_Silent_Creep"]["trimmed_t2"] + stage_summaries["6_Acute_Storm"]["trimmed_t2"])
        benign_t2 = (
            stage_summaries["1_Calm_Baseline"]["trimmed_t2"]
            + stage_summaries["2_Benign_Drift"]["trimmed_t2"]
            + stage_summaries["3_Artifact_Storm"]["trimmed_t2"]
        ) / 3.0
        snr = crisis_t2 / max(benign_t2, 1e-6)
        print(f"=== 12-ANGEL COLLABORATIVE COUNCIL FINAL SCORE: {sum(checks.values())}/9 | Trimmed Crisis={crisis_t2:.2f} vs Benign={benign_t2:.2f} | SNR={snr:.1f}x ===")
        print(f"Total 12-Angel (5,040-Clock) Live Collaborative Batch finished in {time.time() - t0:.1f}s")
    finally:
        for ex in executors:
            ex.shutdown(wait=True)


if __name__ == "__main__":
    run_12_angel_council()
