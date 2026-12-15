#!/usr/bin/env python3
"""
GUARDIAN-ANGEL v1.0.0 — 3-UNIT TANDEM SQUAD ADVERSARIAL GAUNTLET (1,260 CLOCKS)

Runs 3 complete 2-Tier Guardian-Angel v1.0.0 units (each 420 clocks: Night-Watch,
Heart-Watch, Breath-Watch, Sepsis-Watch + Tier-2 Meta-Astrarium v2.3.0) in parallel
against the exact same 7-stage adversarial multi-organ gauntlet, using three
complementary mathematical stances:
  1. GA-Alpha (Static Home-Anchored)   : Never drifts its reference — catches slow silent creep.
  2. GA-Beta  (Causal Slow-Adaptive)   : Adapts home median only on quiet frames — rejects benign drift.
  3. GA-Gamma (Multi-Scale Coarse)     : 2x coarser temporal lens — highlights periodic oscillations.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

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

from nightwatch_astrarium_v23 import NightWatchAstrariumV23
from heartwatch_astrarium_v23 import HeartWatchAstrariumV23
from breathwatch_astrarium_v23 import BreathWatchAstrariumV23
from sepsiswatch_astrarium_v23 import SepsisWatchAstrariumV23
from guardian_angel_meta_supervisor import GuardianAngelMetaSupervisor, _organ_vec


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
        # Benign sleep-stage / posture shift: mild slow resting HR/RR/SpO2 shift, zero pathology
        eeg += 0.2 * np.sin(2 * np.pi * 3.5 * t_eeg)[:, None]
        resp[:, 0] *= 0.88
        resp[:, 1] *= 0.90
    elif stage == "artifact_storm":
        # Simultaneous electrode DC pop on ECG + single-channel flatline dropout on EEG
        ecg[256:, :] += 28.0
        eeg[:, 0] = 0.0
    elif stage == "isolated_neuro":
        # Localized focal seizure on Left Frontal/Temporal (+X) ONLY
        sz = 2.6 * np.sin(2 * np.pi * 5.5 * t_eeg) * np.exp(0.25 * t_eeg)
        for ch in (0, 2, 4, 6):
            eeg[:, ch] += sz
    elif stage == "silent_creep":
        # Insidious pre-shock sepsis + mild hypoxia drift
        icu[:, 0] += 14.0
        icu[:, 1] -= 11.0
        icu[:, 2] += 5.0
        icu[:, 3] -= 3.5
        icu[:, 4] += 0.7
        resp[:, 2] -= 3.5
        resp[:, 0] *= 0.75
        resp[:, 1] += 0.35 * np.sin(2 * np.pi * 0.35 * t_resp)
    elif stage == "acute_storm":
        # Violent 3-organ failure: ECG arrhythmia + Obstructive apnea paradox + Shock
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
        # Periodic Cheyne-Stokes waxing-waning respiration + hemodynamic oscillation
        env = 0.5 * (1.0 + np.sin(2 * np.pi * 0.045 * t_resp - np.pi / 2))
        resp[:, 0] = env * np.sin(2 * np.pi * 0.28 * t_resp)
        resp[:, 1] = env * np.sin(2 * np.pi * 0.28 * t_resp - 0.1)
        resp[:, 2] = 95.5 - 3.5 * (1.0 - env)
        icu[:, 2] += 4.0 * np.sin(2 * np.pi * 0.045 * t_icu)
        icu[:, 3] -= 3.0 * (1.0 - 0.5 * (1.0 + np.sin(2 * np.pi * 0.045 * t_icu)))
    return {"neuro": eeg, "card": ecg, "resp": resp, "hemo": icu}


class GuardianAngelUnit:
    """One complete 2-Tier Guardian-Angel v1.0.0 unit (420 clocks) with a configurable stance."""

    def __init__(self, name: str, stance: str = "static"):
        self.name = name
        self.stance = stance
        self.nw = NightWatchAstrariumV23(rg_factor=2 if stance == "multiscale" else 1)
        self.hw = HeartWatchAstrariumV23(rg_factor=2)
        self.bw = BreathWatchAstrariumV23(rg_factor=2 if stance == "multiscale" else 1)
        self.sw = SepsisWatchAstrariumV23(rg_factor=1)
        self.meta = GuardianAngelMetaSupervisor()

    def calibrate(self, base_frames: list):
        self.nw.lock_baseline([f["neuro"] for f in base_frames])
        self.hw.lock_baseline([f["card"] for f in base_frames])
        self.bw.lock_baseline([f["resp"] for f in base_frames])
        self.sw.lock_baseline([f["hemo"] for f in base_frames])
        # Step each base frame once to get real calm Tier-1 telemetry vectors for Tier-2 LOO calibration
        cal_vecs = [self._step_tier1(f, f"{self.name}_cal_{k}", adapt=False) for k, f in enumerate(base_frames)]
        meta_cal = [self._pack_meta([cal_vecs[i], cal_vecs[(i + 1) % len(cal_vecs)]], seed=i) for i in range(3)]
        self.meta.lock_meta_baseline(meta_cal)

    def _step_tier1(self, frame: dict, label: str, adapt: bool = True) -> dict:
        rn = self.nw.step(frame["neuro"], label=label)
        rc = self.hw.step(frame["card"], label=label)
        rb = self.bw.step(frame["resp"], label=label)
        rs = self.sw.step(frame["hemo"], label=label)

        # GA-Beta ("adaptive"): gently track slow home-median drift ONLY on quiet/mild frames
        if adapt and self.stance == "adaptive":
            alpha = 0.25
            if rb["unified_z"] < 2.2 and self.bw._home_med is not None:
                self.bw._home_med = (1.0 - alpha) * self.bw._home_med + alpha * np.median(frame["resp"], axis=0)
            if rs["unified_z"] < 2.2 and self.sw._home_med is not None:
                self.sw._home_med = (1.0 - alpha) * self.sw._home_med + alpha * np.median(frame["hemo"], axis=0)

        return {
            "neuro_vec": _organ_vec(rn), "resp_vec": _organ_vec(rb),
            "card_vec":  _organ_vec(rc), "hemo_vec": _organ_vec(rs),
            "neuro": rn["unified_z"], "card": rc["unified_z"],
            "resp": rb["unified_z"], "hemo": rs["unified_z"],
            "guardrails": sum(1 for r in (rn, rc, rb, rs) if r["tier"] == "ARTIFACT_GUARDRAIL"),
        }

    @staticmethod
    def _pack_meta(t1_list: list, seed: int = 0) -> dict:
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

    def eval_stage(self, stage_frames: list, stage_name: str, seed: int) -> dict:
        t1_seq = [self._step_tier1(f, label=f"{self.name}_{stage_name}_{k}") for k, f in enumerate(stage_frames)]
        hist = self._pack_meta(t1_seq, seed=seed)
        rm = self.meta.step_meta(hist, label=f"{self.name}_{stage_name}")
        last = t1_seq[-1]
        return {
            "t1_neuro": round(last["neuro"], 2), "t1_card": round(last["card"], 2),
            "t1_resp":  round(last["resp"], 2),  "t1_hemo": round(last["hemo"], 2),
            "guardrails": last["guardrails"],
            "meta_tier": rm["meta_tier"],
            "meta_uz": round(rm["meta_unified_z"], 2),
            "meta_tau": round(rm["meta_fleet_tau"], 2),
            "meta_leader": rm["leading_organ"],
        }


def run_gauntlet():
    t0 = time.time()
    print("=== 3-UNIT GUARDIAN-ANGEL v1.0.0 TANDEM SQUAD GAUNTLET (1,260 CLOCKS TOTAL) ===", flush=True)
    rng = np.random.default_rng(2026)
    base_frames = [gen_organ_frame(rng, "calm", 0.0) for _ in range(3)]

    squad = [
        GuardianAngelUnit("GA-Alpha(Static)",     "static"),
        GuardianAngelUnit("GA-Beta(Adaptive)",    "adaptive"),
        GuardianAngelUnit("GA-Gamma(MultiScale)", "multiscale"),
    ]
    for u in squad:
        u.calibrate(base_frames)
    print(f"All 3 Guardian-Angel units calibrated (1,260 clocks live) in {time.time() - t0:.1f}s\n", flush=True)

    gauntlet = [
        ("1_Calm_Baseline",   "calm",           0.0),
        ("2_Benign_Drift",    "benign_drift",   1.5),
        ("3_Artifact_Storm",  "artifact_storm", 0.0),
        ("4_Isolated_Neuro",  "isolated_neuro", 0.0),
        ("5_Silent_Creep",    "silent_creep",   0.0),
        ("6_Acute_Storm",     "acute_storm",    0.0),
        ("7_Rebound_Cheyne",  "rebound_cheyne", 0.0),
    ]

    for s_i, (sname, skey, dramt) in enumerate(gauntlet):
        stage_frames = [gen_organ_frame(rng, skey, dramt * (k + 1) / 2.0) for k in range(2)]
        print(f"--- STAGE {sname} ---", flush=True)
        res_map = {}
        for u in squad:
            r = u.eval_stage(stage_frames, sname, seed=100 + s_i)
            res_map[u.name] = r
            print(
                f"  {u.name:<22s} | T1[N={r['t1_neuro']:5.2f} C={r['t1_card']:5.2f} R={r['t1_resp']:5.2f} H={r['t1_hemo']:5.2f} GR={r['guardrails']}] "
                f"-> T2 {r['meta_tier']:<8s} uz={r['meta_uz']:5.2f} tau={r['meta_tau']:+5.2f} | {r['meta_leader']}",
                flush=True,
            )
        t2_active = [nm for nm, r in res_map.items() if r["meta_uz"] >= 1.6]
        t1_max = {nm: max(r["t1_neuro"], r["t1_card"], r["t1_resp"], r["t1_hemo"]) for nm, r in res_map.items()}
        print(f"  >> SQUAD CONSENSUS: {len(t2_active)}/3 T2-Active ({t2_active}) | Max-T1 spread: {min(t1_max.values()):.2f}..{max(t1_max.values()):.2f}\n", flush=True)

    print(f"3-UNIT TANDEM SQUAD GAUNTLET COMPLETED in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_gauntlet()
