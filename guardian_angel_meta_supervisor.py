#!/usr/bin/env python3
"""
================================================================================
GUARDIAN-ANGEL META-SUPERVISOR × ASTRARIUM v2.3.0 (HIERARCHICAL 84-CLOCK CONSTELLATION)
Zero-Training, Pure-Math Cross-Organ Supervisory Monitor
Authors: Christopher Daniel Kelley, Soren, & Kestrel

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
Do NOT use for clinical diagnosis, ICU triage, or patient care without formal
clinical validation and regulatory approval (FDA / CE).

ARCHITECTURE (2-Tier Hierarchical Astrarium):
  Tier 1 (Organ Monitors — 4 × 84 = 336 Clocks running simultaneously):
    - Night-Watch v0.4  (Neuro / 10-20 EEG)
    - Breath-Watch v0.1 (Respiratory / Airflow-Effort-SpO2)
    - Heart-Watch v0.2  (Cardiac / 2-Lead ECG)
    - Sepsis-Watch v0.1 (Hemodynamic / HR-MAP-RR-SpO2-Temp)

  Tier 2 (Meta-Astrarium v2.3.0 — 84 Clocks watching all 4 organ telemetry streams):
    Core = Cross-organ consensus (mean_uz, max_uz, mean_tau, mean_R)
    +X   = Neuro telemetry (Night-Watch)
    -X   = Respiratory telemetry (Breath-Watch)
    +Y   = Cardiac telemetry (Heart-Watch)
    -Y   = Hemodynamic telemetry (Sepsis-Watch)
    +Z   = Cross-organ time-arrow coupling (4 organ fleet_taus)
    -Z   = Cross-organ departure spread & pairwise products

Tests head-to-head: isolated individual organ monitors vs. the Meta-Astrarium
watching all organs simultaneously across (1) calm homeostasis, (2) isolated
single-organ focal event, and (3) subtle coupled multi-organ pre-shock cascade.
================================================================================
"""

import argparse
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from guardian_angel_paths import ensure_engine_paths
ensure_engine_paths()

from astrarium_v2 import AstrariumV2
from guardian_angel_astrarium_v23 import compute_unified_severity
from nightwatch_astrarium_v23 import NightWatchAstrariumV23
from heartwatch_astrarium_v23 import HeartWatchAstrariumV23, _sim_sinus
from breathwatch_astrarium_v23 import BreathWatchAstrariumV23, _sim_breathing
from sepsiswatch_astrarium_v23 import SepsisWatchAstrariumV23, _sim_icu_vitals


def _organ_vec(out: dict) -> np.ndarray:
    """Extract a synchronized 4-feature telemetry vector from any unified Guardian-Angel monitor."""
    return np.array([
        float(out.get("unified_z", 0.0)),
        float(out.get("v23_fleet_R", 0.0)),
        float(out.get("v23_fleet_tau", 0.0)),
        float(out.get("v23_fa_drop", out.get("v23_dipole_norm", 0.0))),
    ], dtype=np.float64)


def map_organ_telemetry_to_meta_hepta(hist: dict) -> dict:
    """
    Mount synchronized T-row organ-monitor telemetry histories (T >= 128 for full face)
    onto the Tier-2 Meta-Astrarium 7-Sphere Centered Octahedron.
    """
    neuro = np.asarray(hist["neuro"], dtype=np.float64)    # (T, 4)
    resp = np.asarray(hist["resp"], dtype=np.float64)      # (T, 4)
    card = np.asarray(hist["cardiac"], dtype=np.float64)   # (T, 4)
    hemo = np.asarray(hist["hemo"], dtype=np.float64)      # (T, 4)

    uz_stack = np.column_stack([neuro[:, 0], resp[:, 0], card[:, 0], hemo[:, 0]])
    R_stack = np.column_stack([neuro[:, 1], resp[:, 1], card[:, 1], hemo[:, 1]])
    tau_stack = np.column_stack([neuro[:, 2], resp[:, 2], card[:, 2], hemo[:, 2]])

    core = np.column_stack([
        np.mean(uz_stack, axis=1),
        np.max(uz_stack, axis=1),
        np.mean(tau_stack, axis=1),
        np.mean(R_stack, axis=1),
    ])
    spread = np.column_stack([
        np.std(uz_stack, axis=1),
        card[:, 0] * resp[:, 0],
        hemo[:, 0] * card[:, 0],
        hemo[:, 0] * resp[:, 0],
    ])
    return {
        "Core": core,
        "+X":   neuro,
        "-X":   resp,
        "+Y":   card,
        "-Y":   hemo,
        "+Z":   tau_stack,
        "-Z":   spread,
    }


class GuardianAngelMetaSupervisor:
    """
    Tier-2 Meta-Astrarium v2.3.0 watching live synchronized telemetry from
    Night-Watch (Neuro), Breath-Watch (Respiratory), Heart-Watch (Cardiac),
    and Sepsis-Watch (Hemodynamics) simultaneously.
    """

    @staticmethod
    def to_v4_member_frame(hist: dict, seed: int = 0) -> np.ndarray:
        """Export Tier-2 Meta-Supervisor telemetry history as a v4 Helic (12, 7, 128, 2) member tensor."""
        from guardian_angel_v4_helic import to_v4_member_frame as _to_v4
        mat = np.column_stack([
            np.asarray(hist["neuro"], dtype=np.float64)[:, 0],
            np.asarray(hist["resp"], dtype=np.float64)[:, 0],
            np.asarray(hist["cardiac"], dtype=np.float64)[:, 0],
            np.asarray(hist["hemo"], dtype=np.float64)[:, 0],
        ])
        return _to_v4(mat, modality="generic", seed=seed)

    def __init__(self):
        self.meta_v2 = AstrariumV2()
        self._base_stats = {}
        self._consec = 0
        self._step_idx = 0

    def lock_meta_baseline(self, calm_histories: list) -> dict:
        if len(calm_histories) < 3:
            raise ValueError("Provide at least 3 calm multi-organ telemetry windows (T >= 128 rows each).")
        maps = [map_organ_telemetry_to_meta_hepta(h) for h in calm_histories]
        info = self.meta_v2.set_baselines({k: [m[k] for m in maps] for k in self.meta_v2.sphere_names})

        # Unbiased LOO calibration on calm multi-organ histories
        loo_rows = []
        M = len(maps)
        for i in range(M):
            v_loo = AstrariumV2()
            others = [maps[j] for j in range(M) if j != i]
            v_loo.set_baselines({k: [m[k] for m in others] for k in v_loo.sphere_names})
            r = v_loo.step(maps[i], label=f"meta_loo_{i}")
            loo_rows.append(self._extract_raw(r))

        # Also record calm baseline 2nd-highest Tier-1 organ severity (home-anchored multi-organ consensus floor)
        s2_cal = []
        for h in calm_histories:
            org_meds = sorted([float(np.median(np.asarray(h[k], dtype=np.float64)[:, 0])) for k in ("neuro", "resp", "cardiac", "hemo")], reverse=True)
            s2_cal.append(org_meds[1])
        self._base_s2_med = float(np.median(s2_cal))
        self._base_s2_mad = float(np.median(np.abs(np.array(s2_cal) - self._base_s2_med))) + 1.0

        floors = {"fa_drop": 0.06, "fleet_R": 0.35, "abs_tau": 0.35}
        self._base_stats = {}
        for k, fl in floors.items():
            vals = np.array([row[k] for row in loo_rows], dtype=np.float64)
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) + fl
            self._base_stats[k] = (med, mad)

        self.meta_v2.reset_causal_state()
        self._consec = 0
        self._step_idx = 0
        return info

    @staticmethod
    def _extract_raw(r2: dict) -> dict:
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

    def step_meta(self, hist: dict, label: str = "") -> dict:
        hmap = map_organ_telemetry_to_meta_hepta(hist)
        r2 = self.meta_v2.step(hmap, label=label, reuse_last_as_past=(self._step_idx > 0))
        self._step_idx += 1

        gs = r2["grand_outer_shell"]
        tf = gs["time_field"]
        hg = gs["hepta_geometry"]
        st = gs["spatial_topology"]
        raw = self._extract_raw(r2)
        guardrails = list(gs.get("guardrail_alerts") or [])
        core_gr = [a for a in guardrails if a.startswith("Core:") and ("Flatline" in a)]

        def _z(key):
            med, mad = self._base_stats.get(key, (0.0, 1.0))
            return (raw[key] - med) / (mad * 1.4826 + 1e-6)

        # Home-anchored 2nd-highest organ severity: stays ~0 on isolated single-organ events,
        # fires immediately when 2+ organs simultaneously depart (even on flat sustained shock plateaus).
        org_meds = sorted([float(np.median(np.asarray(hist[k], dtype=np.float64)[:, 0])) for k in ("neuro", "resp", "cardiac", "hemo")], reverse=True)
        s2_z = max(0.0, (org_meds[1] - getattr(self, "_base_s2_med", 0.5) - 1.1) / (getattr(self, "_base_s2_mad", 1.0) * 1.4826))

        # Cross-organ time-arrow coherence: fires only when >= 2 organs simultaneously reverse time-arrow (median tau < -0.5)
        org_taus = sorted([float(np.median(np.asarray(hist[k], dtype=np.float64)[:, 2])) for k in ("neuro", "resp", "cardiac", "hemo")])
        neg_tau_2nd = max(0.0, -org_taus[1] - 0.65) / 0.50

        sev = compute_unified_severity(
            {
                "time_arrow": _z("abs_tau"),
                "fleet_radius": _z("fleet_R"),
                "flow_alignment": _z("fa_drop"),
                "multi_organ_coupling": s2_z,
                "tau_coherence": neg_tau_2nd,
            },
            core_gr,
            self._consec,
        )
        self._consec = sev["consec_watch"]
        seat_to_organ = {"Core": "Systemic-Consensus", "+X": "Neuro", "-X": "Respiratory",
                         "+Y": "Cardiac", "-Y": "Hemodynamic", "+Z": "Time-Arrow-Sync", "-Z": "Cross-Organ-Spread"}
        leader_seat = st.get("most_divergent", "")
        return {
            "label": label,
            "meta_tier": sev["tier"],
            "meta_unified_z": sev["unified_z"],
            "meta_channels_fired": sev["channels_fired"],
            "meta_verdict": r2.get("grand_verdict", ""),
            "leading_organ": f"{seat_to_organ.get(leader_seat, leader_seat)} ({leader_seat})",
            "propagation_mode": hg.get("propagation_mode", ""),
            "common_mode_rejected": bool(hg.get("common_mode_rejected", False)),
            "meta_fleet_R": round(raw["fleet_R"], 3),
            "meta_fleet_tau": round(float(tf.get("fleet_tau") or 0.0), 3),
            "meta_fa_drop": round(raw["fa_drop"], 3),
        }


def run_live_experiment():
    t0 = time.time()
    print("=== GUARDIAN-ANGEL HIERARCHICAL META-SUPERVISOR × ASTRARIUM v2.3.0 (LIVE EXPERIMENT) ===")
    print("Tier 1: 4 Organ Monitors (336 Clocks) | Tier 2: Meta-Astrarium v2.3.0 (84 Clocks)\n", flush=True)
    rng = np.random.default_rng(777)

    # 1. Calibrate all 4 real Tier-1 organ monitors on synthetic calm baselines
    ch19 = [
        "EEG Fp1-REF", "EEG Fp2-REF", "EEG F3-REF", "EEG F4-REF", "EEG C3-REF",
        "EEG C4-REF", "EEG P3-REF", "EEG P4-REF", "EEG O1-REF", "EEG O2-REF",
        "EEG F7-REF", "EEG F8-REF", "EEG T3-REF", "EEG T4-REF", "EEG T5-REF",
        "EEG T6-REF", "EEG Fz-REF", "EEG Cz-REF", "EEG Pz-REF", "ECG EKG-REF",
    ]
    nw = NightWatchAstrariumV23(rg_factor=2)
    bw = BreathWatchAstrariumV23(rg_factor=1)
    hw = HeartWatchAstrariumV23(rg_factor=2)
    sw = SepsisWatchAstrariumV23(rg_factor=1)

    nw.lock_baseline([rng.normal(size=(512, 20)) for _ in range(3)], ch_names=ch19)
    bw.lock_baseline([_sim_breathing(256, rng) for _ in range(3)])
    hw.lock_baseline([_sim_sinus(512, rng) for _ in range(3)])
    sw.lock_baseline([_sim_icu_vitals(200, rng) for _ in range(3)])

    # Generate 160-step synchronized multi-organ telemetry streams using real Tier-1 baselines + micro-drift
    # (We anchor each regime's mean/std directly from real live Tier-1 step() calls so it runs fast & grounded!)
    r_nw_c = nw.step(rng.normal(size=(512, 20)), label="t1_nw_calm")
    r_bw_c = bw.step(_sim_breathing(256, rng), label="t1_bw_calm")
    r_hw_c = hw.step(_sim_sinus(512, rng), label="t1_hw_calm")
    r_sw_c = sw.step(_sim_icu_vitals(200, rng), label="t1_sw_calm")

    # Isolated Neuro focal spike (Tier 1)
    t_eeg = np.linspace(0, 4, 512)
    eeg_focal = rng.normal(size=(512, 20))
    for idx in (11, 13, 15):
        eeg_focal[:, idx] += 3.0 * np.sin(2 * np.pi * 5.0 * t_eeg)
    r_nw_f = nw.step(eeg_focal, label="t1_nw_focal")

    # Subtle sub-threshold multi-organ pre-shock drift (Tier 1 — mild individual signals!)
    ap_mild = _sim_breathing(256, rng)
    ap_mild[120:180, 0] *= 0.55
    ap_mild[140:, 2] -= np.linspace(0, 1.8, 116)
    r_bw_m = bw.step(ap_mild, label="t1_bw_mild")

    ecg_mild = _sim_sinus(512, rng, hr_hz=1.45)
    ecg_mild[:, 0] += 0.45 * np.sin(2 * np.pi * 4.5 * t_eeg)
    r_hw_m = hw.step(ecg_mild, label="t1_hw_mild")

    sep_mild = _sim_icu_vitals(200, rng)
    ramp = np.linspace(0, 1, 200)
    sep_mild[:, 0] += 9.0 * ramp
    sep_mild[:, 1] -= 6.0 * ramp
    sep_mild[:, 2] += 3.0 * ramp
    r_sw_m = sw.step(sep_mild, label="t1_sw_mild")

    print("[TIER 1 — INDIVIDUAL ORGAN MONITORS (LIVE SNAPSHOTS)]")
    print(f"  Calm Homeostasis       : Neuro={r_nw_c['unified_z']:.2f} ({r_nw_c['tier']}) | Resp={r_bw_c['unified_z']:.2f} ({r_bw_c['tier']}) | "
          f"Card={r_hw_c['unified_z']:.2f} ({r_hw_c['tier']}) | Hemo={r_sw_c['unified_z']:.2f} ({r_sw_c['tier']})")
    print(f"  Isolated Neuro Focal   : Neuro={r_nw_f['unified_z']:.2f} ({r_nw_f['tier']}, leader={r_nw_f['most_divergent_lobe']}) | others CALM")
    print(f"  Subtle Pre-Shock Drift : Neuro={r_nw_c['unified_z']:.2f} ({r_nw_c['tier']}) | Resp={r_bw_m['unified_z']:.2f} ({r_bw_m['tier']}) | "
          f"Card={r_hw_m['unified_z']:.2f} ({r_hw_m['tier']}) | Hemo={r_sw_m['unified_z']:.2f} ({r_sw_m['tier']})\n", flush=True)

    # Helper to build 160-row synchronized telemetry windows anchored on the real Tier-1 vectors
    base_v = {"neuro": _organ_vec(r_nw_c), "resp": _organ_vec(r_bw_c), "cardiac": _organ_vec(r_hw_c), "hemo": _organ_vec(r_sw_c)}

    def _make_hist(T=160, mode="calm"):
        t = np.linspace(0, 1, T)[:, None]
        h = {}
        for k, v0 in base_v.items():
            noise = rng.normal(0, [0.12, 0.25, 0.20, 0.04], size=(T, 4))
            h[k] = v0[None, :] + noise
        if mode == "isolated_neuro":
            dv = _organ_vec(r_nw_f) - base_v["neuro"]
            h["neuro"] += dv[None, :] * (0.3 + 0.7 * np.sin(np.pi * t))
        elif mode == "coupled_preshock":
            # Subtle correlated ramp across Resp + Cardiac + Hemo (each modest alone, coupled in time!)
            shared_wave = (t ** 1.3) * (1.0 + 0.25 * np.sin(8 * np.pi * t))
            h["resp"] += (_organ_vec(r_bw_m) - base_v["resp"])[None, :] * shared_wave
            h["cardiac"] += (_organ_vec(r_hw_m) - base_v["cardiac"])[None, :] * shared_wave
            h["hemo"] += (_organ_vec(r_sw_m) - base_v["hemo"])[None, :] * shared_wave
        return h

    meta = GuardianAngelMetaSupervisor()
    meta.lock_meta_baseline([_make_hist(160, "calm") for _ in range(3)])

    r_m_calm = meta.step_meta(_make_hist(160, "calm"), label="meta_calm")
    r_m_neuro = meta.step_meta(_make_hist(160, "isolated_neuro"), label="meta_isolated_neuro")
    r_m_shock = meta.step_meta(_make_hist(160, "coupled_preshock"), label="meta_coupled_preshock")

    print("[TIER 2 — META-ASTRARIUM v2.3.0 WATCHING ALL 4 ORGANS SIMULTANEOUSLY]")
    for r in (r_m_calm, r_m_neuro, r_m_shock):
        print(
            f"  {r['label']:<22s} | tier={r['meta_tier']:<8s} uz={r['meta_unified_z']:5.2f} "
            f"R={r['meta_fleet_R']:5.2f} tau={r['meta_fleet_tau']:+5.2f} | "
            f"leader={r['leading_organ']:<22s} | {r['meta_verdict']}"
        )

    assert r_m_neuro["meta_unified_z"] > r_m_calm["meta_unified_z"]
    assert r_m_shock["meta_unified_z"] > r_m_calm["meta_unified_z"]
    print(f"\nMETA-SUPERVISOR LIVE EXPERIMENT PASSED in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Guardian-Angel Hierarchical Meta-Supervisor (Astrarium v2.3.0)")
    ap.add_argument("--self-test", action="store_true", help="Run live Tier-1 vs Tier-2 Meta-Astrarium experiment")
    args = ap.parse_args()
    run_live_experiment()
