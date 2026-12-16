#!/usr/bin/env python3
"""
================================================================================
GUARDIAN-ANGEL META-SUPERVISOR × ASTRARIUM v2.3.0 + SIGNAL INTEGRITY v1.4.0
Zero-Training, Pure-Math Dual-Speed Cross-Organ Supervisory Monitor
Authors: Christopher Daniel Kelley, Soren, & Kestrel

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
Do NOT use for clinical diagnosis, ICU triage, or patient care without formal
clinical validation and regulatory approval (FDA / CE).

ARCHITECTURE (2-Tier Hierarchical Astrarium + Fast Signal Integrity Layer):
  Tier 1 (Organ Monitors — 4 × 84 = 336 Clocks running simultaneously):
    - Night-Watch v0.5  (Neuro / 10-20 EEG)
    - Breath-Watch v0.1 (Respiratory / Airflow-Effort-SpO2)
    - Heart-Watch v0.3  (Cardiac / 2-Lead ECG)
    - Sepsis-Watch v0.1 (Hemodynamic / HR-MAP-RR-SpO2-Temp)

  Tier 2 (Meta-Astrarium v2.3.0 — 84 Clocks watching all 4 organ telemetry streams):
    Core = Cross-organ consensus (mean_uz, max_uz, mean_tau, mean_R)
    +X   = Neuro telemetry (Night-Watch)
    -X   = Respiratory telemetry (Breath-Watch)
    +Y   = Cardiac telemetry (Heart-Watch)
    -Y   = Hemodynamic telemetry (Sepsis-Watch)
    +Z   = Cross-organ time-arrow coupling (4 organ fleet_taus)
    -Z   = Cross-organ departure spread & pairwise products

  Fast Pre-Flight Layer (Standalone Pure-NumPy SignalIntegrityMonitor, ~0.4 ms):
    - Trailing 32-row fast-surge detector catching rapid 30-second spikes that
      128-row sustained windows smooth out.
    - Optional per-organ raw-waveform pre-flight guardrail catching silent
      single-lead polarity swaps (LEAD_INVERSION_ALERT) and sudden sensor
      disconnects (LEAD_OFF_FLATLINE).
================================================================================
"""

import argparse
import os
import sys
import time
from typing import Dict, List, Optional
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from guardian_angel_paths import ensure_engine_paths
ensure_engine_paths()

from astrarium_v2 import AstrariumV2
from guardian_angel_astrarium_v23 import compute_unified_severity
from guardian_angel_signal_integrity import SignalIntegrityMonitor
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


def _uz_matrix(hist: dict) -> np.ndarray:
    """Stack the 4 organ unified_z telemetry streams into a (T, 4) matrix."""
    return np.column_stack([
        np.asarray(hist["neuro"], dtype=np.float64)[:, 0],
        np.asarray(hist["resp"], dtype=np.float64)[:, 0],
        np.asarray(hist["cardiac"], dtype=np.float64)[:, 0],
        np.asarray(hist["hemo"], dtype=np.float64)[:, 0],
    ])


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
    Dual-Speed Tier-2 Meta-Supervisor (v1.4.0):
      - Sustained 84-Clock Meta-Astrarium v2.3.0 watching cross-organ coupling
        across Night-Watch (Neuro), Breath-Watch (Respiratory), Heart-Watch (Cardiac),
        and Sepsis-Watch (Hemodynamics) simultaneously.
      - Fast 32-row SignalIntegrityMonitor watching trailing surges and optional
        per-organ raw-waveform lead flips / flatlines in < 1 ms.
    """

    @staticmethod
    def to_v4_member_frame(hist: dict, seed: int = 0) -> np.ndarray:
        """Export Tier-2 Meta-Supervisor telemetry history as a v4 Helic (12, 7, 128, 2) member tensor."""
        from guardian_angel_v4_helic import to_v4_member_frame as _to_v4
        return _to_v4(_uz_matrix(hist), modality="generic", seed=seed)

    def __init__(self, fast_window: int = 32, ema_alpha: float = 0.0):
        self.meta_v2 = AstrariumV2()
        self.fast_window = max(16, int(fast_window))
        self.ema_alpha = float(ema_alpha)
        self.fast_integrity = SignalIntegrityMonitor(
            channel_names=["neuro", "resp", "cardiac", "hemo"],
            ema_alpha=self.ema_alpha,
        )
        self.organ_integrity: Dict[str, SignalIntegrityMonitor] = {}
        self._fast_ready = False
        self._base_stats = {}
        self._consec = 0
        self._step_idx = 0

    def lock_organ_integrity_baselines(
        self,
        calm_raw_organs: Dict[str, List[np.ndarray]],
        channel_names: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, dict]:
        """Calibrate fast pre-flight lead-flip & flatline guardrails for raw organ waveforms."""
        info = {}
        for organ, wins in calm_raw_organs.items():
            if not wins:
                continue
            names = channel_names.get(organ) if channel_names else None
            mon = SignalIntegrityMonitor(channel_names=names, ema_alpha=self.ema_alpha)
            info[organ] = mon.fit_baseline(wins)
            self.organ_integrity[organ] = mon
        return info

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

        # Calibrate fast trailing-window SignalIntegrityMonitor on calm 4-organ telemetry
        fast_slices = []
        fw = self.fast_window
        for h in calm_histories:
            uz_m = _uz_matrix(h)
            if len(uz_m) >= fw:
                for start in range(0, len(uz_m) - fw + 1, fw):
                    fast_slices.append(uz_m[start : start + fw])
            else:
                fast_slices.append(uz_m)
        if fast_slices:
            info["fast_integrity"] = self.fast_integrity.fit_baseline(fast_slices)
            self._fast_ready = True

        # Home-anchored 2nd-highest Tier-1 organ severity floor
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

    def step_meta(
        self,
        hist: dict,
        label: str = "",
        raw_organs: Optional[Dict[str, np.ndarray]] = None,
    ) -> dict:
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

        org_meds = sorted([float(np.median(np.asarray(hist[k], dtype=np.float64)[:, 0])) for k in ("neuro", "resp", "cardiac", "hemo")], reverse=True)
        s2_z = max(0.0, (org_meds[1] - getattr(self, "_base_s2_med", 0.5) - 1.1) / (getattr(self, "_base_s2_mad", 1.0) * 1.4826))

        org_taus = sorted([float(np.median(np.asarray(hist[k], dtype=np.float64)[:, 2])) for k in ("neuro", "resp", "cardiac", "hemo")])
        neg_tau_2nd = max(0.0, -org_taus[1] - 0.65) / 0.50

        # Fast trailing-window surge check (catches rapid 30s spikes smoothed out by 128-row windows)
        fast_tier = "CALM"
        fast_surge_z = 0.0
        if self._fast_ready:
            uz_tail = _uz_matrix(hist)[-self.fast_window :]
            fast_res = self.fast_integrity.step(uz_tail, check_inversions=False)
            fast_tier = str(fast_res["tier"])
            fast_surge_z = float(fast_res["unified_z"])

        # Optional per-organ raw-waveform pre-flight dual-layer integrity guardrails (v2.0.0)
        organ_inversions: Dict[str, List[str]] = {}
        organ_flatlines: Dict[str, List[str]] = {}
        organ_event_natures: Dict[str, str] = {}
        organ_top_channels: Dict[str, str] = {}
        organ_watcher_even_z: Dict[str, float] = {}
        if raw_organs:
            for organ, raw_win in raw_organs.items():
                mon = self.organ_integrity.get(organ)
                if mon is None:
                    continue
                chk = mon.step(raw_win, check_inversions=True)
                organ_event_natures[organ] = str(chk.get("event_nature", "NOMINAL"))
                organ_top_channels[organ] = str(chk.get("top_channel_name", "ch0"))
                organ_watcher_even_z[organ] = round(float(chk.get("watcher_even_z", 0.0)), 3)
                if chk["inverted_channel_names"]:
                    organ_inversions[organ] = list(chk["inverted_channel_names"])
                if chk["flat_channel_names"]:
                    organ_flatlines[organ] = list(chk["flat_channel_names"])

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
            "fast_integrity_tier": fast_tier,
            "fast_surge_z": round(fast_surge_z, 3),
            "organ_lead_inversions": organ_inversions,
            "organ_flatlines": organ_flatlines,
            "organ_event_natures": organ_event_natures,
            "organ_top_channels": organ_top_channels,
            "organ_watcher_even_z": organ_watcher_even_z,
            "integrity_guardrail_active": bool(organ_inversions or organ_flatlines),
        }


def run_live_experiment():
    t0 = time.time()
    print("=== GUARDIAN-ANGEL DUAL-SPEED META-SUPERVISOR v2.0.0 (LIVE EXPERIMENT) ===")
    print("Tier 1: 4 Organ Monitors (336 Clocks) | Tier 2: Meta-Astrarium (84 Clocks) + Fast Signal Integrity\n", flush=True)
    rng = np.random.default_rng(777)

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
    ecg_base = [_sim_sinus(512, rng) for _ in range(3)]
    hw.lock_baseline(ecg_base)
    sw.lock_baseline([_sim_icu_vitals(200, rng) for _ in range(3)])

    r_nw_c = nw.step(rng.normal(size=(512, 20)), label="t1_nw_calm")
    r_bw_c = bw.step(_sim_breathing(256, rng), label="t1_bw_calm")
    r_hw_c = hw.step(_sim_sinus(512, rng), label="t1_hw_calm")
    r_sw_c = sw.step(_sim_icu_vitals(200, rng), label="t1_sw_calm")

    t_eeg = np.linspace(0, 4, 512)
    eeg_focal = rng.normal(size=(512, 20))
    for idx in (11, 13, 15):
        eeg_focal[:, idx] += 3.0 * np.sin(2 * np.pi * 5.0 * t_eeg)
    r_nw_f = nw.step(eeg_focal, label="t1_nw_focal")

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
            shared_wave = (t ** 1.3) * (1.0 + 0.25 * np.sin(8 * np.pi * t))
            h["resp"] += (_organ_vec(r_bw_m) - base_v["resp"])[None, :] * shared_wave
            h["cardiac"] += (_organ_vec(r_hw_m) - base_v["cardiac"])[None, :] * shared_wave
            h["hemo"] += (_organ_vec(r_sw_m) - base_v["hemo"])[None, :] * shared_wave
        elif mode == "tail_surge":
            # Brief acute cardiac+hemo surge only in the final 32 rows
            h["cardiac"][-32:, 0] += 3.5
            h["hemo"][-32:, 0] += 3.0
        return h

    meta = GuardianAngelMetaSupervisor(fast_window=32)
    meta.lock_meta_baseline([_make_hist(160, "calm") for _ in range(3)])
    meta.lock_organ_integrity_baselines(
        {"cardiac": ecg_base},
        channel_names={"cardiac": ["ECG_II", "ECG_V"]},
    )

    rng_ecg = np.random.default_rng(1400)
    r_m_calm = meta.step_meta(_make_hist(160, "calm"), label="meta_calm", raw_organs={"cardiac": _sim_sinus(512, rng_ecg)})
    r_m_neuro = meta.step_meta(_make_hist(160, "isolated_neuro"), label="meta_isolated_neuro")
    r_m_shock = meta.step_meta(_make_hist(160, "coupled_preshock"), label="meta_coupled_preshock")
    r_m_surge = meta.step_meta(_make_hist(160, "tail_surge"), label="meta_tail_32_surge")

    ecg_flipped = _sim_sinus(512, rng_ecg)
    ecg_flipped[:, 0] *= -1.0
    r_m_flip = meta.step_meta(_make_hist(160, "calm"), label="meta_ecg_lead_flip", raw_organs={"cardiac": ecg_flipped})

    print("[TIER 2 — DUAL-SPEED META-SUPERVISOR v2.0.0]")
    for r in (r_m_calm, r_m_neuro, r_m_shock, r_m_surge, r_m_flip):
        print(
            f"  {r['label']:<22s} | tier={r['meta_tier']:<8s} uz={r['meta_unified_z']:5.2f} "
            f"| fast_z={r['fast_surge_z']:5.2f} ({r['fast_integrity_tier']:<8s}) "
            f"| inv={r['organ_lead_inversions']} | {r['meta_verdict']}"
        )

    assert r_m_neuro["meta_unified_z"] > r_m_calm["meta_unified_z"]
    assert r_m_shock["meta_unified_z"] > r_m_calm["meta_unified_z"]
    assert r_m_surge["fast_surge_z"] > r_m_calm["fast_surge_z"] + 1.5, r_m_surge
    assert r_m_flip["integrity_guardrail_active"] and r_m_flip["organ_lead_inversions"].get("cardiac") == ["ECG_II"], r_m_flip
    assert not r_m_calm["integrity_guardrail_active"], r_m_calm
    print(f"\nMETA-SUPERVISOR LIVE EXPERIMENT PASSED in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Guardian-Angel Dual-Speed Hierarchical Meta-Supervisor v1.4.0")
    ap.add_argument("--self-test", action="store_true", help="Run live Tier-1 vs Dual-Speed Tier-2 Meta-Supervisor experiment")
    args = ap.parse_args()
    run_live_experiment()
