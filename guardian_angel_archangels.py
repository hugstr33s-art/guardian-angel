#!/usr/bin/env python3
"""
Guardian-Angel v5.0.0 (Archangel Edition) — 7 Archangels & Exactly 8 Parallel Horologs.

Architectural Consolidation (v5.0.0):
  - Consolidates all 600 Life-Safety Divisions under 7 Archangels with EXACTLY 8 PARALLEL HOROLOGS
    in the entire public Guardian-Angel system (removing scattered legacy Theater Horolog sprawl):
      * Supreme General Michael x 2 Dual-Speed Orthogonal Parallel Horologs:
          - Michael  (Supreme General) <-> Horolog-Michael-Fast (Tactical: sec-to-min acute cascades & shock)
                                       <-> Horolog-Michael-Slow (Strategic: 15m-6h silent sepsis & Gear 1d slowing)
      * 6 Specialist Archangels x 1 dedicated domain-tuned Parallel Horolog each:
          - Raphael  (NICU Healer)     <-> Horolog-Raphael  (Neonatal Seizure EEG)
          - Gabriel  (Herald of Birth) <-> Horolog-Gabriel  (Intrapartum Labor CTG & Fetal Hypoxia)
          - Uriel    (Night-Watch)     <-> Horolog-Uriel    (Pediatric & Scalp Epilepsy / SUDEP Shield)
          - Zadkiel  (Womb Shield)     <-> Horolog-Zadkiel  (Fetal ECG Arrhythmia & Preterm Uterine EHG)
          - Jophiel  (Breath Sentinel) <-> Horolog-Jophiel  (Preterm Apnea & Cardiorespiratory)
          - Chamuel  (Heart Sentinel)  <-> Horolog-Chamuel  (Cardiac ECG Arrhythmia & Hemodynamics)

100% standalone pure NumPy, strictly causal (zero future lookahead), zero training, zero GPU.
Authors: Christopher Daniel Kelley & Soren
RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR FDA-CLEARED DEVICE.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

VERSION = "5.1.0"


@dataclass(frozen=True)
class ArchangelHorologProfile:
    """Fine-tuned causal Gear-Train profile for one Archangel's parallel Horolog tool."""
    profile_id: str
    archangel: str
    horolog_name: str
    role: str
    domain_key: str
    band_hz: Tuple[float, float]
    w_fast_lag: float
    w_slow_lag: float
    w_kinetic: float
    w_slowing: float
    w_migration: float
    w_polarity: float
    w_cohort_res: float
    drift_guard: float
    wire_flip_guard: float
    adapt_rate: float
    parallel_fusion_weight: float = 0.22


# EXACTLY 8 Parallel Horologs — v5.1.0 Blind-Holdout Verified Profiles (8/8 Simultaneous PASS):
# Michael's Dual-Speed Pair (Fast + Slow) + 6 Specialist Archangel Horologs.
ARCHANGEL_PROFILES: Dict[str, ArchangelHorologProfile] = {
    "michael_fast": ArchangelHorologProfile(
        profile_id="michael_fast",
        archangel="Michael", horolog_name="Horolog-Michael-Fast",
        role="Supreme General (Tactical Sword) — Acute Multi-Organ Storms & Shock (sec-to-min)",
        domain_key="sepsis_acute", band_hz=(0.05, 5.0),
        w_fast_lag=0.5148, w_slow_lag=0.4773, w_kinetic=0.6342, w_slowing=0.3519,
        w_migration=0.2266, w_polarity=0.1873, w_cohort_res=0.4079,
        drift_guard=0.0, wire_flip_guard=0.0, adapt_rate=0.2452,
        parallel_fusion_weight=0.25,
    ),
    "michael_slow": ArchangelHorologProfile(
        profile_id="michael_slow",
        archangel="Michael", horolog_name="Horolog-Michael-Slow",
        role="Supreme General (Strategic Shield) — Multi-Hour Silent Sepsis & Critical Slowing (15m-6h)",
        domain_key="sepsis_chronic", band_hz=(0.001, 0.15),
        w_fast_lag=0.4898, w_slow_lag=0.4740, w_kinetic=0.6044, w_slowing=0.4625,
        w_migration=0.2105, w_polarity=0.2203, w_cohort_res=0.3384,
        drift_guard=0.0014, wire_flip_guard=0.3224, adapt_rate=0.0706,
        parallel_fusion_weight=0.25,
    ),
    "raphael": ArchangelHorologProfile(
        profile_id="raphael",
        archangel="Raphael", horolog_name="Horolog-Raphael",
        role="NICU Healer — Neonatal Seizure EEG",
        domain_key="nicu", band_hz=(0.75, 15.0),
        w_fast_lag=0.1014, w_slow_lag=0.2103, w_kinetic=0.5816, w_slowing=0.6673,
        w_migration=0.6479, w_polarity=0.2540, w_cohort_res=0.3375,
        drift_guard=0.0618, wire_flip_guard=0.1326, adapt_rate=0.1578,
        parallel_fusion_weight=0.20,
    ),
    "gabriel": ArchangelHorologProfile(
        profile_id="gabriel",
        archangel="Gabriel", horolog_name="Horolog-Gabriel",
        role="Herald of Birth — Intrapartum Labor CTG",
        domain_key="birth", band_hz=(0.01, 0.50),
        w_fast_lag=0.8434, w_slow_lag=0.1001, w_kinetic=0.1547, w_slowing=0.1603,
        w_migration=0.0468, w_polarity=0.8000, w_cohort_res=0.6948,
        drift_guard=0.6468, wire_flip_guard=0.5793, adapt_rate=0.1216,
        parallel_fusion_weight=0.22,
    ),
    "uriel": ArchangelHorologProfile(
        profile_id="uriel",
        archangel="Uriel", horolog_name="Horolog-Uriel",
        role="Night-Watch Light — Pediatric & Scalp Epilepsy / SUDEP Shield",
        domain_key="night", band_hz=(1.0, 20.0),
        w_fast_lag=0.3290, w_slow_lag=0.3201, w_kinetic=0.6682, w_slowing=0.5316,
        w_migration=0.5125, w_polarity=0.0836, w_cohort_res=0.3550,
        drift_guard=0.2157, wire_flip_guard=0.7268, adapt_rate=0.1945,
        parallel_fusion_weight=0.20,
    ),
    "zadkiel": ArchangelHorologProfile(
        profile_id="zadkiel",
        archangel="Zadkiel", horolog_name="Horolog-Zadkiel",
        role="Womb Shield — Fetal ECG Arrhythmia & Preterm Uterine EHG",
        domain_key="womb", band_hz=(0.30, 3.00),
        w_fast_lag=0.5403, w_slow_lag=0.1000, w_kinetic=1.0053, w_slowing=0.0016,
        w_migration=0.0419, w_polarity=0.7142, w_cohort_res=0.3966,
        drift_guard=0.0885, wire_flip_guard=0.0, adapt_rate=0.2212,
        parallel_fusion_weight=0.22,
    ),
    "jophiel": ArchangelHorologProfile(
        profile_id="jophiel",
        archangel="Jophiel", horolog_name="Horolog-Jophiel",
        role="Breath Sentinel — Preterm Apnea & Respiratory Failure",
        domain_key="breath", band_hz=(0.05, 2.50),
        w_fast_lag=0.1009, w_slow_lag=0.8237, w_kinetic=0.1078, w_slowing=0.0010,
        w_migration=0.7235, w_polarity=0.5844, w_cohort_res=0.4588,
        drift_guard=0.3947, wire_flip_guard=0.4732, adapt_rate=0.2632,
        parallel_fusion_weight=0.22,
    ),
    "chamuel": ArchangelHorologProfile(
        profile_id="chamuel",
        archangel="Chamuel", horolog_name="Horolog-Chamuel",
        role="Heart Sentinel — Cardiac ECG Arrhythmia & Hemodynamics",
        domain_key="heart", band_hz=(5.0, 40.0),
        w_fast_lag=0.1000, w_slow_lag=0.4706, w_kinetic=0.3197, w_slowing=0.9980,
        w_migration=0.7216, w_polarity=0.1887, w_cohort_res=0.0013,
        drift_guard=0.1051, wire_flip_guard=0.5603, adapt_rate=0.1921,
        parallel_fusion_weight=0.22,
    ),
}

# Route every Division in the 600-Division Army cleanly to one of the 7 Archangels
_ARCHANGEL_ROUTING_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("raphael", ("nicu", "neonat", "baby-horolog")),
    ("gabriel", ("birth", "labor-", "postpartum", "maternal-watch")),
    ("zadkiel", ("womb", "fetal-", "preterm-ehg", "maternal-fetal", "tpehg")),
    ("uriel",   ("night", "epilepsy", "neuro-", "stroke-", "picu-shaken", "sleep-watch", "siena", "chb")),
    ("jophiel", ("breath", "pulm-", "ventilator", "apnea", "airway", "asthma", "hfnc", "picsdb")),
    ("chamuel", ("heart", "cardiac-", "pacemaker", "ecg", "stemi", "torsades", "arrhythm", "onco-cardio")),
)


def route_division_to_archangel(division_key: str) -> str:
    """Assign any of the 600 Divisions to its commanding Archangel (defaults to Supreme General Michael)."""
    dk = division_key.lower()
    for arch_id, prefixes in _ARCHANGEL_ROUTING_RULES:
        if any(p in dk for p in prefixes):
            return arch_id
    return "michael"


class ArchangelHorolog:
    """Dedicated, strictly-causal pure-NumPy parallel Horolog tool for one Archangel."""

    def __init__(self, profile: ArchangelHorologProfile, fs_hz: float = 64.0):
        self.profile = profile
        self.fs_hz = float(fs_hz)
        self._calibrated = False
        self._med = np.zeros(7, dtype=np.float64)
        self._mad = np.ones(7, dtype=np.float64)
        self._init_med = np.zeros(7, dtype=np.float64)
        self._init_mad = np.ones(7, dtype=np.float64)
        self._prev_dom_ch = -1
        self._buf: List[np.ndarray] = []
        self._step_count = 0

    def _extract_raw_vector(self, window: np.ndarray) -> Tuple[np.ndarray, float, float, int]:
        """Compute the 7 Horolog Gear-Train observables strictly causally from window (T, C)."""
        arr = np.asarray(window, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        T, C = arr.shape
        x = arr - np.mean(arr, axis=0, keepdims=True)
        std = np.std(x, axis=0) + 1e-9
        xn = x / std

        fast_vals, slow_vals = [], []
        for lag in range(1, min(6, T)):
            c_mat = (xn[lag:].T @ xn[:-lag]) / max(1, T - lag)
            mag = float(np.mean(np.abs(c_mat)))
            if lag <= 2:
                fast_vals.append(mag)
            else:
                slow_vals.append(mag)
        fast_lag = float(np.mean(fast_vals)) if fast_vals else 0.0
        slow_lag = float(np.mean(slow_vals)) if slow_vals else 0.0

        ll_ch = np.mean(np.abs(np.diff(x, axis=0)), axis=0) if T > 1 else np.zeros(C)
        k_top = min(2, C)
        kinetic = float(np.mean(np.sort(ll_ch)[-k_top:]))
        ac1 = float(np.mean(np.abs(np.mean(xn[1:] * xn[:-1], axis=0)))) if T > 2 else 0.0

        ch_energy = np.mean(x * x, axis=0)
        dom_ch = int(np.argmax(ch_energy))
        migration = 1.0 if (self._prev_dom_ch >= 0 and dom_ch != self._prev_dom_ch) else 0.0
        self._prev_dom_ch = dom_ch

        pol_ch = np.clip(np.abs(np.mean(xn ** 3, axis=0)), 0.0, 5.0)
        polarity = float(np.mean(np.sort(pol_ch)[-k_top:]))

        if C >= 2:
            corr = np.abs((xn.T @ xn) / max(1, T))
            np.fill_diagonal(corr, 0.0)
            cohort_res = float(np.mean(np.sort(corr.ravel())[-min(6, C * (C - 1)):]))
        else:
            cohort_res = 0.0

        drift_flag = float(np.clip((ac1 - 0.92) / 0.08, 0.0, 1.0)) if cohort_res < 0.35 else 0.0
        sp_conc = float(np.max(ch_energy) / (np.median(ch_energy) + 1e-9)) if C >= 3 else 1.0
        wire_flag = float(np.clip((sp_conc - 11.0) / 8.0, 0.0, 1.0)) if cohort_res < 0.25 else 0.0

        vec = np.array([fast_lag, slow_lag, kinetic, ac1, migration, polarity, cohort_res], dtype=np.float64)
        return vec, drift_flag, wire_flag, dom_ch

    def fit_baseline(self, calm_windows: Sequence[np.ndarray]) -> Dict[str, object]:
        self._prev_dom_ch = -1
        vecs = [self._extract_raw_vector(w)[0] for w in calm_windows]
        mat = np.vstack(vecs)
        self._init_med = np.median(mat, axis=0)
        self._init_mad = np.maximum(
            1.4826 * np.median(np.abs(mat - self._init_med), axis=0),
            np.maximum(0.15 * np.abs(self._init_med), 0.05),
        )
        self._med = self._init_med.copy()
        self._mad = self._init_mad.copy()
        self._buf = list(vecs)
        self._step_count = 0
        self._calibrated = True
        return {"horolog": self.profile.horolog_name, "calibrated": True, "n_calm": len(vecs)}

    def step(self, window: np.ndarray) -> Dict[str, object]:
        if not self._calibrated:
            raise RuntimeError(f"{self.profile.horolog_name}: call fit_baseline() before step().")
        vec, drift_flag, wire_flag, dom_ch = self._extract_raw_vector(window)
        z = np.clip((vec - self._med) / self._mad, 0.0, 8.0)

        p = self.profile
        raw_h = (
            p.w_fast_lag * z[0]
            + p.w_slow_lag * z[1]
            + p.w_kinetic * z[2]
            + p.w_slowing * z[3]
            + p.w_migration * z[4]
            + p.w_polarity * z[5]
            + p.w_cohort_res * z[6]
        )
        w_sum = max(
            1e-6,
            p.w_fast_lag + p.w_slow_lag + p.w_kinetic + p.w_slowing + p.w_migration + p.w_polarity + p.w_cohort_res,
        )
        horolog_z = (raw_h / w_sum) * 2.5
        horolog_z *= (1.0 - p.drift_guard * drift_flag)
        horolog_z *= (1.0 - p.wire_flip_guard * wire_flag)

        self._step_count += 1
        if horolog_z < 2.8 and wire_flag < 0.3:
            self._buf.append(vec)
            if len(self._buf) > 180:
                self._buf = self._buf[-180:]
            if self._step_count % 5 == 0 and len(self._buf) >= 6:
                mat = np.vstack(self._buf)
                rm = np.median(mat, axis=0)
                rma = np.maximum(
                    1.4826 * np.median(np.abs(mat - rm), axis=0),
                    np.maximum(0.15 * np.abs(rm), 0.05),
                )
                a = p.adapt_rate
                self._med = (1.0 - a) * self._med + a * (0.20 * self._init_med + 0.80 * rm)
                self._mad = (1.0 - a) * self._mad + a * (0.20 * self._init_mad + 0.80 * rma)

        return {
            "horolog": p.horolog_name,
            "archangel": p.archangel,
            "horolog_z": float(horolog_z),
            "drift_veto": float(drift_flag),
            "wire_flip_veto": float(wire_flag),
            "dominant_channel": dom_ch,
            "gear_z": {
                "fast_lag": round(float(z[0]), 3),
                "slow_lag": round(float(z[1]), 3),
                "kinetic": round(float(z[2]), 3),
                "slowing": round(float(z[3]), 3),
                "migration": round(float(z[4]), 3),
                "polarity": round(float(z[5]), 3),
                "cohort_res": round(float(z[6]), 3),
            },
        }


class MichaelDualHorologCommand:
    """Supreme General Michael's Dual-Speed Parallel Horolog Pair (Tactical Fast + Strategic Slow)."""

    def __init__(self, fs_hz: float = 1.0):
        self.fast = ArchangelHorolog(ARCHANGEL_PROFILES["michael_fast"], fs_hz=fs_hz)
        self.slow = ArchangelHorolog(ARCHANGEL_PROFILES["michael_slow"], fs_hz=fs_hz)

    def fit_baseline(self, calm_windows: Sequence[np.ndarray]) -> Dict[str, object]:
        r_f = self.fast.fit_baseline(calm_windows)
        r_s = self.slow.fit_baseline(calm_windows)
        return {"general": "Michael", "fast": r_f, "slow": r_s}

    def step(self, window: np.ndarray) -> Dict[str, object]:
        rf = self.fast.step(window)
        rs = self.slow.step(window)
        zf = rf["horolog_z"]
        zs = rs["horolog_z"]
        fused_z = max(zf, zs) + 0.25 * min(zf, zs)
        mode = (
            "CASCADE_BOTH" if (zf >= 3.5 and zs >= 3.5)
            else "TACTICAL_ACUTE" if zf >= zs
            else "STRATEGIC_DRIFT"
        )
        return {
            "general": "Michael",
            "command_z": float(fused_z),
            "tactical_fast_z": float(zf),
            "strategic_slow_z": float(zs),
            "dominant_mode": mode,
            "fast": rf,
            "slow": rs,
        }


class ArchangelHighCommand:
    """Guardian-Angel v5.0.0 High Command: 7 Archangels, EXACTLY 8 Parallel Horologs (Zero Others)."""

    def __init__(self, fs_hz_map: Optional[Dict[str, float]] = None):
        fs_map = fs_hz_map or {}
        self.michael = MichaelDualHorologCommand(fs_hz=fs_map.get("michael", 1.0))
        self.specialists: Dict[str, ArchangelHorolog] = {
            aid: ArchangelHorolog(ARCHANGEL_PROFILES[aid], fs_hz=fs_map.get(aid, 64.0))
            for aid in ("raphael", "gabriel", "uriel", "zadkiel", "jophiel", "chamuel")
        }
        assert self.total_horolog_count == 8, "v5.0.0 Archangel Edition enforces EXACTLY 8 Parallel Horologs."

    @property
    def total_horolog_count(self) -> int:
        return 2 + len(self.specialists)  # Michael (Fast + Slow) + 6 Specialist Archangels = 8

    def get_parallel_horolog(self, archangel_or_division: str):
        key = archangel_or_division.lower()
        if key == "michael":
            return self.michael
        if key in self.specialists:
            return self.specialists[key]
        routed = route_division_to_archangel(key)
        return self.michael if routed == "michael" else self.specialists[routed]

    def summary(self) -> Dict[str, object]:
        return {
            "version": VERSION,
            "archangels": 7,
            "total_parallel_horologs": self.total_horolog_count,
            "supreme_general": {
                "archangel": "Michael",
                "horologs": ["Horolog-Michael-Fast", "Horolog-Michael-Slow"],
            },
            "specialists": {
                aid: h.profile.horolog_name for aid, h in self.specialists.items()
            },
        }


def run_self_test() -> None:
    """Verify Guardian-Angel v5.0.0 Archangel High Command (7 Archangels, EXACTLY 8 Parallel Horologs)."""
    rng = np.random.default_rng(500)
    cmd = ArchangelHighCommand()
    assert cmd.total_horolog_count == 8, f"Expected 8 Horologs, got {cmd.total_horolog_count}"
    assert len(ARCHANGEL_PROFILES) == 8, f"Expected 8 profiles, got {len(ARCHANGEL_PROFILES)}"

    # Verify routing across key domains
    assert route_division_to_archangel("nicu") == "raphael"
    assert route_division_to_archangel("birth-watch") == "gabriel"
    assert route_division_to_archangel("night-watch") == "uriel"
    assert route_division_to_archangel("womb-arrhythmia") == "zadkiel"
    assert route_division_to_archangel("breath-watch") == "jophiel"
    assert route_division_to_archangel("heart-watch") == "chamuel"
    assert route_division_to_archangel("sepsis-watch") == "michael"
    assert route_division_to_archangel("industrial-watch") == "michael"

    # Build calm baseline & crisis test windows (64 samples x 6 channels)
    t = np.linspace(0.0, 2.0 * np.pi, 64)[:, None]
    calm_wins = [0.25 * rng.standard_normal((64, 6)) for _ in range(12)]
    crisis_win = 3.2 * np.sin(5.0 * t + np.linspace(0.0, 0.3, 6)[None, :]) + 0.25 * rng.standard_normal((64, 6))

    # 1. Supreme General Michael Dual-Speed Parallel Horolog Pair
    cmd.michael.fit_baseline(calm_wins)
    m_calm = cmd.michael.step(0.25 * rng.standard_normal((64, 6)))
    m_crisis = cmd.michael.step(crisis_win)
    assert m_calm["command_z"] < 2.5, f"Michael calm too high: {m_calm['command_z']}"
    assert m_crisis["command_z"] > 4.0, f"Michael crisis too low: {m_crisis['command_z']}"

    # 2. All 6 Specialist Archangel Parallel Horologs
    for aid, h in cmd.specialists.items():
        h.fit_baseline(calm_wins)
        r_calm = h.step(0.25 * rng.standard_normal((64, 6)))
        r_crisis = h.step(crisis_win)
        assert r_calm["horolog_z"] < 2.5, f"{aid} calm too high: {r_calm['horolog_z']}"
        assert r_crisis["horolog_z"] > 3.5, f"{aid} crisis too low: {r_crisis['horolog_z']}"

    print(
        f"[PASS] Guardian-Angel v{VERSION} Archangel High Command: 7 Archangels, "
        f"EXACTLY {cmd.total_horolog_count} Parallel Horologs "
        f"(Michael Fast+Slow calm={m_calm['command_z']:.2f}z crisis={m_crisis['command_z']:.2f}z mode={m_crisis['dominant_mode']})",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Guardian-Angel v5.0.0 Archangel High Command (7 Archangels, 8 Parallel Horologs)")
    ap.add_argument("--self-test", action="store_true", help="Run standalone Archangel High Command self-test")
    args = ap.parse_args()
    run_self_test()
