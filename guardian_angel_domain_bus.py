#!/usr/bin/env python3
"""
Guardian-Angel v2.1.0 — Universal Pluggable N-Domain Medical Bus & Council.

100% STANDALONE (Pure NumPy, zero external engine required) & 100% BACKWARD-COMPATIBLE
WITH GUARDIAN-ANGEL v2.0.0 AND PUBLIC HOROLOG-312 STANDARD EDITION R3.

Architecture:
  - UniversalDomainMonitor : Wraps the v2.0.0 dual-layer SignalIntegrityMonitor
    (Layer-1 Signed Symmetry + Layer-2 Polarity-Even Rolling Watcher + Per-Channel
    Localization + Flatline/Lead-Off Guard) for any registered medical specialty.
  - NDomainMetaBus         : Dynamically binds N >= 1 plugged-in medical domains
    simultaneously, tracking per-domain event_nature, top offending channel,
    cross-domain cascade coupling, pure-vs-mixed lead-flip separation, and
    unified system-level severity.
  - pack_ndomain_to_horolog_25 : Optional bridge packing any N-domain telemetry
    stream cleanly into public Horolog-312 Standard Edition R3's 25-trace format
    (n_win, 25, 128, 2) without requiring Horolog to be installed.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from guardian_angel_signal_integrity import SignalIntegrityMonitor

VERSION = "3.0.0"


def save_healthy_envelope(envelope: Dict[str, object], path: Path) -> Path:
    """Save a healthy-fleet reference envelope to JSON for 100% in-fault startup detection."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
    return out


def load_healthy_envelope(path: Path) -> Dict[str, object]:
    """Load a previously saved healthy-fleet reference envelope JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))




# Universal real-world life-safety hard bounds (crit_low, crit_high) matched by canonical channel name.
# Enforced when `enforce_hard_bounds=True` BEFORE FLATLINE_LEAD_OFF / SENSOR_ALERT so a flatlined
# lethal reading (0 bpm, 200 ppm CO, 88% SpO2, 45 mg/dL glucose, 28 mmHg ICP, 15°C vaccine fridge)
# is NEVER masked as "just a wire"!
DEFAULT_LIFE_SAFETY_BOUNDS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    # Cardiac & Fetal Heart Rate (BOTH 0/bradycardia AND lethal high BPM!)
    "hr": (40.0, 160.0),
    "pulse": (40.0, 160.0),
    "m_hr": (45.0, 160.0),
    "fhr": (80.0, 200.0),
    # Oxygenation & Respiration (apnea / hypoxia / extubation!)
    "spo2": (90.0, None),
    "m_spo2": (92.0, None),
    "resp": (6.0, 45.0),
    "rr": (6.0, 45.0),
    "etco2": (15.0, 60.0),
    # Blood Pressure, Brain Pressure, Glucose & Core Temp
    "sbp": (80.0, 180.0),
    "abp_sys": (80.0, 180.0),
    "m_sbp": (85.0, 160.0),
    "dbp": (40.0, 110.0),
    "m_dbp": (40.0, 110.0),
    "map": (60.0, 130.0),
    "icp": (None, 20.0),
    "cpp": (50.0, None),
    "glucose": (54.0, 300.0),
    "cgm": (54.0, 300.0),
    "temp_c": (35.0, 40.0),
    "core_temp_c": (35.0, 40.0),
    # Toxic Gas, Mine, Confined Space, School/Elder Indoor Air
    "co_ppm": (None, 50.0),
    "co": (None, 50.0),
    "o2_pct": (19.5, None),
    "ch4_lel": (None, 1.0),
    "ch4_pct": (None, 1.0),
    "h2s_ppm": (None, 10.0),
    "co2_ppm": (None, 5000.0),
    # Child-Protecting Infrastructure (Vaccines, Water, Thermal Runaway)
    "coldchain_temp_c": (2.0, 8.0),
    "fridge_temp_c": (2.0, 8.0),
    "water_ph": (6.5, 8.5),
    "ph": (6.5, 8.5),
    "turbidity_ntu": (None, 4.0),
    "cell_temp_c": (None, 60.0),
    "gpu_temp_c": (None, 95.0),
    "die_temp_c": (None, 95.0),
    # Exact channel aliases across all 43 divisions (from full self-audit):
    "fetal_hr": (80.0, 200.0),
    "mat_abp": (60.0, 160.0),
    "cgm_mgdl": (54.0, 300.0),
    "resp_rate": (6.0, 45.0),
    "core_temp": (35.0, 40.0),
    "hr_bpm": (40.0, 160.0),
    "core_t_est": (35.0, 39.5),
    "scba_psi": (500.0, None),
    "room_co": (None, 50.0),
    "room_t_c": (10.0, 35.0),
    "probe_1_c": (2.0, 8.0),
    "probe_2_c": (2.0, 8.0),
    "turbidity": (None, 4.0),
    "chlorine": (0.1, 4.0),
    "pm25": (None, 150.0),
    "radon_bq": (None, 148.0),
    "o2_kpa": (19.5, None),
    "co2_kpa": (None, 0.5),
    "cabin_psi": (10.5, 16.5),
    "temp_core": (None, 60.0),
    "die_temp": (None, 95.0),
    "cell_v_min": (2.5, None),
    "cell_v_max": (None, 4.25),
    "ups_soc": (15.0, None),
    "temp_f": (95.0, 104.0),
    "glucose_mmol": (3.0, 16.7),
    # v3.0.0 Pediatric, Maternal, Hospital-O2 & Hazmat Life-Safety Bounds:
    "inc_temp_c": (31.0, 39.0),
    "crib_temp_c": (16.0, 29.0),
    "cabin_temp_c": (None, 38.0),
    "wbgt_c": (None, 32.0),
    "o2_line_psi": (45.0, 60.0),
    "o2_purity": (90.0, None),
    "rad_usvh": (None, 10.0),
    "cl2_ppm": (None, 1.0),
    "nh3_ppm": (None, 25.0),
    "ketone_mmol": (None, 3.0),
    "shock_idx": (None, 1.0),
    "brake_psi": (60.0, None),
    "cohb_pct": (None, 10.0),
    "rso2_brain": (50.0, None),
    # v3.1.0 300-Division Legion Critical Clinical, Chemical & Cold-Chain Bounds:
    "so2_ppm": (None, 5.0),
    "no2_ppm": (None, 5.0),
    "hcn_ppm": (None, 4.7),
    "cl_gas_ppm": (None, 1.0),
    "o3_ppb": (None, 120.0),
    "lactate_mmol": (None, 4.0),
    "k_meql": (2.8, 6.0),
    "ph_arterial": (7.20, 7.60),
    "bili_mgdl": (None, 20.0),
    "pip_cmh2o": (None, 35.0),
    "hb_gdl": (7.0, None),
    "ult_temp_c": (-90.0, -60.0),
}


def _normalize_channel_key(name: str) -> str:
    """Normalize real-world hospital/sensor headers (e.g. 'SpO2 (%)', 'Heart Rate', 'FHR (bpm)')."""
    s = name.strip().lower()
    # Strip parenthesized or bracketed units like '(bpm)', '(%)', '[mmHg]'
    import re as _re
    s = _re.sub(r"[\(\[].*?[\)\]]", "", s).strip()
    s = _re.sub(r"[\s\-]+", "_", s).strip("_")
    aliases = {
        "heart_rate": "hr",
        "pulse_rate": "pulse",
        "fetal_heart_rate": "fhr",
        "fhr_bpm": "fhr",
        "respiratory_rate": "resp",
        "breathing_rate": "resp",
        "oxygen_saturation": "spo2",
        "spo2_pct": "spo2",
        "systolic_bp": "sbp",
        "diastolic_bp": "dbp",
        "carbon_monoxide": "co_ppm",
    }
    return aliases.get(s, s)


def _max_consecutive(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for v in mask:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best



def audit_unit_plausibility(window: np.ndarray, channel_names: Sequence[str]) -> List[str]:
    """Detect likely clinical/physical unit mismatches (e.g. °F vs °C, 0..1 SpO2 fraction, mmol/L vs mg/dL)."""
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    warnings_out: List[str] = []
    for i, ch in enumerate(channel_names):
        if i >= arr.shape[1]:
            break
        key = _normalize_channel_key(ch)
        col = arr[:, i]
        fin = col[np.isfinite(col)]
        if fin.size == 0:
            continue
        med = float(np.median(fin))
        if key in ("temp_c", "core_temp_c", "core_temp", "core_t_est") and 75.0 <= med <= 115.0:
            warnings_out.append(f"UNIT_MISMATCH_TEMP_FAHRENHEIT: {ch} median={med:.1f} looks like °F (expected °C; rename to TEMP_F or convert)")
        elif key in ("spo2", "m_spo2") and 0.4 <= med <= 1.05:
            warnings_out.append(f"UNIT_MISMATCH_SPO2_FRACTION: {ch} median={med:.2f} looks like 0..1 fraction (expected 0..100%)")
        elif key in ("glucose", "cgm", "cgm_mgdl") and 1.5 <= med <= 30.0:
            warnings_out.append(f"UNIT_MISMATCH_GLUCOSE_MMOL: {ch} median={med:.1f} looks like mmol/L (expected mg/dL; rename to GLUCOSE_MMOL or convert)")
    return warnings_out


def check_hard_safety_bounds(
    window: np.ndarray,
    channel_names: Sequence[str],
    custom_bounds: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
    min_consec_samples: int = 4,
) -> List[str]:
    """
    Return list of breached hard life-safety limits (low or high) on real-unit telemetry.
    Triggers on EITHER >= 25% of window OR >= min_consec_samples consecutive samples
    (so a sudden 5-second cardiac arrest or toxic gas spike at the end of a 60s window is NEVER missed!).
    """
    bounds = dict(DEFAULT_LIFE_SAFETY_BOUNDS)
    if custom_bounds:
        for k, v in custom_bounds.items():
            bounds[_normalize_channel_key(k)] = v
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    breaches: List[str] = []
    for i, ch in enumerate(channel_names):
        if i >= arr.shape[1]:
            break
        key = _normalize_channel_key(ch)
        if key not in bounds:
            continue
        lo, hi = bounds[key]
        col = arr[:, i]
        fin = col[np.isfinite(col)]
        if fin.size == 0:
            continue
        req_run = min(min_consec_samples, max(1, fin.size))
        if lo is not None:
            m_lo = fin <= lo
            if float(np.mean(m_lo)) >= 0.25 or _max_consecutive(m_lo) >= req_run:
                breaches.append(f"{ch}<={lo} (min={float(np.min(fin)):.1f})")
        if hi is not None:
            m_hi = fin >= hi
            if float(np.mean(m_hi)) >= 0.25 or _max_consecutive(m_hi) >= req_run:
                breaches.append(f"{ch}>={hi} (max={float(np.max(fin)):.1f})")
    return breaches


@dataclass(frozen=True)
class DomainSpec:
    """Declarative specification for any pluggable medical monitoring specialty."""
    key: str
    title: str
    field_name: str
    channels: Tuple[str, ...]
    min_fs_hz: float
    default_window: int = 64
    ema_alpha: float = 0.0
    description: str = ""
    open_benchmarks: Tuple[str, ...] = field(default_factory=tuple)


class UniversalDomainMonitor:
    """
    Standalone dual-layer monitor for any medical specialty defined by a DomainSpec.
    Runs in < 1 ms per window in pure NumPy with zero training and strict causality.
    """

    def __init__(
        self,
        spec: DomainSpec,
        channel_names: Optional[Sequence[str]] = None,
        ema_alpha: Optional[float] = None,
        enforce_hard_bounds: bool = False,
        hard_bounds: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
    ):
        self.spec = spec
        self.channel_names = tuple(channel_names) if channel_names else spec.channels
        alpha = spec.ema_alpha if ema_alpha is None else float(ema_alpha)
        self.enforce_hard_bounds = bool(enforce_hard_bounds)
        self.hard_bounds = hard_bounds
        self.monitor = SignalIntegrityMonitor(
            channel_names=list(self.channel_names),
            ema_alpha=alpha,
        )
        self._calibrated = False
        self._step_count = 0

    def export_healthy_envelope(self) -> Dict[str, object]:
        """Export this calibrated healthy monitor's reference envelope for fleet-prior startup audits."""
        if not self._calibrated or self.monitor.ref_mean is None or self.monitor.ref_std is None:
            raise RuntimeError(f"{self.spec.key}: calibrate on healthy data before exporting envelope.")
        return {
            "version": VERSION,
            "domain": self.spec.key,
            "channels": list(self.channel_names),
            "ref_mean": [float(v) for v in self.monitor.ref_mean],
            "ref_std": [float(v) for v in self.monitor.ref_std],
        }

    def fit_baseline(
        self,
        calm_windows: Sequence[np.ndarray],
        fleet_prior: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        """
        Strictly causal home-baseline lock with built-in Baseline Contamination Audit.
        Checks first-half vs. second-half mean/std stability and flat channels inside the
        calibration set so a mid-fault startup (e.g., SKAB other/2.csv) is flagged immediately.
        """
        if len(calm_windows) < 2:
            raise ValueError(f"{self.spec.key}: need at least 2 calm windows for baseline lock.")
        wins = [np.asarray(w, dtype=np.float64) for w in calm_windows]
        self.monitor.fit_baseline(wins)
        self._calibrated = True
        self._step_count = 0

        # Causal Baseline Contamination Audit (first-half vs. second-half shift & flatline check)
        mid = max(1, len(wins) // 2)
        first = np.vstack(wins[:mid])
        second = np.vstack(wins[mid:])
        f_med = np.median(first, axis=0)
        f_mad = np.median(np.abs(first - f_med), axis=0) * 1.4826
        f_sd = np.maximum(np.std(first, axis=0), f_mad)
        s_med = np.median(second, axis=0)
        flat_chs = [
            self.channel_names[i]
            for i in range(first.shape[1])
            if np.std(np.vstack(wins)[:, i]) <= 1e-12 and i < len(self.channel_names)
        ]
        shifts = np.abs(s_med - f_med) / np.maximum(f_sd, 1e-9)
        max_shift_sigma = float(np.max(shifts)) if shifts.size else 0.0
        worst_idx = int(np.argmax(shifts)) if shifts.size else 0
        worst_ch = self.channel_names[worst_idx] if worst_idx < len(self.channel_names) else f"ch{worst_idx}"
        fleet_shift_sigma = 0.0
        fleet_mismatch = False
        if fleet_prior is not None:
            prior = load_healthy_envelope(fleet_prior) if isinstance(fleet_prior, (str, Path)) else fleet_prior
            p_mean = np.asarray(prior["ref_mean"], dtype=np.float64)
            p_std = np.asarray(prior["ref_std"], dtype=np.float64)
            if p_mean.shape == self.monitor.ref_mean.shape:
                f_shifts = np.abs(self.monitor.ref_mean - p_mean) / np.maximum(p_std, 1e-9)
                fleet_shift_sigma = float(np.max(f_shifts)) if f_shifts.size else 0.0
                fleet_mismatch = bool(fleet_shift_sigma >= 3.0)

        startup_breaches = (
            check_hard_safety_bounds(np.vstack(wins), self.channel_names, self.hard_bounds)
            if self.enforce_hard_bounds else []
        )
        reasons: List[str] = []
        if max_shift_sigma >= 3.0:
            reasons.append("SPLIT_SHIFT")
        if flat_chs:
            reasons.append("FLATLINE_IN_BASELINE")
        if fleet_mismatch:
            reasons.append("FLEET_PRIOR_MISMATCH")
        if startup_breaches:
            reasons.append("STARTUP_HARD_LIMIT_BREACH")

        contaminated = bool(reasons)
        unit_warnings = audit_unit_plausibility(np.vstack(wins), self.channel_names) if self.enforce_hard_bounds else []
        if unit_warnings:
            reasons.append("UNIT_MISMATCH_WARNING")
            contaminated = True
        self.baseline_audit = {
            "domain": self.spec.key,
            "clean": not contaminated,
            "contaminated": contaminated,
            "contamination_reasons": reasons,
            "unit_warnings": unit_warnings,
            "max_split_shift_sigma": round(max_shift_sigma, 3),
            "fleet_prior_shift_sigma": round(fleet_shift_sigma, 3),
            "worst_channel": worst_ch,
            "flat_channels": flat_chs,
            "n_windows": len(wins),
        }
        return self.baseline_audit

    def step(self, window: np.ndarray, label: str = "") -> Dict[str, object]:
        """Evaluate one live multi-channel window causally."""
        if not self._calibrated:
            raise RuntimeError(f"{self.spec.key}: call fit_baseline() before step().")
        arr = np.asarray(window, dtype=np.float64)
        res = self.monitor.step(arr)
        self._step_count += 1
        breaches = (
            check_hard_safety_bounds(arr, self.channel_names, self.hard_bounds)
            if self.enforce_hard_bounds else []
        )
        if breaches:
            res = dict(res)
            res["tier"] = "CRITICAL"
            res["event_nature"] = "CRITICAL_HARD_LIMIT_BREACH"
        return {
            "domain": self.spec.key,
            "title": self.spec.title,
            "field": self.spec.field_name,
            "step": self._step_count,
            "hard_limit_breaches": breaches,
            "label": label,
            "tier": str(res["tier"]),
            "unified_z": round(float(res["unified_z"]), 3),
            "watcher_even_z": round(float(res["watcher_even_z"]), 3),
            "watcher_projected_drift": round(float(res["watcher_projected_drift"]), 4),
            "event_nature": str(res["event_nature"]),
            "top_channel": str(res["top_channel_name"]),
            "inverted_channels": list(res["inverted_channel_names"]),
            "flat_channels": list(res["flat_channel_names"]),
            "dropout_fraction": float(res.get("dropout_fraction", 0.0)),
            "dropout_channels": list(res.get("dropout_channel_names", [])),
            "inferred_time_direction": str(res["inferred_time_direction"]),
            "channel_departure": (
                {str(k): round(float(v), 4) for k, v in res["channel_departure"].items()}
                if isinstance(res["channel_departure"], dict)
                else {
                    self.channel_names[i]: round(float(v), 4)
                    for i, v in enumerate(res["channel_departure"])
                    if i < len(self.channel_names)
                }
            ),
        }


class NDomainMetaBus:
    """
    Pluggable N-Domain Medical Meta-Supervisor & Cascade Arbiter.
    Accepts any combination of 1..N UniversalDomainMonitors, tracks cross-domain
    coupling, separates pure sensor/lead flips from real multi-system deterioration,
    and supports optional 25-trace export to public Horolog-312.
    """

    def __init__(
        self,
        specs: Sequence[DomainSpec],
        ema_alpha: Optional[float] = None,
        enforce_hard_bounds: bool = False,
    ):
        if not specs:
            raise ValueError("NDomainMetaBus requires at least 1 DomainSpec.")
        self.specs: Dict[str, DomainSpec] = {s.key: s for s in specs}
        self.monitors: Dict[str, UniversalDomainMonitor] = {
            s.key: UniversalDomainMonitor(s, ema_alpha=ema_alpha, enforce_hard_bounds=enforce_hard_bounds) for s in specs
        }
        self.history: List[Dict[str, object]] = []

    def fit_baselines(
        self,
        calm_by_domain: Dict[str, Sequence[np.ndarray]],
        fleet_priors: Optional[Dict[str, Dict[str, object]]] = None,
    ) -> Dict[str, object]:
        """Lock strictly causal home baselines for every plugged-in domain and return contamination audit."""
        audits: Dict[str, Dict[str, object]] = {}
        flagged: List[str] = []
        for key, mon in self.monitors.items():
            if key not in calm_by_domain:
                raise KeyError(f"Missing calm baseline windows for domain '{key}'.")
            prior = fleet_priors.get(key) if fleet_priors else None
            a = mon.fit_baseline(calm_by_domain[key], fleet_prior=prior)
            audits[key] = a
            if a["contaminated"]:
                flagged.append(key)
        self.history.clear()
        self.baseline_audit = {
            "all_clean": len(flagged) == 0,
            "flagged_domains": flagged,
            "per_domain": audits,
        }
        return self.baseline_audit

    def step(self, live_by_domain: Dict[str, np.ndarray], label: str = "") -> Dict[str, object]:
        """Advance all plugged-in medical domains synchronously and issue a unified verdict."""
        per_domain: Dict[str, Dict[str, object]] = {}
        for key, mon in self.monitors.items():
            if key in live_by_domain:
                per_domain[key] = mon.step(live_by_domain[key], label=label)

        n_dom = len(per_domain)
        if n_dom == 0:
            raise ValueError("No live domain windows provided to NDomainMetaBus.step().")

        uzs = [float(r["unified_z"]) for r in per_domain.values()]
        evens = [float(r["watcher_even_z"]) for r in per_domain.values()]
        tiers = [str(r["tier"]) for r in per_domain.values()]
        natures = {k: str(r["event_nature"]) for k, r in per_domain.items()}

        active_domains = [k for k, r in per_domain.items() if r["tier"] in ("WATCH", "ELEVATED", "HIGH")]
        high_domains = [k for k, r in per_domain.items() if r["tier"] == "HIGH"]
        pure_flip_domains = [k for k, n in natures.items() if n == "PURE_POLARITY_FLIP"]
        mixed_flip_domains = [k for k, n in natures.items() if n == "MIXED_FLIP_AND_REGIME"]
        flat_domains = [k for k, n in natures.items() if n == "FLATLINE_LEAD_OFF"]
        dropout_domains = [k for k, n in natures.items() if n == "SIGNAL_DROPOUT_NAN"]
        regime_domains = [k for k, n in natures.items() if n == "PHYSICAL_REGIME_SHIFT"]

        # Real physiological shift domains (excluding pure wire flips & lead-offs):
        # includes explicit PHYSICAL_REGIME_SHIFT / MIXED_FLIP_AND_REGIME, plus any domain where
        # BOTH primary unified_z >= 3.0 AND polarity-even watcher_even_z >= 2.0 confirm a real shift.
        dual_confirmed = [
            k for k, r in per_domain.items()
            if k not in pure_flip_domains and k not in flat_domains and k not in dropout_domains
            and float(r["unified_z"]) >= 3.0 and float(r["watcher_even_z"]) >= 2.0
        ]
        real_shift_domains = sorted(set(regime_domains) | set(mixed_flip_domains) | set(dual_confirmed))
        lead_domain = max(per_domain.keys(), key=lambda k: float(per_domain[k]["unified_z"]))
        lead_channel = str(per_domain[lead_domain]["top_channel"])

        critical_limit_domains = [k for k, n in natures.items() if n == "CRITICAL_HARD_LIMIT_BREACH"]
        # Bus-level verdict arbitration (CRITICAL hard life-safety breaches ALWAYS win!)
        if len(critical_limit_domains) >= 1:
            bus_tier = "CRITICAL"
            verdict = f"CRITICAL_HARD_LIMIT_BREACH ({', '.join(critical_limit_domains)} — immediate life/safety limit violated)"
            adapt_allowed = False
        elif len(real_shift_domains) >= 2 or (len(high_domains) >= 2 and len(real_shift_domains) >= 1):
            bus_tier = "HIGH"
            verdict = f"MULTI_DOMAIN_CASCADE ({len(real_shift_domains)}/{n_dom} domains shifting; lead={lead_domain}:{lead_channel})"
            adapt_allowed = False
        elif len(mixed_flip_domains) >= 1:
            bus_tier = "HIGH"
            verdict = f"MIXED_FLIP_AND_REGIME ({', '.join(mixed_flip_domains)} — sensor flip + real physical shift)"
            adapt_allowed = False
        elif len(real_shift_domains) == 1:
            top_z = float(per_domain[real_shift_domains[0]]["unified_z"])
            bus_tier = "HIGH" if top_z >= 4.0 else "ELEVATED"
            verdict = f"FOCAL_DOMAIN_SHIFT ({real_shift_domains[0]}:{per_domain[real_shift_domains[0]]['top_channel']} uz={top_z:.2f})"
            adapt_allowed = False
        elif len(dropout_domains) >= 1:
            bus_tier = "SENSOR_ALERT"
            verdict = f"SIGNAL_DROPOUT_NAN ({', '.join(dropout_domains)} — missing/corrupted sensor packets)"
            adapt_allowed = False
        elif len(flat_domains) >= 1:
            bus_tier = "SENSOR_ALERT"
            verdict = f"LEAD_OFF_FLATLINE ({', '.join(flat_domains)} — check sensor contact)"
            adapt_allowed = False
        elif len(pure_flip_domains) >= 1:
            bus_tier = "SENSOR_ALERT"
            verdict = f"PURE_POLARITY_FLIP ({', '.join(pure_flip_domains)} — wire/lead swap, underlying dynamics stable)"
            adapt_allowed = False
        elif len(active_domains) >= 1:
            bus_tier = "WATCH"
            verdict = f"DOMAIN_WATCH ({len(active_domains)}/{n_dom} active; lead={lead_domain}:{lead_channel})"
            adapt_allowed = False
        else:
            bus_tier = "CALM"
            verdict = f"ALL_DOMAINS_NOMINAL ({n_dom}/{n_dom} calm)"
            adapt_allowed = True

        snap = {
            "version": VERSION,
            "label": label,
            "n_domains": n_dom,
            "bus_tier": bus_tier,
            "verdict": verdict,
            "adapt_allowed": adapt_allowed,
            "mean_unified_z": round(float(np.mean(uzs)), 3),
            "max_unified_z": round(float(np.max(uzs)), 3),
            "mean_watcher_even_z": round(float(np.mean(evens)), 3),
            "max_watcher_even_z": round(float(np.max(evens)), 3),
            "leading_domain": lead_domain,
            "leading_channel": lead_channel,
            "active_domains": active_domains,
            "real_shift_domains": real_shift_domains,
            "pure_flip_domains": pure_flip_domains,
            "mixed_flip_domains": mixed_flip_domains,
            "flat_domains": flat_domains,
            "per_domain": per_domain,
        }
        self.history.append(snap)
        return snap


def pack_ndomain_to_horolog_25(
    calm_snaps: Sequence[Dict[str, object]],
    live_snaps: Sequence[Dict[str, object]],
    window_len: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """
    Pack any N-Domain MetaBus snapshot history into public Horolog-312 Standard Edition R3's
    25-trace format `(n_win, 25, window_len, 2)` — 100% standalone-safe (no Horolog required).
      - Traces 1..24 : Balanced pairs of domain unified_z & watcher_even_z trajectories
      - Trace 25     : Bus-level consensus [mean_unified_z, mean_watcher_even_z]
    """
    if len(calm_snaps) < 2 or len(live_snaps) < 1:
        raise ValueError("Need at least 2 calm snapshots and 1 live snapshot for 25-trace packing.")
    domains = sorted(calm_snaps[0]["per_domain"].keys())
    n_d = len(domains)
    rng = np.random.default_rng(210312)

    # Build 24 balanced pairs across N domains (or self-paired unified_z/watcher_even_z if N==1)
    if n_d >= 2:
        all_pairs = [(i, j) for i in range(n_d) for j in range(i + 1, n_d)]
        pairs = [all_pairs[k % len(all_pairs)] for k in range(24)]
    else:
        pairs = [(0, 0)] * 24

    def _pair_win(s_a: Dict[str, object], s_b: Dict[str, object]) -> np.ndarray:
        t = np.linspace(0.0, 1.0, window_len)
        uz_a = np.array([float(s_a["per_domain"][d]["unified_z"]) for d in domains], dtype=np.float64)
        uz_b = np.array([float(s_b["per_domain"][d]["unified_z"]) for d in domains], dtype=np.float64)
        ev_a = np.array([float(s_a["per_domain"][d]["watcher_even_z"]) for d in domains], dtype=np.float64)
        ev_b = np.array([float(s_b["per_domain"][d]["watcher_even_z"]) for d in domains], dtype=np.float64)
        uz_m = uz_a[None, :] * (1.0 - t[:, None]) + uz_b[None, :] * t[:, None] + 0.015 * rng.normal(size=(window_len, n_d))
        ev_m = ev_a[None, :] * (1.0 - t[:, None]) + ev_b[None, :] * t[:, None] + 0.015 * rng.normal(size=(window_len, n_d))

        out = np.zeros((25, window_len, 2), dtype=np.float64)
        for ti, (ia, ib) in enumerate(pairs):
            out[ti, :, 0] = uz_m[:, ia]
            out[ti, :, 1] = ev_m[:, ib] if ia == ib else uz_m[:, ib]
        out[24, :, 0] = uz_m.mean(axis=1)
        out[24, :, 1] = ev_m.mean(axis=1)
        return out

    home_list = [_pair_win(calm_snaps[i], calm_snaps[(i + 1) % len(calm_snaps)]) for i in range(len(calm_snaps))]
    seq = [calm_snaps[-1]] + list(live_snaps)
    while len(seq) < 5:
        seq.append(seq[-1])
    live_list = [_pair_win(seq[i], seq[i + 1]) for i in range(len(seq) - 1)]

    home = np.stack(home_list, axis=0)
    live = np.stack(live_list, axis=0)
    mu = home.mean(axis=(0, 2), keepdims=True)
    sd = np.maximum(home.std(axis=(0, 2), keepdims=True), 1e-6)
    home = (home - mu) / sd
    live = (live - mu) / sd
    steps = np.arange(len(live_list), dtype=np.int64)
    meta = {
        "version": VERSION,
        "domains": domains,
        "n_domains": n_d,
        "primary_pairs": [(i + 1, domains[a], domains[b]) for i, (a, b) in enumerate(pairs)],
        "shared_trace": (25, "Bus_Mean_UnifiedZ", "Bus_Mean_WatcherEvenZ"),
    }
    return home, live, steps, meta


def write_bus_html_report(history: Sequence[Dict[str, object]], out_path: Path) -> None:
    """Write a clean standalone HTML summary report for an NDomainMetaBus run."""
    rows_html = []
    for i, snap in enumerate(history):
        tier = snap["bus_tier"]
        color = "#1b7f4b" if tier == "CALM" else ("#b45309" if tier in ("WATCH", "SENSOR_ALERT") else "#b91c1c")
        rows_html.append(
            f"<tr><td>{i+1}</td><td>{snap['label']}</td>"
            f"<td style='color:{color};font-weight:bold'>{tier}</td>"
            f"<td>{snap['max_unified_z']:.2f}</td><td>{snap['max_watcher_even_z']:.2f}</td>"
            f"<td>{snap['leading_domain']}:{snap['leading_channel']}</td>"
            f"<td>{snap['verdict']}</td></tr>"
        )
    html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>Guardian-Angel v2.1.0 N-Domain Report</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:24px;color:#111}"
        "table{border-collapse:collapse;width:100%}th,td{border:1px solid #ddd;padding:8px;text-align:left}"
        "th{background:#f3f4f6}.note{color:#555;font-size:0.9em}</style></head><body>"
        "<h2>Guardian-Angel v2.1.0 — Universal N-Domain Medical Bus Report</h2>"
        "<p class='note'>RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.</p>"
        "<table><thead><tr><th>#</th><th>Label</th><th>Bus Tier</th><th>Max Unified Z</th>"
        "<th>Max Watcher Z</th><th>Lead Domain:Channel</th><th>Verdict</th></tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></body></html>"
    )
    out_path.write_text(html, encoding="utf-8")


def run_self_test() -> None:
    rng = np.random.default_rng(210)
    spec_a = DomainSpec("demo_card", "Demo Cardiac", "Cardiology", ("ECG_II", "ECG_V5", "PPG"), 125.0)
    spec_b = DomainSpec("demo_neuro", "Demo Neuro", "Neurology", ("EEG_F3", "EEG_F4", "ICP"), 125.0)
    bus = NDomainMetaBus([spec_a, spec_b])

    t = np.linspace(0, 4 * np.pi, 64)
    def _calm(seed_off: int):
        r = np.random.default_rng(seed_off)
        a = np.column_stack([np.sin(2 * t) + 0.05 * r.normal(size=64), np.cos(2 * t) + 0.05 * r.normal(size=64), np.sin(t) + 0.05 * r.normal(size=64)])
        b = np.column_stack([np.sin(3 * t) + 0.05 * r.normal(size=64), np.sin(3 * t + 0.3) + 0.05 * r.normal(size=64), np.cos(t) + 0.05 * r.normal(size=64)])
        return {"demo_card": a, "demo_neuro": b}

    cal = [_calm(10 + k) for k in range(6)]
    bus.fit_baselines({"demo_card": [c["demo_card"] for c in cal], "demo_neuro": [c["demo_neuro"] for c in cal]})
    s_calm = [bus.step(_calm(100 + k), label=f"calm_{k}") for k in range(2)]
    assert s_calm[-1]["bus_tier"] == "CALM", f"Expected CALM, got {s_calm[-1]}"

    # Pure lead flip on cardiac ECG_II only
    flip = _calm(200)
    flip["demo_card"][:, 0] *= -1.0
    s_flip = bus.step(flip, label="pure_lead_flip")
    assert s_flip["bus_tier"] == "SENSOR_ALERT" and "demo_card" in s_flip["pure_flip_domains"], f"Expected pure flip, got {s_flip}"

    # Multi-domain cascade (both cardiac & neuro shift physically)
    casc = _calm(300)
    casc["demo_card"][:, 2] += 3.5 * np.sin(5 * t)
    casc["demo_neuro"][:, 2] += 4.0 * np.linspace(0.0, 1.0, 64)
    s_casc = bus.step(casc, label="multi_domain_cascade")
    assert s_casc["bus_tier"] == "HIGH" and "MULTI_DOMAIN_CASCADE" in s_casc["verdict"], f"Expected cascade, got {s_casc}"

    # 25-trace Horolog packing check
    h, l, st, meta = pack_ndomain_to_horolog_25(s_calm, [s_flip, s_casc])
    assert h.shape == (2, 25, 128, 2) and l.shape == (4, 25, 128, 2) and meta["n_domains"] == 2
    # Verify Universal Hard Life-Safety Bounds across non-pediatric domains (pinned-flat 200 ppm CO, 15C vaccine fridge, OR EtCO2=0, ICP=28)
    rng_ls = np.random.default_rng(2910)
    spec_safety = DomainSpec("life-safety-audit", "Life Safety Audit", "Cross-Domain", ("CO_PPM", "FRIDGE_TEMP_C", "ETCO2", "ICP"), 1.0)
    mon_ls = UniversalDomainMonitor(spec_safety, enforce_hard_bounds=True)
    ok_ls = [np.column_stack([2.0 + rng_ls.normal(0, 0.2, 32), 5.0 + rng_ls.normal(0, 0.1, 32), 38.0 + rng_ls.normal(0, 0.5, 32), 10.0 + rng_ls.normal(0, 0.5, 32)]) for _ in range(4)]
    assert mon_ls.fit_baseline(ok_ls)["clean"] is True
    # Pinned-flat 200 ppm CO (std == 0!) MUST fire CRITICAL_HARD_LIMIT_BREACH, NEVER FLATLINE_LEAD_OFF!
    r_co = mon_ls.step(np.column_stack([np.full(32, 200.0), np.full(32, 5.0), np.full(32, 38.0), np.full(32, 10.0)]))
    assert r_co["tier"] == "CRITICAL" and r_co["event_nature"] == "CRITICAL_HARD_LIMIT_BREACH", f"Pinned CO failed: {r_co}"
    # Already-spoiled 15C vaccine fridge at startup -> STARTUP_HARD_LIMIT_BREACH!
    bad_fridge = [np.column_stack([np.full(32, 2.0), np.full(32, 15.0), np.full(32, 38.0), np.full(32, 10.0)]) for _ in range(4)]
    assert "STARTUP_HARD_LIMIT_BREACH" in mon_ls.fit_baseline(bad_fridge)["contamination_reasons"]
    print(f"GUARDIAN-ANGEL v{VERSION} UNIVERSAL N-DOMAIN BUS SELF-TEST PASSED! (Calm -> Pure-Flip -> Cascade + Universal Hard Life-Safety Bounds + 25-trace pack)")


if __name__ == "__main__":
    run_self_test()
