#!/usr/bin/env python3
"""
Guardian-Angel v2.4.0 — The Guardian-Angel Army (4-Tier Command Chain) + 1 Horolog ("The General").

100% STANDALONE BY DEFAULT (Pure NumPy, zero Horolog download required) with
full-capacity 50-channel handoff to public Horolog-312 Standard Edition R3 ("The General"):

  4-TIER HIERARCHICAL COMMAND CHAIN (Zero Blind Spots at Any Scale):
    - Tier 1 — Frontline Angels (Soldiers) : 25..1,000+ individual medical/sensor units (5,000+ live channels),
                                             each running the standalone dual-layer Primary + Polarity-Even Watcher.
    - Tier 2 — Sergeants (Squad Leaders)   : Supervise squads of frontline Angels, separating pure wire swaps
                                             & flatlines from real physical shifts at the squad level.
    - Tier 3 — 24 Colonels (Ward Officers) : Exactly 24 officers mapping 1-to-1 onto Horolog-312's 24 Primary
                                             primary Horolog traces (48 channels total: ch0 = brigade peak real shift,
                                             ch1 = brigade watcher/consensus drift) so NO unit is ever dropped!
    - Tier 4 — 1 Horolog General (312 connections): Watches all 24 Colonels + Trace 25 (HQ Strategic Consensus:
                                             [army_peak_z, active_brigade_fraction]) = 50 full command channels,
                                             using Horolog's 288 watchers to spot cross-brigade cascades!

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR CERTIFIED SAFETY DEVICE.
"""

import argparse
import time
import tracemalloc
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from guardian_angel_domain_bus import DomainSpec, NDomainMetaBus
from guardian_angel_horolog_bridge import locate_public_horolog_cli
from guardian_angel_medical_specialties import MEDICAL_SPECIALTIES, _gen_synthetic_window
from guardian_angel_sensor_domains import SENSOR_DIVISIONS
from guardian_angel_human_ai_safety import HUMAN_AI_SAFETY_DIVISIONS
from guardian_angel_child_life_safety import CHILD_LIFE_SAFETY_DIVISIONS
from guardian_angel_expanded_corps import EXPANDED_CORPS_DIVISIONS
from guardian_angel_legion import LEGION_DIVISIONS

VERSION = "3.1.0"

CORE_MEDICAL_7: Dict[str, DomainSpec] = {
    "nicu":   DomainSpec("nicu",   "NICU Neonatal EEG",   "Neonatology",   ("Fp1", "Fp2", "C3", "C4", "O1", "O2"), 128.0),
    "womb":   DomainSpec("womb",   "Womb Fetal ECG",      "Prenatal",      ("FECG1", "FECG2", "FECG3", "FECG4", "MECG"), 125.0),
    "birth":  DomainSpec("birth",  "Birth-Watch CTG",     "Obstetrics",    ("FHR", "TOCO", "FHR_VAR"), 4.0),
    "night":  DomainSpec("night",  "Night-Watch Ped EEG", "Ped Neuro",     ("F3", "F4", "P3", "P4", "Cz"), 128.0),
    "heart":  DomainSpec("heart",  "Heart-Watch ECG",     "Cardiology",    ("ECG_II", "ECG_V1", "ECG_V5"), 125.0),
    "breath": DomainSpec("breath", "Breath-Watch Apnea",  "Pulmonology",   ("RESP", "PLETH", "SpO2"), 25.0),
    "sepsis": DomainSpec("sepsis", "Sepsis-Watch ICU",    "Critical Care", ("HR", "PULSE", "RESP", "SpO2", "TEMP"), 1.0),
}

ARMY_25_DIVISIONS: Dict[str, DomainSpec] = {}
ARMY_25_DIVISIONS.update(CORE_MEDICAL_7)
ARMY_25_DIVISIONS.update(MEDICAL_SPECIALTIES)
ARMY_25_DIVISIONS.update(SENSOR_DIVISIONS)
ARMY_25_DIVISIONS.update(HUMAN_AI_SAFETY_DIVISIONS)
ARMY_25_DIVISIONS.update(CHILD_LIFE_SAFETY_DIVISIONS)
ARMY_25_DIVISIONS.update(EXPANDED_CORPS_DIVISIONS)
ARMY_25_DIVISIONS.update(LEGION_DIVISIONS)
ARMY_ALL_DIVISIONS = ARMY_25_DIVISIONS


class GuardianAngelArmy:
    """
    Scalable 4-Tier Guardian-Angel Army:
      Frontline Angels -> Sergeants (Squad Leaders) -> 24 Colonels -> 1 Horolog General.
    Scales cleanly from 25 divisions (134 ch) up to 1,000+ units (5,360+ ch) on a single CPU core.
    """

    def __init__(
        self,
        division_keys: Optional[Sequence[str]] = None,
        custom_specs: Optional[Sequence[DomainSpec]] = None,
        ema_alpha: Optional[float] = None,
        squad_size: int = 4,
    ):
        if custom_specs is not None:
            specs = list(custom_specs)
        elif division_keys is None:
            specs = list(ARMY_25_DIVISIONS.values())
        else:
            specs = [ARMY_25_DIVISIONS[k] for k in division_keys]
        self.specs = specs
        self.squad_size = max(1, int(squad_size))
        self.bus = NDomainMetaBus(specs, ema_alpha=ema_alpha)
        self._build_command_hierarchy()

    def _build_command_hierarchy(self) -> None:
        """Organize all frontline Angels into Sergeants (squads) and 24 Colonels (brigades)."""
        keys = [s.key for s in self.specs]
        # Tier 2: Sergeants (each commands up to `squad_size` frontline Angels)
        self.sergeants: Dict[str, List[str]] = {}
        for idx in range(0, len(keys), self.squad_size):
            sgt_id = f"SGT-{len(self.sergeants) + 1:03d}"
            self.sergeants[sgt_id] = keys[idx : idx + self.squad_size]

        # Tier 3: Exactly 24 Colonels (1-to-1 with Horolog-312's 24 Primary Traces / 312 connections)
        sgt_ids = list(self.sergeants.keys())
        self.colonels: Dict[str, List[str]] = {f"COL-{i + 1:02d}": [] for i in range(24)}
        for idx, sgt_id in enumerate(sgt_ids):
            col_id = f"COL-{(idx % 24) + 1:02d}"
            self.colonels[col_id].append(sgt_id)

    @classmethod
    def deploy_scaled_fleet(cls, n_units: int, ema_alpha: Optional[float] = None, squad_size: int = 4) -> "GuardianAngelArmy":
        """Deploy an N-unit fleet (e.g., 100, 500, or 1,000 beds/assets) organized under Sergeants & 24 Colonels."""
        base = list(ARMY_25_DIVISIONS.values())
        specs: List[DomainSpec] = []
        for idx in range(int(n_units)):
            b = base[idx % len(base)]
            specs.append(
                DomainSpec(
                    key=f"U{idx+1:04d}_{b.key}",
                    title=f"Unit {idx+1:04d} — {b.title}",
                    field_name=b.field_name,
                    channels=b.channels,
                    min_fs_hz=b.min_fs_hz,
                    default_window=b.default_window,
                    ema_alpha=b.ema_alpha,
                )
            )
        return cls(custom_specs=specs, ema_alpha=ema_alpha, squad_size=squad_size)

    def fit_baselines(self, calm_by_division: Dict[str, Sequence[np.ndarray]]) -> Dict[str, object]:
        return self.bus.fit_baselines(calm_by_division)

    def step(self, live_by_division: Dict[str, np.ndarray], label: str = "") -> Dict[str, object]:
        """Advance all frontline Angels, roll up through Sergeants -> 24 Colonels, and return HQ snapshot."""
        snap = self.bus.step(live_by_division, label=label)
        per_dom = snap["per_domain"]
        real_set = set(snap["real_shift_domains"])
        flip_set = set(snap["pure_flip_domains"])
        flat_set = set(snap["flat_domains"])

        # Tier 2 Rollup: Sergeants
        sgt_reports: Dict[str, Dict[str, object]] = {}
        for sgt_id, members in self.sergeants.items():
            active_m = [k for k in members if k in per_dom]
            if not active_m:
                continue
            uzs = [float(per_dom[k]["unified_z"]) for k in active_m]
            evs = [float(per_dom[k]["watcher_even_z"]) for k in active_m]
            real_m = [k for k in active_m if k in real_set]
            flip_m = [k for k in active_m if k in flip_set]
            flat_m = [k for k in active_m if k in flat_set]
            lead_u = max(active_m, key=lambda k: float(per_dom[k]["unified_z"]))
            # Real-shift peak excludes pure wire swaps & flatlines so sensor faults don't masquerade as cascades
            real_peak_z = max((float(per_dom[k]["unified_z"]) for k in real_m), default=0.0)
            sgt_reports[sgt_id] = {
                "n_units": len(active_m),
                "peak_z": round(max(uzs), 3),
                "real_peak_z": round(real_peak_z, 3),
                "mean_even_z": round(float(np.mean(evs)), 3),
                "max_even_z": round(max(evs), 3),
                "real_count": len(real_m),
                "flip_count": len(flip_m),
                "flat_count": len(flat_m),
                "lead_unit": lead_u,
            }

        # Tier 3 Rollup: 24 Colonels (1-to-1 with Horolog-312's 24 Primary Traces / 312 connections)
        col_reports: Dict[str, Dict[str, object]] = {}
        active_colonels = 0
        for col_id, sgt_list in self.colonels.items():
            sgts = [sgt_reports[s] for s in sgt_list if s in sgt_reports]
            if not sgts:
                col_reports[col_id] = {
                    "n_sergeants": 0, "n_units": 0, "ch0_brigade_peak_z": 0.0,
                    "ch1_brigade_watcher_z": 0.0, "real_count": 0, "flip_count": 0,
                    "flat_count": 0, "lead_unit": "NONE", "status": "STANDBY",
                }
                continue
            real_cnt = sum(int(s["real_count"]) for s in sgts)
            flip_cnt = sum(int(s["flip_count"]) for s in sgts)
            flat_cnt = sum(int(s["flat_count"]) for s in sgts)
            peak_z = max(float(s["peak_z"]) for s in sgts)
            real_peak_z = max(float(s["real_peak_z"]) for s in sgts)
            max_ev = max(float(s["max_even_z"]) for s in sgts)
            lead_sgt = max(sgts, key=lambda s: float(s["peak_z"]))
            # ch0 carries peak real urgency (falls back to peak_z for calm baseline variance); ch1 carries watcher even drift
            ch0_val = real_peak_z if real_cnt > 0 else peak_z
            status = "CRISIS" if real_cnt > 0 else ("SENSOR_ALERT" if (flip_cnt > 0 or flat_cnt > 0) else "NOMINAL")
            if status != "NOMINAL":
                active_colonels += 1
            col_reports[col_id] = {
                "n_sergeants": len(sgts),
                "n_units": sum(int(s["n_units"]) for s in sgts),
                "ch0_brigade_peak_z": round(ch0_val, 3),
                "ch1_brigade_watcher_z": round(max_ev, 3),
                "real_count": real_cnt,
                "flip_count": flip_cnt,
                "flat_count": flat_cnt,
                "lead_unit": str(lead_sgt["lead_unit"]),
                "status": status,
            }

        snap["command_chain"] = {
            "n_angels": len(per_dom),
            "n_sergeants": len(sgt_reports),
            "n_colonels": 24,
            "active_colonels": active_colonels,
            "crisis_colonels": [c for c, r in col_reports.items() if r["status"] == "CRISIS"],
            "sensor_alert_colonels": [c for c, r in col_reports.items() if r["status"] == "SENSOR_ALERT"],
            "colonels": col_reports,
        }
        return snap


def pack_army_to_horolog_general(
    calm_snaps: Sequence[Dict[str, object]],
    live_snaps: Sequence[Dict[str, object]],
    window_len: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """
    Pack the 4-Tier Army's 24 Colonels + HQ Strategic Consensus directly onto
    Horolog-312 ("The General")'s full 25-trace (50-channel) capacity `(n_win, 25, window_len, 2)`:
      - Traces 1..24 : COL-01 .. COL-24 (ch0 = brigade peak shift, ch1 = brigade watcher drift)
                       so EVERY frontline Angel in a 25..1,000+ unit Army is represented with ZERO drops!
      - Trace 25     : HQ Strategic Consensus (ch0 = army_max_unified_z, ch1 = active_colonel_fraction)
    100% standalone-safe (does NOT require Horolog to be installed).
    """
    if len(calm_snaps) < 2 or len(live_snaps) < 1:
        raise ValueError("Need at least 2 calm snapshots and 1 live snapshot.")
    has_chain = "command_chain" in calm_snaps[0]
    col_ids = [f"COL-{i + 1:02d}" for i in range(24)]
    rng = np.random.default_rng(24312)

    def _to_win(s_a: Dict[str, object], s_b: Dict[str, object]) -> np.ndarray:
        t = np.linspace(0.0, 1.0, window_len)
        out = np.zeros((25, window_len, 2), dtype=np.float64)
        if has_chain:
            ca = s_a["command_chain"]["colonels"]
            cb = s_b["command_chain"]["colonels"]
            for ti, cid in enumerate(col_ids):
                v0 = float(ca[cid]["ch0_brigade_peak_z"]) * (1.0 - t) + float(cb[cid]["ch0_brigade_peak_z"]) * t
                v1 = float(ca[cid]["ch1_brigade_watcher_z"]) * (1.0 - t) + float(cb[cid]["ch1_brigade_watcher_z"]) * t
                out[ti, :, 0] = v0 + 0.015 * rng.normal(size=window_len)
                out[ti, :, 1] = v1 + 0.015 * rng.normal(size=window_len)
            f_a = float(s_a["command_chain"]["active_colonels"]) / 24.0
            f_b = float(s_b["command_chain"]["active_colonels"]) / 24.0
            out[24, :, 0] = float(s_a["max_unified_z"]) * (1.0 - t) + float(s_b["max_unified_z"]) * t + 0.015 * rng.normal(size=window_len)
            out[24, :, 1] = f_a * (1.0 - t) + f_b * t + 0.015 * rng.normal(size=window_len)
        else:
            keys = sorted(s_a["per_domain"].keys())
            for ti in range(24):
                k = keys[ti % len(keys)]
                da, db = s_a["per_domain"][k], s_b["per_domain"][k]
                out[ti, :, 0] = float(da["unified_z"]) * (1.0 - t) + float(db["unified_z"]) * t + 0.015 * rng.normal(size=window_len)
                out[ti, :, 1] = float(da["watcher_even_z"]) * (1.0 - t) + float(db["watcher_even_z"]) * t + 0.015 * rng.normal(size=window_len)
            out[24, :, 0] = float(s_a["mean_unified_z"]) * (1.0 - t) + float(s_b["mean_unified_z"]) * t + 0.015 * rng.normal(size=window_len)
            out[24, :, 1] = float(s_a["mean_watcher_even_z"]) * (1.0 - t) + float(s_b["mean_watcher_even_z"]) * t + 0.015 * rng.normal(size=window_len)
        return out

    home_list = [_to_win(calm_snaps[i], calm_snaps[(i + 1) % len(calm_snaps)]) for i in range(len(calm_snaps))]
    seq = [calm_snaps[-1]] + list(live_snaps)
    while len(seq) < 5:
        seq.append(seq[-1])
    live_list = [_to_win(seq[i], seq[i + 1]) for i in range(len(seq) - 1)]

    home = np.stack(home_list, axis=0)
    live = np.stack(live_list, axis=0)
    mu = home.mean(axis=(0, 2), keepdims=True)
    sd = np.maximum(home.std(axis=(0, 2), keepdims=True), 1e-6)
    home = (home - mu) / sd
    live = (live - mu) / sd
    steps = np.arange(len(live_list), dtype=np.int64)
    meta = {
        "version": VERSION,
        "mode": "4tier_army_24colonels_plus_1_horolog_general",
        "n_angels_covered": int(calm_snaps[0]["n_domains"]),
        "n_sergeants": int(calm_snaps[0]["command_chain"]["n_sergeants"]) if has_chain else 0,
        "primary_24_officers": col_ids,
        "trace_25": "HQ_Strategic_Consensus (army_max_unified_z, active_colonel_fraction)",
    }
    return home, live, steps, meta




THEATER_ASSIGNMENT_RULES = (
    ("HOROLOG-NICU-BIRTH", ("nicu", "womb", "birth", "maternal", "postpartum", "sids-", "fetal-", "labor-", "infant-")),
    ("HOROLOG-PEDIATRIC", ("night", "picu", "ped-", "daycare", "playground", "hotcar", "pool-drown", "school-", "youth-pool")),
    ("HOROLOG-CRITICAL-CARE", ("heart", "breath", "sepsis", "or-watch", "neuro-icu", "dialysis", "trauma", "onco-cardio", "burn-icu", "stroke-", "pulm-embolism", "ventilator", "transplant", "pacemaker", "gi-bleed", "opioid-", "heatstroke-er", "hypothermia", "blood-transfusion", "ambulance-ems", "icu-", "er-", "flight-medevac", "radiology-safety")),
    ("HOROLOG-CHRONIC-HOME", ("sleep-watch", "epilepsy", "gait", "metabolic", "elder-", "home-", "insulin-pump", "prosthetic-bci")),
    ("HOROLOG-PUBLIC-HEALTH", ("water-watch", "coldchain", "epidemic", "indoor-safety", "smoke-shelter", "hospital-o2", "lead-water", "algal-", "well-water", "desalination", "grain-silo", "food-pasteur", "pharma-", "bloodbank", "mosquito-", "septic-", "shelter-power", "municipal-water", "dialysis-water", "vaccine-ultra", "insulin-supply", "hospital-neg", "hospital-sterilizer", "hospital-med-gas", "school-cafeteria", "meat-slaughter", "wastewater-", "clinic-solar", "refugee-camp", "heat-cooling")),
    ("HOROLOG-ENVIRONMENT", ("wildfire-watch", "pollen-", "fenceline-", "wildfire-pm25", "urban-ozone", "landfill-", "acid-mine", "coral-ocean", "river-oil", "pesticide-", "volcanic-vog", "urban-heat", "mold-damp", "arctic-permafrost", "glacial-lake", "drought-fire", "ocean-watch", "heatwave")),
    ("HOROLOG-DISASTER", ("hydro-", "seismic", "hazard-net", "tornado", "dam-", "earthquake", "volcano", "avalanche", "landslide", "hurricane", "ice-storm", "dust-storm", "lightning", "rip-current", "space-weather", "sinkhole", "flash-flood", "tsunami-", "wildfire-ember", "debris-flow", "derecho-", "blizzard-", "hail-", "levee-", "coastal-cliff", "rockfall-", "solar-emp", "meteor-")),
    ("HOROLOG-ENERGY-GRID", ("grid-watch", "battery-watch", "pipeline-", "substation-", "nuclear-", "ev-charger", "bess-", "hospital-ups", "hydrogen-", "lng-cryo", "wind-turbine", "solar-inverter", "hydro-penstock", "geothermal-", "overhead-line", "underground-vault", "district-steam", "microgrid-", "refinery-flare", "plant-watch")),
    ("HOROLOG-TRANSIT-MOBILITY", ("aero-watch", "structural-watch", "rail-", "schoolbus", "tunnel-", "bridge-", "elevator-", "maritime-hull", "aviation-", "metro-third", "hazmat-tanker", "ferry-lithium", "port-crane", "runway-ice", "aircraft-battery", "cablecar-", "suspension-bridge", "parking-garage", "ev-tunnel", "ambulance-fleet")),
    ("HOROLOG-WORKER-INDUSTRY", ("industrial-watch", "mine-", "lifesupport", "responder", "crane-", "confined-space", "coldstorage", "firefighter-", "wildland-crew", "diver-commercial", "trench-collapse", "scaffold-wind", "chem-", "foundry-", "sawmill-", "manure-pit", "cold-room", "shipyard-", "biolab-", "semiconductor-")),
    ("HOROLOG-CYBER-INFRA", ("datacenter-", "scada-plc", "gnss-spoof", "edge-sensor", "hospital-ehr", "med-device-network", "dispatch-911", "water-scada", "grid-synchrophasor", "atc-adsb", "maritime-ais", "telecom-cell", "subsea-cable", "satellite-ground", "ntp-time", "tls-cert", "iot-firmware", "ai-power-grid", "ai-hardware")),
    ("HOROLOG-AI-ROBOTICS", ("robotics", "ai-", "embodied-ai", "surgical-bot", "av-", "drone-", "llm-safety", "rag-poison", "cobot-", "robot-", "rov-", "closed-loop-")),
)


def classify_theater(division_key: str) -> str:
    for theater, prefixes in THEATER_ASSIGNMENT_RULES:
        if any(division_key.startswith(p) for p in prefixes):
            return theater
    return "HOROLOG-WORKER-INDUSTRY"


class MultiHorologCommand:
    """
    13-Horolog Multi-General High Command (12 Theater Horolog Generals + 1 Supreme Joint General = 13 x 312 = 4,056 connections):
      - Each of the 12 Theater Horolog Generals commands its own dedicated GuardianAngelArmy
        (Frontline Angels -> Sergeants -> 24 Theater Colonels -> 25-trace Horolog-312 pack).
      - Horolog General #13 (HOROLOG-SUPREME) fuses all 12 Theater Horolog Generals 1-to-1 into
        24 Primary Traces (12 Theaters x 2 Traces = 24) + Trace 25 Global Strategic Consensus!
    """

    def __init__(self, specs: Optional[Sequence[DomainSpec]] = None, ema_alpha: Optional[float] = None):
        use_specs = list(specs) if specs is not None else list(ARMY_ALL_DIVISIONS.values())
        self.by_theater: Dict[str, List[DomainSpec]] = {t: [] for t, _ in THEATER_ASSIGNMENT_RULES}
        for s in use_specs:
            self.by_theater[classify_theater(s.key)].append(s)
        self.theater_armies: Dict[str, GuardianAngelArmy] = {
            t: GuardianAngelArmy(custom_specs=t_specs, ema_alpha=ema_alpha)
            for t, t_specs in self.by_theater.items()
            if t_specs
        }
        self.n_horologs = len(self.theater_armies) + 1  # 12 Theater Generals + 1 Supreme Joint General = 13!
        self.total_connections = self.n_horologs * 312

    def fit_baselines(self, calm_by_division: Dict[str, Sequence[np.ndarray]]) -> Dict[str, object]:
        audits = {}
        for t, army in self.theater_armies.items():
            sub = {s.key: calm_by_division[s.key] for s in army.specs if s.key in calm_by_division}
            audits[t] = army.fit_baselines(sub)
        return {"all_clean": all(a["all_clean"] for a in audits.values()), "theaters": audits}

    def step(self, live_by_division: Dict[str, np.ndarray], label: str = "") -> Dict[str, object]:
        theater_snaps = {}
        crisis_theaters = []
        total_real = 0
        total_flips = 0
        total_flats = 0
        max_z = 0.0
        for t, army in self.theater_armies.items():
            sub = {s.key: live_by_division[s.key] for s in army.specs if s.key in live_by_division}
            snap = army.step(sub, label=label)
            theater_snaps[t] = snap
            if snap["real_shift_domains"]:
                crisis_theaters.append(t)
            total_real += len(snap["real_shift_domains"])
            total_flips += len(snap["pure_flip_domains"])
            total_flats += len(snap["flat_domains"])
            max_z = max(max_z, float(snap["max_unified_z"]))

        if len(crisis_theaters) >= 2:
            supreme_tier = "HIGH"
            supreme_verdict = f"CROSS_THEATER_PLANETARY_CASCADE ({len(crisis_theaters)}/{len(self.theater_armies)} Horolog Theaters in crisis)"
        elif len(crisis_theaters) == 1:
            supreme_tier = "HIGH" if max_z >= 4.0 else "ELEVATED"
            supreme_verdict = f"SINGLE_THEATER_CRISIS ({crisis_theaters[0]})"
        elif total_flips > 0 or total_flats > 0:
            supreme_tier = "SENSOR_ALERT"
            supreme_verdict = f"THEATER_SENSOR_ALERT (flips={total_flips}, flats={total_flats})"
        else:
            supreme_tier = "CALM"
            supreme_verdict = f"ALL_{self.n_horologs}_HOROLOGS_CALM"

        return {
            "label": label,
            "n_horologs": self.n_horologs,
            "total_connections": self.total_connections,
            "supreme_tier": supreme_tier,
            "supreme_verdict": supreme_verdict,
            "crisis_theaters": crisis_theaters,
            "total_real_shifts": total_real,
            "total_pure_flips": total_flips,
            "total_flatlines": total_flats,
            "max_unified_z": round(max_z, 3),
            "theaters": theater_snaps,
        }

    def pack_all_horologs(
        self,
        calm_joint_snaps: Sequence[Dict[str, object]],
        live_joint_snaps: Sequence[Dict[str, object]],
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Produce full (n_win, 25, 128, 2) Horolog-312 packs for ALL 12 Theater Generals + 1 Supreme General!"""
        packs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        theater_names = list(self.theater_armies.keys())
        for t in theater_names:
            c_sub = [s["theaters"][t] for s in calm_joint_snaps]
            l_sub = [s["theaters"][t] for s in live_joint_snaps]
            h, l, _, _ = pack_army_to_horolog_general(c_sub, l_sub)
            packs[t] = (h, l)

        # Supreme Joint General (#13): EXACT 24 Primary Traces = 12 Theaters x 2 Traces + Trace 25 Global HQ!
        def _joint_pack(seq: Sequence[Dict[str, object]]) -> np.ndarray:
            arr = np.zeros((len(seq), 25, 128, 2), dtype=np.float64)
            for wi, s in enumerate(seq):
                for ti, t in enumerate(theater_names[:12]):
                    ts = s["theaters"][t]
                    cc = ts["command_chain"]
                    base = ti * 2
                    arr[wi, base, :, 0] = float(ts["max_unified_z"])
                    arr[wi, base, :, 1] = float(cc["active_colonels"]) / 24.0
                    arr[wi, base + 1, :, 0] = float(len(ts["real_shift_domains"]))
                    arr[wi, base + 1, :, 1] = float(ts["max_watcher_even_z"])
                arr[wi, 24, :, 0] = float(s["max_unified_z"])
                arr[wi, 24, :, 1] = float(len(s["crisis_theaters"])) / max(1, len(theater_names))
            return arr

        live_sup = list(live_joint_snaps)
        while len(live_sup) < 4:
            live_sup.append(live_sup[-1])
        packs["HOROLOG-SUPREME"] = (_joint_pack(calm_joint_snaps), _joint_pack(live_sup))
        return packs

    # Backward-compatible alias for v3.0.0 callers
    pack_all_7_horologs = pack_all_horologs


def run_self_test(show_general: bool = True) -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(250312)
    army = GuardianAngelArmy()
    specs = army.specs
    total_ch = sum(len(s.channels) for s in specs)
    assert len(specs) == len(ARMY_25_DIVISIONS) and len(specs) == 300, f"Expected 300 divisions, got {len(specs)}"

    aud = army.fit_baselines({s.key: [_gen_synthetic_window(s, rng, "calm") for _ in range(5)] for s in specs})
    assert aud["all_clean"]

    ts = time.perf_counter()
    s_calm = [army.step({s.key: _gen_synthetic_window(s, rng, "calm") for s in specs}, label=f"calm_{k}") for k in range(2)]
    step_ms = 1000.0 * (time.perf_counter() - ts) / 2.0
    assert s_calm[-1]["bus_tier"] == "CALM" and s_calm[-1]["command_chain"]["active_colonels"] == 0

    flips = {"heart", "or-watch", "grid-watch", "aero-watch"}
    a1 = army.step({s.key: _gen_synthetic_window(s, rng, "pure_flip" if s.key in flips else "calm") for s in specs}, label="ATK1_4Div_WireSwap")
    assert a1["bus_tier"] == "SENSOR_ALERT" and len(a1["pure_flip_domains"]) == 4 and len(a1["command_chain"]["crisis_colonels"]) == 0

    flats = {"neuro-icu", "battery-watch"}
    a2 = army.step({s.key: _gen_synthetic_window(s, rng, "flatline" if s.key in flats else "calm") for s in specs}, label="ATK2_2Div_Flatline")
    assert a2["bus_tier"] == "SENSOR_ALERT" and len(a2["flat_domains"]) == 2

    def _m3(k):
        if k == "grid-watch": return "pure_flip"
        if k in ("trauma-watch", "neuro-icu", "battery-watch"): return "regime_shift"
        return "calm"
    a3 = army.step({s.key: _gen_synthetic_window(s, rng, _m3(s.key)) for s in specs}, label="ATK3_Stealth_CrossSector")
    assert a3["bus_tier"] == "HIGH" and len(a3["real_shift_domains"]) == 3 and len(a3["command_chain"]["crisis_colonels"]) >= 2

    casc10 = {"or-watch", "neuro-icu", "trauma-watch", "heart", "sepsis", "industrial-watch", "grid-watch", "battery-watch", "aero-watch", "datacenter-watch"}
    a4 = army.step({s.key: _gen_synthetic_window(s, rng, "regime_shift" if s.key in casc10 else "calm") for s in specs}, label="ATK4_10Div_Cascade")
    assert a4["bus_tier"] == "HIGH" and len(a4["real_shift_domains"]) == 10

    h, l, st, meta = pack_army_to_horolog_general(s_calm, [a1, a2, a3, a4])
    assert h.shape == (2, 25, 128, 2) and l.shape == (4, 25, 128, 2) and np.isfinite(h).all() and np.isfinite(l).all()

    # Verify 13-Horolog Multi-General High Command (12 Theater Generals + 1 Supreme Joint General = 4,056 connections!)
    mhc = MultiHorologCommand()
    assert mhc.n_horologs == 13 and mhc.total_connections == 4056, f"Expected 13/4056, got {mhc.n_horologs}/{mhc.total_connections}"
    mhc_aud = mhc.fit_baselines({s.key: [_gen_synthetic_window(s, rng, "calm") for _ in range(4)] for s in specs})
    assert mhc_aud["all_clean"]
    jc = [mhc.step({s.key: _gen_synthetic_window(s, rng, "calm") for s in specs}, label=f"jc{k}") for k in range(2)]
    assert jc[-1]["supreme_tier"] == "CALM"
    # 6-theater simultaneous planetary cascade!
    xt = {"nicu-sepsis-watch", "picu-shock-watch", "municipal-water-main", "flash-flood-culvert", "bess-megapack-fire", "ai-triage-bias-watch"}
    ja = mhc.step({s.key: _gen_synthetic_window(s, rng, "regime_shift" if s.key in xt else "calm") for s in specs}, label="CROSS_THEATER_6")
    assert ja["supreme_tier"] == "HIGH" and len(ja["crisis_theaters"]) == 6
    packs13 = mhc.pack_all_horologs(jc, [ja])
    assert len(packs13) == 13 and all(lp.shape == (4, 25, 128, 2) and np.isfinite(lp).all() for _, lp in packs13.values())

    cli = locate_public_horolog_cli()
    gen_str = str(cli) if cli else "standalone mode OK (optional: https://github.com/hugstr33s-art/horolog-312)"
    print(
        f"GUARDIAN-ANGEL ARMY v{VERSION} (300 DIVISIONS / {total_ch:,} CH + 13 HOROLOG GENERALS / 4,056 CONNECTIONS) PASSED! "
        f"({s_calm[-1]['command_chain']['n_sergeants']} Sgts | 24 Cols/Theater | {step_ms:.1f} ms/step | "
        f"13x Horolog-312 packs={l.shape} | Horolog CLI: {gen_str}) in {time.perf_counter() - t0:.2f}s"
    )


def run_single_core_ceiling_benchmark(sizes: Sequence[int] = (100, 250, 500, 1000)) -> None:
    """Measure exact single-core capacity ceiling across 4-Tier Army fleets (up to 1,000+ units / 5,360+ ch)."""
    print(f"=== GUARDIAN-ANGEL v{VERSION} SINGLE-CORE CEILING BENCHMARK (ANGELS -> SERGEANTS -> 24 COLONELS -> 1 HOROLOG GENERAL) ===")
    rng = np.random.default_rng(240312)
    for n_units in sizes:
        squad_sz = max(4, n_units // 96)
        army = GuardianAngelArmy.deploy_scaled_fleet(n_units, squad_size=squad_sz)
        specs = army.specs
        n_ch = sum(len(s.channels) for s in specs)
        n_sgt = len(army.sergeants)

        t_cal = time.perf_counter()
        aud = army.fit_baselines({s.key: [_gen_synthetic_window(s, rng, "calm") for _ in range(4)] for s in specs})
        cal_s = time.perf_counter() - t_cal
        assert aud["all_clean"]

        t_s = time.perf_counter()
        s_calm = [army.step({s.key: _gen_synthetic_window(s, rng, "calm") for s in specs}, label=f"calm_{k}") for k in range(2)]
        step_ms = 1000.0 * (time.perf_counter() - t_s) / 2.0

        # Spread 8 buried emergencies, 4 wire swaps, and 4 flatlines across the entire fleet!
        keys = [s.key for s in specs]
        emerg = {keys[int(i * len(keys) / 8)] for i in range(8)}
        flips = {keys[-1 - i] for i in range(4)} - emerg
        flats = {keys[-5 - i] for i in range(4)} - emerg - flips

        def _m(k):
            if k in emerg: return "regime_shift"
            if k in flips: return "pure_flip"
            if k in flats: return "flatline"
            return "calm"

        t_a = time.perf_counter()
        s_atk = army.step({s.key: _gen_synthetic_window(s, rng, _m(s.key)) for s in specs}, label=f"ATK_{n_units}")
        atk_ms = 1000.0 * (time.perf_counter() - t_a)
        h, l, st, meta = pack_army_to_horolog_general(s_calm, [s_atk])

        cc = s_atk["command_chain"]
        assert len(s_atk["real_shift_domains"]) == len(emerg)
        assert len(s_atk["pure_flip_domains"]) == len(flips)
        assert len(s_atk["flat_domains"]) == len(flats)
        hz = 1000.0 / max(step_ms, 1e-6)
        print(
            f"  N={n_units:4d} Angels ({n_ch:4d} ch) -> {n_sgt:3d} Sgts -> 24 Cols -> 1 General | "
            f"cal={cal_s:4.2f}s | live={step_ms:7.1f} ms/step ({hz:4.2f} Hz) | "
            f"caught real={len(s_atk['real_shift_domains'])}/{len(emerg)}, flip={len(s_atk['pure_flip_domains'])}/{len(flips)}, flat={len(s_atk['flat_domains'])}/{len(flats)} | "
            f"crisis_cols={len(cc['crisis_colonels'])}/24 | pack={l.shape}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel Army v{VERSION} (4-Tier Command Chain) + 1 Horolog General")
    ap.add_argument("--list", action="store_true", help="List all 300 Army divisions (17 Medical + 14 Infrastructure + 8 Public/Worker/Home + 4 AI Safety)")
    ap.add_argument("--self-test", action="store_true", help="Run full 4-Tier Army + Horolog General self-test")
    ap.add_argument("--general", action="store_true", help="Enable optional public Horolog-312 General handoff check")
    ap.add_argument("--ceiling-test", action="store_true", help="Run single-core ceiling benchmark up to 1,000 units (5,360 ch)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(show_general=args.general)
        return
    if args.ceiling_test:
        run_single_core_ceiling_benchmark()
        return
    print(f"Guardian-Angel Army v{VERSION} — 300 Divisions (17 Medical + 14 Infrastructure + 8 Public/Worker/Home + 4 AI Safety) -> Sergeants -> 24 Colonels -> 1 Horolog General:")
    for i, (k, s) in enumerate(ARMY_25_DIVISIONS.items(), 1):
        print(f"  [{i:2d}] {k:<18s} | {s.field_name:<35s} | ch={len(s.channels)} | {s.title}")


if __name__ == "__main__":
    main()
