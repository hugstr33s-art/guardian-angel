#!/usr/bin/env python3
"""
Guardian-Angel v3.0.0 — 17 Pediatric, Maternal & Child-Protecting Community Safety Divisions.

Expands the Guardian-Angel Army from 43 -> 60 Total Divisions (~344 simultaneous channels)
in 100% standalone pure NumPy (zero training, zero GPU), uniting dual-layer wire/dropout
guards with universal hard life-safety bounds:

  Pediatric & Maternal Critical Care Wing (8 Divisions):
    1. picu-shock-watch      : Pediatric Sepsis & Compensated Shock (HR/Resp/CRT before BP drops)
    2. nicu-apnea-watch      : Preterm Apnea of Prematurity & Bradycardia-Desaturation
    3. nicu-incubator-watch  : NICU Isolette Thermal, Humidity & Hyperoxia/ROP Safety
    4. ped-asthma-watch      : Pediatric Status Asthmaticus, Wheeze & CO2 Retention
    5. ped-dka-watch         : Pediatric Diabetic Ketoacidosis & Cerebral Edema
    6. postpartum-watch      : Postpartum Hemorrhage (PPH) & Eclampsia Watch
    7. sids-crib-watch       : Infant Sleep Micro-Climate, CO2 & Breathing Watch
    8. ped-anaphylaxis-watch : Pediatric Anaphylaxis & Airway Swelling Watch

  Child-Protecting Community, School & Disaster Wing (9 Divisions):
    9.  hotcar-watch           : Parked-Vehicle Heatstroke & Cabin CO2/Radar Rescue
    10. pool-drown-watch       : Backyard Pool Submersion & Perimeter Gate Safety
    11. schoolbus-watch        : School Bus Air-Brake, Cabin Heat/CO & Rollover Safety
    12. heatwave-watch         : Youth/Athlete Exertional Heatstroke & Wet-Bulb Globe
    13. tornado-watch          : Hyperlocal Barometric Drop, Infrasound & Severe Storm
    14. dam-levee-watch        : Downstream Dam/Spillway Seepage & Breach Early Warning
    15. smoke-shelter-watch    : Wildfire Smoke & School/Hospital Clean-Room HVAC Shield
    16. hospital-o2-watch      : Hospital Medical-Gas Manifold (O2/Vacuum) & Backup Power
    17. radiology-safety-watch : Radiation, Chlorine/Ammonia & Hazmat Plume Perimeter

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR CERTIFIED SAFETY DEVICE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from guardian_angel_domain_bus import (
    DomainSpec,
    NDomainMetaBus,
    UniversalDomainMonitor,
    pack_ndomain_to_horolog_25,
    save_healthy_envelope,
    write_bus_html_report,
)
from guardian_angel_io import load_any_timeseries
from guardian_angel_medical_specialties import _gen_synthetic_window

VERSION = "3.0.0"

CHILD_LIFE_SAFETY_DIVISIONS: Dict[str, DomainSpec] = {
    # --- Pediatric & Maternal Critical Care Wing (8) ---
    "picu-shock-watch": DomainSpec(
        key="picu-shock-watch",
        title="PICU-Shock-Watch: Pediatric Sepsis & Compensated Shock",
        field_name="Pediatric Critical Care",
        channels=("HR", "RESP", "SpO2", "SBP", "CRT_SEC", "CORE_TEMP_C"),
        min_fs_hz=1.0,
        description="Catches pediatric compensated shock (rising HR, tachypnea, slow cap refill) before hypotension.",
    ),
    "nicu-apnea-watch": DomainSpec(
        key="nicu-apnea-watch",
        title="NICU-Apnea-Watch: Preterm Apnea & Bradycardia-Desaturation",
        field_name="Neonatology / NICU",
        channels=("RESP", "HR", "SpO2", "THORAX_IMP", "SKIN_TEMP_C", "O2_FIO2"),
        min_fs_hz=10.0,
        description="Monitors preterm central/obstructive apnea pauses, desaturation cascades, and reflex bradycardia.",
    ),
    "nicu-incubator-watch": DomainSpec(
        key="nicu-incubator-watch",
        title="NICU-Incubator-Watch: Isolette Thermal, Humidity & O2 Safety",
        field_name="Neonatal Life-Support Hardware",
        channels=("INC_TEMP_C", "SKIN_TEMP_C", "O2_PCT", "RH_PCT", "NOISE_DB", "AIRFLOW_MS"),
        min_fs_hz=1.0,
        description="Guards NICU incubators against hyperthermia, hypothermia, oxygen-supply drift, and airflow failure.",
    ),
    "ped-asthma-watch": DomainSpec(
        key="ped-asthma-watch",
        title="Ped-Asthma-Watch: Status Asthmaticus & CO2 Retention",
        field_name="Pediatric Pulmonology",
        channels=("RESP", "SpO2", "HR", "EtCO2", "WHEEZE_IDX", "PEF_PCT"),
        min_fs_hz=1.0,
        description="Tracks silent-chest deterioration, rising EtCO2 retention, and accessory respiratory fatigue in children.",
    ),
    "ped-dka-watch": DomainSpec(
        key="ped-dka-watch",
        title="Ped-DKA-Watch: Pediatric Diabetic Ketoacidosis & Cerebral Edema",
        field_name="Pediatric Endocrinology",
        channels=("CGM_MGDL", "KETONE_MMOL", "RESP", "HR", "SBP", "GCS_PROXY"),
        min_fs_hz=0.1,
        description="Watches severe hyperglycemia, ketone buildup, Kussmaul breathing, and Cushing triad cerebral edema signs.",
    ),
    "postpartum-watch": DomainSpec(
        key="postpartum-watch",
        title="Postpartum-Watch: Postpartum Hemorrhage (PPH) & Eclampsia",
        field_name="Maternal-Fetal Safety",
        channels=("M_HR", "M_SBP", "M_DBP", "M_SPO2", "SHOCK_IDX", "BLOOD_LOSS_ML"),
        min_fs_hz=1.0,
        description="Protects new mothers after delivery from occult hemorrhage (Shock Index >= 0.9) and postpartum eclampsia.",
    ),
    "sids-crib-watch": DomainSpec(
        key="sids-crib-watch",
        title="SIDS-Crib-Watch: Infant Sleep Breathing & Micro-Climate",
        field_name="Infant Home Safety",
        channels=("RESP", "HR", "SpO2", "CRIB_TEMP_C", "CO2_PPM", "ROLL_ANGLE"),
        min_fs_hz=1.0,
        description="Tracks infant breathing pauses, crib overheating, CO2 rebreathing pockets, and prone roll events.",
    ),
    "ped-anaphylaxis-watch": DomainSpec(
        key="ped-anaphylaxis-watch",
        title="Ped-Anaphylaxis-Watch: Acute Allergic Shock & Airway Swelling",
        field_name="Pediatric Emergency",
        channels=("HR", "SBP", "SpO2", "RESP", "STRIDOR_IDX", "SKIN_FLUSH"),
        min_fs_hz=1.0,
        description="Detects rapid biphasic anaphylactic hypotension, stridor, tachycardia, and desaturation.",
    ),
    # --- Child-Protecting Community, School & Disaster Wing (9) ---
    "hotcar-watch": DomainSpec(
        key="hotcar-watch",
        title="HotCar-Watch: Parked-Vehicle Heatstroke & Cabin CO2 Rescue",
        field_name="Pediatric Vehicle Safety",
        channels=("CABIN_TEMP_C", "CO2_PPM", "RADAR_RESP", "SEAT_LOAD", "SUN_LUX", "DOOR_LOCK"),
        min_fs_hz=1.0,
        description="Detects rapid parked-vehicle thermal rise combined with occupant breathing/CO2 signatures.",
    ),
    "pool-drown-watch": DomainSpec(
        key="pool-drown-watch",
        title="Pool-Drown-Watch: Submersion & Backyard Pool Perimeter Safety",
        field_name="Pediatric Drowning Prevention",
        channels=("DEPTH_Z", "STILL_SEC", "SURFACE_WAVE", "SONAR_CONF", "GATE_OPEN", "WATER_TEMP_C"),
        min_fs_hz=5.0,
        description="Flags unmonitored pool-gate entry, sudden splash-to-stillness transitions, and underwater immobility.",
    ),
    "schoolbus-watch": DomainSpec(
        key="schoolbus-watch",
        title="SchoolBus-Watch: Air-Brake, Cabin Heat/CO & Rollover Safety",
        field_name="Student Transit Safety",
        channels=("BRAKE_PSI", "CABIN_TEMP_C", "CO_PPM", "TILT_DEG", "ACCEL_Z", "SPEED_KPH"),
        min_fs_hz=5.0,
        description="Monitors school bus pneumatic brake loss, exhaust CO intrusion, cabin heat, and rollover dynamics.",
    ),
    "heatwave-watch": DomainSpec(
        key="heatwave-watch",
        title="Heatwave-Watch: Youth/Athlete Exertional Heatstroke & WBGT",
        field_name="Environmental Health",
        channels=("WBGT_C", "CORE_TEMP_C", "HR_BPM", "SWEAT_NA", "RH_PCT", "AMBIENT_C"),
        min_fs_hz=1.0,
        description="Catches dangerous wet-bulb globe heat stress and rising core body temperature during youth sports/heatwaves.",
    ),
    "tornado-watch": DomainSpec(
        key="tornado-watch",
        title="Tornado-Watch: Hyperlocal Pressure Drop & Severe-Storm Shelter",
        field_name="Severe Weather Early Warning",
        channels=("BARO_HPA", "BARO_RATE", "WIND_MS", "LIGHTNING_KM", "INFRA_DB", "RAIN_MMH"),
        min_fs_hz=1.0,
        description="Tracks rapid mesocyclone barometric pressure drops, infrasound, and extreme gust fronts.",
    ),
    "dam-levee-watch": DomainSpec(
        key="dam-levee-watch",
        title="Dam-Levee-Watch: Downstream Dam Seepage & Breach Early Warning",
        field_name="Flood & Civil Safety",
        channels=("PIEZ_KPA", "SEEP_LPS", "CREST_TILT", "TURBIDITY", "TAIL_STAGE", "SEISMIC_Z"),
        min_fs_hz=1.0,
        description="Detects internal piping erosion (seepage + turbidity spikes) and crest tilt before catastrophic breach.",
    ),
    "smoke-shelter-watch": DomainSpec(
        key="smoke-shelter-watch",
        title="Smoke-Shelter-Watch: Wildfire Smoke & School/Hospital Clean-Room HVAC",
        field_name="Clean-Air Shelter Safety",
        channels=("PM25", "CO_PPM", "CO2_PPM", "DIFF_PA", "VOC_PPB", "FILTER_DP"),
        min_fs_hz=1.0,
        description="Guards positive-pressure clean rooms in schools, daycares, and NICUs during wildfire smoke events.",
    ),
    "hospital-o2-watch": DomainSpec(
        key="hospital-o2-watch",
        title="Hospital-O2-Watch: Medical-Gas Manifold & Backup Power Survival",
        field_name="Hospital Life-Support Infrastructure",
        channels=("O2_LINE_PSI", "O2_PURITY", "VAC_KPA", "GEN_FREQ_HZ", "UPS_SOC", "MANIFOLD_T"),
        min_fs_hz=1.0,
        description="Prevents silent hospital oxygen-manifold pressure drops, purity loss, and backup generator failure.",
    ),
    "radiology-safety-watch": DomainSpec(
        key="radiology-safety-watch",
        title="Radiology-Safety-Watch: Radiation & Hazmat Chemical Plume Perimeter",
        field_name="CBRN & Hazmat Safety",
        channels=("RAD_USVH", "VOC_PPB", "CL2_PPM", "NH3_PPM", "WIND_MS", "PLUME_DIR"),
        min_fs_hz=1.0,
        description="Monitors school/hospital perimeter radiation, chlorine, and anhydrous ammonia industrial spill plumes.",
    ),
}


def run_division_csv(
    csv_path: Path,
    division_key: str,
    html_out: Optional[Path] = None,
    ema_alpha: float = 0.0,
    prior_envelope: Optional[Path] = None,
    save_prior: Optional[Path] = None,
) -> Dict[str, object]:
    """Run any of the 17 Pediatric/Child-Protecting divisions on a real file with hard life-safety bounds ON."""
    spec = CHILD_LIFE_SAFETY_DIVISIONS[division_key]
    X, cols, meta = load_any_timeseries(csv_path)
    win = max(16, min(spec.default_window, max(16, X.shape[0] // 8)))
    step = max(8, win // 2)
    custom_spec = DomainSpec(
        key=spec.key,
        title=spec.title,
        field_name=spec.field_name,
        channels=tuple(cols),
        min_fs_hz=spec.min_fs_hz,
        default_window=win,
        ema_alpha=ema_alpha,
    )
    bus = NDomainMetaBus([custom_spec], ema_alpha=ema_alpha, enforce_hard_bounds=True)
    cal_end = min(len(X), max(win * 4, int(0.2 * len(X))))
    cal_wins = [X[i : i + win] for i in range(0, max(win, cal_end - win + 1), step)]
    prior_map = {custom_spec.key: prior_envelope} if prior_envelope else None
    audits = bus.fit_baselines({custom_spec.key: cal_wins}, fleet_priors=prior_map)
    if save_prior:
        save_healthy_envelope(bus.monitors[custom_spec.key].export_healthy_envelope(), save_prior)
    snaps = [bus.step({custom_spec.key: X[i : i + win]}, label=f"w{k}") for k, i in enumerate(range(0, len(X) - win + 1, step))]
    if html_out:
        write_bus_html_report(snaps, html_out, title=f"Guardian-Angel v{VERSION} — {spec.title}")
    tiers: Dict[str, int] = {}
    for s in snaps:
        t = str(s["bus_tier"])
        tiers[t] = tiers.get(t, 0) + 1
    aud = audits["per_domain"][custom_spec.key]
    print(f"[{custom_spec.key}] {len(snaps)} windows ({len(cols)} ch, fmt={meta['format']}) from {csv_path.name} | baseline_clean={aud['clean']} reasons={aud['contamination_reasons']} | tiers={tiers}")
    return {"division": custom_spec.key, "windows": len(snaps), "tiers": tiers, "baseline_audit": aud}


def run_self_test() -> None:
    """Verify all 17 Pediatric & Child-Protecting divisions individually + coupled 17-domain MetaBus + Horolog pack."""
    rng = np.random.default_rng(3000)
    passed = 0
    for key, spec in CHILD_LIFE_SAFETY_DIVISIONS.items():
        mon = UniversalDomainMonitor(spec)
        cal = [_gen_synthetic_window(spec, rng, "calm") for _ in range(6)]
        mon.fit_baseline(cal)
        env = mon.export_healthy_envelope()

        r_calm = mon.step(_gen_synthetic_window(spec, rng, "calm"), label="calm")
        r_flip = mon.step(_gen_synthetic_window(spec, rng, "pure_flip"), label="flip")
        r_flat = mon.step(_gen_synthetic_window(spec, rng, "flatline"), label="flat")
        r_shift = mon.step(_gen_synthetic_window(spec, rng, "regime_shift"), label="shift")
        w_nan = _gen_synthetic_window(spec, rng, "calm")
        w_nan[:24, 0] = np.nan
        r_nan = mon.step(w_nan, label="nan")

        mon_bad = UniversalDomainMonitor(spec)
        bad_aud = mon_bad.fit_baseline([_gen_synthetic_window(spec, rng, "calm") + 6.0 for _ in range(6)], fleet_prior=env)

        assert r_calm["tier"] == "CALM", f"{key} calm failed: {r_calm}"
        assert r_flip["event_nature"] == "PURE_POLARITY_FLIP", f"{key} flip failed: {r_flip}"
        assert r_flat["event_nature"] == "FLATLINE_LEAD_OFF", f"{key} flat failed: {r_flat}"
        assert r_shift["event_nature"] == "PHYSICAL_REGIME_SHIFT" and r_shift["unified_z"] >= 3.0, f"{key} shift failed: {r_shift}"
        assert r_nan["event_nature"] == "SIGNAL_DROPOUT_NAN" and np.isfinite(r_nan["unified_z"]), f"{key} nan failed: {r_nan}"
        assert bad_aud["contaminated"] and "FLEET_PRIOR_MISMATCH" in bad_aud["contamination_reasons"], f"{key} prior failed: {bad_aud}"
        passed += 1

    all_specs = list(CHILD_LIFE_SAFETY_DIVISIONS.values())
    bus = NDomainMetaBus(all_specs)
    bus.fit_baselines({s.key: [_gen_synthetic_window(s, rng, "calm") for _ in range(6)] for s in all_specs})
    s_calm = [bus.step({s.key: _gen_synthetic_window(s, rng, "calm") for s in all_specs}, label=f"c{k}") for k in range(2)]
    assert s_calm[-1]["bus_tier"] == "CALM"
    s_casc = bus.step({s.key: _gen_synthetic_window(s, rng, "regime_shift" if s.key in ("picu-shock-watch", "hotcar-watch", "hospital-o2-watch") else "calm") for s in all_specs}, label="casc")
    assert s_casc["bus_tier"] == "HIGH" and len(s_casc["real_shift_domains"]) == 3
    h, l, _, meta = pack_ndomain_to_horolog_25(s_calm, [s_casc])
    assert h.shape == (2, 25, 128, 2) and meta["n_domains"] == 17

    print(
        f"GUARDIAN-ANGEL v{VERSION} PEDIATRIC & CHILD-SAFETY DIVISIONS SELF-TEST PASSED! "
        f"({passed}/17 pediatric/maternal/child-community divisions + NaN-dropout + Fleet-Prior + 17-div MetaBus + Horolog pack)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel v{VERSION} 17 Pediatric & Child-Protecting Divisions")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--division", choices=list(CHILD_LIFE_SAFETY_DIVISIONS))
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--html-report", type=Path)
    ap.add_argument("--ema-alpha", type=float, default=0.0)
    ap.add_argument("--prior-envelope", type=Path)
    ap.add_argument("--save-prior", type=Path)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.csv and args.division:
        run_division_csv(args.csv, args.division, html_out=args.html_report, ema_alpha=args.ema_alpha, prior_envelope=args.prior_envelope, save_prior=args.save_prior)
        return
    if args.division:
        print(json.dumps(CHILD_LIFE_SAFETY_DIVISIONS[args.division].__dict__, indent=2))
        return
    print(f"Guardian-Angel v{VERSION} — 17 Pediatric, Maternal & Child-Protecting Divisions:")
    for k, s in CHILD_LIFE_SAFETY_DIVISIONS.items():
        print(f"  {k:<22s} | {s.field_name:<35s} | ch={len(s.channels)} | {s.title}")


if __name__ == "__main__":
    main()
