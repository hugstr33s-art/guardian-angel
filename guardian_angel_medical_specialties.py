#!/usr/bin/env python3
"""
Guardian-Angel v2.1.0 — Expanded Medical Specialty Suite (10 New Domains).

Built on the 100% standalone pure-NumPy dual-layer N-Domain Medical Bus
(`guardian_angel_domain_bus.py` + `guardian_angel_signal_integrity.py` v2.0.0),
bringing Guardian-Angel from 7 monitors to 17 medical specialties:
  1. or-watch        : Operating Room & Anesthesia (EEG/BIS, ECG, Pleth, EtCO2, ABP)
  2. neuro-icu       : Neuro-ICU, Stroke & TBI (ABP, ICP, CPP, Frontal/Temporal EEG, SpO2)
  3. maternal-watch  : Coupled Maternal-Fetal & Preeclampsia (M-ABP, M-ECG, M-PPG, FHR, Toco)
  4. sleep-watch     : Sleep Medicine & Nocturnal Dysautonomia (EEG, EOG, EMG, Airflow, SpO2, ECG)
  5. dialysis-watch  : Cardio-Renal & Hemodialysis Fluid-Shift (SBP, DBP, PPG, ECG, VenousP, Hct)
  6. epilepsy-watch  : Wearable Ambulatory Epilepsy & SUDEP (PPG, EDA, Accel X/Y/Z, 1-Lead ECG)
  7. gait-watch      : Neuromuscular, Rehab & Parkinson's FoG (L/R Shank IMU, Trunk IMU, L/R sEMG)
  8. trauma-watch    : Pre-Hospital / ER Hemorrhagic Shock (HR, SBP, PPG-PI, Resp, SpO2, SkinTemp)
  9. onco-cardio     : Oncology Cardiotoxicity & Infusion Watch (ECG II/V5, PPG, BP, Temp, Resp)
 10. metabolic-watch : Continuous Glycemic & Autonomic Hypoglycemia (CGM, RoC, HRV, EDA, SkinTemp)

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from guardian_angel_domain_bus import (
    DomainSpec,
    NDomainMetaBus,
    UniversalDomainMonitor,
    pack_ndomain_to_horolog_25,
    write_bus_html_report,
)

VERSION = "2.1.0"

MEDICAL_SPECIALTIES: Dict[str, DomainSpec] = {
    "or-watch": DomainSpec(
        key="or-watch",
        title="OR-Watch (Anesthesia & Operating Room)",
        field_name="Anesthesiology / Perioperative",
        channels=("EEG_BIS", "ECG_II", "PLETH", "EtCO2", "ABP_INV"),
        min_fs_hz=100.0,
        default_window=64,
        description="Detects intraoperative hypotension onset, burst-suppression transitions, and swapped OR leads.",
        open_benchmarks=("VitalDB",),
    ),
    "neuro-icu": DomainSpec(
        key="neuro-icu",
        title="Neuro-ICU Watch (Stroke, TBI & Autoregulation)",
        field_name="Neurocritical Care",
        channels=("ABP", "ICP", "CPP", "EEG_F3", "EEG_T3", "SpO2"),
        min_fs_hz=100.0,
        default_window=64,
        description="Detects cerebral autoregulation breakdown (ABP/ICP phase uncoupling) and secondary ischemia.",
        open_benchmarks=("MIMIC-III Waveform", "CHARIS"),
    ),
    "maternal-watch": DomainSpec(
        key="maternal-watch",
        title="Maternal-Fetal Coupled Watch (Preeclampsia & Distress)",
        field_name="Obstetrics / Maternal-Fetal Medicine",
        channels=("MAT_ABP", "MAT_ECG", "MAT_PPG", "FETAL_HR", "TOCO"),
        min_fs_hz=50.0,
        default_window=64,
        description="Monitors mother and fetus as one coupled system for preeclampsia surges and fetal distress.",
        open_benchmarks=("CTU-UHB", "PhysioNet ADFECGDB"),
    ),
    "sleep-watch": DomainSpec(
        key="sleep-watch",
        title="Sleep-Watch (Polysomnography & Nocturnal Dysautonomia)",
        field_name="Sleep Medicine",
        channels=("EEG_C3", "EOG_L", "EMG_CHIN", "AIRFLOW", "SpO2", "ECG_II"),
        min_fs_hz=50.0,
        default_window=64,
        description="Separates central vs. obstructive apnea cascades, arousal surges, and nocturnal arrhythmias.",
        open_benchmarks=("Sleep-EDF", "SHHS"),
    ),
    "dialysis-watch": DomainSpec(
        key="dialysis-watch",
        title="Dialysis-Watch (Intradialytic Hypotension & Fluid Shift)",
        field_name="Nephrology / Cardio-Renal",
        channels=("SBP", "DBP", "PPG", "ECG_II", "VENOUS_P", "RBV_PROXY"),
        min_fs_hz=25.0,
        default_window=64,
        description="Catches silent autonomic drift and intradialytic hypotension before blood pressure crashes.",
        open_benchmarks=("PhysioNet Hemodialysis / MIMIC-IV",),
    ),
    "epilepsy-watch": DomainSpec(
        key="epilepsy-watch",
        title="Epilepsy-Watch (Wearable Ambulatory & SUDEP)",
        field_name="Epileptology / Wearable Neurology",
        channels=("PPG", "EDA", "ACC_X", "ACC_Y", "ACC_Z", "ECG_1L"),
        min_fs_hz=32.0,
        default_window=64,
        description="Sub-millisecond edge wearable monitor separating tonic-clonic/autonomic surges from strap slips.",
        open_benchmarks=("Open Seizure Database", "WESAD"),
    ),
    "gait-watch": DomainSpec(
        key="gait-watch",
        title="Gait-Watch (Parkinson's Freezing-of-Gait & Rehab)",
        field_name="Neuromuscular / Rehabilitation",
        channels=("IMU_L_SHANK", "IMU_R_SHANK", "IMU_TRUNK", "sEMG_L_TA", "sEMG_R_TA"),
        min_fs_hz=64.0,
        default_window=64,
        description="Detects cross-limb phase-locking breakdown and freezing-of-gait (FoG) onset prior to falls.",
        open_benchmarks=("Daphnet FoG", "PhysioNet Gait"),
    ),
    "trauma-watch": DomainSpec(
        key="trauma-watch",
        title="Trauma-Watch (ER / Pre-Hospital Hemorrhagic Shock)",
        field_name="Emergency Medicine / Trauma",
        channels=("HR", "SBP", "PPG_PI", "RESP_RATE", "SpO2", "SKIN_TEMP"),
        min_fs_hz=25.0,
        default_window=64,
        description="Detects compensated occult hemorrhage and shock-index divergence before overt hypotension.",
        open_benchmarks=("MIMIC-IV Emergency / Trauma",),
    ),
    "onco-cardio": DomainSpec(
        key="onco-cardio",
        title="Onco-Cardio Watch (Cardiotoxicity & Infusion Reactions)",
        field_name="Cardio-Oncology",
        channels=("ECG_II", "ECG_V5", "PPG", "SBP", "CORE_TEMP", "RESP"),
        min_fs_hz=100.0,
        default_window=64,
        description="Tracks acute infusion reactions, repolarization/QT morphology drift, and autonomic instability.",
        open_benchmarks=("PhysioNet PTB-XL", "MIT-BIH"),
    ),
    "metabolic-watch": DomainSpec(
        key="metabolic-watch",
        title="Metabolic-Watch (Glycemic & Autonomic Hypoglycemia)",
        field_name="Endocrinology / Metabolic",
        channels=("CGM_MGDL", "CGM_ROC", "HRV_RMSSD", "EDA", "SKIN_TEMP"),
        min_fs_hz=1.0,
        default_window=64,
        description="Couples continuous glucose dynamics with autonomic HRV/EDA to flag silent nocturnal hypoglycemia.",
        open_benchmarks=("OhioT1DM", "D1NAMO"),
    ),
}


def _gen_synthetic_window(spec: DomainSpec, rng: np.random.Generator, mode: str = "calm") -> np.ndarray:
    """Generate a physically structured synthetic multi-channel window for specialty verification."""
    n = spec.default_window
    c = len(spec.channels)
    t = np.linspace(0.0, 4.0 * np.pi, n)
    cols = []
    for i in range(c):
        freq = 1.0 + 0.45 * (i + 1)
        phase = 0.35 * i
        sig = np.sin(freq * t + phase) + 0.3 * np.cos(0.5 * freq * t) + 0.04 * rng.normal(size=n)
        cols.append(sig)
    mat = np.column_stack(cols)

    if mode == "pure_flip":
        mat[:, 0] *= -1.0
    elif mode == "flatline":
        mat[:, -1] = float(np.mean(mat[:, -1]))
    elif mode == "regime_shift":
        # Non-symmetric physical regime shift across coupled channels
        mat[:, 0] += 2.8 * np.linspace(0.0, 1.0, n) + 1.4 * np.sin(5.5 * t)
        mat[:, 1] -= 2.4 * (t / (4.0 * np.pi)) ** 2
    elif mode == "mixed_flip":
        mat[:, 0] *= -1.0
        mat[:, 1] += 3.0 * np.sin(6.0 * t) + 2.0 * np.linspace(0.0, 1.0, n)
    return mat


def run_specialty_csv(specialty_key: str, csv_path: Path, html_out: Path | None = None, ema_alpha: float = 0.0) -> None:
    """Run any specialty monitor causally on a multi-channel CSV stream."""
    spec = MEDICAL_SPECIALTIES[specialty_key]
    with csv_path.open("r", encoding="utf-8") as fh:
        sample = fh.read(2048)
        fh.seek(0)
        delim = ";" if sample.count(";") > sample.count(",") else ","
        rows = list(csv.DictReader(fh, delimiter=delim))
    if not rows:
        raise ValueError(f"Empty CSV: {csv_path}")

    # Pick numeric columns (excluding obvious timestamp/label columns)
    skip = {"time", "timestamp", "datetime", "date", "label", "anomaly", "changepoint"}
    cols = [k for k in rows[0].keys() if k and k.strip().lower() not in skip]
    X = np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float64)
    win = min(spec.default_window, max(16, len(X) // 8))
    step = max(8, win // 4)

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
    cal_wins = [X[i : i + win] for i in range(0, cal_end - win + 1, step)]
    bus.fit_baselines({custom_spec.key: cal_wins})

    for idx, i in enumerate(range(0, len(X) - win + 1, step)):
        bus.step({custom_spec.key: X[i : i + win]}, label=f"win_{idx:04d}@{i}")

    if html_out:
        write_bus_html_report(bus.history, html_out)
    tiers = {}
    for h in bus.history:
        tiers[h["bus_tier"]] = tiers.get(h["bus_tier"], 0) + 1
    print(f"[{spec.key}] Processed {len(bus.history)} windows from {csv_path.name} | tiers={tiers}")


def run_self_test() -> None:
    """Verify all 10 new medical specialties individually AND coupled together on the N-Domain Bus."""
    rng = np.random.default_rng(2100)
    passed = 0
    for key, spec in MEDICAL_SPECIALTIES.items():
        mon = UniversalDomainMonitor(spec)
        cal = [_gen_synthetic_window(spec, rng, "calm") for _ in range(6)]
        mon.fit_baseline(cal)

        r_calm = mon.step(_gen_synthetic_window(spec, rng, "calm"), label="calm")
        r_flip = mon.step(_gen_synthetic_window(spec, rng, "pure_flip"), label="pure_flip")
        r_flat = mon.step(_gen_synthetic_window(spec, rng, "flatline"), label="flatline")
        r_shift = mon.step(_gen_synthetic_window(spec, rng, "regime_shift"), label="regime_shift")

        assert r_calm["tier"] == "CALM", f"{key} calm failed: {r_calm}"
        assert r_flip["event_nature"] == "PURE_POLARITY_FLIP", f"{key} pure_flip failed: {r_flip}"
        assert r_flat["event_nature"] == "FLATLINE_LEAD_OFF", f"{key} flatline failed: {r_flat}"
        assert r_shift["event_nature"] == "PHYSICAL_REGIME_SHIFT" and r_shift["unified_z"] >= 3.0, f"{key} shift failed: {r_shift}"
        passed += 1

    # Now bind ALL 10 specialties simultaneously onto ONE NDomainMetaBus + verify Horolog 25-trace export!
    all_specs = list(MEDICAL_SPECIALTIES.values())
    bus = NDomainMetaBus(all_specs)
    cal_map = {s.key: [_gen_synthetic_window(s, rng, "calm") for _ in range(6)] for s in all_specs}
    bus.fit_baselines(cal_map)

    s_calm = [bus.step({s.key: _gen_synthetic_window(s, rng, "calm") for s in all_specs}, label=f"all10_calm_{k}") for k in range(2)]
    assert s_calm[-1]["bus_tier"] == "CALM"

    # Inject a pure lead swap in OR-Watch only -> bus must flag PURE_POLARITY_FLIP (not cascade)
    live_flip = {s.key: _gen_synthetic_window(s, rng, "pure_flip" if s.key == "or-watch" else "calm") for s in all_specs}
    s_flip = bus.step(live_flip, label="or_watch_lead_flip")
    assert s_flip["bus_tier"] == "SENSOR_ALERT" and s_flip["pure_flip_domains"] == ["or-watch"]

    # Inject a coupled multi-domain crisis (or-watch + neuro-icu + trauma-watch)
    crisis_keys = {"or-watch", "neuro-icu", "trauma-watch"}
    live_crisis = {s.key: _gen_synthetic_window(s, rng, "regime_shift" if s.key in crisis_keys else "calm") for s in all_specs}
    s_crisis = bus.step(live_crisis, label="3_domain_crisis")
    assert s_crisis["bus_tier"] == "HIGH" and len(s_crisis["real_shift_domains"]) == 3

    # Export all 10 coupled specialties to public Horolog-312 25-trace format
    h, l, st, meta = pack_ndomain_to_horolog_25(s_calm, [s_flip, s_crisis])
    assert h.shape == (2, 25, 128, 2) and l.shape == (4, 25, 128, 2) and meta["n_domains"] == 10

    print(
        f"GUARDIAN-ANGEL v{VERSION} MEDICAL SPECIALTIES SELF-TEST PASSED! "
        f"({passed}/10 specialties verified individually + 10-domain coupled MetaBus + 25-trace Horolog pack)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel v{VERSION} Expanded Medical Specialty Suite")
    ap.add_argument("--list", action="store_true", help="List all 10 expanded medical specialties")
    ap.add_argument("--self-test", action="store_true", help="Run full 10-specialty + 10-domain bus self-test")
    ap.add_argument("--specialty", choices=list(MEDICAL_SPECIALTIES), help="Run a specific specialty on a CSV file")
    ap.add_argument("--csv", type=Path, help="Input multi-channel CSV file")
    ap.add_argument("--html-report", type=Path, help="Optional HTML output report path")
    ap.add_argument("--ema-alpha", type=float, default=0.0, help="Optional causal baseline EMA alpha (default 0.0)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.list or not args.specialty:
        print(f"Guardian-Angel v{VERSION} Expanded Medical Specialties (10 New Domains — RESEARCH PROTOTYPES ONLY):")
        for k, s in MEDICAL_SPECIALTIES.items():
            print(f"  {k:<16s} | {s.field_name:<35s} | ch={len(s.channels)} | {s.title}")
        return
    if args.csv:
        run_specialty_csv(args.specialty, args.csv, args.html_report, ema_alpha=args.ema_alpha)
    else:
        print(json.dumps(MEDICAL_SPECIALTIES[args.specialty].__dict__, indent=2))


if __name__ == "__main__":
    main()
