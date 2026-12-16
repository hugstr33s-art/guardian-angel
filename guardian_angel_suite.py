#!/usr/bin/env python3
"""
Guardian-Angel v2.5.0 Unified Suite Launcher — The Guardian-Angel Army + 1 Horolog General.
Covers 25 Divisions (17 Medical Specialties + 8 Universal Physical Sensor Divisions + Any-CSV),
100% standalone (pure NumPy) with optional 1-to-1 public Horolog-312 ("The General") handoff.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR CERTIFIED SAFETY DEVICE.
"""

import argparse
import os
import subprocess
import sys

VERSION = "2.5.0"
ENGINE_VERSION = "2.5.0-final"
ROOT = os.path.dirname(os.path.abspath(__file__))

MONITORS = {
    # Core 7 Medical Monitors (v2.0.0 backward-compatible)
    "nicu":             ("NICU 19-ch Neonatal Seizure EEG (Hepta-Sphere)",                       ["guardian_angel_astrarium_v23.py", "--mode", "nicu"]),
    "womb":             ("Womb-Arrhythmia 5-ch Fetal ECG (Hepta-Sphere)",                        ["guardian_angel_astrarium_v23.py", "--mode", "womb"]),
    "birth":            ("Birth-Watch Intrapartum Labor CTG (Home-Anchored Unified)",            ["guardian_angel_astrarium_v23.py", "--mode", "ctg"]),
    "night":            ("Night-Watch v0.5 Pediatric EEG (Core-Only Guardrail Unified)",         ["subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py"]),
    "heart":            ("Heart-Watch v0.3 Cardiac ECG (>=30Hz QRS Unified)",                    ["subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py"]),
    "breath":           ("Breath-Watch v0.1 Respiratory & Apnea (Unified)",                      ["subtools/breathwatch_apnea/breathwatch_astrarium_v23.py"]),
    "sepsis":           ("Sepsis-Watch v0.1 ICU Multi-Vital (Unified)",                          ["subtools/sepsiswatch_icu/sepsiswatch_astrarium_v23.py"]),
    # 10 Expanded Medical Specialties (v2.1.0)
    "or-watch":         ("OR-Watch: Anesthesia & Operating Room (EEG/BIS, ECG, Pleth, EtCO2, ABP)", ["guardian_angel_medical_specialties.py", "--specialty", "or-watch"]),
    "neuro-icu":        ("Neuro-ICU Watch: Stroke, TBI & Autoregulation (ABP, ICP, CPP, EEG)",      ["guardian_angel_medical_specialties.py", "--specialty", "neuro-icu"]),
    "maternal-watch":   ("Maternal-Fetal Coupled Watch: Preeclampsia & Distress (M-ABP/ECG + FHR)", ["guardian_angel_medical_specialties.py", "--specialty", "maternal-watch"]),
    "sleep-watch":      ("Sleep-Watch: Polysomnography & Nocturnal Dysautonomia (EEG/EOG/SpO2)",    ["guardian_angel_medical_specialties.py", "--specialty", "sleep-watch"]),
    "dialysis-watch":   ("Dialysis-Watch: Intradialytic Hypotension & Fluid Shift (BP/PPG/RBV)",    ["guardian_angel_medical_specialties.py", "--specialty", "dialysis-watch"]),
    "epilepsy-watch":   ("Epilepsy-Watch: Wearable Ambulatory & SUDEP (PPG, EDA, Accel, 1L-ECG)",   ["guardian_angel_medical_specialties.py", "--specialty", "epilepsy-watch"]),
    "gait-watch":       ("Gait-Watch: Parkinson's Freezing-of-Gait & Rehab (IMU + sEMG)",           ["guardian_angel_medical_specialties.py", "--specialty", "gait-watch"]),
    "trauma-watch":     ("Trauma-Watch: ER / Pre-Hospital Hemorrhagic Shock (HR/SBP/PPG-PI)",       ["guardian_angel_medical_specialties.py", "--specialty", "trauma-watch"]),
    "onco-cardio":      ("Onco-Cardio Watch: Cardiotoxicity & Infusion Reactions (ECG/PPG/Temp)",   ["guardian_angel_medical_specialties.py", "--specialty", "onco-cardio"]),
    "metabolic-watch":  ("Metabolic-Watch: Glycemic & Autonomic Hypoglycemia (CGM, RoC, HRV, EDA)", ["guardian_angel_medical_specialties.py", "--specialty", "metabolic-watch"]),
    # 8 Universal Physical Sensor Divisions + Zero-Config Any-Sensor (v2.5.0)
    "industrial-watch": ("Industrial-Watch: Pumps, Turbines, Bearings & Machinery (SKAB-ready)",    ["guardian_angel_sensor_domains.py", "--division", "industrial-watch"]),
    "grid-watch":       ("Grid-Watch: Power Grids, Substations & Inverters (3-phase V/I/Freq)",     ["guardian_angel_sensor_domains.py", "--division", "grid-watch"]),
    "battery-watch":    ("Battery-Watch: EV & Storage Thermal Runaway Precursors",                  ["guardian_angel_sensor_domains.py", "--division", "battery-watch"]),
    "aero-watch":       ("Aero-Watch: Aerospace, Drones & Marine Telemetry (IMU/Rotors/Airspeed)",  ["guardian_angel_sensor_domains.py", "--division", "aero-watch"]),
    "structural-watch": ("Structural-Watch: Bridges, Dams & Wind Turbines (Strain/Accel/Tilt)",     ["guardian_angel_sensor_domains.py", "--division", "structural-watch"]),
    "seismic-watch":    ("Seismic-Watch: Geophysics, Hydrology & Environmental Sensors",            ["guardian_angel_sensor_domains.py", "--division", "seismic-watch"]),
    "robotics-watch":   ("Robotics-Watch: Joint Torque, Actuators & Encoder Phase",                 ["guardian_angel_sensor_domains.py", "--division", "robotics-watch"]),
    "datacenter-watch": ("DataCenter-Watch: Server Thermal, Cooling & PDU Power",                   ["guardian_angel_sensor_domains.py", "--division", "datacenter-watch"]),
    "any-sensor":       ("Zero-Config Any-Sensor CSV Monitor (Drop in any multi-channel CSV)",      ["guardian_angel_sensor_domains.py"]),
    # Core Engines, Army + Horolog General, Groupings & Bridge
    "army":             ("Guardian-Angel Army (25 Divisions / 134 Ch) + 1 Horolog General",         ["guardian_angel_army.py"]),
    "vector-fleet":     ("Vectorized High-Density Fleet (10,000+ Patients / 60,000 Ch @ 24 Hz)",  ["guardian_angel_vector_fleet.py"]),
    "integrity":        ("Signal Integrity v2.2 (Dual-Layer + Watcher-Gated EMA + Localization)",   ["guardian_angel_signal_integrity.py"]),
    "domain-bus":       ("Universal Pluggable N-Domain Bus (Calm/Flip/Cascade + Horolog Pack)",     ["guardian_angel_domain_bus.py"]),
    "specialties":      ("All 10 Expanded Medical Specialties Registry & Self-Test",                ["guardian_angel_medical_specialties.py"]),
    "sensor-domains":   ("All 8 Universal Physical Sensor Divisions Registry & Self-Test",          ["guardian_angel_sensor_domains.py"]),
    "meta":             ("Tier-2 Hierarchical Meta-Supervisor (420 Clocks + tau_coherence)",        ["guardian_angel_meta_supervisor.py"]),
    "squad":            ("4-Unit Collaborative Squad (1,680 Clocks)",                               ["guardian_angel_squad_gauntlet.py"]),
    "council":          ("12-Angel Collaborative Council (5,040 Clocks, Organ-Agnostic)",           ["guardian_angel_12_council.py"]),
    "binder":           ("3-Tier 12+1 Binder (5,124 Clocks + optional --horolog bridge)",           ["guardian_angel_12_astrarium_binder.py"]),
    "horolog":          ("Optional Public Horolog-312 Bridge (25-Trace Packer + Layer Readout)",    ["guardian_angel_horolog_bridge.py"]),
}


def main():
    ap = argparse.ArgumentParser(
        description=f"Guardian-Angel v{VERSION} — The Guardian-Angel Army (25 Divisions) + 1 Horolog General"
    )
    ap.add_argument("--version", action="store_true", help="Print Guardian-Angel suite version")
    ap.add_argument("--list", action="store_true", help="List all 25 divisions, engines, and groupings")
    ap.add_argument("--self-test-all", action="store_true", help="Run 16/16 core suite self-test (add --full for 19/19 including groupings)")
    ap.add_argument("--self-test-full", action="store_true", help="Run full 19/19 self-test including Squad, 12-Council, and 12+1 Binder")
    ap.add_argument("--monitor", choices=list(MONITORS), help="Division, engine, or grouping to launch")
    args, extra = ap.parse_known_args()

    if args.version:
        print(f"Guardian-Angel v{VERSION} (25-Division Army: 17 Medical + 8 Physical Sensors + Any-CSV + Optional Horolog-312 General)")
        return

    if args.list or (not args.monitor and not args.self_test_all and not args.self_test_full):
        print(f"Guardian-Angel v{VERSION} — The Guardian-Angel Army + 1 Horolog General (RESEARCH PROTOTYPES ONLY):")
        for k, (desc, _) in MONITORS.items():
            print(f"  --monitor {k:<17s} : {desc}")
        print("\nExamples:")
        print("  python guardian_angel_suite.py --monitor army --self-test --general")
        print("  python guardian_angel_suite.py --monitor any-sensor --csv my_sensors.csv --html-report report.html")
        print("  python guardian_angel_suite.py --monitor or-watch --csv surgery_stream.csv --html-report or.html")
        print("  python guardian_angel_suite.py --self-test-all")
        return

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")

    if args.self_test_full:
        sys.exit(subprocess.call([sys.executable, os.path.join(ROOT, "run_all_self_tests.py"), "--full"] + extra, cwd=ROOT, env=env))
    if args.self_test_all:
        sys.exit(subprocess.call([sys.executable, os.path.join(ROOT, "run_all_self_tests.py")] + extra, cwd=ROOT, env=env))

    _, base_cmd = MONITORS[args.monitor]
    cmd = [sys.executable, os.path.join(ROOT, base_cmd[0])] + base_cmd[1:] + extra
    sys.exit(subprocess.call(cmd, cwd=ROOT, env=env))


if __name__ == "__main__":
    main()
