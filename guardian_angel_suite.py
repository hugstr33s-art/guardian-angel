#!/usr/bin/env python3
"""
Guardian-Angel v4.6.0 Unified Suite Launcher — Pediatric Core + 43-Division Guardian-Angel Army + 1 Horolog General.
Covers BirthGuardian, ICUHypoxiaGuardian, and 43 Divisions (17 Medical + 14 Infra + 8 Human/Public + 4 AI Safety + Any-File),
100% standalone (pure NumPy) with optional 1-to-1 public Horolog-312 ("The General") handoff.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR CERTIFIED SAFETY DEVICE.
"""

import argparse
import os
import subprocess
import sys

VERSION = "5.0.0"
ENGINE_VERSION = "5.0.0"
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
    "water-watch":      ("Water-Watch: Drinking Water, Pipelines & Chemical Safety (pH/Turb/Cl2)",  ["guardian_angel_sensor_domains.py", "--division", "water-watch"]),
    "wildfire-watch":   ("Wildfire-Watch: Wildfire Ignition, Air Quality & Hazmat Gas (PM2.5/CO)",  ["guardian_angel_sensor_domains.py", "--division", "wildfire-watch"]),
    "rail-watch":       ("Rail-Watch: Hotbox Bearings, Axles & Transit Safety (Temp/Accel/Brake)",  ["guardian_angel_sensor_domains.py", "--division", "rail-watch"]),
    "hydro-watch":      ("Hydro-Watch: Flash Flood, Levee & Landslide Warning (Stage/Pore/Tilt)",   ["guardian_angel_sensor_domains.py", "--division", "hydro-watch"]),
    "coldchain-watch":  ("ColdChain-Watch: Vaccine, Blood Bank & Food Cold-Chain Integrity",        ["guardian_angel_sensor_domains.py", "--division", "coldchain-watch"]),
    "plant-watch":      ("Plant-Watch: Boiler, Pressure Vessel & Thermal Plant Safety",             ["guardian_angel_sensor_domains.py", "--division", "plant-watch"]),
    # 12 Human Public-Health, Extreme-Environment & AI Safety Divisions (v2.7.0)
    "epidemic-watch":      ("Epidemic-Watch: Wastewater & Syndromic Outbreak Early Warning",           ["guardian_angel_human_ai_safety.py", "--division", "epidemic-watch"]),
    "ocean-watch":         ("Ocean-Watch: Deep-Ocean Tsunami Buoys & Volcano-Ocean Telemetry",         ["guardian_angel_human_ai_safety.py", "--division", "ocean-watch"]),
    "hazard-net-watch":    ("HazardNet-Watch: Early-Warning Sensor Network Self-Health (EW4All)",      ["guardian_angel_human_ai_safety.py", "--division", "hazard-net-watch"]),
    "indoor-safety-watch": ("IndoorSafety-Watch: School & Home Radon, CO & Low-Cost IoT Air Safety",   ["guardian_angel_human_ai_safety.py", "--division", "indoor-safety-watch"]),
    "mine-watch":          ("Mine-Watch: Underground Mining & Confined-Space Gas/Roof Safety",         ["guardian_angel_human_ai_safety.py", "--division", "mine-watch"]),
    "lifesupport-watch":   ("LifeSupport-Watch: Cabin, Submersible & Hyperbaric Life-Support",         ["guardian_angel_human_ai_safety.py", "--division", "lifesupport-watch"]),
    "responder-watch":     ("Responder-Watch: Firefighter & First-Responder Biometrics + SCBA",        ["guardian_angel_human_ai_safety.py", "--division", "responder-watch"]),
    "elder-watch":         ("Elder-Watch: Solo-Living Heat/Cold Stress, CO & Fall Safety",             ["guardian_angel_human_ai_safety.py", "--division", "elder-watch"]),
    "ai-runtime-watch":    ("AI-Runtime-Watch: LLM / Agent Cognitive Drift, Entropy & Latency",        ["guardian_angel_human_ai_safety.py", "--division", "ai-runtime-watch"]),
    "ai-hardware-watch":   ("AI-Hardware-Watch: GPU/NPU Die Temp, HBM ECC, VRM & UPS Survival",        ["guardian_angel_human_ai_safety.py", "--division", "ai-hardware-watch"]),
    "embodied-ai-watch":   ("Embodied-AI-Watch: Autonomous Robot & Vehicle Sensor-Spoofing Shield",    ["guardian_angel_human_ai_safety.py", "--division", "embodied-ai-watch"]),
    "ai-memory-watch":     ("AI-Memory-Watch: Long-Term Memory, Retrieval & Identity Continuity",      ["guardian_angel_human_ai_safety.py", "--division", "ai-memory-watch"]),
    "any-sensor":       ("Zero-Config Any-Sensor Monitor (CSV/TSV/NPY/EDF/WFDB + Fleet Prior)",     ["guardian_angel_sensor_domains.py"]),
    "io-loader":        ("Universal File Loader & NaN-Dropout Inspector (CSV/TSV/NPY/EDF/WFDB16)",  ["guardian_angel_io.py"]),
    # Pediatric, Perinatal & Critical-Care Physiological Core (v2.8.0)
    "archangels":       ("v5.0.0 Archangel High Command (7 Archangels, EXACTLY 8 Parallel Horologs: Michael Fast+Slow + 6 Specialists)", ["guardian_angel_archangels.py"]),
    "pediatric-core":   ("Pediatric Core v5.0.0 Self-Test (Birth + Maternal + ICU + Seizure + vol_gate)", ["guardian_angel_pediatric_core.py"]),
    "birth-guardian":   ("BirthGuardian v5.0.0: Zero-Training Labor CTG (CTU-UHB 0.7803 Severe AUC)",["guardian_angel_pediatric_core.py", "--mode", "birth"]),
    "icu-guardian":     ("ICUHypoxiaGuardian v5.0.0: Normoxic-Anchor ICU + PICS Preterm Brady Guard",["guardian_angel_pediatric_core.py", "--mode", "icu"]),
    "seizure-guardian": ("NeonatalSeizureGuardian v5.0.0: 18-Deriv EEG + vol_gate + Coherence + Electrodecremental", ["guardian_angel_pediatric_core.py", "--mode", "seizure"]),
    "baby-horolog":     ("BabyHorologBattlegroup v5.0.0: Angel + Horolog-Raphael Bedside Fusion",          ["guardian_angel_baby_horolog.py"]),
    # Core Engines, Army + Archangel High Command, Groupings & Bridge
    "army":             ("Guardian-Angel Grand Legion (600 Div / 3,584 Ch under 7 Archangels & 8 Parallel Horologs)", ["guardian_angel_army.py"]),
    "vector-legion":    ("Zero-Blindspot Exact O(1) Directed 5-Lag Engine (600..300k Angels / 1.79M Ch @ 1.1 Hz)",        ["guardian_angel_vector_legion.py"]),
    "vector-fleet":     ("Vectorized High-Density Fleet (10,000+ Patients / 60,000 Ch @ 24 Hz)",  ["guardian_angel_vector_fleet.py"]),
    "integrity":        ("Signal Integrity v2.6 (Dual-Layer + NaN-Dropout + Velocity-Gated EMA) (Dual-Layer + Watcher-Gated EMA + Localization)",   ["guardian_angel_signal_integrity.py"]),
    "domain-bus":       ("Universal Pluggable N-Domain Bus (Calm/Flip/Cascade + Horolog Pack)",     ["guardian_angel_domain_bus.py"]),
    "specialties":      ("All 10 Expanded Medical Specialties Registry & Self-Test",                ["guardian_angel_medical_specialties.py"]),
    "sensor-domains":   ("All 14 Universal Physical & Life-Safety Sensor Divisions Registry & Self-Test",          ["guardian_angel_sensor_domains.py"]),
    "human-ai-safety":  ("All 12 Human Public-Health, Extreme-Env & AI Safety Divisions Self-Test",    ["guardian_angel_human_ai_safety.py"]),
    "child-safety":     ("All 17 Pediatric, Maternal & Child-Community Divisions Self-Test",           ["guardian_angel_child_life_safety.py"]),
    "expanded-corps":   ("All 72 Expanded Multi-Theater Life-Safety Divisions Self-Test",              ["guardian_angel_expanded_corps.py"]),
    "legion":           ("All 168 Legion Multi-Theater Life-Safety Divisions Self-Test (300 Total)",      ["guardian_angel_legion.py"]),
    "grand-legion":     ("All 300 Grand Legion Multi-Theater Life-Safety Divisions Self-Test (600 Total)", ["guardian_angel_grand_legion.py"]),
    "meta":             ("Tier-2 Hierarchical Meta-Supervisor (420 Clocks + tau_coherence)",        ["guardian_angel_meta_supervisor.py"]),
    "squad":            ("4-Unit Collaborative Squad (1,680 Clocks)",                               ["guardian_angel_squad_gauntlet.py"]),
    "council":          ("12-Angel Collaborative Council (5,040 Clocks, Organ-Agnostic)",           ["guardian_angel_12_council.py"]),
    "binder":           ("3-Tier 12+1 Binder (5,124 Clocks + optional --horolog bridge)",           ["guardian_angel_12_astrarium_binder.py"]),
    "horolog":          ("Optional Public Horolog-312 Bridge (25-Trace Packer + Layer Readout)",    ["guardian_angel_horolog_bridge.py"]),
}


def main():
    ap = argparse.ArgumentParser(
        description=f"Guardian-Angel v{VERSION} (Archangel Edition) — 7 Archangels & 8 Parallel Horologs + 600-Division Grand Legion"
    )
    ap.add_argument("--version", action="store_true", help="Print Guardian-Angel suite version")
    ap.add_argument("--list", action="store_true", help="List all pediatric core monitors, 43 divisions, engines, and groupings")
    ap.add_argument("--self-test-all", action="store_true", help="Run all standalone core suite self-tests (17/17, zero external repos required)")
    ap.add_argument("--self-test-full", action="store_true", help="Run full 21/21 self-test including Squad, 12-Council, and 12+1 Binder")
    ap.add_argument("--monitor", choices=list(MONITORS), help="Division, engine, or grouping to launch")
    args, extra = ap.parse_known_args()

    if args.version:
        print(f"Guardian-Angel v{VERSION} (Archangel Edition: 7 Archangels, 8 Parallel Horologs + 600-Division Grand Legion, 100% Pure NumPy)")
        return

    if args.list or (not args.monitor and not args.self_test_all and not args.self_test_full):
        print(f"Guardian-Angel v{VERSION} — Archangel Edition (7 Archangels & 8 Parallel Horologs, RESEARCH PROTOTYPES ONLY):")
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

    def _has_astrarium() -> bool:
        try:
            import guardian_angel_paths
            return guardian_angel_paths.find_astrarium_v2_dir() is not None
        except Exception:
            return False

    _, base_cmd = MONITORS[args.monitor]
    # On clean standalone clones without optional Astrarium v2.3, route Core 7 cleanly to standalone pure-NumPy engine!
    if args.monitor in ("nicu", "womb", "birth", "night", "heart", "breath", "sepsis") and not _has_astrarium():
        # Map --edf to --csv since guardian_angel_io handles EDF/WFDB/CSV/TSV/NPY natively
        mapped_extra = ["--csv" if x == "--edf" else x for x in extra]
        cmd = [sys.executable, os.path.join(ROOT, "guardian_angel_sensor_domains.py")] + mapped_extra
    else:
        cmd = [sys.executable, os.path.join(ROOT, base_cmd[0])] + base_cmd[1:] + extra
    sys.exit(subprocess.call(cmd, cwd=ROOT, env=env))


if __name__ == "__main__":
    main()
