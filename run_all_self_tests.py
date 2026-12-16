#!/usr/bin/env python3
"""
Unified Self-Test Runner for the Guardian-Angel v2.0.0 Research Suite.
  - Default: 16/16 Core Monitors (all Astrarium v2.3.0 84-Clock + Signal Integrity v1.3 + Meta-Supervisor + Watchmaker v9.2 subtools)
  - `--full`: 19/19 Complete Suite + Groupings (adds 4-Unit Squad, 12-Angel Council, 12+1 Binder)

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

CORE_TESTS = [
    ("Guardian-Angel × Astrarium v2.3.0 (NICU/Womb/Birth + HTML)", ["guardian_angel_astrarium_v23.py", "--self-test"]),
    ("Night-Watch v0.5 × Astrarium v2.3.0 (84-Clock Pediatric EEG)", ["subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py", "--self-test"]),
    ("Heart-Watch v0.3 × Astrarium v2.3.0 (84-Clock Cardiac ECG)", ["subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py", "--self-test"]),
    ("Breath-Watch v0.1 × Astrarium v2.3.0 (84-Clock Resp/Apnea)", ["subtools/breathwatch_apnea/breathwatch_astrarium_v23.py", "--self-test"]),
    ("Sepsis-Watch v0.1 × Astrarium v2.3.0 (84-Clock ICU Vitals)", ["subtools/sepsiswatch_icu/sepsiswatch_astrarium_v23.py", "--self-test"]),
    ("Signal Integrity v2.0 Dual-Layer (Pure-NumPy)",       ["guardian_angel_signal_integrity.py", "--self-test"]),
    ("Hierarchical Meta-Supervisor (Tier-1 + Tier-2 Astrarium)",   ["guardian_angel_meta_supervisor.py", "--self-test"]),
    ("Guardian-Angel Open-Source v0.4 (Watchmaker v9.2)",          ["subtools/guardian_angel_open_source/watchmaker_guardian_angel_v04.py", "--self-test"]),
    ("Night-Watch Classic v0.3 (Watchmaker v9.2)",                 ["subtools/nightwatch_pediatric/watchmaker_nightwatch_v03.py", "--self-test"]),
    ("Heart-Watch Classic v0.1 (Watchmaker v9.2)",                 ["subtools/heartwatch_cardiac/watchmaker_heartwatch_v01.py", "--self-test"]),
    ("Optional Public Horolog-312 Bridge (Standalone-Safe)",        ["guardian_angel_horolog_bridge.py", "--self-test"]),
    ("Universal Pluggable N-Domain Medical Bus", ["guardian_angel_domain_bus.py"]),
    ("Expanded 10-Specialty Medical Suite (17 total domains)", ["guardian_angel_medical_specialties.py", "--self-test"]),
    ("Universal Physical Sensor Divisions (8 Industries + Any-CSV)", ["guardian_angel_sensor_domains.py", "--self-test"]),
    ("Guardian-Angel Army (25 Divisions / 134 Ch) + 1 Horolog General", ["guardian_angel_army.py", "--self-test", "--general"]),
    ("Vectorized High-Density Angel Fleet (1,000+ units / 6,000+ ch in <10 ms)", ["guardian_angel_vector_fleet.py", "--self-test"]),
]

GROUPING_TESTS = [
    ("4-Unit Collaborative Squad Gauntlet (1,680 Clocks)",          ["guardian_angel_squad_gauntlet.py"]),
    ("12-Angel Collaborative Council (5,040 Clocks)",               ["guardian_angel_12_council.py"]),
    ("3-Tier 12+1 Astrarium Binder Self-Test (5,124 Clocks)",       ["guardian_angel_12_astrarium_binder.py", "--self-test"]),
]


def main():
    ap = argparse.ArgumentParser(description="Guardian-Angel v2.0.0 Suite Self-Test Runner")
    ap.add_argument("--full", action="store_true", help="Include v4 Helic, 4-Unit Squad, 12-Council, and 12+1 Binder (19/19)")
    args = ap.parse_args()

    tests = CORE_TESTS + (GROUPING_TESTS if args.full else [])
    t_all = time.time()
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")

    passed = 0
    for name, cmd in tests:
        t0 = time.time()
        full_cmd = [sys.executable, os.path.join(ROOT, cmd[0])] + cmd[1:]
        print(f"\n>>> Running: {name}", flush=True)
        proc = subprocess.run(full_cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        dt = time.time() - t0
        if proc.returncode == 0:
            passed += 1
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
            last_line = lines[-1] if lines else "OK"
            print(f"    PASS ({dt:.2f}s) — {last_line}", flush=True)
        else:
            print(f"    FAIL ({dt:.2f}s) — rc={proc.returncode}", flush=True)
            print(proc.stdout[-800:], flush=True)
            print(proc.stderr[-800:], flush=True)
            sys.exit(1)

    print(f"\n=== ALL {passed}/{len(tests)} GUARDIAN-ANGEL SUITE SELF-TESTS PASSED in {time.time() - t_all:.2f}s ===", flush=True)


if __name__ == "__main__":
    main()
