#!/usr/bin/env python3
"""
Unified Self-Test Runner for the Guardian-Angel v5.0.0 (Archangel Edition) Research Suite.
  - Default (`--self-test-all`): Runs all 17/17 100% standalone pure-NumPy core tests
    (zero external repos required), plus any optional Astrarium v2.3 / Watchmaker v9.2
    tests if those sibling repos are present.
  - `--full`: Also includes optional 4-Unit Squad, 12-Angel Council, and 12+1 Binder groupings.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR CERTIFIED SAFETY DEVICE.
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

STANDALONE_TESTS = [
    ("Signal Integrity v2.6 Dual-Layer + NaN-Dropout + Velocity-Gated EMA", ["guardian_angel_signal_integrity.py", "--self-test"]),
    ("Universal IO Loader (CSV/TSV/NaN-Dropout/NPY/EDF/PhysioNet WFDB16)",  ["guardian_angel_io.py", "--self-test"]),
    ("Universal Pluggable N-Domain Bus + Fleet-Prior Guard",                ["guardian_angel_domain_bus.py", "--self-test"]),
    ("Expanded 10-Specialty Medical Suite (17 medical domains)",            ["guardian_angel_medical_specialties.py", "--self-test"]),
    ("Universal Physical & Life-Safety Sensor Divisions (14 domains)",      ["guardian_angel_sensor_domains.py", "--self-test"]),
    ("Human Public-Health, Extreme-Env & AI Safety Divisions (12 domains)", ["guardian_angel_human_ai_safety.py", "--self-test"]),
    ("Pediatric, Maternal & Child-Community Divisions (17 domains)",        ["guardian_angel_child_life_safety.py", "--self-test"]),
    ("Expanded Multi-Theater Life-Safety Corps (72 domains)",               ["guardian_angel_expanded_corps.py", "--self-test"]),
    ("300-Division Guardian-Angel Legion (+168 domains)",                   ["guardian_angel_legion.py", "--self-test"]),
    ("600-Division Guardian-Angel Grand Legion (+300 domains)",             ["guardian_angel_grand_legion.py", "--self-test"]),
    ("v5.0.0 Archangel High Command (7 Archangels, EXACTLY 8 Parallel Horologs)",         ["guardian_angel_archangels.py", "--self-test"]),
    ("Guardian-Angel Grand Legion (600 Div / 3,584 Ch under 7 Archangels)",               ["guardian_angel_army.py", "--self-test", "--general"]),
    ("Zero-Blindspot Exact O(1) Directed 5-Lag Command (600..300k Angels / 1.79M Ch)",    ["guardian_angel_vector_legion.py", "--self-test"]),
    ("Vectorized High-Density Angel Fleet (1,000+ units / 6,000+ ch)",                    ["guardian_angel_vector_fleet.py", "--self-test"]),
    ("Pediatric & Critical-Care Core v5.0.0 (Birth + Maternal + ICU + NeonatalSeizure)", ["guardian_angel_pediatric_core.py", "--self-test"]),
    ("BabyHorologBattlegroup v5.0.0 (Angel + Horolog-Raphael Fusion)",                   ["guardian_angel_baby_horolog.py", "--self-test"]),
    ("Optional Public Horolog-312 Bridge (Standalone-Safe)",                              ["guardian_angel_horolog_bridge.py", "--self-test"]),
]

OPTIONAL_ASTRARIUM_TESTS = [
    ("Guardian-Angel × Astrarium v2.3.0 (NICU/Womb/Birth + HTML)",          ["guardian_angel_astrarium_v23.py", "--self-test"]),
    ("Night-Watch v0.5 × Astrarium v2.3.0 (84-Clock Pediatric EEG)",        ["subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py", "--self-test"]),
    ("Heart-Watch v0.3 × Astrarium v2.3.0 (84-Clock Cardiac ECG)",          ["subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py", "--self-test"]),
    ("Breath-Watch v0.1 × Astrarium v2.3.0 (84-Clock Resp/Apnea)",          ["subtools/breathwatch_apnea/breathwatch_astrarium_v23.py", "--self-test"]),
    ("Sepsis-Watch v0.1 × Astrarium v2.3.0 (84-Clock ICU Vitals)",          ["subtools/sepsiswatch_icu/sepsiswatch_astrarium_v23.py", "--self-test"]),
    ("Hierarchical Meta-Supervisor (Tier-1 + Tier-2 Astrarium)",            ["guardian_angel_meta_supervisor.py", "--self-test"]),
    ("Guardian-Angel Open-Source v0.4 (Watchmaker v9.2)",                   ["subtools/guardian_angel_open_source/watchmaker_guardian_angel_v04.py", "--self-test"]),
    ("Night-Watch Classic v0.3 (Watchmaker v9.2)",                          ["subtools/nightwatch_pediatric/watchmaker_nightwatch_v03.py", "--self-test"]),
    ("Heart-Watch Classic v0.1 (Watchmaker v9.2)",                          ["subtools/heartwatch_cardiac/watchmaker_heartwatch_v01.py", "--self-test"]),
]

GROUPING_TESTS = [
    ("4-Unit Collaborative Squad Gauntlet (1,680 Clocks)",                  ["guardian_angel_squad_gauntlet.py"]),
    ("12-Angel Collaborative Council (5,040 Clocks)",                       ["guardian_angel_12_council.py"]),
    ("3-Tier 12+1 Astrarium Binder Self-Test (5,124 Clocks)",               ["guardian_angel_12_astrarium_binder.py", "--self-test"]),
]


def _has_astrarium_v2() -> bool:
    try:
        import guardian_angel_paths
        return guardian_angel_paths.find_astrarium_v2_dir() is not None
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description="Guardian-Angel v5.0.0 (Archangel Edition) Suite Self-Test Runner")
    ap.add_argument("--full", action="store_true", help="Include optional Astrarium/Watchmaker groupings if installed")
    args = ap.parse_args()

    has_opt = _has_astrarium_v2()
    tests = list(STANDALONE_TESTS)
    if has_opt:
        tests.extend(OPTIONAL_ASTRARIUM_TESTS)
        if args.full:
            tests.extend(GROUPING_TESTS)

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

    if not has_opt:
        print(
            "\n[Note] Optional Astrarium v2.3 / Watchmaker sibling engines are not installed; "
            "skipped optional engine tests (Guardian-Angel standalone core is 100% self-contained).",
            flush=True,
        )
    print(f"\n=== ALL {passed}/{len(tests)} GUARDIAN-ANGEL v5.0.0 (ARCHANGEL EDITION) SELF-TESTS PASSED in {time.time() - t_all:.2f}s ===", flush=True)


if __name__ == "__main__":
    main()
