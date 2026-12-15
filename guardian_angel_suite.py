#!/usr/bin/env python3
"""
Guardian-Angel v1.0.0 Unified Suite Launcher (Powered by Astrarium v2.3.0 — 84 Clocks)
Single entrypoint to list, self-test, or launch any Guardian-Angel research monitor.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

import argparse
import os
import subprocess
import sys

VERSION = "1.0.0"
ENGINE_VERSION = "2.3.0"
ROOT = os.path.dirname(os.path.abspath(__file__))

MONITORS = {
    "nicu":   ("NICU 19-ch Neonatal Seizure EEG (Hepta-Sphere)",  ["guardian_angel_astrarium_v23.py", "--mode", "nicu"]),
    "womb":   ("Womb-Arrhythmia 5-ch Fetal ECG (Hepta-Sphere)",   ["guardian_angel_astrarium_v23.py", "--mode", "womb"]),
    "birth":  ("Birth-Watch Intrapartum Labor CTG (Unified)",     ["guardian_angel_astrarium_v23.py", "--mode", "ctg"]),
    "night":  ("Night-Watch v0.4 Pediatric EEG (Unified)",        ["subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py"]),
    "heart":  ("Heart-Watch v0.2 Cardiac ECG (Unified)",          ["subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py"]),
    "breath": ("Breath-Watch v0.1 Respiratory & Apnea (Unified)", ["subtools/breathwatch_apnea/breathwatch_astrarium_v23.py"]),
    "sepsis": ("Sepsis-Watch v0.1 ICU Multi-Vital (Unified)",     ["subtools/sepsiswatch_icu/sepsiswatch_astrarium_v23.py"]),
    "meta":   ("Hierarchical Meta-Supervisor (Tier-2 84 Clocks)", ["guardian_angel_meta_supervisor.py"]),
    "squad":  ("4-Unit Collaborative Team Gauntlet (1,680 Clocks)", ["guardian_angel_squad_gauntlet.py"]),
    "council":("12-Angel Fully Collaborative Council (5,040 Clocks)",["guardian_angel_12_council.py"]),
    "binder": ("3-Tier 12-Angel + Stock Astrarium v2.3 Binder (5,124)",["guardian_angel_12_astrarium_binder.py"]),
    "v4-helic":("12+1 v4 Helic Edition Compliance & Field Decoder (4,032/9,072)",["guardian_angel_v4_helic.py"]),
}


def main():
    ap = argparse.ArgumentParser(description=f"Guardian-Angel v{VERSION} Unified Research Suite Launcher (Astrarium v{ENGINE_VERSION})")
    ap.add_argument("--version", action="store_true", help="Print Guardian-Angel suite and engine versions")
    ap.add_argument("--list", action="store_true", help="List all available monitors")
    ap.add_argument("--self-test-all", action="store_true", help="Run full 9/9 suite self-test")
    ap.add_argument("--monitor", choices=list(MONITORS), help="Monitor to launch")
    args, extra = ap.parse_known_args()

    if args.version:
        print(f"Guardian-Angel v{VERSION} (Powered by Chronostic Astrarium v{ENGINE_VERSION})")
        return

    if args.list or (not args.monitor and not args.self_test_all):
        print(f"Guardian-Angel v{VERSION} × Astrarium v{ENGINE_VERSION} Research Suite (RESEARCH PROTOTYPES ONLY):")
        for k, (desc, _) in MONITORS.items():
            print(f"  --monitor {k:<7s} : {desc}")
        print("\nExamples:")
        print("  python guardian_angel_suite.py --self-test-all")
        print("  python guardian_angel_suite.py --monitor birth --csv labor_ctg.csv --html-report bw.html")
        print("  python guardian_angel_suite.py --monitor meta --self-test")
        return

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")

    if args.self_test_all:
        sys.exit(subprocess.call([sys.executable, os.path.join(ROOT, "run_all_self_tests.py")], cwd=ROOT, env=env))

    _, base_cmd = MONITORS[args.monitor]
    cmd = [sys.executable, os.path.join(ROOT, base_cmd[0])] + base_cmd[1:] + extra
    sys.exit(subprocess.call(cmd, cwd=ROOT, env=env))


if __name__ == "__main__":
    main()
