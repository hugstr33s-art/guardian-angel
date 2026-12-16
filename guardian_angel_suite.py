#!/usr/bin/env python3
"""
Guardian-Angel v2.0.0 Unified Suite Launcher
Powered by Chronostic Astrarium v2.3.0 (84 Clocks), v4.0.0rc1 Helic Edition (4,032 Clocks, helic-field-2),
and Standalone Signal Integrity & Signed-Symmetry Monitor v1.3 (Pure-NumPy).
Single entrypoint to list, self-test, or launch any Guardian-Angel research monitor or grouping.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

import argparse
import os
import subprocess
import sys

VERSION = "2.0.0"
ENGINE_VERSION = "2.3.0-final"
ENGINE_V4_VERSION = "4.0.0-final (helic-field-2)"
ROOT = os.path.dirname(os.path.abspath(__file__))

MONITORS = {
    "nicu":      ("NICU 19-ch Neonatal Seizure EEG (Hepta-Sphere)",                  ["guardian_angel_astrarium_v23.py", "--mode", "nicu"]),
    "womb":      ("Womb-Arrhythmia 5-ch Fetal ECG (Hepta-Sphere)",                   ["guardian_angel_astrarium_v23.py", "--mode", "womb"]),
    "birth":     ("Birth-Watch Intrapartum Labor CTG (Home-Anchored Unified)",       ["guardian_angel_astrarium_v23.py", "--mode", "ctg"]),
    "night":     ("Night-Watch v0.5 Pediatric EEG (Core-Only Guardrail Unified)",    ["subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py"]),
    "heart":     ("Heart-Watch v0.3 Cardiac ECG (>=30Hz QRS Unified)",               ["subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py"]),
    "breath":    ("Breath-Watch v0.1 Respiratory & Apnea (Unified)",                 ["subtools/breathwatch_apnea/breathwatch_astrarium_v23.py"]),
    "sepsis":    ("Sepsis-Watch v0.1 ICU Multi-Vital (Unified)",                     ["subtools/sepsiswatch_icu/sepsiswatch_astrarium_v23.py"]),
    "integrity": ("Signal Integrity v2.0 (Dual-Layer Polarity-vs-Regime + Localization + 0dB RMS)",       ["guardian_angel_signal_integrity.py"]),
    "meta":      ("Tier-2 Hierarchical Meta-Supervisor (420 Clocks + tau_coherence)",["guardian_angel_meta_supervisor.py"]),
    "squad":     ("4-Unit Collaborative Squad (1,680 / 5,712 Clocks with --v4-helic)",["guardian_angel_squad_gauntlet.py"]),
    "council":   ("12-Angel Collaborative Council (5,040 Clocks, Organ-Agnostic)",   ["guardian_angel_12_council.py"]),
    "binder":    ("3-Tier 12+1 Binder (5,124 Stock / 9,072 v4 Helic Clocks)",        ["guardian_angel_12_astrarium_binder.py"]),
    "v4-helic":  ("v4 Helic Edition (helic-field-2) Field Decoder & Severity",       ["guardian_angel_v4_helic.py"]),
    "horolog":   ("Optional Public Horolog-312 Bridge (25-Trace Packer + Layer Readout)", ["guardian_angel_horolog_bridge.py"]),
}


def main():
    ap = argparse.ArgumentParser(
        description=f"Guardian-Angel v{VERSION} Unified Research Suite Launcher (Astrarium v{ENGINE_VERSION} + v{ENGINE_V4_VERSION})"
    )
    ap.add_argument("--version", action="store_true", help="Print Guardian-Angel suite and engine versions")
    ap.add_argument("--list", action="store_true", help="List all available monitors and groupings")
    ap.add_argument("--self-test-all", action="store_true", help="Run 10/10 core suite self-test (add --full for 14/14 including groupings & v4 Helic)")
    ap.add_argument("--self-test-full", action="store_true", help="Run full 14/14 self-test including Squad, 12-Council, 12+1 Binder, and v4 Helic")
    ap.add_argument("--monitor", choices=list(MONITORS), help="Monitor or grouping to launch")
    args, extra = ap.parse_known_args()

    if args.version:
        print(f"Guardian-Angel v{VERSION} (Chronostic Astrarium v{ENGINE_VERSION} + v{ENGINE_V4_VERSION} + Signal Integrity v{VERSION})")
        return

    if args.list or (not args.monitor and not args.self_test_all and not args.self_test_full):
        print(f"Guardian-Angel v{VERSION} × Astrarium v{ENGINE_VERSION} / v{ENGINE_V4_VERSION} Research Suite (RESEARCH PROTOTYPES ONLY):")
        for k, (desc, _) in MONITORS.items():
            print(f"  --monitor {k:<9s} : {desc}")
        print("\nExamples:")
        print("  python guardian_angel_suite.py --self-test-all")
        print("  python guardian_angel_suite.py --self-test-full")
        print("  python guardian_angel_suite.py --monitor integrity --csv ecg_stream.csv --html-report integrity.html")
        print("  python guardian_angel_suite.py --monitor squad --v4-helic")
        print("  python guardian_angel_suite.py --monitor binder --self-test --v4-helic")
        print("  python guardian_angel_suite.py --monitor birth --csv labor_ctg.csv --html-report bw.html")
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
