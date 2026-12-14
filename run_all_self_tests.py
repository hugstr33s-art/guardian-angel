#!/usr/bin/env python3
"""
Unified Self-Test Runner for the Guardian-Angel Research Suite.
Verifies all Astrarium v2.3.0 (84-Clock) and classic Watchmaker v9.2 subtools live.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

TESTS = [
    ("Guardian-Angel × Astrarium v2.3.0 (4 modes + HTML)", ["guardian_angel_astrarium_v23.py", "--self-test"]),
    ("Night-Watch v0.4 × Astrarium v2.3.0 (84-Clock EEG)", ["subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py", "--self-test"]),
    ("Heart-Watch v0.2 × Astrarium v2.3.0 (84-Clock ECG)", ["subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py", "--self-test"]),
    ("Guardian-Angel Open-Source v0.4 (Watchmaker v9.2)",  ["subtools/guardian_angel_open_source/watchmaker_guardian_angel_v04.py", "--self-test"]),
    ("Night-Watch Classic v0.3 (Watchmaker v9.2)",         ["subtools/nightwatch_pediatric/watchmaker_nightwatch_v03.py", "--self-test"]),
    ("Heart-Watch Classic v0.1 (Watchmaker v9.2)",         ["subtools/heartwatch_cardiac/watchmaker_heartwatch_v01.py", "--self-test"]),
]


def main():
    t_all = time.time()
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")

    passed = 0
    for name, cmd in TESTS:
        t0 = time.time()
        full_cmd = [sys.executable, os.path.join(ROOT, cmd[0])] + cmd[1:]
        print(f"\n>>> Running: {name}")
        proc = subprocess.run(full_cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        dt = time.time() - t0
        if proc.returncode == 0:
            passed += 1
            last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
            print(f"    PASS ({dt:.2f}s) — {last_line}")
        else:
            print(f"    FAIL ({dt:.2f}s) — rc={proc.returncode}")
            print(proc.stdout[-800:])
            print(proc.stderr[-800:])
            sys.exit(1)

    print(f"\n=== ALL {passed}/{len(TESTS)} GUARDIAN-ANGEL SUITE SELF-TESTS PASSED in {time.time() - t_all:.2f}s ===")


if __name__ == "__main__":
    main()
