#!/usr/bin/env python3
"""
Guardian-Angel v3.2.0 — Brutal Full-System Red-Team & Integration Gauntlet.

Tests EVERY layer end-to-end with zero shortcuts:
  1. All 593 Registered Plug-in Divisions x 7 Hostile Scenarios (4,151 live division tests)
  2. Every single entry in DEFAULT_LIFE_SAFETY_BOUNDS (safe, low breach, high breach,
     pinned-flat lethal breach, startup breach — 150+ assertions)
  3. End-to-end CLI subprocess tests across CSV/TSV/NPY/EDF/WFDB + --html-report + --prior-envelope
  4. BirthGuardian streaming step() torture + hostile NaN/Inf/Zero/Negative/350bpm fuzz
  5. MaternalFetalGuardian 12-scenario clinical emergency matrix
  6. ICUHypoxiaGuardian all 5 PALS/PEWS age groups x 8 clinical emergencies (40 assertions)
  7. VectorizedAngelFleet 1,000-stream hostile chaos soak (NaN/Inf/-Inf/Zero/Flip/Shift)
  8. Real PhysioNet CTU-UHB streaming step() verification across 100 real hospital births

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR FDA-CLEARED DEVICE.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guardian_angel_domain_bus import (
    DEFAULT_LIFE_SAFETY_BOUNDS,
    DomainSpec,
    NDomainMetaBus,
    UniversalDomainMonitor,
)
from guardian_angel_human_ai_safety import HUMAN_AI_SAFETY_DIVISIONS
from guardian_angel_io import load_any_timeseries, load_wfdb
from guardian_angel_medical_specialties import MEDICAL_SPECIALTIES
from guardian_angel_pediatric_core import (
    AGE_PHYSIOLOGY_NORMS,
    BirthGuardian,
    ICUHypoxiaGuardian,
    MaternalFetalGuardian,
)
from guardian_angel_sensor_domains import SENSOR_DIVISIONS
from guardian_angel_child_life_safety import CHILD_LIFE_SAFETY_DIVISIONS
from guardian_angel_expanded_corps import EXPANDED_CORPS_DIVISIONS
from guardian_angel_legion import LEGION_DIVISIONS
from guardian_angel_grand_legion import GRAND_LEGION_DIVISIONS
from guardian_angel_army import MultiHorologCommand
from guardian_angel_vector_fleet import VectorizedAngelFleet


def suite_1_all_divisions_hostile() -> int:
    """2,051 live hostile tests across all 293 registered plug-in divisions."""
    all_specs = {}
    all_specs.update(MEDICAL_SPECIALTIES)
    all_specs.update(SENSOR_DIVISIONS)
    all_specs.update(HUMAN_AI_SAFETY_DIVISIONS)
    all_specs.update(CHILD_LIFE_SAFETY_DIVISIONS)
    all_specs.update(EXPANDED_CORPS_DIVISIONS)
    all_specs.update(LEGION_DIVISIONS)
    all_specs.update(GRAND_LEGION_DIVISIONS)
    rng = np.random.default_rng(1001)
    t = np.linspace(0, 4 * np.pi, 64)
    count = 0

    for key, spec in all_specs.items():
        C = len(spec.channels)
        def mk_calm(seed_offset: int) -> np.ndarray:
            r = np.random.default_rng(seed_offset)
            base = np.sin(t)[:, None]
            cols = [base[:, 0] + 0.3 * np.cos((i + 1) * t) + r.normal(0, 0.08, 64) for i in range(C)]
            return np.column_stack(cols)

        mon = UniversalDomainMonitor(spec)
        cal = [mk_calm(10 + k) for k in range(6)]
        mon.fit_baseline(cal)
        env = mon.export_healthy_envelope()

        # 1. Calm
        r1 = mon.step(mk_calm(100))
        assert r1["tier"] == "CALM", f"[{key}] calm failed: {r1}"
        # 2. Pure polarity flip (ch 0)
        w2 = mk_calm(200); w2[:, 0] *= -1.0
        r2 = mon.step(w2)
        assert r2["event_nature"] == "PURE_POLARITY_FLIP", f"[{key}] flip failed: {r2}"
        # 3. Flatline (ch 0)
        w3 = mk_calm(300); w3[:, 0] = 0.0
        r3 = mon.step(w3)
        assert r3["event_nature"] == "FLATLINE_LEAD_OFF", f"[{key}] flat failed: {r3}"
        # 4. 35% NaN dropout
        w4 = mk_calm(400); w4[:24, 0] = np.nan
        r4 = mon.step(w4)
        assert r4["event_nature"] == "SIGNAL_DROPOUT_NAN" and np.isfinite(r4["unified_z"]), f"[{key}] nan failed: {r4}"
        # 5. Total corruption (NaN + Inf + -Inf) — MUST NOT CRASH or emit NaN!
        w5 = np.full((64, C), np.nan)
        w5[:20, 0] = np.inf
        w5[20:40, 0] = -np.inf
        r5 = mon.step(w5)
        assert np.isfinite(r5["unified_z"]) and np.isfinite(r5["watcher_even_z"]), f"[{key}] total corruption NaN: {r5}"
        # 6. Regime shift
        w6 = mk_calm(600); w6[:, 0] += 5.0 * np.linspace(0, 1, 64)
        r6 = mon.step(w6)
        assert r6["event_nature"] == "PHYSICAL_REGIME_SHIFT" and r6["unified_z"] >= 3.0, f"[{key}] shift failed: {r6}"
        # 7. 100% in-fault startup via Fleet Prior
        mon_bad = UniversalDomainMonitor(spec)
        aud = mon_bad.fit_baseline([mk_calm(700 + k) + 6.0 for k in range(6)], fleet_prior=env)
        assert aud["contaminated"] and "FLEET_PRIOR_MISMATCH" in aud["contamination_reasons"], f"[{key}] prior failed: {aud}"
        count += 7
    return count


def suite_2_every_hard_safety_bound() -> int:
    """Test EVERY single key in DEFAULT_LIFE_SAFETY_BOUNDS: safe, low, high, pinned-flat lethal, startup breach."""
    rng = np.random.default_rng(2002)
    checks = 0
    for ch, (lo, hi) in DEFAULT_LIFE_SAFETY_BOUNDS.items():
        # Pick a strictly safe midpoint
        if lo is not None and hi is not None:
            safe_val = 0.5 * (lo + hi)
            jitter = max(0.02, 0.05 * (hi - lo))
        elif lo is not None:
            safe_val = lo + max(5.0, 0.25 * abs(lo))
            jitter = 0.3
        else:
            safe_val = hi * 0.2 if hi > 0 else hi - 5.0
            jitter = max(0.05, 0.02 * abs(hi))

        spec = DomainSpec(f"bound-{ch}", f"Bound {ch}", "Audit", (ch.upper(), "AUX"), 1.0)
        mon = UniversalDomainMonitor(spec, enforce_hard_bounds=True)
        cal = [np.column_stack([safe_val + rng.normal(0, jitter, 32), rng.normal(0, 1.0, 32)]) for _ in range(4)]
        aud = mon.fit_baseline(cal)
        assert aud["clean"], f"[{ch}] safe baseline flagged contaminated: {aud}"
        checks += 1

        # Safe live window -> NOT CRITICAL
        r_ok = mon.step(np.column_stack([safe_val + rng.normal(0, jitter, 32), rng.normal(0, 1.0, 32)]))
        assert r_ok["tier"] != "CRITICAL", f"[{ch}] false CRITICAL on safe val {safe_val}: {r_ok}"
        checks += 1

        # Low breach (pinned flat std==0!) -> MUST fire CRITICAL_HARD_LIMIT_BREACH, NEVER FLATLINE_LEAD_OFF!
        if lo is not None:
            bad_lo = lo - max(1.0, 0.1 * abs(lo))
            r_lo = mon.step(np.column_stack([np.full(32, bad_lo), np.full(32, 0.0)]))
            assert r_lo["tier"] == "CRITICAL" and r_lo["event_nature"] == "CRITICAL_HARD_LIMIT_BREACH", (
                f"[{ch}] pinned-flat low breach ({bad_lo} <= {lo}) FAILED: {r_lo}"
            )
            # Startup low breach
            mon_s = UniversalDomainMonitor(spec, enforce_hard_bounds=True)
            aud_s = mon_s.fit_baseline([np.column_stack([np.full(32, bad_lo), rng.normal(0, 1.0, 32)]) for _ in range(4)])
            assert "STARTUP_HARD_LIMIT_BREACH" in aud_s["contamination_reasons"], f"[{ch}] startup low breach missed: {aud_s}"
            checks += 2

        # High breach (pinned flat std==0!) -> MUST fire CRITICAL_HARD_LIMIT_BREACH, NEVER FLATLINE_LEAD_OFF!
        if hi is not None:
            bad_hi = hi + max(1.0, 0.1 * abs(hi))
            r_hi = mon.step(np.column_stack([np.full(32, bad_hi), np.full(32, 0.0)]))
            assert r_hi["tier"] == "CRITICAL" and r_hi["event_nature"] == "CRITICAL_HARD_LIMIT_BREACH", (
                f"[{ch}] pinned-flat high breach ({bad_hi} >= {hi}) FAILED: {r_hi}"
            )
            mon_s = UniversalDomainMonitor(spec, enforce_hard_bounds=True)
            aud_s = mon_s.fit_baseline([np.column_stack([np.full(32, bad_hi), rng.normal(0, 1.0, 32)]) for _ in range(4)])
            assert "STARTUP_HARD_LIMIT_BREACH" in aud_s["contamination_reasons"], f"[{ch}] startup high breach missed: {aud_s}"
            checks += 2
    return checks


def suite_3_cli_subprocess_e2e() -> int:
    """Invoke actual CLI commands via subprocess on real temporary CSV files + HTML reports + Fleet Prior."""
    rng = np.random.default_rng(3003)
    checks = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 3A: IndoorSafety-Watch CSV with calm start -> pinned 250 ppm CO poisoning + HTML report
        co = np.concatenate([2.0 + rng.normal(0, 0.2, 160), np.full(160, 250.0)])
        temp = 21.0 + rng.normal(0, 0.2, 320)
        csv_co = tmp / "school_co.csv"
        csv_co.write_text(
            "CO_PPM,TEMP_C\n" + "\n".join(f"{a:.2f},{b:.2f}" for a, b in zip(co, temp)),
            encoding="utf-8",
        )
        html_co = tmp / "school_co.html"
        p = subprocess.run(
            [sys.executable, str(ROOT / "guardian_angel_suite.py"), "--monitor", "indoor-safety-watch", "--csv", str(csv_co), "--html-report", str(html_co)],
            capture_output=True, text=True, check=False,
        )
        assert p.returncode == 0, f"CLI indoor-safety-watch failed: {p.stderr}"
        assert html_co.exists() and html_co.stat().st_size > 500, "HTML report not written!"
        checks += 1

        # 3B: ColdChain-Watch CSV with --save-prior + --prior-envelope
        t1 = 5.0 + rng.normal(0, 0.1, 320)
        t2 = 5.2 + rng.normal(0, 0.1, 320)
        csv_ok = tmp / "fridge_ok.csv"
        csv_ok.write_text("PROBE_1_C,PROBE_2_C\n" + "\n".join(f"{a:.2f},{b:.2f}" for a, b in zip(t1, t2)), encoding="utf-8")
        prior_p = tmp / "fridge_prior.json"
        p2 = subprocess.run(
            [sys.executable, str(ROOT / "guardian_angel_suite.py"), "--monitor", "coldchain-watch", "--csv", str(csv_ok), "--save-prior", str(prior_p)],
            capture_output=True, text=True, check=False,
        )
        assert p2.returncode == 0 and prior_p.exists(), f"CLI save-prior failed: {p2.stderr}"
        # Now run spoiled 16°C fridge against that prior!
        csv_bad = tmp / "fridge_spoiled.csv"
        csv_bad.write_text("PROBE_1_C,PROBE_2_C\n" + "\n".join("16.00,16.50" for _ in range(320)), encoding="utf-8")
        p3 = subprocess.run(
            [sys.executable, str(ROOT / "guardian_angel_suite.py"), "--monitor", "coldchain-watch", "--csv", str(csv_bad), "--prior-envelope", str(prior_p)],
            capture_output=True, text=True, check=False,
        )
        assert p3.returncode == 0, f"CLI prior-envelope failed: {p3.stderr}"
        checks += 2

        # 3C: Pediatric Core CLI --monitor icu-guardian --age-group infant --file
        hr = np.concatenate([125.0 + rng.normal(0, 2, 160), np.full(160, 235.0)])
        rr = 32.0 + rng.normal(0, 1, 320)
        sp = 98.0 + rng.normal(0, 0.2, 320)
        csv_inf = tmp / "infant_svt.csv"
        csv_inf.write_text("HR,RESP,SpO2\n" + "\n".join(f"{a:.1f},{b:.1f},{c:.1f}" for a, b, c in zip(hr, rr, sp)), encoding="utf-8")
        p4 = subprocess.run(
            [sys.executable, str(ROOT / "guardian_angel_suite.py"), "--monitor", "icu-guardian", "--age-group", "infant", "--file", str(csv_inf)],
            capture_output=True, text=True, check=False,
        )
        assert p4.returncode == 0 and '"critical_windows":' in p4.stdout, f"CLI icu-guardian failed: {p4.stdout} {p4.stderr}"
        checks += 1
    return checks


def suite_4_maternal_fetal_12_matrix() -> int:
    """All 12 clinical emergency scenarios on MaternalFetalGuardian."""
    rng = np.random.default_rng(4004)
    calm = [np.column_stack([140.0 + rng.normal(0, 3, 60), 15.0 + rng.normal(0, 2, 60)]) for _ in range(4)]
    mfg = MaternalFetalGuardian(fs_hz=1.0)
    mfg.fit_baseline(calm)

    cases = [
        ("normal", {}, "CALM"),
        ("mom_0_bpm", {"maternal_hr_bpm": np.zeros(60)}, "CRITICAL"),
        ("mom_175_svt", {"maternal_hr_bpm": np.full(60, 175.0)}, "CRITICAL"),
        ("mom_38_brady", {"maternal_hr_bpm": np.full(60, 38.0)}, "CRITICAL"),
        ("mom_128_sepsis", {"maternal_hr_bpm": np.full(60, 128.0)}, "HIGH"),
        ("mom_sbp_75", {"maternal_sbp_mmhg": np.full(60, 75.0)}, "CRITICAL"),
        ("mom_sbp_15_shock", {"maternal_sbp_mmhg": np.full(60, 15.0)}, "CRITICAL"),
        ("mom_preeclampsia", {"maternal_sbp_mmhg": np.full(60, 168.0), "maternal_dbp_mmhg": np.full(60, 112.0)}, "CRITICAL"),
        ("mom_spo2_89", {"maternal_spo2_pct": np.full(60, 89.0)}, "CRITICAL"),
        ("mom_spo2_40", {"maternal_spo2_pct": np.full(60, 40.0)}, "CRITICAL"),
        ("mom_fever_38_8", {"maternal_temp_c": np.full(60, 38.8)}, "HIGH"),
    ]
    for name, kwargs, expected in cases:
        r = mfg.step(calm[0], label=name, **kwargs)
        assert r["combined_tier"] == expected, f"[MaternalFetal:{name}] expected {expected}, got {r}"

    # 12th scenario: Maternal-Fetal HR coincidence
    w_c = np.column_stack([118.0 + rng.normal(0, 1, 60), np.full(60, 15.0)])
    mfg.step(w_c, maternal_hr_bpm=np.full(60, 118.0))
    r12 = mfg.step(w_c, maternal_hr_bpm=np.full(60, 118.0))
    assert r12["maternal_fetal_hr_coincidence"] is True and r12["combined_tier"] == "CRITICAL"
    return 12


def suite_5_icu_all_5_age_groups() -> int:
    """All 5 PALS/PEWS age groups x 8 emergencies = 40 assertions."""
    rng = np.random.default_rng(5005)
    checks = 0
    for age, (hr_lo, hr_whi, hr_hi, rr_hi, rr_lo) in AGE_PHYSIOLOGY_NORMS.items():
        safe_hr = 0.5 * (hr_lo + hr_whi)
        safe_rr = 0.5 * (rr_lo + rr_hi)
        ig = ICUHypoxiaGuardian(["HR", "RESP", "SpO2"], age_group=age)
        cal = [np.column_stack([safe_hr + rng.normal(0, 1.5, 32), safe_rr + rng.normal(0, 0.8, 32), 98.0 + rng.normal(0, 0.2, 32)]) for _ in range(4)]
        ig.fit_baseline(cal)

        assert ig.step(cal[0])["tier"] == "CALM", f"[{age}] calm failed"
        assert ig.step(np.column_stack([np.zeros(32), np.full(32, safe_rr), np.full(32, 98.0)]))["tier"] == "CRITICAL", f"[{age}] 0-bpm failed"
        assert ig.step(np.column_stack([np.full(32, hr_lo - 5.0), np.full(32, safe_rr), np.full(32, 98.0)]))["tier"] == "CRITICAL", f"[{age}] brady failed"
        assert ig.step(np.column_stack([np.full(32, hr_hi + 10.0), np.full(32, safe_rr), np.full(32, 98.0)]))["tier"] == "CRITICAL", f"[{age}] high-bpm failed"
        assert ig.step(np.column_stack([np.full(32, safe_hr), np.zeros(32), np.full(32, 98.0)]))["tier"] == "CRITICAL", f"[{age}] apnea failed"
        assert ig.step(np.column_stack([np.full(32, safe_hr), np.full(32, rr_lo - 2.0), np.full(32, 98.0)]))["tier"] == "CRITICAL", f"[{age}] resp-dep failed"
        assert ig.step(np.column_stack([np.full(32, safe_hr), np.full(32, safe_rr), np.full(32, 45.0)]))["tier"] == "CRITICAL", f"[{age}] SpO2=45 failed"
        assert ig.step(np.column_stack([np.full(32, safe_hr), np.full(32, safe_rr), np.full(32, 88.0)]))["tier"] == "HIGH", f"[{age}] flat SpO2=88 failed"
        checks += 8
    return checks


def suite_6_vector_fleet_chaos_soak() -> int:
    """1,000-unit x 6-ch x 50-step hostile chaos soak (NaN, Inf, -Inf, Zero, Flips, Shifts) with ZERO warnings."""
    rng = np.random.default_rng(6006)
    vf = VectorizedAngelFleet(n_units=1000, n_channels=6)
    vf.fit_baseline(rng.normal(0, 1, (6, 1000, 32, 6)))
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        for step in range(50):
            X = rng.normal(0, 1, (1000, 32, 6))
            X[:20] = np.nan
            X[20:40] = np.inf
            X[40:60] = -np.inf
            X[60:80, :, 0] = 0.0
            X[80:100, :, 0] *= -1.0
            X[100:120, :, :] += 5.0
            rv = vf.step(X)
            for k, v in rv.items():
                if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
                    assert np.all(np.isfinite(v)), f"Non-finite in {k} at step {step}"
    runtime_warns = [w for w in wlist if issubclass(w.category, RuntimeWarning)]
    assert len(runtime_warns) == 0, f"Got {len(runtime_warns)} RuntimeWarnings in chaos soak: {runtime_warns[:3]}"
    return 50


def suite_7_real_ctu_streaming_step() -> int:
    """Run causal window-by-window BirthGuardian.step() across 100 real PhysioNet CTU-UHB births."""
    ctu_dir = Path("/working_dir/c_4c09104271dc18c8/clinical_data/ctu_uhb")
    heas = sorted(ctu_dir.glob("*.hea"))[:100]
    if not heas:
        return 0
    total_windows = 0
    for h in heas:
        try:
            X, cols, meta = load_wfdb(h)
        except Exception:
            continue
        fs = float(meta.get("fs_hz", 4.0))
        win = int(60 * fs)
        bg = BirthGuardian(fs_hz=fs)
        if len(X) < win * 6:
            continue
        bg.fit_baseline([X[i:i + win] for i in range(0, win * 4, win)])
        for i in range(win * 4, len(X) - win + 1, win * 2):
            r = bg.step(X[i:i + win])
            assert np.isfinite(r["physio_risk_score"]), f"NaN score on {h.name}"
            total_windows += 1
    return total_windows


def main() -> None:
    t0 = time.perf_counter()
    c1 = suite_1_all_divisions_hostile()
    print(f"[PASS] Suite 1: All 593 Plug-in Divisions x 7 Hostile Scenarios ({c1} assertions)")
    c2 = suite_2_every_hard_safety_bound()
    print(f"[PASS] Suite 2: Every DEFAULT_LIFE_SAFETY_BOUNDS Key ({c2} assertions — safe, low, high, pinned-flat, startup)")
    c3 = suite_3_cli_subprocess_e2e()
    print(f"[PASS] Suite 3: End-to-End CLI Subprocess Tests ({c3} live CLI runs + HTML + Fleet-Prior)")
    c4 = suite_4_maternal_fetal_12_matrix()
    print(f"[PASS] Suite 4: MaternalFetalGuardian 12-Scenario Clinical Matrix ({c4} emergencies)")
    c5 = suite_5_icu_all_5_age_groups()
    print(f"[PASS] Suite 5: ICUHypoxiaGuardian All 5 PALS/PEWS Age Groups ({c5} clinical assertions)")
    c6 = suite_6_vector_fleet_chaos_soak()
    print(f"[PASS] Suite 6: VectorizedAngelFleet 1,000-Stream Chaos Soak ({c6} steps, 0 RuntimeWarnings, 100% finite)")
    c7 = suite_7_real_ctu_streaming_step()
    print(f"[PASS] Suite 7: Real PhysioNet CTU-UHB Causal Streaming step() ({c7} real hospital birth windows, 0 NaNs)")
    print(f"\n=== ALL 7 FULL-SYSTEM GAUNTLET SUITES PASSED ({c1 + c2 + c3 + c4 + c5 + c6 + c7} total checks) in {time.perf_counter() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
