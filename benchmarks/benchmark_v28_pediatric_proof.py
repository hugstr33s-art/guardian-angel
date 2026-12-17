#!/usr/bin/env python3
"""
Guardian-Angel v2.8.0 — Reproducible Real-Hospital Pediatric & Critical-Care Proof.

Runs the live `BirthGuardian` and `ICUHypoxiaGuardian` classes directly (zero training,
strictly causal, 100% pure NumPy via `guardian_angel_io.py`) across:
  1. PhysioNet CTU-UHB Intrapartum CTG Database (all local real births, 4 Hz FHR + UC)
     - Evaluates severe acidemia (pH <= 7.05), clinical acidemia (pH < 7.15), low Apgar5 (<= 7),
       top-vs-bottom quartile risk ratio, live tier sensitivity/specificity, and shuffled null.
  2. PhysioNet BIDMC PPG & Respiration ICU Database (all 53 real ICU patients, 1 Hz Numerics)
     - Evaluates SpO2 <= 92% hypoxia detection, "already hypoxic at minute 0" catch rate,
       live tier alert rates, and shuffled null.
  3. PhysioNet NIFEADB 1000 Hz 6-ch Fetal ECG (local real recordings via `load_wfdb`)
     - Verifies live zero-dependency 1000 Hz ingestion and throughput.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR FDA-CLEARED DEVICE.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from guardian_angel_io import load_any_timeseries, load_wfdb
from guardian_angel_pediatric_core import BirthGuardian, ICUHypoxiaGuardian


def roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    wins = np.sum(pos[:, None] > neg[None, :])
    ties = np.sum(pos[:, None] == neg[None, :])
    return float((wins + 0.5 * ties) / (pos.size * neg.size))


def parse_ctu_hea_labels(hea_path: Path) -> Dict[str, float]:
    txt = hea_path.read_text(encoding="utf-8", errors="ignore")
    out: Dict[str, float] = {}
    for key, pat in (
        ("pH", r"#pH\s+([0-9.]+)"),
        ("BDecf", r"#BDecf\s+(-?[0-9.]+)"),
        ("Apgar1", r"#Apgar1\s+([0-9.]+)"),
        ("Apgar5", r"#Apgar5\s+([0-9.]+)"),
    ):
        m = re.search(pat, txt)
        if m:
            out[key] = float(m.group(1))
    return out


def eval_ctu_uhb(ctu_dir: Path) -> Dict[str, object]:
    heas = sorted(ctu_dir.glob("*.hea"))
    t0 = time.perf_counter()
    scores: List[float] = []
    tiers: List[str] = []
    phs: List[float] = []
    apgar5s: List[float] = []
    total_samples = 0
    load_errors = 0
    dropped_insufficient = 0

    for hea in heas:
        try:
            X, cols, meta = load_wfdb(hea)
            total_samples += int(X.shape[0])
            labels = parse_ctu_hea_labels(hea)
            if "pH" not in labels:
                continue
            bg = BirthGuardian(fs_hz=float(meta.get("fs_hz", 4.0)))
            res = bg.score_recording(X, eval_tail_seconds=1800)
            if not res.get("valid", False):
                dropped_insufficient += 1
                continue
            scores.append(float(res["physio_risk_score"]))
            tiers.append(str(res["tier"]))
            phs.append(float(labels["pH"]))
            apgar5s.append(float(labels.get("Apgar5", np.nan)))
        except Exception:
            load_errors += 1

    elapsed = time.perf_counter() - t0
    s_arr = np.asarray(scores, dtype=np.float64)
    ph_arr = np.asarray(phs, dtype=np.float64)
    ap5_arr = np.asarray(apgar5s, dtype=np.float64)

    y_sev = (ph_arr <= 7.05).astype(np.int64)
    y_clin = (ph_arr < 7.15).astype(np.int64)
    valid_ap5 = np.isfinite(ap5_arr)
    y_ap5 = (ap5_arr[valid_ap5] <= 7.0).astype(np.int64)

    auc_sev = roc_auc_exact(y_sev, s_arr)
    auc_clin = roc_auc_exact(y_clin, s_arr)
    auc_ap5 = roc_auc_exact(y_ap5, s_arr[valid_ap5])

    rng = np.random.default_rng(42)
    null_aucs = [roc_auc_exact(rng.permutation(y_sev), s_arr) for _ in range(200)]

    # Quartile risk separation
    order = np.argsort(s_arr)
    q = len(order) // 4
    q1_idx = order[:q]
    q4_idx = order[-q:]
    q1_sev = int(np.sum(y_sev[q1_idx]))
    q4_sev = int(np.sum(y_sev[q4_idx]))
    q1_rate = q1_sev / max(1, len(q1_idx))
    q4_rate = q4_sev / max(1, len(q4_idx))
    risk_ratio = (q4_rate / q1_rate) if q1_rate > 0 else float("inf")

    # Live tier operating points (ELEVATED+ and HIGH)
    tier_arr = np.asarray(tiers)
    elev_plus = np.isin(tier_arr, ["ELEVATED", "HIGH", "CRITICAL"])
    high_only = np.isin(tier_arr, ["HIGH", "CRITICAL"])

    def op_stats(mask: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        tp = int(np.sum(mask & (y == 1)))
        fn = int(np.sum((~mask) & (y == 1)))
        fp = int(np.sum(mask & (y == 0)))
        tn = int(np.sum((~mask) & (y == 0)))
        return {
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "sensitivity": round(tp / max(1, tp + fn), 4),
            "specificity": round(tn / max(1, tn + fp), 4),
            "alert_rate": round(float(np.mean(mask)), 4),
        }

    return {
        "recordings_found": len(heas),
        "load_errors": load_errors,
        "valid_scored": len(scores),
        "dropped_probe_loss": dropped_insufficient,
        "total_raw_samples": total_samples,
        "elapsed_sec": round(elapsed, 2),
        "ms_per_birth": round(1000.0 * elapsed / max(1, len(heas)), 2),
        "severe_acidemia_n": int(np.sum(y_sev)),
        "clinical_acidemia_n": int(np.sum(y_clin)),
        "low_apgar5_n": int(np.sum(y_ap5)),
        "roc_auc_severe_pH_le_7_05": round(auc_sev, 4),
        "roc_auc_clinical_pH_lt_7_15": round(auc_clin, 4),
        "roc_auc_low_apgar5_le_7": round(auc_ap5, 4),
        "shuffled_null_mean_auc": round(float(np.mean(null_aucs)), 4),
        "bottom_quartile_severe": f"{q1_sev}/{len(q1_idx)} ({100.0 * q1_rate:.1f}%)",
        "top_quartile_severe": f"{q4_sev}/{len(q4_idx)} ({100.0 * q4_rate:.1f}%)",
        "top_vs_bottom_quartile_ratio": round(risk_ratio, 2),
        "tier_ELEVATED_or_HIGH_on_severe": op_stats(elev_plus, y_sev),
        "tier_HIGH_on_severe": op_stats(high_only, y_sev),
    }


def eval_bidmc(bidmc_dir: Path) -> Dict[str, object]:
    csvs = sorted(bidmc_dir.glob("*_Numerics.csv"))
    t0 = time.perf_counter()
    max_burdens: List[float] = []
    ever_high: List[bool] = []
    ever_elev_plus: List[bool] = []
    y_hypoxia: List[int] = []
    already_hypoxic_at_t0 = 0
    already_hypoxic_caught_immediately = 0
    load_errors = 0

    for p in csvs:
        try:
            X, cols, _ = load_any_timeseries(p)
            spo2_idx = next((i for i, c in enumerate(cols) if "spo2" in c.lower()), None)
            if spo2_idx is None:
                continue
            # Keep numeric vital columns (skip time column if present)
            keep = [i for i, c in enumerate(cols) if "time" not in c.lower()]
            X_use = X[:, keep]
            cols_use = [cols[i] for i in keep]
            use_spo2_idx = next(i for i, c in enumerate(cols_use) if "spo2" in c.lower())

            win = 30
            step = 15
            n = X_use.shape[0]
            if n < 180:
                continue

            ig = ICUHypoxiaGuardian(channel_names=cols_use, spo2_col_idx=use_spo2_idx, normoxic_floor_pct=96.0)
            cal_wins = [X_use[i : i + win] for i in range(0, 120 - win + 1, step)]
            cal_info = ig.fit_baseline(cal_wins)

            post_spo2 = X_use[120:, use_spo2_idx]
            valid_post = post_spo2[np.isfinite(post_spo2) & (post_spo2 > 50.0)]
            is_hypoxic = int(valid_post.size > 0 and float(np.min(valid_post)) <= 92.0)

            burdens = []
            patient_tiers = []
            for i in range(120, n - win + 1, step):
                r = ig.step(X_use[i : i + win])
                burdens.append(float(r["hypoxic_burden"]))
                patient_tiers.append(str(r["tier"]))

            max_b = max(burdens) if burdens else 0.0
            max_burdens.append(max_b)
            ever_high.append(any(t in ("HIGH", "CRITICAL") for t in patient_tiers))
            ever_elev_plus.append(any(t in ("ELEVATED", "HIGH", "CRITICAL") for t in patient_tiers))
            y_hypoxia.append(is_hypoxic)

            if is_hypoxic and cal_info["already_hypoxic_at_startup"]:
                already_hypoxic_at_t0 += 1
                if any(t in ("ELEVATED", "HIGH", "CRITICAL") for t in patient_tiers):
                    already_hypoxic_caught_immediately += 1
        except Exception:
            load_errors += 1

    elapsed = time.perf_counter() - t0
    y_arr = np.asarray(y_hypoxia, dtype=np.int64)
    s_arr = np.asarray(max_burdens, dtype=np.float64)
    auc = roc_auc_exact(y_arr, s_arr)

    rng = np.random.default_rng(42)
    null_aucs = [roc_auc_exact(rng.permutation(y_arr), s_arr) for _ in range(200)]

    eh = np.asarray(ever_high)
    ee = np.asarray(ever_elev_plus)

    return {
        "patients_found": len(csvs),
        "patients_scored": len(y_hypoxia),
        "load_errors": load_errors,
        "elapsed_sec": round(elapsed, 2),
        "ms_per_patient": round(1000.0 * elapsed / max(1, len(csvs)), 2),
        "hypoxic_patients_SpO2_le_92": int(np.sum(y_arr)),
        "already_hypoxic_at_minute_0": already_hypoxic_at_t0,
        "already_hypoxic_caught_by_ICUHypoxiaGuardian": already_hypoxic_caught_immediately,
        "roc_auc_hypoxia_SpO2_le_92": round(auc, 4),
        "shuffled_null_mean_auc": round(float(np.mean(null_aucs)), 4),
        "ever_ELEVATED_or_HIGH_sensitivity": round(float(np.sum(ee & (y_arr == 1)) / max(1, np.sum(y_arr == 1))), 4),
        "ever_ELEVATED_or_HIGH_specificity": round(float(np.sum((~ee) & (y_arr == 0)) / max(1, np.sum(y_arr == 0))), 4),
        "ever_HIGH_sensitivity": round(float(np.sum(eh & (y_arr == 1)) / max(1, np.sum(y_arr == 1))), 4),
        "ever_HIGH_specificity": round(float(np.sum((~eh) & (y_arr == 0)) / max(1, np.sum(y_arr == 0))), 4),
    }


def eval_nifeadb(nifeadb_dir: Path) -> Dict[str, object]:
    heas = sorted(nifeadb_dir.glob("*.hea"))
    loaded = []
    t0 = time.perf_counter()
    for h in heas:
        try:
            X, cols, meta = load_wfdb(h)
            loaded.append({"file": h.name, "shape": list(X.shape), "fs_hz": meta.get("fs_hz")})
        except Exception:
            pass
    elapsed = time.perf_counter() - t0
    return {
        "recordings_loaded": len(loaded),
        "elapsed_sec": round(elapsed, 3),
        "samples": loaded,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Guardian-Angel v2.8.0 Real-Hospital Pediatric Proof")
    ap.add_argument("--ctu-dir", default="/working_dir/c_4c09104271dc18c8/clinical_data/ctu_uhb")
    ap.add_argument("--bidmc-dir", default="/working_dir/c_4c09104271dc18c8/clinical_data/bidmc_csv")
    ap.add_argument("--nifeadb-dir", default="/working_dir/c_4c09104271dc18c8/clinical_data/nifeadb")
    ap.add_argument(
        "--out",
        default=str(Path(__file__).resolve().with_name("benchmark_v28_pediatric_proof_results.json")),
    )
    args = ap.parse_args()

    out = {
        "version": "2.9.0",
        "disclaimer": "RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR FDA-CLEARED DEVICE.",
        "ctu_uhb_real_births": eval_ctu_uhb(Path(args.ctu_dir)),
        "bidmc_real_icu": eval_bidmc(Path(args.bidmc_dir)),
        "nifeadb_1000hz_fetal_ecg": eval_nifeadb(Path(args.nifeadb_dir)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
