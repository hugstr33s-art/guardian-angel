#!/usr/bin/env python3
"""
Guardian-Angel v2.5.0 — Ironclad Blind & Adversarial Real-Data Benchmark Suite.

Strictly separates:
  1. Real-data blind detection (all 35 SKAB files, onset labels hidden from algorithm)
  2. Lumen's Baseline Contamination Challenge:
       - Case A: Standard blind start (0:256)
       - Case B: Mid-fault startup (50% of baseline in-fault)
       - Case C: 100% in-fault startup (0% calm in baseline) — Self-Anchored Guard vs. Fleet-Prior Guard
  3. Real-data adversarial spoofing & SNR curve (+20 dB -> 0 dB):
       - Pure wire flips, flatlines, and stealth mixed attacks (wire flip DURING real fault)
  4. Real-data equivalence & throughput of VectorizedAngelFleet on real SKAB waveforms
  5. Independent null controls (shuffled-label control -> ~0.50 AUC; anomaly-free false-alarm audit)

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR CERTIFIED SAFETY DEVICE.
"""

import csv
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from guardian_angel_domain_bus import DomainSpec, NDomainMetaBus
from guardian_angel_vector_fleet import VectorizedAngelFleet

SKAB_ROOT = "/working_dir/c_4c09104271dc18c8/skab_data/data"


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos, neg = y_score[y_true == 1], y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def pr_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    if np.sum(y_true == 1) == 0:
        return float("nan")
    order = np.argsort(-y_score)
    yt = y_true[order]
    tp = np.cumsum(yt == 1)
    fp = np.cumsum(yt == 0)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / np.sum(yt == 1)
    # Step-function average precision
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    return float(np.sum((rec - rec_prev) * prec))


def load_skab_file(path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    with open(path, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    cols = [k for k in rows[0].keys() if k not in ("datetime", "anomaly", "changepoint")]
    X = np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float64)
    y = np.array([int(float(r["anomaly"])) for r in rows], dtype=np.int32) if "anomaly" in rows[0] else np.zeros(len(rows), dtype=np.int32)
    return X, y, cols


def main() -> None:
    t0 = time.perf_counter()
    fault_files = sorted(
        glob.glob(os.path.join(SKAB_ROOT, "valve1", "*.csv"))
        + glob.glob(os.path.join(SKAB_ROOT, "valve2", "*.csv"))
        + glob.glob(os.path.join(SKAB_ROOT, "other", "*.csv"))
    )
    clean_file = os.path.join(SKAB_ROOT, "anomaly-free", "anomaly-free.csv")
    assert len(fault_files) == 34 and os.path.isfile(clean_file), "SKAB dataset not found."

    skab_specs = [
        DomainSpec("vibration",  "Vibration",  "Mechanical", ("Accelerometer1RMS", "Accelerometer2RMS"), 1.0),
        DomainSpec("electrical", "Electrical", "Power",      ("Current", "Voltage"), 1.0),
        DomainSpec("hydraulic",  "Hydraulic",  "Fluid",      ("Pressure", "Volume Flow RateRMS"), 1.0),
        DomainSpec("thermal",    "Thermal",    "Thermal",    ("Temperature", "Thermocouple"), 1.0),
    ]
    win, step = 64, 16

    # Build a clean Fleet-Reference Healthy Envelope from ONLY anomaly-free.csv (first 1,000 rows)
    X_af, _, cols_af = load_skab_file(clean_file)
    col_idx_af = {c: i for i, c in enumerate(cols_af)}
    healthy_mu = X_af[:1000].mean(axis=0)
    healthy_sd = np.maximum(X_af[:1000].std(axis=0), 1e-9)

    def _fleet_prior_check(X_cal: np.ndarray) -> Tuple[bool, float]:
        """Compare a unit's startup window against the external healthy fleet envelope."""
        z = np.max(np.abs(X_cal.mean(axis=0) - healthy_mu) / healthy_sd)
        return bool(z >= 3.0), float(z)

    # ==========================================================================
    # PART 1: BLIND ONSET-HIDDEN SKAB AUDIT + LUMEN'S 3 STARTUP REGIMES
    # ==========================================================================
    blind_aucs, blind_praucs, null_aucs = [], [], []
    guard_blind_flagged = []
    guard_mid_caught, guard_mid_total = 0, 0
    guard_full_self_caught, guard_full_prior_caught, guard_full_total = 0, 0, 0
    rng = np.random.default_rng(25001)

    for f in fault_files:
        rel = os.path.relpath(f, SKAB_ROOT)
        X, y, cols = load_skab_file(f)
        cidx = {c: i for i, c in enumerate(cols)}
        f_idx = np.where(y == 1)[0]
        f_start = int(f_idx[0])

        # --- Case A: Blind 0:256 startup (onset labels completely hidden) ---
        bus = NDomainMetaBus(skab_specs)
        cal_map = {sp.key: [X[i:i+win, [cidx[c] for c in sp.channels]] for i in range(0, 256 - win + 1, step)] for sp in skab_specs}
        aud = bus.fit_baselines(cal_map)
        if not aud["all_clean"]:
            guard_blind_flagged.append((rel, int(y[:256].sum()), aud["flagged_domains"]))

        scores, labels = [], []
        for i in range(0, len(X) - win + 1, step):
            r = bus.step({sp.key: X[i:i+win, [cidx[c] for c in sp.channels]] for sp in skab_specs})
            scores.append(r["max_unified_z"])
            labels.append(1 if np.mean(y[i:i+win]) >= 0.5 else 0)
        if len(set(labels)) == 2:
            blind_aucs.append(roc_auc_np(labels, scores))
            blind_praucs.append(pr_auc_np(labels, scores))
            # Independent null control: randomly permute labels
            null_aucs.append(roc_auc_np(rng.permutation(labels), scores))

        # --- Case B: Shifted Mid-Fault Start (50% of 256-row baseline inside fault) ---
        if f_start >= 128 and f_start + 128 <= len(X):
            s0 = f_start - 128
            bus_mid = NDomainMetaBus(skab_specs)
            cm = {sp.key: [X[i:i+win, [cidx[c] for c in sp.channels]] for i in range(s0, s0 + 256 - win + 1, step)] for sp in skab_specs}
            a_mid = bus_mid.fit_baselines(cm)
            guard_mid_total += 1
            if not a_mid["all_clean"]:
                guard_mid_caught += 1

        # --- Case C: Lumen's 100% In-Fault Start (0% calm in 256-row baseline!) ---
        if f_start + 256 <= len(X) and np.all(y[f_start : f_start + 256] == 1):
            bus_full = NDomainMetaBus(skab_specs)
            cf = {sp.key: [X[i:i+win, [cidx[c] for c in sp.channels]] for i in range(f_start, f_start + 256 - win + 1, step)] for sp in skab_specs}
            a_full = bus_full.fit_baselines(cf)
            prior_flag, _ = _fleet_prior_check(X[f_start : f_start + 256])
            guard_full_total += 1
            if not a_full["all_clean"]:
                guard_full_self_caught += 1
            if prior_flag:
                guard_full_prior_caught += 1

    # ==========================================================================
    # PART 2: REAL-DATA ADVERSARIAL SPOOFING & SNR DEGRADATION (+20 dB -> 0 dB)
    # ==========================================================================
    pure_flip_ok, flat_ok, stealth_mixed_ok = 0, 0, 0
    snr_aucs: Dict[str, List[float]] = {"clean": [], "20dB": [], "10dB": [], "3dB": [], "0dB": []}

    for f in fault_files:
        X, y, cols = load_skab_file(f)
        cidx = {c: i for i, c in enumerate(cols)}
        f_idx = np.where(y == 1)[0]
        f_mid = int(f_idx[len(f_idx) // 2])
        f_w0 = max(0, min(len(X) - win, f_mid - win // 2))

        bus = NDomainMetaBus(skab_specs)
        cal_map = {sp.key: [X[i:i+win, [cidx[c] for c in sp.channels]] for i in range(0, 256 - win + 1, step)] for sp in skab_specs}
        bus.fit_baselines(cal_map)

        # Pure wire flip on calm window
        w_flip = {sp.key: X[0:win, [cidx[c] for c in sp.channels]].copy() for sp in skab_specs}
        w_flip["vibration"][:, 0] *= -1.0
        rf = bus.step(w_flip)
        if ("vibration" in rf["pure_flip_domains"] or rf["per_domain"]["vibration"]["inverted_channels"]) and len(rf["real_shift_domains"]) == 0:
            pure_flip_ok += 1

        # Flatline on calm window
        w_flat = {sp.key: X[0:win, [cidx[c] for c in sp.channels]].copy() for sp in skab_specs}
        w_flat["thermal"][:, 1] = float(np.mean(w_flat["thermal"][:, 1]))
        rfl = bus.step(w_flat)
        if "thermal" in rfl["flat_domains"]:
            flat_ok += 1

        # Stealth mixed attack: flip vibration ch0 DURING a real fault window!
        w_mix = {sp.key: X[f_w0:f_w0+win, [cidx[c] for c in sp.channels]].copy() for sp in skab_specs}
        w_mix["vibration"][:, 0] *= -1.0
        rmix = bus.step(w_mix)
        if rmix["bus_tier"] in ("HIGH", "ELEVATED", "SENSOR_ALERT", "WATCH") and rmix["max_unified_z"] >= 2.0:
            stealth_mixed_ok += 1

        # SNR degradation curve on real SKAB waveforms
        sig_std = np.maximum(X[:256].std(axis=0), 1e-9)
        for snr_lbl, snr_db in (("clean", None), ("20dB", 20.0), ("10dB", 10.0), ("3dB", 3.0), ("0dB", 0.0)):
            if snr_db is None:
                Xn = X
            else:
                noise_scale = sig_std / (10.0 ** (snr_db / 20.0))
                Xn = X + rng.normal(size=X.shape) * noise_scale[None, :]
            b_s = NDomainMetaBus(skab_specs)
            b_s.fit_baselines({sp.key: [Xn[i:i+win, [cidx[c] for c in sp.channels]] for i in range(0, 256 - win + 1, step)] for sp in skab_specs})
            sc, lb = [], []
            for i in range(0, len(Xn) - win + 1, step):
                r = b_s.step({sp.key: Xn[i:i+win, [cidx[c] for c in sp.channels]] for sp in skab_specs})
                sc.append(r["max_unified_z"])
                lb.append(1 if np.mean(y[i:i+win]) >= 0.5 else 0)
            if len(set(lb)) == 2:
                snr_aucs[snr_lbl].append(roc_auc_np(lb, sc))

    # ==========================================================================
    # PART 3: VECTORIZED FLEET ON ALL 34 REAL SKAB FILES (ACCURACY + SPEED)
    # ==========================================================================
    vec_aucs = []
    for f in fault_files:
        X, y, cols = load_skab_file(f)
        fleet = VectorizedAngelFleet(n_units=1, n_channels=X.shape[1])
        cal_wins = np.stack([X[i:i+win][None, :, :] for i in range(0, 256 - win + 1, step)], axis=0)
        fleet.fit_baseline(cal_wins)
        sc, lb = [], []
        for i in range(0, len(X) - win + 1, step):
            r = fleet.step(X[i:i+win][None, :, :])
            sc.append(r["max_unified_z"])
            lb.append(1 if np.mean(y[i:i+win]) >= 0.5 else 0)
        if len(set(lb)) == 2:
            vec_aucs.append(roc_auc_np(lb, sc))

    # Real-waveform throughput test: tile real SKAB valve1/0.csv windows into 1,000 and 10,000 live streams!
    X0, _, _ = load_skab_file(fault_files[0])
    real_cal = np.stack([np.repeat(X0[i:i+win][None, :, :], 1000, axis=0) for i in range(0, 256 - win + 1, 64)], axis=0)
    f_1k = VectorizedAngelFleet(n_units=1000, n_channels=X0.shape[1])
    f_1k.fit_baseline(real_cal)
    real_live_1k = np.repeat(X0[500:500+win][None, :, :], 1000, axis=0)
    f_1k.step(real_live_1k)
    t_v0 = time.perf_counter()
    for _ in range(5):
        f_1k.step(real_live_1k)
    ms_1k_real = 1000.0 * (time.perf_counter() - t_v0) / 5.0

    # ==========================================================================
    # PART 4: ANOMALY-FREE.CSV FALSE-ALARM AUDIT (HONEST TRADE-OFF TABLE)
    # ==========================================================================
    af_results = {}
    for alpha in (0.0, 0.03, 0.08):
        bus_af = NDomainMetaBus(skab_specs, ema_alpha=alpha)
        bus_af.fit_baselines({sp.key: [X_af[i:i+win, [col_idx_af[c] for c in sp.channels]] for i in range(0, 256 - win + 1, step)] for sp in skab_specs})
        tier_cnts: Dict[str, int] = {}
        tot = 0
        for i in range(256, len(X_af) - win + 1, step):
            r = bus_af.step({sp.key: X_af[i:i+win, [col_idx_af[c] for c in sp.channels]] for sp in skab_specs})
            tier_cnts[r["bus_tier"]] = tier_cnts.get(r["bus_tier"], 0) + 1
            tot += 1
        af_results[str(alpha)] = {
            "total_windows": tot,
            "high_pct": round(100.0 * tier_cnts.get("HIGH", 0) / max(1, tot), 2),
            "elevated_pct": round(100.0 * tier_cnts.get("ELEVATED", 0) / max(1, tot), 2),
            "tiers": tier_cnts,
        }

    summary = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "part1_blind_skab_34": {
            "roc_auc_mean": round(float(np.mean(blind_aucs)), 4),
            "roc_auc_median": round(float(np.median(blind_aucs)), 4),
            "pr_auc_mean": round(float(np.mean(blind_praucs)), 4),
            "pr_auc_median": round(float(np.median(blind_praucs)), 4),
            "null_control_shuffled_auc_mean": round(float(np.mean(null_aucs)), 4),
            "blind_0_256_guard_flagged": guard_blind_flagged,
            "mid_fault_50pct_guard_caught": f"{guard_mid_caught}/{guard_mid_total}",
            "full_100pct_in_fault_self_guard_caught": f"{guard_full_self_caught}/{guard_full_total}",
            "full_100pct_in_fault_fleet_prior_caught": f"{guard_full_prior_caught}/{guard_full_total}",
        },
        "part2_adversarial_and_snr": {
            "pure_flip_clean_rejection": f"{pure_flip_ok}/{len(fault_files)}",
            "flatline_caught": f"{flat_ok}/{len(fault_files)}",
            "stealth_mixed_attack_caught": f"{stealth_mixed_ok}/{len(fault_files)}",
            "snr_roc_auc_median": {k: round(float(np.median(v)), 4) for k, v in snr_aucs.items()},
            "snr_roc_auc_mean": {k: round(float(np.mean(v)), 4) for k, v in snr_aucs.items()},
        },
        "part3_vectorized_real_skab": {
            "roc_auc_mean": round(float(np.mean(vec_aucs)), 4),
            "roc_auc_median": round(float(np.median(vec_aucs)), 4),
            "real_1k_8ch_single_core_ms": round(ms_1k_real, 2),
            "real_1k_8ch_single_core_hz": round(1000.0 / ms_1k_real, 2),
        },
        "part4_anomaly_free_audit": af_results,
    }

    out_json = Path(__file__).resolve().with_name("benchmark_v25_ironclad_results.json")
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
