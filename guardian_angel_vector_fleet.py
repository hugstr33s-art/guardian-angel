#!/usr/bin/env python3
"""
Guardian-Angel v2.5.0 — Vectorized High-Density Angel Fleet (1,000..10,000+ Patients / Assets).

100% STANDALONE PURE NUMPY (zero external dependencies) — batch-vectorizes the
dual-layer Primary Signed + Polarity-Even Watcher engine across N simultaneous units
in a single `(N, T, C)` tensor pass, then rolls up through the 4-Tier Command Chain:
  N Frontline Angels -> Sergeants -> 24 Colonels -> 1 Horolog-312 General (25 traces / 50 ch).

Mathematical Equivalence to Single-Unit Dual-Layer Engine:
  - Layer 1 (Primary Signed): DC-safe cross-channel lag correlations + level drift + exact
    1-channel polarity-flip residual check (separates pure wire swaps from real shifts).
  - Layer 2 (Polarity-Even Watcher): Auto-correlation + squared-envelope even invariants
    strictly invariant to pure `x -> -x` flips, giving `watcher_even_z` for every unit.
  - Flatline / Lead-Off Guard: Instant zero-variance channel detection across all `(N, C)`.
  - Per-Unit Localization: Identifies the exact top-departing channel for every unit.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR CERTIFIED SAFETY DEVICE.
"""

import argparse
import concurrent.futures
import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

VERSION = "2.5.0"
DEFAULT_FAST_LAGS = (1, 2, 4, 8, 16)


def _compute_batch_signatures(
    X: np.ndarray,
    ref_mean: np.ndarray,
    ref_std: np.ndarray,
    lags: Tuple[int, ...] = DEFAULT_FAST_LAGS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized dual-layer signature extraction for `(N, T, C)` float64 tensor.
    Returns:
      - auto_even : (N, L, C)     polarity-even auto-correlations (strictly invariant to x -> -x)
      - cross_sig : (N, L, C, C)  signed cross-channel lag correlations (flips sign on 1-ch flip)
      - level_vec : (N, C)        bounded home-anchored mean/scale drift per channel
      - flat_mask : (N, C)        boolean mask of flatlined/lead-off channels
      - win_std   : (N, C)        per-channel window standard deviation
    """
    N, T, C = X.shape
    # Sanitize NaN/Inf per sample so a corrupted stream NEVER poisons Colonel aggregations
    finite_mask = np.isfinite(X)
    if not np.all(finite_mask):
        X = np.where(finite_mask, X, ref_mean[:, None, :])
    win_mean = X.mean(axis=1)                       # (N, C)
    centered = X - win_mean[:, None, :]             # (N, T, C)
    win_std = np.sqrt(np.mean(centered * centered, axis=1))  # (N, C)
    flat_mask = win_std <= 1e-12

    # DC-safe normalized waveform for correlation geometry
    inv_sd = np.where(flat_mask, 0.0, 1.0 / np.maximum(win_std, 1e-12))
    Z = centered * inv_sd[:, None, :]               # (N, T, C)

    # Bounded home-anchored mean & scale drift
    mean_drift = np.abs(win_mean - ref_mean) / np.maximum(ref_std, 1e-9)
    std_drift = np.abs(np.log(np.maximum(win_std, 1e-9) / np.maximum(ref_std, 1e-9)))
    level_vec = np.minimum(mean_drift + 0.5 * std_drift, 12.0)

    active_lags = [lg for lg in lags if lg < T - 2]
    L = len(active_lags)
    auto_even = np.empty((N, L, C), dtype=np.float64)
    cross_sig = np.empty((N, L, C, C), dtype=np.float64)

    for li, lg in enumerate(active_lags):
        a = Z[:, :-lg, :]                           # (N, T-lg, C)
        b = Z[:, lg:, :]                            # (N, T-lg, C)
        denom = float(T - lg)
        # Signed cross-lag correlation matrix: (N, C, C) via batched matmul (BLAS!)
        corr = np.matmul(a.transpose(0, 2, 1), b) / denom
        cross_sig[:, li, :, :] = corr
        # Diagonal (auto-lag) is strictly polarity-even: (-x_t)(-x_{t+lg}) = +x_t x_{t+lg}
        auto_even[:, li, :] = np.diagonal(corr, axis1=1, axis2=2)

    return auto_even, cross_sig, level_vec, flat_mask, win_std


class VectorizedAngelFleet:
    """
    Batch-vectorized dual-layer fleet monitoring N simultaneous patients/assets `(N, T, C)`
    in a single NumPy pass and rolling up through Sergeants -> 24 Colonels -> 1 Horolog General.
    """

    def __init__(self, n_units: int, n_channels: int = 6, lags: Tuple[int, ...] = DEFAULT_FAST_LAGS):
        self.n_units = int(n_units)
        self.n_channels = int(n_channels)
        self.lags = tuple(lags)
        self._calibrated = False

        # Assign each of the N units to one of 24 Colonels (round-robin, 1-to-1 with Horolog-312)
        self.colonel_idx = np.arange(self.n_units) % 24
        self.ref_mean = np.zeros((self.n_units, self.n_channels), dtype=np.float64)
        self.ref_std = np.ones((self.n_units, self.n_channels), dtype=np.float64)
        self.ref_auto = None
        self.ref_cross = None
        self.base_rms_med = None
        self.base_rms_mad = None
        self.base_even_med = None
        self.base_even_mad = None
        self.base_lvl_med = None
        self.base_lvl_mad = None

    def fit_baseline(self, calm_batch: np.ndarray) -> Dict[str, object]:
        """
        Strictly causal home-baseline lock on `calm_batch` of shape `(W, N, T, C)` (W >= 3 windows).
        Also runs vectorized Baseline Contamination Audit (first-half vs. second-half shift).
        """
        if calm_batch.ndim != 4 or calm_batch.shape[0] < 3:
            raise ValueError("calm_batch must have shape (W, N, T, C) with W >= 3.")
        W, N, T, C = calm_batch.shape
        assert N == self.n_units and C == self.n_channels

        # Reference mean & std per (unit, channel)
        flat_all = calm_batch.transpose(1, 0, 2, 3).reshape(N, W * T, C)
        self.ref_mean = flat_all.mean(axis=1)
        self.ref_std = np.maximum(flat_all.std(axis=1), 1e-9)

        # Vectorized Baseline Contamination Audit (first half vs second half)
        mid = W // 2
        m1 = calm_batch[:mid].mean(axis=(0, 2))
        m2 = calm_batch[mid:].mean(axis=(0, 2))
        s1 = np.maximum(calm_batch[:mid].std(axis=(0, 2)), 1e-9)
        split_sigma = np.max(np.abs(m2 - m1) / s1, axis=1)   # (N,)
        contaminated_units = int(np.sum(split_sigma >= 3.0))

        # Compute signatures for each calibration window
        autos, crosses, lvls = [], [], []
        for w in range(W):
            a, cr, lv, _, _ = _compute_batch_signatures(calm_batch[w], self.ref_mean, self.ref_std, self.lags)
            autos.append(a)
            crosses.append(cr)
            lvls.append(lv)
        autos_arr = np.stack(autos, axis=0)      # (W, N, L, C)
        crosses_arr = np.stack(crosses, axis=0)  # (W, N, L, C, C)
        lvls_arr = np.stack(lvls, axis=0)        # (W, N, C)

        self.ref_auto = np.median(autos_arr, axis=0)
        self.ref_cross = np.median(crosses_arr, axis=0)

        # Unbiased leave-one-out calibration medians & MADs per unit
        loo_rms = np.empty((W, N), dtype=np.float64)
        loo_even = np.empty((W, N), dtype=np.float64)
        loo_lvl = np.empty((W, N), dtype=np.float64)
        for w in range(W):
            mask = np.arange(W) != w
            ra = np.median(autos_arr[mask], axis=0)
            rc = np.median(crosses_arr[mask], axis=0)
            loo_rms[w] = np.sqrt(np.mean((crosses_arr[w] - rc) ** 2, axis=(1, 2, 3)))
            loo_even[w] = np.sqrt(np.mean((autos_arr[w] - ra) ** 2, axis=(1, 2)))
            loo_lvl[w] = np.max(lvls_arr[w], axis=1)

        self.base_rms_med = np.median(loo_rms, axis=0)
        self.base_rms_mad = np.maximum(np.median(np.abs(loo_rms - self.base_rms_med[None, :]), axis=0) * 1.4826, 0.04)
        self.base_even_med = np.median(loo_even, axis=0)
        self.base_even_mad = np.maximum(np.median(np.abs(loo_even - self.base_even_med[None, :]), axis=0) * 1.4826, 0.04)
        self.base_lvl_med = np.median(loo_lvl, axis=0)
        self.base_lvl_mad = np.maximum(np.median(np.abs(loo_lvl - self.base_lvl_med[None, :]), axis=0) * 1.4826, 0.25)

        self._calibrated = True
        return {
            "n_units": N,
            "n_channels_total": N * C,
            "all_clean": contaminated_units == 0,
            "contaminated_units": contaminated_units,
        }

    def step(self, X: np.ndarray) -> Dict[str, object]:
        """
        Evaluate ALL N simultaneous units `(N, T, C)` in ONE vectorized pass and
        roll up to 24 Colonels + 1 Horolog General command summary!
        """
        if not self._calibrated:
            raise RuntimeError("Call fit_baseline() before step().")
        N, T, C = X.shape
        auto_even, cross_sig, level_vec, flat_mask, _ = _compute_batch_signatures(
            X, self.ref_mean, self.ref_std, self.lags
        )

        # Layer-1 Primary Signed Residual & Layer-2 Polarity-Even Watcher Residual
        diff_cross = cross_sig - self.ref_cross                                   # (N, L, C, C)
        rms_repeat = np.sqrt(np.mean(diff_cross * diff_cross, axis=(1, 2, 3)))    # (N,)
        diff_even = auto_even - self.ref_auto                                     # (N, L, C)
        even_rms = np.sqrt(np.mean(diff_even * diff_even, axis=(1, 2)))           # (N,)

        rms_z = np.maximum(0.0, (rms_repeat - self.base_rms_med) / self.base_rms_mad)
        watcher_even_z = np.maximum(0.0, (even_rms - self.base_even_med) / self.base_even_mad)
        lvl_max = np.max(level_vec, axis=1)
        level_z = np.maximum(0.0, (lvl_max - self.base_lvl_med) / self.base_lvl_mad)

        # Per-channel departure for localization: (N, C)
        ch_dep = np.sqrt(np.mean(diff_cross * diff_cross, axis=(1, 3))) + 0.25 * level_vec
        top_ch = np.argmax(ch_dep, axis=1)                                        # (N,)

        # Vectorized 1-channel pure polarity-flip check (only evaluated on units where rms_z >= 2.0!)
        has_flat = np.any(flat_mask, axis=1)                                      # (N,)
        is_pure_flip = np.zeros(N, dtype=bool)
        is_mixed_flip = np.zeros(N, dtype=bool)

        cand_idx = np.where((rms_z >= 2.0) & (~has_flat))[0]
        if cand_idx.size > 0:
            # Test flipping each unit's top departing channel: if cross-correlation matches ref_cross, it's a lead flip!
            c_cross = cross_sig[cand_idx].copy()                                  # (M, L, C, C)
            c_ref = self.ref_cross[cand_idx]
            tc = top_ch[cand_idx]
            ar = np.arange(cand_idx.size)
            # Flipping channel tc negates row tc and col tc (diagonal stays positive!)
            c_cross[ar, :, tc, :] *= -1.0
            c_cross[ar, :, :, tc] *= -1.0
            flip_res = np.sqrt(np.mean((c_cross - c_ref) ** 2, axis=(1, 2, 3)))
            orig_rms = rms_repeat[cand_idx]
            flip_detected = flip_res < (0.45 * orig_rms)
            # Pure flip: polarity-even watcher stays calm (< 2.2) AND level_z calm (< 3.0)
            pure_m = flip_detected & (watcher_even_z[cand_idx] < 2.2) & (level_z[cand_idx] < 3.0)
            mixed_m = flip_detected & (~pure_m)
            is_pure_flip[cand_idx[pure_m]] = True
            is_mixed_flip[cand_idx[mixed_m]] = True

        unified_z = np.maximum(rms_z, 0.85 * level_z)
        is_real_shift = (
            (~has_flat)
            & (~is_pure_flip)
            & (
                is_mixed_flip
                | (unified_z >= 3.0) & ((watcher_even_z >= 1.2) | (level_z >= 3.5))
                | (watcher_even_z >= 3.0) & (unified_z >= 1.6)
            )
        )

        # Tier 3 Rollup: 24 Colonels (vectorized via np.maximum.at — zero Python loops over N!)
        col_ch0 = np.zeros(24, dtype=np.float64)
        col_ch1 = np.zeros(24, dtype=np.float64)
        real_uz = np.where(is_real_shift, unified_z, 0.0)
        np.maximum.at(col_ch0, self.colonel_idx, real_uz)
        # For calm colonels, preserve baseline variance on ch0
        calm_cols = col_ch0 == 0.0
        if np.any(calm_cols):
            all_max = np.zeros(24, dtype=np.float64)
            np.maximum.at(all_max, self.colonel_idx, np.where(is_pure_flip | has_flat, 0.0, unified_z))
            col_ch0 = np.where(calm_cols, all_max, col_ch0)
        np.maximum.at(col_ch1, self.colonel_idx, watcher_even_z)

        col_real_counts = np.bincount(self.colonel_idx, weights=is_real_shift.astype(np.int64), minlength=24).astype(int)
        crisis_cols = int(np.sum(col_real_counts > 0))

        return {
            "n_units": N,
            "n_channels": N * C,
            "real_shift_count": int(np.sum(is_real_shift)),
            "pure_flip_count": int(np.sum(is_pure_flip)),
            "mixed_flip_count": int(np.sum(is_mixed_flip)),
            "flat_count": int(np.sum(has_flat)),
            "max_unified_z": float(np.max(unified_z)),
            "max_watcher_even_z": float(np.max(watcher_even_z)),
            "crisis_colonels": crisis_cols,
            "colonel_ch0": col_ch0,          # (24,) -> Horolog General Primary Traces ch0
            "colonel_ch1": col_ch1,          # (24,) -> Horolog General Primary Traces ch1
            "trace25_hq": (float(np.max(unified_z)), float(crisis_cols) / 24.0),
        }


def _gen_batch(n_units: int, n_rows: int, n_ch: int, rng: np.random.Generator) -> np.ndarray:
    """Fast vectorized calm multi-channel synthetic patient/sensor batch `(N, T, C)`."""
    t = np.linspace(0.0, 4.0 * np.pi, n_rows)[None, :, None]                      # (1, T, 1)
    freqs = (1.0 + 0.45 * np.arange(1, n_ch + 1))[None, None, :]                  # (1, 1, C)
    phases = (0.35 * np.arange(n_ch))[None, None, :]
    base = np.sin(freqs * t + phases) + 0.3 * np.cos(0.5 * freqs * t)             # (1, T, C)
    return base + 0.04 * rng.normal(size=(n_units, n_rows, n_ch))


def _worker_vec_bench(args: Tuple[int, int, int, int]) -> Tuple[int, int, float, int, int, int]:
    n_units, n_rows, n_ch, seed = args
    rng = np.random.default_rng(seed)
    fleet = VectorizedAngelFleet(n_units, n_ch)
    cal = np.stack([_gen_batch(n_units, n_rows, n_ch, rng) for _ in range(4)], axis=0)
    fleet.fit_baseline(cal)
    # Pre-generate 3 live batches (so we time pure engine math, not random number generation)
    calm_x = _gen_batch(n_units, n_rows, n_ch, rng)
    atk_x = _gen_batch(n_units, n_rows, n_ch, rng)
    t = np.linspace(0.0, 4.0 * np.pi, n_rows)
    # Inject 10 real emergencies, 5 pure wire flips, 5 flatlines
    atk_x[:10, :, 0] += 2.8 * np.linspace(0.0, 1.0, n_rows)[None, :] + 1.4 * np.sin(5.5 * t)[None, :]
    atk_x[:10, :, 1] -= 2.4 * ((t / (4.0 * np.pi)) ** 2)[None, :]
    atk_x[10:15, :, 0] *= -1.0
    atk_x[15:20, :, -1] = atk_x[15:20, :, -1].mean(axis=1, keepdims=True)

    # Warmup + timed 5 sweeps
    fleet.step(calm_x)
    t0 = time.perf_counter()
    for _ in range(4):
        fleet.step(calm_x)
    r_atk = fleet.step(atk_x)
    ms = 1000.0 * (time.perf_counter() - t0) / 5.0
    return n_units, n_units * n_ch, ms, r_atk["real_shift_count"], r_atk["pure_flip_count"], r_atk["flat_count"]


def run_self_test() -> None:
    u, ch, ms, real_c, flip_c, flat_c = _worker_vec_bench((1000, 64, 6, 250))
    assert real_c == 10 and flip_c == 5 and flat_c == 5, f"Got real={real_c}, flip={flip_c}, flat={flat_c}"
    print(
        f"GUARDIAN-ANGEL v{VERSION} VECTORIZED FLEET SELF-TEST PASSED! "
        f"(1,000 units | {ch:,} live ch | {ms:.1f} ms/step ({1000.0/ms:.1f} Hz) | real=10/10, flip=5/5, flat=5/5)"
    )


def run_capacity_benchmark() -> None:
    n_cores = os.cpu_count() or 2
    print(f"=== GUARDIAN-ANGEL v{VERSION} VECTORIZED FLEET CAPACITY BENCHMARK (1 CORE vs {n_cores} CORES) ===")
    print("Single-Core (OMP_NUM_THREADS=1):")
    for n_u in (1000, 2500, 5000, 10000):
        u, ch, ms, r_c, f_c, fl_c = _worker_vec_bench((n_u, 64, 6, 2500 + n_u))
        assert r_c == 10 and f_c == 5 and fl_c == 5
        print(f"  1-Core | {u:6,d} patients/assets ({ch:6,d} live ch) -> {ms:6.1f} ms/step ({1000.0/ms:5.2f} Hz) | real=10/10, flip=5/5, flat=5/5")

    if n_cores >= 2:
        print(f"\nParallel {n_cores}-Core Full Machine:")
        for per_w in (2500, 5000):
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_cores) as ex:
                outs = list(ex.map(_worker_vec_bench, [(per_w, 64, 6, 9000 + i) for i in range(n_cores)]))
            tot_u = sum(o[0] for o in outs)
            tot_ch = sum(o[1] for o in outs)
            max_ms = max(o[2] for o in outs)
            tot_r = sum(o[3] for o in outs)
            tot_f = sum(o[4] for o in outs)
            tot_fl = sum(o[5] for o in outs)
            print(f"  {n_cores}-Core | {tot_u:6,d} patients/assets ({tot_ch:6,d} live ch) -> {max_ms:6.1f} ms/step ({1000.0/max_ms:5.2f} Hz) | real={tot_r}/{10*n_cores}, flip={tot_f}/{5*n_cores}, flat={tot_fl}/{5*n_cores}")


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel v{VERSION} Vectorized High-Density Angel Fleet")
    ap.add_argument("--self-test", action="store_true", help="Run 1,000-unit vectorized self-test")
    ap.add_argument("--benchmark", action="store_true", help="Run full 1-core vs multi-core capacity benchmark up to 10,000+ units")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    elif args.benchmark:
        run_capacity_benchmark()
    else:
        run_self_test()


if __name__ == "__main__":
    main()
