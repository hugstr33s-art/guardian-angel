#!/usr/bin/env python3
"""
Guardian-Angel v3.2.0 — Batch-Vectorized 25-Horolog Planetary High Command (7,800 Connections).

Batch-vectorizes the ENTIRE 600-Division Grand Legion (and scales to 2,400..10,000+ deployed Angels /
60,000+ simultaneous live channels) in ONE pure-NumPy BLAS pass:
  - Enforces Universal Hard Life-Safety Bounds (`DEFAULT_LIFE_SAFETY_BOUNDS`) vectorized across `(N, T, C)`
    BEFORE flatline / polarity-flip checks (so pinned-flat 0 bpm or 250 ppm CO NEVER masks as a dead wire!).
  - Runs Dual-Layer Primary Signed + Polarity-Even Watcher + 1-ch Pure Wire-Flip Isolation across all N units.
  - Rolls up zero-loop into 24 Dedicated Theater Horolog Generals (24 Colonels each = 576 Colonels)
    mapped EXACTLY 1-to-1 onto HOROLOG-SUPREME's 24 Primary Traces + Trace 25 Global Strategic Consensus
    = 25 Horolog Generals x 312 connections = 7,800 connections!

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR CERTIFIED SAFETY DEVICE.
"""

from __future__ import annotations

import argparse
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from guardian_angel_domain_bus import (
    DEFAULT_LIFE_SAFETY_BOUNDS,
    DomainSpec,
    _normalize_channel_key,
)
from guardian_angel_vector_fleet import (
    DEFAULT_FAST_LAGS,
    _compute_batch_signatures,
    _gen_batch,
)

VERSION = "3.2.0"


def _has_4_consecutive_true(mask: np.ndarray) -> np.ndarray:
    """Vectorized check along axis=1 (T) for >= 4 consecutive True values. mask: (N, T, C) -> (N, C)."""
    if mask.shape[1] < 4:
        return np.zeros((mask.shape[0], mask.shape[2]), dtype=bool)
    run4 = mask[:, :-3, :] & mask[:, 1:-2, :] & mask[:, 2:-1, :] & mask[:, 3:, :]
    return np.any(run4, axis=1)


class VectorizedMultiHorologCommand:
    """
    Batch-Vectorized 25-Horolog High Command (24 Theater Horolog Generals + 1 Supreme Joint General = 7,800 connections).
    Supports heterogeneous channel counts via masked padding to `C_max` (default 6) in a single `(N, T, C_max)` tensor!
    """

    def __init__(
        self,
        specs: Sequence[DomainSpec],
        theater_names: Sequence[str],
        unit_theater_idx: Sequence[int],
        enforce_hard_bounds: bool = False,
        lags: Tuple[int, ...] = DEFAULT_FAST_LAGS,
    ):
        self.specs = list(specs)
        self.n_units = len(self.specs)
        self.theater_names = list(theater_names)
        self.n_theaters = len(self.theater_names)
        self.n_horologs = self.n_theaters + 1  # 24 Theater Generals + 1 Supreme Joint General = 25!
        self.total_connections = self.n_horologs * 312
        self.enforce_hard_bounds = bool(enforce_hard_bounds)
        self.lags = tuple(lags)

        self.c_max = max(len(s.channels) for s in self.specs)
        self.n_channels_actual = sum(len(s.channels) for s in self.specs)
        self.unit_theater = np.asarray(unit_theater_idx, dtype=np.int64)
        assert self.unit_theater.shape == (self.n_units,)

        # Assign each unit to one of 24 Colonels WITHIN its own Theater (24 x 24 = 576 Theater Colonels!)
        self.unit_colonel = np.zeros(self.n_units, dtype=np.int64)
        per_t_cnt = np.zeros(self.n_theaters, dtype=np.int64)
        for i in range(self.n_units):
            ti = int(self.unit_theater[i])
            self.unit_colonel[i] = per_t_cnt[ti] % 24
            per_t_cnt[ti] += 1
        self.flat_col_idx = self.unit_theater * 24 + self.unit_colonel  # 0 .. (n_theaters*24 - 1)

        # Precompute vectorized hard life-safety bounds arrays (N, C_max)
        self.has_lo = np.zeros((self.n_units, self.c_max), dtype=bool)
        self.has_hi = np.zeros((self.n_units, self.c_max), dtype=bool)
        self.lo_val = np.full((self.n_units, self.c_max), -np.inf, dtype=np.float64)
        self.hi_val = np.full((self.n_units, self.c_max), np.inf, dtype=np.float64)
        for i, s in enumerate(self.specs):
            for ci, ch in enumerate(s.channels):
                ck = _normalize_channel_key(ch)
                if ck in DEFAULT_LIFE_SAFETY_BOUNDS:
                    lo, hi = DEFAULT_LIFE_SAFETY_BOUNDS[ck]
                    if lo is not None:
                        self.has_lo[i, ci] = True
                        self.lo_val[i, ci] = float(lo)
                    if hi is not None:
                        self.has_hi[i, ci] = True
                        self.hi_val[i, ci] = float(hi)

        self._calibrated = False
        self.ref_mean = np.zeros((self.n_units, self.c_max), dtype=np.float64)
        self.ref_std = np.ones((self.n_units, self.c_max), dtype=np.float64)
        self.ref_auto = None
        self.ref_cross = None
        self.base_rms_med = None
        self.base_rms_mad = None
        self.base_even_med = None
        self.base_even_mad = None
        self.base_lvl_med = None
        self.base_lvl_mad = None

    @classmethod
    def from_army_registry(
        cls,
        scale_multiplier: int = 1,
        enforce_hard_bounds: bool = False,
    ) -> "VectorizedMultiHorologCommand":
        """Build a 25-Horolog vectorized command directly from all 600 Army divisions (or N*600 scaled fleet)."""
        from guardian_angel_army import ARMY_ALL_DIVISIONS, THEATER_ASSIGNMENT_RULES, classify_theater

        theater_names = [t for t, _ in THEATER_ASSIGNMENT_RULES]
        t_to_idx = {t: i for i, t in enumerate(theater_names)}
        base_specs = list(ARMY_ALL_DIVISIONS.values())

        specs: List[DomainSpec] = []
        t_idx: List[int] = []
        mult = max(1, int(scale_multiplier))
        for m in range(mult):
            for s in base_specs:
                ti = t_to_idx[classify_theater(s.key)]
                if mult == 1:
                    specs.append(s)
                else:
                    specs.append(
                        DomainSpec(
                            key=f"B{m+1:02d}_{s.key}",
                            title=f"Brigade {m+1:02d} — {s.title}",
                            field_name=s.field_name,
                            channels=s.channels,
                            min_fs_hz=s.min_fs_hz,
                            default_window=s.default_window,
                            ema_alpha=s.ema_alpha,
                        )
                    )
                t_idx.append(ti)
        return cls(specs, theater_names, t_idx, enforce_hard_bounds=enforce_hard_bounds)

    def fit_baseline(self, calm_batch: np.ndarray) -> Dict[str, object]:
        """Strictly causal vectorized home-baseline lock on `(W, N, T, C_max)` (W >= 3)."""
        if calm_batch.ndim != 4 or calm_batch.shape[0] < 3:
            raise ValueError("calm_batch must have shape (W, N, T, C_max) with W >= 3.")
        W, N, T, C = calm_batch.shape
        assert N == self.n_units and C == self.c_max

        flat_all = calm_batch.transpose(1, 0, 2, 3).reshape(N, W * T, C)
        self.ref_mean = flat_all.mean(axis=1)
        self.ref_std = np.maximum(flat_all.std(axis=1), 1e-9)

        mid = W // 2
        m1 = calm_batch[:mid].mean(axis=(0, 2))
        m2 = calm_batch[mid:].mean(axis=(0, 2))
        s1 = np.maximum(calm_batch[:mid].std(axis=(0, 2)), 1e-9)
        split_sigma = np.max(np.abs(m2 - m1) / s1, axis=1)
        contaminated_units = int(np.sum(split_sigma >= 3.0))

        autos, crosses, lvls = [], [], []
        for w in range(W):
            a, cr, lv, _, _ = _compute_batch_signatures(calm_batch[w], self.ref_mean, self.ref_std, self.lags)
            autos.append(a)
            crosses.append(cr)
            lvls.append(lv)
        autos_arr = np.stack(autos, axis=0)
        crosses_arr = np.stack(crosses, axis=0)
        lvls_arr = np.stack(lvls, axis=0)

        self.ref_auto = np.median(autos_arr, axis=0)
        self.ref_cross = np.median(crosses_arr, axis=0)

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
            "n_channels_actual": self.n_channels_actual,
            "n_horologs": self.n_horologs,
            "total_connections": self.total_connections,
            "all_clean": contaminated_units == 0,
            "contaminated_units": contaminated_units,
        }

    def step(self, X: np.ndarray, label: str = "") -> Dict[str, object]:
        """Single vectorized BLAS pass across all N units -> 576 Colonels -> 24 Theater Horologs -> 1 Supreme Horolog."""
        if not self._calibrated:
            raise RuntimeError("Call fit_baseline() before step().")
        N, T, C = X.shape

        # 1. Vectorized Universal Hard Life-Safety Bounds BEFORE flatline / wire-flip checks!
        is_hard_breach = np.zeros(N, dtype=bool)
        if self.enforce_hard_bounds:
            finite = np.isfinite(X)
            lo_hit = finite & self.has_lo[:, None, :] & (X <= self.lo_val[:, None, :])
            hi_hit = finite & self.has_hi[:, None, :] & (X >= self.hi_val[:, None, :])
            breach = lo_hit | hi_hit
            frac_hit = np.mean(breach, axis=1) >= 0.25
            run4_hit = _has_4_consecutive_true(breach)
            is_hard_breach = np.any(frac_hit | run4_hit, axis=1)

        # 2. Vectorized Dual-Layer Signatures (Primary Signed + Polarity-Even Watcher)
        auto_even, cross_sig, level_vec, flat_mask, _ = _compute_batch_signatures(
            X, self.ref_mean, self.ref_std, self.lags
        )
        diff_cross = cross_sig - self.ref_cross
        rms_repeat = np.sqrt(np.mean(diff_cross * diff_cross, axis=(1, 2, 3)))
        diff_even = auto_even - self.ref_auto
        even_rms = np.sqrt(np.mean(diff_even * diff_even, axis=(1, 2)))

        rms_z = np.maximum(0.0, (rms_repeat - self.base_rms_med) / self.base_rms_mad)
        watcher_even_z = np.maximum(0.0, (even_rms - self.base_even_med) / self.base_even_mad)
        lvl_max = np.max(level_vec, axis=1)
        level_z = np.maximum(0.0, (lvl_max - self.base_lvl_med) / self.base_lvl_mad)

        ch_dep = np.sqrt(np.mean(diff_cross * diff_cross, axis=(1, 3))) + 0.25 * level_vec
        top_ch = np.argmax(ch_dep, axis=1)

        has_flat = np.any(flat_mask, axis=1) & (~is_hard_breach)
        is_pure_flip = np.zeros(N, dtype=bool)
        is_mixed_flip = np.zeros(N, dtype=bool)

        cand_idx = np.where((rms_z >= 2.0) & (~has_flat) & (~is_hard_breach))[0]
        if cand_idx.size > 0:
            c_cross = cross_sig[cand_idx].copy()
            c_ref = self.ref_cross[cand_idx]
            tc = top_ch[cand_idx]
            ar = np.arange(cand_idx.size)
            c_cross[ar, :, tc, :] *= -1.0
            c_cross[ar, :, :, tc] *= -1.0
            flip_res = np.sqrt(np.mean((c_cross - c_ref) ** 2, axis=(1, 2, 3)))
            flip_detected = flip_res < (0.45 * rms_repeat[cand_idx])
            pure_m = flip_detected & (watcher_even_z[cand_idx] < 2.2) & (level_z[cand_idx] < 3.0)
            mixed_m = flip_detected & (~pure_m)
            is_pure_flip[cand_idx[pure_m]] = True
            is_mixed_flip[cand_idx[mixed_m]] = True

        unified_z = np.where(is_hard_breach, np.maximum(np.maximum(rms_z, 0.85 * level_z), 12.0), np.maximum(rms_z, 0.85 * level_z))
        is_real_shift = (
            is_hard_breach
            | (
                (~has_flat)
                & (~is_pure_flip)
                & (
                    is_mixed_flip
                    | ((unified_z >= 3.0) & ((watcher_even_z >= 1.2) | (level_z >= 3.5)))
                    | ((watcher_even_z >= 3.0) & (unified_z >= 1.6))
                )
            )
        )

        # 3. Zero-loop Rollup: 24 Theater Horolog Generals x 24 Colonels = 576 Colonels!
        n_total_cols = self.n_theaters * 24
        col_ch0 = np.zeros(n_total_cols, dtype=np.float64)
        col_ch1 = np.zeros(n_total_cols, dtype=np.float64)
        real_uz = np.where(is_real_shift, unified_z, 0.0)
        np.maximum.at(col_ch0, self.flat_col_idx, real_uz)
        calm_cols = col_ch0 == 0.0
        if np.any(calm_cols):
            all_max = np.zeros(n_total_cols, dtype=np.float64)
            np.maximum.at(all_max, self.flat_col_idx, np.where(is_pure_flip | has_flat, 0.0, unified_z))
            col_ch0 = np.where(calm_cols, all_max, col_ch0)
        np.maximum.at(col_ch1, self.flat_col_idx, watcher_even_z)

        col_ch0_2d = col_ch0.reshape(self.n_theaters, 24)
        col_ch1_2d = col_ch1.reshape(self.n_theaters, 24)
        col_real_2d = np.bincount(self.flat_col_idx, weights=is_real_shift.astype(np.int64), minlength=n_total_cols).reshape(self.n_theaters, 24)
        theater_crisis_cols = np.sum(col_real_2d > 0, axis=1)
        theater_real_cnt = np.sum(col_real_2d, axis=1)
        theater_max_z = np.max(col_ch0_2d, axis=1)

        crisis_theaters = [self.theater_names[i] for i in range(self.n_theaters) if theater_real_cnt[i] > 0]
        total_real = int(np.sum(is_real_shift))
        total_hard = int(np.sum(is_hard_breach))
        total_flips = int(np.sum(is_pure_flip))
        total_flats = int(np.sum(has_flat))
        global_max_z = float(np.max(unified_z))

        if total_hard > 0:
            supreme_tier = "CRITICAL"
            supreme_verdict = f"CRITICAL_HARD_LIMIT_BREACH ({total_hard} units across {len(crisis_theaters)}/{self.n_theaters} Theaters)"
        elif len(crisis_theaters) >= 2:
            supreme_tier = "HIGH"
            supreme_verdict = f"CROSS_THEATER_PLANETARY_CASCADE ({len(crisis_theaters)}/{self.n_theaters} Horolog Theaters in crisis)"
        elif len(crisis_theaters) == 1:
            supreme_tier = "HIGH" if global_max_z >= 4.0 else "ELEVATED"
            supreme_verdict = f"SINGLE_THEATER_CRISIS ({crisis_theaters[0]})"
        elif total_flips > 0 or total_flats > 0:
            supreme_tier = "SENSOR_ALERT"
            supreme_verdict = f"THEATER_SENSOR_ALERT (flips={total_flips}, flats={total_flats})"
        else:
            supreme_tier = "CALM"
            supreme_verdict = f"ALL_{self.n_horologs}_HOROLOGS_CALM"

        return {
            "label": label,
            "n_units": N,
            "n_channels_actual": self.n_channels_actual,
            "n_horologs": self.n_horologs,
            "total_connections": self.total_connections,
            "supreme_tier": supreme_tier,
            "supreme_verdict": supreme_verdict,
            "crisis_theaters": crisis_theaters,
            "hard_breach_count": total_hard,
            "real_shift_count": total_real,
            "pure_flip_count": total_flips,
            "flat_count": total_flats,
            "max_unified_z": round(global_max_z, 3),
            "theater_col_ch0": col_ch0_2d,          # (24, 24)
            "theater_col_ch1": col_ch1_2d,          # (24, 24)
            "theater_max_z": theater_max_z,         # (24,)
            "theater_crisis_cols": theater_crisis_cols,  # (24,)
        }

    def pack_all_25_horologs(
        self,
        calm_snaps: Sequence[Dict[str, object]],
        live_snaps: Sequence[Dict[str, object]],
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Emit full (n_win, 25, 128, 2) Horolog-312 tensor packs for ALL 24 Theater Generals + 1 Supreme General!"""
        live_seq = list(live_snaps)
        while len(live_seq) < 4:
            live_seq.append(live_seq[-1])

        def _pack_theater(seq: Sequence[Dict[str, object]], ti: int) -> np.ndarray:
            arr = np.zeros((len(seq), 25, 128, 2), dtype=np.float64)
            for wi, s in enumerate(seq):
                arr[wi, :24, :, 0] = s["theater_col_ch0"][ti, :, None]
                arr[wi, :24, :, 1] = s["theater_col_ch1"][ti, :, None]
                arr[wi, 24, :, 0] = float(s["theater_max_z"][ti])
                arr[wi, 24, :, 1] = float(s["theater_crisis_cols"][ti]) / 24.0
            return arr

        def _pack_supreme(seq: Sequence[Dict[str, object]]) -> np.ndarray:
            arr = np.zeros((len(seq), 25, 128, 2), dtype=np.float64)
            for wi, s in enumerate(seq):
                # EXACT 1-to-1: 24 Theater Horolog Generals -> 24 Primary Traces of HOROLOG-SUPREME!
                n_t = min(24, self.n_theaters)
                arr[wi, :n_t, :, 0] = s["theater_max_z"][:n_t, None]
                arr[wi, :n_t, :, 1] = (s["theater_crisis_cols"][:n_t] / 24.0)[:, None]
                arr[wi, 24, :, 0] = float(s["max_unified_z"])
                arr[wi, 24, :, 1] = float(len(s["crisis_theaters"])) / max(1, self.n_theaters)
            return arr

        packs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for ti, tname in enumerate(self.theater_names):
            packs[tname] = (_pack_theater(calm_snaps, ti), _pack_theater(live_seq, ti))
        packs["HOROLOG-SUPREME"] = (_pack_supreme(calm_snaps), _pack_supreme(live_seq))
        return packs


def run_self_test() -> None:
    """Verify Vectorized 25-Horolog High Command at 600 divisions (1x) and 2,400 Angels (4x) + Hard Bounds!"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(32500)

    # 1. Full 600-Division Grand Legion (3,584 live ch) under 25 Horolog Generals (7,800 connections)
    cmd = VectorizedMultiHorologCommand.from_army_registry(scale_multiplier=1, enforce_hard_bounds=False)
    assert cmd.n_units == 600 and cmd.n_horologs == 25 and cmd.total_connections == 7800
    cal = np.stack([_gen_batch(cmd.n_units, 64, cmd.c_max, rng) for _ in range(4)], axis=0)
    aud = cmd.fit_baseline(cal)
    assert aud["all_clean"]

    calm_x = _gen_batch(cmd.n_units, 64, cmd.c_max, rng)
    cmd.step(calm_x)  # warmup
    ts = time.perf_counter()
    sc = [cmd.step(calm_x, label=f"calm_{k}") for k in range(5)]
    ms_600 = 1000.0 * (time.perf_counter() - ts) / 5.0
    assert sc[-1]["supreme_tier"] == "CALM" and sc[-1]["real_shift_count"] == 0

    # Inject 12 real emergencies across 12 distinct theaters + 6 pure wire flips + 6 flatlines!
    atk_x = _gen_batch(cmd.n_units, 64, cmd.c_max, rng)
    t = np.linspace(0.0, 4.0 * np.pi, 64)
    seen_t = set()
    real_idx = []
    for i in range(cmd.n_units):
        ti = int(cmd.unit_theater[i])
        if ti not in seen_t and len(real_idx) < 12:
            seen_t.add(ti)
            real_idx.append(i)
    for idx in real_idx:
        atk_x[idx, :, 0] += 2.8 * np.linspace(0.0, 1.0, 64) + 1.4 * np.sin(5.5 * t)
        atk_x[idx, :, 1] -= 2.4 * ((t / (4.0 * np.pi)) ** 2)
    other = [i for i in range(cmd.n_units) if i not in set(real_idx)]
    for idx in other[:6]:
        atk_x[idx, :, 0] *= -1.0
    for idx in other[6:12]:
        atk_x[idx, :, -1] = atk_x[idx, :, -1].mean()

    sa = cmd.step(atk_x, label="PLANETARY_12_THEATER_CASCADE")
    assert sa["supreme_tier"] == "HIGH" and len(sa["crisis_theaters"]) == 12
    assert sa["real_shift_count"] == 12 and sa["pure_flip_count"] == 6 and sa["flat_count"] == 6
    packs25 = cmd.pack_all_25_horologs(sc[:2], [sa])
    assert len(packs25) == 25 and all(lp.shape == (4, 25, 128, 2) and np.isfinite(lp).all() for _, lp in packs25.values())

    # 2. Vectorized Hard Life-Safety Bounds test (pinned-flat 0 bpm HR MUST fire CRITICAL, NEVER flatline!)
    cmd_hb = VectorizedMultiHorologCommand.from_army_registry(scale_multiplier=1, enforce_hard_bounds=True)
    # Use safe physiological baseline (~80 for all channels so no calm breach)
    cal_hb = np.stack([80.0 + _gen_batch(cmd_hb.n_units, 64, cmd_hb.c_max, rng) for _ in range(4)], axis=0)
    # Find a unit with HR on ch0 (e.g. sepsis)
    sepsis_idx = next(i for i, s in enumerate(cmd_hb.specs) if s.key == "sepsis")
    cmd_hb.fit_baseline(cal_hb)
    x_dead = 80.0 + _gen_batch(cmd_hb.n_units, 64, cmd_hb.c_max, rng)
    x_dead[sepsis_idx, :, 0] = 0.0  # Pinned-flat 0 bpm cardiac arrest!
    # Clear other bounds to isolate sepsis_idx
    cmd_hb.has_lo[:] = False; cmd_hb.has_hi[:] = False
    cmd_hb.has_lo[sepsis_idx, 0] = True; cmd_hb.lo_val[sepsis_idx, 0] = 40.0
    r_hb = cmd_hb.step(x_dead, label="PINNED_ZERO_BPM")
    assert r_hb["supreme_tier"] == "CRITICAL" and r_hb["hard_breach_count"] == 1 and r_hb["flat_count"] == 0

    # 3. Scaled 4x Grand Legion = 2,400 Angels (14,336 live channels) under 25 Horolog Generals!
    cmd4 = VectorizedMultiHorologCommand.from_army_registry(scale_multiplier=4, enforce_hard_bounds=False)
    cal4 = np.stack([_gen_batch(cmd4.n_units, 64, cmd4.c_max, rng) for _ in range(3)], axis=0)
    cmd4.fit_baseline(cal4)
    x4 = _gen_batch(cmd4.n_units, 64, cmd4.c_max, rng)
    cmd4.step(x4)
    t4 = time.perf_counter()
    for _ in range(3):
        cmd4.step(x4)
    ms_2400 = 1000.0 * (time.perf_counter() - t4) / 3.0

    print(
        f"GUARDIAN-ANGEL v{VERSION} VECTORIZED 25-HOROLOG HIGH COMMAND PASSED! "
        f"(600 Div / {cmd.n_channels_actual:,} ch: {ms_600:.2f} ms/step ({1000.0/ms_600:.1f} Hz) | "
        f"2,400 Angels / {cmd4.n_channels_actual:,} ch: {ms_2400:.2f} ms/step ({1000.0/ms_2400:.1f} Hz) | "
        f"25 Horologs / 7,800 connections | 576 Colonels | Hard-Bounds Guard OK) in {time.perf_counter() - t0:.2f}s"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel v{VERSION} Vectorized 25-Horolog High Command")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--scale", type=int, default=1, help="Brigade multiplier (1=600, 4=2,400, 8=4,800 Angels)")
    args = ap.parse_args()
    if args.self_test or args.scale == 1:
        run_self_test()
        return
    rng = np.random.default_rng(32500 + args.scale)
    cmd = VectorizedMultiHorologCommand.from_army_registry(scale_multiplier=args.scale)
    cal = np.stack([_gen_batch(cmd.n_units, 64, cmd.c_max, rng) for _ in range(3)], axis=0)
    cmd.fit_baseline(cal)
    x = _gen_batch(cmd.n_units, 64, cmd.c_max, rng)
    cmd.step(x)
    t0 = time.perf_counter()
    for _ in range(5):
        cmd.step(x)
    ms = 1000.0 * (time.perf_counter() - t0) / 5.0
    print(f"Scaled {cmd.n_units:,} Angels ({cmd.n_channels_actual:,} live ch) -> 25 Horologs (7,800 connections): {ms:.2f} ms/step ({1000.0/ms:.1f} Hz)")


if __name__ == "__main__":
    main()
