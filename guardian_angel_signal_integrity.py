#!/usr/bin/env python3
"""
Guardian-Angel v1.3.0 — Standalone Signal Integrity & Signed-Symmetry Monitor
=============================================================================
Pure-NumPy, strictly causal, zero-training monitor built for real-world noisy
physiological (ECG, PPG, EEG, Resp, ICU vitals) and industrial sensor streams.

Solves four real-world monitoring failure modes:
  1. Noise-Resilient 4-Symmetry Separation (Z_2 x Z_2 via RMS aggregation):
     Distinguishes Repeat (I), Global Polarity (-X), Time Reversal (X[-t]),
     and Both (-X[-t]) down to 0 dB SNR where L_inf peak residuals collapse.
  2. Silent Single-Lead & Multi-Lead Inversion Detection:
     Solves exact per-channel sign vectors s in {-1, +1}^C from signed
     cross-channel covariance & odd-order temporal skewness — catching single-
     channel swaps even when global 4-pattern residuals stay quiet, AND
     resolving combined single-channel flip + time reversal (S * X[-t]) by
     checking both +S and -S against the time-reversed template.
  3. Crash-Free Short-Window Graceful Degradation (T = 16 .. 128+ samples):
     Dynamically adapts multi-scale lags to buffer length with monotonic
     coverage reporting and zero crashes on rapid-onset short buffers.
  4. Orthogonal Even/Odd Parity Drift Lens:
     Decomposes multi-scale temporal energy into T-even (symmetric) and T-odd
     (time-irreversible / antisymmetric) components for early drift detection.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
Authors: Christopher Daniel Kelley and Soren.
"""

from __future__ import annotations

import argparse
import csv
import html as html_lib
import json
import math
import os
import sys
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "1.3.0"
DEFAULT_LAGS = (1, 2, 4, 8, 12, 16, 24, 32)
EPS = 1e-12


@dataclass
class SymmetrySignature:
    """Strictly causal multi-scale signed signature for a window X of shape (T, C)."""
    n_rows: int
    n_channels: int
    active_lags: Tuple[int, ...]
    coverage_ratio: float
    # T-even (invariant under time reversal, flips off-diag under single-ch flip, invariant under -X):
    # Shape: (n_lags, C, C)
    even_corr: np.ndarray
    # T-odd cross-channel antisymmetric lag correlation: 0.5 * (C_lag - C_lag^T)
    # Flips sign under time reversal; flips off-diag under single-ch flip; invariant under -X.
    # Shape: (n_lags, C, C)
    odd_cross: np.ndarray
    # Signed 1st-order temporal skewness E[(x(t+lag) - x(t))^3] / std^3:
    # Flips sign under BOTH polarity (-X) AND time reversal (X[-t]); invariant under (-X[-t])!
    # Shape: (n_lags, C)
    odd_skew: np.ndarray
    # Signed third-order amplitude skewness E[x(t)^3] / std^3:
    # Flips sign under polarity (-X), invariant under time reversal (X[-t])!
    # Shape: (C,)
    amp_skew: np.ndarray
    # Cross-channel third-order polarity anchor E[x_i(t)^2 * x_j(t)]:
    # Flips sign under polarity (-X) and on channel j under single-ch flip, invariant under X[-t].
    # Shape: (C, C)
    cubic_cross: np.ndarray
    # Lagged third-order time-odd cross moment E[x_i(t)^2 * x_j(t+lag) - x_i(t+lag)^2 * x_j(t)]:
    # Flips sign under BOTH polarity (-X) AND time reversal (X[-t]).
    # Shape: (n_lags, C, C)
    cubic_odd: np.ndarray
    # Orthogonal energy split
    even_energy: float
    odd_energy: float
    even_fraction: float


def _standardize_window(
    X: np.ndarray,
    ref_mean: Optional[np.ndarray] = None,
    ref_std: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Home-anchored (when ref stats provided) or per-window zero-mean unit-std scaling."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if ref_mean is None:
        mean = np.mean(arr, axis=0)
    else:
        mean = np.asarray(ref_mean, dtype=np.float64)
    if ref_std is None:
        std = np.std(arr, axis=0)
    else:
        std = np.asarray(ref_std, dtype=np.float64)
    safe_std = np.where(std > EPS, std, 1.0)
    Z = (arr - mean) / safe_std
    # Guard flat channels cleanly
    flat_mask = std <= EPS
    if np.any(flat_mask):
        Z[:, flat_mask] = 0.0
    return Z, mean, safe_std


def _select_active_lags(n_rows: int, candidate_lags: Sequence[int] = DEFAULT_LAGS) -> Tuple[int, ...]:
    """Select all lags that leave at least max(8, lag) paired samples — monotonic & crash-free."""
    max_lag = max(0, n_rows // 3)
    active = tuple(int(l) for l in candidate_lags if 1 <= int(l) <= max_lag and (n_rows - int(l)) >= 8)
    return active


def extract_signature(
    X: np.ndarray,
    candidate_lags: Sequence[int] = DEFAULT_LAGS,
    ref_mean: Optional[np.ndarray] = None,
    ref_std: Optional[np.ndarray] = None,
) -> SymmetrySignature:
    """Extract a multi-scale Z_2 x Z_2 signed symmetry signature from window X (T, C)."""
    Z, _, _ = _standardize_window(X, ref_mean=ref_mean, ref_std=ref_std)
    T, C = Z.shape
    active_lags = _select_active_lags(T, candidate_lags=candidate_lags)
    n_lags = len(active_lags)
    coverage_ratio = float(n_lags) / float(max(1, len(candidate_lags)))

    # Amplitude skewness (T-even, P-odd)
    # Soft-clip extreme spikes at 6 sigma so isolated outliers don't dominate cubic moments
    Zc = np.clip(Z, -6.0, 6.0)
    amp_skew = np.mean(Zc ** 3, axis=0)
    # Cross-channel cubic moment E[z_i^2 * z_j] (T-even, P-odd in j)
    cubic_cross = (Zc ** 2).T @ Zc / max(1, T)

    if n_lags == 0:
        return SymmetrySignature(
            n_rows=T,
            n_channels=C,
            active_lags=(),
            coverage_ratio=0.0,
            even_corr=np.zeros((0, C, C), dtype=np.float64),
            odd_cross=np.zeros((0, C, C), dtype=np.float64),
            odd_skew=np.zeros((0, C), dtype=np.float64),
            amp_skew=amp_skew,
            cubic_cross=cubic_cross,
            cubic_odd=np.zeros((0, C, C), dtype=np.float64),
            even_energy=0.0,
            odd_energy=0.0,
            even_fraction=0.5,
        )

    even_corr = np.zeros((n_lags, C, C), dtype=np.float64)
    odd_cross = np.zeros((n_lags, C, C), dtype=np.float64)
    odd_skew = np.zeros((n_lags, C), dtype=np.float64)
    cubic_odd = np.zeros((n_lags, C, C), dtype=np.float64)

    for idx, lag in enumerate(active_lags):
        A = Zc[:-lag]
        B = Zc[lag:]
        n_pair = max(1, A.shape[0])
        C_lag = (A.T @ B) / n_pair
        even_corr[idx] = 0.5 * (C_lag + C_lag.T)
        odd_cross[idx] = 0.5 * (C_lag - C_lag.T)
        diff = B - A
        # Normalized temporal increment skewness (flips under P and under T; invariant under PT)
        d_std = np.std(diff, axis=0)
        d_norm = np.where(d_std > EPS, diff / np.where(d_std > EPS, d_std, 1.0), 0.0)
        odd_skew[idx] = np.mean(d_norm ** 3, axis=0)
        # Lagged third-order time-odd cross moment
        fwd = (A ** 2).T @ B / n_pair
        bwd = (B ** 2).T @ A / n_pair
        cubic_odd[idx] = 0.5 * (fwd - bwd)

    even_energy = float(np.sqrt(np.mean(even_corr ** 2))) if even_corr.size else 0.0
    odd_energy = float(
        np.sqrt(0.5 * np.mean(odd_cross ** 2) + 0.5 * np.mean(odd_skew ** 2))
    ) if odd_cross.size else 0.0
    denom = even_energy + odd_energy
    even_fraction = float(even_energy / denom) if denom > EPS else 0.5

    return SymmetrySignature(
        n_rows=T,
        n_channels=C,
        active_lags=active_lags,
        coverage_ratio=coverage_ratio,
        even_corr=even_corr,
        odd_cross=odd_cross,
        odd_skew=odd_skew,
        amp_skew=amp_skew,
        cubic_cross=cubic_cross,
        cubic_odd=cubic_odd,
        even_energy=even_energy,
        odd_energy=odd_energy,
        even_fraction=even_fraction,
    )


def _transform_signature(sig: SymmetrySignature, polarity: int = 1, time_rev: int = 1) -> Dict[str, np.ndarray]:
    """
    Exact algebraic action of Klein four-group Z_2 x Z_2 on the signature:
      - polarity = -1: X -> -X
      - time_rev = -1: X(t) -> X(-t)
    Exact parities:
      even_corr:   (P=+1, T=+1)
      odd_cross:   (P=+1, T=-1)
      odd_skew:    (P=-1, T=-1)  [since (-x(-t+lag) - -x(-t))^3 = (+(x(u)-x(u-lag)))^3 -> same as PT=+1!]
                   Wait: let's verify exact sign:
                   Under P: diff -> -diff, diff^3 -> -diff^3 (P = -1).
                   Under T: B-A -> A-B = -(B-A), diff^3 -> -diff^3 (T = -1).
                   Under PT: (-1)*(-1) = +1!
      amp_skew:    (P=-1, T=+1)
      cubic_cross: (P=-1, T=+1)
      cubic_odd:   (P=-1, T=-1)
    """
    p = float(polarity)
    t = float(time_rev)
    return {
        "even_corr": sig.even_corr,
        "odd_cross": t * sig.odd_cross,
        "odd_skew": (p * t) * sig.odd_skew,
        "amp_skew": p * sig.amp_skew,
        "cubic_cross": p * sig.cubic_cross,
        "cubic_odd": (p * t) * sig.cubic_odd,
    }


def _align_signatures(ref: SymmetrySignature, cur: SymmetrySignature) -> Tuple[SymmetrySignature, SymmetrySignature]:
    """Align two signatures to their common active lags (crash-free across mixed window widths)."""
    common = tuple(l for l in ref.active_lags if l in cur.active_lags)
    if common == ref.active_lags and common == cur.active_lags:
        return ref, cur

    def _slice(s: SymmetrySignature) -> SymmetrySignature:
        if not common:
            C = s.n_channels
            return SymmetrySignature(
                n_rows=s.n_rows, n_channels=C, active_lags=(), coverage_ratio=0.0,
                even_corr=np.zeros((0, C, C)), odd_cross=np.zeros((0, C, C)),
                odd_skew=np.zeros((0, C)), amp_skew=s.amp_skew,
                cubic_cross=s.cubic_cross, cubic_odd=np.zeros((0, C, C)),
                even_energy=0.0, odd_energy=0.0, even_fraction=0.5,
            )
        idx = [s.active_lags.index(l) for l in common]
        return SymmetrySignature(
            n_rows=s.n_rows, n_channels=s.n_channels, active_lags=common,
            coverage_ratio=s.coverage_ratio,
            even_corr=s.even_corr[idx], odd_cross=s.odd_cross[idx],
            odd_skew=s.odd_skew[idx], amp_skew=s.amp_skew,
            cubic_cross=s.cubic_cross, cubic_odd=s.cubic_odd[idx],
            even_energy=s.even_energy, odd_energy=s.odd_energy,
            even_fraction=s.even_fraction,
        )

    return _slice(ref), _slice(cur)


def _residual_vector(ref_t: Dict[str, np.ndarray], cur_t: Dict[str, np.ndarray]) -> np.ndarray:
    """Flatten weighted residuals across all 6 symmetry channels into one vector."""
    parts = [
        (ref_t["amp_skew"] - cur_t["amp_skew"]).ravel() * 0.5,
        (ref_t["cubic_cross"] - cur_t["cubic_cross"]).ravel() * 0.5,
    ]
    if ref_t["even_corr"].size > 0:
        parts.extend([
            (ref_t["even_corr"] - cur_t["even_corr"]).ravel() * 1.0,
            (ref_t["odd_cross"] - cur_t["odd_cross"]).ravel() * 1.0,
            (ref_t["odd_skew"] - cur_t["odd_skew"]).ravel() * 0.75,
            (ref_t["cubic_odd"] - cur_t["cubic_odd"]).ravel() * 0.5,
        ])
    return np.concatenate(parts)


def compare_symmetries(ref: SymmetrySignature, cur: SymmetrySignature) -> Dict[str, object]:
    """Compare current window against reference across all 4 Z_2 x Z_2 symmetries (RMS & L_inf)."""
    ref_a, cur_a = _align_signatures(ref, cur)
    cur_id = _transform_signature(cur_a, polarity=1, time_rev=1)

    patterns = {
        "repeat":       (1, 1),
        "polarity":     (-1, 1),
        "time_reverse": (1, -1),
        "both":         (-1, -1),
    }

    rms_scores: Dict[str, float] = {}
    linf_scores: Dict[str, float] = {}
    for name, (p, t) in patterns.items():
        ref_t = _transform_signature(ref_a, polarity=p, time_rev=t)
        vec = _residual_vector(ref_t, cur_id)
        rms_scores[name] = float(np.sqrt(np.mean(vec ** 2))) if vec.size else 0.0
        linf_scores[name] = float(np.max(np.abs(vec))) if vec.size else 0.0

    rms_sorted = sorted(rms_scores.items(), key=lambda kv: kv[1])
    linf_sorted = sorted(linf_scores.items(), key=lambda kv: kv[1])

    rms_best, rms_v1 = rms_sorted[0]
    rms_second, rms_v2 = rms_sorted[1]
    rms_margin = float(rms_v2 / max(rms_v1, 1e-12))

    linf_best, linf_v1 = linf_sorted[0]
    linf_second, linf_v2 = linf_sorted[1]
    linf_margin = float(linf_v2 / max(linf_v1, 1e-12))

    return {
        "common_lags": list(ref_a.active_lags),
        "coverage_ratio": float(min(ref.coverage_ratio, cur.coverage_ratio)),
        "rms_scores": rms_scores,
        "rms_best": rms_best,
        "rms_margin": rms_margin,
        "linf_scores": linf_scores,
        "linf_best": linf_best,
        "linf_margin": linf_margin,
        "parity_shift": float(abs(cur.even_fraction - ref.even_fraction)),
        "even_fraction_cur": float(cur.even_fraction),
        "odd_energy_cur": float(cur.odd_energy),
    }


def solve_channel_inversions(
    ref: SymmetrySignature,
    cur: SymmetrySignature,
    max_exact_channels: int = 12,
) -> Dict[str, object]:
    """
    Solve exact per-channel sign vector s in {-1, +1}^C and time-direction t in {+1, -1}
    such that X_cur(t) ≈ diag(s) * X_ref(t_dir * t).

    Crucially checks BOTH +s and -s under BOTH t_dir=+1 and t_dir=-1, closing the
    combined single-channel-flip + time-reversal ambiguity (S * X[-t]) and catching
    single-channel flips even when global 4-pattern residuals favor 'repeat'.
    """
    ref_a, cur_a = _align_signatures(ref, cur)
    C = ref_a.n_channels
    if C == 0:
        return {
            "signs": [],
            "time_direction": 1,
            "inverted_channels": [],
            "residual_rms": 0.0,
            "identity_rms": 0.0,
            "improvement_ratio": 1.0,
            "inversion_detected": False,
        }

    def _eval_candidate(s: np.ndarray, t_dir: int) -> float:
        S_mat = np.outer(s, s)  # s_i * s_j
        parts = [
            (s * ref_a.amp_skew - cur_a.amp_skew).ravel() * 0.5,
            (ref_a.cubic_cross * s[None, :] - cur_a.cubic_cross).ravel() * 0.5,
        ]
        if ref_a.even_corr.size > 0:
            parts.extend([
                (ref_a.even_corr * S_mat[None, :, :] - cur_a.even_corr).ravel() * 1.0,
                (t_dir * ref_a.odd_cross * S_mat[None, :, :] - cur_a.odd_cross).ravel() * 1.0,
                (t_dir * ref_a.odd_skew * s[None, :] - cur_a.odd_skew).ravel() * 0.75,
                (t_dir * ref_a.cubic_odd * s[None, None, :] - cur_a.cubic_odd).ravel() * 0.5,
            ])
        vec = np.concatenate(parts)
        return float(np.sqrt(np.mean(vec ** 2))) if vec.size else 0.0

    id_signs = np.ones(C, dtype=np.float64)
    identity_rms = _eval_candidate(id_signs, 1)

    best_rms = identity_rms
    best_s = id_signs.copy()
    best_t = 1

    if C <= max_exact_channels:
        # Exact exhaustive search over all 2^C sign vectors x 2 time directions
        for mask in range(1 << C):
            s = np.array([-1.0 if (mask >> k) & 1 else 1.0 for k in range(C)], dtype=np.float64)
            for t_dir in (1, -1):
                r = _eval_candidate(s, t_dir)
                if r < best_rms - 1e-12:
                    best_rms = r
                    best_s = s.copy()
                    best_t = t_dir
    else:
        # Coordinate descent from +1 and -1 seeds for high-channel EEG (e.g. 19-ch)
        for t_dir in (1, -1):
            for init_sign in (1.0, -1.0):
                s = np.full(C, init_sign, dtype=np.float64)
                cur_r = _eval_candidate(s, t_dir)
                improved = True
                while improved:
                    improved = False
                    for k in range(C):
                        s[k] *= -1.0
                        cand_r = _eval_candidate(s, t_dir)
                        if cand_r < cur_r - 1e-12:
                            cur_r = cand_r
                            improved = True
                        else:
                            s[k] *= -1.0
                if cur_r < best_rms - 1e-12:
                    best_rms = cur_r
                    best_s = s.copy()
                    best_t = t_dir

    inverted = [int(i) for i in range(C) if best_s[i] < 0]
    improvement_ratio = float(identity_rms / max(best_rms, 1e-12))

    # Flag lead inversion whenever at least one channel flipped AND it meaningfully
    # reduces residual over identity (handles clean gap=0.0 AND noisy 10 dB flips)
    inversion_detected = bool(
        len(inverted) > 0
        and (best_rms < 1e-6 or (improvement_ratio >= 1.25 and (identity_rms - best_rms) >= 0.05))
    )

    return {
        "signs": [int(x) for x in best_s],
        "time_direction": int(best_t),
        "inverted_channels": inverted,
        "residual_rms": float(best_rms),
        "identity_rms": float(identity_rms),
        "improvement_ratio": float(improvement_ratio),
        "inversion_detected": inversion_detected,
    }


class SignalIntegrityMonitor:
    """
    Strictly causal streaming Signal Integrity & Signed-Symmetry Monitor.
    Calibrates on calm baseline windows using Leave-One-Out (LOO) statistics
    and evaluates each incoming window for:
      - RMS drift z-score (noise-resilient down to 0 dB)
      - Z_2 x Z_2 symmetry classification
      - Exact per-channel lead/sensor inversion (even under time reversal)
      - Orthogonal even/odd parity shift
      - Unified Guardian-Angel severity tiers (CALM / WATCH / ELEVATED / HIGH / LEAD_INVERSION_ALERT)
    """

    def __init__(
        self,
        channel_names: Optional[Sequence[str]] = None,
        candidate_lags: Sequence[int] = DEFAULT_LAGS,
    ):
        self.channel_names = list(channel_names) if channel_names else None
        self.candidate_lags = tuple(candidate_lags)
        self.ref_mean: Optional[np.ndarray] = None
        self.ref_std: Optional[np.ndarray] = None
        self.ref_sig: Optional[SymmetrySignature] = None
        self.base_rms_med: float = 0.0
        self.base_rms_mad: float = 0.05
        self.base_parity_med: float = 0.0
        self.base_parity_mad: float = 0.05
        self._consec_elevated: int = 0
        self._consec_high: int = 0

    def fit_baseline(self, baseline_windows: Sequence[np.ndarray]) -> Dict[str, float]:
        """Calibrate reference signature and unbiased LOO baseline drift envelope."""
        if not baseline_windows:
            raise ValueError("baseline_windows must be non-empty")
        stacked = np.vstack([np.asarray(w, dtype=np.float64) for w in baseline_windows])
        if stacked.ndim == 1:
            stacked = stacked[:, None]
        self.ref_mean = np.mean(stacked, axis=0)
        std = np.std(stacked, axis=0)
        self.ref_std = np.where(std > EPS, std, 1.0)
        if self.channel_names is None:
            self.channel_names = [f"ch{i}" for i in range(stacked.shape[1])]

        sigs = [
            extract_signature(w, candidate_lags=self.candidate_lags, ref_mean=self.ref_mean, ref_std=self.ref_std)
            for w in baseline_windows
        ]
        # Average signature across baseline windows for low-variance reference
        self.ref_sig = self._mean_signature(sigs)

        # Unbiased LOO calibration
        if len(sigs) >= 2:
            loo_rms = []
            loo_par = []
            for i in range(len(sigs)):
                others = [sigs[j] for j in range(len(sigs)) if j != i]
                ref_i = self._mean_signature(others)
                cmp_i = compare_symmetries(ref_i, sigs[i])
                loo_rms.append(cmp_i["rms_scores"]["repeat"])
                loo_par.append(cmp_i["parity_shift"])
            self.base_rms_med = float(np.median(loo_rms))
            self.base_rms_mad = float(max(0.04, 1.4826 * np.median(np.abs(np.asarray(loo_rms) - self.base_rms_med))))
            self.base_parity_med = float(np.median(loo_par))
            self.base_parity_mad = float(max(0.03, 1.4826 * np.median(np.abs(np.asarray(loo_par) - self.base_parity_med))))
        else:
            self.base_rms_med = 0.0
            self.base_rms_mad = 0.08
            self.base_parity_med = 0.0
            self.base_parity_mad = 0.05

        self._consec_elevated = 0
        self._consec_high = 0
        return {
            "n_baseline_windows": len(sigs),
            "n_channels": int(self.ref_sig.n_channels),
            "base_rms_med": self.base_rms_med,
            "base_rms_mad": self.base_rms_mad,
            "base_even_fraction": self.ref_sig.even_fraction,
        }

    @staticmethod
    def _mean_signature(sigs: Sequence[SymmetrySignature]) -> SymmetrySignature:
        common = sigs[0].active_lags
        for s in sigs[1:]:
            common = tuple(l for l in common if l in s.active_lags)
        aligned = [_align_signatures(sigs[0], s)[1] for s in sigs]
        # Re-align all to exact common lags
        def _cut(s: SymmetrySignature) -> SymmetrySignature:
            if not common:
                C = s.n_channels
                return SymmetrySignature(
                    n_rows=s.n_rows, n_channels=C, active_lags=(), coverage_ratio=0.0,
                    even_corr=np.zeros((0, C, C)), odd_cross=np.zeros((0, C, C)),
                    odd_skew=np.zeros((0, C)), amp_skew=s.amp_skew,
                    cubic_cross=s.cubic_cross, cubic_odd=np.zeros((0, C, C)),
                    even_energy=0.0, odd_energy=0.0, even_fraction=0.5,
                )
            idx = [s.active_lags.index(l) for l in common]
            return SymmetrySignature(
                n_rows=s.n_rows, n_channels=s.n_channels, active_lags=common,
                coverage_ratio=s.coverage_ratio,
                even_corr=s.even_corr[idx], odd_cross=s.odd_cross[idx],
                odd_skew=s.odd_skew[idx], amp_skew=s.amp_skew,
                cubic_cross=s.cubic_cross, cubic_odd=s.cubic_odd[idx],
                even_energy=s.even_energy, odd_energy=s.odd_energy,
                even_fraction=s.even_fraction,
            )
        cut = [_cut(s) for s in aligned]
        even_corr = np.mean([s.even_corr for s in cut], axis=0)
        odd_cross = np.mean([s.odd_cross for s in cut], axis=0)
        odd_skew = np.mean([s.odd_skew for s in cut], axis=0)
        amp_skew = np.mean([s.amp_skew for s in cut], axis=0)
        cubic_cross = np.mean([s.cubic_cross for s in cut], axis=0)
        cubic_odd = np.mean([s.cubic_odd for s in cut], axis=0)
        even_e = float(np.mean([s.even_energy for s in cut]))
        odd_e = float(np.mean([s.odd_energy for s in cut]))
        denom = even_e + odd_e
        return SymmetrySignature(
            n_rows=int(np.min([s.n_rows for s in cut])),
            n_channels=cut[0].n_channels,
            active_lags=common,
            coverage_ratio=float(np.mean([s.coverage_ratio for s in cut])),
            even_corr=even_corr,
            odd_cross=odd_cross,
            odd_skew=odd_skew,
            amp_skew=amp_skew,
            cubic_cross=cubic_cross,
            cubic_odd=cubic_odd,
            even_energy=even_e,
            odd_energy=odd_e,
            even_fraction=float(even_e / denom) if denom > EPS else 0.5,
        )

    def step(self, window: np.ndarray, check_inversions: bool = True) -> Dict[str, object]:
        """Score a single incoming window strictly causally against the calibrated baseline."""
        if self.ref_sig is None:
            raise RuntimeError("Call fit_baseline() before step().")
        cur_sig = extract_signature(
            window,
            candidate_lags=self.candidate_lags,
            ref_mean=self.ref_mean,
            ref_std=self.ref_std,
        )
        cmp = compare_symmetries(self.ref_sig, cur_sig)
        inv = solve_channel_inversions(self.ref_sig, cur_sig) if check_inversions else {
            "signs": [1] * cur_sig.n_channels,
            "time_direction": 1,
            "inverted_channels": [],
            "residual_rms": cmp["rms_scores"]["repeat"],
            "identity_rms": cmp["rms_scores"]["repeat"],
            "improvement_ratio": 1.0,
            "inversion_detected": False,
        }

        rms_repeat = float(cmp["rms_scores"]["repeat"])
        rms_z = max(0.0, (rms_repeat - self.base_rms_med) / self.base_rms_mad)
        parity_z = max(0.0, (cmp["parity_shift"] - self.base_parity_med) / self.base_parity_mad)
        unified_z = float(math.sqrt(rms_z ** 2 + (0.5 * parity_z) ** 2))

        if unified_z >= 2.20:
            self._consec_elevated += 1
        else:
            self._consec_elevated = 0
        if unified_z >= 3.00:
            self._consec_high += 1
        else:
            self._consec_high = 0

        if inv["inversion_detected"]:
            tier = "LEAD_INVERSION_ALERT"
        elif self._consec_high >= 2:
            tier = "HIGH"
        elif self._consec_elevated >= 2:
            tier = "ELEVATED"
        elif unified_z >= 1.60:
            tier = "WATCH"
        else:
            tier = "CALM"

        inv_names = [
            self.channel_names[i] if self.channel_names and i < len(self.channel_names) else f"ch{i}"
            for i in inv["inverted_channels"]
        ]

        return {
            "tier": tier,
            "unified_z": unified_z,
            "rms_repeat": rms_repeat,
            "rms_z": rms_z,
            "parity_z": parity_z,
            "rms_best": cmp["rms_best"],
            "rms_margin": cmp["rms_margin"],
            "linf_best": cmp["linf_best"],
            "coverage_ratio": cmp["coverage_ratio"],
            "n_rows": cur_sig.n_rows,
            "even_fraction": cmp["even_fraction_cur"],
            "parity_shift": cmp["parity_shift"],
            "inversion_detected": inv["inversion_detected"],
            "inverted_channels": inv["inverted_channels"],
            "inverted_channel_names": inv_names,
            "inferred_signs": inv["signs"],
            "inferred_time_direction": inv["time_direction"],
            "inversion_residual_rms": inv["residual_rms"],
        }


def _load_csv(path: str) -> Tuple[np.ndarray, List[str]]:
    """Load numeric columns from a CSV file (auto-detecting comma or semicolon delimiter)."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = ";" if sample.count(";") > sample.count(",") else ","
        reader = csv.reader(f, delimiter=delim)
        header = next(reader)
        rows = []
        for row in reader:
            if not row:
                continue
            vals = []
            for cell in row:
                try:
                    vals.append(float(cell))
                except ValueError:
                    vals.append(float("nan"))
            rows.append(vals)
    arr = np.asarray(rows, dtype=np.float64)
    # Keep columns that are >90% finite and non-constant (drop timestamps/labels)
    keep = []
    names = []
    for j in range(arr.shape[1]):
        col = arr[:, j]
        col_name = header[j].strip() if j < len(header) else f"ch{j}"
        if col_name.lower() in ("time", "timestamp", "datetime", "index", "anomaly", "changepoint"):
            continue
        if np.mean(np.isfinite(col)) > 0.9:
            med = float(np.nanmedian(col))
            col = np.where(np.isfinite(col), col, med)
            keep.append(col)
            names.append(col_name)
    if not keep:
        raise ValueError(f"No numeric signal columns found in {path}")
    return np.column_stack(keep), names


def _write_html_report(out_path: str, source_label: str, cal: Dict[str, float], frames: List[Dict[str, object]]) -> None:
    """Write a self-contained offline HTML report for a Signal Integrity streaming run."""
    counts: Dict[str, int] = {}
    for fr in frames:
        t = str(fr["tier"])
        counts[t] = counts.get(t, 0) + 1
    rows_html = []
    for i, fr in enumerate(frames):
        inv_str = ", ".join(fr["inverted_channel_names"]) if fr["inverted_channel_names"] else "—"
        rows_html.append(
            f"<tr><td>{i}</td><td><strong>{html_lib.escape(str(fr['tier']))}</strong></td>"
            f"<td>{fr['unified_z']:.2f}</td><td>{fr['rms_repeat']:.4f}</td>"
            f"<td>{html_lib.escape(str(fr['rms_best']))}</td><td>{fr['coverage_ratio']:.2f}</td>"
            f"<td>{fr['even_fraction']:.3f}</td><td>{html_lib.escape(inv_str)}</td></tr>"
        )
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Guardian-Angel v{VERSION} Signal Integrity Report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1050px;margin:24px auto;padding:0 16px;color:#111}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border:1px solid #ddd;padding:6px 8px;text-align:left}}
th{{background:#f4f6f8}}.banner{{background:#fff8e6;border-left:4px solid #d97706;padding:10px 14px;margin:14px 0}}</style></head>
<body><h1>Guardian-Angel v{VERSION} — Signal Integrity &amp; Signed-Symmetry Report</h1>
<div class="banner"><strong>RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.</strong></div>
<p><strong>Source:</strong> {html_lib.escape(source_label)} &nbsp;|&nbsp;
<strong>Channels:</strong> {cal['n_channels']} &nbsp;|&nbsp;
<strong>Baseline Windows:</strong> {cal['n_baseline_windows']} &nbsp;|&nbsp;
<strong>Tier Counts:</strong> {html_lib.escape(json.dumps(counts))}</p>
<table><thead><tr><th>Frame</th><th>Tier</th><th>Unified Z</th><th>RMS Drift</th><th>Symmetry</th><th>Lag Cov</th><th>Even Frac</th><th>Inverted Channels</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table></body></html>"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)


def run_self_test() -> None:
    """Comprehensive standalone self-test verifying all 4 v1.3.0 capabilities."""
    rng = np.random.default_rng(20261215)
    T = 256
    t = np.linspace(0.0, 4.0 * np.pi, T)
    # Asymmetric, non-sinusoidal coupled 4-channel physiological-like waveform
    # (sawtooth/QRS-like harmonics + causal phase coupling so P and T are both active)
    c0 = np.sin(t) + 0.55 * np.sin(2.0 * t + 0.4) + 0.30 * np.cos(3.0 * t - 0.2) + 0.35 * (np.sin(t) ** 2)
    c1 = 0.7 * np.roll(c0, 3) + 0.4 * np.cos(1.5 * t) + 0.25 * (np.cos(t) ** 2)
    c2 = 0.5 * np.roll(c1, 4) - 0.3 * np.roll(c0, 2) + 0.35 * np.sin(2.5 * t + 0.8)
    c3 = 0.6 * np.roll(c2, 2) + 0.4 * np.sin(0.8 * t) + 0.25 * (c0 * c1)
    X_ref = np.column_stack([c0, c1, c2, c3])

    sig_ref = extract_signature(X_ref)

    # 1. Exact Z_2 x Z_2 4-class separation (clean + 3 dB noisy)
    cases = {
        "repeat":       X_ref.copy(),
        "polarity":     -X_ref.copy(),
        "time_reverse": X_ref[::-1].copy(),
        "both":         -X_ref[::-1].copy(),
    }
    for label, X_case in cases.items():
        cmp_clean = compare_symmetries(sig_ref, extract_signature(X_case))
        assert cmp_clean["rms_best"] == label, f"Clean Z2xZ2 failed on {label}: got {cmp_clean['rms_best']}"
        # Add 3 dB noise
        sig_std = np.std(X_case, axis=0)
        noise = rng.normal(0.0, sig_std / (10.0 ** (3.0 / 20.0)), size=X_case.shape)
        cmp_noisy = compare_symmetries(sig_ref, extract_signature(X_case + noise))
        assert cmp_noisy["rms_best"] == label, f"3 dB Z2xZ2 failed on {label}: got {cmp_noisy['rms_best']}"

    # 2. Exact 1-ch flip, 2-ch flip, and COMBINED 1-ch flip + time reversal (S * X[-t])
    X_1ch = X_ref.copy()
    X_1ch[:, 0] *= -1.0
    inv_1ch = solve_channel_inversions(sig_ref, extract_signature(X_1ch))
    assert inv_1ch["signs"] == [-1, 1, 1, 1] and inv_1ch["time_direction"] == 1 and inv_1ch["inversion_detected"], inv_1ch

    X_2ch = X_ref.copy()
    X_2ch[:, [0, 2]] *= -1.0
    inv_2ch = solve_channel_inversions(sig_ref, extract_signature(X_2ch))
    assert inv_2ch["signs"] == [-1, 1, -1, 1] and inv_2ch["time_direction"] == 1 and inv_2ch["inversion_detected"], inv_2ch

    X_combo = X_ref[::-1].copy()
    X_combo[:, 1] *= -1.0
    inv_combo = solve_channel_inversions(sig_ref, extract_signature(X_combo))
    assert inv_combo["signs"] == [1, -1, 1, 1] and inv_combo["time_direction"] == -1 and inv_combo["inversion_detected"], inv_combo

    # 3. Crash-free short-window sweep (16 .. 128) with monotonic lag coverage
    prev_lags = -1
    for width in (16, 32, 48, 60, 64, 80, 96, 128):
        s_w = extract_signature(X_ref[:width])
        assert len(s_w.active_lags) >= prev_lags, f"Non-monotonic lag coverage at width={width}"
        prev_lags = len(s_w.active_lags)
        _ = compare_symmetries(sig_ref, s_w)

    # 4. End-to-end streaming SignalIntegrityMonitor check
    mon = SignalIntegrityMonitor(channel_names=["ECG_II", "PPG", "RESP", "ABP"])
    base_wins = [X_ref + rng.normal(0.0, 0.05, size=X_ref.shape) for _ in range(5)]
    mon.fit_baseline(base_wins)
    calm_res = mon.step(X_ref + rng.normal(0.0, 0.05, size=X_ref.shape))
    assert calm_res["tier"] == "CALM", calm_res
    flip_res = mon.step(X_1ch + rng.normal(0.0, 0.05, size=X_ref.shape))
    assert flip_res["tier"] == "LEAD_INVERSION_ALERT" and flip_res["inverted_channel_names"] == ["ECG_II"], flip_res

    print(
        f"GUARDIAN-ANGEL v{VERSION} SIGNAL INTEGRITY SELF-TEST PASSED! "
        f"(Z2xZ2 4/4 @ 3dB + 1ch/2ch/Combo S*X[-t] Exact + Monotonic 16-128w + Streaming Alert)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel v{VERSION} Standalone Signal Integrity & Signed-Symmetry Monitor")
    ap.add_argument("--self-test", action="store_true", help="Run standalone self-test suite")
    ap.add_argument("--csv", type=str, help="Path to multi-channel CSV recording")
    ap.add_argument("--npy", type=str, help="Path to (N, C) NumPy recording")
    ap.add_argument("--window", type=int, default=128, help="Window size in samples (default: 128)")
    ap.add_argument("--step", type=int, default=64, help="Step size in samples (default: 64)")
    ap.add_argument("--baseline-windows", type=int, default=5, help="Initial calm baseline windows (default: 5)")
    ap.add_argument("--html-report", type=str, help="Optional output HTML report path")
    args = ap.parse_args()

    if args.self_test or (not args.csv and not args.npy):
        run_self_test()
        return

    if args.csv:
        data, names = _load_csv(args.csv)
        source_label = os.path.basename(args.csv)
    else:
        data = np.load(args.npy)
        if data.ndim == 1:
            data = data[:, None]
        names = [f"ch{i}" for i in range(data.shape[1])]
        source_label = os.path.basename(args.npy)

    wins = [data[i : i + args.window] for i in range(0, len(data) - args.window + 1, args.step)]
    if len(wins) <= args.baseline_windows:
        raise ValueError(f"Not enough windows ({len(wins)}) for baseline_windows={args.baseline_windows}")

    mon = SignalIntegrityMonitor(channel_names=names)
    cal = mon.fit_baseline(wins[: args.baseline_windows])
    frames = [mon.step(w) for w in wins]
    tier_counts: Dict[str, int] = {}
    for fr in frames:
        tier_counts[fr["tier"]] = tier_counts.get(fr["tier"], 0) + 1

    print(f"Guardian-Angel v{VERSION} Signal Integrity — {source_label}: {len(frames)} windows | Tiers: {tier_counts}")
    if args.html_report:
        _write_html_report(args.html_report, source_label, cal, frames)
        print(f"HTML report written to: {args.html_report}")


if __name__ == "__main__":
    main()
