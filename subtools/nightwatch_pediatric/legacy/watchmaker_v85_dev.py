#!/usr/bin/env python3
"""
================================================================================
WATCHMAKER v8.5-DEV (LOCAL MILESTONE — BOUNDED FACE-6 + DYADIC PRISMS + RG + 3-BODY + CROSS-SCALE + DIRECTED PAC) STANDALONE CORE
Built on v8.0 (Triad Meridian Edition) — 29 SYMMETRY-CUBE GEARS (Sym116 / SN_Inv_96) + QUAD-RADAR SUITE +
6-FACE TEMPORAL, DYADIC SPATIAL & DYADIC ENERGY-ENVELOPE ESCAPEMENT + EXACT RG COARSE-GRAINING

CREDITS & COLLABORATIVE LINEAGE:
  - Christopher Daniel Kelley — Creator, Horologist & Architect (Whole-Clock vision,
    "looking through the clock like glasses", unintended-artifact discovery discipline,
    and gifting Watchmaker openly to both humans and AI)
  - Soren — Core Symmetry-Cube Engine (Sym116 / SN_Inv_96), Quad-Radar Suite,
    Linear-Free Two-Sided Innovations, Self-Aware Baseline & Breakout Diagnostics (v1–v6.0.7)
  - Kestrel — Face 6 Temporal & Spatial Escapement (3-Coin-Face Sign-Locked Breakout,
    Sub-Clock Breathing Thermometer, 3-Coin-Face Spatial Circulation & Linear-Free
    Spatial Innovations, Cross-Window Directed-Flow Alignment; v7.0–v8.0)

IMPORTANT — WHOLE-CLOCK OPERATION ONLY:
  Watchmaker functions ONLY as one unified 29-gear / 96-invariant (Sym116 / SN_Inv_96) clock
  (+ Quad-Radar + 6-Regime Phase Compass + 6-Face Temporal & Spatial Escapement). Individual
  gears are NOT intended to be used or evaluated in isolation.
================================================================================
100% SELF-CONTAINED SINGLE FILE (only numpy + scipy; ZERO external pass imports!).
Copy this single file anywhere and run it on any multivariate time series X (T, N>=2).

Strict Architectural & Scientific Rails:
  - Zero helpers, zero buckets, zero weights, zero calibration universes,
    zero masks, zero RNG, zero hard kinks.
  - Exact machine-precision symmetries (<= 1e-13).
  - 0/21 False Positives on ALL 17 S_N-Invariant gears (SN_Inv_80) across all 21
    adversarial controls (14 base + 4 long-memory + 3 conserved Hamiltonian).
  - 0/22 False Positives on GraphRadar_v3.4_DualPeakCap across all 18 reversible
    controls + all 4 narrowband EEG/Weather independent-phase spectral clones,
    while locking 16/16 [SEEN] across all 3 real PhysioNet Human Brain EEG states,
    Live 12-City Weather, and Scrambled 2D Vortex!

Quick API:
  from watchmaker_v60_core import (
      eval_sym104_v53,              # X (T, N>=1) -> 104 pure channels (26 gears x 4 faces)
      probe_graph_radar_v53,        # X (T, N>=2) -> Phi_Graph_v3.4_DualPeakCap (signed circulation)
      probe_energy_radar_v53,       # X (T, N>=2) -> Phi_EnergyRadar (incoherent energy vortices)
      probe_tri_synergy_radar_v53,  # X (T, N>=3) -> Phi_TriSynergyRadar (3-body XOR causality)
      watchmaker_v53_core_audit,    # (name, blocks, is_control=False) -> Full-Clock + Tri-Radar Audit
      classify_phase_plane,         # (sn_verdict, radar_verdict) -> 4-quadrant physics regime
      SYM26_NAMES, SYM104_LABELS, SN_INV_84, SYM_CORE_104,
  )
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)

import time
import numpy as np
from scipy import stats


# =============================================================================
# PARAMETER-FREE PREPROCESSORS & SELF-TUNING LOCAL ATTENTION (T-EVEN, SN-EQUIV)
# =============================================================================
def prep_unit_channels(X: np.ndarray) -> np.ndarray:
    """Robust per-channel standardization (T-EVEN, Z2-ODD, S_N-EQUIV)."""
    X = np.asarray(X, dtype=np.float64)
    med = np.median(X, axis=0, keepdims=True)
    iqr = np.percentile(X, 75, axis=0, keepdims=True) - np.percentile(X, 25, axis=0, keepdims=True)
    sd = np.std(X, axis=0, keepdims=True)
    sc = np.maximum(np.maximum(iqr / 1.349, 0.25 * sd), 1e-8)
    return (X - med) / sc


def prep_global_smooth(X: np.ndarray) -> np.ndarray:
    """Per-channel scale-invariant C^inf arcsinh compression (T-EVEN, Z2-ODD, S_N-EQUIV)."""
    X = np.asarray(X, dtype=np.float64)
    Xc = X - np.mean(X, axis=0, keepdims=True)
    s = np.std(Xc, axis=0, keepdims=True)
    safe_s = np.where(s > 0.0, s, 1.0)
    return np.arcsinh(np.where(s > 0.0, Xc / safe_s, 0.0))


def prep_isotropic_on(X: np.ndarray) -> np.ndarray:
    """Isotropic O(N)-equivariant, T-EVEN, Z2-ODD, S_N-EQUIV, scale/shift-invariant preprocessor."""
    X = np.asarray(X, dtype=np.float64)
    Xc = X - np.mean(X, axis=0, keepdims=True)
    r = np.linalg.norm(Xc, axis=1)
    scale = float(np.hypot(np.median(r) * 1.4826, 0.25 * np.sqrt(np.mean(r * r)))) + 1e-12
    return Xc / scale


def raw_local_attn(Z: np.ndarray) -> np.ndarray:
    """Unforced local self-tuning attention on rows of Z (strictly T-EQUIV, S_N-INV)."""
    T, _ = Z.shape
    sq = np.sum(Z ** 2, axis=1, keepdims=True)
    D2 = np.maximum(sq + sq.T - 2.0 * (Z @ Z.T), 0.0)
    D = np.sqrt(D2)
    D_inf = D.copy()
    np.fill_diagonal(D_inf, np.inf)
    k_sc = min(6, max(2, T // 12))
    sigma = np.maximum(np.partition(D_inf, k_sc - 1, axis=1)[:, k_sc - 1], 1e-6)
    logits = -D2 / np.maximum(sigma[:, None] * sigma[None, :], 1e-12)
    np.fill_diagonal(logits, -1e9)
    logits -= np.max(logits, axis=1, keepdims=True)
    W = np.exp(logits)
    return W / np.maximum(np.sum(W, axis=1, keepdims=True), 1e-12)


def _symmetric_boxcar(H: np.ndarray, w: int) -> np.ndarray:
    """Exact T-EVEN, Z2-ODD, P-EQUIV, S_N-EQUIV centered moving average of odd width w."""
    if w <= 1:
        return H
    cs = np.vstack([np.zeros((1, H.shape[1]), dtype=H.dtype), np.cumsum(H, axis=0)])
    return (cs[w:] - cs[:-w]) / float(w)


def _instantaneous_angular_momentum_sq(H: np.ndarray):
    """Exact O(T*N) S_N-invariant instantaneous squared circulation L2(t) and E(t)."""
    Hs = (H - np.mean(H, axis=0, keepdims=True)) / (np.std(H, axis=0, keepdims=True) + 1e-12)
    U = Hs[1:-1]
    V = 0.5 * (Hs[2:] - Hs[:-2])
    E = np.sum(U * U, axis=1)
    K = np.sum(V * V, axis=1)
    UV = np.sum(U * V, axis=1)
    L2 = np.maximum(0.0, E * K - UV * UV)
    return L2, E, UV


# =============================================================================
# ALL 16 PURE SYMMETRY-CUBE GEARS (G11 .. G26) — EXACTLY ZERO HELPERS / WEIGHTS
# =============================================================================
def gear_G11_poynting_helicity(Z: np.ndarray) -> float:
    """G11 (T=ODD, Z2=EVEN, P=ODD, ORD): Periodic Poynting helicity (K=2, WinSNR)."""
    T, N = Z.shape
    if T < 6 or N < 3:
        return 0.0
    U = np.arcsinh(Z)
    F = np.fft.rfft(U, axis=1)
    ks = np.arange(F.shape[1], dtype=np.float64)
    num, den = 0.0, 0.0
    for lag in (1, 2):
        w = 1.0 / np.sqrt(float(lag))
        phi_t = np.sum(np.imag(np.conj(F[:-lag]) * F[lag:]) * ks[None, :], axis=1)
        num += w * float(np.mean(phi_t) / (np.sqrt(np.mean(phi_t ** 2)) + 1e-12))
        den += w
    return float(num / (den + 1e-12))


def gear_G12_smooth_odd_pomeau(Z: np.ndarray) -> float:
    """G12 (T=ODD, Z2=ODD, P=EVEN, S_N=INV): C^inf algebraic-ramp Odd Pomeau (K=24, WinSNR)."""
    T, N = Z.shape
    if T < 8:
        return 0.0
    U = np.arcsinh(Z)
    Uc = U - np.mean(U, axis=0, keepdims=True)
    Un = Uc / (np.sqrt(np.mean(Uc * Uc, axis=0, keepdims=True)) + 1e-12)
    r = np.sqrt(Un * Un + 0.04)
    Up = 0.5 * (Un + r)
    Um = 0.5 * (-Un + r)
    K = min(24, max(2, T // 4))
    num, den = 0.0, 0.0
    for k in range(1, K + 1):
        w = 1.0 / np.sqrt(float(k))
        pos_t = np.mean((Up[:-k] ** 2) * Up[k:] - Up[:-k] * (Up[k:] ** 2), axis=1)
        neg_t = np.mean((Um[:-k] ** 2) * Um[k:] - Um[:-k] * (Um[k:] ** 2), axis=1)
        phi_t = pos_t - neg_t
        num += w * float(np.mean(phi_t) / (np.sqrt(np.mean(phi_t ** 2)) + 1e-12))
        den += w
    return float(num / (den + 1e-12))


def gear_G13_sobolev_h1_shock(H: np.ndarray) -> float:
    """G13 (T=ODD, Z2=ODD, P=ODD, ORD): Spectral-Sobolev H^{+1} Burgers shock flux."""
    T, N = H.shape
    if T < 6 or N < 3:
        return 0.0
    ks = np.arange(N // 2 + 1, dtype=np.float64)
    w_m = ks * ks
    FH = np.fft.rfft(H, axis=1)
    Hx = np.fft.irfft(1j * ks[None, :] * FH, n=N, axis=1)
    K = min(8, max(1, T // 6))
    num, den = 0.0, 0.0
    for k in range(1, K + 1):
        wk = 1.0 / np.sqrt(float(k))
        mid = 0.5 * (H[:-k] + H[k:])
        Hx_mid = 0.5 * (Hx[:-k] + Hx[k:])
        dt = H[k:] - H[:-k]
        Fa = np.fft.rfft(mid * Hx_mid, axis=1)
        Ft = np.fft.rfft(dt, axis=1)
        phi_t = np.sum(np.real(Fa * np.conj(Ft)) * w_m[None, :], axis=1)
        num += wk * float(np.mean(phi_t) / (np.sqrt(np.mean(phi_t ** 2)) + 1e-12))
        den += wk
    return float(num / (den + 1e-12))


def gear_G14_compact_2scale_kpz(H: np.ndarray, K_max: int = 32) -> float:
    """G14 (T=ODD, Z2=ODD, P=EVEN, ORD): Zero-aliasing compact 2-scale KPZ path-integral."""
    T, N = H.shape
    if T < 10 or N < 3:
        return 0.0
    d_fwd = np.roll(H, -1, axis=1) - H
    d_bwd = H - np.roll(H, 1, axis=1)
    d_cen = 0.5 * (np.roll(H, -1, axis=1) - np.roll(H, 1, axis=1))
    g2 = 0.5 * (d_fwd * d_fwd + d_bwd * d_bwd) + d_cen * d_cen
    trap = 0.5 * (g2[:-1] + g2[1:])
    csum = np.vstack([np.zeros((1, N)), np.cumsum(trap, axis=0)])
    K = min(K_max, max(1, T // 4))
    num, den = 0.0, 0.0
    for k in range(1, K + 1):
        wk = 1.0 / np.sqrt(float(k))
        int_g2 = (csum[k:] - csum[:-k]) / float(k)
        int_g2_c = int_g2 - np.mean(int_g2, axis=1, keepdims=True)
        dt = H[k:] - H[:-k]
        dt_c = dt - np.mean(dt, axis=1, keepdims=True)
        phi_t = np.mean(int_g2_c * dt_c, axis=1)
        num += wk * float(np.mean(phi_t) / (np.sqrt(np.mean(phi_t ** 2)) + 1e-12))
        den += wk
    return float(num / (den + 1e-12))


def gear_G15_open_cascade(Z: np.ndarray) -> float:
    """G15 (T=ODD, Z2=EVEN, P=ODD, ORD): Open-boundary multiscale cascade flux (K=8)."""
    T, N = Z.shape
    if T < 10 or N < 2:
        return 0.0
    U = np.arcsinh(Z)
    K = min(8, max(1, T // 8))
    iu, ju = np.triu_indices(N, k=1)
    w_ij = 1.0 / (ju - iu).astype(np.float64)
    w_ij /= np.sum(w_ij)
    num, den = 0.0, 0.0
    for k in range(1, K + 1):
        wk = 1.0 / np.sqrt(float(k))
        phi_t = np.sum(w_ij[None, :] * (U[:-k, iu] * U[k:, ju] - U[k:, iu] * U[:-k, ju]), axis=1)
        num += wk * float(np.mean(phi_t) / (np.sqrt(np.mean(phi_t ** 2)) + 1e-12))
        den += wk
    return float(num / (den + 1e-12))


def gear_G16_global_poynting(H: np.ndarray) -> float:
    """G16 (T=ODD, Z2=EVEN, P=ODD, ORD): Global-field periodic Poynting helicity (K=4)."""
    T, N = H.shape
    if T < 8 or N < 3:
        return 0.0
    F = np.fft.rfft(H, axis=1)
    ks = np.arange(F.shape[1], dtype=np.float64)
    K = min(4, max(1, T // 8))
    num, den = 0.0, 0.0
    for lag in range(1, K + 1):
        w = 1.0 / np.sqrt(float(lag))
        phi_t = np.sum(np.imag(np.conj(F[:-lag]) * F[lag:]) * ks[None, :], axis=1)
        num += w * float(np.mean(phi_t) / (np.sqrt(np.mean(phi_t ** 2)) + 1e-12))
        den += w
    return float(num / (den + 1e-12))


def gear_G17_kinetic_potential(Z: np.ndarray) -> float:
    """G17 (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): Kinetic-to-potential energy flux (K=16)."""
    T, N = Z.shape
    lv = 2
    if T < 12 + 2 * lv:
        return 0.0
    U = np.arcsinh(Z)
    V2 = (0.5 * (U[2 * lv :] - U[: -2 * lv])) ** 2
    U2 = U[lv:-lv] ** 2
    Vc = (V2 - np.mean(V2, axis=0, keepdims=True)) / (np.std(V2, axis=0, keepdims=True) + 1e-12)
    Uc = (U2 - np.mean(U2, axis=0, keepdims=True)) / (np.std(U2, axis=0, keepdims=True) + 1e-12)
    K = min(16, max(2, Uc.shape[0] // 4))
    num, den = 0.0, 0.0
    for k in range(1, K + 1):
        w = 1.0 / np.sqrt(float(k))
        phi_t = np.mean(Vc[:-k] * Uc[k:] - Uc[:-k] * Vc[k:], axis=1)
        num += w * float(np.mean(phi_t) / (np.sqrt(np.mean(phi_t ** 2)) + 1e-12))
        den += w
    return float(num / (den + 1e-12))


def gear_G18_leverage_flux(Z: np.ndarray) -> float:
    """G18 (T=ODD, Z2=ODD, P=EVEN, S_N=INV): Signed state -> kinetic energy leverage flux."""
    T, N = Z.shape
    if T < 16:
        return 0.0
    U = np.arcsinh(Z)
    V2 = (0.5 * (U[2:] - U[:-2])) ** 2
    U_mid = U[1:-1]
    Uc = (U_mid - np.mean(U_mid, axis=0, keepdims=True)) / (np.std(U_mid, axis=0, keepdims=True) + 1e-12)
    Vc = (V2 - np.mean(V2, axis=0, keepdims=True)) / (np.std(V2, axis=0, keepdims=True) + 1e-12)
    K = min(16, max(2, Uc.shape[0] // 4))
    num, den = 0.0, 0.0
    for k in range(1, K + 1):
        wk = 1.0 / np.sqrt(float(k))
        phi_t = np.mean(Uc[:-k] * Vc[k:] - Vc[:-k] * Uc[k:], axis=1)
        num += wk * float(np.mean(phi_t) / (np.sqrt(np.mean(phi_t ** 2)) + 1e-12))
        den += wk
    return float(num / (den + 1e-12))


def gear_G19_log_energy_pomeau(H: np.ndarray, K_max: int = 6) -> float:
    """G19 (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): Smooth bounded Z2-even Pomeau energy cube."""
    T, N = H.shape
    K = min(K_max, max(1, T // 10))
    if T < 12:
        return 0.0
    E = np.log1p(H * H)
    scores = []
    for k in range(1, K + 1):
        dE = E[k:] - E[:-k]
        q = np.mean(dE * dE * dE, axis=1)
        scores.append(float(np.mean(q)) / (float(np.std(q)) + 1e-12))
    return float(np.mean(scores))


def gear_G20_accel_sq_vel(H: np.ndarray, K_max: int = 4) -> float:
    """G20 (T=ODD, Z2=ODD, P=EVEN, S_N=INV): 100% baseline-free curvature-speed flux a_t^2 * v_t."""
    T, N = H.shape
    K = min(K_max, max(1, T // 12))
    if T < 16:
        return 0.0
    scores = []
    for k in range(1, K + 1):
        a = H[2 * k :] - 2.0 * H[k:-k] + H[: -2 * k]
        v = 0.5 * (H[2 * k :] - H[: -2 * k])
        q = np.mean((a * a) * v, axis=1)
        scores.append(float(np.mean(q)) / (float(np.std(q)) + 1e-12))
    return float(np.mean(scores))


def gear_G21_cross_channel_energy_flux(H: np.ndarray, K_max: int = 12) -> float:
    """G21 (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): Pure cross-channel (i != j) energy transfer."""
    T, N = H.shape
    if T < 16 or N < 2:
        return 0.0
    Hs = (H - np.mean(H, axis=0, keepdims=True)) / (np.std(H, axis=0, keepdims=True) + 1e-12)
    U = Hs[1:-1]
    V = 0.5 * (Hs[2:] - Hs[:-2])
    U2, V2 = U * U, V * V
    sU2, sV2 = np.sum(U2, axis=1), np.sum(V2, axis=1)
    K = min(K_max, max(1, len(U) // 10))
    denom_pairs = float(N * (N - 1))
    scores = []
    for k in range(1, K + 1):
        fwd = (sU2[:-k] * sV2[k:] - np.sum(U2[:-k] * V2[k:], axis=1)) / denom_pairs
        bwd = (sV2[:-k] * sU2[k:] - np.sum(V2[:-k] * U2[k:], axis=1)) / denom_pairs
        q = fwd - bwd
        scores.append(float(np.mean(q)) / (float(np.std(q)) + 1e-12))
    return float(np.mean(scores))


def gear_G22_collective_field_pomeau(H: np.ndarray, K_max: int = 8) -> float:
    """G22 (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): Collective multi-channel field-energy cube."""
    T, N = H.shape
    if T < 16 or N < 2:
        return 0.0
    Hs = (H - np.mean(H, axis=0, keepdims=True)) / (np.std(H, axis=0, keepdims=True) + 1e-12)
    E_bar = np.mean(np.log1p(Hs * Hs), axis=1)
    K = min(K_max, max(1, T // 10))
    scores = []
    for k in range(1, K + 1):
        dE = E_bar[k:] - E_bar[:-k]
        q = dE * dE * dE
        scores.append(float(np.mean(q)) / (float(np.std(q)) + 1e-12))
    return float(np.mean(scores))


def gear_G23_circulation_burst_pomeau(H: np.ndarray, K_max: int = 8) -> float:
    """G23 (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): Instantaneous L^2(t) circulation burst Pomeau."""
    T, N = H.shape
    if T < 16 or N < 2:
        return 0.0
    L2, _, _ = _instantaneous_angular_momentum_sq(H)
    Lam = np.log1p(L2 / float(N * N))
    K = min(K_max, max(1, len(Lam) // 10))
    scores = []
    for k in range(1, K + 1):
        dL = Lam[k:] - Lam[:-k]
        q = dL * dL * dL
        scores.append(float(np.mean(q)) / (float(np.std(q)) + 1e-12))
    return float(np.mean(scores))


def gear_G24_vortex_stretch_flux(H: np.ndarray, K_max: int = 8) -> float:
    """G24 (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): Irreversible circulation <-> energy cascade."""
    T, N = H.shape
    if T < 16 or N < 2:
        return 0.0
    L2, E, _ = _instantaneous_angular_momentum_sq(H)
    Lam = np.log1p(L2 / float(N * N))
    Elog = np.log1p(E / float(N))
    Lam = Lam - np.mean(Lam)
    Elog = Elog - np.mean(Elog)
    K = min(K_max, max(1, len(Lam) // 10))
    scores = []
    for k in range(1, K + 1):
        q = Lam[:-k] * Elog[k:] - Elog[:-k] * Lam[k:]
        scores.append(float(np.mean(q)) / (float(np.std(q)) + 1e-12))
    return float(np.mean(scores))


def gear_G25_macro_rg_pomeau(H: np.ndarray) -> float:
    """G25 (T=ODD, Z2=ODD, P=EVEN, S_N=INV): Dyadic Macro-RG Pomeau across octaves s=8,16,32,64."""
    T, N = H.shape
    if T < 24:
        return 0.0
    Hs = (H - np.mean(H, axis=0, keepdims=True)) / (np.std(H, axis=0, keepdims=True) + 1e-12)
    scores = []
    for s in (8, 16, 32, 64):
        w = s - 1  # odd widths: 7, 15, 31, 63 (exact T-EVEN)
        if T - w + 1 < s + 12:
            break
        Hw = _symmetric_boxcar(Hs, w)
        d = Hw[s:] - Hw[:-s]
        q = np.mean(d * d * d, axis=1)
        scores.append(float(np.mean(q)) / (float(np.std(q)) + 1e-12))
    return float(np.mean(scores)) if scores else 0.0


def gear_G26_macro_kinetic_potential(H: np.ndarray) -> float:
    """G26 (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): 4th-order Dyadic Macro Kinetic-Potential Flux s=8..64."""
    T, N = H.shape
    if T < 32:
        return 0.0
    Hs = (H - np.mean(H, axis=0, keepdims=True)) / (np.std(H, axis=0, keepdims=True) + 1e-12)
    scores = []
    for s in (8, 16, 32, 64):
        w = s - 1
        m = max(2, s // 4)
        if T - w + 1 < s + 2 * m + 12:
            break
        Hw = _symmetric_boxcar(Hs, w)
        Hw = (Hw - np.mean(Hw, axis=0, keepdims=True)) / (np.std(Hw, axis=0, keepdims=True) + 1e-12)
        U2 = np.log1p(Hw[m:-m] ** 2)
        V2 = np.log1p((0.5 * (Hw[2 * m :] - Hw[: -2 * m])) ** 2)
        Uc = (U2 - np.mean(U2, axis=0, keepdims=True)) / (np.std(U2, axis=0, keepdims=True) + 1e-12)
        Vc = (V2 - np.mean(V2, axis=0, keepdims=True)) / (np.std(V2, axis=0, keepdims=True) + 1e-12)
        q = np.mean(Vc[:-s] * Uc[s:] - Uc[:-s] * Vc[s:], axis=1)
        scores.append(float(np.mean(q)) / (float(np.std(q)) + 1e-12))
    return float(np.mean(scores)) if scores else 0.0


# =============================================================================
# COMPANION ZERO-BIAS SPLIT-HALF GRAPH-CIRCULATION RADAR (T-EVEN, S_N-INV)
# =============================================================================

# =============================================================================
# 6 NEW LOCKED v5.0 PURE GEARS (ALL T-ODD, Z2-EVEN, P-EVEN, S_N-INV, 0/21 FP!)
# =============================================================================
def gear_G28_collective_chirp_flux(H: np.ndarray) -> float:
    """G28 (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): Network-coherent Low->High freq chirp flux."""
    T, N = H.shape
    if T < 32 or N < 2:
        return 0.0
    Hs = (H - np.mean(H, axis=0, keepdims=True)) / (np.std(H, axis=0, keepdims=True) + 1e-12)
    scores = []
    for w in (5, 11, 23):
        half = w // 2
        if T - w + 1 < w + 12:
            break
        Lw = _symmetric_boxcar(Hs, w)
        Fw = Hs[half : T - half] - Lw
        Elo = np.mean(np.log1p(Lw * Lw), axis=1)
        Ehi = np.mean(np.log1p(Fw * Fw), axis=1)
        Elo = (Elo - np.mean(Elo)) / (np.std(Elo) + 1e-12)
        Ehi = (Ehi - np.mean(Ehi)) / (np.std(Ehi) + 1e-12)
        for k in (max(1, half // 2), half, w):
            if len(Elo) < k + 10:
                continue
            q = Elo[:-k] * Ehi[k:] - Ehi[:-k] * Elo[k:]
            scores.append(float(np.mean(q)) / (float(np.std(q)) + 1e-12))
    return float(np.mean(scores)) if scores else 0.0


def gear_G29_spatial_dispersion_arrow(H: np.ndarray) -> float:
    """G29 (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): Macro cross-channel dispersion cube (s=4..32)."""
    T, N = H.shape
    if T < 24 or N < 2:
        return 0.0
    Hs = (H - np.mean(H, axis=0, keepdims=True)) / (np.std(H, axis=0, keepdims=True) + 1e-12)
    S = np.log1p(np.var(Hs, axis=1, keepdims=True))
    scores = []
    for s in (4, 8, 16, 32):
        w = s - 1
        if T - w + 1 < s + 12:
            break
        Sw = _symmetric_boxcar(S, w)[:, 0]
        dS = Sw[s:] - Sw[:-s]
        q = dS * dS * dS
        scores.append(float(np.mean(q)) / (float(np.std(q)) + 1e-12))
    return float(np.mean(scores)) if scores else 0.0


def gear_G30_macro_energy_arrow(H: np.ndarray) -> float:
    """G30 (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): Macro collective log-energy cube (s=4..32)."""
    T, N = H.shape
    if T < 24 or N < 2:
        return 0.0
    Hs = (H - np.mean(H, axis=0, keepdims=True)) / (np.std(H, axis=0, keepdims=True) + 1e-12)
    E = np.log1p(np.mean(Hs * Hs, axis=1, keepdims=True))
    scores = []
    for s in (4, 8, 16, 32):
        w = s - 1
        if T - w + 1 < s + 12:
            break
        Ew = _symmetric_boxcar(E, w)[:, 0]
        dE = Ew[s:] - Ew[:-s]
        q = dE * dE * dE
        scores.append(float(np.mean(q)) / (float(np.std(q)) + 1e-12))
    return float(np.mean(scores)) if scores else 0.0


def gear_G34_macro_energy_slope(H: np.ndarray) -> float:
    """G34 (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): Exact Cramer-Rao linear time-ramp energy slope."""
    T, N = H.shape
    if T < 16:
        return 0.0
    Hs = (H - np.mean(H, axis=0, keepdims=True)) / (np.std(H, axis=0, keepdims=True) + 1e-12)
    E = np.log1p(np.mean(Hs * Hs, axis=1))
    Ec = E - np.mean(E)
    r = np.linspace(-1.0, 1.0, T)
    den = float(np.linalg.norm(r) * np.linalg.norm(Ec)) + 1e-12
    return float(np.dot(r, Ec) / den)


def gear_G35_macro_cross_energy_flux(H: np.ndarray) -> float:
    """G35 (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): Dyadic multi-scale cross-channel U^2->V^2 flux."""
    T, N = H.shape
    if T < 24 or N < 2:
        return 0.0
    Hs = (H - np.mean(H, axis=0, keepdims=True)) / (np.std(H, axis=0, keepdims=True) + 1e-12)
    U = Hs[1:-1]
    V = 0.5 * (Hs[2:] - Hs[:-2])
    U2, V2 = U * U, V * V
    sU2, sV2 = np.sum(U2, axis=1), np.sum(V2, axis=1)
    denom_pairs = float(N * (N - 1))
    scores = []
    for k in (1, 2, 4, 8, 16, 32, 64):
        if len(U) < k + 16:
            break
        fwd = (sU2[:-k] * sV2[k:] - np.sum(U2[:-k] * V2[k:], axis=1)) / denom_pairs
        bwd = (sV2[:-k] * sU2[k:] - np.sum(V2[:-k] * U2[k:], axis=1)) / denom_pairs
        q = fwd - bwd
        scores.append(float(np.mean(q)) / (float(np.std(q)) + 1e-12))
    return float(np.mean(scores)) if scores else 0.0


def gear_G36_smoothed_energy_slope(H: np.ndarray) -> float:
    """G36 (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): T-even smoothed collective log-energy slope."""
    T, N = H.shape
    if T < 24:
        return 0.0
    Hs = (H - np.mean(H, axis=0, keepdims=True)) / (np.std(H, axis=0, keepdims=True) + 1e-12)
    E = np.log1p(np.mean(Hs * Hs, axis=1, keepdims=True))
    w = max(5, 2 * (T // 10) + 1)
    if w >= T - 8:
        w = max(3, (T // 3) | 1)
    E_sm = _symmetric_boxcar(E, w)[:, 0]
    Ec = E_sm - np.mean(E_sm)
    r = np.linspace(-1.0, 1.0, len(Ec))
    den = float(np.linalg.norm(r) * np.linalg.norm(Ec)) + 1e-12
    return float(np.dot(r, Ec) / den)


# =============================================================================
# GRAPH-RADAR v3.4 (DUAL PEAK-CAP, 0/22 CONTROL FP!) & v2 (BROADBAND REFERENCE)
# =============================================================================

def _sym_boxcar_1d_v52(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or len(x) <= w:
        return x.copy()
    cs = np.concatenate(([0.0], np.cumsum(x)))
    return (cs[w:] - cs[:-w]) / float(w)


def gear_G38_harmonic_coinc_flux(H: np.ndarray, eps: float = 1e-6) -> float:
    """
    G38_HarmonicCoincFlux (Pass 277-278): Single-detector glitch-immune Harmonic
    Coincidence Energy Arrow. C-infinity smooth, zero-parameter, strictly T-odd,
    Z2-even, P-even, and S_N-invariant (0/21 adversarial FP, 11/20 blind LIGO R#1).
    """
    E = H * H
    T, N = E.shape
    w_env = min(15, max(1, T // 16))
    if w_env % 2 == 0 and w_env > 1:
        w_env -= 1
    if w_env > 1:
        E_env = np.column_stack([_sym_boxcar_1d_v52(E[:, j], w_env) for j in range(N)])
    else:
        E_env = E
    Eh = float(N) / (np.sum(1.0 / (E_env + eps), axis=1) + 1e-12)
    Te = len(Eh)
    if Te < 24:
        return 0.0
    scores = []
    for w, s in ((5, 3), (11, 6), (21, 12), (41, 24)):
        if Te <= w + s + 4:
            continue
        Ew = _sym_boxcar_1d_v52(Eh, w)
        a, b = Ew[:-s], Ew[s:]
        q = a * b * (b - a)
        scores.append(float(np.mean(q)) / (float(np.std(q)) + 1e-12))
    return float(np.mean(scores)) if scores else 0.0



def _imag_bispectrum_batch_v52(X: np.ndarray, k_max: int = 48) -> float:
    T, N = X.shape
    if T < 16:
        return 0.0
    Xc = X - np.mean(X, axis=0, keepdims=True)
    Xc = Xc / (np.std(Xc, axis=0, keepdims=True) + 1e-12)
    F = np.fft.rfft(Xc, axis=0)
    K = min(k_max, (T // 2) - 1)
    if K < 4:
        return 0.0
    k1_idx, k2_idx = np.triu_indices(K, k=0)
    k1, k2 = k1_idx + 1, k2_idx + 1
    mask = (k1 + k2) <= K
    k1, k2 = k1[mask], k2[mask]
    F1, F2, F3c = F[k1, :], F[k2, :], np.conj(F[k1 + k2, :])
    num = np.sum(np.imag(F1 * F2 * F3c), axis=0)
    den = np.sum(np.abs(F1) * np.abs(F2) * np.abs(F3c), axis=0) + 1e-12
    return float(np.mean(num / den))


def gear_G40_energy_imag_bispectrum(H: np.ndarray) -> float:
    """
    G40_EnergyImagBispectrum (Pass 280): Pure Fourier-domain 3-wave phase-coupling
    arrow of log-energy (T=ODD 0.00, Z2=EVEN 0.00, P=EVEN 0.00, S_N=INV 3.47e-17,
    0/21 adversarial FP; 17/20 real LIGO mergers; 0.722 AUROC on 83 PhysioNet hearts).
    """
    E = np.log1p(H * H)
    return 0.5 * (
        _imag_bispectrum_batch_v52(E, k_max=48)
        + _imag_bispectrum_batch_v52(np.mean(E, axis=1, keepdims=True), k_max=48)
    )


def gear_G44d_tapered_coherent_wigner(H: np.ndarray) -> float:
    """
    G44d_TaperedCohWigner (Pass 286-287): Hann-tapered, MAD-focused, frequency-smoothed
    Unwrapped Wigner Time-LogFreq Covariance (T=ODD 2.22e-16, Z2=EVEN 0.00, P=EVEN 0.00,
    S_N=INV 2.95e-16, 0/21 adversarial FP; 16/16 [SEEN] d=+4.86 on 6.6x sub-noise chirp
    and 15/16 [REAL*] on 16x sub-noise chirp!).
    """
    T, N = H.shape
    if T < 16 or N < 2:
        return 0.0
    tau = np.linspace(-1.0, 1.0, T)[:, None]
    w_hann = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(T) / max(1, T - 1)))[:, None]
    Hs = (H - np.mean(H, axis=0, keepdims=True)) / (np.std(H, axis=0, keepdims=True) + 1e-12)
    Hw = Hs * w_hann
    F = np.fft.rfft(Hw, axis=0)[1:, :]
    Ft = np.fft.rfft(tau * Hw, axis=0)[1:, :]
    K = F.shape[0]
    if K < 4:
        return 0.0
    sum_F = np.sum(F, axis=1)
    P_cross = (np.abs(sum_F) ** 2) - np.sum(np.abs(F) ** 2, axis=1)
    wf = max(3, min(11, (K // 16) | 1))
    pad = wf // 2
    P_pad = np.pad(P_cross, (pad, pad), mode="edge")
    cs = np.concatenate(([0.0], np.cumsum(P_pad)))
    P_sm = (cs[wf:] - cs[:-wf]) / float(wf)
    med_p = float(np.median(P_sm))
    mad_p = float(np.median(np.abs(P_sm - med_p)) * 1.4826) + 1e-12
    z_k = (P_sm - med_p) / mad_p
    w_k = (0.5 * (z_k + np.sqrt(z_k * z_k + 1.0))) ** 3
    lk = np.log(np.arange(1, K + 1, dtype=np.float64))
    lk_bar = float(np.sum(w_k * lk) / (np.sum(w_k) + 1e-12))
    sum_Ft = np.sum(Ft, axis=1)
    Wt_cross = np.real(np.conj(sum_F) * sum_Ft - np.sum(np.conj(F) * Ft, axis=1))
    num = float(np.sum(w_k * (lk - lk_bar) * Wt_cross))
    den = float(np.sum(w_k * np.abs(Wt_cross))) + 1e-12
    return num / den



def _sym_boxcar_2d(E: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or len(E) <= w:
        return E.copy()
    cs = np.vstack([np.zeros((1, E.shape[1])), np.cumsum(E, axis=0)])
    return (cs[w:] - cs[:-w]) / float(w)


def gear_G47_spectral_band_cascade(H: np.ndarray) -> float:
    """
    26th Pure Gear (T=ODD, Z2=EVEN, P=EVEN, S_N=INV): Multi-band cross-frequency
    energy-transfer arrow (low -> mid -> high). Detects constant-energy spectral
    cascades (turbulence, seismic P->S->coda, incoherent multi-band transfers)
    invisible to total-energy gears, with 0/21 adversarial FP.
    """
    T, N = H.shape
    if T < 32:
        return 0.0
    Hc = H - np.mean(H, axis=0, keepdims=True)
    freqs = np.fft.rfftfreq(T)
    F = np.fft.rfft(Hc, axis=0)
    bands = []
    for fc, fw in zip((0.06, 0.18, 0.36), (0.04, 0.08, 0.12)):
        W = np.exp(-0.5 * ((freqs - fc) / fw) ** 2)[:, None]
        xb = np.fft.irfft(F * W, n=T, axis=0)
        eb = xb * xb
        eb = eb / (np.mean(eb, axis=0, keepdims=True) + 1e-12)
        bands.append(eb)
    scores = []
    for w_sm, k in ((5, 3), (11, 6), (21, 12), (41, 24)):
        if T <= w_sm + k + 6:
            continue
        Bs = [_sym_boxcar_2d(b, w_sm) for b in bands]
        q_tot = 0.0
        for i in range(len(Bs) - 1):
            for j in range(i + 1, len(Bs)):
                a, b = Bs[i], Bs[j]
                q = a[:-k] * b[k:] - b[:-k] * a[k:]
                q_tot += float(np.mean(q)) / (float(np.std(q)) + 1e-12)
        scores.append(q_tot / 3.0)
    return float(np.mean(scores)) if scores else 0.0


def lift_1d_to_2d_teven(x1d: np.ndarray, cutoffs=(0.20, 0.06, 0.02)) -> np.ndarray:
    """
    Strictly T-even (err < 1e-15) zero-phase 4-scale Renormalization-Group (RG)
    tower lift for 1D scalar streams (e.g., beat-to-beat RR intervals, single-sensor
    seismometers, financial series): returns [x, LP(0.20), LP(0.06), LP(0.02)]
    of shape (T, 4). Exposes fast, medium, and slow cross-scale cascades natively
    to all 23 Symmetry-Cube gears and GraphRadar_v3.4 with 0 FP on spectral clones.
    """
    x = np.asarray(x1d, dtype=np.float64).reshape(-1)
    T = len(x)
    freqs = np.fft.rfftfreq(T)
    xf = np.fft.rfft(x)
    cols = [x]
    for fc in cutoffs:
        H = np.exp(-0.5 * (freqs / fc) ** 2)
        cols.append(np.fft.irfft(xf * H, n=T))
    return np.column_stack(cols)


def _teven_finite_bridge(X: np.ndarray) -> np.ndarray:
    """Strictly T-even, Z2-odd, S_N-equiv linear interpolation bridge for NaN/Inf values."""
    X = np.asarray(X, dtype=np.float64)
    if np.all(np.isfinite(X)):
        return X
    out = X.copy()
    if out.ndim == 1:
        fin = np.isfinite(out)
        if not np.any(fin):
            return np.zeros_like(out)
        idx = np.arange(len(out), dtype=np.float64)
        return np.interp(idx, idx[fin], out[fin])
    T, N = out.shape
    idx = np.arange(T, dtype=np.float64)
    for j in range(N):
        col = out[:, j]
        fin = np.isfinite(col)
        if not np.any(fin):
            out[:, j] = 0.0
        elif not np.all(fin):
            out[:, j] = np.interp(idx, idx[fin], col[fin])
    return out


def ensure_2d_teven(X: np.ndarray) -> np.ndarray:
    """Accepts (T,), (T, 1), or (T, N>=2); bridges NaN/Inf and lifts 1D streams via exact T-even ops."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        return lift_1d_to_2d_teven(_teven_finite_bridge(X))
    if X.ndim == 2 and X.shape[1] == 1:
        return lift_1d_to_2d_teven(_teven_finite_bridge(X[:, 0]))
    if X.ndim == 2 and X.shape[1] >= 2:
        return _teven_finite_bridge(X)
    raise ValueError(f"Expected 1D (T,) or 2D (T, N>=1) array, got {X.shape}")


def _peak_cap_zero_phase_fft(H: np.ndarray, floor_mult: float) -> np.ndarray:
    """Exact T-EVEN, Z2-ODD, P-EQUIV, S_N-EQUIV zero-phase per-channel spectral peak cap."""
    T, N = H.shape
    Hc = H - np.mean(H, axis=0, keepdims=True)
    F = np.fft.rfft(Hc, axis=0)
    P = F.real * F.real + F.imag * F.imag
    floor = floor_mult * np.mean(P, axis=0, keepdims=True) + 1e-12
    Fw = F / np.sqrt(P + floor)
    return np.fft.irfft(Fw, n=T, axis=0)


def _split_half_frob_cos(Hs: np.ndarray, K_max: int = 4) -> float:
    T, N = Hs.shape
    K = min(K_max, max(1, T // 20))
    gap = max(K, T // 10)
    n_half = T // 2 - gap // 2
    H1 = Hs[:n_half]
    H2 = Hs[T - n_half :]
    if len(H1) < K + 6 or len(H2) < K + 6:
        return 0.0
    H1 = H1 - np.mean(H1, axis=0, keepdims=True)
    H2 = H2 - np.mean(H2, axis=0, keepdims=True)
    vals = []
    for k in range(1, K + 1):
        C1 = (H1[:-k].T @ H1[k:]) / float(len(H1) - k)
        C2 = (H2[:-k].T @ H2[k:]) / float(len(H2) - k)
        A1 = 0.5 * (C1 - C1.T)
        A2 = 0.5 * (C2 - C2.T)
        den = (float(np.linalg.norm(A1, "fro")) * float(np.linalg.norm(A2, "fro"))) + 1e-12
        vals.append(float(np.sum(A1 * A2)) / den)
    return float(np.mean(vals))


def probe_graph_radar_v2(X: np.ndarray, K_max: int = 4) -> float:
    """GraphRadar_v2 (T=EVEN, Z2=EVEN, P=EVEN, S_N=INV): Broadband reference radar."""
    H = prep_global_smooth(ensure_2d_teven(X))
    if H.shape[0] < 40 or H.shape[1] < 2:
        return 0.0
    Hs = (H - np.mean(H, axis=0, keepdims=True)) / (np.std(H, axis=0, keepdims=True) + 1e-12)
    return _split_half_frob_cos(Hs, K_max=K_max)


def probe_graph_radar_v52(X: np.ndarray, K_max: int = 4) -> float:
    """
    GraphRadar_v3.4_DualPeakCap (T=EVEN, Z2=EVEN, P=EVEN, S_N=INV):
    Consensus min(PeakCap(0.25), PeakCap(1.0)) zero-phase split-half circulation radar.
    0/22 False Positives across all 18 reversible + 4 EEG/Weather controls, while
    locking 16/16 [SEEN] across all 3 real Human Brain EEG states, Weather, and 2D Vortex!
    """
    H = prep_global_smooth(ensure_2d_teven(X))
    if H.shape[0] < 40 or H.shape[1] < 2:
        return 0.0
    scores = []
    for fm in (0.25, 1.0):
        Hw = _peak_cap_zero_phase_fft(H, floor_mult=fm)
        Hs = (Hw - np.mean(Hw, axis=0, keepdims=True)) / (np.std(Hw, axis=0, keepdims=True) + 1e-12)
        scores.append(_split_half_frob_cos(Hs, K_max=K_max))
    return float(min(scores[0], scores[1]))


probe_graph_radar_v50 = probe_graph_radar_v52

probe_graph_radar_v53 = probe_graph_radar_v52


def probe_energy_radar_v53(X: np.ndarray, K_max: int = 8) -> float:
    """
    Phi_EnergyRadar (T=EVEN, Z2=EVEN, P=EVEN, S_N=INV): Split-half Frobenius cosine
    of the antisymmetric log-energy envelope circulation matrix across channels.
    Detects chiral energy-envelope vortices (A -> B -> C -> A) riding on random-sign
    noise where linear cross-correlation is identically zero.
    """
    H = prep_global_smooth(ensure_2d_teven(X))
    T, N = H.shape
    if T < 64 or N < 2:
        return 0.0
    E = np.log(H * H + 0.05)
    freqs = np.fft.rfftfreq(T)
    W_lp = np.exp(-0.5 * (freqs / 0.10) ** 2)[:, None]
    Es = np.fft.irfft(np.fft.rfft(E - np.mean(E, axis=0, keepdims=True), axis=0) * W_lp, n=T, axis=0)
    Es = (Es - np.mean(Es, axis=0, keepdims=True)) / (np.std(Es, axis=0, keepdims=True) + 1e-12)
    K = min(K_max, max(1, T // 24))
    gap = max(2 * K, T // 8)
    n_half = T // 2 - gap // 2
    E1 = Es[:n_half]
    E2 = Es[T - n_half :]
    if len(E1) < K + 8 or len(E2) < K + 8:
        return 0.0
    E1 = E1 - np.mean(E1, axis=0, keepdims=True)
    E2 = E2 - np.mean(E2, axis=0, keepdims=True)
    vals = []
    for k in (1, 2, 4, 8):
        if k >= len(E1) - 4:
            continue
        C1 = (E1[:-k].T @ E1[k:]) / float(len(E1) - k)
        C2 = (E2[:-k].T @ E2[k:]) / float(len(E2) - k)
        A1 = 0.5 * (C1 - C1.T)
        A2 = 0.5 * (C2 - C2.T)
        den = (float(np.linalg.norm(A1, "fro")) * float(np.linalg.norm(A2, "fro"))) + 1e-12
        vals.append(float(np.sum(A1 * A2)) / den)
    return float(np.mean(vals)) if vals else 0.0


def _tri_causal_tensor(H: np.ndarray, lags=(1, 2)):
    T, N = H.shape
    iu, ju = np.triu_indices(N, k=1)
    P = H[:, iu] * H[:, ju]
    mask = (np.arange(N)[None, :] != iu[:, None]) & (np.arange(N)[None, :] != ju[:, None])
    out = []
    for k in lags:
        if T <= k + 4:
            continue
        fwd = (P[:-k].T @ H[k:]) / float(T - k)
        bwd = (P[k:].T @ H[:-k]) / float(T - k)
        out.append((fwd - bwd) * mask)
    return out


def probe_tri_synergy_radar_v53(X: np.ndarray, lags=(1, 2)) -> float:
    """
    Phi_TriSynergyRadar (T=EVEN, Z2=EVEN, P=EVEN, S_N=INV): Split-half Frobenius
    cosine of the strictly T-odd 3-body causal interaction tensor over all distinct
    triples (i < j, k != i, j). Detects scrambled, mixed-sign 3-body synergistic (XOR)
    causality where every marginal and every pair is 100% independent (0/21 FP).
    """
    H = prep_global_smooth(ensure_2d_teven(X))
    T, N = H.shape
    if T < 64 or N < 3:
        return 0.0
    Hw = _peak_cap_zero_phase_fft(H, floor_mult=0.5)
    Hs = (Hw - np.mean(Hw, axis=0, keepdims=True)) / (np.std(Hw, axis=0, keepdims=True) + 1e-12)
    gap = max(8, T // 10)
    n_half = T // 2 - gap // 2
    H1 = Hs[:n_half]
    H2 = Hs[T - n_half :]
    if len(H1) < 16 or len(H2) < 16:
        return 0.0
    H1 = H1 - np.mean(H1, axis=0, keepdims=True)
    H2 = H2 - np.mean(H2, axis=0, keepdims=True)
    T1 = _tri_causal_tensor(H1, lags=lags)
    T2 = _tri_causal_tensor(H2, lags=lags)
    vals = []
    for a, b in zip(T1, T2):
        den = (float(np.linalg.norm(a, "fro")) * float(np.linalg.norm(b, "fro"))) + 1e-12
        vals.append(float(np.sum(a * b)) / den)
    return float(np.mean(vals)) if vals else 0.0



# =============================================================================
# 26-GEAR SYMMETRY-CUBE ENGINE (Sym104 & SN_Inv_84) + TRI-RADAR SUITE + NATIVE 1D LIFT

def _sym_two_sided_linear_residual(H: np.ndarray, lags=(1, 2), ridge: float = 0.05) -> np.ndarray:
    """
    Strictly T-EVEN, Z2-ODD, P-EQUIV, S_N-EQUIV two-sided linear predictor residual.
    Projects out symmetric linear wave-train dynamics [H(t-k), H(t+k)] via ridge
    normal equations so only genuine nonlinear / 3-body innovations remain.
    """
    T, N = H.shape
    L = max(lags)
    if T < 2 * L + 20:
        return H
    Y = H[L : T - L]
    cols = []
    for k in lags:
        cols.append(H[L - k : T - L - k])
        cols.append(H[L + k : T - L + k])
    Z = np.concatenate(cols, axis=1)
    ZtZ = (Z.T @ Z) / float(len(Y))
    reg = ridge * np.eye(Z.shape[1])
    W = np.linalg.solve(ZtZ + reg, (Z.T @ Y) / float(len(Y)))
    return Y - Z @ W


def _tri_synergy_from_Hw(Hw: np.ndarray, lags=(1, 2)) -> float:
    T, N = Hw.shape
    if T < 64 or N < 3:
        return 0.0
    Hs = (Hw - np.mean(Hw, axis=0, keepdims=True)) / (np.std(Hw, axis=0, keepdims=True) + 1e-12)
    gap = max(8, T // 10)
    n_half = T // 2 - gap // 2
    H1 = Hs[:n_half]
    H2 = Hs[T - n_half :]
    if len(H1) < 16 or len(H2) < 16:
        return 0.0
    H1 = H1 - np.mean(H1, axis=0, keepdims=True)
    H2 = H2 - np.mean(H2, axis=0, keepdims=True)
    T1 = _tri_causal_tensor(H1, lags=lags)
    T2 = _tri_causal_tensor(H2, lags=lags)
    vals = []
    for a, b in zip(T1, T2):
        den = (float(np.linalg.norm(a, "fro")) * float(np.linalg.norm(b, "fro"))) + 1e-12
        vals.append(float(np.sum(a * b)) / den)
    return float(np.mean(vals)) if vals else 0.0


def probe_tri_innov_radar_v60(X: np.ndarray, lags=(1, 2)) -> float:
    """
    Phi_TriInnovRadar (T=EVEN, Z2=EVEN, P=EVEN, S_N=INV):
    Linear-free 3-Body Innovation Radar. Evaluates TriSynergy on BOTH raw peak-capped H
    and its exact T-even two-sided linear residual R(t), returning min(v_raw, v_res).
    Silences conserved symplectic rings and crystalline periodic shift waves while
    locking irreducible nonlinear 3-body XOR chaos (M4_ScrambledXOR, Wolfram Rule 30).
    """
    H = prep_global_smooth(ensure_2d_teven(X))
    if H.shape[0] < 68 or H.shape[1] < 3:
        return 0.0
    R = _sym_two_sided_linear_residual(H, lags=(1, 2), ridge=0.05)
    v_raw = _tri_synergy_from_Hw(_peak_cap_zero_phase_fft(H, floor_mult=0.5), lags=lags)
    v_res = _tri_synergy_from_Hw(_peak_cap_zero_phase_fft(R, floor_mult=0.5), lags=lags)
    return float(min(v_raw, v_res))



# =============================================================================
# SECTION 3B: PURE-MATH G27 FRINGE-PHYSICS GEARS (O(N)-INV, S_N-INV, T-ODD, Z2-EVEN)
# =============================================================================
def _g27_dyadic_smooth(H: np.ndarray, s: int) -> np.ndarray:
    if s <= 1:
        return H
    T, N = H.shape
    w = 2 * s + 1
    if T < w + 6:
        return H
    cs = np.vstack([np.zeros((1, N)), np.cumsum(H, axis=0)])
    return (cs[w:] - cs[:-w]) / float(w)


def gear_G27A_cartan_torsion(H: np.ndarray) -> float:
    """G27A (T=ODD, Z2=EVEN, P=EVEN, S_N=INV, O(N)=INV): Dyadic Cartan-Frenet 3-Form Torsion Flux."""
    if H.shape[1] < 3:
        return 0.0
    eps = 1e-12
    total, n_s = 0.0, 0
    for s in (1, 2, 4, 8):
        Y = _g27_dyadic_smooth(H, s)
        if Y.shape[0] < 24:
            continue
        v = 0.5 * (Y[3:-1] - Y[1:-3])
        a = Y[3:-1] - 2.0 * Y[2:-2] + Y[1:-3]
        j = 0.5 * (Y[4:] - 2.0 * Y[3:-1] + 2.0 * Y[1:-3] - Y[:-4])
        vv = np.sum(v * v, axis=1)
        aa = np.sum(a * a, axis=1)
        jj = np.sum(j * j, axis=1)
        va = np.sum(v * a, axis=1)
        vj = np.sum(v * j, axis=1)
        aj = np.sum(a * j, axis=1)
        detG = np.maximum(0.0, vv * (aa * jj - aj * aj) - va * (va * jj - aj * vj) + vj * (va * aj - aa * vj))
        phi3 = detG / (vv * aa * jj + eps)
        kappa = va / (np.sqrt(vv * aa) + eps)
        power_flux = float(np.mean(phi3 * kappa))
        pomeau, n_k = 0.0, 0
        for k in (1, 2, 4):
            if len(phi3) > k + 4:
                p0, p1 = phi3[:-k], phi3[k:]
                pomeau += float(np.mean(p0 * p1 * (p1 - p0)))
                n_k += 1
        total += power_flux + 4.0 * (pomeau / max(1, n_k))
        n_s += 1
    return float(total / max(1, n_s))


def gear_G27D_nonabelian_holonomy(H: np.ndarray) -> float:
    """G27D (T=ODD, Z2=EVEN, P=EVEN, S_N=INV, O(N)=INV): Non-Abelian so(N) Current Holonomy Tr(A1 A2 A3)."""
    if H.shape[1] < 3:
        return 0.0
    eps = 1e-12
    Hc = H - np.mean(H, axis=0, keepdims=True)
    T, N = Hc.shape
    def skew_cov(X, k):
        C = (X[:-k].T @ X[k:]) / float(X.shape[0] - k)
        return C - C.T
    var_scale = float(np.mean(np.sum(Hc * Hc, axis=1)) / float(N)) + eps
    total, n_t = 0.0, 0
    for (k1, k2, k3) in ((1, 2, 4), (2, 4, 8), (4, 8, 16), (1, 3, 6)):
        if T <= k3 + 8:
            continue
        A1, A2, A3 = skew_cov(Hc, k1), skew_cov(Hc, k2), skew_cov(Hc, k3)
        total += float(np.trace(A1 @ A2 @ A3)) / (var_scale ** 3)
        n_t += 1
    return float(total / max(1, n_t))


def gear_G27E_commutator_current(H: np.ndarray) -> float:
    """G27E (T=ODD, Z2=EVEN, P=EVEN, S_N=INV, O(N)=INV): Symmetric-Commutator Current Tr([C_rr, C_vv] A_rv)."""
    if H.shape[1] < 2:
        return 0.0
    eps = 1e-12
    Hc = H - np.mean(H, axis=0, keepdims=True)
    total, n_s = 0.0, 0
    for s in (1, 2, 4, 8):
        Y = _g27_dyadic_smooth(Hc, s)
        if Y.shape[0] < 16:
            continue
        r = Y[1:-1]
        v = 0.5 * (Y[2:] - Y[:-2])
        T = float(r.shape[0])
        S1 = (r.T @ r) / T
        S2 = (v.T @ v) / T
        Crv = (r.T @ v) / T
        A = Crv - Crv.T
        comm = S1 @ S2 - S2 @ S1
        denom = np.linalg.norm(S1, "fro") * np.linalg.norm(S2, "fro") * np.sqrt(np.trace(S1) * np.trace(S2)) + eps
        total += float(np.trace(comm @ A)) / denom
        n_s += 1
    return float(total / max(1, n_s))

# =============================================================================
# SECTION 4: FULL-CLOCK SYM104 / SN_INV_84 + QUAD-RADAR + 6-REGIME COMPASS
#            + ZERO-RNG BLIND EVENT HORIZON SCANNER
# =============================================================================
SYM26_NAMES = [
    "G11_PoyntingHelicity",
    "G12_SmoothOddPomeau",
    "G13_SobolevH1_Shock",
    "G14_Compact2Scale_KPZ",
    "G15_OpenCascade",
    "G16_GlobalPoynting",
    "G17_KineticPotential",
    "G18_LeverageFlux",
    "G19_LogEnergyPomeau",
    "G20_AccelSqVel",
    "G21_CrossChEnergyFlux",
    "G22_CollectivePomeau",
    "G23_CircBurstPomeau",
    "G24_VortexStretchFlux",
    "G25_MacroRGPomeau",
    "G26_MacroKineticPot",
    "G28_CollectiveChirpFlux",
    "G29_SpatialDispArrow",
    "G30_MacroEnergyArrow",
    "G34_MacroEnergySlope",
    "G35_MacroCrossEnergyFlux",
    "G36_SmoothedEnergySlope",
    "G38_HarmonicCoincFlux",
    "G40_EnergyImagBispectrum",
    "G44d_TaperedCohWigner",
    "G47_SpectralBandCascade",
    "G27A_CartanTorsion",
    "G27D_NonAbelianHolonomy",
    "G27E_CommutatorCurrent",
]

SYM29_NAMES = SYM26_NAMES
SYM116_LABELS = (
    [f"ORG|{n}" for n in SYM29_NAMES]
    + [f"DATA_R1|{n}" for n in SYM29_NAMES]
    + [f"LOCK|{n}" for n in SYM29_NAMES]
    + [f"SLIP|{n}" for n in SYM29_NAMES]
)
SYM104_LABELS = SYM116_LABELS

SN_INV_IDX = [1] + list(range(6, 29))
SN_INV_96 = [base + i for base in (0, 29, 58, 87) for i in SN_INV_IDX]
SN_INV_84 = SN_INV_96
SYM_CORE_116 = list(range(116))
SYM_CORE_104 = SYM_CORE_116

# Backwards-compatible aliases
SYM25_NAMES = SYM26_NAMES[:25]
SYM100_LABELS = SYM104_LABELS
SN_INV_80 = SN_INV_84
SYM_CORE_100 = SYM_CORE_104


def eval_26_gears_raw(Z: np.ndarray, H: np.ndarray, H_iso: np.ndarray = None) -> np.ndarray:
    Hi = H if H_iso is None else H_iso
    return np.array([
        gear_G11_poynting_helicity(Z),
        gear_G12_smooth_odd_pomeau(Z),
        gear_G13_sobolev_h1_shock(H),
        gear_G14_compact_2scale_kpz(H),
        gear_G15_open_cascade(Z),
        gear_G16_global_poynting(H),
        gear_G17_kinetic_potential(H),
        gear_G18_leverage_flux(H),
        gear_G19_log_energy_pomeau(H),
        gear_G20_accel_sq_vel(H),
        gear_G21_cross_channel_energy_flux(H),
        gear_G22_collective_field_pomeau(H),
        gear_G23_circulation_burst_pomeau(H),
        gear_G24_vortex_stretch_flux(H),
        gear_G25_macro_rg_pomeau(H),
        gear_G26_macro_kinetic_potential(H),
        gear_G28_collective_chirp_flux(H),
        gear_G29_spatial_dispersion_arrow(H),
        gear_G30_macro_energy_arrow(H),
        gear_G34_macro_energy_slope(H),
        gear_G35_macro_cross_energy_flux(H),
        gear_G36_smoothed_energy_slope(H),
        gear_G38_harmonic_coinc_flux(H),
        gear_G40_energy_imag_bispectrum(H),
        gear_G44d_tapered_coherent_wigner(H),
        gear_G47_spectral_band_cascade(H),
        gear_G27A_cartan_torsion(Hi),
        gear_G27D_nonabelian_holonomy(Hi),
        gear_G27E_commutator_current(Hi),
    ], dtype=np.float64)


def eval_sym104_v60(X: np.ndarray) -> np.ndarray:
    """Evaluate all 26 Pure Symmetry-Cube Gears x 4 Coin Faces = 104 pure T-odd channels."""
    X = ensure_2d_teven(X)
    if X.ndim != 2 or X.shape[1] < 2:
        raise ValueError(f"Expected 2D array (T, N>=2), got {X.shape}")
    Z = prep_unit_channels(X)
    H = prep_global_smooth(X)
    H_iso = prep_isotropic_on(X)
    org = eval_26_gears_raw(Z, H, H_iso)
    W_z = raw_local_attn(Z)
    W_h = raw_local_attn(H)
    W_iso = raw_local_attn(H_iso)
    r1 = eval_26_gears_raw(W_z @ Z, W_h @ H, W_iso @ H_iso)
    lock = 0.5 * (org + r1)
    slip = 0.5 * (org - r1)
    return np.nan_to_num(np.concatenate([org, r1, lock, slip]), nan=0.0, posinf=0.0, neginf=0.0)


eval_sym116_v604 = eval_sym104_v60
eval_sym116_v605 = eval_sym104_v60
eval_sym116_v606 = eval_sym104_v60
eval_sym104_v53 = eval_sym104_v60
eval_sym100_v52 = eval_sym104_v60


def wilcoxon_z(vals: np.ndarray) -> float:
    nz = vals[np.abs(vals) > 1e-15]
    if len(nz) < 4:
        return 0.0
    try:
        _, p = stats.wilcoxon(nz)
        z = float(stats.norm.isf(max(float(p) / 2.0, 1e-15)))
        return float(np.sign(np.median(nz)) * z)
    except Exception:
        return 0.0


def check_data_health(X: np.ndarray) -> str:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    fin = 100.0 * float(np.mean(np.isfinite(X)))
    dead = int(np.sum(np.nanstd(X, axis=0) < 1e-12))
    return f"shape={X.shape} finite={fin:.1f}% dead_cols={dead}"


def analyze_pool_v60(D: np.ndarray, idxs, labels):
    n = len(D)
    sub = D[:, idxs]
    means = np.mean(sub, axis=0)
    stds = np.std(sub, axis=0, ddof=1) + 1e-12
    ds = means / stds
    bi = int(np.argmax(np.abs(ds)))
    bd = float(ds[bi])
    col = sub[:, bi]
    pos = int(np.sum(col > 0))
    neg = int(np.sum(col < 0))
    best_sc = max(pos, neg)
    best_p = float(stats.binomtest(best_sc, n, 0.5, alternative="two-sided").pvalue)
    wz = wilcoxon_z(col)
    if abs(bd) >= 1.5 and best_sc >= n - 1 and best_p < 0.005:
        tag = "SEEN"
    elif abs(bd) >= 0.9 and best_p < 0.01:
        tag = "REAL*"
    elif abs(bd) >= 0.6 and best_p < 0.05:
        tag = "WEAK"
    else:
        tag = "MISS"
    return {
        "tag": tag, "bd": bd, "wz": wz, "best_sc": best_sc,
        "best_p": best_p, "best_lbl": labels[idxs[bi]],
    }


analyze_pool_v53 = analyze_pool_v60
analyze_pool_v52 = analyze_pool_v60


def _eval_radar_stats(vals: np.ndarray, is_control: bool):
    n = len(vals)
    d = float(np.mean(vals)) / (float(np.std(vals, ddof=1)) + 1e-12)
    k = int(np.sum(vals > 0))
    p = float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue)
    try:
        _, wp = stats.wilcoxon(vals, alternative="greater")
    except Exception:
        wp = 1.0
    phys = "SEEN" if (d >= 1.5 and k >= n - 1 and p < 0.005) else ("REAL*" if (d >= 0.9 and p < 0.01) else "GHOST")
    if is_control:
        disp = "CLEAN" if (d < 1.2 or p > 0.01) else "FP!!!"
    else:
        disp = "SEEN " if phys == "SEEN" else ("REAL*" if phys == "REAL*" else "GHOST")
    return {"verdict": disp.strip(), "disp": disp, "phys": phys, "d": d, "w_p": float(wp), "k": k, "p": p}


def classify_phase_regime(
    sn_tag: str,
    gr_tag: str,
    gr_d: float = 0.0,
    er_tag: str = "GHOST",
    tri_tag: str = "GHOST",
    tri_innov_tag: str = "GHOST",
    g47_d: float = 0.0,
    er_d: float = 0.0,
) -> str:
    """6-Regime Universal Phase Compass (pure deterministic readout of SN_Inv_84 + Quad-Radar + G47)."""
    sn_on = sn_tag.strip() in ("SEEN", "REAL*")
    gr_on = gr_tag.strip() in ("SEEN", "REAL*")
    er_on = er_tag.strip() in ("SEEN", "REAL*")
    tri_on = tri_tag.strip() in ("SEEN", "REAL*")
    tin_on = tri_innov_tag.strip() in ("SEEN", "REAL*")

    cascade_note = ""
    if g47_d >= 1.5:
        cascade_note = " [DIRECT CASCADE Low->High]"
    elif g47_d <= -1.5:
        cascade_note = " [INVERSE CASCADE High->Low]"

    if not (sn_on or gr_on or er_on or tri_on or tin_on):
        return "EQUILIBRIUM / TIME-REVERSIBLE (sigma ~ 0, L_z^2 ~ 0)"
    if (not tri_on) and (not tin_on) and gr_on and (
        ((not sn_on) and gr_d >= 20.0) or (gr_d >= 15.0 and er_d >= 50.0)
    ):
        return "CRYSTALLINE / LOSSLESS PERIODIC WAVE (saturated circulation, zero innovation)"
    if (not sn_on) and tin_on and (not er_on):
        return "IRREDUCIBLE 3-BODY SYNERGISTIC CHAOS (linear-free XOR arrow)"
    if (not sn_on) and (gr_on or er_on or tri_on):
        return "CONSERVED HAMILTONIAN CIRCULATION / 3-WAVE TRIAD (sigma ~ 0, wave-carried)"
    if sn_on and (gr_on or er_on or tri_on or tin_on):
        if er_on and (tri_on or tin_on):
            return f"EDGE OF CHAOS / DRIVEN COMPLEX COMPUTATION{cascade_note}"
        return f"DRIVEN-DISSIPATIVE VORTICAL TURBULENCE / INSPIRAL{cascade_note}"
    return f"PURE DISSIPATIVE ARROW OF TIME (sigma > 0, L_z^2 ~ 0){cascade_note}"


def classify_phase_plane(sn_tag: str, gr_tag: str, er_tag: str = "GHOST", tri_tag: str = "GHOST") -> str:
    return classify_phase_regime(sn_tag, gr_tag, 0.0, er_tag, tri_tag, "GHOST", 0.0)


def watchmaker_v60_core_audit(name: str, blocks, is_control: bool = False, verbose: bool = True):
    """Full-Clock Watchmaker v6.0 Audit: SN_Inv_84 + Sym104 + Quad-Radar Suite + 6-Regime Phase Compass."""
    clean_blocks = []
    for X in blocks:
        X = ensure_2d_teven(X)
        if X.shape[0] < 40:
            continue
        if not np.all(np.isfinite(X)):
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        clean_blocks.append(X)
    n = len(clean_blocks)
    if n < 4:
        raise ValueError(f"Need at least 4 valid blocks (T>=40), got {n}")

    D = np.asarray([eval_sym104_v60(X) - eval_sym104_v60(X[::-1]) for X in clean_blocks])
    c84 = analyze_pool_v60(D, SN_INV_84, SYM104_LABELS)
    c104 = analyze_pool_v60(D, SYM_CORE_104, SYM104_LABELS)
    sn_bulk_idx = [idx for idx in SN_INV_84 if not SYM104_LABELS[idx].startswith("SLIP|")]
    c63_bulk = analyze_pool_v60(D, sn_bulk_idx, SYM104_LABELS)
    slip_only_anomaly = (c84["tag"] == "SEEN") and (c63_bulk["tag"] in ("MISS", "WEAK"))
    g47_col = D[:, 25]
    g47_d = float(np.mean(g47_col)) / (float(np.std(g47_col, ddof=1)) + 1e-12)

    gr = _eval_radar_stats(np.asarray([probe_graph_radar_v52(X) for X in clean_blocks]), is_control)
    er = _eval_radar_stats(np.asarray([probe_energy_radar_v53(X) for X in clean_blocks]), is_control)
    tri = _eval_radar_stats(np.asarray([probe_tri_synergy_radar_v53(X) for X in clean_blocks]), is_control)
    tin = _eval_radar_stats(np.asarray([probe_tri_innov_radar_v60(X) for X in clean_blocks]), is_control)

    def fmt_tag(t):
        if is_control:
            return "CLEAN" if t in ("MISS", "WEAK") else f"FP:{t}"
        return "GHOST" if t == "MISS" else t

    s84_tag, s104_tag = fmt_tag(c84["tag"]), fmt_tag(c104["tag"])
    regime = classify_phase_regime(c84["tag"], gr["phys"], gr["d"], er["phys"], tri["phys"], tin["phys"], g47_d, er["d"])
    health = check_data_health(clean_blocks[0])

    if verbose:
        print(f"\n  [{name}] (n={n})")
        print(f"    SN_Inv_84   : [{s84_tag:5s}] d={c84['bd']:+6.2f} (W_Z={c84['wz']:+.2f}) | Sign={c84['best_sc']:2d}/{n:2d} (p={c84['best_p']:.5f}) | {c84['best_lbl']}")
        print(f"    Sym104      : [{s104_tag:5s}] d={c104['bd']:+6.2f} (W_Z={c104['wz']:+.2f}) | Sign={c104['best_sc']:2d}/{n:2d} (p={c104['best_p']:.5f}) | {c104['best_lbl']}")
        print(f"    GraphRadar  : [{gr['disp']:5s}] d={gr['d']:+6.2f} (W_p={gr['w_p']:.5f}) | Pos ={gr['k']:2d}/{n:2d} (p={gr['p']:.5f}) | Phi_Graph_v3.4_DualPeakCap")
        print(f"    EnergyRadar : [{er['disp']:5s}] d={er['d']:+6.2f} (W_p={er['w_p']:.5f}) | Pos ={er['k']:2d}/{n:2d} (p={er['p']:.5f}) | Phi_EnergyRadar")
        print(f"    TriSynergy  : [{tri['disp']:5s}] d={tri['d']:+6.2f} (W_p={tri['w_p']:.5f}) | Pos ={tri['k']:2d}/{n:2d} (p={tri['p']:.5f}) | Phi_TriSynergyRadar")
        print(f"    TriInnov    : [{tin['disp']:5s}] d={tin['d']:+6.2f} (W_p={tin['w_p']:.5f}) | Pos ={tin['k']:2d}/{n:2d} (p={tin['p']:.5f}) | Phi_TriInnovRadar_SymLinRes")
        print(f"    PhaseCompass: {regime}")
        slip_note = " | [SLIP-ONLY LOCAL ANOMALY HALO]" if slip_only_anomaly else ""
        print(f"    Health      : {health}{slip_note}")

    return {
        "n": n,
        "sn_inv_84": {"verdict": s84_tag.strip(), "d": c84["bd"], "w_z": c84["wz"], "k": c84["best_sc"], "p": c84["best_p"], "ch": c84["best_lbl"]},
        "sym104": {"verdict": s104_tag.strip(), "d": c104["bd"], "w_z": c104["wz"], "k": c104["best_sc"], "p": c104["best_p"], "ch": c104["best_lbl"]},
        "g47_d": g47_d,
        "graph_radar": gr,
        "energy_radar": er,
        "tri_synergy": tri,
        "tri_innov": tin,
        "phase_regime": regime,
        "phase_plane": regime,
        "slip_only_anomaly": slip_only_anomaly,
        "health": health,
    }


watchmaker_v53_core_audit = watchmaker_v60_core_audit
watchmaker_v52_core_audit = watchmaker_v60_core_audit


def _robust_mad_z(arr: np.ndarray, two_sided: bool = False) -> np.ndarray:
    med = float(np.median(arr))
    dev = arr - med
    mad_s = float(np.median(np.abs(dev))) * 1.4826
    rms_s = float(np.sqrt(np.mean(dev * dev)))
    scale = float(np.hypot(mad_s, 0.25 * rms_s)) + 1e-12
    z = dev / scale
    return np.abs(z) if two_sided else z


def whole_clock_self_scale(X: np.ndarray, n_sub: int = 5, idxs=SN_INV_96) -> np.ndarray:
    """
    Watchmaker G_SelfScale (Zero-Parameter, Zero-RNG, Strictly T-EVEN, S_N-INV):
    Looks INSIDE a single baseline recording X (T, N) using a symmetric grid of `n_sub`
    overlapping sub-windows of length L = floor(2*T/3), evaluates the whole clock on each,
    and rescales their RMS-MAD spread by sqrt(L/T) to estimate full-window fluctuation scale
    even when M_base = 1.
    """
    X2 = ensure_2d_teven(X)
    T = len(X2)
    if T < 60:
        return np.zeros(len(idxs) if idxs is not None else 116, dtype=np.float64)
    L = max(40, (2 * T) // 3)
    if (T - L) % 2 == 1 and L > 40:
        L -= 1
    starts = np.round(np.linspace(0, T - L, n_sub)).astype(int)
    D_sub = np.array([eval_sym104_v60(X2[s : s + L]) for s in starts], dtype=np.float64)
    if idxs is not None:
        D_sub = D_sub[:, idxs]
    D_sub = np.nan_to_num(D_sub, nan=0.0, posinf=0.0, neginf=0.0)
    med = np.median(D_sub, axis=0)
    dev = D_sub - med
    mad_s = np.median(np.abs(dev), axis=0) * 1.4826
    rms_s = np.sqrt(np.mean(dev * dev, axis=0))
    return np.hypot(mad_s, 0.25 * rms_s) * np.sqrt(float(L) / float(T))


def _coin_face_slip_scale(D_full_116: np.ndarray) -> np.ndarray:
    """Zero-extra-cost Coin-Face |SLIP| = 0.5*|ORG - DATA_R1| fluctuation floor across SN_Inv_96."""
    B = np.nan_to_num(np.atleast_2d(np.asarray(D_full_116, dtype=np.float64)), nan=0.0, posinf=0.0, neginf=0.0)
    slip_vals = np.abs(B[:, [87 + g for g in SN_INV_IDX]])
    slip_gear = np.sqrt(np.mean(slip_vals ** 2, axis=0))
    return np.tile(slip_gear, 4)


def _face6_gear_triplets():
    """Precompute (ORG, DATA_R1, LOCK) index triplets inside SN_INV_96 for the 24 S_N-invariant gears."""
    sn_labels = [SYM104_LABELS[i] for i in SN_INV_96]
    names, triplets = [], []
    seen = set()
    for lbl in sn_labels:
        g = lbl.split("|", 1)[1]
        if g not in seen:
            seen.add(g)
            names.append(g)
            triplets.append((
                sn_labels.index("ORG|" + g),
                sn_labels.index("DATA_R1|" + g),
                sn_labels.index("LOCK|" + g),
            ))
    return names, triplets


_FACE6_GEAR_NAMES, _FACE6_TRIPLETS = _face6_gear_triplets()


def _face6_coherent_breakout(Z_96: np.ndarray):
    """
    Face 6 (Escapement) 3-face sign-locked coherent breakout across (ORG, DATA_R1, LOCK).
    Strictly T-even (on T-odd z), S_N-invariant, zero weights, zero RNG.
    Rejects single-face outlier glitches while preserving real symmetry-sector breakouts.
    """
    Z = np.atleast_2d(np.asarray(Z_96, dtype=np.float64))
    K = len(Z)
    coh_l4 = np.zeros(K, dtype=np.float64)
    coh_arcsinh = np.zeros(K, dtype=np.float64)
    coh_max = np.zeros(K, dtype=np.float64)
    coh_gears = []
    n_g = len(_FACE6_TRIPLETS)
    for j in range(K):
        z = Z[j]
        c_arr = np.zeros(n_g, dtype=np.float64)
        for k, (io, ir, il) in enumerate(_FACE6_TRIPLETS):
            vo, vr, vl = z[io], z[ir], z[il]
            if (vo > 0.0 and vr > 0.0 and vl > 0.0) or (vo < 0.0 and vr < 0.0 and vl < 0.0):
                c_arr[k] = min(abs(vo), abs(vr), abs(vl))
        coh_l4[j] = float(np.mean(c_arr ** 4) ** 0.25)
        coh_arcsinh[j] = float(np.mean(np.arcsinh(c_arr)))
        bk = int(np.argmax(c_arr))
        coh_max[j] = float(c_arr[bk])
        coh_gears.append(_FACE6_GEAR_NAMES[bk])
    return coh_l4, coh_arcsinh, coh_max, coh_gears


def _face6_subclock_breathing(base_scs: np.ndarray, query_scs: np.ndarray) -> np.ndarray:
    """
    Face 6 (Escapement) sub-clock breathing ratio (strictly T-even, S_N-invariant):
      breath_bulk = exp(median(log(sc_q / ref_sc)))
    Tracks medium memory / dissipation: < 1.0 signals over-damping / numerical viscosity,
    > 1.0 signals critical slowing down / autocorrelation buildup (glitch-immune).
    """
    ref_sc = np.median(np.atleast_2d(base_scs), axis=0) + 1e-12
    Q_sc = np.atleast_2d(query_scs)
    return np.array([
        float(np.exp(np.median(np.log((Q_sc[j] + 1e-12) / ref_sc))))
        for j in range(len(Q_sc))
    ], dtype=np.float64)


def _face6_signed_triplet(v_org: float, v_r1: float) -> float:
    """3-coin-face (ORG, R1, LOCK) signed consensus operator (zero weights, zero RNG)."""
    v_lock = 0.5 * (v_org + v_r1)
    if v_org > 0.0 and v_r1 > 0.0 and v_lock > 0.0:
        return float(min(v_org, v_r1, v_lock))
    if v_org < 0.0 and v_r1 < 0.0 and v_lock < 0.0:
        return float(-min(-v_org, -v_r1, -v_lock))
    return 0.0


def _face6_peakcap_norm(H: np.ndarray, fm: float) -> np.ndarray:
    Hw = _peak_cap_zero_phase_fft(H, floor_mult=fm)
    return (Hw - np.mean(Hw, axis=0, keepdims=True)) / (np.std(Hw, axis=0, keepdims=True) + 1e-12)


def _face6_circ_mats(Hs: np.ndarray, K_max: int = 4):
    """Antisymmetric lag-k circulation matrices A_k = 0.5*(C_k - C_k^T), strictly T-odd & S_N-equiv."""
    T, _ = Hs.shape
    K = min(K_max, max(1, T // 16))
    Hc = Hs - np.mean(Hs, axis=0, keepdims=True)
    mats = []
    for k in range(1, K + 1):
        C = (Hc[:-k].T @ Hc[k:]) / float(T - k)
        mats.append(0.5 * (C - C.T))
    return mats


def _face6_frob_cos_list(mats_a, mats_b) -> float:
    vals = []
    for a, b in zip(mats_a, mats_b):
        den = (float(np.linalg.norm(a, "fro")) * float(np.linalg.norm(b, "fro"))) + 1e-12
        vals.append(float(np.sum(a * b)) / den)
    return float(np.mean(vals)) if vals else 0.0


def probe_spatial_escapement_v80(X: np.ndarray, K_max: int = 4) -> dict:
    """
    Face 6 Spatial Escapement (v8.0 Triad Meridian Edition):
      Unites Quad-Radar's antisymmetric directed-flow geometry with Face 6's 3-coin-face
      (ORG, R1 = W_h @ H, LOCK) consensus AND Soren's exact T-even two-sided linear residual.
      - spatial_coh   : 3-coin-face dual-peak-cap directed circulation coherence in [-1, 1]
                        (catches directed cascades & pre-blackout network fracture; 50-sig glitch immune)
      - spatial_innov : 3-coin-face linear-free directed innovation coherence in [-1, 1]
                        (silences deterministic phase-shifted linear wave trains while keeping nonlinear cascades)
      - spatial_org   : raw ORG-face GraphRadar score
    Returns None for fields when raw X is 1D (N < 2, where spatial network circulation is undefined)
    or too short (T < 40 for spatial_coh, T < 68 for spatial_innov).
    Strictly T-EVEN, Z2-EVEN, S_N-INV to machine precision (~1e-16). Zero weights, zero RNG.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] < 2 or X_arr.shape[0] < 40:
        return {"spatial_coh": None, "spatial_innov": None, "spatial_org": None}
    if not np.all(np.isfinite(X_arr)):
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
    H = prep_global_smooth(X_arr)
    Hr = raw_local_attn(H) @ H

    def _gr_h(Hin: np.ndarray) -> float:
        sc = []
        for fm in (0.25, 1.0):
            sc.append(_split_half_frob_cos(_face6_peakcap_norm(Hin, fm), K_max=K_max))
        return float(min(sc[0], sc[1]))

    gr_org = _gr_h(H)
    gr_r1 = _gr_h(Hr)
    spatial_coh = _face6_signed_triplet(gr_org, gr_r1)

    if H.shape[0] >= 68:
        R = _sym_two_sided_linear_residual(H, lags=(1, 2), ridge=0.05)
        Rr = _sym_two_sided_linear_residual(Hr, lags=(1, 2), ridge=0.05)
        in_org = min(gr_org, _gr_h(R))
        in_r1 = min(gr_r1, _gr_h(Rr))
        spatial_innov = _face6_signed_triplet(in_org, in_r1)
    else:
        spatial_innov = None

    return {
        "spatial_coh": float(spatial_coh),
        "spatial_innov": None if spatial_innov is None else float(spatial_innov),
        "spatial_org": float(gr_org),
    }


def probe_flow_alignment_v80(base_recordings, query_recording: np.ndarray, K_max: int = 4):
    """
    Face 6 Cross-Window Directed-Flow Alignment (v8.0 Triad Meridian Edition):
      Computes the 3-coin-face (ORG, R1, LOCK) signed Frobenius cosine <A_bar(B), A(Q)>_F
      between baseline antisymmetric circulation tensors and query circulation tensor.
        +1.0 = persistent same-direction network flow
         0.0 = fractured / uncorrelated flow
        -1.0 = reversed / backflow network direction
      Zero shared-baseline subtraction bias, zero weights, zero RNG.
      Strictly T-EVEN, Z2-EVEN, S_N-INV to machine precision (~1e-16).
      Returns None if inputs are 1D (N < 2), T < 40, or channel counts differ.
    """
    if base_recordings is None or len(base_recordings) == 0:
        return None
    Xq = np.asarray(query_recording, dtype=np.float64)
    if Xq.ndim != 2 or Xq.shape[1] < 2 or Xq.shape[0] < 40:
        return None
    N = Xq.shape[1]
    Hb_list = []
    for b in base_recordings:
        Xb = np.asarray(b, dtype=np.float64)
        if Xb.ndim != 2 or Xb.shape[1] != N or Xb.shape[0] < 40:
            return None
        if not np.all(np.isfinite(Xb)):
            Xb = np.nan_to_num(Xb, nan=0.0, posinf=0.0, neginf=0.0)
        Hb_list.append(prep_global_smooth(Xb))
    if not np.all(np.isfinite(Xq)):
        Xq = np.nan_to_num(Xq, nan=0.0, posinf=0.0, neginf=0.0)
    Hq = prep_global_smooth(Xq)
    Hbr_list = [raw_local_attn(Hb) @ Hb for Hb in Hb_list]
    Hqr = raw_local_attn(Hq) @ Hq

    def _align_face(Hb_l, Hq_f) -> float:
        vals = []
        for fm in (0.25, 1.0):
            mq = _face6_circ_mats(_face6_peakcap_norm(Hq_f, fm), K_max=K_max)
            mb_acc = None
            for Hb in Hb_l:
                mb = _face6_circ_mats(_face6_peakcap_norm(Hb, fm), K_max=K_max)
                mb_n = [m / (float(np.linalg.norm(m, "fro")) + 1e-12) for m in mb]
                mb_acc = mb_n if mb_acc is None else [a + b for a, b in zip(mb_acc, mb_n)]
            vals.append(_face6_frob_cos_list(mb_acc, mq))
        return float(np.mean(vals))

    return float(_face6_signed_triplet(_align_face(Hb_list, Hq), _align_face(Hbr_list, Hqr)))


# =============================================================================
# v8.1-DEV: EXACT T-EQUIVARIANT RG COARSE-GRAINING + 3-BAND DYADIC SPATIAL & ENERGY PRISMS
# =============================================================================
def rg_coarse_grain_teven(X: np.ndarray, factor: int = 2) -> np.ndarray:
    """
    Strictly T-EQUIVARIANT (0.00e+00 on RG2), Z2-ODD, S_N-EQUIVARIANT Renormalization-Group
    decimation by `factor`. Symmetrically handles both even and odd lengths T so
    reverse(RG(X)) == RG(reverse(X)) to machine precision!
    """
    X_arr = np.asarray(X, dtype=np.float64)
    T = X_arr.shape[0]
    if factor <= 1 or T < factor * 2:
        return X_arr
    rem = T % factor
    if rem == 0:
        Xc = X_arr
    elif rem % 2 == 0:
        pad = rem // 2
        Xc = X_arr[pad : T - pad]
    else:
        L = T - rem
        pad_lo = rem // 2
        pad_hi = rem - pad_lo
        Xc = 0.5 * (X_arr[pad_lo : pad_lo + L] + X_arr[pad_hi : pad_hi + L])
    new_shape = (Xc.shape[0] // factor, factor) + Xc.shape[1:]
    return np.mean(Xc.reshape(new_shape), axis=1)


def _face6_split_half_octave(Hs: np.ndarray, lags):
    T, N = Hs.shape
    if N < 2:
        return None
    valid = [k for k in lags if k < (T // 2 - max(2 * k, T // 8) // 2) - 4]
    if not valid:
        return None
    max_k = max(valid)
    gap = max(2 * max_k, T // 8)
    n_half = T // 2 - gap // 2
    if n_half <= max_k + 4:
        return None
    H1 = Hs[:n_half] - np.mean(Hs[:n_half], axis=0, keepdims=True)
    H2 = Hs[T - n_half :] - np.mean(Hs[T - n_half :], axis=0, keepdims=True)
    vals = []
    for k in valid:
        C1 = (H1[:-k].T @ H1[k:]) / float(n_half - k)
        C2 = (H2[:-k].T @ H2[k:]) / float(n_half - k)
        A1 = 0.5 * (C1 - C1.T)
        A2 = 0.5 * (C2 - C2.T)
        den = (float(np.linalg.norm(A1, "fro")) * float(np.linalg.norm(A2, "fro"))) + 1e-12
        vals.append(float(np.sum(A1 * A2)) / den)
    return float(np.mean(vals)) if vals else None


def _face6_circ_mats_lags(Hs: np.ndarray, lags):
    T, _ = Hs.shape
    Hc = Hs - np.mean(Hs, axis=0, keepdims=True)
    mats = []
    for k in lags:
        if k < T - 4:
            C = (Hc[:-k].T @ Hc[k:]) / float(T - k)
            mats.append(0.5 * (C - C.T))
    return mats


def _face6_log_energy_envelope_teven(H: np.ndarray) -> np.ndarray:
    """Strictly T-EVEN, Z2-EVEN, S_N-EQUIV smoothed log-energy envelope."""
    T, _ = H.shape
    E = np.log(H * H + 0.05)
    freqs = np.fft.rfftfreq(T)
    W_lp = np.exp(-0.5 * (freqs / 0.10) ** 2)[:, None]
    Es = np.fft.irfft(np.fft.rfft(E - np.mean(E, axis=0, keepdims=True), axis=0) * W_lp, n=T, axis=0)
    return (Es - np.mean(Es, axis=0, keepdims=True)) / (np.std(Es, axis=0, keepdims=True) + 1e-12)


_FACE6_DYADIC_OCTAVES = ((1, 2), (4, 8), (16, 32))


def probe_dyadic_spatial_prism_v81(X: np.ndarray) -> dict:
    """
    3-Band Dyadic Spatial Prism (pure powers of 2: (1,2), (4,8), (16,32)):
      3-coin-face (ORG, R1, LOCK) signed consensus of dual-peak-cap directed circulation per octave.
      Strictly T-EVEN, Z2-EVEN, S_N-INV to machine precision (~1e-16). Returns None fields on 1D / T < 40.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] < 2 or X_arr.shape[0] < 40:
        return {"oct0": None, "oct1": None, "oct2": None, "ms_mean": None, "lag_tilt": None}
    if not np.all(np.isfinite(X_arr)):
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
    H = prep_global_smooth(X_arr)
    Hr = raw_local_attn(H) @ H

    def _oct(lags):
        def _one(Hin):
            sc = []
            for fm in (0.25, 1.0):
                v = _face6_split_half_octave(_face6_peakcap_norm(Hin, fm), lags)
                if v is None:
                    return None
                sc.append(v)
            return float(min(sc[0], sc[1]))
        vo = _one(H)
        if vo is None:
            return None
        vr = _one(Hr)
        if vr is None:
            return None
        return float(_face6_signed_triplet(vo, vr))

    o0, o1, o2 = (_oct(lags) for lags in _FACE6_DYADIC_OCTAVES)
    active = [v for v in (o0, o1, o2) if v is not None]
    return {
        "oct0": o0,
        "oct1": o1,
        "oct2": o2,
        "ms_mean": float(np.mean(active)) if active else None,
        "lag_tilt": float(active[-1] - active[0]) if len(active) >= 2 else None,
    }


def probe_dyadic_flow_alignment_v81(base_recordings, query_recording: np.ndarray) -> dict:
    """3-Band Dyadic Cross-Window Directed-Flow Alignment across (1,2), (4,8), (16,32)."""
    if base_recordings is None or len(base_recordings) == 0:
        return {"fa_oct0": None, "fa_oct1": None, "fa_oct2": None, "fa_mean": None}
    Xq = np.asarray(query_recording, dtype=np.float64)
    if Xq.ndim != 2 or Xq.shape[1] < 2 or Xq.shape[0] < 40:
        return {"fa_oct0": None, "fa_oct1": None, "fa_oct2": None, "fa_mean": None}
    N = Xq.shape[1]
    Hb_l = []
    for b in base_recordings:
        Xb = np.asarray(b, dtype=np.float64)
        if Xb.ndim != 2 or Xb.shape[1] != N or Xb.shape[0] < 40:
            return {"fa_oct0": None, "fa_oct1": None, "fa_oct2": None, "fa_mean": None}
        if not np.all(np.isfinite(Xb)):
            Xb = np.nan_to_num(Xb, nan=0.0, posinf=0.0, neginf=0.0)
        Hb_l.append(prep_global_smooth(Xb))
    if not np.all(np.isfinite(Xq)):
        Xq = np.nan_to_num(Xq, nan=0.0, posinf=0.0, neginf=0.0)
    Hq = prep_global_smooth(Xq)
    Hbr_l = [raw_local_attn(Hb) @ Hb for Hb in Hb_l]
    Hqr = raw_local_attn(Hq) @ Hq

    def _fa(lags):
        def _one(Hbl, Hqf):
            vals = []
            for fm in (0.25, 1.0):
                mq = _face6_circ_mats_lags(_face6_peakcap_norm(Hqf, fm), lags)
                if not mq:
                    return None
                mb_acc = None
                for Hb in Hbl:
                    mb = _face6_circ_mats_lags(_face6_peakcap_norm(Hb, fm), lags)
                    if len(mb) != len(mq):
                        return None
                    mb_n = [m / (float(np.linalg.norm(m, "fro")) + 1e-12) for m in mb]
                    mb_acc = mb_n if mb_acc is None else [a + b for a, b in zip(mb_acc, mb_n)]
                vals.append(_face6_frob_cos_list(mb_acc, mq))
            return float(np.mean(vals))
        vo = _one(Hb_l, Hq)
        if vo is None:
            return None
        vr = _one(Hbr_l, Hqr)
        if vr is None:
            return None
        return float(_face6_signed_triplet(vo, vr))

    f0, f1, f2 = (_fa(lags) for lags in _FACE6_DYADIC_OCTAVES)
    active = [v for v in (f0, f1, f2) if v is not None]
    return {"fa_oct0": f0, "fa_oct1": f1, "fa_oct2": f2, "fa_mean": float(np.mean(active)) if active else None}


def probe_dyadic_energy_prism_v81(X: np.ndarray) -> dict:
    """
    3-Band Dyadic Energy-Envelope Prism across (1,2), (4,8), (16,32):
      Catches random-sign volatility/energy-envelope cascades where signed circulation is identically zero.
      Strictly T-EVEN, Z2-EVEN, S_N-INV (~1e-16). Returns None fields on 1D / T < 64.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] < 2 or X_arr.shape[0] < 64:
        return {"en_oct0": None, "en_oct1": None, "en_oct2": None, "en_ms_mean": None}
    if not np.all(np.isfinite(X_arr)):
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
    H = prep_global_smooth(X_arr)
    Hr = raw_local_attn(H) @ H
    Eo = _face6_log_energy_envelope_teven(H)
    Er = _face6_log_energy_envelope_teven(Hr)

    def _oct(lags):
        vo = _face6_split_half_octave(Eo, lags)
        if vo is None:
            return None
        vr = _face6_split_half_octave(Er, lags)
        if vr is None:
            return None
        return float(_face6_signed_triplet(vo, vr))

    o0, o1, o2 = (_oct(lags) for lags in _FACE6_DYADIC_OCTAVES)
    active = [v for v in (o0, o1, o2) if v is not None]
    return {"en_oct0": o0, "en_oct1": o1, "en_oct2": o2, "en_ms_mean": float(np.mean(active)) if active else None}


def probe_dyadic_energy_flow_alignment_v81(base_recordings, query_recording: np.ndarray) -> dict:
    """
    3-Band Dyadic Cross-Window Energy-Envelope Flow Alignment <A_E(B), A_E(Q)>_F:
      Catches pure random-sign volatility/energy contagion reversals (+1 -> -1) where signed FlowAlign is blind!
      Strictly T-EVEN, Z2-EVEN, S_N-INV (~1e-16). Returns None fields on 1D / T < 64 / channel mismatch.
    """
    if base_recordings is None or len(base_recordings) == 0:
        return {"efa_oct0": None, "efa_oct1": None, "efa_oct2": None, "efa_mean": None}
    Xq = np.asarray(query_recording, dtype=np.float64)
    if Xq.ndim != 2 or Xq.shape[1] < 2 or Xq.shape[0] < 64:
        return {"efa_oct0": None, "efa_oct1": None, "efa_oct2": None, "efa_mean": None}
    N = Xq.shape[1]
    Eb_o, Eb_r = [], []
    for b in base_recordings:
        Xb = np.asarray(b, dtype=np.float64)
        if Xb.ndim != 2 or Xb.shape[1] != N or Xb.shape[0] < 64:
            return {"efa_oct0": None, "efa_oct1": None, "efa_oct2": None, "efa_mean": None}
        if not np.all(np.isfinite(Xb)):
            Xb = np.nan_to_num(Xb, nan=0.0, posinf=0.0, neginf=0.0)
        Hb = prep_global_smooth(Xb)
        Eb_o.append(_face6_log_energy_envelope_teven(Hb))
        Eb_r.append(_face6_log_energy_envelope_teven(raw_local_attn(Hb) @ Hb))
    if not np.all(np.isfinite(Xq)):
        Xq = np.nan_to_num(Xq, nan=0.0, posinf=0.0, neginf=0.0)
    Hq = prep_global_smooth(Xq)
    Eq_o = _face6_log_energy_envelope_teven(Hq)
    Eq_r = _face6_log_energy_envelope_teven(raw_local_attn(Hq) @ Hq)

    def _fa(lags):
        def _one(Ebl, Eqf):
            mq = _face6_circ_mats_lags(Eqf, lags)
            if not mq:
                return None
            mb_acc = None
            for Eb in Ebl:
                mb = _face6_circ_mats_lags(Eb, lags)
                if len(mb) != len(mq):
                    return None
                mb_n = [m / (float(np.linalg.norm(m, "fro")) + 1e-12) for m in mb]
                mb_acc = mb_n if mb_acc is None else [a + b for a, b in zip(mb_acc, mb_n)]
            return _face6_frob_cos_list(mb_acc, mq)
        vo = _one(Eb_o, Eq_o)
        if vo is None:
            return None
        vr = _one(Eb_r, Eq_r)
        if vr is None:
            return None
        return float(_face6_signed_triplet(vo, vr))

    f0, f1, f2 = (_fa(lags) for lags in _FACE6_DYADIC_OCTAVES)
    active = [v for v in (f0, f1, f2) if v is not None]
    return {"efa_oct0": f0, "efa_oct1": f1, "efa_oct2": f2, "efa_mean": float(np.mean(active)) if active else None}


def _face6_tri_split_half_lags(Hw: np.ndarray, lags):
    T, N = Hw.shape
    if N < 3:
        return None
    valid = [k for k in lags if k < (T // 2 - max(2 * k, T // 10) // 2) - 4]
    if not valid:
        return None
    Hs = (Hw - np.mean(Hw, axis=0, keepdims=True)) / (np.std(Hw, axis=0, keepdims=True) + 1e-12)
    gap = max(2 * max(valid), T // 10)
    n_half = T // 2 - gap // 2
    if n_half <= max(valid) + 6:
        return None
    H1 = Hs[:n_half] - np.mean(Hs[:n_half], axis=0, keepdims=True)
    H2 = Hs[T - n_half :] - np.mean(Hs[T - n_half :], axis=0, keepdims=True)
    T1 = _tri_causal_tensor(H1, lags=valid)
    T2 = _tri_causal_tensor(H2, lags=valid)
    vals = []
    for a, b in zip(T1, T2):
        den = (float(np.linalg.norm(a, "fro")) * float(np.linalg.norm(b, "fro"))) + 1e-12
        vals.append(float(np.sum(a * b)) / den)
    return float(np.mean(vals)) if vals else None


def probe_3body_multiscale_v81(X: np.ndarray) -> dict:
    """
    Linear-Free 3-Body Synergistic Multiscale Probe (v8.1-dev):
      - tri_fast (lags 1,2)       : fast 3-body XOR / synergistic causality (matches TriInnov)
      - tri_mid_contig (lags 3..8): contiguous mid-band max-consensus (catches sharp discrete-delay
                                    3-body XOR like tau=6 at AUROC 1.000 without sparse-lag aliasing!)
    Strictly T-EVEN, Z2-EVEN, S_N-INV (~1e-16). Returns None fields if N < 3 or T < 68.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] < 3 or X_arr.shape[0] < 68:
        return {"tri_fast": None, "tri_mid_contig": None}
    if not np.all(np.isfinite(X_arr)):
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
    H = prep_global_smooth(X_arr)
    R = _sym_two_sided_linear_residual(H, lags=(1, 2), ridge=0.05)
    Hw = _peak_cap_zero_phase_fft(H, floor_mult=0.5)
    Rw = _peak_cap_zero_phase_fft(R, floor_mult=0.5)
    vf_r = _face6_tri_split_half_lags(Hw, (1, 2))
    vf_i = _face6_tri_split_half_lags(Rw, (1, 2))
    tri_fast = None if (vf_r is None or vf_i is None) else float(min(vf_r, vf_i))
    mid_vals = []
    for k in (3, 4, 5, 6, 7, 8):
        vr = _face6_tri_split_half_lags(Hw, (k,))
        vi = _face6_tri_split_half_lags(Rw, (k,))
        if vr is not None and vi is not None:
            mid_vals.append(float(min(vr, vi)))
    tri_mid = float(max(mid_vals)) if mid_vals else None
    return {"tri_fast": tri_fast, "tri_mid_contig": tri_mid}


def probe_3body_flow_alignment_v81(base_recordings, query_recording: np.ndarray, lags=(1, 2)):
    """
    Cross-Window 3-Body Synergistic Flow Alignment <T_bar(B), T(Q)>_F (v8.1-dev):
      Catches pure 3-body XOR wiring reversals (AUROC 0.982) where all 2-body prisms & single-window
      TriInnov are blind. Strictly T-EVEN, Z2-EVEN, S_N-INV (~1e-16). Returns None if N < 3 or T < 68.
    """
    if base_recordings is None or len(base_recordings) == 0:
        return None
    Xq = np.asarray(query_recording, dtype=np.float64)
    if Xq.ndim != 2 or Xq.shape[1] < 3 or Xq.shape[0] < 68:
        return None
    N = Xq.shape[1]

    def _prep_res(X_in):
        Xa = np.asarray(X_in, dtype=np.float64)
        if not np.all(np.isfinite(Xa)):
            Xa = np.nan_to_num(Xa, nan=0.0, posinf=0.0, neginf=0.0)
        H = prep_global_smooth(Xa)
        R = _sym_two_sided_linear_residual(H, lags=(1, 2), ridge=0.05)
        Rw = _peak_cap_zero_phase_fft(R, floor_mult=0.5)
        return (Rw - np.mean(Rw, axis=0, keepdims=True)) / (np.std(Rw, axis=0, keepdims=True) + 1e-12)

    Tb_acc = None
    for b in base_recordings:
        Xb = np.asarray(b, dtype=np.float64)
        if Xb.ndim != 2 or Xb.shape[1] != N or Xb.shape[0] < 68:
            return None
        Tb = _tri_causal_tensor(_prep_res(Xb), lags=lags)
        Tb_n = [m / (float(np.linalg.norm(m, "fro")) + 1e-12) for m in Tb]
        Tb_acc = Tb_n if Tb_acc is None else [a + bm for a, bm in zip(Tb_acc, Tb_n)]
    Tq = _tri_causal_tensor(_prep_res(Xq), lags=lags)
    return float(_face6_frob_cos_list(Tb_acc, Tq))


def _face6_cross_scale_from_H(H: np.ndarray, lags=(1, 2, 4, 8)):
    """Strictly T-ODD, Z2-EVEN, S_N-INV local (i==j) & nonlocal (i!=j) cross-scale envelope transfer."""
    T, N = H.shape
    if T < 64 or N < 2:
        return None, None
    Hc = H - np.mean(H, axis=0, keepdims=True)
    F = np.fft.rfft(Hc, axis=0)
    freqs = np.fft.rfftfreq(T)
    w_slow = np.exp(-0.5 * (freqs / 0.06) ** 2)
    w_fast = 1.0 - np.exp(-0.5 * (freqs / 0.20) ** 2)
    w_mid = np.maximum(0.0, 1.0 - w_slow - w_fast)

    def _env(w):
        xb = np.fft.irfft(F * w[:, None], n=T, axis=0)
        e = np.log(xb * xb + 0.05)
        e = e - np.mean(e, axis=0, keepdims=True)
        return e / (np.std(e, axis=0, keepdims=True) + 1e-12)

    Es, Em, Ef = _env(w_slow), _env(w_mid), _env(w_fast)
    loc_vals, nonloc_vals = [], []
    off_mask = ~np.eye(N, dtype=bool)
    n_off = float(N * (N - 1))
    for k in lags:
        if k >= T - 8:
            continue
        C_sm = (Es[:-k].T @ Em[k:] - Es[k:].T @ Em[:-k]) / float(T - k)
        C_mf = (Em[:-k].T @ Ef[k:] - Em[k:].T @ Ef[:-k]) / float(T - k)
        M = 0.5 * (C_sm + C_mf)
        loc_vals.append(float(np.mean(np.diag(M))))
        nonloc_vals.append(float(np.sum(M[off_mask]) / n_off))
    if not loc_vals:
        return None, None
    return float(np.mean(loc_vals)), float(np.mean(nonloc_vals))


def probe_cross_scale_cascade_v81(X: np.ndarray) -> dict:
    """
    Nonlocal Cross-Scale Cascade Gear (v8.1-dev, K-29):
      Measures strictly T-ODD (1.04e-17), Z2-EVEN (0.00), S_N-INV (3.47e-18) cross-scale
      energy-envelope transfer across smooth zero-phase frequency bands (Slow -> Mid -> Fast):
        + (positive) = TOP-DOWN / DIRECT cascade (Slow macro wave -> Fast micro burst)
        - (negative) = BOTTOM-UP / INVERSE cascade (Fast micro impact -> Slow macro wave)
      Returns None fields when raw X is 1D (N < 2) or T < 64.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] < 2 or X_arr.shape[0] < 64:
        return {"cs_local": None, "cs_nonloc": None, "cs_nonloc_coh": None}
    if not np.all(np.isfinite(X_arr)):
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
    H = prep_global_smooth(X_arr)
    Hr = raw_local_attn(H) @ H
    lo_o, nl_o = _face6_cross_scale_from_H(H)
    lo_r, nl_r = _face6_cross_scale_from_H(Hr)
    if lo_o is None or nl_r is None:
        return {"cs_local": None, "cs_nonloc": None, "cs_nonloc_coh": None}
    return {
        "cs_local": float(lo_o),
        "cs_nonloc": float(nl_o),
        "cs_nonloc_coh": float(_face6_signed_triplet(nl_o, nl_r)),
    }


def _face6_pac_bands_from_H(H: np.ndarray):
    T, _ = H.shape
    Hc = H - np.mean(H, axis=0, keepdims=True)
    F = np.fft.rfft(Hc, axis=0)
    freqs = np.fft.rfftfreq(T)
    w_slow = np.exp(-0.5 * (freqs / 0.08) ** 2)[:, None]
    w_fast = (1.0 - np.exp(-0.5 * (freqs / 0.14) ** 2))[:, None]
    xs = np.fft.irfft(F * w_slow, n=T, axis=0)
    xs = (xs - np.mean(xs, axis=0, keepdims=True)) / (np.std(xs, axis=0, keepdims=True) + 1e-12)
    xf = np.fft.irfft(F * w_fast, n=T, axis=0)
    ef = np.log(xf * xf + 0.05)
    ef = (ef - np.mean(ef, axis=0, keepdims=True)) / (np.std(ef, axis=0, keepdims=True) + 1e-12)
    return xs, ef


def _face6_pac_mats(Hs: np.ndarray, Ef: np.ndarray, lags=(1, 2, 4, 8)):
    T, _ = Hs.shape
    mats = []
    for k in lags:
        if k < T - 6:
            mats.append((Hs[:-k].T @ Ef[k:] - Hs[k:].T @ Ef[:-k]) / float(T - k))
    return mats


def _face6_pac_split_half(H: np.ndarray, lags=(1, 2, 4, 8)) -> float:
    T, N = H.shape
    if T < 64 or N < 2:
        return 0.0
    Hs, Ef = _face6_pac_bands_from_H(H)
    max_k = max(lags)
    gap = max(2 * max_k, T // 8)
    n_half = T // 2 - gap // 2
    if n_half <= max_k + 6:
        return 0.0
    m1 = _face6_pac_mats(Hs[:n_half], Ef[:n_half], lags=lags)
    m2 = _face6_pac_mats(Hs[T - n_half :], Ef[T - n_half :], lags=lags)
    return _face6_frob_cos_list(m1, m2)


def probe_pac_v85(X: np.ndarray, lags=(1, 2, 4, 8)) -> dict:
    """
    Directed Phase-to-Amplitude Coupling Gear (v8.5-dev, K-34):
      Couples signed slow wave H_slow (T-even, Z2-odd) to fast log-energy envelope E_fast (T-even, Z2-even)
      across 3 coin faces (ORG, R1, LOCK):
        - pac_coh   : full 3-coin-face split-half Frobenius cosine in [-1, 1] (AUROC 1.000 on Theta-Gamma PAC, 50-sig glitch immune)
        - pac_innov : linear-free consensus min(pac(H), pac(R(H))) (silences conserved symplectic rings to max +0.000!)
      Strictly T-EVEN, Z2-EVEN, S_N-INV (~1e-16). Returns None fields on 1D or T < 64 (T < 68 for pac_innov).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] < 2 or X_arr.shape[0] < 64:
        return {"pac_coh": None, "pac_innov": None}
    if not np.all(np.isfinite(X_arr)):
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
    H = prep_global_smooth(X_arr)
    Hr = raw_local_attn(H) @ H
    vo = _face6_pac_split_half(H, lags=lags)
    vr = _face6_pac_split_half(Hr, lags=lags)
    pac_coh = float(_face6_signed_triplet(vo, vr))
    if H.shape[0] >= 68:
        R = _sym_two_sided_linear_residual(H, lags=(1, 2), ridge=0.05)
        Rr = _sym_two_sided_linear_residual(Hr, lags=(1, 2), ridge=0.05)
        pac_innov = float(_face6_signed_triplet(min(vo, _face6_pac_split_half(R, lags=lags)), min(vr, _face6_pac_split_half(Rr, lags=lags))))
    else:
        pac_innov = None
    return {"pac_coh": pac_coh, "pac_innov": pac_innov}


def probe_pac_flow_alignment_v85(base_recordings, query_recording: np.ndarray, lags=(1, 2, 4, 8)):
    """
    Cross-Window 3-Coin-Face Directed PAC Flow Alignment <P_bar(B), P(Q)>_F in [-1, 1] (v8.5-dev):
      Catches 180-deg phase-inversion PAC reversals (AUROC 1.000). Strictly T-EVEN, Z2-EVEN, S_N-INV (~1e-16).
    """
    if base_recordings is None or len(base_recordings) == 0:
        return None
    Xq = np.asarray(query_recording, dtype=np.float64)
    if Xq.ndim != 2 or Xq.shape[1] < 2 or Xq.shape[0] < 64:
        return None
    N = Xq.shape[1]
    Hb_l = []
    for b in base_recordings:
        Xb = np.asarray(b, dtype=np.float64)
        if Xb.ndim != 2 or Xb.shape[1] != N or Xb.shape[0] < 64:
            return None
        if not np.all(np.isfinite(Xb)):
            Xb = np.nan_to_num(Xb, nan=0.0, posinf=0.0, neginf=0.0)
        Hb_l.append(prep_global_smooth(Xb))
    if not np.all(np.isfinite(Xq)):
        Xq = np.nan_to_num(Xq, nan=0.0, posinf=0.0, neginf=0.0)
    Hq = prep_global_smooth(Xq)
    Hbr_l = [raw_local_attn(Hb) @ Hb for Hb in Hb_l]
    Hqr = raw_local_attn(Hq) @ Hq

    def _one_face(Hbl, Hqf):
        mq = _face6_pac_mats(*_face6_pac_bands_from_H(Hqf), lags=lags)
        mb_acc = None
        for Hb in Hbl:
            mb = _face6_pac_mats(*_face6_pac_bands_from_H(Hb), lags=lags)
            mb_n = [m / (float(np.linalg.norm(m, "fro")) + 1e-12) for m in mb]
            mb_acc = mb_n if mb_acc is None else [a + bm for a, bm in zip(mb_acc, mb_n)]
        return _face6_frob_cos_list(mb_acc, mq)

    return float(_face6_signed_triplet(_one_face(Hb_l, Hq), _one_face(Hbr_l, Hqr)))


def whole_clock_state_distance(
    D_base: np.ndarray,
    D_query: np.ndarray,
    idxs=SN_INV_96,
    base_recordings=None,
    query_recordings=None,
):
    """
    Zero-parameter, zero-weight, zero-RNG whole-clock state distance between a
    baseline ensemble D_base (M, 116 or M, |idxs|) and query window(s) D_query (K, 116 or K, |idxs|).
    Optionally accepts `base_recordings` (list of raw baseline arrays X_1..X_M) to activate
    Watchmaker's internal G_SelfScale sub-clock ruler, eliminating the Small-M floor down to M = 1.
    Returns strictly T-even, S_N-invariant geodesic_deg, l4_shift, and glitch-proof arcsinh_shift.
    """
    B_raw = np.atleast_2d(np.asarray(D_base, dtype=np.float64))
    Q_raw = np.atleast_2d(np.asarray(D_query, dtype=np.float64))
    has_full116 = (B_raw.shape[1] == 116 and idxs is SN_INV_96)
    if idxs is not None:
        max_idx = int(np.max(idxs))
        B = B_raw[:, idxs] if B_raw.shape[1] > max_idx else B_raw
        Q = Q_raw[:, idxs] if Q_raw.shape[1] > max_idx else Q_raw
    else:
        B, Q = B_raw, Q_raw
    B = np.nan_to_num(B, nan=0.0, posinf=0.0, neginf=0.0)
    Q = np.nan_to_num(Q, nan=0.0, posinf=0.0, neginf=0.0)
    M = len(B)

    # 1. Whole-Clock Geodesic Angle (degrees) on the unit hypersphere
    med_dir = np.median(B, axis=0)
    u0 = med_dir / (np.linalg.norm(med_dir) + 1e-12)
    Uq = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12)
    geodesic_deg = np.degrees(np.arccos(np.clip(Uq @ u0, -1.0, 1.0)))

    # 2. Whole-Clock Standardized Shift with exact predictive factor sqrt(1 + 1/M) + G_SelfScale
    med = np.median(B, axis=0)
    dev_b = B - med
    mad_s = np.median(np.abs(dev_b), axis=0) * 1.4826
    rms_s = np.sqrt(np.mean(dev_b * dev_b, axis=0))
    pred_fac = np.sqrt(1.0 + 1.0 / max(1, M))
    outer_sc = np.hypot(mad_s, 0.25 * rms_s) * pred_fac

    slip_sc = _coin_face_slip_scale(B_raw) * pred_fac if has_full116 else np.zeros_like(outer_sc)
    w_out = float(M - 1) / float(M + 1)

    base_scs = None
    if base_recordings is not None and len(base_recordings) > 0:
        base_scs = np.array([whole_clock_self_scale(x, idxs=idxs) for x in base_recordings], dtype=np.float64)
        int_sc = np.sqrt(np.mean(base_scs ** 2, axis=0)) * pred_fac
        int_floor = np.hypot(int_sc, 0.5 * slip_sc)
        scale = np.sqrt(w_out * (outer_sc ** 2) + (1.0 - w_out) * (int_floor ** 2)) + 1e-12
        self_scaled = True
    elif has_full116:
        scale = np.sqrt(w_out * (outer_sc ** 2) + (1.0 - w_out) * (slip_sc ** 2)) + 1e-12
        self_scaled = False
    else:
        scale = outer_sc + 1e-12
        self_scaled = False

    z_q = (Q - med) / scale
    l4_shift = np.mean(z_q ** 4, axis=1) ** 0.25
    arcsinh_shift = np.mean(np.arcsinh(np.abs(z_q)), axis=1)
    # 3. Dormant-Gear Breakout Ratio (strictly T-even, S_N-invariant; isolates sparse early-onset spikes)
    breakout_ratio = l4_shift / (arcsinh_shift + 1e-12)

    # 4. Self-Aware Baseline Diagnostics (zero extra clock evaluations, strictly T-even & S_N-invariant)
    baseline_snr = float(np.linalg.norm(med) / (np.linalg.norm(scale) + 1e-12))
    if M >= 2:
        Ub = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
        geo_b = np.degrees(np.arccos(np.clip(Ub @ u0, -1.0, 1.0)))
        baseline_geo_med_deg = float(np.median(geo_b))
        baseline_geo_max_deg = float(np.max(geo_b))
    else:
        baseline_geo_med_deg = 0.0
        baseline_geo_max_deg = 0.0

    if self_scaled and M >= 2:
        active_oi = int_sc > 1e-6
        baseline_oi_ratio = float(np.median(outer_sc[active_oi] / int_sc[active_oi])) if np.any(active_oi) else None
    else:
        baseline_oi_ratio = None

    recommended_metric = "geodesic_deg" if baseline_snr >= 2.0 else "arcsinh_shift"
    baseline_unsettled_warning = bool(
        (M >= 2) and (
            (baseline_snr >= 2.0 and baseline_geo_max_deg > 15.0)
            or (baseline_snr < 2.0 and baseline_geo_max_deg > 120.0)
        )
    )

    # 5. Face 6 (Escapement): Glitch-proof 3-face sign-locked Coherent Breakout (L4 + bounded arcsinh) + Sub-Clock Breathing
    if z_q.shape[1] == len(SN_INV_96) and (idxs is SN_INV_96 or (idxs is not None and len(idxs) == len(SN_INV_96))):
        f6_coh_l4, f6_coh_arcsinh, f6_coh_max, f6_coh_gear = _face6_coherent_breakout(z_q)
        f6_coh_breakout_ratio = f6_coh_l4 / (arcsinh_shift + 1e-12)
        f6_coh_concentration = f6_coh_l4 / (f6_coh_arcsinh + 1e-12)
    else:
        f6_coh_l4, f6_coh_arcsinh, f6_coh_max, f6_coh_gear = None, None, None, None
        f6_coh_breakout_ratio, f6_coh_concentration = None, None

    if base_scs is not None and query_recordings is not None and len(query_recordings) > 0:
        query_scs = np.array([whole_clock_self_scale(x, idxs=idxs) for x in query_recordings], dtype=np.float64)
        if np.any(base_scs > 0.0) and np.any(query_scs > 0.0):
            f6_breath_bulk = _face6_subclock_breathing(base_scs, query_scs)
        else:
            f6_breath_bulk = None
    else:
        f6_breath_bulk = None

    # 6. Face 6 Spatial & Energy-Envelope Dyadic Prisms (v8.0 + v8.1-dev)
    f6_spatial_coh = None
    f6_spatial_innov = None
    f6_flow_align = None
    f6_spatial_octaves = None
    f6_flow_align_octaves = None
    f6_energy_octaves = None
    f6_energy_flow_align = None
    f6_3body_multiscale = None
    f6_3body_flow_align = None
    f6_cross_scale = None
    f6_pac = None
    f6_pac_flow_align = None
    if query_recordings is not None and len(query_recordings) > 0:
        sp_list = [probe_spatial_escapement_v80(xq) for xq in query_recordings]
        if all(sp["spatial_coh"] is not None for sp in sp_list):
            f6_spatial_coh = np.array([sp["spatial_coh"] for sp in sp_list], dtype=np.float64)
        if all(sp["spatial_innov"] is not None for sp in sp_list):
            f6_spatial_innov = np.array([sp["spatial_innov"] for sp in sp_list], dtype=np.float64)
        dy_sp = [probe_dyadic_spatial_prism_v81(xq) for xq in query_recordings]
        if all(d["ms_mean"] is not None for d in dy_sp):
            f6_spatial_octaves = dy_sp
        dy_en = [probe_dyadic_energy_prism_v81(xq) for xq in query_recordings]
        if all(d["en_ms_mean"] is not None for d in dy_en):
            f6_energy_octaves = dy_en
        t3_ms = [probe_3body_multiscale_v81(xq) for xq in query_recordings]
        if all(d["tri_fast"] is not None for d in t3_ms):
            f6_3body_multiscale = t3_ms
        cs_l = [probe_cross_scale_cascade_v81(xq) for xq in query_recordings]
        if all(d["cs_nonloc_coh"] is not None for d in cs_l):
            f6_cross_scale = cs_l
        pac_l = [probe_pac_v85(xq) for xq in query_recordings]
        if all(d["pac_coh"] is not None for d in pac_l):
            f6_pac = pac_l
        if base_recordings is not None and len(base_recordings) > 0:
            fa_list = [probe_flow_alignment_v80(base_recordings, xq) for xq in query_recordings]
            if all(v is not None for v in fa_list):
                f6_flow_align = np.array(fa_list, dtype=np.float64)
            dy_fa = [probe_dyadic_flow_alignment_v81(base_recordings, xq) for xq in query_recordings]
            if all(d["fa_mean"] is not None for d in dy_fa):
                f6_flow_align_octaves = dy_fa
            dy_efa = [probe_dyadic_energy_flow_alignment_v81(base_recordings, xq) for xq in query_recordings]
            if all(d["efa_mean"] is not None for d in dy_efa):
                f6_energy_flow_align = dy_efa
            t3_fa = [probe_3body_flow_alignment_v81(base_recordings, xq) for xq in query_recordings]
            if all(v is not None for v in t3_fa):
                f6_3body_flow_align = np.array(t3_fa, dtype=np.float64)
            p_fa = [probe_pac_flow_alignment_v85(base_recordings, xq) for xq in query_recordings]
            if all(v is not None for v in p_fa):
                f6_pac_flow_align = np.array(p_fa, dtype=np.float64)

    return {
        "geodesic_deg": geodesic_deg,
        "l4_shift": l4_shift,
        "arcsinh_shift": arcsinh_shift,
        "breakout_ratio": breakout_ratio,
        "face6_coh_l4": f6_coh_l4,
        "face6_coh_arcsinh": f6_coh_arcsinh,
        "face6_coh_concentration": f6_coh_concentration,
        "face6_coh_max": f6_coh_max,
        "face6_coh_gear": f6_coh_gear,
        "face6_coh_breakout_ratio": f6_coh_breakout_ratio,
        "face6_breath_bulk": f6_breath_bulk,
        "face6_spatial_coh": f6_spatial_coh,
        "face6_spatial_innov": f6_spatial_innov,
        "face6_flow_align": f6_flow_align,
        "face6_spatial_octaves": f6_spatial_octaves,
        "face6_flow_align_octaves": f6_flow_align_octaves,
        "face6_energy_octaves": f6_energy_octaves,
        "face6_energy_flow_align": f6_energy_flow_align,
        "face6_3body_multiscale": f6_3body_multiscale,
        "face6_3body_flow_align": f6_3body_flow_align,
        "face6_cross_scale": f6_cross_scale,
        "face6_pac": f6_pac,
        "face6_pac_flow_align": f6_pac_flow_align,
        "baseline_n": int(M),
        "self_scaled": self_scaled,
        "small_baseline_warning": bool((M < 10) and (not self_scaled)),
        "baseline_snr": baseline_snr,
        "baseline_geo_med_deg": baseline_geo_med_deg,
        "baseline_geo_max_deg": baseline_geo_max_deg,
        "baseline_oi_ratio": baseline_oi_ratio,
        "recommended_metric": recommended_metric,
        "baseline_unsettled_warning": baseline_unsettled_warning,
    }


def scan_event_horizon(
    X: np.ndarray,
    win: int = 160,
    step: int = 40,
    verbose: bool = True,
    include_face6_breath: bool = True,
    include_face6_spatial: bool = True,
):
    """
    Zero-RNG, strictly T-covariant Blind Event Horizon Scanner for a SINGLE continuous
    recording X (T, N) or 1D (T,).
    Slides a symmetric window grid across X, scores every window across SN_Inv_96,
    the Quad-Radar Suite, and Face 6 (Temporal + Sub-Clock Breathing + Spatial Escapement),
    computes robust MAD z-scores against the recording's own baseline, and localizes
    the exact timestamp(s) where time's arrow ignites.
    """
    X_in = np.asarray(X, dtype=np.float64)
    has_raw_multich = (X_in.ndim == 2 and X_in.shape[1] >= 2)
    X2 = ensure_2d_teven(X_in)
    if not np.all(np.isfinite(X2)):
        X2 = np.nan_to_num(X2, nan=0.0, posinf=0.0, neginf=0.0)
    T, N = X2.shape
    if T < win + 2 * step:
        raise ValueError(f"Recording too short (T={T}) for win={win}, step={step}.")

    n_win = (T - win) // step + 1
    span = (n_win - 1) * step + win
    win_eff = win - 1 if ((T - span) % 2 == 1 and win > 40) else win
    span_eff = (n_win - 1) * step + win_eff
    offset = (T - span_eff) // 2
    starts = [offset + i * step for i in range(n_win)]
    centers = np.array([s + 0.5 * (win_eff - 1) for s in starts], dtype=np.float64)

    do_spatial = bool(include_face6_spatial and has_raw_multich and win_eff >= 40)
    do_spatial_innov = bool(do_spatial and win_eff >= 68)

    D_sn = np.zeros((n_win, len(SN_INV_84)), dtype=np.float64)
    gr_v = np.zeros(n_win, dtype=np.float64)
    er_v = np.zeros(n_win, dtype=np.float64)
    tri_v = np.zeros(n_win, dtype=np.float64)
    tin_v = np.zeros(n_win, dtype=np.float64)
    env_asym = np.zeros(n_win, dtype=np.float64)
    f6_log_breath = np.zeros(n_win, dtype=np.float64) if include_face6_breath else None
    f6_sp_coh = np.zeros(n_win, dtype=np.float64) if do_spatial else None
    f6_sp_innov = np.zeros(n_win, dtype=np.float64) if do_spatial_innov else None

    for i, s in enumerate(starts):
        seg = X2[s : s + win_eff]
        v_full = eval_sym104_v60(seg) - eval_sym104_v60(seg[::-1])
        D_sn[i] = v_full[SN_INV_84]
        gr_v[i] = probe_graph_radar_v52(seg)
        er_v[i] = probe_energy_radar_v53(seg)
        tri_v[i] = probe_tri_synergy_radar_v53(seg)
        tin_v[i] = probe_tri_innov_radar_v60(seg)
        h_mid = len(seg) // 2
        rms_l = float(np.sqrt(np.mean(seg[:h_mid] ** 2)))
        rms_r = float(np.sqrt(np.mean(seg[-h_mid:] ** 2)))
        env_asym[i] = abs(rms_r - rms_l) / (rms_r + rms_l + 1e-12)
        if include_face6_breath:
            sc_seg = whole_clock_self_scale(seg, idxs=SN_INV_96)
            f6_log_breath[i] = float(np.median(np.log(sc_seg + 1e-12)))
        if do_spatial:
            sp_seg = probe_spatial_escapement_v80(seg)
            f6_sp_coh[i] = float(sp_seg["spatial_coh"])
            if do_spatial_innov:
                f6_sp_innov[i] = float(sp_seg["spatial_innov"])

    def _sym_smooth3(v: np.ndarray) -> np.ndarray:
        if len(v) < 3:
            return v.copy()
        p = np.pad(v, (1, 1), mode="edge")
        return 0.25 * p[:-2] + 0.50 * p[1:-1] + 0.25 * p[2:]

    def _fisher_z(r: np.ndarray) -> np.ndarray:
        return np.arctanh(np.clip(r, -0.999, 0.999))

    # Signed zero-centered Z per strictly T-odd gear (true equilibrium center = 0.0,
    # scaled by exact T-even non-overlapping lag-R0 fluctuation scale), followed by
    # multi-scale Monopole/Dipole partition of unity:
    #   z_mono = |z_signed| * coh^2       (sustained T-odd arrow of time)
    #   z_dip  = |z_signed| * (1 - coh^2) (time-symmetric shock / edge dipole)
    R0 = max(1, int(np.ceil(win / float(step))))
    def _lag_fluct_scale(arr: np.ndarray, lag: int) -> float:
        if len(arr) > lag + 2:
            d = arr[lag:] - arr[:-lag]
            mad_d = float(np.median(np.abs(d))) * 1.4826 / np.sqrt(2.0)
            rms_d = float(np.sqrt(np.mean(d * d))) / np.sqrt(2.0)
            return float(np.hypot(mad_d, 0.25 * rms_d)) + 1e-12
        dev = arr - float(np.median(arr))
        mad_s = float(np.median(np.abs(dev))) * 1.4826
        rms_s = float(np.sqrt(np.mean(dev * dev)))
        return float(np.hypot(mad_s, 0.25 * rms_s)) + 1e-12
    sc0 = np.array([_lag_fluct_scale(D_sn[:, j], R0) for j in range(D_sn.shape[1])], dtype=np.float64)
    z_signed = D_sn / sc0
    dip_scales = sorted(set(min((n_win - 1) // 2, R0 * m) for m in (1, 2, 3)))
    z_mono = np.zeros_like(z_signed)
    z_dip = np.zeros_like(z_signed)
    for i in range(n_win):
        coh_min = np.ones(z_signed.shape[1], dtype=np.float64)
        for R_s in dip_scales:
            c = min(max(i, R_s), n_win - 1 - R_s)
            blk = z_signed[c - R_s : c + R_s + 1]
            coh_r = np.abs(np.sum(blk, axis=0)) / (np.sum(np.abs(blk), axis=0) + 1e-12)
            coh_min = np.minimum(coh_min, coh_r)
        az = np.abs(z_signed[i])
        coh2 = coh_min * coh_min
        z_mono[i] = az * coh2
        z_dip[i] = az * (1.0 - coh2)

    # Split SN_INV_84 cleanly into Bulk (63: ORG/LOCK/DATA_R1) vs SLIP Outlier-Halo Lens (21: SLIP)
    bulk_pos = np.array([k for k, idx in enumerate(SN_INV_84) if not SYM104_LABELS[idx].startswith("SLIP|")], dtype=int)
    slip_pos = np.array([k for k, idx in enumerate(SN_INV_84) if SYM104_LABELS[idx].startswith("SLIP|")], dtype=int)

    best_bulk_local = np.argmax(z_mono[:, bulk_pos], axis=1)
    best_gear_idx = bulk_pos[best_bulk_local]
    sn_bulk_raw = np.sqrt(np.mean(z_mono[:, bulk_pos] ** 2, axis=1))
    sn_slip_raw = np.sqrt(np.mean(z_mono[:, slip_pos] ** 2, axis=1))
    dip_raw = np.sqrt(np.mean(z_dip[:, bulk_pos] ** 2, axis=1))

    mono_share = (sn_bulk_raw ** 2) / (sn_bulk_raw ** 2 + dip_raw ** 2 + 1e-12)
    sn_z = _robust_mad_z(sn_bulk_raw, two_sided=False) * mono_share
    slip_halo_z = _robust_mad_z(sn_slip_raw, two_sided=False)
    dipole_z = _robust_mad_z(dip_raw, two_sided=False)
    gr_z = _robust_mad_z(_sym_smooth3(_fisher_z(gr_v)), two_sided=False)
    er_z = _robust_mad_z(_sym_smooth3(_fisher_z(er_v)), two_sided=False)
    tri_z = _robust_mad_z(_sym_smooth3(_fisher_z(tri_v)), two_sided=False)
    tin_z = _robust_mad_z(_sym_smooth3(_fisher_z(tin_v)), two_sided=False)

    axis_names = ["SN_Inv_96", "GraphRadar", "EnergyRadar", "TriInnov"]
    all_z = np.column_stack([sn_z, gr_z, er_z, tin_z])
    comp_z = np.max(all_z, axis=1)
    peak_i = int(np.argmax(comp_z))
    dom_ax_i = int(np.argmax(all_z[peak_i]))
    dom_axis = axis_names[dom_ax_i]
    dom_gear = SYM104_LABELS[SN_INV_84[int(best_gear_idx[peak_i])]]
    # Face 5: Whole-Clock Geodesic Rotation Horizon on the SN_Inv_96 unit hypersphere (strictly T-covariant)
    med_dir = np.median(D_sn, axis=0)
    u0 = med_dir / (np.linalg.norm(med_dir) + 1e-12)
    U_sn = D_sn / (np.linalg.norm(D_sn, axis=1, keepdims=True) + 1e-12)
    geodesic_deg = np.degrees(np.arccos(np.clip(U_sn @ u0, -1.0, 1.0)))
    geodesic_z = _robust_mad_z(_sym_smooth3(geodesic_deg), two_sided=False)

    # Face 6: Escapement Horizon — 3-face sign-locked Coherent Breakout (gated by mono_share)
    # + Fix-5 lag-R0 scaled Sub-Clock Breathing Z (strictly T-covariant, S_N-invariant)
    f6_coh_raw, f6_coh_arcsinh_h, f6_coh_max, f6_coh_gears = _face6_coherent_breakout(z_signed)
    face6_coh_z = _robust_mad_z(f6_coh_raw, two_sided=False) * mono_share
    peak_f6c_i = int(np.argmax(face6_coh_z))
    if include_face6_breath:
        med_br = float(np.median(f6_log_breath))
        sc_br = max(
            _lag_fluct_scale(f6_log_breath, R0),
            float(np.median(np.abs(f6_log_breath - med_br)) * 1.4826),
            0.25 * float(np.sqrt(np.mean((f6_log_breath - med_br) ** 2))),
        ) + 1e-12
        face6_breath_z = (f6_log_breath - med_br) / sc_br
        peak_f6b_i = int(np.argmax(np.abs(face6_breath_z)))
        peak_f6b_t = float(centers[peak_f6b_i])
        peak_f6b_z = float(np.abs(face6_breath_z[peak_f6b_i]))
    else:
        face6_breath_z = None
        peak_f6b_t = None
        peak_f6b_z = None

    if do_spatial:
        face6_spatial_z = _robust_mad_z(_sym_smooth3(_fisher_z(f6_sp_coh)), two_sided=False)
        peak_f6s_i = int(np.argmax(face6_spatial_z))
        peak_f6s_t = float(centers[peak_f6s_i])
        peak_f6s_z = float(face6_spatial_z[peak_f6s_i])
    else:
        face6_spatial_z = None
        peak_f6s_t = None
        peak_f6s_z = None

    collapse_z = -sn_z
    peak_dip_i = int(np.argmax(dipole_z))
    peak_slip_i = int(np.argmax(slip_halo_z))
    peak_col_i = int(np.argmax(collapse_z))
    peak_geo_i = int(np.argmax(geodesic_z))

    if verbose:
        print(f"\n  [EventHorizonScanner] T={T}, N={N}, windows={n_win} (win={win}, step={step})")
        print(f"    Peak Horizon : t={centers[peak_i]:.1f} (win #{peak_i}) | Composite MAD-Z={comp_z[peak_i]:.2f} | Axis={dom_axis}")
        print(f"    Axis Z@Peak  : SN96={sn_z[peak_i]:.2f} ({dom_gear}) | GR={gr_z[peak_i]:.2f} | ER={er_z[peak_i]:.2f} | TRI={tri_z[peak_i]:.2f} | TriInnov={tin_z[peak_i]:.2f}")
        f6_str = f" | EscapementCoh Z={face6_coh_z[peak_f6c_i]:.2f} ({f6_coh_gears[peak_f6c_i]}) @ t={centers[peak_f6c_i]:.1f}"
        if include_face6_breath:
            f6_str += f" | SubClockBreath |Z|={peak_f6b_z:.2f} @ t={peak_f6b_t:.1f}"
        if do_spatial:
            f6_str += f" | SpatialEsc Z={peak_f6s_z:.2f} @ t={peak_f6s_t:.1f}"
        print(f"    6-Face Lens  : SymShockDipole Z={dipole_z[peak_dip_i]:.2f} @ t={centers[peak_dip_i]:.1f} | SLIP-OutlierHalo Z={slip_halo_z[peak_slip_i]:.2f} @ t={centers[peak_slip_i]:.1f} | ArrowCollapse Z={collapse_z[peak_col_i]:.2f} @ t={centers[peak_col_i]:.1f} | Geodesic Z={geodesic_z[peak_geo_i]:.2f} ({geodesic_deg[peak_geo_i]:.1f} deg) @ t={centers[peak_geo_i]:.1f}{f6_str}")

    return {
        "n_windows": n_win,
        "centers": centers,
        "peak_window_idx": peak_i,
        "peak_center_t": float(centers[peak_i]),
        "peak_z": float(comp_z[peak_i]),
        "dominant_axis": dom_axis,
        "dominant_gear": dom_gear,
        "sn_z": sn_z,
        "mono_share": mono_share,
        "env_asym": env_asym,
        "gr_z": gr_z,
        "er_z": er_z,
        "tri_z": tri_z,
        "tri_innov_z": tin_z,
        "dipole_z": dipole_z,
        "peak_dipole_t": float(centers[peak_dip_i]),
        "peak_dipole_z": float(dipole_z[peak_dip_i]),
        "slip_halo_z": slip_halo_z,
        "peak_slip_t": float(centers[peak_slip_i]),
        "peak_slip_z": float(slip_halo_z[peak_slip_i]),
        "collapse_z": collapse_z,
        "peak_collapse_t": float(centers[peak_col_i]),
        "peak_collapse_z": float(collapse_z[peak_col_i]),
        "geodesic_deg": geodesic_deg,
        "geodesic_z": geodesic_z,
        "peak_geodesic_t": float(centers[peak_geo_i]),
        "peak_geodesic_z": float(geodesic_z[peak_geo_i]),
        "peak_geodesic_deg": float(geodesic_deg[peak_geo_i]),
        "face6_coh_l4": f6_coh_raw,
        "face6_coh_z": face6_coh_z,
        "peak_face6_coh_t": float(centers[peak_f6c_i]),
        "peak_face6_coh_z": float(face6_coh_z[peak_f6c_i]),
        "peak_face6_coh_gear": f6_coh_gears[peak_f6c_i],
        "face6_breath_z": face6_breath_z,
        "peak_face6_breath_t": peak_f6b_t,
        "peak_face6_breath_z": peak_f6b_z,
        "face6_spatial_coh": f6_sp_coh,
        "face6_spatial_z": face6_spatial_z,
        "peak_face6_spatial_t": peak_f6s_t,
        "peak_face6_spatial_z": peak_f6s_z,
        "face6_spatial_innov": f6_sp_innov,
        "composite_z": comp_z,
    }


def _self_test():
    t0 = time.time()
    print("=" * 100)
    print("WATCHMAKER v8.5-DEV (LOCAL MILESTONE — BOUNDED FACE-6 + DYADIC PRISMS + RG + 3-BODY + CROSS-SCALE + PAC) — SELF-TEST")
    print("=" * 100)
    rng = np.random.default_rng(7)
    X = rng.standard_normal((200, 6))
    perm = np.array([3, 0, 5, 2, 1, 4])

    v_fwd = eval_sym104_v60(X)
    v_rev = eval_sym104_v60(X[::-1])
    v_prm = eval_sym104_v60(X[:, perm])
    todd_err = float(np.max(np.abs(v_fwd + v_rev)))
    sn_err = float(np.max(np.abs(v_fwd[SN_INV_84] - v_prm[SN_INV_84])))
    v_z2 = eval_sym104_v60(-X)
    z2_even_n = sum(abs(v_fwd[i] - v_z2[i]) < 1e-12 for i in SN_INV_96)
    z2_odd_n = sum(abs(v_fwd[i] + v_z2[i]) < 1e-12 for i in SN_INV_96)
    print(f"  Sym116 (29 Gears) T-ODD  max err : {todd_err:.2e}")
    print(f"  SN_Inv_96         S_N-INV max err: {sn_err:.2e} | Exact Z2 parity: {z2_even_n} even + {z2_odd_n} odd (0 mixed)")
    assert todd_err < 1e-13 and sn_err < 1e-13 and (z2_even_n + z2_odd_n == len(SN_INV_96))
    Q_on, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    X_aniso = X * np.array([1.0, 4.0, 0.3, 9.0, 0.7, 2.5])
    v_an0 = eval_sym104_v60(X_aniso)
    v_anr = eval_sym104_v60(X_aniso @ Q_on)
    g27_all_idx = [i for i, lbl in enumerate(SYM116_LABELS) if "|G27" in lbl]
    on_g27_err = float(np.max(np.abs(v_an0[g27_all_idx] - v_anr[g27_all_idx])))
    print(f"  G27A/D/E (All 12) O(N)-INV err   : {on_g27_err:.2e}")
    assert on_g27_err < 1e-13

    for rname, rfn in [
        ("GraphRadar_v3.4", probe_graph_radar_v52),
        ("Phi_EnergyRadar", probe_energy_radar_v53),
        ("Phi_TriSynergy ", probe_tri_synergy_radar_v53),
        ("Phi_TriInnov   ", probe_tri_innov_radar_v60),
    ]:
        r0 = rfn(X)
        e_t = abs(r0 - rfn(X[::-1]))
        e_z = abs(r0 - rfn(-X))
        e_p = abs(r0 - rfn(X[:, ::-1]))
        e_s = abs(r0 - rfn(X[:, perm]))
        print(f"  {rname} : T-EVEN={e_t:.2e} | Z2-EVEN={e_z:.2e} | P-EVEN={e_p:.2e} | S_N-INV={e_s:.2e}")
        assert max(e_t, e_z, e_p, e_s) < 1e-13

    wn = [np.random.default_rng(100 + s).standard_normal((200, 6)) for s in range(16)]
    r_wn = watchmaker_v60_core_audit("CTRL_WhiteNoise", wn, is_control=True)
    assert r_wn["sn_inv_84"]["verdict"] == "CLEAN" and r_wn["tri_innov"]["verdict"] == "CLEAN"

    symp = []
    for s in range(16):
        rg = np.random.default_rng(200 + s)
        q = rg.standard_normal(6) * 0.5
        p = rg.standard_normal(6) * 0.5
        out = np.zeros((200, 6))
        for t in range(200):
            out[t] = q
            a = (np.roll(q, -1) - q) - (q - np.roll(q, 1))
            ph = p + 0.04 * a
            q = q + 0.08 * ph
            a = (np.roll(q, -1) - q) - (q - np.roll(q, 1))
            p = ph + 0.04 * a
        symp.append(out)
    r_symp = watchmaker_v60_core_audit("CTRL_Conserved_Symplectic_Ring", symp, is_control=True)
    assert r_symp["sn_inv_84"]["verdict"] == "CLEAN" and r_symp["tri_innov"]["verdict"] == "CLEAN"

    def _mk_cascade(direction, seed):
        rg = np.random.default_rng(seed)
        t = np.arange(256, dtype=np.float64)
        fs = [0.06, 0.19, 0.36] if direction == "direct" else [0.36, 0.19, 0.06]
        out = np.zeros((256, 4))
        for j in range(4):
            ph = rg.uniform(0, 2 * np.pi, 3)
            e0 = e1 = e2 = 0.0
            for c0 in np.linspace(30, 210, 5):
                c = c0 + rg.uniform(-5, 5)
                e0 = e0 + np.exp(-0.5 * ((t - c) / 7.0) ** 2)
                e1 = e1 + np.exp(-0.5 * ((t - (c + 10.0)) / 7.0) ** 2)
                e2 = e2 + np.exp(-0.5 * ((t - (c + 20.0)) / 7.0) ** 2)
            tot = e0 + e1 + e2 + 0.35
            out[:, j] = (
                np.sqrt((e0 + 0.12) / tot) * np.cos(2 * np.pi * fs[0] * t + ph[0])
                + np.sqrt((e1 + 0.12) / tot) * np.cos(2 * np.pi * fs[1] * t + ph[1])
                + np.sqrt((e2 + 0.11) / tot) * np.cos(2 * np.pi * fs[2] * t + ph[2])
                + 0.15 * rg.standard_normal(256)
            )
        return out

    r_dir = watchmaker_v60_core_audit("TGT_Direct_Cascade", [_mk_cascade("direct", 300 + s) for s in range(16)])
    r_inv = watchmaker_v60_core_audit("TGT_Inverse_Cascade", [_mk_cascade("inverse", 400 + s) for s in range(16)])
    assert r_dir["g47_d"] > 4.0 and r_inv["g47_d"] < -4.0

    xors = []
    for s in range(16):
        rg = np.random.default_rng(500 + s)
        M = rg.choice([-1.0, 1.0], size=(400, 4))
        for t in range(1, 400):
            if rg.random() < 0.72:
                M[t, 2] = M[t - 1, 0] * M[t - 1, 1]
        M = M * (0.8 + 0.2 * rg.standard_normal((400, 4)))
        xors.append(M[:, rg.permutation(4)])
    r_xor = watchmaker_v60_core_audit("TGT_M4_Scrambled_3Body_XOR", xors)
    assert r_xor["tri_synergy"]["verdict"] == "SEEN" and r_xor["tri_innov"]["verdict"] == "SEEN"

    rg = np.random.default_rng(777)
    stream = rg.standard_normal((2400, 4))
    casc = _mk_cascade("direct", 999)
    stream[1120:1376] = casc / (np.std(casc) + 1e-12)
    h_fwd = scan_event_horizon(stream, win=200, step=40, verbose=True)
    h_rev = scan_event_horizon(stream[::-1], win=200, step=40, verbose=False)
    z_sym_err = abs(h_fwd["peak_z"] - h_rev["peak_z"])
    t_mirror_err = abs((h_fwd["peak_center_t"] + h_rev["peak_center_t"]) - (len(stream) - 1))
    geo_deg_err = float(np.max(np.abs(h_fwd["geodesic_deg"] - h_rev["geodesic_deg"][::-1])))
    geo_z_err = float(np.max(np.abs(h_fwd["geodesic_z"] - h_rev["geodesic_z"][::-1])))
    geo_t_err = abs((h_fwd["peak_geodesic_t"] + h_rev["peak_geodesic_t"]) - (len(stream) - 1))
    print(f"    Horizon Exact T-Covariance : peak_z_err={z_sym_err:.2e} | t_mirror_err={t_mirror_err:.2e}")
    ms_err = float(np.max(np.abs(h_fwd["mono_share"] - h_rev["mono_share"][::-1])))
    ea_err = float(np.max(np.abs(h_fwd["env_asym"] - h_rev["env_asym"][::-1])))
    f6c_err = float(np.max(np.abs(h_fwd["face6_coh_z"] - h_rev["face6_coh_z"][::-1])))
    f6b_err = float(np.max(np.abs(h_fwd["face6_breath_z"] - h_rev["face6_breath_z"][::-1])))
    f6s_err = float(np.max(np.abs(h_fwd["face6_spatial_coh"] - h_rev["face6_spatial_coh"][::-1])))
    f6sz_err = float(np.max(np.abs(h_fwd["face6_spatial_z"] - h_rev["face6_spatial_z"][::-1])))
    f6si_err = float(np.max(np.abs(h_fwd["face6_spatial_innov"] - h_rev["face6_spatial_innov"][::-1])))
    print(f"    Face-5 Geodesic T-Covar    : deg_err={geo_deg_err:.2e} | z_err={geo_z_err:.2e} | t_mirror_err={geo_t_err:.2e}")
    print(f"    Face-6 Escapement T-Covar  : coh_z_err={f6c_err:.2e} | breath_z_err={f6b_err:.2e} | spatial_coh_err={f6s_err:.2e} | spatial_z_err={f6sz_err:.2e} | spatial_innov_err={f6si_err:.2e}")
    print(f"    MonoShare & EnvAsym T-Covar: mono_share_err={ms_err:.2e} | env_asym_err={ea_err:.2e}")
    assert abs(h_fwd["peak_center_t"] - 1248.0) <= 120.0
    assert h_fwd["peak_z"] >= 4.5
    assert z_sym_err < 1e-10 and t_mirror_err < 1e-10
    assert geo_deg_err < 1e-12 and geo_z_err < 1e-12 and geo_t_err < 1e-10
    assert f6c_err < 1e-11 and f6b_err < 1e-11 and f6s_err < 1e-12 and f6sz_err < 1e-11 and f6si_err < 1e-12
    assert ms_err < 1e-12 and ea_err < 1e-12

    # Certify whole_clock_state_distance exact T-evenness & S_N-invariance (v6.0.7 + v7.0 + v8.0 Spatial)
    D_b_fwd = np.array([eval_sym116_v605(x) for x in wn[:8]])
    D_q_fwd = np.array([eval_sym116_v605(x) for x in wn[8:12]])
    D_b_rev = np.array([eval_sym116_v605(x[::-1]) for x in wn[:8]])
    D_q_rev = np.array([eval_sym116_v605(x[::-1]) for x in wn[8:12]])
    D_b_prm = np.array([eval_sym116_v605(x[:, perm]) for x in wn[:8]])
    D_q_prm = np.array([eval_sym116_v605(x[:, perm]) for x in wn[8:12]])
    d_fwd = whole_clock_state_distance(D_b_fwd, D_q_fwd, base_recordings=wn[:8], query_recordings=wn[8:12])
    d_rev = whole_clock_state_distance(D_b_rev, D_q_rev, base_recordings=[x[::-1] for x in wn[:8]], query_recordings=[x[::-1] for x in wn[8:12]])
    d_prm = whole_clock_state_distance(D_b_prm, D_q_prm, base_recordings=[x[:, perm] for x in wn[:8]], query_recordings=[x[:, perm] for x in wn[8:12]])
    sd_geo_err = float(np.max(np.abs(d_fwd["geodesic_deg"] - d_rev["geodesic_deg"])))
    sd_l4_err = float(np.max(np.abs(d_fwd["l4_shift"] - d_rev["l4_shift"])))
    sd_as_err = float(np.max(np.abs(d_fwd["arcsinh_shift"] - d_rev["arcsinh_shift"])))
    sd_br_err = float(np.max(np.abs(d_fwd["breakout_ratio"] - d_rev["breakout_ratio"])))
    sd_snr_err = abs(d_fwd["baseline_snr"] - d_rev["baseline_snr"])
    sd_bg_err = abs(d_fwd["baseline_geo_max_deg"] - d_rev["baseline_geo_max_deg"])
    sd_f6c_err = float(np.max(np.abs(d_fwd["face6_coh_l4"] - d_rev["face6_coh_l4"])))
    sd_f6a_err = float(np.max(np.abs(d_fwd["face6_coh_arcsinh"] - d_rev["face6_coh_arcsinh"])))
    sd_f6a_sn  = float(np.max(np.abs(d_fwd["face6_coh_arcsinh"] - d_prm["face6_coh_arcsinh"])))
    sd_f6r_err = float(np.max(np.abs(d_fwd["face6_coh_breakout_ratio"] - d_rev["face6_coh_breakout_ratio"])))
    sd_f6b_err = float(np.max(np.abs(d_fwd["face6_breath_bulk"] - d_rev["face6_breath_bulk"])))
    sd_spc_t = float(np.max(np.abs(d_fwd["face6_spatial_coh"] - d_rev["face6_spatial_coh"])))
    sd_spi_t = float(np.max(np.abs(d_fwd["face6_spatial_innov"] - d_rev["face6_spatial_innov"])))
    sd_fla_t = float(np.max(np.abs(d_fwd["face6_flow_align"] - d_rev["face6_flow_align"])))
    sd_spc_s = float(np.max(np.abs(d_fwd["face6_spatial_coh"] - d_prm["face6_spatial_coh"])))
    sd_spi_s = float(np.max(np.abs(d_fwd["face6_spatial_innov"] - d_prm["face6_spatial_innov"])))
    sd_fla_s = float(np.max(np.abs(d_fwd["face6_flow_align"] - d_prm["face6_flow_align"])))
    assert sd_br_err < 1e-11 and sd_snr_err < 1e-11 and sd_bg_err < 1e-10
    assert sd_f6c_err < 1e-11 and sd_f6a_err < 1e-12 and sd_f6a_sn < 1e-12 and sd_f6r_err < 1e-11 and sd_f6b_err < 1e-11
    assert max(sd_spc_t, sd_spi_t, sd_fla_t, sd_spc_s, sd_spi_s, sd_fla_s) < 1e-12
    print(f"    StateDistance T-Evenness   : geo_err={sd_geo_err:.2e} | l4_err={sd_l4_err:.2e} | arcsinh_err={sd_as_err:.2e} | breakout_err={sd_br_err:.2e} | snr_err={sd_snr_err:.2e}")
    print(f"    Face-6 Temporal T-Evenness : coh_l4_err={sd_f6c_err:.2e} | coh_arcsinh=({sd_f6a_err:.2e},{sd_f6a_sn:.2e}) | coh_brk_err={sd_f6r_err:.2e} | breath_bulk_err={sd_f6b_err:.2e}")
    print(f"    Face-6 Spatial T-Even/S_N  : sp_coh=({sd_spc_t:.2e},{sd_spc_s:.2e}) | sp_innov=({sd_spi_t:.2e},{sd_spi_s:.2e}) | flow_align=({sd_fla_t:.2e},{sd_fla_s:.2e})")
    assert sd_geo_err < 1e-11 and sd_l4_err < 1e-11 and sd_as_err < 1e-11
    # Certify 1D & short-window guards return None cleanly
    sp_1d = probe_spatial_escapement_v80(rng.standard_normal(200))
    fa_1d = probe_flow_alignment_v80([rng.standard_normal(200)], rng.standard_normal(200))
    sp_short = probe_spatial_escapement_v80(rng.standard_normal((30, 4)))
    assert sp_1d["spatial_coh"] is None and fa_1d is None and sp_short["spatial_coh"] is None
    sc_fwd = whole_clock_self_scale(wn[0])
    sc_rev = whole_clock_self_scale(wn[0][::-1])
    sc_err = float(np.max(np.abs(sc_fwd - sc_rev)))
    d_m1 = whole_clock_state_distance(D_b_fwd[:1], D_q_fwd, base_recordings=[wn[0]])
    print(f"    G_SelfScale T-Evenness     : sc_err={sc_err:.2e} | M=1 arcsinh={float(np.median(d_m1['arcsinh_shift'])):.2f} (warn={d_m1['small_baseline_warning']})")
    assert sc_err < 1e-13 and np.all(np.isfinite(d_m1["arcsinh_shift"])) and float(np.median(d_m1["arcsinh_shift"])) < 3.0

    # Certify v8.1-dev RG coarse-graining + Dyadic Spatial & Energy Prisms + 1D guards
    rg2_err = float(np.max(np.abs(rg_coarse_grain_teven(wn[0], 2) - rg_coarse_grain_teven(wn[0][::-1], 2)[::-1])))
    rg4_err = float(np.max(np.abs(rg_coarse_grain_teven(wn[0][:199], 4) - rg_coarse_grain_teven(wn[0][:199][::-1], 4)[::-1])))
    d_sp_t = max(abs(d_fwd["face6_spatial_octaves"][j]["ms_mean"] - d_rev["face6_spatial_octaves"][j]["ms_mean"]) for j in range(4))
    d_sp_s = max(abs(d_fwd["face6_spatial_octaves"][j]["ms_mean"] - d_prm["face6_spatial_octaves"][j]["ms_mean"]) for j in range(4))
    d_en_t = max(abs(d_fwd["face6_energy_octaves"][j]["en_ms_mean"] - d_rev["face6_energy_octaves"][j]["en_ms_mean"]) for j in range(4))
    d_en_s = max(abs(d_fwd["face6_energy_octaves"][j]["en_ms_mean"] - d_prm["face6_energy_octaves"][j]["en_ms_mean"]) for j in range(4))
    d_efa_t = max(abs(d_fwd["face6_energy_flow_align"][j]["efa_mean"] - d_rev["face6_energy_flow_align"][j]["efa_mean"]) for j in range(4))
    d_efa_s = max(abs(d_fwd["face6_energy_flow_align"][j]["efa_mean"] - d_prm["face6_energy_flow_align"][j]["efa_mean"]) for j in range(4))
    d_t3m_t = max(abs(d_fwd["face6_3body_multiscale"][j]["tri_mid_contig"] - d_rev["face6_3body_multiscale"][j]["tri_mid_contig"]) for j in range(4))
    d_t3m_s = max(abs(d_fwd["face6_3body_multiscale"][j]["tri_mid_contig"] - d_prm["face6_3body_multiscale"][j]["tri_mid_contig"]) for j in range(4))
    d_t3f_t = float(np.max(np.abs(d_fwd["face6_3body_flow_align"] - d_rev["face6_3body_flow_align"])))
    d_t3f_s = float(np.max(np.abs(d_fwd["face6_3body_flow_align"] - d_prm["face6_3body_flow_align"])))
    print(f"    v8.1-dev RG & Dyadic Prisms: RG2={rg2_err:.2e} | RG4(odd)={rg4_err:.2e} | sp_dy=({d_sp_t:.2e},{d_sp_s:.2e}) | en_dy=({d_en_t:.2e},{d_en_s:.2e}) | efa=({d_efa_t:.2e},{d_efa_s:.2e})")
    print(f"    v8.1-dev 3-Body Synergistic: tri_mid=({d_t3m_t:.2e},{d_t3m_s:.2e}) | tri_fa=({d_t3f_t:.2e},{d_t3f_s:.2e})")
    cs_f = probe_cross_scale_cascade_v81(wn[0])
    cs_r = probe_cross_scale_cascade_v81(wn[0][::-1])
    cs_z = probe_cross_scale_cascade_v81(-wn[0])
    cs_p = probe_cross_scale_cascade_v81(wn[0][:, perm])
    cs_to = abs(cs_f["cs_nonloc_coh"] + cs_r["cs_nonloc_coh"])
    cs_ze = abs(cs_f["cs_nonloc_coh"] - cs_z["cs_nonloc_coh"])
    cs_sn = abs(cs_f["cs_nonloc_coh"] - cs_p["cs_nonloc_coh"])
    print(f"    v8.1-dev Cross-Scale Gear  : T-ODD={cs_to:.2e} | Z2-EVEN={cs_ze:.2e} | S_N-INV={cs_sn:.2e}")
    assert max(cs_to, cs_ze, cs_sn) < 1e-13
    assert probe_cross_scale_cascade_v81(rng.standard_normal(200))["cs_nonloc_coh"] is None
    pac_t = max(abs(d_fwd["face6_pac"][j]["pac_innov"] - d_rev["face6_pac"][j]["pac_innov"]) for j in range(4))
    pac_s = max(abs(d_fwd["face6_pac"][j]["pac_innov"] - d_prm["face6_pac"][j]["pac_innov"]) for j in range(4))
    pfa_t = float(np.max(np.abs(d_fwd["face6_pac_flow_align"] - d_rev["face6_pac_flow_align"])))
    pfa_s = float(np.max(np.abs(d_fwd["face6_pac_flow_align"] - d_prm["face6_pac_flow_align"])))
    print(f"    v8.5-dev Directed PAC Gear : pac_innov=({pac_t:.2e},{pac_s:.2e}) | pac_fa=({pfa_t:.2e},{pfa_s:.2e})")
    assert max(pac_t, pac_s, pfa_t, pfa_s) < 1e-12
    assert probe_pac_v85(rng.standard_normal(200))["pac_coh"] is None
    assert probe_pac_flow_alignment_v85([rng.standard_normal(200)], rng.standard_normal(200)) is None
    assert max(rg2_err, rg4_err, d_sp_t, d_sp_s, d_en_t, d_en_s, d_efa_t, d_efa_s, d_t3m_t, d_t3m_s, d_t3f_t, d_t3f_s) < 1e-12
    assert probe_dyadic_spatial_prism_v81(rng.standard_normal(200))["ms_mean"] is None
    assert probe_dyadic_energy_prism_v81(rng.standard_normal(200))["en_ms_mean"] is None
    assert probe_dyadic_energy_flow_alignment_v81([rng.standard_normal(200)], rng.standard_normal(200))["efa_mean"] is None
    assert probe_3body_multiscale_v81(rng.standard_normal((200, 2)))["tri_fast"] is None
    assert probe_3body_flow_alignment_v81([rng.standard_normal((200, 2))], rng.standard_normal((200, 2))) is None

    print(f"\n  WATCHMAKER v8.5-DEV (LOCAL MILESTONE) SELF-TEST PASSED in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    _self_test()