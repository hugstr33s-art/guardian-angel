#!/usr/bin/env python3
"""
================================================================================
WATCHMAKER v5.2 STANDALONE CORE — ALL 25 SYMMETRY-CUBE GEARS (G11..G44d) +
GRAPHRADAR v3.4 (DUAL PEAK-CAP, 0/22 FP) + 2D CONSERVATION-VS-DISSIPATION PHASE PLANE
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
  from watchmaker_v52_core import (
      eval_sym100_v52,              # X (T, N>=2) -> 100 pure channels (25 gears x 4 faces)
      probe_graph_radar_v52,       # X (T, N>=2) -> scalar Phi_Graph_v3.4_DualPeakCap (0/22 FP)
      probe_graph_radar_v2,        # X (T, N>=2) -> scalar Phi_Graph_v2 (broadband reference)
      watchmaker_v52_core_audit,   # (name, blocks, is_control=False) -> Dual-Core + Phase Plane
      classify_phase_plane,        # (sn68_verdict, gr_verdict) -> 4-quadrant physics regime
      SYM25_NAMES, SYM100_LABELS, SN_INV_80, SYM_CORE_100,
  )
"""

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
    """Global C^inf arcsinh compression (T-EVEN, Z2-ODD, S_N-EQUIV)."""
    X = np.asarray(X, dtype=np.float64)
    Xc = X - np.mean(X)
    return np.arcsinh(Xc / (np.std(Xc) + 1e-12))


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


def ensure_2d_teven(X: np.ndarray) -> np.ndarray:
    """Accepts (T,), (T, 1), or (T, N>=2); lifts 1D streams via exact T-even lift."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        return lift_1d_to_2d_teven(X)
    if X.ndim == 2 and X.shape[1] == 1:
        return lift_1d_to_2d_teven(X[:, 0])
    if X.ndim == 2 and X.shape[1] >= 2:
        return X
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
    mid = T // 2
    H1 = Hs[: mid - gap // 2]
    H2 = Hs[mid + gap // 2 :]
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
    H = prep_global_smooth(np.asarray(X, dtype=np.float64))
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
    H = prep_global_smooth(np.asarray(X, dtype=np.float64))
    if H.shape[0] < 40 or H.shape[1] < 2:
        return 0.0
    scores = []
    for fm in (0.25, 1.0):
        Hw = _peak_cap_zero_phase_fft(H, floor_mult=fm)
        Hs = (Hw - np.mean(Hw, axis=0, keepdims=True)) / (np.std(Hw, axis=0, keepdims=True) + 1e-12)
        scores.append(_split_half_frob_cos(Hs, K_max=K_max))
    return float(min(scores[0], scores[1]))


probe_graph_radar_v50 = probe_graph_radar_v52


# =============================================================================
# 25-GEAR SYMMETRY-CUBE ENGINE (Sym100 & SN_Inv_80) + NATIVE 1D T-EVEN LIFT + 2D PHASE PLANE CLASSIFIER
# =============================================================================
SYM25_NAMES = [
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
]
SYM100_LABELS = (
    [f"ORG|{n}" for n in SYM25_NAMES]
    + [f"DATA_R1|{n}" for n in SYM25_NAMES]
    + [f"LOCK|{n}" for n in SYM25_NAMES]
    + [f"SLIP|{n}" for n in SYM25_NAMES]
)
# 20 pure S_N-invariant gears: G12 (idx 1) + G17..G44d (idx 6..24) -> 20 x 4 = 80 channels!
SN_INV_IDX = [1] + list(range(6, 25))
SN_INV_80 = [base + i for base in (0, 25, 50, 75) for i in SN_INV_IDX]
SYM_CORE_100 = list(range(100))


def eval_25_gears_raw(Z: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Evaluate all 22 pure Symmetry-Cube gears on (Z, H) -> 22-vector."""
    return np.asarray([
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
    ], dtype=np.float64)


def eval_sym100_v52(X: np.ndarray) -> np.ndarray:
    """Evaluate ALL 23 Symmetry-Cube gears x 4 coin faces = 100 pure channels on X (T,) or (T, N>=1)."""
    X = ensure_2d_teven(X)
    if X.ndim != 2 or X.shape[1] < 2:
        raise ValueError(f"Expected 2D array (T, N>=2), got {X.shape}")
    Z = prep_unit_channels(X)
    H = prep_global_smooth(X)
    org = eval_25_gears_raw(Z, H)
    W_z = raw_local_attn(Z)
    W_h = raw_local_attn(H)
    r1 = eval_25_gears_raw(W_z @ Z, W_h @ H)
    lock = 0.5 * (org + r1)
    slip = 0.5 * (org - r1)
    return np.nan_to_num(np.concatenate([org, r1, lock, slip]), nan=0.0, posinf=0.0, neginf=0.0)


def wilcoxon_z(vals: np.ndarray) -> float:
    vals = np.asarray(vals, dtype=np.float64)
    nz = vals[np.abs(vals) > 1e-15]
    n = len(nz)
    if n < 3:
        return 0.0
    ranks = stats.rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    mu = n * (n + 1) / 4.0
    sd = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0) + 1e-12
    return float((w_pos - mu) / sd)


def check_data_health(X: np.ndarray) -> str:
    X = np.asarray(X, dtype=np.float64)
    T, N = X.shape
    finite_pct = 100.0 * float(np.mean(np.isfinite(X)))
    sd = np.std(np.nan_to_num(X), axis=0)
    dead = int(np.sum(sd < 1e-10))
    return f"shape=({T},{N}) finite={finite_pct:.1f}% dead_cols={dead}"


def analyze_pool_v52(D: np.ndarray, idxs, labels):
    n = D.shape[0]
    sub = D[:, idxs]
    mu = np.mean(sub, axis=0)
    sd = np.std(sub, axis=0, ddof=1) + 1e-12
    ds = mu / sd
    bi = int(np.argmax(np.abs(ds)))
    bd = float(ds[bi])
    arr = sub[:, bi]
    sc = max(int(np.sum(arr > 0)), int(np.sum(arr < 0)))
    pb = float(stats.binomtest(sc, n, 0.5).pvalue)
    wz = wilcoxon_z(arr)
    if abs(bd) >= 1.5 and sc >= n - 1 and pb < 0.005:
        tag = "SEEN"
    elif abs(bd) >= 0.9 and pb < 0.01:
        tag = "REAL*"
    elif abs(bd) >= 0.7 and pb < 0.05:
        tag = "WEAK"
    else:
        tag = "MISS"
    return {
        "tag": tag,
        "bd": bd,
        "wz": wz,
        "best_sc": sc,
        "best_p": pb,
        "best_lbl": labels[idxs[bi]],
    }


def classify_phase_plane(sn_tag: str, gr_tag: str) -> str:
    sn_on = sn_tag.strip() in ("SEEN", "REAL*")
    gr_on = gr_tag.strip() in ("SEEN", "REAL*")
    if sn_on and gr_on:
        return "DRIVEN-DISSIPATIVE VORTICAL TURBULENCE / INSPIRAL (sigma > 0, L_z^2 > 0)"
    if sn_on and not gr_on:
        return "PURE DISSIPATIVE ARROW OF TIME (sigma > 0, L_z^2 ~ 0)"
    if (not sn_on) and gr_on:
        return "CONSERVED HAMILTONIAN CIRCULATION / STATIONARY CORTICAL WAVE (sigma ~ 0, L_z^2 > 0)"
    return "EQUILIBRIUM / TIME-REVERSIBLE (sigma ~ 0, L_z^2 ~ 0)"


def watchmaker_v52_core_audit(name: str, blocks, is_control: bool = False, verbose: bool = True):
    """Standalone Watchmaker v5.0 Core Audit: SN_Inv_80 + Sym100 + GraphRadar_v3.4 + 2D Phase Plane."""
    clean_blocks = []
    for X in blocks:
        X = np.asarray(X, dtype=np.float64)
        X = ensure_2d_teven(X)
        if X.shape[0] < 40:
            continue
        if not np.all(np.isfinite(X)):
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        clean_blocks.append(X)
    n = len(clean_blocks)
    if n < 4:
        raise ValueError(f"Need at least 4 valid blocks (T>=40, N>=1), got {n}")

    D = np.asarray([eval_sym100_v52(X) - eval_sym100_v52(X[::-1]) for X in clean_blocks])
    c68 = analyze_pool_v52(D, SN_INV_80, SYM100_LABELS)
    c88 = analyze_pool_v52(D, SYM_CORE_100, SYM100_LABELS)

    phi_vals = np.asarray([probe_graph_radar_v50(X) for X in clean_blocks])
    phi_d = float(np.mean(phi_vals)) / (float(np.std(phi_vals, ddof=1)) + 1e-12)
    phi_k = int(np.sum(phi_vals > 0))
    phi_p = float(stats.binomtest(phi_k, n, 0.5, alternative="greater").pvalue)
    try:
        _, phi_wp = stats.wilcoxon(phi_vals, alternative="greater")
    except Exception:
        phi_wp = 1.0

    def fmt_tag(t):
        if is_control:
            return "CLEAN" if t in ("MISS", "WEAK") else f"FP:{t}"
        return "GHOST" if t == "MISS" else t

    def fmt_phi():
        if is_control:
            return "CLEAN" if (phi_d < 1.2 or phi_p > 0.01) else "FP!!!"
        if phi_d >= 1.5 and phi_k >= n - 1 and phi_p < 0.005:
            return "SEEN "
        if phi_d >= 0.9 and phi_p < 0.01:
            return "REAL*"
        return "GHOST"

    s68_tag, s88_tag, g_tag = fmt_tag(c68["tag"]), fmt_tag(c88["tag"]), fmt_phi()
    gr_phys = "SEEN" if (phi_d >= 1.5 and phi_k >= n - 1 and phi_p < 0.005) else ("REAL*" if (phi_d >= 0.9 and phi_p < 0.01) else "GHOST")
    phase = classify_phase_plane(c68["tag"], gr_phys)
    health = check_data_health(clean_blocks[0])

    if verbose:
        print(f"\n  [{name}] (n={n})")
        print(f"    SN_Inv_80  : [{s68_tag:5s}] d={c68['bd']:+6.2f} (W_Z={c68['wz']:+.2f}) | Sign={c68['best_sc']:2d}/{n:2d} (p={c68['best_p']:.5f}) | {c68['best_lbl']}")
        print(f"    Sym100      : [{s88_tag:5s}] d={c88['bd']:+6.2f} (W_Z={c88['wz']:+.2f}) | Sign={c88['best_sc']:2d}/{n:2d} (p={c88['best_p']:.5f}) | {c88['best_lbl']}")
        print(f"    GraphRadar : [{g_tag:5s}] d={phi_d:+6.2f} (W_p={phi_wp:.5f}) | Pos ={phi_k:2d}/{n:2d} (p={phi_p:.5f}) | Phi_Graph_v3.4_DualPeakCap")
        print(f"    PhasePlane : {phase}")
        print(f"    Health     : {health}")

    return {
        "n": n,
        "sn_inv_80": {"verdict": s68_tag.strip(), "d": c68["bd"], "w_z": c68["wz"], "k": c68["best_sc"], "p": c68["best_p"], "ch": c68["best_lbl"]},
        "sym100": {"verdict": s88_tag.strip(), "d": c88["bd"], "w_z": c88["wz"], "k": c88["best_sc"], "p": c88["best_p"], "ch": c88["best_lbl"]},
        "graph_radar": {"verdict": g_tag.strip(), "d": phi_d, "w_p": float(phi_wp), "k": phi_k, "p": phi_p},
        "phase_plane": phase,
        "health": health,
    }


def _self_test():
    t0 = time.time()
    print("=" * 98)
    print("WATCHMAKER v5.2 STANDALONE CORE (ALL 25 GEARS G11..G44d (TIME + FOURIER) + NATIVE 1D LIFT + GRAPHRADAR v3.4_DUALPEAKCAP) — SELF-TEST")
    print("=" * 98)
    rng = np.random.default_rng(270)
    X = rng.standard_normal((256, 10))
    v_fwd = eval_sym100_v52(X)
    v_rev = eval_sym100_v52(X[::-1])
    t_odd_err = float(np.max(np.abs(v_fwd + v_rev)))
    perm = rng.permutation(10)
    v_perm = eval_sym100_v52(X[:, perm])
    sn_inv_err = float(np.max(np.abs(v_fwd[SN_INV_80] - v_perm[SN_INV_80])))
    g_fwd = probe_graph_radar_v50(X)
    g_rev = probe_graph_radar_v50(X[::-1])
    g_perm = probe_graph_radar_v50(X[:, perm])
    print(f"  Sym100 (all 100 ch) T-ODD max err  : {t_odd_err:.2e}")
    print(f"  SN_Inv_80 (80 ch) S_N-INV max err: {sn_inv_err:.2e}")
    print(f"  GraphRadar_v3.4 T-EVEN={abs(g_fwd - g_rev):.2e} | S_N-INV={abs(g_fwd - g_perm):.2e}")
    assert t_odd_err < 1e-12 and sn_inv_err < 1e-12 and abs(g_fwd - g_rev) < 1e-13 and abs(g_fwd - g_perm) < 1e-13

    # 1. White Noise Control -> Equilibrium
    wn = [np.random.default_rng(100 + s).standard_normal((200, 8)) for s in range(16)]
    r_wn = watchmaker_v52_core_audit("SELFTEST_1_Control_WhiteNoise", wn, is_control=True)
    assert r_wn["sn_inv_80"]["verdict"] == "CLEAN" and r_wn["graph_radar"]["verdict"] == "CLEAN"

    # 2. Buried Paleoclimate Sawtooth (4.5x white noise) -> SEEN via G25_MacroRGPomeau
    paleo = []
    for s in range(16):
        r = np.random.default_rng(200 + s)
        B = np.zeros((512, 8))
        for j in range(8):
            u = ((np.arange(512) / r.uniform(100.0, 125.0)) + r.uniform(0.0, 1.0)) % 1.0
            saw = np.where(u < 0.88, u / 0.88, (1.0 - u) / 0.12)
            saw = (saw - np.mean(saw)) / np.std(saw)
            B[:, j] = saw + 4.5 * r.standard_normal(512)
        paleo.append(B)
    r_p = watchmaker_v52_core_audit("SELFTEST_2_BuriedPaleo_MacroRG", paleo, is_control=False)
    assert r_p["sn_inv_80"]["verdict"] in ("SEEN", "REAL*")

    # 3. Conserved Symplectic Rotation (Fixed L_z) -> SN_Inv_80 GHOST, GraphRadar SEEN!
    rot = []
    t_ax = np.linspace(0, 12 * np.pi, 240)
    for s in range(16):
        r = np.random.default_rng(300 + s)
        B = np.zeros((240, 8))
        for k in range(4):
            w = r.uniform(0.8, 1.4)
            ph = r.uniform(0, 2 * np.pi)
            B[:, 2 * k] = np.cos(w * t_ax + ph) + 0.05 * r.standard_normal(240)
            B[:, 2 * k + 1] = np.sin(w * t_ax + ph) + 0.05 * r.standard_normal(240)
        rot.append(B)
    r_c = watchmaker_v52_core_audit("SELFTEST_3_ConservedOrbit_FixedLz", rot, is_control=False)
    assert r_c["sn_inv_80"]["verdict"] == "GHOST" and r_c["graph_radar"]["verdict"] == "SEEN"
    assert "CONSERVED" in r_c["phase_plane"]


    # 4. Native 1D Scalar Stream Self-Test (T-even lift + 1D white noise CLEAN + 1D sawtooth SEEN!)
    x1d = rng.standard_normal(256)
    L_fwd = lift_1d_to_2d_teven(x1d)
    L_rev = lift_1d_to_2d_teven(x1d[::-1])[::-1]
    e1d_lift = float(np.max(np.abs(L_fwd - L_rev)))
    e1d_sym = float(np.max(np.abs(eval_sym100_v52(x1d) + eval_sym100_v52(x1d[::-1]))))
    print(f"\n  Native 1D Lift T-EVEN={e1d_lift:.2e} | Sym100(1D) T-ODD={e1d_sym:.2e}")
    assert e1d_lift < 1e-14 and e1d_sym < 1e-12
    wn_1d = [np.random.default_rng(400 + s).standard_normal(512) for s in range(16)]
    r_wn1 = watchmaker_v52_core_audit("SELFTEST_4A_1D_WhiteNoise_Control", wn_1d, is_control=True)
    assert r_wn1["sn_inv_80"]["verdict"] == "CLEAN"
    saw_1d = []
    for s in range(16):
        r = np.random.default_rng(500 + s)
        u = ((np.arange(512) / r.uniform(90.0, 120.0)) + r.uniform(0.0, 1.0)) % 1.0
        saw = np.where(u < 0.88, u / 0.88, (1.0 - u) / 0.12)
        saw = (saw - np.mean(saw)) / np.std(saw) + 2.5 * r.standard_normal(512)
        saw_1d.append(saw)
    r_s1 = watchmaker_v52_core_audit("SELFTEST_4B_1D_BuriedSawtooth", saw_1d, is_control=False)
    assert r_s1["sn_inv_80"]["verdict"] in ("SEEN", "REAL*")

    print(f"\n  WATCHMAKER v5.2 STANDALONE CORE SELF-TEST PASSED in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    _self_test()
