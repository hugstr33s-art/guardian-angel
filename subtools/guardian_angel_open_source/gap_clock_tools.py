#!/usr/bin/env python3
"""
================================================================================
WATCHMAKER v5.2 GAP-PHYSICS TOOLS (STANDALONE — POWERED BY watchmaker_v52_core)
================================================================================
Tools for handling, auditing, and filling missing data gaps (NaNs / dropouts)
without EVER injecting a fake arrow of time:
  1. symmetric_gap_bridge(X)                 -> Exact T-even linear gap bridge (NEVER ffill!)
  2. score_gap_candidates(ref, gapped, cands)-> Zero-parameter v5.2 SN_Inv_80 + GraphRadar v3.4 judge
  3. infill_gap_rewind_fastforward(X)        -> Bidirectional fast-forward + rewind C1 blend
  4. infill_gap_clock_guided(X, ref)         -> Clock-guided Dirichlet sine-mode gap refinement
"""

import os
import sys
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import watchmaker_v52_core as core


def symmetric_gap_bridge(X: np.ndarray):
    """Strictly T-even linear bridge across interior NaN/Inf gaps (NEVER ffill!)."""
    X = np.asarray(X, dtype=np.float64).copy()
    T, N = X.shape
    n_bad = int(np.sum(~np.isfinite(X)))
    t_idx = np.arange(T, dtype=np.float64)
    for j in range(N):
        col = X[:, j]
        good = np.isfinite(col)
        if np.all(good):
            continue
        if not np.any(good):
            X[:, j] = 0.0
            continue
        X[:, j] = np.interp(t_idx, t_idx[good], col[good])
    pct = 100.0 * n_bad / float(max(1, T * N))
    return X, {"missing_cells": n_bad, "missing_pct": pct}


def _clock_fingerprint_v52(X: np.ndarray):
    v = core.eval_sym100_v52(X) - core.eval_sym100_v52(X[::-1])
    g = core.probe_graph_radar_v52(X)
    return v, g


def score_gap_candidates(X_intact_ref: np.ndarray, X_gapped: np.ndarray, candidates: dict):
    """Zero-parameter local-gap physics judge powered by Watchmaker v5.2 SN_Inv_80 + GraphRadar v3.4."""
    ref_clean, _ = symmetric_gap_bridge(X_intact_ref)
    v_ref_full, g_ref = _clock_fingerprint_v52(ref_clean)
    v_ref = v_ref_full[core.SN_INV_80]
    ref_norm = float(np.linalg.norm(v_ref)) + 1e-12

    Xg = np.asarray(X_gapped, dtype=np.float64)
    T = len(Xg)
    bad_rows = np.where(~np.all(np.isfinite(Xg), axis=1))[0]
    if len(bad_rows) > 0:
        g0, g1 = int(bad_rows[0]), int(bad_rows[-1]) + 1
        pad = max(12, (48 - (g1 - g0)) // 2)
        w0, w1 = max(0, g0 - pad), min(T, g1 + pad)
    else:
        w0, w1 = 0, T

    results = []
    for cname, Xc in candidates.items():
        Xc_clean, _ = symmetric_gap_bridge(Xc)
        loc = Xc_clean[w0:w1]
        v_c_full, g_c = _clock_fingerprint_v52(loc)
        v_c = v_c_full[core.SN_INV_80]
        c_norm = float(np.linalg.norm(v_c)) + 1e-12
        cos_sim = float(np.dot(v_ref, v_c) / (ref_norm * c_norm))
        rel_l2 = float(np.linalg.norm(v_c - v_ref) / ref_norm)
        loss = (1.0 - cos_sim) + 0.5 * rel_l2 + 0.25 * abs(g_c - g_ref)
        results.append({
            "name": cname,
            "clock_physics_loss": loss,
            "sym100_cos": cos_sim,
            "graph_radar": g_c,
        })
    results.sort(key=lambda r: r["clock_physics_loss"])
    return results


def _fit_ar_propagator(X: np.ndarray, order: int = 3, ridge: float = 1e-2):
    T, N = X.shape
    rows_A, rows_Y = [], []
    for t in range(order, T):
        seg = X[t - order : t + 1]
        if np.all(np.isfinite(seg)):
            rows_A.append(np.concatenate([seg[:-1].reshape(-1), [1.0]]))
            rows_Y.append(seg[-1])
    if len(rows_A) < order * N + 4:
        return None
    A = np.asarray(rows_A)
    Y = np.asarray(rows_Y)
    reg = ridge * np.eye(A.shape[1])
    reg[-1, -1] = 1e-6
    return np.linalg.solve(A.T @ A + reg, A.T @ Y)


def _rollout_ar(X: np.ndarray, W: np.ndarray, order: int, gap_start: int, gap_end: int):
    out = X.copy()
    for t in range(gap_start, gap_end):
        if t < order:
            continue
        feat = np.concatenate([out[t - order : t].reshape(-1), [1.0]])
        out[t] = feat @ W
    return out


def infill_gap_rewind_fastforward(X_gapped: np.ndarray, order: int = 3, ridge: float = 0.05):
    X = np.asarray(X_gapped, dtype=np.float64).copy()
    T, N = X.shape
    lin, _ = symmetric_gap_bridge(X)
    bad_rows = np.where(~np.all(np.isfinite(X), axis=1))[0]
    if len(bad_rows) == 0:
        return lin, {"best_method": "NoGap", "clock_ranking": []}
    g0, g1 = int(bad_rows[0]), int(bad_rows[-1]) + 1

    W_fwd = _fit_ar_propagator(X, order=order, ridge=ridge)
    W_bwd = _fit_ar_propagator(X[::-1], order=order, ridge=ridge)
    if W_fwd is None or W_bwd is None:
        return lin, {"best_method": "SymmetricLinearBridge", "clock_ranking": []}

    ff = _rollout_ar(lin, W_fwd, order, g0, g1)
    rw = _rollout_ar(lin[::-1], W_bwd, order, T - g1, T - g0)[::-1]

    u = np.linspace(0.0, 1.0, g1 - g0)[:, None]
    w_cos = 0.5 * (1.0 + np.cos(np.pi * u))
    blend = lin.copy()
    blend[g0:g1] = w_cos * ff[g0:g1] + (1.0 - w_cos) * rw[g0:g1]

    ref = X[:g0] if g0 >= (T - g1) else X[g1:]
    cands = {"BiDir_Blend": blend, "FastForward": ff, "Rewind": rw, "Symmetric_Linear": lin}
    if len(ref) >= 48:
        ranked = score_gap_candidates(ref, X, cands)
        best = ranked[0]["name"]
        return cands[best], {"best_method": best, "clock_ranking": ranked}
    return blend, {"best_method": "BiDir_Blend", "clock_ranking": []}


def infill_gap_clock_guided(X_gapped: np.ndarray, X_intact_ref: np.ndarray, n_modes: int = 4):
    X = np.asarray(X_gapped, dtype=np.float64).copy()
    lin, _ = symmetric_gap_bridge(X)
    bad_rows = np.where(~np.all(np.isfinite(X), axis=1))[0]
    if len(bad_rows) == 0:
        return lin, {"loss": 0.0}
    g0, g1 = int(bad_rows[0]), int(bad_rows[-1]) + 1
    L = g1 - g0
    N = X.shape[1]
    u = np.linspace(0.0, 1.0, L + 2)[1:-1]
    basis = np.column_stack([np.sin(m * np.pi * u) for m in range(1, n_modes + 1)])

    ref_clean, _ = symmetric_gap_bridge(X_intact_ref)
    v_ref, _ = _clock_fingerprint_v52(ref_clean)
    ref_norm = float(np.linalg.norm(v_ref)) + 1e-12
    scale = np.std(ref_clean, axis=0, keepdims=True) + 1e-12

    def obj(params):
        C = params.reshape(n_modes, N)
        cand = lin.copy()
        cand[g0:g1] = lin[g0:g1] + (basis @ C) * scale
        v_c = core.eval_sym100_v52(cand) - core.eval_sym100_v52(cand[::-1])
        return float(np.linalg.norm(v_c - v_ref) / ref_norm) + 0.05 * float(np.mean(C * C))

    res = minimize(obj, np.zeros(n_modes * N), method="Powell", options={"maxiter": 40, "ftol": 1e-3})
    C_opt = res.x.reshape(n_modes, N)
    out = lin.copy()
    out[g0:g1] = lin[g0:g1] + (basis @ C_opt) * scale
    return out, {"loss": float(res.fun)}


def _self_test():
    print("=" * 90)
    print("WATCHMAKER v5.2 GAP-PHYSICS TOOLS — SELF-TEST")
    print("=" * 90)
    rng = np.random.default_rng(77)
    X = rng.standard_normal((240, 6))
    X[100:120, :] = np.nan
    b1, _ = symmetric_gap_bridge(X)
    b2, _ = symmetric_gap_bridge(X[::-1])
    sym_err = float(np.max(np.abs(b1 - b2[::-1])))
    print(f"  symmetric_gap_bridge exact T-EVEN err: {sym_err:.2e}")
    assert sym_err < 1e-14

    T, N = 320, 6
    Z = np.zeros((T, N))
    for j in range(N):
        z = 0.0
        for t in range(T):
            z *= 0.85
            if rng.random() < 0.08:
                z += rng.exponential(2.0)
            Z[t, j] = z
    ref = Z[:160]
    seg = Z[160:].copy()
    gapped = seg.copy()
    gapped[40:120, :] = np.nan
    lin, _ = symmetric_gap_bridge(gapped)
    rev_fill = seg.copy()
    rev_fill[40:120, :] = seg[40:120, :][::-1]
    ranked = score_gap_candidates(ref, gapped, {"True_Physics": seg, "Linear_Bridge": lin, "Time_Reversed": rev_fill})
    print("  Gap Candidate Ranking (v5.2 SN_Inv_80 + GraphRadar v3.4):")
    for r in ranked:
        print(f"    {r['name']:15s} | loss={r['clock_physics_loss']:.4f} | Sym100_cos={r['sym100_cos']:+.3f}")
    assert ranked[0]["name"] == "True_Physics"
    print("  GAP-PHYSICS SELF-TEST PASSED!")


if __name__ == "__main__":
    _self_test()
