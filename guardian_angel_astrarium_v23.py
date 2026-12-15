#!/usr/bin/env python3
"""
Guardian-Angel × Chronostic Astrarium v2.3.0 (Hepta-Sphere 84-Clock Perinatal & Neonatal Research Monitor)
===========================================================================================================
Authors: Christopher Daniel Kelley, Soren, & Kestrel

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
Do not use for clinical diagnosis, alarm escalation, or patient care without formal clinical validation
and regulatory approval (e.g., FDA clearance / CE marking).

Powered by compiled Chronostic Astrarium v2.3.0 (7-Sphere Centered Octahedron = 84 coupled pure-math
clocks, 10-band Face 8 Shell, Nyquist HF + Common-Mode Rejection) with unclamped Watchmaker v9.2
Pillar 7 PAC across three de-identified perinatal/neonatal research modes:

  1. `nicu_eeg_hepta` (Helsinki 19-ch NICU Neonatal Seizure EEG — Pass 343 verified on n=32 babies):
       Maps 10-20 neonatal EEG + ECG/Resp onto the 7 Spheres (Core, ±X, ±Y, ±Z).
       - Composite High-Sensitivity Score `(-mean_cort_act/4) + pac`: 0.8760 AUROC (28/32, p = 1.73e-06)
       - Pure-Nonlinear Trio `(-max_nl_lock) + (-dipole/4) + pac`: 0.8584 AUROC vs 0.5293 clone (+0.3291 NL Gap)

  2. `womb_arrhythmia_hepta` (PhysioNet `nifeadb` Raw 5-ch Fetal ECG — verified on 12 ARR vs 14 NR):
       Mounts maternal Chest ECG at Core and 4 Abdominal leads across ±X/±Y satellites.
       - `v23_max_E_S`: 0.7470 AUROC (p = 3.49e-02), outperforming flat single-sphere baselines.

  3. `birth_watch_ctg_hepta_v23` (PhysioNet `ctu-uhb-ctgdb` Intrapartum Fetal Labor CTG — FHR + UC):
       Tracks rolling Stage 1 -> Stage 2 trajectories on the full 7-Sphere Astrarium v2.3.0 with
       zero-preset unified multi-channel geometry (CALM / WATCH / ELEVATED / HIGH).

Usage:
  python3 guardian_angel_astrarium_v23.py --self-test
  python3 guardian_angel_astrarium_v23.py --mode nicu --edf recording.edf --html-report nicu_report.html
  python3 guardian_angel_astrarium_v23.py --mode ctg --csv labor_ctg.csv --html-report ctg_report.html
  python3 guardian_angel_astrarium_v23.py --mode womb --csv fetal_5ch.csv
"""

import argparse
import html
import json
import math
import os
import sys
import time
import numpy as np

# Auto-detect sealed v2.3.0 / Watchmaker v9.2 engine paths (local or sibling repos)
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from guardian_angel_paths import ensure_engine_paths
ensure_engine_paths()

from astrarium_v2 import AstrariumV2
import watchmaker_v92_core as wm

CORTICAL_SPHERES = ("Core", "+X", "-X", "+Y", "-Y")


def _fval(x, default=0.0):
    return default if x is None else float(x)


def compute_unified_severity(channel_z: dict, guardrail_alerts: list, consec_watch: int) -> dict:
    """
    Zero-preset, pure-geometry multi-channel severity readout shared across
    Birth-Watch, Night-Watch, and Heart-Watch.
    Combines positive departures across all orthogonal channels via Euclidean norm:
      unified_z = sqrt(sum(max(0, z_k)^2))
    so a strong departure on ANY physical channel is never diluted by quiet channels,
    while simultaneous multi-channel departures reinforce naturally.
    Reports all tiers at once (CALM / WATCH / ELEVATED / HIGH / ARTIFACT_GUARDRAIL).
    """
    clean_z = {k: round(float(v), 3) for k, v in channel_z.items()}
    pos_sq = [max(0.0, float(v)) ** 2 for v in channel_z.values()]
    unified_z = math.sqrt(sum(pos_sq)) if pos_sq else 0.0
    fired = [k for k, v in sorted(channel_z.items(), key=lambda kv: -float(kv[1])) if float(v) >= 1.50]

    if guardrail_alerts:
        tier = "ARTIFACT_GUARDRAIL"
        new_consec = 0
    elif unified_z >= 1.60:
        new_consec = consec_watch + 1
        if unified_z >= 3.00 and new_consec >= 2:
            tier = "HIGH"
        elif unified_z >= 2.20 and new_consec >= 2:
            tier = "ELEVATED"
        else:
            tier = "WATCH"
    else:
        tier = "CALM"
        new_consec = 0

    return {
        "unified_z": round(unified_z, 3),
        "tier": tier,
        "alert": tier in ("ELEVATED", "HIGH"),
        "consec_watch": new_consec,
        "channels_fired": fired,
        "channel_z": clean_z,
    }


def read_local_edf(path: str, max_channels: int = 24):
    """Pure-Python standard EDF reader (zero external EDF dependencies)."""
    with open(path, "rb") as f:
        hdr = f.read(256)
        hdr_bytes = int(hdr[184:192].decode("ascii").strip())
        n_records = int(hdr[236:244].decode("ascii").strip())
        rec_dur = float(hdr[244:252].decode("ascii").strip())
        ns = int(hdr[252:256].decode("ascii").strip())
        sh = f.read(hdr_bytes - 256)

        def _field(offset, width):
            return [sh[offset + i * width : offset + (i + 1) * width].decode("ascii", "ignore").strip() for i in range(ns)]

        labels = _field(0, 16)
        phys_min = [float(x) for x in _field(104 * ns, 8)]
        phys_max = [float(x) for x in _field(112 * ns, 8)]
        dig_min = [float(x) for x in _field(120 * ns, 8)]
        dig_max = [float(x) for x in _field(128 * ns, 8)]
        n_samp = [int(x) for x in _field(216 * ns, 8)]
        raw = np.frombuffer(f.read(), dtype="<i2")

    ch_offsets = np.cumsum([0] + n_samp)
    rec_tot = sum(n_samp)
    sps0 = n_samp[0]
    valid_idx = [i for i in range(ns) if n_samp[i] == sps0][:max_channels]
    fs_raw = sps0 / max(rec_dur, 1e-6)
    out = np.zeros((n_records * sps0, len(valid_idx)), dtype=np.float64)
    for r_i in range(n_records):
        base = r_i * rec_tot
        for col, c in enumerate(valid_idx):
            seg = raw[base + ch_offsets[c] : base + ch_offsets[c + 1]].astype(np.float64)
            scale = (phys_max[c] - phys_min[c]) / (dig_max[c] - dig_min[c] + 1e-12)
            out[r_i * sps0 : (r_i + 1) * sps0, col] = (seg - dig_min[c]) * scale + phys_min[c]
    return out, fs_raw, [labels[c] for c in valid_idx]


def load_recording(path: str):
    """Load an EDF, CSV, TXT, NPY, or NPZ multichannel recording as (data[T, C], fs_or_None, ch_names_or_None)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".edf":
        return read_local_edf(path)
    if ext == ".npy":
        arr = np.asarray(np.load(path), dtype=np.float64)
        return (arr[:, None] if arr.ndim == 1 else arr), None, None
    if ext == ".npz":
        z = np.load(path)
        arr = np.asarray(z[z.files[0]], dtype=np.float64)
        return (arr[:, None] if arr.ndim == 1 else arr), None, None
    ch_names = None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline().strip()
    sep = "," if "," in first else None
    parts = first.split(",") if sep == "," else first.split()
    skip = 0
    try:
        [float(p) for p in parts]
    except ValueError:
        ch_names = [p.strip() for p in parts]
        skip = 1
    arr = np.loadtxt(path, delimiter=sep, skiprows=skip, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr, None, ch_names


def spectral_clone_bridged(X: np.ndarray, seed: int = 42) -> np.ndarray:
    """Endpoint-bridged phase-randomized spectral clone preserving linear power & endpoints."""
    X = np.asarray(X, dtype=np.float64)
    T, _ = X.shape
    t = np.linspace(0.0, 1.0, T)[:, None]
    trend = X[0:1, :] * (1.0 - t) + X[-1:, :] * t
    det = X - trend
    rng = np.random.default_rng(seed)
    F = np.fft.rfft(det, axis=0)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(F.shape[0], 1))
    phases[0, 0] = 0.0
    if T % 2 == 0:
        phases[-1, 0] = 0.0
    return np.fft.irfft(F * np.exp(1j * phases), n=T, axis=0) + trend


def prep_teven_window(X: np.ndarray, rg_factor: int = 4) -> np.ndarray:
    """T-even coarse-graining and robust per-channel z-normalization (for AC-coupled EEG/ECG)."""
    X = np.asarray(X, dtype=np.float64)
    if rg_factor > 1 and X.shape[0] >= rg_factor * 64:
        X = wm.rg_coarse_grain_teven(X, rg_factor)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return (X - np.median(X, axis=0)) / (np.std(X, axis=0) + 1e-8)


def fit_home_scaler(windows: list, rg_factor: int = 1) -> tuple:
    """Compute patient-specific baseline (median, std) for DC/level-bearing vitals (HR, MAP, SpO2, FHR)."""
    arrs = []
    for w in windows:
        X = np.asarray(w, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        if rg_factor > 1 and X.shape[0] >= rg_factor * 64:
            X = wm.rg_coarse_grain_teven(X, rg_factor)
        arrs.append(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))
    cat = np.vstack(arrs)
    med = np.median(cat, axis=0)
    raw_std = np.std(cat, axis=0)
    # Guard near-constant baseline channels (e.g., flat SpO2=99% or Temp=37.0) against 1-LSB blowup
    std = np.where(raw_std < 1e-2, 1.0, raw_std)
    return med, std


def apply_home_scaler(X: np.ndarray, med: np.ndarray, std: np.ndarray, rg_factor: int = 1) -> np.ndarray:
    """Home-anchored T-even standardization preserving slow physiological drift relative to patient baseline."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if rg_factor > 1 and X.shape[0] >= rg_factor * 64:
        X = wm.rg_coarse_grain_teven(X, rg_factor)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return (X - med) / std


def map_1020_to_hepta(sig_win: np.ndarray, ch_names: list = None) -> dict:
    """Map 19-ch clinical 10-20 neonatal EEG (+ optional ECG/Resp) to 7 AstrariumV2 spheres."""
    X = np.asarray(sig_win, dtype=np.float64)
    if ch_names is None or len(ch_names) != X.shape[1]:
        splits = np.array_split(np.arange(X.shape[1]), 5) if X.shape[1] >= 5 else [np.arange(X.shape[1])] * 5
        g_mean = np.mean(X, axis=1, keepdims=True)
        g_std = np.std(X, axis=1, keepdims=True)
        return {
            "Core": X[:, splits[0]],
            "+X":   X[:, splits[1]],
            "-X":   X[:, splits[2]],
            "+Y":   X[:, splits[3]],
            "-Y":   X[:, splits[4]],
            "+Z":   np.hstack([g_mean, g_std]),
            "-Z":   np.hstack([g_mean, g_std]),
        }

    def _pick(keys):
        idx = [i for i, c in enumerate(ch_names) if any(k in str(c).upper() for k in keys)]
        return X[:, idx] if len(idx) >= 2 else X[:, :min(3, X.shape[1])]

    eeg_idx = [i for i, c in enumerate(ch_names) if "EEG" in str(c).upper()]
    eeg_all = X[:, eeg_idx] if len(eeg_idx) >= 2 else X
    g_mean = np.mean(eeg_all, axis=1, keepdims=True)
    g_std = np.std(eeg_all, axis=1, keepdims=True)
    auto = _pick(["ECG", "EKG", "RESP"])
    if auto.shape[1] < 2:
        auto = np.hstack([auto, g_std])
    return {
        "Core": _pick(["CZ", "FZ", "PZ", "C3", "C4"]),
        "+X":   _pick(["T4", "F8", "T6"]),
        "-X":   _pick(["T3", "F7", "T5"]),
        "+Y":   _pick(["FP1", "FP2", "F3", "F4"]),
        "-Y":   _pick(["O1", "O2", "P3", "P4"]),
        "+Z":   auto,
        "-Z":   np.hstack([g_mean, g_std]),
    }


def map_fetal_ecg_to_hepta(sig_win: np.ndarray) -> dict:
    """Mount 5-ch maternal Chest (ch 0) at Core + 4 Abdominal leads across ±X/±Y satellites."""
    W = np.asarray(sig_win, dtype=np.float64)
    c0 = W[:, 0:1]
    abd = W[:, 1:] if W.shape[1] > 1 else W
    na = abd.shape[1]
    return {
        "Core": np.hstack([c0, np.mean(abd, axis=1, keepdims=True)]),
        "+X":   abd[:, 0:min(2, na)],
        "-X":   abd[:, max(0, na - 2):],
        "+Y":   abd[:, ::2] if na >= 2 else abd,
        "-Y":   abd[:, 1::2] if na >= 2 else abd,
        "+Z":   np.hstack([c0, np.std(abd, axis=1, keepdims=True)]),
        "-Z":   abd,
    }


def _teven_smooth(x: np.ndarray, k: int) -> np.ndarray:
    """Symmetric T-even moving average (reflect-padded, zero causal leak)."""
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    ker = np.ones(2 * pad + 1, dtype=np.float64) / (2 * pad + 1)
    return np.convolve(xp, ker, mode="valid")[:len(x)]


def map_ctg_to_hepta(ctg_win: np.ndarray) -> dict:
    """Mount 2-ch Intrapartum CTG (FHR, UC) onto 7-Sphere AstrariumV2 v2.3.0 (T-even, zero lag skew)."""
    W = np.asarray(ctg_win, dtype=np.float64)
    fhr = W[:, 0]
    uc = W[:, 1] if W.shape[1] > 1 else np.zeros_like(fhr)
    fhr_s1 = _teven_smooth(fhr, 15)
    fhr_s2 = _teven_smooth(fhr, 61)
    fhr_hf = fhr - fhr_s1
    uc_s = _teven_smooth(uc, 31)
    uc_hf = uc - uc_s
    hrv_env = _teven_smooth(fhr_hf ** 2, 31)
    return {
        "Core": np.column_stack([fhr, uc]),
        "+X":   np.column_stack([fhr_s1, fhr_s2]),
        "-X":   np.column_stack([fhr_hf, hrv_env]),
        "+Y":   np.column_stack([uc, uc_s]),
        "-Y":   np.column_stack([uc_hf, fhr * uc]),
        "+Z":   np.column_stack([fhr + uc, fhr - uc]),
        "-Z":   np.column_stack([fhr ** 2, uc ** 2]),
    }


def _ctg_raw_metrics(r2: dict) -> dict:
    gs = r2["grand_outer_shell"]
    tf = gs["time_field"]
    hg = gs["hepta_geometry"]
    spec = gs.get("spectrum_vs_home") or {}
    fa_mean = _fval(spec.get("fa_mean"), 1.0)
    flow_align = _fval(spec.get("flow_align"), 1.0)
    dip_vec = hg.get("dipole_xyz") or [0.0, 0.0, 0.0]
    return {
        "fa_drop": max(0.0, 1.0 - 0.5 * (fa_mean + flow_align)),
        "fleet_R": _fval(tf.get("fleet_R")),
        "abs_tau": abs(_fval(tf.get("fleet_tau"))),
        "dipole": float(np.linalg.norm(dip_vec)),
    }


class GuardianAngelAstrariumV23:
    """Unified Perinatal & Neonatal Research Monitor powered by Chronostic Astrarium v2.3.0 (84 Clocks)."""

    def to_v4_member_frame(self, window: np.ndarray, seed: int = 0) -> np.ndarray:
        """Export this organ window as a v4 Helic Edition compliant (12, 7, 128, 2) float64 tensor."""
        from guardian_angel_v4_helic import to_v4_member_frame as _to_v4
        return _to_v4(window, modality="generic", seed=seed)

    def __init__(self):
        self.v2_nicu = None
        self.ch_names = None
        self.v2_ctg = None
        self._ctg_base_stats = {}
        self._ctg_consec = 0

    def reset_causal_state(self):
        """Reset causal shell memory across active engines while keeping cached Home Manifolds."""
        if self.v2_nicu is not None:
            self.v2_nicu.reset_causal_state()
        if self.v2_ctg is not None:
            self.v2_ctg.reset_causal_state()
        self._ctg_consec = 0

    # --- Mode 1: NICU 19-ch Neonatal EEG (7-Sphere v2.3 + Unclamped PAC) ---
    def fit_nicu_baseline(self, calm_windows: list, ch_names: list = None, rg_factor: int = 4) -> dict:
        self.ch_names = ch_names
        prepped = [prep_teven_window(w, rg_factor=rg_factor) for w in calm_windows]
        maps = [map_1020_to_hepta(w, ch_names) for w in prepped]
        self.v2_nicu = AstrariumV2()
        return self.v2_nicu.set_baselines({k: [m[k] for m in maps] for k in self.v2_nicu.sphere_names})

    def step_nicu_window(
        self,
        sig_win: np.ndarray,
        rg_factor: int = 4,
        label: str = "",
        reuse_last_as_past: bool = False,
    ) -> dict:
        if self.v2_nicu is None:
            raise RuntimeError("Call fit_nicu_baseline() before step_nicu_window().")
        W = prep_teven_window(sig_win, rg_factor=rg_factor)
        hmap = map_1020_to_hepta(W, self.ch_names)
        r2 = self.v2_nicu.step(hmap, label=label, reuse_last_as_past=reuse_last_as_past)

        gs = r2["grand_outer_shell"]
        tf = gs["time_field"]
        hg = gs["hepta_geometry"]
        ne = gs["nonlinear_and_energy"]
        st = gs["spatial_topology"]
        act = st["activity"]
        cort_act = [_fval(act.get(k)) for k in CORTICAL_SPHERES]
        mean_cort = float(np.mean(cort_act))
        max_cort = float(np.max(cort_act))
        max_nl = _fval(ne.get("max_nonlinear_lock"))
        dip_vec = hg.get("dipole_xyz") or [0.0, 0.0, 0.0]
        dip_norm = float(np.linalg.norm(dip_vec))

        if self.ch_names and len(self.ch_names) == W.shape[1]:
            eeg_idx = [i for i, c in enumerate(self.ch_names) if "EEG" in str(c).upper()]
            W_eeg = W[:, eeg_idx] if len(eeg_idx) >= 2 else W
        else:
            W_eeg = W
        pac_unclamped = float(wm.probe_pac_v85(W_eeg)["pac_coh"])

        # Pass 343 verified zero-fit scores (higher = stronger seizure-like departure)
        score_high_sens = float(-mean_cort / 4.0 + pac_unclamped)
        score_pure_nl = float(-max_nl - dip_norm / 4.0 + pac_unclamped)

        return {
            "mode": "nicu_eeg_hepta",
            "label": label,
            "version": r2.get("version", "2.3.0-hepta-sphere"),
            "grand_verdict": r2.get("grand_verdict", ""),
            "propagation_mode": hg.get("propagation_mode", ""),
            "most_divergent_lobe": st.get("most_divergent", ""),
            "common_mode_rejected": bool(hg.get("common_mode_rejected", False)),
            "guardrail_alerts": list(gs.get("guardrail_alerts") or []),
            "scores": {
                "high_sensitivity_composite": round(score_high_sens, 4),
                "pure_nonlinear_trio": round(score_pure_nl, 4),
                "v23_mean_cort_act": round(mean_cort, 4),
                "v23_max_cort_act": round(max_cort, 4),
                "v23_max_nl_lock": round(max_nl, 4),
                "v23_dipole_norm": round(dip_norm, 4),
                "v92_pac_unclamped": round(pac_unclamped, 4),
                "v23_fleet_R": round(_fval(tf.get("fleet_R")), 4),
                "v23_fleet_tau": round(_fval(tf.get("fleet_tau")), 4),
            },
            "per_lobe_activity": {k: round(_fval(act.get(k)), 4) for k in self.v2_nicu.sphere_names},
        }

    def stream_nicu_recording(
        self,
        recording: np.ndarray,
        ch_names: list = None,
        window: int = 2048,
        stride: int = 1024,
        n_baseline_windows: int = 3,
        rg_factor: int = 4,
    ) -> list:
        """Calibrate on initial calm windows and run causal rolling-window NICU Hepta-Sphere tracking."""
        X = np.asarray(recording, dtype=np.float64)
        starts = list(range(0, max(1, X.shape[0] - window + 1), stride))
        if len(starts) < n_baseline_windows + 1:
            raise ValueError(f"Recording too short ({X.shape[0]} rows) for window={window}, baseline={n_baseline_windows}.")
        base_wins = [X[s : s + window] for s in starts[:n_baseline_windows]]
        self.fit_nicu_baseline(base_wins, ch_names=ch_names, rg_factor=rg_factor)
        self.reset_causal_state()

        frames = []
        for idx, s in enumerate(starts):
            seg = X[s : s + window]
            out = self.step_nicu_window(
                seg,
                rg_factor=rg_factor,
                label=f"win_{idx}[{s}:{s + window}]",
                reuse_last_as_past=(idx > 0),
            )
            out["frame_idx"] = idx
            out["t_start"] = s
            out["t_end"] = s + window
            out["is_baseline"] = idx < n_baseline_windows
            frames.append(out)
        return frames

    # --- Mode 2: Womb-Arrhythmia 5-ch Fetal ECG (7-Sphere v2.3) ---
    @staticmethod
    def evaluate_womb_arrhythmia(sig_5ch: np.ndarray, rg_factor: int = 4) -> dict:
        X = prep_teven_window(sig_5ch, rg_factor=rg_factor)
        wlen = X.shape[0] // 3
        w1, w2, w3 = X[:wlen], X[wlen:2 * wlen], X[2 * wlen:3 * wlen]
        v2 = AstrariumV2()
        m1, m2, m3 = map_fetal_ecg_to_hepta(w1), map_fetal_ecg_to_hepta(w2), map_fetal_ecg_to_hepta(w3)
        v2.set_baselines({k: [m1[k], m2[k]] for k in v2.sphere_names})
        r2 = v2.step(m3)
        gs = r2["grand_outer_shell"]
        ne = gs["nonlinear_and_energy"]
        hg = gs["hepta_geometry"]
        return {
            "mode": "womb_arrhythmia_hepta",
            "version": r2.get("version", "2.3.0-hepta-sphere"),
            "v23_max_E_S": round(_fval(ne.get("max_energy_signed_ratio")), 4),
            "v23_abs_radial": round(abs(_fval(hg.get("radial_gradient_core_minus_sat"))), 4),
            "v23_fleet_R": round(_fval(gs["time_field"].get("fleet_R")), 4),
            "v23_fleet_tau": round(_fval(gs["time_field"].get("fleet_tau")), 4),
            "guardrail_alerts": list(gs.get("guardrail_alerts") or []),
            "grand_verdict": r2.get("grand_verdict", ""),
        }

    # --- Mode 3: Birth-Watch Intrapartum CTG (Home-Anchored Unified 7-Sphere AstrariumV2 v2.3.0) ---
    def fit_ctg_baseline(self, early_windows: list) -> dict:
        self.v2_ctg = AstrariumV2()
        # Home-anchored T-even scaling preserves true FHR baseline bradycardia/tachycardia drift
        self._ctg_home_med, self._ctg_home_std = fit_home_scaler(early_windows, rg_factor=1)
        maps = [
            map_ctg_to_hepta(apply_home_scaler(w, self._ctg_home_med, self._ctg_home_std, rg_factor=1))
            for w in early_windows
        ]
        info = self.v2_ctg.set_baselines({k: [m[k] for m in maps] for k in self.v2_ctg.sphere_names})

        # Unbiased Leave-One-Out (LOO) calm floor estimation with reference caps so noisy
        # early-labor baselines cannot double-subtract or erase genuine acidemic divergence
        M = len(maps)
        cal_rows = []
        if M >= 3:
            for i in range(M):
                v_loo = AstrariumV2()
                others = [maps[j] for j in range(M) if j != i]
                v_loo.set_baselines({k: [m[k] for m in others] for k in v_loo.sphere_names})
                cal_rows.append(_ctg_raw_metrics(v_loo.step(maps[i], label=f"ctg_loo_{i}")))
        else:
            self.v2_ctg.reset_causal_state()
            for i, m in enumerate(maps):
                cal_rows.append(_ctg_raw_metrics(self.v2_ctg.step(m, label=f"ctg_cal_{i}", reuse_last_as_past=(i > 0))))

        ref_caps = {"fa_drop": 0.15, "fleet_R": 1.10, "abs_tau": 0.75, "dipole": 1.00}
        fixed_scales = {"fa_drop": 0.10, "fleet_R": 0.50, "abs_tau": 0.45, "dipole": 0.45}
        self._ctg_base_stats = {}
        for k in ref_caps:
            vals = np.array([row[k] for row in cal_rows], dtype=np.float64)
            med = min(float(np.median(vals)), ref_caps[k])
            self._ctg_base_stats[k] = (med, fixed_scales[k])

        self.v2_ctg.reset_causal_state()
        self._ctg_consec = 0
        return info

    def step_ctg_window(self, ctg_win: np.ndarray, label: str = "", reuse_last_as_past: bool = False) -> dict:
        if getattr(self, "v2_ctg", None) is None:
            raise RuntimeError("Call fit_ctg_baseline() before step_ctg_window().")
        W = apply_home_scaler(ctg_win, self._ctg_home_med, self._ctg_home_std, rg_factor=1)
        r2 = self.v2_ctg.step(map_ctg_to_hepta(W), label=label, reuse_last_as_past=reuse_last_as_past)
        gs = r2["grand_outer_shell"]
        tf = gs["time_field"]
        hg = gs["hepta_geometry"]
        ne = gs["nonlinear_and_energy"]
        st = gs["spatial_topology"]
        raw = _ctg_raw_metrics(r2)
        guardrails = list(gs.get("guardrail_alerts") or [])

        def _z(key):
            med, sc = self._ctg_base_stats.get(key, (0.0, 1.0))
            return (raw[key] - med) / (sc * 1.4826 + 1e-6)

        # Home-anchored FHR baseline drift beyond 1.5 early-labor SDs
        fhr_drift = max(0.0, abs(float(np.median(W[:, 0]))) - 1.5)
        core_guardrails = [a for a in guardrails if a.startswith("Core:") and ("Flatline" in a)]
        sev = compute_unified_severity(
            {
                "time_arrow": _z("abs_tau"),
                "fleet_radius": _z("fleet_R"),
                "fhr_drift": fhr_drift,
            },
            core_guardrails,
            self._ctg_consec,
        )
        self._ctg_consec = sev["consec_watch"]

        return {
            "mode": "birth_watch_ctg_hepta_v23",
            "label": label,
            "version": r2.get("version", "2.3.0-hepta-sphere"),
            "tier": sev["tier"],
            "alert": sev["alert"],
            "unified_z": sev["unified_z"],
            "channels_fired": sev["channels_fired"],
            "channel_z": sev["channel_z"],
            "grand_verdict": r2.get("grand_verdict", ""),
            "propagation_mode": hg.get("propagation_mode", ""),
            "most_divergent_sphere": st.get("most_divergent", ""),
            "common_mode_rejected": bool(hg.get("common_mode_rejected", False)),
            "guardrail_alerts": guardrails,
            "v23_fleet_R": round(raw["fleet_R"], 4),
            "v23_fleet_tau": round(_fval(tf.get("fleet_tau")), 4),
            "v23_fa_drop": round(raw["fa_drop"], 4),
            "v23_max_nl_lock": round(_fval(ne.get("max_nonlinear_lock")), 4),
            "v23_max_E_S": round(_fval(ne.get("max_energy_signed_ratio")), 4),
            "v23_dipole_norm": round(raw["dipole"], 4),
            "v23_abs_radial": round(abs(_fval(hg.get("radial_gradient_core_minus_sat"))), 4),
            "v23_asymmetry": round(_fval(st.get("asymmetry_ratio")), 4),
            "per_lobe_activity": {k: round(_fval(st["activity"].get(k)), 4) for k in self.v2_ctg.sphere_names},
        }

    def stream_ctg_recording(
        self,
        recording: np.ndarray,
        window: int = 1200,
        stride: int = 600,
        n_baseline_windows: int = 3,
    ) -> list:
        """Calibrate on early labor windows and stream rolling CTG trajectories on 7-Sphere Astrarium v2.3.0."""
        X = np.asarray(recording, dtype=np.float64)
        starts = list(range(0, max(1, X.shape[0] - window + 1), stride))
        if len(starts) < n_baseline_windows + 1:
            n_baseline_windows = max(2, len(starts) - 1)
        self.fit_ctg_baseline([X[s : s + window] for s in starts[:n_baseline_windows]])
        self.reset_causal_state()

        frames = []
        for idx, s in enumerate(starts):
            out = self.step_ctg_window(
                X[s : s + window],
                label=f"ctg_{idx}[{s}:{s + window}]",
                reuse_last_as_past=(idx > 0),
            )
            out["frame_idx"] = idx
            out["t_start"] = s
            out["t_end"] = s + window
            out["is_baseline"] = idx < n_baseline_windows
            frames.append(out)
        return frames


def _svg_polyline(vals, width=760, height=130, color="#38bdf8", zero_line=False):
    if not vals:
        return ""
    lo = min(vals)
    hi = max(vals)
    if zero_line:
        lo = min(lo, -0.5)
        hi = max(hi, 0.5)
    span = max(hi - lo, 1e-6)
    n = len(vals)
    pts = []
    for i, v in enumerate(vals):
        x = 36 + (width - 52) * (i / max(1, n - 1))
        y = 14 + (height - 28) * (1.0 - (v - lo) / span)
        pts.append(f"{x:.1f},{y:.1f}")
    z_svg = ""
    if zero_line:
        zy = 14 + (height - 28) * (1.0 - (0.0 - lo) / span)
        z_svg = f'<line x1="36" y1="{zy:.1f}" x2="{width-16}" y2="{zy:.1f}" stroke="#475569" stroke-dasharray="4,4" stroke-width="1"/>'
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="background:#0f172a;border-radius:8px">'
        f'{z_svg}'
        f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{" ".join(pts)}"/>'
        f'<text x="6" y="18" fill="#94a3b8" font-size="10">{hi:.2f}</text>'
        f'<text x="6" y="{height-8}" fill="#94a3b8" font-size="10">{lo:.2f}</text>'
        f'</svg>'
    )


def write_trajectory_html(frames: list, out_path: str, title: str = "Guardian-Angel × Astrarium v2.3.0 Trajectory"):
    """Generate a self-contained offline HTML trajectory dashboard (zero external JS/CDN)."""
    uzs = [float(f.get("unified_z", 0.0)) for f in frames]
    taus = [f["scores"]["v23_fleet_tau"] if "scores" in f else f.get("v23_fleet_tau", 0.0) for f in frames]
    rs = [f["scores"]["v23_fleet_R"] if "scores" in f else f.get("v23_fleet_R", 0.0) for f in frames]

    rows_html = []
    for f in frames:
        sc = f.get("scores", f)
        tier = html.escape(str(f.get("tier", "—")))
        uz = f"{f.get('unified_z', 0.0):.2f}" if "unified_z" in f else "—"
        fired = html.escape(", ".join(f.get("channels_fired") or [])) or "—"
        verdict = html.escape(str(f.get("grand_verdict", "")))
        lobe = html.escape(str(f.get("most_divergent_lobe", f.get("most_divergent_sphere", ""))))
        alerts = html.escape("; ".join(f.get("guardrail_alerts") or [])) or "—"
        tag = "BASE" if f.get("is_baseline") else "LIVE"
        rows_html.append(
            f"<tr><td>{f.get('frame_idx', '')}</td><td>{tag}</td><td><b>{tier}</b></td><td>{uz}</td>"
            f"<td>{fired}</td><td>{sc.get('v23_fleet_R', 0.0):.3f}</td><td>{sc.get('v23_fleet_tau', 0.0):+.3f}</td>"
            f"<td>{lobe}</td><td>{verdict}</td><td>{alerts}</td></tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;background:#020617;color:#e2e8f0;margin:24px;line-height:1.45}}
h1{{margin:0 0 6px;font-size:20px;color:#f8fafc}} .sub{{color:#94a3b8;font-size:12px;margin-bottom:18px}}
.card{{background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:14px;margin-bottom:14px}}
.card h2{{margin:0 0 8px;font-size:13px;color:#cbd5e1;text-transform:uppercase;letter-spacing:.05em}}
table{{width:100%;border-collapse:collapse;font-size:12px}} th,td{{padding:6px 8px;border-bottom:1px solid #1e293b;text-align:left}}
th{{color:#94a3b8;font-weight:600}} tr:hover{{background:#1e293b55}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<div class="sub">RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE · Unified Zero-Preset 7-Sphere Astrarium v2.3.0 (84 Clocks) · {len(frames)} frames</div>
<div class="card"><h2>Unified Multi-Channel Departure (unified_z)</h2>{_svg_polyline(uzs, color="#f59e0b")}</div>
<div class="card"><h2>Fleet Time Arrow (fleet_tau)</h2>{_svg_polyline(taus, color="#38bdf8", zero_line=True)}</div>
<div class="card"><h2>Fleet Radius from Home (fleet_R)</h2>{_svg_polyline(rs, color="#a78bfa")}</div>
<div class="card"><h2>Frame-by-Frame Unified Constellation Telemetry</h2>
<table><thead><tr><th>#</th><th>Phase</th><th>Tier</th><th>unified_z</th><th>Channels Fired</th><th>fleet_R</th><th>fleet_tau</th><th>Leader</th><th>Grand Verdict</th><th>Guardrails</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table></div>
</body></html>"""
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return out_path


def run_self_test():
    t0 = time.time()
    print("=== GUARDIAN-ANGEL × ASTRARIUM v2.3.0 — SELF-TEST (RESEARCH PROTOTYPE ONLY) ===")
    rng = np.random.default_rng(343)
    ga = GuardianAngelAstrariumV23()

    # 1. NICU 19-ch 10-20 EEG Hepta-Sphere
    ch19 = [
        "EEG Fp1-REF", "EEG Fp2-REF", "EEG F3-REF", "EEG F4-REF", "EEG C3-REF",
        "EEG C4-REF", "EEG P3-REF", "EEG P4-REF", "EEG O1-REF", "EEG O2-REF",
        "EEG F7-REF", "EEG F8-REF", "EEG T3-REF", "EEG T4-REF", "EEG T5-REF",
        "EEG T6-REF", "EEG Fz-REF", "EEG Cz-REF", "EEG Pz-REF", "ECG EKG-REF",
    ]
    calm = [rng.normal(size=(2048, 20)) for _ in range(2)]
    ga.fit_nicu_baseline(calm, ch_names=ch19, rg_factor=4)
    sz_sim = rng.normal(size=(2048, 20))
    t = np.linspace(0, 8, 2048)
    burst = 2.5 * np.sin(2 * np.pi * 4.0 * t) * (1.0 + 0.6 * np.sin(2 * np.pi * 24.0 * t))
    sz_sim[:, :19] += burst[:, None]
    r_nicu = ga.step_nicu_window(sz_sim, rg_factor=4, label="sim_sz")
    assert len(r_nicu["per_lobe_activity"]) == 7 and np.isfinite(r_nicu["scores"]["pure_nonlinear_trio"])
    print(f"  [1/4 NICU Hepta-Sphere] high_sens={r_nicu['scores']['high_sensitivity_composite']:+.4f} | "
          f"pure_nl={r_nicu['scores']['pure_nonlinear_trio']:+.4f} | verdict={r_nicu['grand_verdict']}")

    # 2. Womb-Arrhythmia 5-ch Fetal ECG
    fetal_sim = rng.normal(size=(6000, 5))
    r_womb = ga.evaluate_womb_arrhythmia(fetal_sim, rg_factor=4)
    assert np.isfinite(r_womb["v23_max_E_S"])
    print(f"  [2/4 Womb-Arrhythmia]   max_E_S={r_womb['v23_max_E_S']:.4f} | "
          f"abs_radial={r_womb['v23_abs_radial']:.4f} | fleet_R={r_womb['v23_fleet_R']:.4f}")

    # 3. Birth-Watch Intrapartum CTG Hepta-Sphere (Unified Zero-Preset)
    ctg_early = [rng.normal(size=(1200, 2)) for _ in range(3)]
    ga.fit_ctg_baseline(ctg_early)
    ctg_late = rng.normal(size=(1200, 2))
    ctg_late[:, 0] -= np.linspace(0, 2.5, 1200)
    r_ctg = ga.step_ctg_window(ctg_late, label="sim_stage2")
    assert np.isfinite(r_ctg["unified_z"]) and r_ctg["tier"] in ("CALM", "WATCH", "ELEVATED", "HIGH", "ARTIFACT_GUARDRAIL")
    print(f"  [3/4 Birth-Watch v2.3]  tier={r_ctg['tier']} uz={r_ctg['unified_z']:.2f} "
          f"fired={r_ctg['channels_fired']} | verdict={r_ctg['grand_verdict']}")

    # 4. Causal Rolling Streamer + HTML Trajectory Dashboard
    ctg_stream = rng.normal(size=(4200, 2))
    ctg_stream[2400:, 0] -= np.linspace(0, 3.0, 1800)
    frames = ga.stream_ctg_recording(ctg_stream, window=1200, stride=600, n_baseline_windows=3)
    assert len(frames) == 6
    tmp_html = os.path.join(_HERE, "_selftest_ga_v23.html")
    write_trajectory_html(frames, tmp_html, title="Guardian-Angel v2.3 Self-Test")
    assert os.path.exists(tmp_html) and os.path.getsize(tmp_html) > 1000
    os.remove(tmp_html)
    print(f"  [4/4 Causal Stream+HTML] frames={len(frames)} | last_tier={frames[-1]['tier']} "
          f"uz={frames[-1]['unified_z']:.2f} | HTML verified")

    print(f"ALL 4 GUARDIAN-ANGEL × ASTRARIUM v2.3.0 SELF-TESTS PASSED in {time.time() - t0:.2f}s!")


def main():
    ap = argparse.ArgumentParser(description="Guardian-Angel × Chronostic Astrarium v2.3.0 Research Monitor")
    ap.add_argument("--self-test", action="store_true", help="Run 4-mode verification self-test")
    ap.add_argument("--mode", choices=["nicu", "womb", "ctg"], default="nicu", help="Research monitoring mode")
    ap.add_argument("--input", "--edf", "--csv", "--npy", dest="input_path", help="Path to EDF, CSV, TXT, NPY, or NPZ recording")
    ap.add_argument("--window", type=int, default=None, help="Window length in rows (default: 2048 nicu, 1200 ctg)")
    ap.add_argument("--stride", type=int, default=None, help="Stride length in rows (default: window // 2)")
    ap.add_argument("--rg", type=int, default=4, help="T-even coarse-graining factor for NICU/Womb (default: 4)")
    ap.add_argument("--html-report", dest="html_report", help="Optional output path for offline HTML trajectory report")
    ap.add_argument("--json-out", dest="json_out", help="Optional output path for JSON telemetry")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.input_path:
        ap.print_help()
        return

    data, fs, ch_names = load_recording(args.input_path)
    ga = GuardianAngelAstrariumV23()
    if args.mode == "womb":
        res = ga.evaluate_womb_arrhythmia(data, rg_factor=args.rg)
        print(json.dumps(res, indent=2))
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
        return

    win = args.window or (2048 if args.mode == "nicu" else 1200)
    stride = args.stride or (win // 2)
    if args.mode == "nicu":
        frames = ga.stream_nicu_recording(data, ch_names=ch_names, window=win, stride=stride, rg_factor=args.rg)
    else:
        frames = ga.stream_ctg_recording(data, window=win, stride=stride)

    print(f"Processed {len(frames)} frames from {args.input_path} (shape={data.shape}, fs={fs})")
    for f in frames:
        sc = f.get("scores", f)
        tier = f.get("tier", "—")
        uz = f.get("unified_z", 0.0)
        print(f"  [{f['frame_idx']:03d}] {tier:<10s} uz={uz:5.2f} | R={sc.get('v23_fleet_R', 0):.3f} "
              f"tau={sc.get('v23_fleet_tau', 0):+.3f} | {f['grand_verdict']}")
    if args.html_report:
        write_trajectory_html(frames, args.html_report, title=f"Guardian-Angel ({args.mode}) — {os.path.basename(args.input_path)}")
        print(f"Saved HTML trajectory report: {args.html_report}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(frames, f, indent=2)
        print(f"Saved JSON telemetry: {args.json_out}")


if __name__ == "__main__":
    main()
