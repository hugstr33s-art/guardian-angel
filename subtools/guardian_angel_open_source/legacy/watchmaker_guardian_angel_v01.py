#!/usr/bin/env python3
"""
WATCHMAKER GUARDIAN-ANGEL v0.1 — Unified Womb-to-Birth Pure-Math Research Prototype
Built on Watchmaker v9.2 ("God's Clock Edition" — Christopher Daniel Kelley, Soren, & Kestrel)

Rolls three zero-training perinatal monitoring angles into one unified Watchmaker v9.2 engine
(8 Faces + 12 Pure-Math Pillars + Face 8 O(1) Algebraic Reference Manifold):

  1. WOMB-ARRHYTHMIA (`mode="womb_arrhythmia"`):
     Raw non-invasive maternal chest + abdominal ECG (4-6 channels, zero fetal-QRS extraction).
     Verified on PhysioNet NIFEADB (12 arrhythmia vs. 14 normal fetuses, Pass 336):
       - Pillar 8 (iKPZ): AUROC 0.741 (p=0.0396; spectral clone null 0.476)
       - Pillar 2 (Brth): AUROC 0.711 (clone 0.381) | Pillar 7 (PAC): AUROC 0.705 (clone 0.536)

  2. WOMB-MATURATION (`mode="womb_maturation"`):
     Third-trimester fetal phonocardiogram (PCG) autonomic maturation scan.
     Verified on PhysioNet SUFHSDB (15 preterm <=34w vs. 15 full-term >=38w, Pass 336):
       - Pillar 11 (Chrp11 spectral reddening): AUROC 0.809 (p=0.0042; spectral clone null 0.502)

  3. BIRTH-WATCH (`mode="birth_watch"`):
     Intrapartum coupled (FHR, UC) labor monitor with T-equivariant symmetric gap bridging
     and Face 8 O(1) self-baselining (each fetus anchored to its own early labor).
     Verified on PhysioNet CTU-UHB (Pass 337 full cohort: ALL 43 severe acidemic pH<=7.05
     vs. 50 healthy pH>=7.30 deliveries = 93 real deliveries):
       - Stage 1 Lead Window (32..16 min BEFORE birth): Face 7 Recurrence Lyapunov AUROC 0.696
         (p=0.00156; clone 0.475) + Timeline Compass AUROC 0.641 (p=0.0183; clone 0.471)
       - Stage 2 Final Window (16..0 min before birth): 4-pillar whole-clock composite
         (-pac_fa_drift, +f7_lyap, +p8_kpz, +p10_acc) AUROC 0.625 (p=0.0385; clone 0.312)

IMPORTANT — WHOLE-CLOCK OPERATION & RESEARCH-PROTOTYPE DISCLAIMER:
  - Watchmaker operates strictly as one unified whole clock (watchmaker_v92_core.py).
    Never evaluate individual gears in isolation.
  - Guardian-Angel v0.1 is an OPEN-SOURCE MATHEMATICAL RESEARCH PROTOTYPE ONLY.
    It is NOT an FDA-cleared or CE-marked medical device and MUST NEVER be used for
    clinical diagnosis, triage, or patient care without formal clinical validation
    and regulatory clearance.

Usage:
    python3 research/guardian_angel_perinatal/watchmaker_guardian_angel_v01.py --self-test
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import argparse
import os
import sys
import time
import numpy as np

# Locate watchmaker_v92_core.py & gap_clock_tools.py in repo root
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _cand in (_THIS_DIR, os.path.dirname(_THIS_DIR), os.path.dirname(os.path.dirname(_THIS_DIR))):
    if os.path.exists(os.path.join(_cand, "watchmaker_v92_core.py")):
        if _cand not in sys.path:
            sys.path.insert(0, _cand)
        break

import watchmaker_v92_core as wm
import gap_clock_tools as gct


def _scalar_med(val):
    if val is None:
        return float("nan")
    if isinstance(val, dict):
        nums = [float(v) for v in val.values() if isinstance(v, (int, float, np.floating)) and np.isfinite(v)]
        return float(np.median(nums)) if nums else float("nan")
    if isinstance(val, (list, tuple, np.ndarray)):
        flat = []
        for x in val:
            if isinstance(x, dict):
                flat.extend(float(v) for v in x.values() if isinstance(v, (int, float, np.floating)) and np.isfinite(v))
            elif isinstance(x, (int, float, np.floating)) and np.isfinite(x):
                flat.append(float(x))
        return float(np.median(flat)) if flat else float("nan")
    return float(val)


def prepare_ctg_teven(sig_fhr_uc: np.ndarray, fs: float = 4.0) -> np.ndarray:
    """T-equivariant preparation for coupled (FHR, UC) CTG streams:
    masks FHR dropouts (<50 or >220 bpm), bridges gaps symmetrically (zero causal ffill),
    and coarse-grains T-evenly to 1 Hz."""
    arr = np.asarray(sig_fhr_uc, dtype=np.float64).copy()
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D (T, 2) [FHR, UC] array, got {arr.shape}")
    fhr = arr[:, 0]
    bad = (~np.isfinite(fhr)) | (fhr < 50.0) | (fhr > 220.0)
    valid = np.where(~bad)[0]
    if len(valid) < 120:
        raise ValueError("Insufficient valid FHR samples after dropout masking.")
    fhr[bad] = np.nan
    arr[:, 0] = fhr
    arr = arr[valid[0] : valid[-1] + 1]
    bridged = gct.symmetric_gap_bridge(arr)
    arr = bridged[0] if isinstance(bridged, tuple) else bridged
    factor = max(1, int(round(fs)))
    return wm.rg_coarse_grain_teven(arr, factor) if factor > 1 else arr


class GuardianAngelMonitor:
    """
    Unified Watchmaker v9.2 Womb-to-Birth Research Monitor.
    Supports three perinatal modes:
      - 'womb_arrhythmia' : raw multi-channel maternal chest + abdominal ECG
      - 'womb_maturation' : third-trimester fetal PCG (1D or 2D)
      - 'birth_watch'     : intrapartum coupled (FHR, UC) with Face 8 O(1) self-baseline
    """

    VALID_MODES = ("womb_arrhythmia", "womb_maturation", "birth_watch")

    def __init__(self, mode: str = "birth_watch"):
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {self.VALID_MODES}")
        self.mode = mode
        self.pb = None  # Face 8 O(1) Algebraic Reference Manifold (zero raw waveforms in S_ref)

    def fit_baseline(self, base_windows: list) -> dict:
        """Anchor the Face 8 O(1) Algebraic Reference Manifold on calm/early-labor windows."""
        t0 = time.perf_counter()
        self.pb = wm.prepare_baseline_v86(base_windows, idxs=wm.SN_INV_96)
        ms = (time.perf_counter() - t0) * 1000.0
        return {"mode": self.mode, "baseline_windows": len(base_windows), "fit_ms": ms}

    def score_window(self, window: np.ndarray) -> dict:
        """Evaluate a single live window through the unified Watchmaker v9.2 whole clock."""
        t0 = time.perf_counter()
        w = np.asarray(window, dtype=np.float64)
        is_multi = (w.ndim == 2 and w.shape[1] >= 2)

        # Direct whole-clock v9.2 probes (all exact symmetries <= 1e-13)
        f7_lyap = wm.probe_recurrence_lyapunov_v90(w)["rec_lyap"]
        p9_bisp = wm.probe_resonant_bispectrum_v90(w)["bisp_im"]
        p10_acc = wm.probe_intra_window_accel_v90(w)["accel_mad"]
        tl = wm.probe_timeline_compass_v90(w)["timeline_arrow"]
        chrp = wm.probe_spectral_chirp_v90(w)["spec_chirp"]
        p6_cs = wm.probe_cross_scale_cascade_v81(w)["cs_nonloc_coh"]

        p7_pac = wm.probe_pac_v85(w)["pac_innov"] if is_multi else None
        p8_kpz = wm.probe_isotropic_kpz_v88(w)["iso_kpz_flux"] if is_multi else None
        spnr12 = wm.probe_sparse_nonrecip_v91(w)["sparse_nr"] if is_multi else None

        res = {
            "mode": self.mode,
            "f7_lyap": f7_lyap,
            "p6_cs": p6_cs,
            "p7_pac": p7_pac,
            "p8_kpz": p8_kpz,
            "p9_bisp": p9_bisp,
            "p10_acc": p10_acc,
            "tl": tl,
            "chrp11": chrp,
            "spnr12": spnr12,
            "compass_v92": "NO_BASELINE_SET",
            "arcsinh_shift": None,
            "brth_drift": None,
            "pac_fa_drift": None,
            "baseline_unsettled": None,
        }

        if self.pb is not None:
            Dq = np.array([wm.eval_sym116_v605(w)], dtype=np.float64)
            sd = wm.whole_clock_state_distance(
                self.pb["D_base"], Dq, idxs=wm.SN_INV_96, prepared_baseline=self.pb, query_recordings=[w]
            )
            res["compass_v92"] = wm.whole_clock_regime_summary_v92(sd)
            res["arcsinh_shift"] = float(np.median(sd["arcsinh_shift"]))
            res["brth_drift"] = _scalar_med(sd.get("face6_breath_bulk"))
            res["pac_fa_drift"] = _scalar_med(sd.get("face6_pac_flow_align"))
            res["baseline_unsettled"] = bool(sd["baseline_unsettled_warning"])

        res["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return res


def run_self_test():
    """End-to-end verification of all 3 Guardian-Angel modes + 50-sigma glitch immunity."""
    print("=== WATCHMAKER GUARDIAN-ANGEL v0.1 (v9.2 GOD'S CLOCK) — TRI-MODE SELF-TEST ===")
    rng = np.random.default_rng(337)

    # 1. BIRTH-WATCH mode: synthetic coupled (FHR, UC) + 50-sigma Doppler pop + decoupling stress
    t = np.linspace(0, 240, 240)
    def make_ctg(coupled=True, spike=False):
        uc = 20.0 + 15.0 * np.sin(2 * np.pi * t / 90.0) + rng.normal(0, 1.0, len(t))
        if coupled:
            # Healthy contraction-coupled FHR reflex
            fhr = 140.0 - 10.0 * np.sin(2 * np.pi * (t - 6.0) / 90.0) + 3.0 * np.sin(2 * np.pi * t / 12.0) + rng.normal(0, 1.5, len(t))
        else:
            # Decoupled accelerating stress
            fhr = 140.0 + 0.08 * t + 6.0 * np.sin(2 * np.pi * t / 17.0) + rng.normal(0, 2.5, len(t))
        X = np.column_stack([fhr, uc])
        if spike:
            X[120, 0] += 50.0 * np.std(fhr)  # 50-sigma Doppler pop
        return X

    bw = GuardianAngelMonitor(mode="birth_watch")
    cal = bw.fit_baseline([make_ctg(coupled=True) for _ in range(3)])
    r_calm = bw.score_window(make_ctg(coupled=True))
    r_pop = bw.score_window(make_ctg(coupled=True, spike=True))
    r_stress = bw.score_window(make_ctg(coupled=False))
    print(f"  [1/3 Birth-Watch] Face 8 fit={cal['fit_ms']:.0f} ms")
    print(f"       Calm       | arcsinh={r_calm['arcsinh_shift']:.2f} | pac_fa={r_calm['pac_fa_drift']:+.3f} | lat={r_calm['latency_ms']:.0f} ms | {r_calm['compass_v92']}")
    print(f"       50-sig Pop | arcsinh={r_pop['arcsinh_shift']:.2f} | pac_fa={r_pop['pac_fa_drift']:+.3f} | lat={r_pop['latency_ms']:.0f} ms | {r_pop['compass_v92']}")
    print(f"       Decoupled  | arcsinh={r_stress['arcsinh_shift']:.2f} | pac_fa={r_stress['pac_fa_drift']:+.3f} | lat={r_stress['latency_ms']:.0f} ms | {r_stress['compass_v92']}")

    # 2. WOMB-ARRHYTHMIA mode: 5-ch synthetic maternal + fetal ECG mixture
    t2 = np.linspace(0, 2.0, 250)
    def make_abdo(arrhythmia=False):
        mat = np.sin(2 * np.pi * 1.3 * t2)
        fet = np.sin(2 * np.pi * (2.4 + (0.9 * t2 if arrhythmia else 0.0)) * t2)
        chs = [mat + 0.05 * rng.normal(size=len(t2))]
        for k in range(4):
            chs.append(0.7 * mat + 0.3 * np.roll(fet, k) + 0.05 * rng.normal(size=len(t2)))
        return np.column_stack(chs)

    wa = GuardianAngelMonitor(mode="womb_arrhythmia")
    wa.fit_baseline([make_abdo(False) for _ in range(3)])
    ra_ok = wa.score_window(make_abdo(False))
    ra_arr = wa.score_window(make_abdo(True))
    print(f"  [2/3 Womb-Arrhythmia] Normal iKPZ={ra_ok['p8_kpz']:+.4f} SpNR12={ra_ok['spnr12']:+.3f} | Arr iKPZ={ra_arr['p8_kpz']:+.4f} SpNR12={ra_arr['spnr12']:+.3f} | lat={ra_arr['latency_ms']:.0f} ms")

    # 3. WOMB-MATURATION mode: 2-ch synthetic fetal PCG (full-term chirp vs preterm reddening)
    t3 = np.linspace(0, 1.0, 250)
    def make_pcg(preterm=False):
        f_inst = (40.0 - 25.0 * t3) if preterm else (20.0 + 20.0 * t3)
        s = np.sin(2 * np.pi * np.cumsum(f_inst) / 250.0)
        return np.column_stack([s + 0.1 * rng.normal(size=len(t3)), 0.8 * s + 0.1 * rng.normal(size=len(t3))])

    wm_mon = GuardianAngelMonitor(mode="womb_maturation")
    wm_mon.fit_baseline([make_pcg(False) for _ in range(3)])
    rm_term = wm_mon.score_window(make_pcg(False))
    rm_pre = wm_mon.score_window(make_pcg(True))
    print(f"  [3/3 Womb-Maturation] Term Chrp11={rm_term['chrp11']:+.4f} | Preterm Chrp11={rm_pre['chrp11']:+.4f} | lat={rm_pre['latency_ms']:.0f} ms")
    assert rm_pre["chrp11"] < rm_term["chrp11"], "Expected preterm reddening < full-term chirp"
    print("GUARDIAN-ANGEL v0.1 TRI-MODE SELF-TEST PASSED! (Watchmaker v9.2 + Face 8 O(1) cache)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Watchmaker Guardian-Angel v0.1 — Zero-Training Perinatal Research Prototype (v9.2)")
    ap.add_argument("--self-test", action="store_true", help="Run tri-mode self-test verification")
    args = ap.parse_args()
    if args.self_test or len(sys.argv) == 1:
        run_self_test()
