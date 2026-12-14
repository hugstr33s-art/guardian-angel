"""
wm_compact.py — Ultra-Compact Whole-Clock Interface for Watchmaker v9.2 (God's Clock Edition)
Cuts experiment boilerplate and stdout token usage by ~75% while always reading the WHOLE clock.
"""
import os
import sys
import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

import watchmaker_v92_core as wm


def load_signal(path):
    """Load a 1D or 2D time-series (.npy, .npz, .csv, .txt) as float64 (T, N)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
    elif ext == ".npz":
        z = np.load(path)
        arr = z[z.files[0]]
    else:
        arr = np.loadtxt(path, delimiter="," if ext == ".csv" else None)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr


def _med(arr):
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    return round(float(np.median(a)), 4) if a.size else None


def _dmed(lst, key):
    if not lst:
        return None
    vs = [d[key] for d in lst if d is not None and d.get(key) is not None and np.isfinite(d[key])]
    return round(float(np.median(vs)), 4) if vs else None


def prepare_baseline(ref_list):
    """Encode a list of baseline recordings into Watchmaker v9.2 Face 8 O(1) monoid."""
    return wm.prepare_baseline_v86(ref_list)


def read_whole_clock(pb, query_list, label=""):
    """Run the WHOLE Watchmaker v9.2 clock and return a compact dict."""
    Dq = np.array([wm.eval_sym116_v605(x) for x in query_list], dtype=np.float64)
    sd = wm.whole_clock_state_distance(
        pb["D_base"], Dq, prepared_baseline=pb, query_recordings=query_list
    )
    diag = wm.whole_clock_regime_summary_v92(sd)
    return {
        "label": label,
        "F6Arc": _med(sd.get("face6_coh_arcsinh", [])),
        "Brth": _med(sd.get("face6_breath_bulk", [])),
        "oct1": _dmed(sd.get("face6_spatial_octaves"), "oct1"),
        "iKPZ": _dmed(sd.get("face6_iso_kpz"), "iso_kpz_flux"),
        "Bisp9": _dmed(sd.get("face7_bisp"), "bisp_im"),
        "Acc10": _dmed(sd.get("face7_accel"), "accel_mad"),
        "Chrp11": _dmed(sd.get("face7_chirp"), "spec_chirp"),
        "SpNR12": _dmed(sd.get("face7_sparse_nr"), "sparse_nr"),
        "TL": _dmed(sd.get("face7_timeline"), "timeline_arrow"),
        "diag": diag,
    }


def probe_single(X):
    """Run no-baseline single-window v9.2 probes on a (T, N) array."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    out = {}
    for name, fn, key in [
        ("Acc10", wm.probe_intra_window_accel_v90, "accel_mad"),
        ("Chrp11", wm.probe_spectral_chirp_v90, "spec_chirp"),
        ("Bisp9", wm.probe_resonant_bispectrum_v90, "bisp_im"),
        ("SpNR12", wm.probe_sparse_nonrecip_v91, "sparse_nr"),
    ]:
        try:
            d = fn(X)
            v = d.get(key) if isinstance(d, dict) else None
            out[name] = round(float(v), 4) if (v is not None and np.isfinite(v)) else None
        except Exception:
            out[name] = None
    return out


def format_line(res):
    """Compact ~25-token 1-line summary for low-token stdout."""
    def _f(v):
        return "nan" if v is None else f"{v:+.3f}"
    return (
        f"{res['label']} | F6={_f(res['F6Arc'])} Br={_f(res['Brth'])} o1={_f(res['oct1'])} "
        f"KPZ={_f(res['iKPZ'])} B9={_f(res['Bisp9'])} NR12={_f(res['SpNR12'])} | {res['diag']}"
    )
