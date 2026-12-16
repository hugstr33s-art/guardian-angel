#!/usr/bin/env python3
"""
Guardian-Angel v2.6.0 — Universal Zero-Dependency Clinical & Sensor File Loader.

Loads messy real-world multi-channel time-series files using ONLY Python stdlib + NumPy:
  - CSV / TSV (comma, semicolon, or tab delimited; auto-skips timestamp/label columns; preserves NaNs)
  - NumPy .npy / .npz arrays
  - EDF / EDF+ (standard 16-bit European Data Format — EEG, PSG, ECG, ICU)
  - PhysioNet WFDB (.hea + Format-16 .dat records — MIMIC, BIDMC, MIT-BIH, Apnea-ECG)

Also provides causal NaN/Inf packet-dropout sanitization (`sanitize_window_nans`) so field
sensors and hospital exports with missing packets never crash or emit NaN anomaly scores.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import struct
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "2.6.0"

_SKIP_COLS = {
    "time", "timestamp", "datetime", "date", "t", "sec", "seconds", "ms",
    "label", "anomaly", "changepoint", "target", "class", "index", "id", "unnamed: 0",
}


def sanitize_window_nans(
    X: np.ndarray,
    dropout_alert_threshold: float = 0.25,
) -> Tuple[np.ndarray, float, Tuple[int, ...]]:
    """
    Strictly causal per-window NaN/Inf packet-dropout handler.
    Returns (clean_X, overall_dropout_frac, dropout_channel_indices).
    - Replaces non-finite values via within-window linear interpolation / edge fill
      so downstream math never produces NaN/Inf.
    - Flags any channel whose non-finite fraction >= dropout_alert_threshold.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    T, C = arr.shape
    bad = ~np.isfinite(arr)
    if not np.any(bad):
        return arr, 0.0, ()

    clean = arr.copy()
    dropout_chs: List[int] = []
    idx = np.arange(T, dtype=np.float64)
    for c in range(C):
        col_bad = bad[:, c]
        if not np.any(col_bad):
            continue
        frac = float(np.mean(col_bad))
        if frac >= dropout_alert_threshold:
            dropout_chs.append(c)
        good = ~col_bad
        if np.any(good):
            clean[col_bad, c] = np.interp(idx[col_bad], idx[good], clean[good, c])
        else:
            clean[:, c] = 0.0
    overall_frac = float(np.mean(bad))
    return clean, overall_frac, tuple(dropout_chs)


def load_csv_or_tsv(path: Path) -> Tuple[np.ndarray, List[str], Dict[str, object]]:
    """Load comma-, semicolon-, or tab-delimited text file, keeping NaNs intact for dropout reporting."""
    with path.open("r", encoding="utf-8-sig") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        counts = {",": sample.count(","), ";": sample.count(";"), "\t": sample.count("\t")}
        delim = max(counts, key=counts.get)
        reader = csv.DictReader(fh, delimiter=delim)
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty delimited file: {path}")

    cols: List[str] = []
    for k in rows[0].keys():
        if not k or k.strip().lower() in _SKIP_COLS:
            continue
        # Accept column if any of the first 20 rows parses as float
        numeric = False
        for r in rows[:20]:
            v = (r.get(k) or "").strip()
            if v == "" or v.lower() in ("nan", "na", "null", "none"):
                continue
            try:
                float(v)
                numeric = True
                break
            except ValueError:
                break
        if numeric:
            cols.append(k)
    if len(cols) < 1:
        raise ValueError(f"No numeric sensor columns found in {path}")

    X = np.full((len(rows), len(cols)), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            v = (r.get(c) or "").strip()
            if v == "" or v.lower() in ("nan", "na", "null", "none"):
                continue
            try:
                X[i, j] = float(v)
            except ValueError:
                X[i, j] = np.nan

    nan_frac = float(np.mean(~np.isfinite(X)))
    return X, [c.strip() for c in cols], {"format": "csv", "delimiter": delim, "nan_fraction": round(nan_frac, 4)}


def load_npy_or_npz(path: Path) -> Tuple[np.ndarray, List[str], Dict[str, object]]:
    """Load a 2D (T, C) NumPy array from .npy or .npz."""
    if path.suffix.lower() == ".npz":
        z = np.load(path)
        key = list(z.keys())[0]
        X = np.asarray(z[key], dtype=np.float64)
    else:
        X = np.asarray(np.load(path), dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    cols = [f"ch{i}" for i in range(X.shape[1])]
    return X, cols, {"format": path.suffix.lower().lstrip("."), "nan_fraction": round(float(np.mean(~np.isfinite(X))), 4)}


def load_edf(path: Path) -> Tuple[np.ndarray, List[str], Dict[str, object]]:
    """Zero-dependency standard 16-bit EDF/EDF+ reader (equal-rate signals, skips EDF Annotations)."""
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < 256:
        raise ValueError(f"Truncated EDF header: {path}")
    header_bytes = int(raw[184:192].decode("ascii", errors="ignore").strip())
    n_records = int(raw[236:244].decode("ascii", errors="ignore").strip())
    rec_dur = float(raw[244:252].decode("ascii", errors="ignore").strip())
    n_signals = int(raw[252:256].decode("ascii", errors="ignore").strip())

    off = 256
    labels = [raw[off + 16 * i : off + 16 * (i + 1)].decode("ascii", errors="ignore").strip() for i in range(n_signals)]
    off += 16 * n_signals
    off += 80 * n_signals  # transducer
    off += 8 * n_signals   # phys dim
    phys_min = [float(raw[off + 8 * i : off + 8 * (i + 1)].decode("ascii").strip()) for i in range(n_signals)]
    off += 8 * n_signals
    phys_max = [float(raw[off + 8 * i : off + 8 * (i + 1)].decode("ascii").strip()) for i in range(n_signals)]
    off += 8 * n_signals
    dig_min = [float(raw[off + 8 * i : off + 8 * (i + 1)].decode("ascii").strip()) for i in range(n_signals)]
    off += 8 * n_signals
    dig_max = [float(raw[off + 8 * i : off + 8 * (i + 1)].decode("ascii").strip()) for i in range(n_signals)]
    off += 8 * n_signals
    off += 80 * n_signals  # prefilter
    n_samp = [int(raw[off + 8 * i : off + 8 * (i + 1)].decode("ascii").strip()) for i in range(n_signals)]

    keep = [i for i, lbl in enumerate(labels) if "annotation" not in lbl.lower() and n_samp[i] > 0]
    if not keep:
        raise ValueError(f"No waveform channels found in EDF: {path}")
    target_n = max(n_samp[i] for i in keep)
    rec_samples = sum(n_samp)
    payload = raw[header_bytes:]; data = np.frombuffer(payload[: len(payload) - (len(payload) % 2)], dtype="<i2")
    if n_records <= 0:
        n_records = len(data) // rec_samples
    n_records = min(n_records, len(data) // rec_samples)
    data = data[: n_records * rec_samples].reshape(n_records, rec_samples)

    ch_offsets = np.cumsum([0] + n_samp)
    cols_out: List[np.ndarray] = []
    names_out: List[str] = []
    for i in keep:
        seg = data[:, ch_offsets[i] : ch_offsets[i + 1]].astype(np.float64)
        scale = (phys_max[i] - phys_min[i]) / max(1e-12, dig_max[i] - dig_min[i])
        phys = (seg - dig_min[i]) * scale + phys_min[i]
        flat = phys.ravel()
        if n_samp[i] != target_n:
            src_x = np.linspace(0.0, 1.0, len(flat))
            dst_x = np.linspace(0.0, 1.0, n_records * target_n)
            flat = np.interp(dst_x, src_x, flat)
        cols_out.append(flat)
        names_out.append(labels[i] or f"ch{i}")

    X = np.column_stack(cols_out)
    fs = float(target_n / max(1e-9, rec_dur)) if rec_dur > 0 else 1.0
    return X, names_out, {"format": "edf", "fs_hz": round(fs, 3), "n_records": n_records}


def load_wfdb(hea_path: Path) -> Tuple[np.ndarray, List[str], Dict[str, object]]:
    """Zero-dependency PhysioNet WFDB (.hea + Format-16 .dat) reader."""
    if hea_path.suffix.lower() == ".dat":
        hea_path = hea_path.with_suffix(".hea")
    lines = [ln.strip() for ln in hea_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise ValueError(f"Empty WFDB header: {hea_path}")
    top = lines[0].split()
    n_sig = int(top[1])
    fs = float(top[2].split("/")[0]) if len(top) >= 3 else 1.0

    dat_file: Optional[Path] = None
    gains: List[float] = []
    baselines: List[float] = []
    names: List[str] = []
    for ln in lines[1 : 1 + n_sig]:
        parts = ln.split()
        if dat_file is None:
            dat_file = hea_path.parent / parts[0]
        fmt = int(parts[1].split("x")[0].split(":")[0])
        if fmt != 16:
            raise ValueError(f"Unsupported WFDB format {fmt} (pure-NumPy loader supports Format 16).")
        gain_tok = parts[2].split("/")[0] if len(parts) > 2 else "200"
        base = 0.0
        if "(" in gain_tok and ")" in gain_tok:
            g_str, b_str = gain_tok.split("(", 1)
            gain = float(g_str) if g_str else 200.0
            base = float(b_str.split(")", 1)[0])
        else:
            gain = float(gain_tok) if gain_tok else 200.0
        gains.append(gain if abs(gain) > 1e-12 else 200.0)
        baselines.append(base)
        names.append(parts[-1] if len(parts) >= 9 else f"sig{len(names)}")

    assert dat_file is not None and dat_file.exists(), f"Missing WFDB data file: {dat_file}"
    raw = np.fromfile(dat_file, dtype="<i2")
    n_rows = len(raw) // n_sig
    mat = raw[: n_rows * n_sig].reshape(n_rows, n_sig).astype(np.float64)
    # WFDB Format-16 sentinel -32768 denotes missing sample (NaN)
    mat[mat == -32768.0] = np.nan
    for j in range(n_sig):
        mat[:, j] = (mat[:, j] - baselines[j]) / gains[j]
    return mat, names, {"format": "wfdb16", "fs_hz": fs, "nan_fraction": round(float(np.mean(~np.isfinite(mat))), 4)}


def load_any_timeseries(path: Path) -> Tuple[np.ndarray, List[str], Dict[str, object]]:
    """Auto-detect and load CSV, TSV, NPY, NPZ, EDF, or PhysioNet WFDB (.hea/.dat)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".npy", ".npz"):
        return load_npy_or_npz(p)
    if ext in (".edf", ".bdf"):
        return load_edf(p)
    if ext in (".hea", ".dat"):
        return load_wfdb(p)
    return load_csv_or_tsv(p)


def _write_test_edf(path: Path, X: np.ndarray, labels: Sequence[str]) -> None:
    """Write a minimal valid 16-bit EDF file for self-testing."""
    T, C = X.shape
    hdr = bytearray(b" " * (256 + 256 * C))
    def put(off: int, length: int, s: str) -> None:
        b = s.encode("ascii")[:length].ljust(length, b" ")
        hdr[off : off + length] = b
    put(0, 8, "0")
    put(184, 8, str(256 + 256 * C))
    put(236, 8, "1")
    put(244, 8, "1")
    put(252, 4, str(C))
    off = 256
    for i, lbl in enumerate(labels):
        put(off + 16 * i, 16, lbl)
    off += 16 * C + 80 * C + 8 * C
    for i in range(C):
        put(off + 8 * i, 8, "-10.0")
    off += 8 * C
    for i in range(C):
        put(off + 8 * i, 8, "10.0")
    off += 8 * C
    for i in range(C):
        put(off + 8 * i, 8, "-32768")
    off += 8 * C
    for i in range(C):
        put(off + 8 * i, 8, "32767")
    off += 8 * C + 80 * C
    for i in range(C):
        put(off + 8 * i, 8, str(T))
    dig = np.clip(np.round((X + 10.0) / 20.0 * 65535.0 - 32768.0), -32768, 32767).astype("<i2")
    payload = b"".join(dig[:, i].tobytes() for i in range(C))
    path.write_bytes(bytes(hdr) + payload)


def run_self_test() -> None:
    rng = np.random.default_rng(2600)
    X_ref = rng.normal(0.0, 1.0, size=(128, 3))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # 1. Messy CSV with NaNs & timestamp column
        csv_p = d / "messy.csv"
        with csv_p.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["timestamp", "ECG", "PPG", "Resp", "anomaly"])
            for i in range(128):
                v0 = "NaN" if i in (10, 11, 12) else f"{X_ref[i, 0]:.6f}"
                w.writerow([f"2026-12-16T00:00:{i:02d}", v0, f"{X_ref[i, 1]:.6f}", f"{X_ref[i, 2]:.6f}", 0])
        X_csv, cols_csv, meta_csv = load_any_timeseries(csv_p)
        assert X_csv.shape == (128, 3) and cols_csv == ["ECG", "PPG", "Resp"] and meta_csv["nan_fraction"] > 0

        clean, frac, drop_chs = sanitize_window_nans(X_csv)
        assert np.all(np.isfinite(clean)) and frac > 0 and drop_chs == ()

        # Heavy dropout (>25%) triggers dropout channel flag
        X_drop = X_ref.copy()
        X_drop[:40, 1] = np.nan
        clean_d, frac_d, drop_chs_d = sanitize_window_nans(X_drop)
        assert np.all(np.isfinite(clean_d)) and drop_chs_d == (1,)

        # 2. NPY
        npy_p = d / "arr.npy"
        np.save(npy_p, X_ref)
        X_npy, _, _ = load_any_timeseries(npy_p)
        assert np.allclose(X_npy, X_ref)

        # 3. EDF
        edf_p = d / "test.edf"
        _write_test_edf(edf_p, X_ref, ["EEG_Fp1", "EEG_Fp2", "ECG"])
        X_edf, cols_edf, _ = load_any_timeseries(edf_p)
        assert X_edf.shape == (128, 3) and cols_edf == ["EEG_Fp1", "EEG_Fp2", "ECG"]
        assert float(np.max(np.abs(X_edf - X_ref))) < 1e-3

        # 4. PhysioNet WFDB Format-16
        dat_p = d / "rec01.dat"
        hea_p = d / "rec01.hea"
        mat_i16 = np.round(X_ref * 1000.0).astype("<i2")
        mat_i16[5, 2] = -32768  # missing sample sentinel
        mat_i16.tofile(dat_p)
        hea_p.write_text(
            "rec01 3 125 128\n"
            "rec01.dat 16 1000(0)/mV 16 0 0 0 0 ECG\n"
            "rec01.dat 16 1000(0)/mV 16 0 0 0 0 PPG\n"
            "rec01.dat 16 1000(0)/mV 16 0 0 0 0 RESP\n",
            encoding="utf-8",
        )
        X_wfdb, cols_wfdb, _ = load_any_timeseries(hea_p)
        assert X_wfdb.shape == (128, 3) and cols_wfdb == ["ECG", "PPG", "RESP"]
        assert np.isnan(X_wfdb[5, 2])

    print(f"GUARDIAN-ANGEL v{VERSION} UNIVERSAL IO LOADER SELF-TEST PASSED! (CSV/TSV + NaN-Dropout + NPY + EDF + PhysioNet WFDB16)")


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel v{VERSION} Universal Time-Series Loader")
    ap.add_argument("--self-test", action="store_true", help="Verify CSV, NaN dropout, NPY, EDF, and WFDB16 loaders")
    ap.add_argument("--inspect", type=Path, help="Inspect any CSV/TSV/NPY/EDF/WFDB file")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    elif args.inspect:
        X, cols, meta = load_any_timeseries(args.inspect)
        print(f"Loaded {args.inspect.name}: shape={X.shape}, channels={cols}, meta={meta}")


if __name__ == "__main__":
    main()
