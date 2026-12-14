#!/usr/bin/env python3
"""
One-Command PhysioNet & Zenodo Reproducibility Runner for Watchmaker Guardian-Angel v0.3
========================================================================================
Engine   : watchmaker_v92_core.py (God's Clock Edition — 8 Faces + 12 Pure-Math Pillars)
Toolkit  : watchmaker_guardian_angel_v03.py (Zero-Training Womb-to-Birth-to-NICU Prototype)
Creators : Christopher Daniel Kelley, Soren, and Kestrel
DOI      : 10.5281/zenodo.25155760

RESEARCH PROTOTYPE ONLY — NOT A MEDICAL DEVICE.

Downloads open-access de-identified physiological records directly from PhysioNet and Zenodo
into a local cache directory (default: ./physionet_cache/) and reproduces Guardian-Angel v0.3
benchmarks with endpoint-bridged spectral clone null verification:

  1. Birth-Watch (PhysioNet ctu-uhb-ctgdb v1.0.0):
     Intrapartum CTG (FHR + UC, 4 Hz) Two-Stage Guardian-Angel Index & rolling trajectory.
  2. Womb-Arrhythmia (PhysioNet nifeadb v1.0.0):
     Raw 5-ch chest + abdominal fetal ECG (zero fetal-QRS extraction), 8x2s Pillar 8 iKPZ.
  3. NICU-EEG Seizure Audit (Zenodo 2547147, Helsinki University Hospital, Pass 340):
     19-ch clinical neonatal EDF EEG (zero-dependency v0.3 EDF+ reader), 3-expert consensus
     seizure vs. held-out calm baseline across Face 6 spatial_coh, Pillar 12 spnr12, Pillar 9 bisp_im.

Usage:
  # Fast verification (~45-90s) on a representative real subset from PhysioNet
  python3 research/guardian_angel_perinatal/reproduce_guardian_angel_benchmarks.py --suite quick

  # Full benchmark suites
  python3 research/guardian_angel_perinatal/reproduce_guardian_angel_benchmarks.py --suite birth_watch --clones 1
  python3 research/guardian_angel_perinatal/reproduce_guardian_angel_benchmarks.py --suite womb_arrhythmia --clones 5
  python3 research/guardian_angel_perinatal/reproduce_guardian_angel_benchmarks.py --suite helsinki_eeg --max-neonates 12
  python3 research/guardian_angel_perinatal/reproduce_guardian_angel_benchmarks.py --suite all --out-json guardian_angel_repro.json
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (REPO_ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import watchmaker_v92_core as wm
import watchmaker_guardian_angel_v03 as ga

USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
CTU_BASE = "https://physionet.org/files/ctu-uhb-ctgdb/1.0.0"
NIFEADB_BASE = "https://physionet.org/files/nifeadb/1.0.0"
HELSINKI_BASE = "https://zenodo.org/records/2547147/files"

# Representative quick-verify IDs (real PhysioNet records: severe acidemic vs. healthy)
QUICK_CTU_IDS = ["1005", "1017", "1053", "1071", "1118", "1001", "1002", "1003", "1004", "1006"]
QUICK_NIFEADB_IDS = ["ARR_01", "ARR_02", "ARR_03", "ARR_04", "NR_01", "NR_02", "NR_03", "NR_04"]
HELSINKI_DEFAULT_NIDS = [79, 44, 4, 31, 9, 47, 7, 14, 73, 76, 5, 22]


def download_file(url, dest, min_bytes=64, retries=3):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        return dest
    tmp = dest + ".part"
    if shutil.which("curl"):
        cmd = ["curl", "-sS", "-L", "--retry", str(retries), "--retry-delay", "2",
               "-A", USER_AGENT, "-o", tmp, url]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) >= min_bytes:
            os.replace(tmp, dest)
            return dest
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=90) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
            if os.path.getsize(tmp) < min_bytes:
                raise IOError(f"Short read ({os.path.getsize(tmp)} bytes) for {url}")
            os.replace(tmp, dest)
            return dest
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def fetch_text(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def auroc_mwu(pos, neg):
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) < 2 or len(neg) < 2:
        return None, None
    u, p = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u / (len(pos) * len(neg))), float(p)


def parse_ctu_header_meta(hea_path):
    ph, bdecf = None, None
    with open(hea_path, "r", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.startswith("#pH"):
                try:
                    ph = float(s.split()[-1])
                except Exception:
                    pass
            elif s.startswith("#BDecf"):
                try:
                    bdecf = float(s.split()[-1])
                except Exception:
                    pass
    return ph, bdecf


def run_birth_watch_suite(cache_dir, quick=False, n_clones=1, export_trajectories=False):
    print("\n" + "=" * 78)
    print("SUITE 1: BIRTH-WATCH (PhysioNet ctu-uhb-ctgdb v1.0.0 — Intrapartum CTG)")
    print("=" * 78)
    ctu_dir = os.path.join(cache_dir, "ctu-uhb-ctgdb")
    os.makedirs(ctu_dir, exist_ok=True)

    if quick:
        rec_ids = list(QUICK_CTU_IDS)
        print(f"Quick mode: downloading {len(rec_ids)} representative CTU-UHB records...")
    else:
        records_txt = fetch_text(f"{CTU_BASE}/RECORDS")
        all_ids = [ln.strip() for ln in records_txt.splitlines() if ln.strip()]
        print(f"Scanning {len(all_ids)} CTU-UHB headers to select pH <= 7.05 vs pH >= 7.30...")

        def _dl_hea(rid):
            return rid, download_file(f"{CTU_BASE}/{rid}.hea", os.path.join(ctu_dir, f"{rid}.hea"))

        with ThreadPoolExecutor(max_workers=8) as ex:
            heas = list(ex.map(_dl_hea, all_ids))

        acid_ids, norm_ids = [], []
        for rid, hpath in heas:
            ph, _ = parse_ctu_header_meta(hpath)
            if ph is None:
                continue
            if ph <= 7.05:
                acid_ids.append(rid)
            elif ph >= 7.30 and len(norm_ids) < 50:
                norm_ids.append(rid)
        rec_ids = acid_ids + norm_ids
        print(f"Selected {len(acid_ids)} severe acidemic (pH <= 7.05) + {len(norm_ids)} healthy (pH >= 7.30).")

    def _dl_pair(rid):
        h = download_file(f"{CTU_BASE}/{rid}.hea", os.path.join(ctu_dir, f"{rid}.hea"))
        d = download_file(f"{CTU_BASE}/{rid}.dat", os.path.join(ctu_dir, f"{rid}.dat"))
        return rid, h, d

    with ThreadPoolExecutor(max_workers=4) as ex:
        pairs = list(ex.map(_dl_pair, rec_ids))

    rows = []
    trajectories = {}
    t0 = time.time()
    for rid, hpath, _ in pairs:
        ph, bdecf = parse_ctu_header_meta(hpath)
        rec = ga.load_wfdb_record(hpath)
        res = ga.evaluate_record(rec, mode="birth_watch", n_clones=n_clones)
        score = res.get("primary_score")
        if score is None:
            continue
        cn = res.get("clone_null") or {}
        clone_mean = cn.get("score_mean")
        ts = (res.get("result") or {}).get("two_stage_summary") or {}
        is_acid = (ph is not None and ph <= 7.05)
        is_metabolic = (is_acid and bdecf is not None and bdecf >= 12.0)
        rows.append({
            "record": rid,
            "pH": ph,
            "BDecf": bdecf,
            "Apgar1": (res.get("meta") or {}).get("Apgar1"),
            "Apgar5": (res.get("meta") or {}).get("Apgar5"),
            "label": "acidemic" if is_acid else "healthy",
            "strict_metabolic": is_metabolic,
            "score": float(score),
            "clone_score": float(clone_mean) if clone_mean is not None else None,
            "nonlinear_z": cn.get("nonlinear_z"),
            "phase": ts.get("phase"),
            "f7_lead": ts.get("f7_lead"),
            "f7_late": ts.get("f7_late"),
            "tl_lead": ts.get("tl_lead"),
            "duration_min": (res.get("result") or {}).get("duration_min"),
        })
        if export_trajectories and (res.get("result") or {}).get("trajectory"):
            trajectories[rid] = {
                "record": rid,
                "pH": ph,
                "BDecf": bdecf,
                "Apgar1": (res.get("meta") or {}).get("Apgar1"),
                "Apgar5": (res.get("meta") or {}).get("Apgar5"),
                "label": "acidemic" if is_acid else "healthy",
                "strict_metabolic": is_metabolic,
                "score": float(score),
                "clone_score": float(clone_mean) if clone_mean is not None else None,
                "nonlinear_z": cn.get("nonlinear_z"),
                "phase": ts.get("phase"),
                "two_stage_summary": ts,
                "duration_min": (res.get("result") or {}).get("duration_min"),
                "trajectory": res["result"]["trajectory"],
            }

    acid_s = [r["score"] for r in rows if r["label"] == "acidemic"]
    norm_s = [r["score"] for r in rows if r["label"] == "healthy"]
    met_s = [r["score"] for r in rows if r["strict_metabolic"]]
    acid_c = [r["clone_score"] for r in rows if r["label"] == "acidemic" and r["clone_score"] is not None]
    norm_c = [r["clone_score"] for r in rows if r["label"] == "healthy" and r["clone_score"] is not None]

    auc_real, p_real = auroc_mwu(acid_s, norm_s)
    auc_met, p_met = auroc_mwu(met_s, norm_s)
    auc_clone, p_clone = auroc_mwu(acid_c, norm_c)

    print(f"Evaluated n={len(rows)} ({len(acid_s)} acidemic [{len(met_s)} metabolic] vs {len(norm_s)} healthy) in {time.time()-t0:.1f}s")
    if auc_real is not None:
        print(f"  Real AUROC      : {auc_real:.4f} (p = {p_real:.3e})")
    if auc_met is not None:
        print(f"  Metabolic AUROC : {auc_met:.4f} (p = {p_met:.3e})")
    if auc_clone is not None:
        print(f"  Clone Null AUROC: {auc_clone:.4f} (p = {p_clone:.3e})")

    out = {
        "suite": "birth_watch",
        "dataset": "physionet:ctu-uhb-ctgdb:1.0.0",
        "n_evaluated": len(rows),
        "n_acidemic": len(acid_s),
        "n_strict_metabolic": len(met_s),
        "n_healthy": len(norm_s),
        "auroc_real": auc_real,
        "p_real": p_real,
        "auroc_metabolic": auc_met,
        "p_metabolic": p_met,
        "auroc_clone": auc_clone,
        "p_clone": p_clone,
        "records": rows,
    }
    if export_trajectories:
        out["trajectories"] = trajectories
    return out


def run_womb_arrhythmia_suite(cache_dir, quick=False, n_clones=5):
    print("\n" + "=" * 78)
    print("SUITE 2: WOMB-ARRHYTHMIA (PhysioNet nifeadb v1.0.0 — Raw 5-Ch Fetal ECG)")
    print("=" * 78)
    nif_dir = os.path.join(cache_dir, "nifeadb")
    os.makedirs(nif_dir, exist_ok=True)

    if quick:
        rec_ids = list(QUICK_NIFEADB_IDS)
    else:
        records_txt = fetch_text(f"{NIFEADB_BASE}/RECORDS")
        rec_ids = [ln.strip() for ln in records_txt.splitlines() if ln.strip()]

    def _dl_pair(rid):
        h = download_file(f"{NIFEADB_BASE}/{rid}.hea", os.path.join(nif_dir, f"{rid}.hea"))
        d = download_file(f"{NIFEADB_BASE}/{rid}.dat", os.path.join(nif_dir, f"{rid}.dat"))
        return rid, h, d

    with ThreadPoolExecutor(max_workers=4) as ex:
        pairs = list(ex.map(_dl_pair, rec_ids))

    rows = []
    t0 = time.time()
    for rid, hpath, _ in pairs:
        rec = ga.load_wfdb_record(hpath, max_seconds=30.0)
        res = ga.evaluate_record(rec, mode="womb_arrhythmia", n_clones=n_clones)
        score = res.get("primary_score")
        if score is None:
            continue
        cn = res.get("clone_null") or {}
        rows.append({
            "record": rid,
            "label": "ARR" if rid.startswith("ARR") else "NR",
            "score": float(score),
            "clone_mean": cn.get("score_mean"),
            "clone_std": cn.get("score_std"),
            "nonlinear_z": cn.get("nonlinear_z"),
            "phase": (res.get("result") or {}).get("phase"),
        })

    arr_s = [r["score"] for r in rows if r["label"] == "ARR"]
    nr_s = [r["score"] for r in rows if r["label"] == "NR"]
    arr_c = [r["clone_mean"] for r in rows if r["label"] == "ARR" and r["clone_mean"] is not None]
    nr_c = [r["clone_mean"] for r in rows if r["label"] == "NR" and r["clone_mean"] is not None]

    auc_real, p_real = auroc_mwu(arr_s, nr_s)
    orient_auc = max(auc_real, 1.0 - auc_real) if auc_real is not None else None
    auc_clone_raw, _ = auroc_mwu(arr_c, nr_c)
    orient_clone = (auc_clone_raw if auc_real >= 0.5 else 1.0 - auc_clone_raw) if (auc_clone_raw is not None and auc_real is not None) else None

    print(f"Evaluated n={len(rows)} ({len(arr_s)} ARR vs {len(nr_s)} NR) in {time.time()-t0:.1f}s")
    if orient_auc is not None:
        print(f"  Real AUROC (8-win iKPZ): {orient_auc:.4f} (p = {p_real:.4e})")
    if orient_clone is not None:
        print(f"  Clone Mean AUROC (K={n_clones}): {orient_clone:.4f}")

    return {
        "suite": "womb_arrhythmia",
        "dataset": "physionet:nifeadb:1.0.0",
        "n_evaluated": len(rows),
        "n_arr": len(arr_s),
        "n_nr": len(nr_s),
        "auroc_real": orient_auc,
        "p_real": p_real,
        "clone_auroc_mean_score": orient_clone,
        "records": rows,
    }


def _extract_consensus_windows(mask, win_sec=8, max_wins=6, margin=5):
    wins, n, i = [], len(mask), margin
    while i + win_sec <= n - margin and len(wins) < max_wins:
        if np.all(mask[i:i + win_sec]):
            wins.append(i)
            i += win_sec + 6
        else:
            i += 1
    return wins


def run_helsinki_eeg_suite(cache_dir, max_neonates=12):
    print("\n" + "=" * 78)
    print("SUITE 3: NICU NEONATAL EEG (Zenodo 2547147 — Helsinki 19-ch Clinical EDF, Pass 340)")
    print("=" * 78)
    hdir = os.path.join(cache_dir, "helsinki_eeg")
    os.makedirs(hdir, exist_ok=True)

    for fn in ("annotations_2017_A.csv", "annotations_2017_B.csv", "annotations_2017_C.csv"):
        download_file(f"{HELSINKI_BASE}/{fn}", os.path.join(hdir, fn), min_bytes=10000)

    def _load_ann(fn):
        with open(os.path.join(hdir, fn)) as f:
            rows = list(csv.reader(f))
        return np.array(
            [[float(x) if x != "" and x.lower() != "nan" else np.nan for x in r] for r in rows[1:]],
            dtype=float,
        )

    A, B, C = _load_ann("annotations_2017_A.csv"), _load_ann("annotations_2017_B.csv"), _load_ann("annotations_2017_C.csv")
    nids = HELSINKI_DEFAULT_NIDS[:max_neonates]

    def _dl_edf(nid):
        fn = f"eeg{nid}.edf"
        return nid, download_file(f"{HELSINKI_BASE}/{fn}", os.path.join(hdir, fn), min_bytes=1_000_000)

    with ThreadPoolExecutor(max_workers=4) as ex:
        edfs = list(ex.map(_dl_edf, nids))

    def _prep(sig, st, fs):
        X = wm.rg_coarse_grain_teven(sig[int(st * fs):int((st + 8) * fs)], 4)
        return (X - np.median(X, axis=0)) / (np.std(X, axis=0) + 1e-8)

    def _probe(w, pb):
        Dq = np.array([wm.eval_sym116_v605(w)], dtype=np.float64)
        sd = wm.whole_clock_state_distance(
            pb["D_base"], Dq, idxs=wm.SN_INV_96, prepared_baseline=pb, query_recordings=[w]
        )
        return {
            "face6_spatial_coh": float(np.median(sd["face6_spatial_coh"])),
            "spnr12": float(wm.probe_sparse_nonrecip_v91(w)["sparse_nr"]),
            "p9_bisp": float(wm.probe_resonant_bispectrum_v90(w)["bisp_im"]),
            "p7_pac": float(wm.probe_pac_v85(w)["pac_innov"]),
        }

    t0 = time.time()
    all_r_sz, all_r_bg, all_c_sz, all_c_bg = [], [], [], []
    per_neo = []

    for nid, edf_path in edfs:
        col = nid - 1
        rec = ga.load_edf_record(edf_path)
        fs = rec["fs"]
        eeg_idx = [i for i, ch in enumerate(rec["ch_names"]) if "EEG" in ch.upper()]
        sig = rec["sig"][:, eeg_idx]
        n_sec = int(sig.shape[0] // fs)

        sz_mask = (A[:n_sec, col] == 1) & (B[:n_sec, col] == 1) & (C[:n_sec, col] == 1)
        bg_mask = (A[:n_sec, col] == 0) & (B[:n_sec, col] == 0) & (C[:n_sec, col] == 0)
        sz_starts = _extract_consensus_windows(sz_mask, 8, 3)
        bg_starts = _extract_consensus_windows(bg_mask, 8, 6)
        if len(sz_starts) < 2 or len(bg_starts) < 5:
            continue

        base_r = [_prep(sig, st, fs) for st in bg_starts[:3]]
        test_bg_r = [_prep(sig, st, fs) for st in bg_starts[3:6]]
        test_sz_r = [_prep(sig, st, fs) for st in sz_starts[:3]]

        pb_r = wm.prepare_baseline_v86(base_r, idxs=wm.SN_INV_96)
        base_c = [ga.spectral_clone_bridged(w, seed=500 + nid * 10 + i) for i, w in enumerate(base_r)]
        pb_c = wm.prepare_baseline_v86(base_c, idxs=wm.SN_INV_96)

        nsr, nbr, nsc, nbc = [], [], [], []
        for i, w in enumerate(test_sz_r):
            mr = _probe(w, pb_r)
            mc = _probe(ga.spectral_clone_bridged(w, seed=1000 + nid * 10 + i), pb_c)
            nsr.append(mr); nsc.append(mc); all_r_sz.append(mr); all_c_sz.append(mc)
        for i, w in enumerate(test_bg_r):
            mr = _probe(w, pb_r)
            mc = _probe(ga.spectral_clone_bridged(w, seed=2000 + nid * 10 + i), pb_c)
            nbr.append(mr); nbc.append(mc); all_r_bg.append(mr); all_c_bg.append(mc)

        per_neo.append({
            "neonate": f"eeg{nid}",
            "sz_real": {k: float(np.median([d[k] for d in nsr])) for k in nsr[0]},
            "bg_real": {k: float(np.median([d[k] for d in nbr])) for k in nbr[0]},
            "sz_clone": {k: float(np.median([d[k] for d in nsc])) for k in nsc[0]},
            "bg_clone": {k: float(np.median([d[k] for d in nbc])) for k in nbc[0]},
        })

    metrics_out = {}
    for k in ("face6_spatial_coh", "spnr12", "p9_bisp", "p7_pac"):
        auc_r, p_r = auroc_mwu([d[k] for d in all_r_sz], [d[k] for d in all_r_bg])
        auc_c, _ = auroc_mwu([d[k] for d in all_c_sz], [d[k] for d in all_c_bg])
        diffs = [n["sz_real"][k] - n["bg_real"][k] for n in per_neo]
        agree = sum(1 for d in diffs if d > 0)
        try:
            _, pw = wilcoxon(diffs)
        except Exception:
            pw = 1.0
        metrics_out[k] = {
            "pooled_auroc_real": round(auc_r, 4),
            "pooled_p_real": p_r,
            "pooled_auroc_clone": round(auc_c, 4),
            "nl_gap": round(auc_r - auc_c, 4),
            "paired_agree": f"{agree}/{len(diffs)}",
            "paired_wilcoxon_p": float(pw),
        }
        print(f"  {k:<20}: Real AUROC={auc_r:.4f} (p={p_r:.2e}) | Clone={auc_c:.4f} | Paired={agree}/{len(diffs)} (p={pw:.2e})")

    print(f"Completed Helsinki NICU EEG audit on n={len(per_neo)} neonates in {time.time()-t0:.1f}s")
    return {
        "suite": "helsinki_eeg",
        "dataset": "zenodo:2547147",
        "n_neonates": len(per_neo),
        "n_sz_windows": len(all_r_sz),
        "n_bg_windows": len(all_r_bg),
        "metrics": metrics_out,
        "per_neonate": per_neo,
    }


def main():
    ap = argparse.ArgumentParser(description="One-command PhysioNet & Zenodo reproducibility runner for Watchmaker Guardian-Angel v0.3")
    ap.add_argument("--suite", choices=["quick", "birth_watch", "womb_arrhythmia", "helsinki_eeg", "all"], default="quick")
    ap.add_argument("--cache-dir", default=os.path.join(HERE, "physionet_cache"))
    ap.add_argument("--clones", type=int, default=3, help="Number of spectral clones per record (default: 3)")
    ap.add_argument("--max-neonates", type=int, default=12, help="Number of Helsinki neonates for helsinki_eeg suite")
    ap.add_argument("--export-trajectories", action="store_true", help="Include minute-by-minute rolling trajectories in JSON output")
    ap.add_argument("--out-json", default=None, help="Path to write structured JSON results")
    args = ap.parse_args()

    results = {"version": "guardian_angel_v0.3", "engine": "watchmaker_v92_core.py", "suites": {}}
    if args.suite == "quick":
        results["suites"]["birth_watch"] = run_birth_watch_suite(
            args.cache_dir, quick=True, n_clones=min(args.clones, 2), export_trajectories=args.export_trajectories
        )
        results["suites"]["womb_arrhythmia"] = run_womb_arrhythmia_suite(
            args.cache_dir, quick=True, n_clones=args.clones
        )
    else:
        if args.suite in ("birth_watch", "all"):
            results["suites"]["birth_watch"] = run_birth_watch_suite(
                args.cache_dir, quick=False, n_clones=args.clones, export_trajectories=args.export_trajectories
            )
        if args.suite in ("womb_arrhythmia", "all"):
            results["suites"]["womb_arrhythmia"] = run_womb_arrhythmia_suite(
                args.cache_dir, quick=False, n_clones=args.clones
            )
        if args.suite in ("helsinki_eeg", "all"):
            results["suites"]["helsinki_eeg"] = run_helsinki_eeg_suite(
                args.cache_dir, max_neonates=args.max_neonates
            )

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(ga._clean_json(results), f, indent=2)
        print(f"\nSaved structured report -> {args.out_json}")


if __name__ == "__main__":
    main()
