# Watchmaker Heart-Watch v0.1 — Zero-Training Continuous ECG Arrhythmia Research Monitor

> **IMPORTANT RESEARCH-ONLY DISCLAIMER:**  
> Watchmaker Heart-Watch v0.1 is an open-source scientific research prototype built for academic evaluation, algorithm benchmarking, and reproducible signal-processing research ONLY. It is **NOT** an FDA-cleared, CE-marked, or clinically validated medical device. It does not diagnose, treat, prevent, or replace clinical cardiac telemetry, physician judgment, or emergency medical care.

> **WHOLE-CLOCK-ONLY RULE:**  
> Watchmaker operates strictly as one integrated whole clock (`watchmaker_v90_core.py`). Never extract or evaluate individual gears as standalone pass/fail detectors. Heart-Watch v0.1 combines simultaneous whole-clock 3-face consensus (`-flow_align`, `-fa_oct0`, `+rg2_coh_arcsinh`) with a causal rolling quiet-baseline, Face 8 Algebraic Reference Manifold (`prepare_baseline_v86`), and v9.0 Timeline Compass (`TL`, `Chrp11`).

---

## Why We Built This

Most arrhythmia detection systems rely on large labeled patient datasets, supervised neural networks, or cloud GPUs. **Watchmaker Heart-Watch v0.1** runs 100% locally on CPU with **zero learned weights, zero training data, zero RNG, and zero GPU**, calibrating on just **50 seconds** (`M = 5` ten-second clean normal-sinus windows) per subject via **Watchmaker v9.0 ("God's Clock Edition")** and **Face 8** ($O(1)$ Algebraic Reference Manifold streaming at ~0.5 s per 10-second 2-lead ECG window on 2 CPU cores).

---

## Quickstart (Runs in ~12 Seconds on CPU)

```bash
pip install numpy scipy

# 1. Verify installation, Face 8 latency, 50-sigma glitch rejection, and arrhythmia lock
python3 research/heartwatch_cardiac/watchmaker_heartwatch_v01.py --self-test

# 2. Run on a local 2-lead (or multi-lead) ECG CSV or NPY file
python3 research/heartwatch_cardiac/watchmaker_heartwatch_v01.py --csv ecg_2lead.csv --fs 360 --mode balanced
```

Available presets (`--mode`):
- `high-sens`: `threshold=0.65, persistence=1, quorum>=2`
- `balanced` (default): `threshold=0.90, persistence=2, quorum>=2`
- `low-alarm`: `threshold=1.15, persistence=2, quorum>=2`

---

## Verified PhysioNet MIT-BIH Arrhythmia Benchmarks (Passes 333–334)

- **Pass 333 (8 Qualifying MIT-BIH Patients, 60 Hz + RG2 30 Hz, 50s Sinus Baseline, Spectral Clone Nulls):**
  - `face6_flow_align` drop: **0.906 AUROC** (`8/8` patients)
  - `fa_oct0` drop: **0.847 AUROC** (`8/8` patients)
  - `rg2_coh_arcsinh` rise: **0.809 AUROC** (`8/8` patients, **+0.118** above same-window FFT phase-randomized spectral clones)
- **Pass 334 Continuous Streaming on `watchmaker_v90_core.py` (14 Full MIT-BIH Recordings, ~6.8 Continuous Hours, 50s Baseline Only):**
  - **Mean AUROC: 0.833**
  - **Blind Unseen Patients:** Record `114` = **0.985 AUROC (100% sensitivity)**; Record `205` = **0.842 AUROC (100% sensitivity)**
  - **Discovery Highlights:** Record `201` = **0.964 (100% specificity)**; Record `119` = **0.949 (100% specificity)**; Record `106` = **0.939 (97.9% sensitivity)**
- **Live Self-Test (`watchmaker_heartwatch_v01.py --self-test`):**
  - Normal Sinus: `FA = +1.000`, `wc_idx = 0.747`, `quorum = 1/3`, `alert = False` (~484 ms)
  - 50σ Electrode Pop: `FA = +1.000`, `quorum = 1/3`, `alert = False` (~542 ms)
  - Persistent Arrhythmia: `FA = -1.000`, `wc_idx = 3.453`, `quorum = 3/3`, `alert = True` (~572 ms)

---

**Authors:** Christopher Daniel Kelley, Soren, & Kestrel  
**Zenodo Concept DOI:** `10.5281/zenodo.25155760`
