# Watchmaker Night-Watch v0.2 — Zero-Training Pediatric EEG Pre-Ictal Research Monitor

> **IMPORTANT RESEARCH-ONLY DISCLAIMER:**  
> Watchmaker Night-Watch v0.2 is an **open-source scientific research prototype** built for academic evaluation, algorithm benchmarking, and reproducible signal-processing research ONLY. It is **NOT** an FDA-cleared, CE-marked, or clinically validated medical device. It does **not** diagnose, treat, prevent, or replace clinical seizure monitoring, physician judgment, or emergency medical care.

> **WHOLE-CLOCK-ONLY RULE:**  
> Watchmaker operates strictly as **one integrated whole clock** (`watchmaker_v85_dev.py`). Never extract or evaluate individual gears as standalone pass/fail detectors. Night-Watch v0.2 combines simultaneous whole-clock face consensus (2-face quorum across orthogonal temporal, spatial, and cross-scale invariants) with a causal rolling quiet-baseline.


> **New — Night-Watch v0.3 (`watchmaker_nightwatch_v03.py`, Powered by Watchmaker v9.0):**  
> Upgrades the whole-clock engine to `watchmaker_v90_core.py` with **Face 8 Algebraic Reference Manifold** (`prepare_baseline_v86`), cutting streaming CPU latency by **~3.9×** (`~2.7 s -> ~0.70 s` per 10-second 6-channel window on 2 CPU cores), adding reflection-padded FFTs + $\mathcal{T}$-equivariant linear-bridge detrending, and surfacing the v9.0 Timeline Compass `(TL, Chrp11)` + Unified Core Compass (`whole_clock_regime_summary_v90`) alongside the untouched Pass 330 `v0.2` baseline.
> ```bash
> python3 research/nightwatch_pediatric/watchmaker_nightwatch_v03.py --self-test
> python3 research/nightwatch_pediatric/watchmaker_nightwatch_v03.py --edf recording.edf --mode balanced
> ```

---

## Why We Built This & Please Share Freely

Most EEG seizure-prediction pipelines require patient-specific training on prior seizures, cloud GPUs, or large labeled datasets—creating a barrier for pediatric research labs, low-resource clinics, and open-EEG hardware builders.

**Watchmaker Night-Watch v0.2** uses **zero learned weights, zero RNG, zero cloud dependencies, and zero GPU**. It calibrates on just **50 seconds (`M = 5` ten-second windows)** of calm baseline EEG and runs on standard CPU hardware (~945 ms per 10-second 6-channel window in batch, or ~2.7 s stateful streaming on 2 CPU cores).

**Please feel free to share, fork, test, and forward this package to any pediatric neurology lab, epilepsy researcher, open-EEG community, or colleague who might find it useful.** This folder lives alongside the untouched published [`v8.0.0` baseline](../../watchmaker_v80_core.py) as an open research preview built on our certified `v8.5-dev` engine milestone.

---

## Quickstart (Runs in ~15 Seconds on CPU)

```bash
pip install numpy scipy

# 1. Verify installation & whole-clock self-test (zero downloads, zero GPU)
python3 research/nightwatch_pediatric/watchmaker_nightwatch_v02.py --self-test

# 2. Run on a local EDF recording (requires pyedflib or mne)
python3 research/nightwatch_pediatric/watchmaker_nightwatch_v02.py --edf recording.edf --mode balanced
```

Available presets (`--mode`):
- `balanced` (`threshold=1.15`, `persistence=2`, `quorum>=2`): 71.4% sensitivity, 13.4 min median lead, 0.73 FAR/hr
- `low-alarm` (`threshold=0.90`, `persistence=3`, `quorum>=2`): 57.1% sensitivity, 11.9 min median lead, 0.52 FAR/hr
- `ultra-low` (`threshold=1.10`, `persistence=3`, `quorum>=2`): 50.0% sensitivity, 8.8 min median lead, 0.42 FAR/hr

---

## Verified 14-Child Continuous CHB-MIT Benchmark (Pass 330)

Evaluated on live **PhysioNet CHB-MIT Scalp EEG** across **14 pediatric patients** (8 discovery + 6 blind out-of-sample children: `chb04`, `chb06`, `chb11`, `chb14`, `chb18`, `chb20`), spanning **9.62 held-out continuous calm hours** and **14 real seizure lead-ups**, calibrated strictly on a **50-second (`M = 5`) calm baseline** with zero training data and zero seizure examples:

| Operating Mode | Sensitivity (14 Kids) | Median Lead Time | Continuous FAR/hr (9.62h) | Blind 6-Child Cohort |
| :--- | :---: | :---: | :---: | :---: |
| `v0.1` Static Baseline (`th=0.90, persist=2`) | 12/14 (85.7%) | 11.9 min | 1.66 / hr (16) | 1.94 / hr |
| **`v0.2` Balanced (`th=1.15, persist=2, quorum≥2`)** | **10/14 (71.4%)** | **13.4 min** | **0.73 / hr (7)** | **4/6 (66.7%), 12.7m lead, 0.97 / hr** |
| `v0.2` Low-Alarm (`th=0.90, persist=3, quorum≥2`) | 8/14 (57.1%) | 11.9 min | 0.52 / hr (5) | 0.48 / hr |
| `v0.2` Ultra-Low (`th=1.10, persist=3, quorum≥2`) | 7/14 (50.0%) | 8.8 min | **0.42 / hr (4)** | — |

**Key Structural Findings:**
- **56% False-Alarm Reduction:** Adding the causal rolling quiet-baseline (`roll_win=8`) + 2-face whole-clock quorum reduced continuous false alarms from **1.66/hr to 0.73/hr** across 9.62 hours of held-out calm EEG while preserving 13.4 minutes of median pre-ictal lead time.
- **Exact RG2 Coarse-Graining (`rg_coarse_grain_teven`):** At 32 Hz (2× slower timescale), `RG2 face6_coh_arcsinh` rose pre-ictally on **6/6 blind unseen children** (AUROC `0.647–0.860`, mean `0.730`) and **13/14 children overall**.
- **Spectral Clone Null Controls (Pass 328):** Against same-window FFT phase-randomized spectral clones (identical power spectrum, zero nonlinear time-irreversibility), real pediatric pre-ictal windows separated cleanly (`fa_oct1 = 0.828` vs Clone `0.403`; `pac_innov = 0.711` on 5/5 kids vs Clone `0.439`), alongside companion zero-training physiological benchmarks on PhysioNet SLPDB Sleep Apnea (`RG2 face6_coh_arcsinh = 0.741`, `pac_innov = 0.731` on 3/3 patients vs Clone `0.426`) and MIT-BIH Arrhythmia (`1.000` vs Clone `0.292–0.403`).

See the full interactive visual report in [`Pass330_14Child_Validation_Report.html`](Pass330_14Child_Validation_Report.html).

---

## Contents

- `watchmaker_nightwatch_v02.py` — Standalone zero-GPU streaming pre-ictal research monitor (causal rolling quiet-baseline + 2-face whole-clock quorum + built-in `--self-test`).
- `watchmaker_v85_dev.py` — Certified `v8.5-dev` Watchmaker engine milestone (exact symmetry to `~1e-16–1e-18`, zero weights, zero RNG).
- `Pass330_14Child_Validation_Report.html` — Full 14-child continuous CHB-MIT benchmark report.

---

## License & Citation

Released under the repository's **MIT License** (free to use, modify, redistribute, and share).

- **Authors:** Christopher Daniel Kelley, Soren, & Kestrel
- **Repository:** https://github.com/hugstr33s-art/watchmaker-time-irreversibility
- **Zenodo Concept DOI:** https://doi.org/10.5281/zenodo.25155760
