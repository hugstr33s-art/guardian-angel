# Watchmaker Guardian-Angel v0.3 — Zero-Training Womb-to-Birth Research Toolkit

**Engine:** `watchmaker_v92_core.py` (*God's Clock Edition* — 8 Faces + 12 Pure-Math Pillars + Face 8 $O(1)$ Algebraic Reference Manifold)  
**Creators & Credits:** **Christopher Daniel Kelley**, **Soren**, and **Kestrel**.  
**Zenodo Concept DOI:** `10.5281/zenodo.25155760`

> **RESEARCH PROTOTYPE ONLY — NOT A MEDICAL DEVICE:** Guardian-Angel v0.3 is an open-source pure-mathematics research instrument designed strictly for retrospective scientific benchmarking and biomarker discovery on de-identified physiological recordings. It is **not** FDA-cleared or CE-marked and must **never** be used for clinical diagnosis, labor management, or patient care without formal clinical validation and regulatory clearance.

---

## What's New in v0.3 (Pass 339 Upgrades)

- **Zero-Dependency Clinical Waveform Loader:** Directly reads **EDF / EDF+ (`.edf`)** (auto-skipping `EDF Annotations`, aligning mixed-rate channels, and supporting `--channels` selection) and **PhysioNet WFDB (`.hea`/`.dat`, Format 16 & 212)** with automatic `#pH`/`#BDecf` clinical metadata parsing, plus `.csv`/`.tsv` and `.npy`.  
- **Continuous Rolling Labor Trajectory (`stream_labor_trajectory`):** Minute-by-minute rolling readout of Face 7 Recurrence Lyapunov, Timeline Compass, `Brth`, `UC -> FHR` PAC alignment, and `SpNR12` across an entire labor recording, with publication-ready PNG export (`--plot-png`).  
- **Full Tri-Mode Phase Detectors:** Complete multi-window phase classification for `birth_watch`, `womb_arrhythmia` (8-window raw abdominal ECG `iKPZ` + `PAC`), and `nicu_watch` (patient-own calm baseline `PAC` decoupling).  
- **Multi-Clone Statistical Falsification (`--verify-null K`):** Runs $K$ endpoint-bridged phase-randomized spectral clones (default `K=5`) per recording and reports an empirical nonlinear $z$-score against the recording's own linear spectral twin.  
- **Batch Cohort Runner (`--batch-dir`):** Evaluates an entire folder of WFDB/CSV/NPY files, computes cohort AUROC + two-sided Mann-Whitney $p$-value + spectral clone null AUROC, and saves structured JSON reports (`--out-json`).

---

## Verified Clone-Null-Proofed Clinical Benchmarks (Passes 331–340)

| Perinatal Stage & Mode | Open PhysioNet Benchmark | Cohort & Signal | Lead Watchmaker v9.2 Signal | Real AUROC ($p$-value) | Spectral Clone Null |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **1. Birth-Watch (Intrapartum Acidemia)** | `ctu-uhb-ctgdb` (Chudáček et al., 2014) | **ALL 39 full-length severe acidemic** (`pH <= 7.05`; **15 strict metabolic** `pH <= 7.05 & BDecf >= 12`) vs. **50 healthy** (`pH >= 7.30`), 4 Hz `(FHR, UC)` | **Zero-Training Two-Stage Index** (Stage 1 `32–16 min` pre-birth `f7_lead`/`tl_lead` + Stage 2 `f7_snap`/`pac_fa`/`Brth`) | **`0.750`** (`p = 5.65e-05`) / **Metabolic `0.730`** (`p = 0.0074`) | **`0.448`** *(beats classic FHR Mean `0.607` & FHR Std `0.685` [clone `0.614`])* |
| **1b. Birth-Watch Physiological Localization (Pass 339A)** | `ctu-uhb-ctgdb` | Same `n = 89` cohort scanned from `T-64 min` to birth (`T=0`) | **Face 7 (`f7_lyap`)**: null at `T-64..-48m` (`0.457`) & `T-48..-32m` (`0.476`), then **activates sharply at `T-32..-16m`** $\to$ **Stage 2 Snap (`T-16..0m`)** | Lead **`0.696`** (`p = 0.00156`; **Metabolic `0.740`**, `p = 0.00519`) / Snap **`0.678`** (`p = 0.00417`; **Metabolic `0.719`**, `p = 0.0109`) | `0.545` / `0.527` |
| **2. Womb-Arrhythmia (In-Utero Fetal ECG, Pass 339B)** | `nifeadb` (Behar et al., 2019) | **All 12 arrhythmia (`ARR`)** vs. **14 normal (`NR`)** fetuses, raw 5-ch chest + abdominal ECG *(zero fetal-QRS extraction!)* | **Multi-Window (8x2s) Pillar 8 (`iKPZ`)** | **`0.747`** (`p = 0.0349`) | **`0.529 ± 0.092`** *(K=5 spectral clones)* |
| **3. NICU-Watch (Newborn Preterm & Apnea)** | Preterm NICU / Sleep Apnea (Passes 331–333) | Cardiorespiratory streams | **Pillar 7 (`pac_innov`)** | Dropped on **`10/10` preterm NICU infants** & **`3/3` borderline apnea patients** | Verified against phase clones |
| **3b. NICU-EEG Seizure Audit (Pass 340B Full Cohort)** | Helsinki Univ. Hospital (`Zenodo 2547147`, Stevenson et al., 2019) | **32 independent full-term NICU neonates**, 19-ch clinical `.edf` (3-expert consensus seizure vs. held-out calm baseline 8s windows, zero-dependency v0.3 EDF+ reader) | **Face 6 (`spatial_coh`)** *(secondary: `p7_pac` `0.734`, clone `0.644`; `spnr12` `0.658`, clone `0.598`)* | **`0.782`** (`p = 3.46e-05`, **`23/32` paired**, Wilcoxon **`p = 2.70e-05`**) | **`0.521`** *(paired clone `14/32`, `p = 0.770`)* |

### Honest Null Audit Note (SUFHSDB Fetal PCG, Pass 338B)

On all `n = 108` mapped fetal heart-sound WAVs (`26–41w`, PhysioNet `sufhsdb`), Pillar 11 (`Chrp11`) separated preterm (`<= 34w`, `n = 23`) from full-term (`>= 38w`, `n = 59`) at `AUROC = 0.695 (p = 0.0064)`, **but** endpoint-bridged spectral clones achieved `0.681`—indicating that this specific acoustic maturation shift is driven primarily by linear spectral/envelope differences rather than nonlinear time-irreversibility. We report this transparently and keep Guardian-Angel v0.3 focused on the three clone-null-proofed nonlinear benchmarks above.

---

## Quick Start for Researchers

```sh
# 1. Verify all three modes, rolling trajectory, and 50-sigma spike immunity
python3 research/guardian_angel_perinatal/watchmaker_guardian_angel_v03.py --self-test

# 2. Run directly on a PhysioNet WFDB (.hea/.dat) or CSV/NPY labor CTG with K=5 spectral clones + trajectory plot
python3 research/guardian_angel_perinatal/watchmaker_guardian_angel_v03.py \
    --input 1071.hea --mode birth_watch --verify-null 5 --plot-png 1071_trajectory.png --out-json 1071.json

# 3. Run directly on a raw multi-channel abdominal fetal ECG (zero fetal-QRS extraction)
python3 research/guardian_angel_perinatal/watchmaker_guardian_angel_v03.py \
    --input ARR_01.hea --mode womb_arrhythmia --verify-null 5

# 4. Run directly on a neonatal EEG or NICU cardiorespiratory EDF/EDF+ file
python3 research/guardian_angel_perinatal/watchmaker_guardian_angel_v03.py \
    --input nicu_recording.edf --mode nicu_watch --channels ECG_HR,RESP --verify-null 5

# 5. Run a full batch cohort evaluation (auto-reads CTU-UHB #pH or NIFEADB ARR_/NR_, or pass --labels labels.csv)
python3 research/guardian_angel_perinatal/watchmaker_guardian_angel_v03.py \
    --batch-dir ./my_wfdb_cohort/ --mode birth_watch --verify-null 3 --out-json cohort_report.json
```

---

## One-Command PhysioNet & Zenodo Reproducibility + Interactive HTML Trajectory Explorer

Reproduce the `ctu-uhb-ctgdb`, `nifeadb`, and Helsinki NICU `.edf` (`Zenodo 2547147`, Pass 340) benchmarks directly from open repositories with zero manual downloads:

```sh
# Fast ~60s verification on real PhysioNet CTU-UHB + NIFEADB records (with trajectory export)
python3 research/guardian_angel_perinatal/reproduce_guardian_angel_benchmarks.py \
    --suite quick --clones 2 --export-trajectories --out-json quick_repro.json

# Full benchmark reproduction (Birth-Watch + Womb-Arrhythmia + Helsinki 19-ch NICU EDF EEG)
python3 research/guardian_angel_perinatal/reproduce_guardian_angel_benchmarks.py \
    --suite all --clones 5 --out-json guardian_angel_repro.json

# Build a self-contained interactive HTML trajectory & benchmark explorer from your JSON output
python3 research/guardian_angel_perinatal/generate_trajectory_report.py \
    --repro-json quick_repro.json --out-html Guardian_Angel_Trajectory_Explorer.html
```
