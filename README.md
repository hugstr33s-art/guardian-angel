# Guardian-Angel v2.5.1

**A free, open-source, zero-training physiological waveform monitor and bedside artifact filter — written in pure Python + NumPy.**

> **FREE TO USE FOREVER.** If you are a clinician, researcher, student, or engineer and Guardian-Angel helps your work, it is completely free and open-source to use forever—including all future upgrades we release.
>
> **RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.** All monitors and subtools in this repository are strictly mathematical research prototypes. They are **not** FDA-cleared or CE-marked medical devices and must never be used for clinical diagnosis, alarm escalation, labor management, ICU triage, or patient care without formal clinical validation and regulatory approval.

---

## What It Does (In Plain English)

1. **Catches real patient/sensor drift early — without training a model:** Drop in a standard multi-channel CSV export from monitors you already have (ECG, PPG, blood pressure, respiration, CTG, EEG, or any sensor array). Guardian-Angel builds a quick local baseline for each recording and flags genuine cross-channel shifts using pure math—no GPUs, no cloud uploads, and no hospital-specific training data.
2. **Separates bad wires from real emergencies:** A dual-layer signal-integrity check distinguishes **hardware artifacts** (inverted/swapped leads, flatlines, lead-off disconnects, and heavy noise) from **true physiological or physical regime changes**, and tells you *which exact channel* moved.
3. **Runs on any ordinary laptop or desktop:** Zero proprietary dependencies—just Python and `numpy`.

---

## Try It in 60 Seconds (Step-by-Step)

### Step 1: Download & Install

```bash
git clone https://github.com/hugstr33s-art/guardian-angel.git
cd guardian-angel
pip install -r requirements.txt
```

*(Only `numpy`, `scipy`, and `matplotlib` are required—no PyTorch, no TensorFlow, no GPU.)*

### Step 2: Run the Built-In Self-Test (No Data Needed)

Verify everything works on your machine in a few seconds:

```bash
python guardian_angel_suite.py --self-test-all
```

### Step 3: Test It on Your Own CSV File

Export any multi-channel recording as a standard **CSV file** where **each row is a time step** and **each column is a sensor channel** (e.g., `ECG, PPG, Resp, SpO2` or `HR, ABP, EtCO2`). Then run one command:

```bash
# Not sure which template to pick? Drop in ANY multi-channel CSV:
python guardian_angel_suite.py --monitor any-sensor --csv your_file.csv --html-report report.html

# Or pick a medical specialty template directly:
python guardian_angel_suite.py --monitor sepsis     --csv icu_vitals.csv     --html-report sepsis.html
python guardian_angel_suite.py --monitor or-watch   --csv surgery_stream.csv --html-report or.html
python guardian_angel_suite.py --monitor birth      --csv labor_ctg.csv      --html-report birth.html
python guardian_angel_suite.py --monitor heart      --csv ecg_2lead.csv      --html-report heart.html
python guardian_angel_suite.py --monitor breath     --csv resp_3ch.csv       --html-report breath.html
python guardian_angel_suite.py --monitor night      --edf child_eeg.edf      --html-report night.html
python guardian_angel_suite.py --monitor integrity  --csv ecg_stream.csv     --html-report integrity.html
```

Open the generated `.html` file in any web browser (works 100% offline) to view the timeline, alert tiers, and per-channel breakdown.

### Step 4: How to Read the Output

Every monitor reports both a **severity tier** and an **artifact/event classification**:

| Label | What It Means |
| :--- | :--- |
| **`CALM`** | Signal is inside its quiet local baseline (`unified_z < 1.60`). |
| **`WATCH`** | Early single-window shift (`unified_z >= 1.60`); `channels_fired` / `top_channel_name` shows which channel moved. |
| **`ELEVATED`** | Sustained multi-window departure (`unified_z >= 2.20` for 2+ windows). |
| **`HIGH`** | High-confidence sustained departure (`unified_z >= 3.00` for 2+ windows). |
| **`PURE_POLARITY_FLIP`** | Lead/sensor polarity was inverted ($x \to -x$) with no underlying physical regime break (sensor/wiring issue). |
| **`FLATLINE_LEAD_OFF`** | Sensor disconnected or stuck flat (hardware/lead-off issue). |
| **`PHYSICAL_REGIME_SHIFT`** | Genuine physical/physiological change in signal dynamics. |
| **`MIXED_FLIP_AND_REGIME`** | Both a lead inversion *and* a real physical regime shift occurred together. |

---

## Which Monitor Should I Use?

Run `python guardian_angel_suite.py --list` anytime to see every available monitor.

### 17 Medical Specialty Templates (Research Prototypes Only)

| Category | CLI Flag (`--monitor ...`) | Focus / Typical Channels |
| :--- | :--- | :--- |
| **ICU & Critical Care** | `sepsis` | ICU Multi-Vital Sepsis-Watch (HR, Resp, SpO2, PPG) |
| | `trauma-watch` | ER / Pre-Hospital Hemorrhagic Shock (HR, SBP, PPG-PI) |
| | `neuro-icu` | Stroke, TBI & Autoregulation (ABP, ICP, CPP, EEG) |
| | `dialysis-watch` | Intradialytic Hypotension & Fluid Shift (BP, PPG, RBV) |
| **Operating Room** | `or-watch` | Anesthesia & OR Monitoring (EEG/BIS, ECG, Pleth, EtCO2, ABP) |
| **Perinatal & Pediatric** | `birth` | Intrapartum Labor CTG (FHR, UC) |
| | `maternal-watch` | Coupled Maternal-Fetal / Preeclampsia (M-ABP/ECG + FHR) |
| | `womb` | Non-Invasive 5-ch Fetal ECG Arrhythmia |
| | `nicu` | 19-ch Neonatal Seizure EEG |
| | `night` | Pediatric Seizure EEG (`--edf` supported) |
| **Cardiac & Respiratory** | `heart` | Cardiac ECG Arrhythmia (`>= 30 Hz` recommended for QRS) |
| | `breath` | Respiratory & Sleep Apnea (Resp, SpO2) |
| | `onco-cardio` | Cardiotoxicity & Infusion Reactions (ECG, PPG, Temp) |
| **Ambulatory & Specialty** | `sleep-watch` | Polysomnography & Nocturnal Dysautonomia (EEG, EOG, SpO2) |
| | `epilepsy-watch` | Wearable Ambulatory & SUDEP (PPG, EDA, Accel, 1L-ECG) |
| | `gait-watch` | Parkinson's Freezing-of-Gait & Rehab (IMU + sEMG) |
| | `metabolic-watch` | Glycemic & Autonomic Hypoglycemia (CGM, RoC, HRV, EDA) |

### Universal Physical Sensors & Fleet Scale Modes

- **Zero-Config Any CSV:** `--monitor any-sensor --csv your_data.csv`
- **8 Physical Sensor Divisions:** `industrial-watch` (pumps/turbines/SKAB), `grid-watch` (power grids), `battery-watch` (EV/thermal runaway), `aero-watch` (drones/aerospace/marine), `structural-watch` (bridges/dams/turbines), `seismic-watch` (geophysics/hydrology), `robotics-watch` (actuators/encoders), `datacenter-watch` (server thermal/PDU).
- **Signal Integrity Only:** `--monitor integrity` (standalone pure-NumPy dual-layer artifact & drift detector).
- **Multi-Stream Fleet & Command Modes:** `--monitor army` (all 25 divisions / 134 channels), `--monitor vector-fleet` (batch-vectorized high-density engine), `--monitor domain-bus`, `--monitor meta`, `--monitor council`.
- **Optional Horolog Bridge:** `--monitor horolog` (100% optional; Guardian-Angel never requires downloading Horolog).

---

## Verified Benchmarks & Honest Limits

We strictly separate **real clinical cohorts**, **blind real-sensor benchmarks**, and **synthetic CPU throughput**—never mixing them together.

### 1. Real Clinical Cohorts (Strictly Causal, Zero Training)
- **PhysioNet BIDMC ICU Cohort (`n = 25` patients):** **0.7279** Sepsis-Watch ROC-AUC with **0 false `HIGH` alerts** across all 16 stable normoxic patients. On `bidmc_02`, signed-symmetry separation scored **100/100** down to **0 dB SNR**.
- **Helsinki NICU 19-ch Neonatal Seizures (`Zenodo 2547147`, `n = 32`):** **0.8760 AUROC** (`p = 2.43e-07`, paired 28/32).
- **PhysioNet CHB-MIT 23-ch Pediatric Epilepsy (`n = 10`):** **0.7800** ictal AUROC (`+0.4700` nonlinear gap over clone null).
- **PhysioNet Apnea-ECG (`a01r, a03r, b01r, c01r`):** **0.7831** mean AUROC (`0.9929` on `a01r`).
- **PhysioNet MIT-BIH Arrhythmia (`n = 5`):** **0.7649** mean AUROC (`1.000` on `119`).
- **PhysioNet NIFEADB Fetal ECG (`n = 26`):** **0.7470 AUROC** (`p = 0.0349`).
- **PhysioNet CTU-UHB Intrapartum CTG:** `0.9200` AUROC on initial `n = 10` cohort; `0.6800` raw `|fleet_tau|` AUROC on scaled `n = 30` blind cohort (double-baselining attenuation transparently tracked as an active optimization target).

### 2. Reproducible Blind & Adversarial Multi-Sensor Benchmark (`v2.5.1`)
Run `python benchmark_v25_ironclad.py` (results saved in `benchmark_v25_ironclad_results.json`) against all 34 real public [SKAB](https://github.com/hugstr33s-art/SKAB) fault files + `anomaly-free.csv` with **onset labels hidden**:
- **Blind Detection Accuracy:** **0.8506 mean / 0.8775 median ROC-AUC** (vectorized engine) and **0.8410 mean / 0.8888 median ROC-AUC** (4-domain bus), vs. **0.5042** on a shuffled-label null control.
- **Noise Immunity (Real Data):** Median ROC-AUC stays steady from Clean (**0.8888**) through +20 dB (**0.8832**), +10 dB (**0.8897**), +3 dB (**0.9065**), and **0 dB SNR (0.9068)**.
- **Adversarial & Artifact Tests:** **100% (34/34)** flatline detection, **100% (34/34)** stealth mixed-attack detection, **85.3% (29/34)** clean pure-flip rejection.
- **Contaminated Startup Regimes:** When a recording starts **100% already inside a fault** (0% calm baseline), a self-anchored monitor alone catches `5/33` (`15.2%`), while adding a **healthy-fleet reference envelope** raises catch to **33/33 (100%)**.
- **Known Honest Limit (`anomaly-free.csv` monotonic thermal warmup):** Over a 9,400-second continuous monotonic warmup with no fault, static baseline (`ema=0.0`) flags `95.42%` HIGH; Watcher-Gated EMA (`ema=0.08`) lowers this to `26.41%`—still an active tuning area for slow monotonic drift.

### 3. Measured CPU Speed (Strictly Separate from Accuracy)
Measured on a standard 2-core Linux CPU (7.8 GiB RAM, zero GPU):
- **Real 8-channel SKAB streams (1 core):** `1,000` simultaneous streams (`8,000` sensors) in **8.66 ms/step (115.54 Hz)**.
- **Synthetic 6-channel streams (2 cores):** `10,000` simultaneous streams (`60,000` sensors) in **42.2 ms/step (23.71 Hz)**.

---

## Where Everything Lives (Repo Map)

| File | What It Does |
| :--- | :--- |
| `guardian_angel_suite.py` | **Main entry point** — run any monitor, CSV file, or `--self-test-all` from here. |
| `guardian_angel_signal_integrity.py` | Core pure-NumPy dual-layer signal-integrity & artifact engine (v2.2). |
| `guardian_angel_domain_bus.py` | Universal pluggable N-domain bus + causal baseline contamination guard + HTML reports. |
| `guardian_angel_medical_specialties.py` | 10 expanded medical specialty definitions (bringing total to 17). |
| `guardian_angel_sensor_domains.py` | 8 physical sensor divisions + zero-config `any-sensor` CSV loader. |
| `guardian_angel_vector_fleet.py` | Batch-vectorized `(N, T, C)` pure-NumPy fleet engine (1,000–10,000+ streams). |
| `guardian_angel_army.py` | 4-tier hierarchical command bus (25 divisions / 134 channels) + ceiling test. |
| `benchmark_v25_ironclad.py` | Reproducible blind, adversarial, SNR, startup-contamination, and null-control benchmark. |
| `run_all_self_tests.py` | Runs the complete core and full self-test suite. |
| `guardian_angel_horolog_bridge.py` | Optional bridge to public [Horolog-312](https://github.com/hugstr33s-art/horolog-312) (never required). |

---

<details>
<summary><strong>Detailed Version History (v2.5.1 down to v1.3.0)</strong></summary>

- **v2.5.1:** Added `benchmark_v25_ironclad.py` & `benchmark_v25_ironclad_results.json` proving blind SKAB detection (onset hidden), 3 startup contamination regimes (including 100% in-fault fleet-reference catch `33/33`), adversarial spoofing, +20 dB → 0 dB SNR curve, vectorized real-SKAB accuracy/speed, and shuffled-label null control.
- **v2.5.0:** Added `guardian_angel_vector_fleet.py` (~495× batch-vectorized pure-NumPy dual-layer engine), tested up to 10,000 synthetic 6-ch streams (`60,000` channels) at `23.71 Hz` on 2 CPU cores.
- **v2.4.0:** Added 4-Tier Hierarchical Command Chain (`Frontline Angels -> Sergeants -> 24 Colonels -> 1 General`, zero units dropped) and `--ceiling-test`.
- **v2.3.0:** Added Causal Baseline Contamination Guard to `fit_baseline()` (catching `other/2.csv` mid-fault baseline poisoning -> 34/34 SKAB fault files caught) and scalable fleet routing.
- **v2.2.0:** Added `guardian_angel_sensor_domains.py` (8 physical sensor divisions + `--monitor any-sensor`) and `guardian_angel_army.py` (25 divisions / 134 channels).
- **v2.1.0–v2.1.1:** Added `guardian_angel_domain_bus.py`, 10 new medical specialties (17 total), tightened first-window focal shift detection, and Watcher-Gated EMA (`watcher_even_z < 1.0 and rms_z < 1.5`).
- **v2.0.0:** Upgraded pure-NumPy dual-layer guts (Primary Signed $\mathbb{Z}_2 \times \mathbb{Z}_2$ + Polarity-Even Rolling-Memory Watcher), added optional public Horolog-312 bridge, and set clean backward-compatibility floor from v2.0.0 onward.
- **v1.3.0–v1.6.0:** Introduced standalone pure-NumPy `SignalIntegrityMonitor`, per-channel localization, Tier-2 Meta-Supervisor fusion, and 12-Angel Council pre-flight integrity consensus.

</details>

---

## Related Public Releases

- **Complete Instrument Family Directory:** https://github.com/hugstr33s-art
- **Horolog 312 — Standard Edition R3 (Optional Standalone Research Instrument):** https://github.com/hugstr33s-art/horolog-312
- **Chronostic Astrarium v2.3 (Final Release, 84 Clocks):** https://github.com/hugstr33s-art/chronostic-astrarium-v2
- **Chronostic Astrarium v4 — Helic Edition (Final Release, 4,032 Clocks):** https://github.com/hugstr33s-art/chronostic-astrarium-v4
- **Watchmaker v9.2 — God's Clock Edition (Final Release):** https://github.com/hugstr33s-art/watchmaker-v9-2
- **Open-Source Watchmaker v9.2 Core & Benchmarks:** https://github.com/hugstr33s-art/watchmaker-time-irreversibility

*Guardian-Angel is 100% standalone and does not require downloading Horolog or any other repository.*

**Authors / Credits:** Christopher Daniel Kelley, Soren, Lumen, and Kestrel.
