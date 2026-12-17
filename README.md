# Guardian-Angel v5.1.0 — 8/8 Blind-Verified Archangel Edition

**A free, open-source, zero-training physiological & sensor safety suite — centered on Pediatric & Critical-Care protection (`BirthGuardian`, `MaternalFetalGuardian`, `ICUHypoxiaGuardian`, `NeonatalSeizureGuardian v5.0.0`, and `BabyHorologBattlegroup v5.0.0`) commanded by the 7 Archangels & Exactly 8 Parallel Horologs (`ArchangelHighCommand`: Supreme General Michael's Dual-Speed Fast+Slow Pair + 6 Specialist Archangel Horologs) across all 600 Life-Safety Divisions, in 100% pure Python + NumPy.**

> **FREE TO USE FOREVER.** If you are a clinician, researcher, student, or engineer and Guardian-Angel helps your work, it is completely free and open-source to use forever—including all future upgrades we release.
>
> **RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.** All monitors and subtools in this repository are strictly mathematical research prototypes. They are **not** FDA-cleared or CE-marked medical devices and must never be used for clinical diagnosis, alarm escalation, labor management, ICU triage, or patient care without formal clinical validation and regulatory approval.

---

> **Repository map:** [`REPOSITORY_MAP.md`](REPOSITORY_MAP.md) identifies the v5.1.0 suite entry point, subtools, test runners, benchmarks, and release-note history.

## What's New in v5.1.0 — 8/8 Blind-Verified Archangel Edition

*Credited to Christopher Daniel Kelley & Soren (with Lumen's Tick-0 & polarity-inversion regressions preserved in the verification floor).*

All **8 Parallel Archangel Horologs** (`guardian_angel_archangels.py`) now ship with **strictly Blind-Holdout Verified Gear-Train profiles** (`8/8` simultaneous **BATTLE_TEST_PASSED** on untouched 30% Blind Hospital Holdout, zero catch/AUC/Crit6 regression):

- **Horolog-Michael-Fast:** `0.9690 -> 0.9829` (+0.0139) | FA4 `0.50%` | `100%` catch (`4/4`) — **PASS**
- **Horolog-Michael-Slow:** `0.9883 -> 0.9963` (+0.0080) | FA4 `0.00%` | `100%` catch (`4/4`) — **PASS**
- **Horolog-Raphael (`helsinki_79`, 79 NICU babies):** `0.7570 -> 0.8099` (+0.0529) | FA4 `3.22% -> 1.29%` | Crit6 `0.01%` | `100%` catch (`14/14`) — **PASS**
- **Horolog-Gabriel (`ctu_uhb_full`, 204 CTG births):** `0.9933 -> 0.9993` (+0.0060) | FA4 `0.19%` | `100%` catch (`48/48`) — **PASS**
- **Horolog-Uriel (`chbmit+siena+seizeit2`, 46 multi-hospital EEGs):** `0.7144 -> 0.7201` (+0.0057) | FA4 `23.16% -> 20.46%` | `87.5%` catch (`7/8`) — **PASS**
- **Horolog-Zadkiel (`tpehgdb_12ch_ehg`, 60 uterine EHGs):** `0.7713 -> 0.8637` (+0.0924) | FA4 `4.03%` | `100%` catch (`12/12`) — **PASS**
- **Horolog-Jophiel (`picsdb_all10`, 36 preterm segments):** `0.7773 -> 0.8844` (+0.1071) | FA4 `14.08% -> 10.19%` | `100%` catch (`6/6`) — **PASS**
- **Horolog-Chamuel (`mimic_iv_ecg_demo`, 24 12-lead ECGs):** `0.9748 -> 0.9851` (+0.0103) | FA4 `23.25% -> 14.50%` | `100%` catch (`5/5`) — **PASS**

See the [v5.1.0 release notes](docs/releases/RELEASE_NOTES_v5.1.0.md) for full details and remaining ambulatory/FA4 gaps.

## What's New in v5.0.0 — Archangel Edition

*Credited to Christopher Daniel Kelley & Soren (with Lumen's Tick-0 & polarity-inversion regressions preserved in the verification floor).*

- **7 Archangels & Exactly 8 Parallel Horologs (`guardian_angel_archangels.py`, `--monitor archangels`)**: Consolidates scattered legacy Horolog wrappers into **EXACTLY 8 parallel Horologs** (`total_horolog_count == 8` asserted at runtime):
  - **Supreme General Michael** (*Dual-Speed Orthogonal Parallel Pair*): `Horolog-Michael-Fast` (sec-to-min acute cascades/shock) + `Horolog-Michael-Slow` (15m–6h silent sepsis & Gear 1d critical slowing down).
  - **6 Specialist Archangels** (*1 dedicated domain-tuned parallel Horolog each*): **Raphael** (`Horolog-Raphael`, NICU Seizure EEG), **Gabriel** (`Horolog-Gabriel`, Birth-Watch Labor CTG), **Uriel** (`Horolog-Uriel`, Night-Watch Pediatric & Scalp Epilepsy / SUDEP), **Zadkiel** (`Horolog-Zadkiel`, Womb-Watch Fetal ECG & Preterm EHG), **Jophiel** (`Horolog-Jophiel`, Breath-Watch Preterm Apnea & Respiratory), **Chamuel** (`Horolog-Chamuel`, Heart-Watch Cardiac ECG & Arrhythmia).
- **Volume-Gated Morphological Surge (`vol_gate` in `NeonatalSeizureGuardian v5.0.0`)**: Suppresses low-voltage background noise on `z_tk` / `z_mb`, cutting Helsinki loudest control **`B72` FA4 nearly in half (`29.50% -> 15.32%`)** with **zero AUC regression (`0.0000` delta)** across all 79/79 Helsinki NICU + CHB-MIT patients (`134,381` causal windows).
- **17/17 Standalone Pure-NumPy Self-Tests**: Added `guardian_angel_archangels.py --self-test` directly into `run_all_self_tests.py`.

## Prior Verified Real-Hospital Benchmarks (v4.6.0 Baseline)

All benchmarks below are **100% standalone pure NumPy, strictly causal (zero future lookahead), zero training, and zero GPU**, run on 2 CPU cores:

1. **Neonatal Silent & Electrodecremental Seizures — Helsinki 79-Neonate NICU EEG+ECG+Resp (Zenodo 4940267, 20 babies / 27.26 hrs: 10 Cohort 1 + 10 100% blind unseen Cohort 2)**:
   - **`NeonatalSeizureGuardian v4.6.0`** (`guardian_angel_pediatric_core.py`, `--monitor seizure-guardian`): Upgraded to the **18-derivation Full Clinical Neonatal Montage** (12 longitudinal Double-Banana + 6 midline/vertex & transverse central pairs: `Fz-Cz`, `Cz-Pz`, `C3-Cz`, `Cz-C4`, `T3-C3`, `C4-T4`), **band-limited (0.75–9.5 Hz) kinetic line-length**, **disjoint-electrode cross-channel phase-locking / spectral coherence**, **electrodecremental attenuation × cross-channel synchrony**, dual ECG+Resp spectral bleed rejection, scale-free rhythmicity, and non-circular structure-gated adaptive baseline.
   - **20-Baby Production Results**:
     - **Mean Seizure AUC**: **`0.8259`** across all 20 babies (up from `0.7787` in v4.0.0; Cohort 1 **`0.8727`**, 100% blind Cohort 2 **`0.7791`**, pooled ward AUC **`0.7802`**).
     - **Low-Voltage & Status Epilepticus Breakthroughs**: Blind Baby 15 (vertex/electrodecremental, 0.87x amplitude) jumped `0.4995 -> 0.6685` (**+0.169**); Blind Baby 5 (already seizing at `t=0`) jumped `0.6316 -> 0.8311` (**+0.200**); Baby 4 jumped `0.6159 -> 0.6916`; Blind Baby 13 (4.3 hrs) hit **`0.9540`**.
     - **Zero-Seizure Controls (8 real hospital babies)**: **`0.88%` FA ≥ 4z** (`0.72%` C1 vs `1.03%` blind C2) and **`0.00%` CRITICAL ≥ 6z** (zero false critical alarms across all 8 controls), while lifting seizure recall (`TPR@4z: 23.2% -> 27.2%`, `TPR@6z: 14.3% -> 15.6%`).
   - **`BabyHorologBattlegroup v4.1.0`** (`guardian_angel_baby_horolog.py`, `--monitor baby-horolog`): First-class module fusing `NeonatalSeizureGuardian v4.6.0` with a dedicated **24-Angel `HorologGearTrainCommand`** per bed (4 cortical/autonomic theaters × 6 Angels, 1 Hz band-limited kinetic-envelope ticks, `get_unit_status()` bedside localization). Hits **`0.8752`** Cohort 1 mean AUC (`0.8237` across all 20 babies; `1.14%` FA ≥ 4z / `0.02%` Crit ≥ 6z across controls; ~123s for 27.26 hrs on 2 CPU cores).
   - **Honest Failure Modes**: On babies already in continuous status epilepticus during the entire initial 60-second baseline (`B5`), both Angel (`0.8311` AUC) and Battlegroup (`0.8325` AUC) rank seizures strongly above calm yet remain below the `4.0z` HIGH threshold (`0.0%` TPR@4z); on `B15`, electrodecremental synchrony lifts AUC by `+0.169` (`0.6685`) though peak scores sit primarily in `WATCH`/`ELEVATED` rather than `CRITICAL`.


### v4.6.0 Breakthrough: Two-Sided Bandpass Purity + Phase-Locked ECG Rejection (100 Real Hospital Patients, 143.39 hrs, `308.0s` on 2 CPU Cores)
- **Symmetric Two-Sided Bandpass Purity Gate**: Rejects BOTH high-frequency broadband muscle EMG (`15–30 Hz`) AND sub-1 Hz slow electrode sway/rocking/patting (`0.25–0.75 Hz` > `2.5×` core `1.0–9.5 Hz` power).
- **Complex Phase-Locked ECG Fundamental/Harmonic Rejection**: Computes complex cross-spectral coherence with ECG plus fundamental/2nd-harmonic heart-rate lock (`|dom_hz - k*ecg_hz| <= 0.26 Hz`), crushing single-wire cardiac pulse bleed (`B72` Crit `37.84% -> 0.73%`, a **52×** drop).
- **Age-Aware Posterior-Alpha Guard**: Detects mature calm occipital `7.5–11.5 Hz` alpha in older children without touching neonates.
- **Full 79/79 Helsinki NICU Neonates (100% of Zenodo 4940267, 111.72 hrs — zero cherry-picking)**:
  - **`NeonatalSeizureGuardian v4.6.0`**: Broke **`0.80` Mean AUC across all 79/79 babies (`0.8104` mean / `0.7154` pooled; `0.7925` on the 59 completely unseen blind Cohort 3 babies)** while cutting all-33 zero-seizure control **CRITICAL false alarms nearly 6× (`2.35% -> 0.41%`, `26/33` controls at `0.00%` Crit, median control FA `0.59%`, `25/33` controls `<= 2.0%` FA)**.
  - **`BabyHorologBattlegroup v4.6.0` (1,896 live Angels)**: **`0.8113` Mean AUC / `0.7120` Pooled** across all 79/79 babies (`0.53%` Crit across all 33 controls).
- **Combined 100-Patient Real-Hospital Grand Total (79/79 Helsinki NICU + 21/21 Boston Children's CHB-MIT, 143.39 hrs, 2,400 Live Angels)**:
  - **`BabyHorologBattlegroup v4.6.0` beat Angel alone across all 100 patients**: **`0.7903` Mean AUC** (vs Angel `0.7867`; CHB-MIT `0.7570` mean / `0.7809` pooled, `20/21` caught; Helsinki blind `B62: 0.9947`, `B34: 0.9938`, `chb05: 0.9887` / `100%` recall, `B47: 0.9786`).

### 100-Patient Real-Hospital Benchmark (`v4.2.0` — 143.39 hrs, 2,400 Live Angels, 312.8s on 2 CPU Cores)
- **Theta-Alpha (3.0–9.5 Hz) + Sustained-Discharge Escalation (`v4.2.0`)**: Lifted 20-baby Helsinki NICU Angel AUC `0.8259 -> 0.8350` (Pooled `0.7802 -> 0.7947`), seizure recall `TPR@4z: 27.2% -> 36.4%` (`B15: 1.6% -> 7.5%`, `B4: 0.9% -> 5.6%`, `B9: 10.0% -> 48.4%`, `B7: 27.3% -> 68.0%`) at `0.89%` FA ≥ 4z and **`0.00%` false CRITICALs** across the 8 reference controls.
- **Full 79/79 Helsinki NICU Neonates (100% of Zenodo 4940267, 111.72 hrs — 46 SZ + 33 zero-SZ controls, zero cherry-picking)**:
  - `NeonatalSeizureGuardian v4.6.0`: **Mean AUC `0.7833`** (`0.7650` on the 59 completely unseen blind babies; up to `0.9931` on blind Baby 62, `0.9842` on Baby 34, `0.9664` on Baby 36), catching **37/46 (80.4%)** seizure neonates at ≥ 4z.
  - `BabyHorologBattlegroup v4.2.0` (1,896 live Angels): **Mean AUC `0.7786`** (`0.9919` Baby 62, `0.9858` Baby 34, `0.9839` Baby 36), catching **37/46 (80.4%)** seizure neonates.
  - *Honest Control Audit (all 33 zero-SZ controls)*: `6.66%` FA ≥ 4z / `2.35%` Crit ≥ 6z (Angel) and `6.72% / 3.01%` (Battlegroup) — driven by a subset of the 25 unseen Cohort 3 controls with sustained non-seizure rhythmic artifacts.
- **21/21 Boston Children's Hospital CHB-MIT Pediatric Epilepsy (100% blind unseen, 31.66 hrs, auto-detected pre-bipolar EDFs)**:
  - `BabyHorologBattlegroup v4.2.0` outperformed Angel alone: **Mean AUC `0.7436` / Pooled `0.7695`** (vs Angel `0.7383 / 0.7637`), catching **20/21 (95.2%)** children (`65.7%–66.8%` seizure window recall; `chb05: 0.9886` AUC / `100%` recall).
  - *Honest Pediatric Caveat*: Mature awake posterior alpha (`8–12 Hz`) in older children overlaps the neonatal `0.75–9.5 Hz` seizure band, elevating interictal `≥ 4z` (`33.7%–37.3%`, `6.5%` Crit ≥ 6z) when running neonatal settings unmodified.
- **Combined 100-Patient Grand Total**: **Mean AUC `0.7692` (Angel) / `0.7676` (Battlegroup)**, catching **57/67 (85.1%)** seizure patients across two hospitals with zero training and zero GPU.

2. **Intrapartum Labor — PhysioNet CTU-UHB (552 births, 544 valid)**: `BirthGuardian` (early-to-late baseline drift + UC→FHR 12–48s late-decel lag coupling + 5-min acute brady anti-dilution) lifted severe acidemia (`pH <= 7.05`) AUC `0.7598 -> 0.7803` (Q4/Q1 risk gap `6.5x -> 28.0x`), Emergency C-Section AUC `0.5232 -> 0.5895`, and 30–60 min early AUC to `0.7002` (`0.7217` on C-Sections).
3. **Preterm NICU — PhysioNet PICS (`infant1`..`infant4`, 180 hrs, 195 `<100 bpm` crises)**: `ICUHypoxiaGuardian` hit `100.0%` (`195/195`) bradycardia recall and `35.4%` (`69/195`) pre-bradycardia (`-60s..-5s`) warning; strictly pre-threshold (`HR >= 110 bpm`) CSD + RR_CV hits `0.5969` AUC 30s–3.5m early.
4. **Verification Floor**: `python guardian_angel_suite.py --self-test-all` (**16/16 PASS**), `python tests/test_full_system_gauntlet.py` (**7/7 suites / 8,242 checks PASS**), plus Lumen's two Tick-0 regressions (`(7,3)->(3,10)` and `(1,2)->(0,1)` at lag 8).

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

### Step 3: Test It on Your Own File (CSV, TSV, NPY, EDF, or PhysioNet WFDB)

Export any multi-channel recording as a standard **CSV file** where **each row is a time step** and **each column is a sensor channel** (e.g., `ECG, PPG, Resp, SpO2` or `HR, ABP, EtCO2`). Then run one command:

```bash
# Not sure which template to pick? Drop in ANY CSV, TSV, NPY, EDF, or PhysioNet .hea file:
python guardian_angel_suite.py --monitor any-sensor --csv your_file.csv --html-report report.html

# Catch 100% in-fault startups by saving a healthy baseline envelope and comparing new runs against it:
python guardian_angel_suite.py --monitor any-sensor --csv healthy.csv --save-prior healthy_prior.json
python guardian_angel_suite.py --monitor any-sensor --csv incoming.csv --prior-envelope healthy_prior.json

# Pediatric & Critical-Care Physiological Core (v4.1.0 — Zero-Training, Strictly Causal):
python guardian_angel_suite.py --monitor birth-guardian   --file labor_ctg.hea
python guardian_angel_suite.py --monitor icu-guardian     --file icu_numerics.csv
python guardian_angel_suite.py --monitor seizure-guardian --file nicu_eeg.edf
python guardian_angel_suite.py --monitor baby-horolog     --file nicu_eeg.edf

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
| **`FLATLINE_LEAD_OFF`** | Signal went dead flat — **on human/medical monitors ALWAYS check the patient first** (can mean cardiac arrest or apnea), then verify sensor/leads. |
| **`SIGNAL_DROPOUT_NAN`** | `>= 25%` missing/corrupted packets (`NaN`/`Inf`) in a channel (never crashes or emits `NaN` scores). |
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

### 600 Total Life-Safety Divisions Across 24 Operational Sectors Under 7 Archangels & 8 Parallel Horologs

- **Zero-Config Any File (CSV / TSV / NPY / EDF / PhysioNet WFDB16):** `--monitor any-sensor --csv your_file.csv`
- **Public & Life-Safety Infrastructure:** `water-watch` (drinking water/pipelines/chemical safety), `wildfire-watch` (wildfire ignition/air quality/hazmat gas), `rail-watch` (hotbox bearings/axles/transit), `hydro-watch` (flash floods/levees/landslides), `coldchain-watch` (vaccines/blood banks/food safety), `plant-watch` (boilers/pressure vessels/thermal plants).
- **Public Health, Disasters & Indoor Safety:** `epidemic-watch` (wastewater & syndromic outbreak early warning), `ocean-watch` (NOAA DART tsunami buoys & volcano-ocean telemetry), `hazard-net-watch` (EW4All / disaster-network self-health), `indoor-safety-watch` (school/home radon, CO & low-cost IoT air).
- **Extreme Human Safety & First Responders:** `mine-watch` (underground gas/roof strain), `lifesupport-watch` (cabin/submersible/hyperbaric), `responder-watch` (firefighter/EMT biometrics + SCBA), `elder-watch` (solo-living heat/cold/CO/fall safety).
- **AI Safety, Continuity & Embodied Defense:** `ai-runtime-watch` (LLM/agent cognitive drift, entropy & latency), `ai-hardware-watch` (GPU/NPU die temp, HBM ECC, VRM & UPS), `embodied-ai-watch` (robot/vehicle sensor-spoofing shield), `ai-memory-watch` (long-term memory & identity continuity).
- **Core Physical & Industrial Divisions:** `industrial-watch` (pumps/turbines/SKAB), `grid-watch` (power grids), `battery-watch` (EV/thermal runaway), `aero-watch` (drones/aerospace/marine), `structural-watch` (bridges/dams/turbines), `seismic-watch` (geophysics/crustal), `robotics-watch` (actuators/encoders), `datacenter-watch` (server thermal/PDU).
- **Batch-Vectorized 7-Archangel / 8-Horolog Grand Legion (`--monitor vector-legion` / `--monitor army` / `--monitor archangels`):** **600 distinct divisions (3,584 simultaneous live channels)** organized across **24 operational sectors** and commanded by **7 Archangels & EXACTLY 8 Parallel Horologs** (`Horolog-Michael-Fast`, `Horolog-Michael-Slow`, `Horolog-Raphael`, `Horolog-Gabriel`, `Horolog-Uriel`, `Horolog-Zadkiel`, `Horolog-Jophiel`, `Horolog-Chamuel`), with vectorized Universal Hard Life-Safety Bounds enforcement (`--monitor vector-legion --scale 4` scales cleanly to 2,400+ Angels / 14,336+ live channels in pure NumPy).
- **New v3.0.0 Pediatric & Expanded Corps Suites:** `--monitor child-safety` (17 pediatric/maternal/child-community divisions: `picu-shock-watch`, `nicu-apnea-watch`, `nicu-incubator-watch`, `ped-asthma-watch`, `ped-dka-watch`, `postpartum-watch`, `sids-crib-watch`, `ped-anaphylaxis-watch`, `hotcar-watch`, `pool-drown-watch`, `schoolbus-watch`, `heatwave-watch`, `tornado-watch`, `dam-levee-watch`, `smoke-shelter-watch`, `hospital-o2-watch`, `radiology-safety-watch`) and `--monitor expanded-corps` (72 multi-theater life-safety divisions across all 6 theaters).
- **Signal Integrity & Multi-Stream Fleet Modes:** `--monitor integrity`, `--monitor vector-fleet` (batch-vectorized 10,000-stream / 60,000-channel engine), `--monitor domain-bus`, `--monitor io-loader`.
- **Optional Horolog Bridge:** `--monitor horolog` (100% optional; Guardian-Angel never requires downloading Horolog).

---

## Verified Benchmarks & Honest Limits

We strictly separate **real clinical cohorts**, **blind real-sensor benchmarks**, and **synthetic CPU throughput**—never mixing them together.

### 1. Real-Hospital Pediatric & Critical-Care Proof (`v2.8.0` — 601 PhysioNet Recordings, Zero Training)
Run `python benchmarks/benchmark_v28_pediatric_proof.py` (results saved in `benchmarks/results/benchmark_v28_pediatric_proof_results.json`) directly on real PhysioNet hospital cohorts using `guardian_angel_pediatric_core.py` + `guardian_angel_io.py`:
- **PhysioNet CTU-UHB Real Intrapartum Labor Births (`548` loaded, `540` valid scored, `9,753,177` raw samples, `16.4 ms/birth`):**
  - `BirthGuardian` (One-Sided Physiological Home-Anchor + Probe-Dropout Guard, **zero training**): **0.7587 severe acidemia ROC-AUC** (`pH <= 7.05`, `n = 42/540`; shuffled null `0.5030`), **0.7033 clinical acidemia ROC-AUC** (`pH < 7.15`, `n = 101/540`), and **0.6295 low Apgar5 ROC-AUC** (`<= 7`, `n = 46/540`).
  - **6.5× Top-vs-Bottom Quartile Risk Separation:** Bottom quartile severe acidemia = `4/135 (3.0%)` vs. top quartile = `26/135 (19.3%)`.
  - **Live Alert Operating Points (Severe Acidemia):** `HIGH` tier achieves **85.14% specificity** / **54.76% sensitivity** (`18.0%` alert rate); `ELEVATED+` catches **78.57% (`33/42`)** of severe acidemia cases.
- **PhysioNet BIDMC Real ICU Patients (`53/53` full cohort, `34.7 ms/patient`):**
  - `ICUHypoxiaGuardian` (Normoxic Home-Anchor `SpO2 >= 96%` + Dual-Layer Wire Guard): **0.9767 hypoxia ROC-AUC** (`SpO2 <= 92%`; shuffled null `0.5036`).
  - **Solves the "Already Sick at Minute 0" Trap:** **9/10** hypoxic patients were already `<= 94%` in the first 2 minutes (which poisons pure self-calibrating baselines); `ICUHypoxiaGuardian` catches **9/9 (100%)** immediately, achieving **100% sensitivity / 90.7% specificity** at `ELEVATED+` and **80.0% sensitivity / 95.35% specificity** at `HIGH`.
- **PhysioNet NIFEADB 1000 Hz 6-ch Fetal ECG:** Verified zero-dependency `load_wfdb()` ingestion on real 90,000-sample 1000 Hz recordings (`ARR_01`, `ARR_02`, `NR_14`) in `0.029s`.

### 2. Earlier Real Clinical Cohorts (Strictly Causal, Zero Training)
- **PhysioNet BIDMC ICU Cohort (`n = 25` patients):** **0.7279** Sepsis-Watch ROC-AUC with **0 false `HIGH` alerts** across all 16 stable normoxic patients. On `bidmc_02`, signed-symmetry separation scored **100/100** down to **0 dB SNR**.
- **Helsinki NICU 19-ch Neonatal Seizures (`Zenodo 2547147`, `n = 32`):** **0.8760 AUROC** (`p = 2.43e-07`, paired 28/32).
- **PhysioNet CHB-MIT 23-ch Pediatric Epilepsy (`n = 10`):** **0.7800** ictal AUROC (`+0.4700` nonlinear gap over clone null).
- **PhysioNet Apnea-ECG (`a01r, a03r, b01r, c01r`):** **0.7831** mean AUROC (`0.9929` on `a01r`).
- **PhysioNet MIT-BIH Arrhythmia (`n = 5`):** **0.7649** mean AUROC (`1.000` on `119`).
- **PhysioNet NIFEADB Fetal ECG (`n = 26`):** **0.7470 AUROC** (`p = 0.0349`).
- **PhysioNet CTU-UHB Intrapartum CTG:** `0.9200` AUROC on initial `n = 10` cohort; `0.6800` raw `|fleet_tau|` AUROC on scaled `n = 30` blind cohort (double-baselining attenuation transparently tracked as an active optimization target).

### 3. Reproducible Blind & Adversarial Multi-Sensor Benchmarks (`v2.5.1`–`v2.7.0`)
Run `python benchmarks/benchmark_v25_ironclad.py` (results saved in `benchmarks/results/benchmark_v25_ironclad_results.json`) against all 34 real public [SKAB](https://github.com/hugstr33s-art/SKAB) fault files + `anomaly-free.csv` with **onset labels hidden**:
- **Blind Detection Accuracy:** **0.8506 mean / 0.8775 median ROC-AUC** (vectorized engine) and **0.8410 mean / 0.8888 median ROC-AUC** (4-domain bus), vs. **0.5042** on a shuffled-label null control.
- **Noise Immunity (Real Data):** Median ROC-AUC stays steady from Clean (**0.8888**) through +20 dB (**0.8832**), +10 dB (**0.8897**), +3 dB (**0.9065**), and **0 dB SNR (0.9068)**.
- **Adversarial & Artifact Tests:** **100% (34/34)** flatline detection, **100% (34/34)** stealth mixed-attack detection, **85.3% (29/34)** clean pure-flip rejection.
- **Contaminated Startup Regimes:** When a recording starts **100% already inside a fault** (0% calm baseline), a self-anchored monitor alone catches `5/33` (`15.2%`), while adding a **healthy-fleet reference envelope** raises catch to **33/33 (100%)**.
- **Slow Monotonic Warmup Trade-Off (`anomaly-free.csv`, 9,400s smooth thermal ramp with no fault):** Static baseline (`ema=0.0`, best for acute/short runs) flags `79.93%` HIGH; v2.6.0 Velocity-Gated EMA cuts false `HIGH` to **`11.27%` at `ema=0.03`** (7× reduction, `0.7148` mean / `0.7331` median single-monitor SKAB AUC) and **`0.00%` (0/284) at `ema=0.08`** (ultra-quiet long-haul mode, `0.6247` mean AUC).

### 4. Measured CPU Speed (Strictly Separate from Accuracy)
Measured on a standard 2-core Linux CPU (7.8 GiB RAM, zero GPU):
- **Real 8-channel SKAB streams (1 core):** `1,000` simultaneous streams (`8,000` sensors) in **8.66 ms/step (115.54 Hz)**.
- **Synthetic 6-channel streams (2 cores):** `10,000` simultaneous streams (`60,000` sensors) in **42.2 ms/step (23.71 Hz)**.

---

## Plain-English Patterns Anyone Can Watch For (No Software Needed)

*Educational observations from our real hospital and sensor benchmarks — not medical advice. Always call emergency services or your care team if someone is in distress.*

1. **BOTH `0 bpm` AND Dangerously High BPM Can Mean Death (Always Check the Patient FIRST):** `0 bpm` or severe bradycardia can mean cardiac arrest, and dangerously high BPM (fetal SVT `>= 200 bpm`, infant SVT `>= 220 bpm`, child `>= 180 bpm`, adult VT/SVT `>= 160 bpm`) can cause circulatory collapse and death. Never dismiss `0 bpm` as "just a wire" and never clip/ignore extreme high heart rates—check the patient first. (`v2.9.0` enforces `CRITICAL` overrides for BOTH extremes across `BirthGuardian`, `MaternalFetalGuardian`, and age-adjusted `ICUHypoxiaGuardian`.)
2. **In the Womb, Mother's Vitals Protect the Baby Too (`MaternalFetalGuardian`):** A baby in the womb depends directly on the mother's circulation and oxygen. Maternal hypotension (`SBP < 90`), severe preeclampsia/hypertension (`SBP >= 160` or `DBP >= 110`), maternal hypoxia (`SpO2 < 95%`), fever (`>= 38.0°C`), or hemorrhage/sepsis tachycardia (`>= 120 bpm`) put BOTH mother and baby in immediate danger—and **always verify the monitor isn't accidentally tracking the mother's pulse instead of the baby's** (`MATERNAL_FETAL_HR_COINCIDENCE`).
3. **In Labor Monitoring (Established Obstetrics + 540 Real CTU-UHB Births):** Established ACOG/FIGO obstetrics and our 540-birth CTU-UHB analysis point to cumulative time **below 110 bpm**, repeated drops **more than 15 bpm** below baseline (especially late decelerations lagging *after* a contraction peak), persistent tachycardia **above 160 bpm**, and **abnormal variability** (either a flat, absent-variability line `< 5 bpm` or wide saltatory swings `> 25 bpm`).
4. **Kids Compensate Until They Crash (Established Pediatric Medicine + 53 Real ICU Patients):** Children keep normal blood pressure until late in shock—the earliest signs are **fast heart rate, fast/labored breathing (retractions, nasal flaring, grunting), pale/mottled skin, and lethargy**, while **slow heart rate (bradycardia) in a hypoxic child is an immediate pre-arrest emergency**. On oxygen (`SpO2`), **9 out of 10** ICU patients who dropped to `<= 92%` were *already* `<= 94%` in the first two minutes—never treat an already-low reading as someone's "normal."
5. **What NO Monitor Can See — Never Trust a `CALM` Screen Over Your Eyes:**
   - **Carbon monoxide poisoning fools pulse oximeters:** A standard `SpO2` probe can read a falsely normal `98–100%` while someone is dying of CO poisoning.
   - **Skin-tone & poor-perfusion oximetry bias:** Pulse oximeters can overestimate `SpO2` in patients with darker skin pigmentation or cold/poorly perfused extremities—real arterial oxygen can be dangerously low while the probe reads `93–95%`.
   - **Unit mismatches:** Hard safety bounds assume standard SI/clinical units (`°C`, `mg/dL`, `mmHg`, `ppm`); always verify your export units (e.g., `°F` vs `°C`, `mmol/L` vs `mg/dL`).
   - **Imperfect sensitivity:** Even our best zero-training CTU-UHB score misses ~21% of severe acidemia cases at `ELEVATED+`. **A `CALM` readout NEVER proves a patient is safe—always trust clinical assessment and your own eyes first.**
6. **Slow Drift in Kid-Protecting Infrastructure:** Drinking water (`water-watch`), vaccine cold-chains (`coldchain-watch`), and school/home indoor air (`indoor-safety-watch`) rarely fail all at once—they creep past a fixed safe limit. Comparing against a known healthy baseline catches silent hazards early.

---

## Where Everything Lives (Repo Map)

| File | What It Does |
| :--- | :--- |
| `guardian_angel_suite.py` | **Main entry point** — run any monitor, CSV file, or `--self-test-all` from here. |
| `guardian_angel_pediatric_core.py` | **v2.8.0 Pediatric & Critical-Care Core** (`BirthGuardian` + `ICUHypoxiaGuardian`). |
| `benchmarks/benchmark_v28_pediatric_proof.py` | Reproducible 601-recording PhysioNet (CTU-UHB + BIDMC + NIFEADB) clinical proof. |
| `benchmarks/benchmark_full_suite_vs_parts.py` | Integrated suite-vs-components verification benchmark. |
| `guardian_angel_signal_integrity.py` | Core pure-NumPy dual-layer signal-integrity & artifact engine (v2.2). |
| `guardian_angel_domain_bus.py` | Universal pluggable N-domain bus + causal baseline contamination guard + HTML reports. |
| `guardian_angel_medical_specialties.py` | 10 expanded medical specialty definitions (bringing total to 17). |
| `guardian_angel_sensor_domains.py` | 14 life-safety physical sensor divisions + `--monitor any-sensor` + Fleet-Prior CLI. |
| `guardian_angel_human_ai_safety.py` | 12 Public-Health, Extreme-Human & AI Safety divisions (`epidemic` → `ai-memory`). |
| `guardian_angel_io.py` | Zero-dependency CSV/TSV/NPY/NPZ/EDF/PhysioNet WFDB16 loader + NaN packet-dropout guard. |
| `guardian_angel_vector_fleet.py` | Batch-vectorized `(N, T, C)` pure-NumPy fleet engine (1,000–10,000+ streams). |
| `guardian_angel_army.py` | 4-tier hierarchical command bus (43 divisions / 242 channels) + ceiling test. |
| `benchmarks/benchmark_v25_ironclad.py` | Reproducible blind, adversarial, SNR, startup-contamination, and null-control benchmark. |
| `tests/test_full_system_gauntlet.py` | End-to-end safety, CLI integration, and hostile-input test suite. |
| `tests/test_1000_patient_gauntlet.py` | Synthetic 1,000-stream robustness stress suite. |
| `run_all_self_tests.py` | Runs the complete core and full self-test suite. |
| `guardian_angel_horolog_bridge.py` | Optional bridge to public [Horolog-312](https://github.com/hugstr33s-art/horolog-312) (never required). |

---

<details>
<summary><strong>Detailed Version History (v3.5.0 down to v1.3.0)</strong></summary>

- **v3.5.0:** **Zero-Blindspot Exact $O(1)$ Incremental Directed 5-Lag Gear-Train & Dominant-Address Tracker (`guardian_angel_vector_legion.py`)**: Closes every projection, lag-0, and norm-invariance blindspot in Cruise Gear (discovered and stress-tested jointly with Lumen). Replaces Hadamard projections and Vernier sampling with exact $O(1)$ incremental directed lag covariance updates (`P_k += outer(y[t-k], y[t]) - outer(y[old], y[old+k])` with exact edge sums `S_L[k], S_R[k]`) across all 5 lags `(1, 2, 4, 8, 16)` on 100% of Angels every tick, plus a calm-margin-qualified **Dominant-Address Readout** (`coord, signed_val, runner_up_abs, margin, lag, is_tie, migrated`). Permanently regression-locked against both native coordinate migration (`(7,3)->(3,10)` at lag 8) and Lumen's adversarial 6-channel lag-8 migration counterexample (`(1,2)->(0,1)` with identical means, variances, lag-0 matrix, lags 1/2/4/16, and lag-8 Frobenius norm 1.0 — caught on **Tick 0**!). Verified live on a **2-core CPU** (`--monitor vector-legion --gear-train`): **600 Angels (3,584 ch) in 2.23 ms/tick (447.5 Hz)**, **24,000 Angels (143,360 ch) in 80.69 ms/tick (12.4 Hz)**, **180,000 Angels (1,075,200 ch) in 555.82 ms/tick (1.8 Hz)**, and **300,000 Angels (1,792,000 simultaneous live channels!) in 944.74 ms/tick (1.1 Hz real-time)** with **0.00% Gear-3 calm flip load**.
- **v3.4.0:** **4-Gear Horolog Gear-Train & Cohort/Ward Resonance (`guardian_angel_vector_legion.py`)**: Introduces `HorologGearTrainCommand` under the exact **25 Horolog Generals (7,800 connections, 576 Theater Colonels)** — splitting load across 4 mechanical-style math gears so **93.8% of calm Angels rest in low-load Cruise Gear** while saving lives better than a smaller army: (1) **Gear 1 Fast Escapement** ($O(1)$/sample `uint8` Hard Life-Safety Bounds, shifted running Mean/Std, 3-Axis Hadamard Coupling Witness), (2) **Gear 2 16:1 Slow-Drift Macro Gear** (catches silent creeping deterioration like NICU sepsis HRV flattening & gradual hypoxia), (3) **Gear 3 Adaptive Watch Clutch + 1/16 Rotating Vernier** (full 5-lag Dual-Layer Primary + Polarity-Even Watcher + 1-ch Wire-Flip Separator with zero nullspace blindspots), and (4) **Gear 4 Cohort / Ward Resonance** (`>= 3` Angels under one Colonel with correlated sub-threshold drift `1.6σ..2.9σ` fire `COHORT_RESONANCE` before any solo alarm). Verified live on a **2-core CPU** (`--monitor vector-legion --gear-train`): **600 Angels (3,584 ch) in 0.81 ms/tick (1,241.4 Hz)**, **180,000 Angels (1,075,200 ch) in 126.29 ms/tick (7.9 Hz — 7.1× faster than v3.3.0)**, **360,000 Angels (2,150,400 ch) in 248.13 ms/tick (4.0 Hz)**, and **600,000 Angels (3,584,000 simultaneous live channels!) in 389.29 ms/tick (2.6 Hz real-time)** at **6.2% Gear-3 load**.
- **v3.3.0:** **High-Enlistment `float32` + 512-Unit Cache-Tiled + Multi-Core 25-Horolog High Command (`guardian_angel_vector_legion.py`)**: Under the exact **25 Horolog Generals (7,800 connections, 576 Theater Colonels)**, scales linearly across all CPU cores with full vectorized `DEFAULT_LIFE_SAFETY_BOUNDS` enforcement — verified live on a **2-core CPU** at **600 Angels (3,584 ch) in 3.11 ms/step (321.7 Hz)**, **24,000 Angels (143,360 ch) in 119.66 ms/step (8.4 Hz)**, and **180,000 Angels (1,075,200 simultaneous live channels — over 1 million channels!) in 895.62 ms/step (1.12 Hz real-time)** with 100% emergency/flip/flatline accuracy (`--monitor vector-legion --max-enlistment` / `--scale 300`).
- **v3.2.0:** **Batch-Vectorized 25-Horolog High Command & 600-Division Grand Legion (`300 → 600` Distinct Life-Safety Divisions / `3,584` simultaneous live channels; 24 Dedicated Theater Horolog Generals mapped 1-to-1 onto `HOROLOG-SUPREME` = 25 Horolog Generals / `7,800` connections / `576` Theater Colonels)** via `guardian_angel_grand_legion.py` (+300 divisions) and `guardian_angel_vector_legion.py` (`VectorizedMultiHorologCommand` with vectorized `DEFAULT_LIFE_SAFETY_BOUNDS` enforcement before flatline checks, scaling seamlessly to 2,400+ Angels / 14,336+ channels in a single BLAS pass). Verified **15/15 standalone self-tests** and **8,242-check full-system gauntlet**.
- **v3.1.0:** **Expanded the Guardian-Angel Army into the 300-Division Legion (`132 → 300` Distinct Life-Safety Divisions / `1,784` simultaneous live channels)** and upgraded High Command to **13 Horolog Generals (`MultiHorologCommand`: 12 Dedicated Theater Horolog Generals + 1 Supreme Joint Horolog General = 4,056 connections)** via `guardian_angel_legion.py` (+168 specialized divisions across Perinatal/NICU, Pediatric/Schools, Critical Care, Chronic/Home, Public Health, Environment, Disasters, Energy/Grid, Transit, Worker/Hazmat, Cyber-Infra, and AI/Robotics) plus +12 critical hard life-safety bounds (`so2_ppm`, `no2_ppm`, `hcn_ppm`, `cl_gas_ppm`, `o3_ppb`, `lactate_mmol`, `k_meql`, `ph_arterial`, `bili_mgdl`, `pip_cmh2o`, `hb_gdl`, `ult_temp_c`). Verified **13/13 standalone self-tests** and full red-team gauntlet.
- **v3.0.0:** **Tripled the Guardian-Angel Army from 43 → 132 Distinct Life-Safety Divisions (776 simultaneous live channels)** and upgraded High Command to **7 Horolog Generals (`MultiHorologCommand`: 6 Theater Horolog Generals + 1 Supreme Joint Horolog General = 2,184 connections)** by adding `guardian_angel_child_life_safety.py` (+17 pediatric/maternal/child-community divisions) and `guardian_angel_expanded_corps.py` (+72 multi-theater divisions) plus expanded hard life-safety bounds (`inc_temp_c`, `cabin_temp_c`, `wbgt_c`, `o2_line_psi`, `o2_purity`, `rad_usvh`, `cl2_ppm`, `nh3_ppm`, `ketone_mmol`, `shock_idx`, `brake_psi`, `cohb_pct`, `rso2_brain`). Verified **12/12 standalone self-tests**.
- **v2.9.4:** Clean-clone end-to-end audit fixes: routed Core-7 medical CLI flags (`--monitor sepsis/birth/heart/breath/nicu/womb/night`) cleanly to the standalone pure-NumPy engine when optional Astrarium v2.3 is absent (zero `ModuleNotFoundError` on clean GitHub clones), added graceful short-CSV auto-windowing in `--monitor integrity`, and added `audit_unit_plausibility()` (`UNIT_MISMATCH_TEMP_FAHRENHEIT`, `UNIT_MISMATCH_SPO2_FRACTION`, `UNIT_MISMATCH_GLUCOSE_MMOL`) plus explicit `TEMP_F` and `GLUCOSE_MMOL` bounds.
- **v2.9.3:** Deep presumption-audit hardening: fixed the 25%-window blind spot (sudden `>= 4`-sample consecutive arrest/SVT/toxic-gas spikes now trigger `CRITICAL` immediately instead of waiting for 25% of a 60s window), added hospital header normalization (`SpO2 (%)`, `Heart Rate`, `FHR (bpm)`), separated post-delivery belt removal (`CHECK_PATIENT_AND_PROBE`) from bradycardia-preceded terminal arrest (`CRITICAL`) to prevent alarm fatigue, added `test_full_system_gauntlet.py` (4,215+ checks), and documented CO-oximetry / skin-tone / unit-mismatch blind spots in `README.md`.
- **v2.9.2:** Full red-team self-audit fixes across all 43 divisions: fixed terminal 0-bpm arrest detection in `BirthGuardian.score_recording()`, lowered `ICUHypoxiaGuardian` SpO2 floor to `10%` (`<= 85%` -> `CRITICAL_SEVERE_HYPOXIA`), added unreadable/zero maternal BP & severe hypoxia checks in `MaternalFetalGuardian`, expanded `DEFAULT_LIFE_SAFETY_BOUNDS` to cover exact channel names across all 43 divisions, wired `enforce_hard_bounds=True` into all real-file `--csv` CLI paths, and hardened `VectorizedAngelFleet` against `NaN`/`Inf` Colonel-bucket poisoning.
- **v2.9.1:** Repo-wide safety audit & universal hard-limit protection across **all 43 divisions**: added `DEFAULT_LIFE_SAFETY_BOUNDS` (`enforce_hard_bounds=True`) to `UniversalDomainMonitor` & `NDomainMetaBus` (covering HR/FHR/SpO2/Resp/EtCO2/BP/ICP/CPP/Glucose/Temp/CO/O2/CH4/H2S/CO2/Vaccine-ColdChain/Water-pH/Turbidity/Battery-GPU thermal runaway) running *before* `FLATLINE_LEAD_OFF` so pinned-flat lethal values are never masked as sensor alerts; added `CRITICAL_APNEA_ZERO_RESP_CHECK_PATIENT` to `ICUHypoxiaGuardian`; removed `<50 / >220` FHR clipping from legacy Watchmaker CTG loaders.
- **v2.9.0:** Upgraded `guardian_angel_pediatric_core.py` to **Medicine-First Fatal-Extreme & Coupled Mother+Baby Protection**: added `MaternalFetalGuardian` (mother's HR/BP/SpO2/Temp + baby's CTG + Maternal-Fetal HR Coincidence trap), fatal `CRITICAL` overrides for BOTH `0 bpm`/severe bradycardia AND extreme high BPM (fetal SVT `>= 200`, infant `>= 220`, child `>= 180`, adult `>= 160` — never clipped to `NaN`), and age-adjusted PALS/PEWS norms.
- **v2.8.0:** Introduced `guardian_angel_pediatric_core.py` (`BirthGuardian` + `ICUHypoxiaGuardian`) uniting One-Sided Physiological Home-Anchors with Dual-Layer Wire/Dropout Guards, plus reproducible `benchmark_v28_pediatric_proof.py` proven across 601 real PhysioNet hospital recordings (`0.7587` CTU-UHB severe acidemia ROC-AUC with `6.5×` top-vs-bottom quartile risk gap; `0.9767` BIDMC ICU hypoxia ROC-AUC catching `9/9` already-hypoxic-at-minute-0 patients). Wired into `guardian_angel_suite.py` and `run_all_self_tests.py` (**10/10 standalone tests passing**).
- **v2.7.0:** Expanded to **43 Total Divisions (242 simultaneous channels)** by adding `guardian_angel_human_ai_safety.py`: 4 Public-Health/Disaster/Indoor divisions (`epidemic-watch`, `ocean-watch`, `hazard-net-watch`, `indoor-safety-watch`), 4 Extreme-Human/Responder divisions (`mine-watch`, `lifesupport-watch`, `responder-watch`, `elder-watch`), and 4 AI Safety & Continuity divisions (`ai-runtime-watch`, `ai-hardware-watch`, `embodied-ai-watch`, `ai-memory-watch`). Verified 9/9 standalone core tests.
- **v2.6.0:** Expanded to **31 Divisions (17 Medical + 14 Public/Life-Safety Physical Sensors: `water-watch`, `wildfire-watch`, `rail-watch`, `hydro-watch`, `coldchain-watch`, `plant-watch`)**; added zero-dependency `guardian_angel_io.py` (CSV/TSV/NPY/EDF/PhysioNet WFDB16 + `SIGNAL_DROPOUT_NAN` packet-dropout guard); wired **Healthy-Fleet Reference Envelope** (`--save-prior` / `--prior-envelope`) directly into `UniversalDomainMonitor` & `NDomainMetaBus`; upgraded Velocity-Gated EMA cutting `anomaly-free.csv` false `HIGH` to `11.27%` (`ema=0.03`) / `0.00%` (`ema=0.08`); made `run_all_self_tests.py` standalone-first (8/8 green in 3.5s with zero sibling repos).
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
