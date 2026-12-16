# Guardian-Angel v2.0.0 — Biomedical & Dual-Layer Signal-Integrity Research Suite

A **biomedical research focus build of Chronostic Astrarium v2.3.0 (7-Sphere Hepta-Sphere, 84 Clocks)** — uniting perinatal, neonatal, pediatric, cardiac, respiratory, and ICU multi-vital monitors under a **2-Tier Hierarchical Meta-Supervisor** (Tier-1 Organ Monitors + Tier-2 Meta-Astrarium watching cross-organ coupling simultaneously), alongside open-source **Watchmaker v9.2** subtools.

> **RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.**
> All monitors and subtools in this repository are strictly mathematical research prototypes. They are not FDA-cleared or CE-marked medical devices and must never be used for clinical diagnosis, alarm escalation, labor management, ICU triage, or patient care without formal clinical validation and regulatory approval.


### What's New in v2.2.0 — The Guardian-Angel Army (25 Divisions) + 1 Horolog General
- **Universal Physical Sensor Divisions (`guardian_angel_sensor_domains.py`):** Expands Guardian-Angel beyond medicine to **every place a sensor exists**: `industrial-watch` (pumps/turbines/SKAB), `grid-watch` (power grids/inverters), `battery-watch` (EV/storage thermal runaway), `aero-watch` (aerospace/drones/marine), `structural-watch` (bridges/dams/wind turbines), `seismic-watch` (geophysics/hydrology), `robotics-watch` (actuators/encoders), `datacenter-watch` (server thermal/PDU), plus zero-config `--monitor any-sensor --csv <file.csv>`.
- **The Guardian-Angel Army + 1 Horolog General (`guardian_angel_army.py`):** Unites all **25 Divisions (17 Medical Specialties + 8 Physical Sensor Divisions, 134 simultaneous channels)** on one standalone pure-NumPy command bus (~85 ms/step for all 25 divisions) with exact 1-to-1 packing into public [Horolog-312 Standard Edition R3](https://github.com/hugstr33s-art/horolog-312) ("The General", 24 primary divisions + 1 Army consensus trace).
- **Watcher-Gated EMA (`guardian_angel_signal_integrity.py`):** Allows gentle baseline tracking during pure DC/thermal warmup when `watcher_even_z < 1.0` while freezing hard on any real waveform shift.

### What's New in v2.1.0 — Universal Pluggable N-Domain Bus & 17 Medical Specialties
- **Universal N-Domain Medical Bus (`guardian_angel_domain_bus.py`):** 100% standalone pure-NumPy architecture that dynamically binds any number of medical domains simultaneously, separating pure sensor/lead swaps (`PURE_POLARITY_FLIP`) from real focal shifts and multi-domain cascades (`MULTI_DOMAIN_CASCADE`), with built-in HTML reporting and optional 25-trace export to public [Horolog-312 Standard Edition R3](https://github.com/hugstr33s-art/horolog-312).
- **10 New Medical Specialties (`guardian_angel_medical_specialties.py`, 17 total):** Adds `or-watch` (Anesthesia/OR), `neuro-icu` (Stroke/TBI Autoregulation), `maternal-watch` (Coupled Maternal-Fetal/Preeclampsia), `sleep-watch` (Polysomnography/Apnea), `dialysis-watch` (Intradialytic Hypotension), `epilepsy-watch` (Wearable SUDEP), `gait-watch` (Parkinson's FoG/Rehab), `trauma-watch` (ER Hemorrhagic Shock), `onco-cardio` (Cardiotoxicity/Infusion), and `metabolic-watch` (Glycemic/Autonomic Hypoglycemia).
- **Backward Compatibility Floor:** Strictly backward-compatible from Guardian-Angel v2.0.0 and Horolog-312 onward.

## What's New in Guardian-Angel v2.0.0 (Dual-Layer Standalone Guts + Optional Public Horolog-312 Bridge)
- **Upgraded Dual-Layer Guts (`guardian_angel_signal_integrity.py` v2.0.0 — 100% Pure-NumPy Standalone):**
  - Combines **Layer 1 (Primary Signed $\mathbb{Z}_2 \times \mathbb{Z}_2$ + Per-Channel Sign Solver)** with **Layer 2 (Polarity-Even Rolling-Memory Watcher: `watcher_even_z`, `watcher_projected_drift`)** — strictly invariant to pure polarity inversions ($x \to -x$) while firing on real physical regime changes.
  - Emits explicit **`event_nature`** (`PURE_POLARITY_FLIP`, `MIXED_FLIP_AND_REGIME`, `PHYSICAL_REGIME_SHIFT`, `FLATLINE_LEAD_OFF`, `NOMINAL`) and non-pooled **`channel_departure` / `top_channel_name`** sensor localization in `< 0.5 ms/window`.
- **Upgraded Meta-Supervisor & 12-Angel Council Guts (`guardian_angel_meta_supervisor.py` & `guardian_angel_12_council.py` v2.0.0):**
  - Propagates `organ_event_natures`, `organ_top_channels`, and `organ_watcher_even_z` up through the 420-clock Tier-2 Meta-Supervisor and into the 5,040-clock 12-Angel Council (`pure_flip_votes` vs. `mixed_flip_votes`).
- **NEW Optional Public Horolog-312 Bridge (`guardian_angel_horolog_bridge.py` / `--monitor horolog`):**
  - **100% optional & standalone-safe** — Guardian-Angel never requires downloading Horolog. For users who also install the public [Horolog 312 — Standard Edition R3](https://github.com/hugstr33s-art/horolog-312), this bridge packs any multi-channel CSV into a balanced 25-trace Horolog input and reads public `all_eyes.json` with **Layer-Separated Readout** (primary vs. watcher layers separated).

## What's New in Guardian-Angel v1.6.0 (Standalone Polarity-vs-Regime Separator & Final-Release Auto-Discovery)
- **100% Standalone — No Horolog Download Required:** Every monitor, grouping, and subtool in `guardian-angel` remains independently distributable. `guardian_angel_signal_integrity.py` (`--monitor integrity`) runs on **pure NumPy alone**, and the full 84-clock / 4,032-clock monitors work directly with the official compiled Final Releases of Astrarium v2.3 and v4 Helic. *We used Horolog, our newest research tool, to help tune and test this edition.*
- **Polarity-vs-Regime Layer Separation & Per-Channel Localization (`guardian_angel_signal_integrity.py` v1.6.0):**
  - Separates **polarity-even envelope residuals** (`even_repeat_rms`) from **polarity-odd residuals** (`odd_polarity_rms`) and reports a clear **`event_nature`** classification (`PURE_POLARITY_FLIP`, `MIXED_FLIP_AND_REGIME`, `PHYSICAL_REGIME_SHIFT`, `FLATLINE_LEAD_OFF`, `NOMINAL`) so a bad wire or lead swap is cleanly separated from a genuine physiological or mechanical regime break.
  - Adds **non-pooled per-channel localization** (`channel_departure`, `top_channel`, `top_channel_name`) so individual sensor departures are never hidden inside a pooled multi-channel average.
- **Zero-Config Final-Release Runtime Auto-Discovery (`guardian_angel_paths.py` v1.6.0):** Automatically locates and caches the newly reorganized compiled Final Release bundles (`runtime/linux.bin` on Linux CPython 3.11, `runtime/windows.bin` on Windows CPython 3.12) from sibling checkouts or `ASTRARIUM_V4_DIR` / `ASTRARIUM_V2_DIR` / `WATCHMAKER_V92_DIR` while keeping 100% backward compatibility with legacy `binaries/` and `engine/` layouts.

## What's New in Guardian-Angel v1.5.0 (12-Angel Council Sensor-Integrity Consensus)
- **12-Angel Council Pre-Flight Integrity Fusion (`guardian_angel_12_council.py`):** Every Angel shard now calibrates per-organ standalone `SignalIntegrityMonitor` guardrails (`cardiac` + `resp`) and reports `lead_inversions`, `flatlines`, and `fast_surge_z` up to `council_arbiter_12()`. Adds unanimous majority consensus verdicts **`COUNCIL_LEAD_INVERSION_ALERT`** (verified **12/12** live on silent 1-lead ECG swap) and **`COUNCIL_LEAD_OFF_FLATLINE`** (verified **12/12** on sudden ECG lead-off) with automatic `SENSOR_INTEGRITY_GUARD (FREEZE_ADAPT)` broadcast across all 12 Angels (`5,040` live clocks, **30.2×** crisis-to-benign SNR across the 9-stage gauntlet).

## What's New in Guardian-Angel v1.4.0 (Dual-Speed Meta-Supervisor Fusion)
- **Dual-Speed Tier-2 Meta-Supervisor (`guardian_angel_meta_supervisor.py`):** Fuses the standalone pure-NumPy `SignalIntegrityMonitor` directly alongside the 84-Clock `AstrariumV2` Meta-Supervisor (`420` clocks), delivering both ultra-low-false-alarm sustained cross-organ coupling **and** trailing 32-row fast-surge detection (`fast_surge_z`, `fast_integrity_tier`) plus optional per-organ raw-waveform pre-flight lead-flip & flatline guardrails (`lock_organ_integrity_baselines()`, `organ_lead_inversions`, `organ_flatlines`, `integrity_guardrail_active`) in `< 1 ms`.

## What's New in Guardian-Angel v1.3.0 (Standalone Signal Integrity & Signed-Symmetry Monitor)
- **NEW Pure-NumPy Signal Integrity & Signed-Symmetry Monitor (`guardian_angel_signal_integrity.py` / `--monitor integrity`):** Zero-HPC, strictly causal, zero-training standalone monitor running at **~0.41 ms/window** on a single laptop CPU core — solving four real-world biomedical & industrial failure modes:
  - **Noise-Resilient $\mathbb{Z}_2 \times \mathbb{Z}_2$ Separation down to 0 dB SNR:** Replaces peak (`L_inf`) residuals with RMS-weighted multi-scale signed residuals across T-even cross-correlation, T-odd antisymmetric lag correlation, temporal increment skewness, and cubic polarity moments. On real PhysioNet `bidmc_02` (100 trials across `20, 10, 6, 3, 0 dB`), RMS scored **100 / 100 (100.0%)** down to 0 dB SNR vs. **90 / 100** (`50%` at 0 dB) for `L_inf`.
  - **Silent Single-Lead & Combined Flip + Time-Reversal Detection (`LEAD_INVERSION_ALERT`):** Solves exact per-channel sign vectors $s \in \{-1, +1\}^C$ across both $+s$ and $-s$ under both forward ($t=+1$) and reversed ($t=-1$) time, catching clean 1-channel (`residual_rms = 4.02e-18`), 2-channel (`5.66e-18`), 10 dB noisy 1-channel (`3.09x` improvement), and combined 1-channel flip + time reversal ($S \cdot x(-t)$, `residual_rms = 1.37e-15`) on real `bidmc_02` ECG/PPG/Resp.
  - **Crash-Free Short-Window Early Warning (`16–128+` samples):** Dynamically adapts active lags to buffer length with strictly monotonic lag coverage (`37.5% -> 100%`) and zero crashes down to 16 samples (`0.36 ms`).
  - **Orthogonal Even/Odd Parity Drift & Real SKAB Fault Detection:** Strictly causal, zero-training ROC-AUC across 4 real SKAB industrial fault files: `valve1/0.csv` (**0.7700**), `valve1/1.csv` (**0.6270**), `valve2/0.csv` (**0.7896**), `other/1.csv` (**1.0000**) — **0.7966 mean ROC-AUC** at **0.41 ms/window**.
- **Updated Unified Suite & Self-Test Runner (`10/10` Core / `14/14` Full):** Added `--monitor integrity` to `guardian_angel_suite.py` and integrated `guardian_angel_signal_integrity.py --self-test` into `run_all_self_tests.py`.


## Unified Zero-Preset Severity Readout
Birth-Watch (CTG), Night-Watch v0.4 (EEG), Heart-Watch v0.2 (ECG), Breath-Watch v0.1 (Respiratory), and Sepsis-Watch v0.1 (ICU Multi-Vital) all report **all severity tiers simultaneously** on every frame using unbiased Leave-One-Out (LOO) baseline calibration—no preset switching required:
- **`CALM`** (`unified_z < 1.60`): Within quiet baseline envelope.
- **`WATCH`** (`unified_z >= 1.60`): Early single-frame departure; `channels_fired` names which physical channel(s) moved.
- **`ELEVATED`** (`unified_z >= 2.20`, 2+ consecutive frames): Sustained multi-frame departure.
- **`HIGH`** (`unified_z >= 3.00`, 2+ consecutive frames): High-confidence sustained departure.
- **`ARTIFACT_GUARDRAIL`**: Core sensor flatline (all monitors) or Core DC-step pop (ECG) detected; derived satellite envelopes never mute real Core events, and Birth-Watch keeps DC-step advisory-only so prolonged FHR decelerations are never silenced.

## Quickstart & Verified Feeding Rules
- Keep **≥ 128 rows per sphere** (`>= 120` minimum) for full `tau` / `SURGE` / `RINGDOWN` sensitivity.
- Keep **all 7 spheres synchronized to the same present timestamp** (zero lag skew).
- For adult ECG (**Heart-Watch v0.2**), keep per-sphere sampling **≥ 30 Hz** so QRS morphology is preserved.

```bash
git clone https://github.com/hugstr33s-art/guardian-angel.git
cd guardian-angel
pip install -r requirements.txt

# 1. Check version, list all monitors, or verify the entire 9/9 Guardian-Angel v1.0.0 suite
python guardian_angel_suite.py --version
python guardian_angel_suite.py --list
python guardian_angel_suite.py --self-test-all

# 2. Launch any monitor on real EDF/CSV/NPY recordings with offline HTML dashboard export
python guardian_angel_suite.py --monitor birth  --csv labor_ctg.csv  --html-report birthwatch.html
python guardian_angel_suite.py --monitor night  --edf child.edf      --html-report nightwatch.html
python guardian_angel_suite.py --monitor heart  --csv ecg_2lead.csv  --html-report heartwatch.html
python guardian_angel_suite.py --monitor breath --csv resp_3ch.csv   --html-report breathwatch.html
python guardian_angel_suite.py --monitor sepsis --csv icu_vitals.csv --html-report sepsiswatch.html
python guardian_angel_suite.py --monitor integrity --csv ecg_stream.csv --html-report integrity.html
python guardian_angel_suite.py --monitor meta   --self-test
```

## Verified Public-Cohort Benchmarks (Guardian-Angel v1.0.0 × `AstrariumV2` v2.3.0, Strictly Causal, Zero Training)
- **Pass 343 — Helsinki NICU 19-ch Neonatal Seizures (`Zenodo 2547147`, `n = 32`):**
  - High-sensitivity composite `(-mean_cort_act/4) + pac`: **0.8760 AUROC** (`p = 2.43e-07`), Paired **28/32** (`Wilcoxon p = 1.73e-06`).
  - Pure-nonlinear trio `(-max_nl_lock) + (-dipole/4) + pac`: **0.8584 AUROC** vs. `0.5293` clone (**`+0.3291` NL Gap**).
- **Pass 345 — PhysioNet CHB-MIT 23-ch Pediatric Epilepsy (`n = 10` children):**
  - Ictal `pure_nl_trio`: **0.7800 AUROC** vs. `0.3100` clone (**`+0.4700` NL Gap**); Pre-ictal `-15 min` `v23_max_nl_lock`: **0.7500** (`+0.2700` NL Gap).
- **Birth-Watch (Guardian-Angel v1.0.0) — PhysioNet CTU-UHB Intrapartum Labor CTG (15-min early-labor LOO baseline):**
  - Initial `n = 10` cohort (5 Acidemic `pH <= 7.05` vs. 5 Healthy `pH >= 7.28`): `unified_z` & `|fleet_tau|` **0.9200 AUROC** (`0/5` healthy false alerts; `fleet_R`: **0.6800**).
  - Scaled `n = 30` blind cohort (15 Acidemic vs. 15 Healthy): raw 84-Clock `|fleet_tau|` holds at **0.6800 AUROC** (`fleet_R`: **0.6089**), while double-baselined `unified_z` attenuates to `0.4489–0.5378` (transparently tracked as our active next optimization target: avoiding double-baselining `|fleet_tau|` on noisy 3-window early-labor baselines).
- **Heart-Watch v0.2 — PhysioNet MIT-BIH Arrhythmia (`n = 5` real 30-min recordings: `106, 114, 119, 201, 205`, 50s sinus LOO baseline, 30 Hz/sphere):**
  - Unified `unified_z`: **0.7649** baseline mean AUROC (**1.000** on `119`, **0.809** on `201`, **0.807** on `106`); raising `fa_drop` MAD floor (`0.08 -> 0.25`) lifted hardest patient `114` from `0.5072` → **0.7124 AUROC** (`+0.2052`).
- **Breath-Watch v0.1 — PhysioNet Apnea-ECG Respiratory + SpO2 (`a01r, a03r, b01r, c01r`, 4 Hz T-even, 5-min calm LOO baseline):**
  - Replacing inverted `flow_alignment` with Home-Anchored `desat_drift` + `time_arrow` + `fleet_radius` jumped mean apnea AUROC from `0.5008` → **0.7831** (`a01r`: **0.9929**, `a03r`: **0.8275**, `b01r` borderline: **0.5289** with `time_arrow = 0.7553`).
- **Synchronized Multi-Organ ICU Replay — PhysioNet BIDMC (`bidmc_01`–`bidmc_06`, Heart + Breath + Sepsis simultaneously):**
  - Stable ICU patients (`01, 03, 05, 06`) stayed predominantly `CALM`; the one desaturating patient (`BIDMC_04`, min SpO2 `92%`) triggered simultaneous `HIGH` alerts on both **Breath-Watch** (`max uz = 6.41`) and **Sepsis-Watch** (`max uz = 6.38`) while **Heart-Watch** remained `CALM`.
- **Womb-Arrhythmia (`nifeadb`, all 26 raw 5-ch fetal ECG records):** `v23_max_E_S` **0.7470 AUROC** (`p = 3.49e-02`).

## Related Public Releases
- **Complete Instrument Family Directory:** https://github.com/hugstr33s-art
- **Chronostic Astrarium v4 — Helic Edition (Final Release, 4,032 Clocks):** https://github.com/hugstr33s-art/chronostic-astrarium-v4
- **Chronostic Astrarium v2.3 (Final Release, 84 Clocks):** https://github.com/hugstr33s-art/chronostic-astrarium-v2
- **Watchmaker v9.2 — God's Clock Edition (Final Release):** https://github.com/hugstr33s-art/watchmaker-v9-2
- **Open-Source Watchmaker v9.2 Core & Benchmarks:** https://github.com/hugstr33s-art/watchmaker-time-irreversibility
- **Horolog 312 — Standard Edition R3 (Optional Standalone Research Instrument):** https://github.com/hugstr33s-art/horolog-312

*We used Horolog, our newest research tool, to help tune and test this edition. Guardian-Angel remains 100% standalone and does not require Horolog.*

**Authors / Credits:** Christopher Daniel Kelley, Soren, Lumen, and Kestrel.


## Chronostic Astrarium v4 — Helic Edition Compliance (`12 + 1` Regular Grouping)

