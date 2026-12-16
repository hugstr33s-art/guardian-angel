# Guardian-Angel v2.0.0 — Biomedical & Dual-Layer Signal-Integrity Research Suite

A **biomedical research focus build of Chronostic Astrarium v2.3.0 (7-Sphere Hepta-Sphere, 84 Clocks)** — uniting perinatal, neonatal, pediatric, cardiac, respiratory, and ICU multi-vital monitors under a **2-Tier Hierarchical Meta-Supervisor** (Tier-1 Organ Monitors + Tier-2 Meta-Astrarium watching cross-organ coupling simultaneously), alongside open-source **Watchmaker v9.2** subtools.

> **RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.**
> All monitors and subtools in this repository are strictly mathematical research prototypes. They are not FDA-cleared or CE-marked medical devices and must never be used for clinical diagnosis, alarm escalation, labor management, ICU triage, or patient care without formal clinical validation and regulatory approval.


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

### Verified 60-Recording Multi-Cohort Hardening (v1.3.1 → v1.3.2, Strictly Causal, Zero Training)
- **Full 35-File SKAB Industrial Benchmark (`1.32 s` total on laptop CPU):**
  - Fixed baseline (`--ema-alpha 0.0`): **0.8111 mean / 0.8337 median ROC-AUC** across all **34 real fault files** (`valve1`: `0.7840 / 0.8320`, `valve2`: `0.7578 / 0.7510`, `other`: `0.8574 / 0.8737`).
  - Alarm-gated slow EMA (`--ema-alpha 0.03`): slashes 2.6-hour `anomaly-free.csv` slow-warm-up false `HIGH` windows from **80.1% (`363/453`) → 0.2% (`1/453`)** (and **0.0%** at `0.06`) while preserving **0.7634 mean / 0.7994 median ROC-AUC** across all 34 fault files.
- **25-Patient Real PhysioNet BIDMC ICU Cohort (`bidmc_01`–`bidmc_25` Numerics, 8 acute-event vs. 17 stable):**
  - **Sepsis-Watch v0.1 (`84-Clock AstrariumV2`):** **0.7279 cohort ROC-AUC** with **0 false `HIGH` alerts across all 16 normoxic (`SpO2 >= 94%`) stable ICU patients** (the lone stable `HIGH` occurred on `bidmc_09`, which had persistent `SpO2 = 93%`).
  - **Bedside `bidmc_02` Fault-Injection Gauntlet (`II, PLETH, RESP, V`):** DC-safe per-window centering lifted streaming single-lead ECG flip detection from `0/10` → **8/10** while dropping clean false `LEAD_INVERSION_ALERT`s from `4/65` → **0/65**, and continuous-channel `LEAD_OFF_FLATLINE` caught **10/10** ECG flatlines with zero false triggers on quantized integer `SpO2`.

## What's New in Guardian-Angel v1.2.0 (Pieces & Groupings Upgrade)
- **Zero-Friction Engine Auto-Discovery (`guardian_angel_paths.py`):** Automatically locates sealed `AstrariumV2` v2.3.0 / `Watchmaker v9.2` binaries and `Chronostic Astrarium v4` (`helic-field-2`) from `ASTRARIUM_V2_DIR`, `ASTRARIUM_V4_DIR`, local `binaries/`, or sibling repo checkouts — zero manual `PYTHONPATH` required.
- **Birth-Watch CTG Home-Anchored Fix (`guardian_angel_astrarium_v23.py`):** Upgraded `fit_ctg_baseline()` / `step_ctg_window()` from per-window z-normalization + noisy LOO double-subtraction to Home-Anchored T-even scaling + capped-reference direct Astrarium scaling + `fhr_drift`, eliminating double-baselining attenuation on noisy early-labor baselines.
- **Heart-Watch `>= 30 Hz` QRS Floor (`safe_ecg_rg_factor`):** Dynamically clamps cardiac `rg_factor` to preserve `>= 30 Hz` per-sphere QRS morphology across standalone and 12-Angel grouping runs.
- **v4 Helic `helic-field-2` Full Parity & Microvolt Fidelity (`guardian_angel_v4_helic.py`):** Removed hardcoded `1e-3` dither that swamped microvolt (`20 µV`) EEG/ECG signals; delegates flat/binary row conditioning to v4's causal home-scaled `conditioning.py` (`PCG64-4312-v2`, `FLAT_TOL=1e-12`), uses native `field_summary.summarize()` (`schema: helic-field-2`), and adds `V4FieldSeverityTracker` (`CALM / WATCH / ELEVATED / HIGH / CLOSURE_AUDIT_FAIL`).
- **Upgraded Groupings (`Meta-Supervisor`, `4-Unit Squad`, `12-Angel Council`, `12+1 Binder`):**
  - **Tier-2 Meta-Supervisor (`420` clocks):** Added cross-organ `tau_coherence` (synchronized negative time-arrow detection across `>= 2` organs) and `.to_v4_member_frame()`.
  - **NEW `4 + 1` v4 Helic Squad Grouping (`5,712` live clocks):** `guardian_angel_squad_gauntlet.py --v4-helic` mounts all 4 Squad Units (`A=Static, B=Adaptive, C=MultiScale, D=FastGuard`) 1-to-1 onto v4 Helic's 4 tetrahedral Members via `pack_4_squad_to_v4_tetrahedron()`.
  - **Organ-Agnostic Focal Rescue & Generalized Rebound:** Both 4-Unit Squad and 12-Angel Council now rescue isolated focal events across **all 4 organs** (`Neuro`, `Card`, `Resp`, `Hemo`), and 12-Council generalizes rebound watch to any 2+ coupled organs.
  - **Spawn-Safe Multiprocessing & Self-Testable 12+1 Binder:** Switched all grouping pools to `spawn` (preventing Linux OpenBLAS fork deadlocks), added `--self-test` to `guardian_angel_12_astrarium_binder.py`, and expanded `run_all_self_tests.py` to support both 9/9 core and `--full` 13/13 suite+groupings verification.

## What's Included in Guardian-Angel v1.2.0 (Astrarium v2.3.0 & v4 Helic Monitors + Watchmaker v9.2 Suite)

| Component | Path | Engine | Focus |
| :--- | :--- | :--- | :--- |
| **Unified Suite Launcher (`v1.2.0`)** | `guardian_angel_suite.py` | Full Suite Entrypoint | Single CLI (`--version`, `--list`, `--self-test-all`, `--monitor nicu\|womb\|birth\|night\|heart\|breath\|sepsis\|meta`) |
| **Hierarchical Meta-Supervisor** | `guardian_angel_meta_supervisor.py` | Tier-2 `AstrariumV2` v2.3.0 (84 Clocks) | Watches all 4 organ monitors simultaneously (420 total clocks) to separate isolated single-organ events from coupled multi-organ cascades |
| **Perinatal & Neonatal Core (NICU / Womb / Birth-Watch)** | `guardian_angel_astrarium_v23.py` | Sealed `AstrariumV2` v2.3.0 (84 Clocks) | NICU 19-ch EEG, Womb-Arrhythmia 5-ch Fetal ECG, Birth-Watch Intrapartum CTG + EDF/CSV/NPY CLI, Home-Anchored Scaling, unified zero-preset tiers & offline HTML dashboard |
| **Night-Watch v0.4 (Pediatric EEG)** | `subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py` | Sealed `AstrariumV2` v2.3.0 (84 Clocks) | 7-lobe 10-20 pediatric EEG focal localization (`+X/-X/+Y/-Y/Core`), Common-Mode Rejection, unified tiers, EDF/CSV/NPY streaming & HTML export |
| **Heart-Watch v0.2 (Cardiac ECG)** | `subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py` | Sealed `AstrariumV2` v2.3.0 (84 Clocks) | Zero-lag-skew 7-Sphere cardiac ECG filterbank, LOO sinus calibration, unified tiers (`fa_drop`, `fleet_R`, `-E/S`) & Core-only artifact gating |
| **Breath-Watch v0.1 (Respiratory & Apnea)** | `subtools/breathwatch_apnea/breathwatch_astrarium_v23.py` | Sealed `AstrariumV2` v2.3.0 (84 Clocks) | Home-Anchored Airflow/Effort/SpO2 7-Sphere coupling for obstructive apnea paradox, Cheyne-Stokes periodic breathing & desaturation trajectories |
| **Signal Integrity & Signed-Symmetry (`v1.3`)** | `guardian_angel_signal_integrity.py` | Pure-NumPy Standalone (0.41 ms/win) | 0 dB RMS $\mathbb{Z}_2 \times \mathbb{Z}_2$ separation, exact 1-ch/multi-ch/combo $S \cdot x(-t)$ lead-flip alerts, crash-free 16–128w early warning & offline HTML report |
| **Sepsis-Watch v0.1 (ICU Multi-Vital)** | `subtools/sepsiswatch_icu/sepsiswatch_astrarium_v23.py` | Sealed `AstrariumV2` v2.3.0 (84 Clocks) | Home-Anchored 7-Sphere multi-organ hemodynamic coupling (`HR`, `MAP`, `RR`, `SpO2`, `Temp`) identifying baroreflex/shock, hypoxic, or febrile uncoupling |
| **Classic Open-Source Subtools (`v0.4`)** | `subtools/guardian_angel_open_source/`, `nightwatch_pediatric/`, `heartwatch_cardiac/` | Watchmaker v9.2 | Open-source rolling labor trajectory, multi-clone falsification, Pass 330 14-child HTML report & classic Face 8 O(1) baselines |
| **Verification & Whole-vs-Parts Suite** | `run_all_self_tests.py`, `benchmark_full_suite_vs_parts.py` | Full Suite (9/9) | One-command live verification of all 9 monitors + zero-cross-talk integrated suite benchmark |
| **Sealed Astrarium v2.3.0 Binaries** | `binaries/linux-py311/`, `binaries/windows-py312/` | Nuitka native C extensions | Out-of-the-box Linux py311 `.so` & Windows py312 `.pyd` (zero raw core source) |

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

Guardian-Angel v1.2.0 is **[Chronostic Astrarium v4 — Helic Edition (`4.0.0rc1`)](https://github.com/hugstr33s-art/chronostic-astrarium-v4) compliant** while preserving 100% backward compatibility with Stock `AstrariumV2` v2.3.0:

- **Tier-1 Organ Adapters:** Every Tier-1 organ monitor (`Night-Watch`, `Heart-Watch`, `Breath-Watch`, `Sepsis-Watch`, and `GuardianAngelAstrariumV23`) exposes `.to_v4_member_frame(window, seed=0)` returning a dense, finite, zero-variance-guarded `(12, 7, 128, 2)` float64 vertex-seat tensor.
- **`12 + 1` v4 Helic Regular Grouping (`9,072` live clocks):** `guardian_angel_12_astrarium_binder.py --v4-helic` mounts the 12 complete Guardian Angels (`5,040` clocks) into 1 Chronostic Astrarium v4 Helic Edition (`4,032` clocks) with exact 1-to-1 geometry: **4 Members** (`A=Static`, `B=Adaptive`, `C=Hybrid`, `D=Asym Apex`) × **12 Vertices** (`3 Angels × 4 Organs`) × **7 Seats**.
- **Full-Field Decoder & Unintended-Artifact Auditor (`guardian_angel_v4_helic.py` / `--monitor v4-helic`):** Runs in a fresh isolated subprocess (`run_v4_helic_isolated`) to honor v4's strict interpreter-isolation guard, decodes `inner_motion.turn_deg`, `velocity_vs_prev.fa_mean`, `by_separation`, 512-angle 5-neighbor chiral wave asymmetry `|+1 - -1|` & quadrupole `(+2 + -2)`, 6 tetrahedral `contact_ends` (`AB..AD`), and **pole-safe normalized spin** (`||oriented_area_xyz|| / sum(unmerged_magnitude)`), while explicitly auditing `DIPOLE_CANCELLATION_POLE`, `INVERSE_PAIR_POLE`, and `indirect_D` closure residuals.
- **External v4 Engine Setup:** Clone **[Chronostic Astrarium v4 — Helic Edition](https://github.com/hugstr33s-art/chronostic-astrarium-v4)** and set `ASTRARIUM_V4_DIR=/path/to/chronostic-astrarium-v4` (or place the cloned repo alongside `guardian-angel`).

### Verified v4 Helic Edition Benchmarks (Strictly Causal, Zero Training, Linux CPU)
- **`12 + 1` v4 Helic (`9,072` live clocks) on Real PhysioNet `BIDMC_04` (silent `92%` desaturation):** `LIVE_0 -> LIVE_1` ramped `chiral_D: 0.0099 -> 0.0149`, doubled `quad_D: 0.0589 -> 0.1183`, increased `norm_spin[D]: 0.029 -> 0.048`, and flipped `A/B` `vel_fa` negative (`-0.33 / -0.50`) with `indirect_D_err = 9.3e-15` (`414.9 s`).
- **Real Industrial SKAB Benchmark (`4,032` live clocks, `A=Vibration, B=Electrical, C=Thermal, D=Hydraulic Apex`):**
  - `anomaly-free`: `peak336` stayed `< 10.0` (`4.11 -> 9.93`), `D turn <= 37.9°`, `chiral_D = 0.0018 -> 0.0038`.
  - `valve1/0.csv` (outlet valve fault): `peak336` jumped to `11.30 @ D/V04/+Z`, `D turn` surged to `69.2°` (`2.4×` normal), `D vel_fa = -0.67` at onset.
  - `valve2/0.csv` (inlet valve fault): `peak336 = 10.82 @ C/V07/+Y`, `D turn = 40.4°`, `chiral_D` jumped `23×` (`0.0010 -> 0.0230`).
  - `other/1.csv` (rotor/cavitation fault): `peak336` jumped `3.3×` to `15.51 @ D/V04/-Y` and `chiral_D` jumped `10.3×` (`0.0018 -> 0.0186`) at onset.
