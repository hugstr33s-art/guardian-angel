# Guardian-Angel Research Suite

Dedicated repository for **Guardian-Angel** and all perinatal, neonatal, pediatric, and cardiac research monitor subtools — powered by **Chronostic Astrarium v2.3.0 (7-Sphere Hepta-Sphere, 84 Clocks)** compiled sealed binaries and **Watchmaker v9.2**.

> **RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.**
> All monitors and subtools in this repository are strictly mathematical research prototypes. They are not FDA-cleared or CE-marked medical devices and must never be used for clinical diagnosis, alarm escalation, labor management, or patient care without formal clinical validation and regulatory approval.

## What's Included

| Component | Path | Engine | Focus |
| :--- | :--- | :--- | :--- |
| **Guardian-Angel v2.3 (NICU / Womb / Birth-Watch)** | `guardian_angel_astrarium_v23.py` | Sealed `AstrariumV2` v2.3.0 (84 Clocks) | NICU 19-ch EEG, Womb-Arrhythmia 5-ch Fetal ECG, Birth-Watch Intrapartum CTG + EDF/CSV/NPY CLI, unified zero-preset tiers & offline HTML dashboard |
| **Night-Watch v0.4 (Astrarium v2.3)** | `subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py` | Sealed `AstrariumV2` v2.3.0 (84 Clocks) | 7-lobe 10-20 pediatric EEG focal localization (`+X/-X/+Y/-Y/Core`), Common-Mode Rejection, unified tiers, EDF/CSV/NPY streaming & HTML export |
| **Heart-Watch v0.2 (Astrarium v2.3)** | `subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py` | Sealed `AstrariumV2` v2.3.0 (84 Clocks) | Zero-lag-skew 7-Sphere cardiac ECG filterbank, LOO sinus calibration, unified tiers (`fa_drop`, `fleet_R`, `-E/S`) & Core-only artifact gating |
| **Guardian-Angel v0.4 (Open-Source)** | `subtools/guardian_angel_open_source/` | Watchmaker v9.2 | Rolling labor trajectory, multi-clone falsification, batch evaluator, HTML trajectory & benchmark reproducer |
| **Night-Watch Classic v0.3 & Heart-Watch Classic v0.1** | `subtools/nightwatch_pediatric/`, `subtools/heartwatch_cardiac/` | Watchmaker v9.2 | Classic single-clock Face 8 O(1) baselines + Pass 330 14-child HTML report |
| **Unified Self-Test & Whole-vs-Parts Suite** | `run_all_self_tests.py`, `benchmark_full_suite_vs_parts.py` | Full Suite (6/6) | One-command live verification + zero-cross-talk integrated suite benchmark |
| **Sealed v2.3.0 Binaries** | `binaries/linux-py311/`, `binaries/windows-py312/` | Nuitka native C extensions | Out-of-the-box Linux py311 `.so` & Windows py312 `.pyd` (zero raw core source) |

## Unified Zero-Preset Severity Readout
Birth-Watch (CTG), Night-Watch v0.4 (EEG), and Heart-Watch v0.2 (ECG) all report **all severity tiers simultaneously** on every frame using unbiased Leave-One-Out (LOO) baseline calibration—no preset switching required:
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

# 1. Verify the entire 6-tool Guardian-Angel suite in one command
python run_all_self_tests.py

# 2. Stream a real recording and export an offline HTML trajectory dashboard
python guardian_angel_astrarium_v23.py --mode ctg --csv labor_ctg.csv --html-report birthwatch_report.html
python subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py --edf child.edf --html-report nightwatch_report.html
python subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py --csv ecg_2lead.csv --html-report heartwatch_report.html
```

## Verified Public-Cohort Benchmarks (`AstrariumV2` v2.3.0, Strictly Causal, Zero Training)
- **Pass 343 — Helsinki NICU 19-ch Neonatal Seizures (`Zenodo 2547147`, `n = 32`):**
  - High-sensitivity composite `(-mean_cort_act/4) + pac`: **0.8760 AUROC** (`p = 2.43e-07`), Paired **28/32** (`Wilcoxon p = 1.73e-06`).
  - Pure-nonlinear trio `(-max_nl_lock) + (-dipole/4) + pac`: **0.8584 AUROC** vs. `0.5293` clone (**`+0.3291` NL Gap**).
- **Pass 345 — PhysioNet CHB-MIT 23-ch Pediatric Epilepsy (`n = 10` children):**
  - Ictal `pure_nl_trio`: **0.7800 AUROC** vs. `0.3100` clone (**`+0.4700` NL Gap**); Pre-ictal `-15 min` `v23_max_nl_lock`: **0.7500** (`+0.2700` NL Gap).
- **Birth-Watch v2.3 — PhysioNet CTU-UHB Intrapartum Labor CTG (`n = 10` real deliveries: 5 Acidemic `pH <= 7.05` vs. 5 Healthy `pH >= 7.28`, 15-min early-labor LOO baseline):**
  - Whole Birth-Watch `unified_z` (mean & max) and 84-Clock Grand Time Arrow (`|fleet_tau|`): **0.9200 AUROC** (`0/5` healthy false `ELEVATED`/`HIGH` alerts; `fleet_R`: **0.6800 AUROC**).
- **Heart-Watch v0.2 — PhysioNet MIT-BIH Arrhythmia (`n = 5` real 30-min recordings: `106, 114, 119, 201, 205`, 50s sinus LOO baseline, 30 Hz/sphere):**
  - Unified `unified_z`: **0.7649** mean AUROC (**1.000** on `119`, **0.809** on `201`, **0.807** on `106`); orthogonal parts: `fa_drop` **0.7589**, `fleet_R` **0.7565** (`0.906` on `114`), `-E/S` **0.7452** (`1.000` on `119`).
- **Womb-Arrhythmia (`nifeadb`, all 26 raw 5-ch fetal ECG records):** `v23_max_E_S` **0.7470 AUROC** (`p = 3.49e-02`).

## Related Repositories
- **Chronostic Astrarium v2.3.0 Sealed Binaries:** https://github.com/hugstr33s-art/chronostic-astrarium-v2
- **Open-Source Watchmaker v9.2 Core:** https://github.com/hugstr33s-art/watchmaker-time-irreversibility

**Authors / Credits:** Christopher Daniel Kelley, Soren, and Kestrel.
