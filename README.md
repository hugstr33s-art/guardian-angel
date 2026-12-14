# Guardian-Angel Research Suite

Dedicated repository for **Guardian-Angel** and all perinatal, neonatal, pediatric, and cardiac research monitor subtools — powered by **Chronostic Astrarium v2.3.0 (7-Sphere Hepta-Sphere, 84 Clocks)** compiled sealed binaries and **Watchmaker v9.2**.

> **RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.**
> All monitors and subtools in this repository are strictly mathematical research prototypes. They are not FDA-cleared or CE-marked medical devices and must never be used for clinical diagnosis, alarm escalation, labor management, or patient care without formal clinical validation and regulatory approval.

## What's Included

| Component | Path | Engine | Focus |
| :--- | :--- | :--- | :--- |
| **Guardian-Angel v2.3** | `guardian_angel_astrarium_v23.py` | Sealed `AstrariumV2` v2.3.0 (`.so`/`.pyd`) | NICU 19-ch EEG, Womb-Arrhythmia 5-ch Fetal ECG, Birth-Watch Labor CTG + EDF/CSV/NPY CLI, causal streaming & offline HTML dashboard |
| **Night-Watch v0.4 (Astrarium v2.3)** | `subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py` | Sealed `AstrariumV2` v2.3.0 (84 Clocks) | 7-lobe 10-20 pediatric EEG focal localization (`+X/-X/+Y/-Y/Core`), Common-Mode Rejection, EDF/CSV/NPY streaming & HTML export |
| **Heart-Watch v0.2 (Astrarium v2.3)** | `subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py` | Sealed `AstrariumV2` v2.3.0 (84 Clocks) | Zero-lag-skew 7-Sphere cardiac ECG filterbank, LOO sinus calibration, flow-alignment drop & guardrail alerts (flatline/DC-step/gain-drift) |
| **Guardian-Angel v0.4 (Open-Source)** | `subtools/guardian_angel_open_source/` | Watchmaker v9.2 | Rolling labor trajectory, multi-clone falsification, batch evaluator, HTML trajectory & benchmark reproducer |
| **Night-Watch Classic v0.3 & Heart-Watch Classic v0.1** | `subtools/nightwatch_pediatric/`, `subtools/heartwatch_cardiac/` | Watchmaker v9.2 | Classic single-clock Face 8 O(1) baselines + Pass 330 14-child HTML report |
| **Unified Self-Test Suite** | `run_all_self_tests.py` | Full Suite (6/6) | One-command live verification of all Astrarium v2.3.0 and Watchmaker v9.2 monitors |
| **Sealed v2.3.0 Binaries** | `binaries/linux-py311/`, `binaries/windows-py312/` | Nuitka native C extensions | Out-of-the-box Linux py311 `.so` & Windows py312 `.pyd` (zero raw core source) |

## Quickstart
```bash
git clone https://github.com/hugstr33s-art/guardian-angel.git
cd guardian-angel
pip install -r requirements.txt

# 1. Verify the entire 6-tool Guardian-Angel suite in one command
python run_all_self_tests.py

# 2. Stream a real recording and export an offline HTML trajectory dashboard
python guardian_angel_astrarium_v23.py --mode nicu --edf recording.edf --html-report nicu_report.html
python subtools/nightwatch_pediatric/nightwatch_astrarium_v23.py --edf child.edf --mode balanced --html-report nw_report.html
python subtools/heartwatch_cardiac/heartwatch_astrarium_v23.py --csv ecg_2lead.csv --mode balanced --html-report hw_report.html
```

## Verified Public-Cohort Benchmarks (`AstrariumV2` v2.3.0)
- **Pass 343 — Helsinki NICU 19-ch Neonatal Seizures (`Zenodo 2547147`, full `n = 32`):**
  - High-sensitivity composite `(-mean_cort_act/4) + pac`: **0.8760 AUROC** (`p = 2.43e-07`), Paired **28/32** (`Wilcoxon p = 1.73e-06`), Clone `0.7124` (`+0.1636` NL Gap).
  - Pure-nonlinear trio `(-max_nl_lock) + (-dipole/4) + pac`: **0.8584 AUROC** (`p = 8.61e-07`), Paired **27/32**, Clone `0.5293` (**`+0.3291` NL Gap**).
- **Pass 345 — PhysioNet CHB-MIT 23-ch Pediatric Epilepsy (`n = 10` children, strictly separate calm vs. seizure EDFs):**
  - Ictal `pure_nl_trio`: **0.7800 AUROC** vs. `0.3100` clone (**`+0.4700` NL Gap**); unclamped PAC: **0.7600** (**8/10**, **`Wilcoxon p = 2.73e-02`**).
  - Pre-ictal `-15 min`: `v23_max_nl_lock` **0.7500** vs. `0.4800` clone (**`+0.2700` NL Gap**).
- **Womb-Arrhythmia (`nifeadb`, all 26 raw 5-ch fetal ECG records):** `v23_max_E_S` **0.7470 AUROC** (`p = 3.49e-02`).

## Related Repositories
- **Chronostic Astrarium v2.3.0 Sealed Binaries:** https://github.com/hugstr33s-art/chronostic-astrarium-v2
- **Open-Source Watchmaker v9.2 Core:** https://github.com/hugstr33s-art/watchmaker-time-irreversibility

**Authors / Credits:** Christopher Daniel Kelley, Soren, and Kestrel.
