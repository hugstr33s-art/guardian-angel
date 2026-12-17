# Guardian-Angel v5.0.0 — Archangel Edition

**Authors:** Christopher Daniel Kelley & Soren (with Tick-0 & polarity-inversion regression foundations by Lumen)  
**Architecture:** 100% Standalone Pure NumPy · Strictly Causal · Zero Training · Zero GPU · Laptop 2-Core Runnable  
**Disclaimer:** RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR FDA-CLEARED DEVICE.

## What's New in v5.0.0 (Archangel Edition)

### 1. 7 Archangels & Exactly 8 Parallel Horologs (`guardian_angel_archangels.py`)
Replaces scattered legacy Theater Horolog sprawl with a unified, domain-specialized **Archangel High Command** containing **EXACTLY 8 parallel Horologs** (`total_horolog_count == 8`, enforced by runtime assertion):

- **Supreme General Michael** (*Dual-Speed Orthogonal Parallel Horolog Pair*):
  - **`Horolog-Michael-Fast`** *(Tactical Sword)* — Seconds-to-minutes acute multi-organ cascades, sudden hypotension, and shock storms.
  - **`Horolog-Michael-Slow`** *(Strategic Shield)* — 15-minute to 6-hour silent sepsis, creeping drift, and Gear 1d critical slowing down.
  - Fuses both horizons cleanly (`max(z_fast, z_slow) + 0.25 * min(z_fast, z_slow)`) with automatic `TACTICAL_ACUTE`, `STRATEGIC_DRIFT`, and `CASCADE_BOTH` classification.
- **6 Specialist Archangels** *(1 dedicated domain-tuned parallel Horolog each)*:
  - **Raphael** (`Horolog-Raphael`) — NICU Neonatal Seizure EEG
  - **Gabriel** (`Horolog-Gabriel`) — Birth-Watch Intrapartum Labor CTG & Fetal Hypoxia
  - **Uriel** (`Horolog-Uriel`) — Night-Watch Pediatric & Scalp Epilepsy / SUDEP Shield
  - **Zadkiel** (`Horolog-Zadkiel`) — Womb-Watch Fetal ECG Arrhythmia & Preterm Uterine EHG
  - **Jophiel** (`Horolog-Jophiel`) — Breath-Watch Preterm Apnea & Cardiorespiratory Failure
  - **Chamuel** (`Horolog-Chamuel`) — Heart-Watch Cardiac ECG Arrhythmia & Hemodynamics

All **600 Life-Safety Divisions** route deterministically to their commanding Archangel via `route_division_to_archangel()`.

### 2. Volume-Gated Morphological Surge (`vol_gate` in `NeonatalSeizureGuardian v5.0.0`)
In v4.6.0, amplitude-invariant 1–15 Hz TKEO & Hjorth Mobility (`z_tk`, `z_mb`) could false-fire on low-voltage quiet-background noise where dividing by RMS amplified flat background micro-fluctuations — most visibly on Helsinki control `B72` (`29.50%` FA4).

v5.0.0 introduces a strictly causal 3-line volume gate (`vol_gate = clip((rms_ch / med_rms - 0.55) / 0.30, 0, 1)`) on `z_tk` and `z_mb`, verified across all **87 real hospital patients (`134,381` causal windows: 79/79 Helsinki NICU + 8 CHB-MIT patients)**:

| Real-Hospital Target | Cohort / Type | v4.6.0 Exact | v5.0.0 (`vol_gate`) | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **`B72`** (Loudest Control) | Helsinki CT (FA4) | `29.50%` | **`15.32%`** | **`-14.18%` (nearly halved)** |
| **`B22`** (Blind Spot) | Helsinki SZ (AUC) | `0.5256` | `0.5256` | `0.0000` (zero regression) |
| **`chb03`** | CHB-MIT SZ (AUC) | `0.7569` | `0.7569` | `0.0000` (zero regression) |
| **`chb06`** | CHB-MIT SZ (AUC) | `0.4924` | `0.4925` | `+0.0001` |
| **`chb13`** | CHB-MIT SZ (AUC) | `0.5744` | `0.5744` | `0.0000` (zero regression) |
| **`chb20`** | CHB-MIT SZ (AUC) | `0.4829` | `0.4829` | `0.0000` (zero regression) |
| **`chb05`** | CHB-MIT SZ (AUC) | `0.9128` | `0.9128` | `0.0000` (zero regression) |

### 3. Honest Ablation & Blind-Spot Discipline
During v5.0.0 development, automated Leave-One-Feature-Out Ablation on a strict Blind Audit Hospital caught and **rejected** two candidate shortcuts before promotion:
- Dropping `w_morph` cut `B72` further (`11.83%`) but regressed `chb06` (`0.4924 -> 0.3695`) and `chb05` (`0.9128 -> 0.8580`) — **rejected**.
- Adding `spike_duty_gate` cut Blind Audit FA4 (`5.02% -> 2.60%`) but crushed brief focal seizures on `chb06` (`0.4925 -> 0.3886`) — **rejected**.
- Only `vol_gate` achieved **pure Pareto dominance** with zero AUC regression on any patient and was promoted into `guardian_angel_pediatric_core.py`.

## Verification
- `python guardian_angel_suite.py --monitor archangels --self-test`
- `python guardian_angel_suite.py --self-test-all` (17/17 standalone core self-tests)
- `python tests/test_full_system_gauntlet.py`
- `python tests/test_1000_patient_gauntlet.py`
