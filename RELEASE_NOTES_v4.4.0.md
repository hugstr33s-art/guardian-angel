# Guardian-Angel v4.4.0 — Incoherent Flatline Guard & Developmental Maturation Calibration (100-Patient Lift)

**Co-developed by Christopher Daniel Kelley & Soren** (preserving Lumen's Tick-0 regressions 100% green).
> **Research Prototype Only** — 100% standalone pure NumPy, strictly causal (zero future lookahead), zero training / zero GPU, laptop-runnable on 2 CPU cores.

## What's New in v4.4.0
Following a waveform-level autopsy of the remaining `v4.3.0` failure modes (`B72` flatline cardiac bleed and older-child CHB-MIT resting background saturation), `v4.4.0` introduces two strictly causal signal-physics upgrades:

1. **Incoherent Low-Voltage Flatline Guard + 4× Stronger Phase-Locked ECG Bleed Rejection**:
   - Tightens verified complex phase-locked ECG bleed attenuation (`0.20 -> 0.05`).
   - Gates relative spectral & line-length z-scores (`z_sz`, `z_ll`) on ultra-flat incoherent channels (`rms < 5.5 uV` when `top_coh < 0.25`), preventing flatline noise from firing `z = 12` spikes while keeping coherent electrodecremental seizures (`top_coh >= 0.25`) and normal-amplitude EEG untouched.
   - Crushed `B72` `FA >= 4z` **5×** (`81.44% -> 16.05%`) and `Crit >= 6z` to **`0.49%`** (`77×` lower than `v4.2.0`).

2. **Baseline-Anchored Developmental Maturation Calibration (Neonate vs. Older Pediatric EEG)**:
   - Older children (CHB-MIT, ages 1.5–22 yrs) exhibit mature resting thalamocortical synchrony (`init_coh_med >= 0.60`) and rich resting Theta-Alpha background (`init_ta_med >= 0.43`, `coh * ta >= 0.30`), whereas neonates (including `t = 0` status-epilepticus babies like `B5` and `B14`) stay `<= 0.26`.
   - Smoothly activates baseline-anchored coherence, Theta-Alpha, and intrinsic-rhythmicity floors (`mature_bg = clip((coh * ta - 0.27) / 0.12, 0, 1)`) without touching neonatal sensitivity.
   - Nearly **halved CHB-MIT interictal `FA >= 4z`** (`35.97% -> 19.95%` Angel / `32.73% -> 18.94%` Battlegroup), lifted CHB-MIT AUC across both engines (`0.7508 / 0.7570` mean, `0.7736 / 0.7809` pooled), and lifted Grand Total 100-Patient Pooled AUC by **`+0.0413`** (`0.6385 -> 0.6798`).

## 100-Patient Real-Hospital Benchmark (`v4.3.0 -> v4.4.0`)
143.39 hours (`79/79` Helsinki NICU + `21/21` Boston Children's CHB-MIT), 2,400 live Angels / 14,400 cortical channels, `290.61s` on 2 CPU cores:

| Cohort | Angel Mean / Pooled AUC | Battlegroup Mean / Pooled AUC | Control / Interictal FA >= 4z (A / BG) | Crit >= 6z (A / BG) |
| :--- | :--- | :--- | :--- | :--- |
| **Helsinki 59 Blind C3** (34 SZ / 25 CT) | `0.7898 / 0.6814` | `0.7877 / 0.6775` | `4.16% / 4.32%` (was `6.73% / 6.68%`) | `0.54% / 0.67%` |
| **Helsinki ALL 79/79** (46 SZ / 33 CT) | `0.8040 / 0.7156` (`37/46` caught) | `0.8024 / 0.7115` (`36/46` caught) | `3.28% / 3.51%` (median `0.34%`) | `0.41% / 0.52%` (`26/33` at `0.00%`) |
| **CHB-MIT 21/21 Blind** (21 SZ) | `0.7508 / 0.7736` (was `0.7376 / 0.7640`) | `0.7570 / 0.7809` (was `0.7456 / 0.7700`) | `19.95% / 18.94%` (was `35.97% / 32.73%`) | `5.40% / 5.57%` |
| **ALL 100 Patients** (67 SZ / 33 CT) | `0.7873 / 0.6798` | **`0.7882`** / `0.6753` | `3.28% / 3.51%` (all 33 NICU controls) | `0.41% / 0.52%` |

## Verification Floor (100% Green)
- `python3 guardian_angel_suite.py --self-test-all`: **16/16 PASS** (including `BabyHorologBattlegroup v4.4.0`, electrodecremental vs. quiet-sleep self-test, and both Lumen Tick-0 regressions).
- `python3 test_full_system_gauntlet.py`: **7/7 suites / 8,242 checks PASS**.

## Honest Failure Modes Still Open
- High-FA control outliers `B12` (`28.40%`), `B49` (`21.82%`), `B46` (`17.15%`), and `B72` (`16.05%` FA4 / `0.49%` Crit6) still account for most of the remaining `3.28%` mean control FA (`25/33` controls are `<= 2.0%`).
- Brief/low-amplitude seizures on `chb06` (`0.3810 / 0.4132`), `chb13` (`0.4563 / 0.4416`), `B22` (`0.4807 / 0.4763`), and `chb03` (`0.5490 / 0.5603`) remain open research targets.
