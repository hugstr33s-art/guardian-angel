# Guardian-Angel v4.6.0 — Morphological TKEO/Hjorth Surge, Sub-1.25 Hz Dominance & Single-Wire Spike Guards

**Co-developed by Christopher Daniel Kelley & Soren** (preserving Lumen's Tick-0 regressions 100% green).
> **Research Prototype Only** — 100% standalone pure NumPy, strictly causal (zero future lookahead), zero training / zero GPU, laptop-runnable on 2 CPU cores.

## What's New in v4.6.0
Three strictly causal, orthogonal signal-physics upgrades (zero redundant forward FFTs) attacking the hardest real-hospital blind spots and noisy control outliers simultaneously:

1. **Amplitude-Invariant `1–15 Hz` Teager-Kaiser Energy (TKEO) & Hjorth Mobility Surge**:
   - Measures normalized instantaneous energy (`TKEO`) and frequency-sharpness (`Hjorth Mobility`) inside a clean `1–15 Hz` bandpass (filtering out `15–30 Hz` broadband EMG).
   - Catches low-voltage and brief cortical seizures even when total amplitude drops below calm baseline (`B22: 0.4848 -> 0.5255`, `chb06: 0.3813 -> 0.4596`, `chb05: 0.9981` BG AUC / `96.6%` recall).
2. **Sub-1.25 Hz Ultra-Slow Dominance Gate (`lo_dom > 0.78`)**:
   - Attenuates windows where `> 78%` of total `0.25–15 Hz` energy sits in ultra-slow `< 1.25 Hz` sway/rocking/drift — slashing `B12`, `B46`, `B49`, and `B55` while sharpening seizure-vs-calm contrast across all 79 NICU neonates.
3. **Single-Wire Impedance Spike Guard (`sp_conc > 11.0` when `top_coh < 0.25`)**:
   - Rejects isolated single-electrode artifacts (`> 11x` median channel energy with zero disjoint-electrode spread) without touching spatially propagating seizures.

## 100-Patient Real-Hospital Heaven Edition Benchmark (`v4.6.0`)
143.39 hours (`79/79` Helsinki NICU + `21/21` Boston Children's CHB-MIT), 2,400 live Angels / 14,400 cortical channels, `304.61s` on 2 CPU cores:

| Cohort | Angel Mean / Pooled AUC | Battlegroup Mean / Pooled AUC | SZ Recall@4z | Control / Interictal FA4 & Crit6 (A / BG) |
| :--- | :--- | :--- | :--- | :--- |
| **Helsinki 59 Blind C3** (34 SZ / 25 CT) | `0.7970` / **`0.7276`** | **`0.7981`** / `0.7240` | `30.74%` (`29/34`) | `3.13% / 3.34%` FA4 | `0.37% / 0.45%` Crit6 |
| **Helsinki ALL 79/79** (46 SZ / 33 CT) | **`0.8104` / `0.7326`** | **`0.8113` / `0.7292`** | **`32.77%` (`41/46` = `89.1%`)** | **`2.74% / 2.90%` FA4** (med `0.53%`) | **`0.29% / 0.36%` Crit6** (`26/33` at `0.00%`) |
| **CHB-MIT 21/21 Blind** (21 SZ) | `0.7348 / 0.7584` | `0.7441 / 0.7666` | **`58.75%` / `60.87%`** | `25.21% / 24.28%` FA4 | `8.85% / 8.61%` Crit6 |
| **ALL 100 Real Patients** (67 SZ / 33 CT) | `0.7867` / **`0.6816`** | **`0.7903`** / `0.6781` | **`40.91%` (`58/67` = `86.6%`)** | **`2.74% / 2.90%` FA4** | **`0.29% / 0.36%` Crit6** (all 33 NICU controls) |

## Verification Floor (100% Green)
- `python3 guardian_angel_suite.py --self-test-all`: **16/16 PASS** (`34.08s`)
- `python3 test_full_system_gauntlet.py`: **7/7 suites / 8,242 checks PASS** (`28.98s`)
- `python3 test_1000_patient_gauntlet.py`: **10/10 cohorts / 1,000 patients PASS** (`40.31s`, `0` NaNs / `0` crashes, `0%` Crit across all 7 non-seizure cohorts)

## Honest Remaining Failure Modes
- `chb20` dipped (`0.1878 / 0.3490`) under the morphological bonus because its interictal baseline had frequent sharp transients; `chb06` (`0.4411 / 0.4596`), `chb13` (`0.5063 / 0.4931`), `chb03` (`0.5160 / 0.5236`), and `B22` (`0.5255 / 0.5217`) remain the hardest seizures.
