# Guardian-Angel v4.3.0 Release Notes (2026-12-16)

**Authors:** Christopher Daniel Kelley & Soren (preserving Lumen's Tick-0 regressions in the verification floor)  
**Hard Rails:** 100% standalone pure NumPy, strictly causal (zero future lookahead), zero training / zero GPU, laptop-runnable on 2 CPU cores, **Research Prototype Only**.

---

## Highlights

1. **Symmetric Two-Sided Bandpass Purity Gate (`guardian_angel_pediatric_core.py`)**
   - Pairs our high-frequency broadband EMG gate (`15–30 Hz`) with a symmetric low-frequency sub-1 Hz sway gate (`0.25–0.75 Hz` vs `1.0–9.5 Hz` core), smoothly attenuating rocking/patting/electrode-sway leakage while preserving true cortical seizures.
2. **Complex Phase-Locked ECG Fundamental & Harmonic Rejection**
   - Adds complex cross-spectral EEG-to-ECG coherence plus fundamental/2nd-harmonic heart-rate frequency lock (`|dom_hz - k*ecg_hz| <= 0.26 Hz`), crushing single-electrode cardiac pulse artifacts (`B72` Crit `37.84% -> 0.73%`, **52× reduction**).
3. **Age-Aware Calm Occipital Alpha Guard**
   - Detects mature occipital (`O1`/`O2`) `7.5–11.5 Hz` posterior alpha during calm baseline for older pediatric patients while leaving neonates untouched.
4. **Full 100-Patient Real-Hospital Heaven Edition Benchmark (79/79 Helsinki NICU + 21/21 CHB-MIT, 143.39 hrs, 2,400 Live Angels in `308.0s` on 2 CPU Cores)**

| Real Hospital Cohort | Patients (SZ / CT) | Hours | Angel v4.3.0 Mean / Pooled AUC | BabyHorolog v4.3.0 Mean / Pooled AUC | SZ Caught ≥4z (TPR) | Controls FA ≥4z (Crit ≥6z) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Helsinki 59 Blind Cohort 3 | 59 (34 / 25) | 83.59 | **0.7925** / 0.6773 | **0.7905** / 0.6745 | 25/34 (26.6% / 25.7%) | 6.73% (**0.54%**) / 6.68% (**0.67%**) |
| **Helsinki All 79/79 (100%)** | **79 (46 / 33)** | **111.72** | **0.8077 / 0.7154** | **0.8062 / 0.7120** | **36/46 (28.0% / 27.1%)** | 5.24% (**0.41%**) / 5.34% (**0.53%**) |
| **CHB-MIT 21/21 Blind Pediatric** | **21 (21 / 0)** | **31.66** | 0.7376 / 0.7640 | **0.7456 / 0.7700** | **20/21 (67.1% / 64.8%)** | 35.97% (6.37%) / 32.73% (6.47%)* |
| **Grand Total (100 Patients)** | **100 (67 / 33)** | **143.39** | 0.7857 / 0.6385 | **0.7872** / 0.6367 | **56/67 (40.3% / 38.9%)** | 5.24% (**0.41%**) / 5.34% (**0.53%**) |

- **All-33 Helsinki Zero-Seizure Controls**: Median FA = **`0.59%`**, **`25/33`** controls `<= 2.0%` FA, **`26/33`** controls at **`0.00%` CRITICAL ≥ 6z** (mean Crit cut nearly **6×** from `2.35% -> 0.41%`).
- **Top Blind Seizure Patients**: Helsinki `B62` (`0.9947` / `0.9944`, `91.6%` recall), `B34` (`0.9919` / `0.9938`), `chb05` (`0.9769` / `0.9887`, `100%` recall), `B47` (`0.9765` / `0.9786`, `87.5%` recall), `chb04` (`0.9645` / `0.9634`).
- **Honest Failure Modes**: (a) Single-wire low-voltage cardiac bleed (`B72` dropped Crit `37.84% -> 0.73%`, though `FA@4z` remains `81.4%` due to sustained `2.5 Hz` pulse on `Fp1-F3` in a `2.5 uV` flat EEG); (b) Hardest seizure patients remain `chb06` (`0.4302`), `chb14` (`0.4611`), `B22` (`0.4788`), `chb13` (`0.5281`), `chb03` (`0.5490`); (c) `*`CHB-MIT older pediatric awake alpha still elevates interictal `≥ 4z` (`32.7–36.0%`) when run in neonatal mode.

### Verification Floor
- `python guardian_angel_suite.py --self-test-all`: **16/16 PASS** (including Lumen's two Tick-0 regressions).
- `python tests/test_full_system_gauntlet.py`: **7/7 suites / 8,242 checks PASS**.
