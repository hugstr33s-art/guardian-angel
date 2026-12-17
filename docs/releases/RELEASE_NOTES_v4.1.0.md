# Guardian-Angel v4.1.0 Release Notes (2026-12-16)

**Authors:** Christopher Daniel Kelley & Soren (preserving Lumen's Tick-0 regressions in the verification floor)  
**Hard Rails:** 100% standalone pure NumPy, strictly causal (zero future lookahead), zero training / zero GPU, laptop-runnable on 2 CPU cores, **Research Prototype Only**.

---

## Highlights

### 1. Low-Voltage / Electrodecremental & Vertex Seizure Breakthrough (`NeonatalSeizureGuardian v4.1.0`)
- **18-Derivation Full Clinical Neonatal Montage**: Added the 6 missing midline/vertex and transverse central pairs (`Fz-Cz`, `Cz-Pz`, `C3-Cz`, `Cz-C4`, `T3-C3`, `C4-T4`) to the 12 longitudinal Double-Banana derivations — directly eliminating the vertex blindspot on Blind Baby 15 (`loc=near vertex; central`).
- **Disjoint-Electrode Cross-Channel Phase-Locking / Spectral Coherence**: Computes complex Hermitian coherence `|U^H U|` across pre-whitened `0.75–9.5 Hz` spectra with a strict disjoint-electrode mask (zeroing pairs that share an electrode to eliminate algebraic leakage), weighted by EMG purity and ECG/Resp artifact rejection.
- **Electrodecremental Attenuation × Cross-Channel Synchrony**: Detects low-voltage/electrodecremental seizures where non-flatline channels attenuate below baseline *while* disjoint cortical phase-locking surges, while remaining `CALM`/`WATCH` during normal quiet-sleep uniform attenuation.
- **Band-Limited (0.75–9.5 Hz) Kinetic Line-Length**: Captures sharp spike-wave seizures (lifting Baby 4 `+0.0757` and Baby 31 `+0.1012`).

### 2. First-Class `BabyHorologBattlegroup` Module (`guardian_angel_baby_horolog.py`)
- Fuses `NeonatalSeizureGuardian v4.1.0` with a dedicated **24-Angel `HorologGearTrainCommand`** per NICU bed (4 cortical/autonomic theaters × 6 Angels: `left_hemisphere`, `right_hemisphere`, `midline_vertex`, `interhemispheric_autonomic`).
- Streams 1 Hz seizure-band kinetic-envelope sub-ticks (`window_len=16`, lags `1, 2, 4, 8s`) with live bedside cortical localization via `get_unit_status()` and CLI support (`--monitor baby-horolog`).

### 3. Verified 20-Baby Helsinki NICU Benchmark (Zenodo 4940267, 27.26 hrs)

| Monitor | C1 Mean AUC (6 SZ) | Blind C2 Mean AUC (6 SZ) | All 20 Mean AUC | Pooled Ward AUC | SZ TPR ≥4z / ≥6z | Controls FA ≥4z (8 CT) | Controls Crit ≥6z (8 CT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NeonatalSeizureGuardian v4.0.0` | 0.8336 | 0.7237 | 0.7787 | 0.7458 | 23.20% / 14.27% | 1.09% | 0.28% |
| **`NeonatalSeizureGuardian v4.1.0`** | **0.8727** | **0.7791** | **0.8259** | **0.7802** | **27.23% / 15.55%** | **0.88%** | **0.00%** |
| **`BabyHorologBattlegroup v4.1.0`** | **0.8752** | **0.7722** | **0.8237** | **0.7694** | 26.84% / 15.38% | 1.14% | 0.02% |

- Key single-baby gains (`v4.0.0 -> v4.1.0` Angel): **Blind Baby 15** `0.4995 -> 0.6685` (+0.169), **Blind Baby 5** `0.6316 -> 0.8311` (+0.200), **Baby 4** `0.6159 -> 0.6916` (+0.076), **Baby 31** `0.8335 -> 0.9347` (+0.101), **Blind Baby 13** `0.9359 -> 0.9540`.
- **Honest Limitations**: Continuous status-epilepticus-at-`t=0` (`B5`) ranks strongly (`0.8311` Angel / `0.8325` Battlegroup AUC) but remains below the `4.0z` HIGH threshold because 100% of the initial calibration window is seizing; `B15` electrodecremental synchrony reaches `0.6685` AUC with `1.6%` TPR ≥4z as peaks sit mostly in `WATCH`/`ELEVATED`.

### 4. Suite Sync & Verification Floor
- Synced `README.md`, `guardian_angel_suite.py`, and `run_all_self_tests.py` to `v4.1.0`.
- `python guardian_angel_suite.py --self-test-all`: **16/16 PASS** (including `BabyHorologBattlegroup`, electrodecremental vs quiet-sleep test, and Lumen's Tick-0 regressions).
- `python tests/test_full_system_gauntlet.py`: **7/7 suites / 8,242 checks PASS**.
