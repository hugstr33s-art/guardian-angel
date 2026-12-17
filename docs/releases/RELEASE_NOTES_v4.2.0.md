# Guardian-Angel v4.2.0 Release Notes (2026-12-16)

**Authors:** Christopher Daniel Kelley & Soren (preserving Lumen's Tick-0 regressions in the verification floor)  
**Hard Rails:** 100% standalone pure NumPy, strictly causal (zero future lookahead), zero training / zero GPU, laptop-runnable on 2 CPU cores, **Research Prototype Only**.

---

## Highlights

1. **Theta-Alpha (3.0–9.5 Hz) + Sustained-Discharge Escalation (`NeonatalSeizureGuardian v4.2.0` & `BabyHorologBattlegroup v4.2.0`)**
   - Adds a strictly causal, coherence-gated Theta-Alpha (`3.0–9.5 Hz`) bonus and an ACNS-inspired `>= 32s` (`>= 8` consecutive 4s windows) sustained-discharge escalator that separates sustained cortical seizures from brief control arousals and slow quiet-sleep delta.
   - **20-Baby Helsinki NICU Reference Audit (`v4.1.0 -> v4.2.0` Angel)**: Mean AUC `0.8259 -> 0.8350`, Pooled AUC `0.7802 -> 0.7947`, Seizure Recall `TPR@4z: 27.23% -> 36.38%` (`+9.15%`; Blind `B15: 1.6% -> 7.5%`, `B4: 0.9% -> 5.6%`, `B9: 10.0% -> 48.4%`, `B7: 27.3% -> 68.0%`) at **`0.89%` FA ≥ 4z** and **`0.00%` false CRITICALs** across all 8 reference controls.
2. **Hospital EDF Hardening (`guardian_angel_io.py` & `guardian_angel_pediatric_core.py`)**
   - Added odd-byte trailing-payload guard in `load_edf()` (fixes real-world hospital EDFs with 1 stray trailing byte).
   - Added automatic pre-bipolar EDF detection in `NeonatalSeizureGuardian._build_bipolar_pairs()` so both monopolar hospital EDFs (Helsinki NICU) and pre-bipolar EDFs (Boston Children's CHB-MIT) work out of the box without double-subtraction.
3. **100-Patient Real-Hospital Heaven Edition Benchmark (143.39 hrs, 2,400 Live Angels / 14,400 Cortical Channels, 312.8s on 2 CPU Cores)**

| Cohort (Real Hospital EEG) | Patients (SZ / CT) | Hours | Angel v4.2.0 Mean / Pooled AUC | BabyHorolog v4.2.0 Mean / Pooled AUC | SZ Caught ≥4z (TPR) | Controls / Non-SZ FA ≥4z (Crit ≥6z) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Helsinki 59 Blind Cohort 3 | 59 (34 / 25) | 83.59 | 0.7650 / 0.6548 | 0.7594 / 0.6492 | 26/34 (25.4% / 24.7%) | 8.51% (3.10%) / 8.44% (3.96%) |
| **Helsinki All 79/79 (100%)** | **79 (46 / 33)** | **111.72** | **0.7833 / 0.6954** | **0.7786 / 0.6884** | **37/46 (28.3% / 27.2%)** | 6.66% (2.35%) / 6.72% (3.01%) |
| **CHB-MIT 21/21 Blind Pediatric** | **21 (21 / 0)** | **31.66** | 0.7383 / 0.7637 | **0.7436 / 0.7695** | **20/21 (66.8% / 65.7%)** | 37.27% (6.53%) / 33.66% (6.63%)* |
| **Grand Total (100 Patients)** | **100 (67 / 33)** | **143.39** | **0.7692 / 0.6286** | **0.7676 / 0.6244** | **57/67 (40.4% / 39.3%)** | **6.66% (2.35%) / 6.72% (3.01%)** |

- **Top Blind Seizure Patients**: Helsinki Blind `B62` (`0.9931` Angel / `0.9919` BG), `B34` (`0.9842` / `0.9858`), `chb05` (`0.9769` / `0.9886`, `100%` recall), `B36` (`0.9664` / `0.9839`), `chb04` (`0.9607` / `0.9595`).
- **Honest Failure Modes**: (a) Hardest seizure patients: Helsinki `B22` (`0.4201`), `B68` (`0.4291`), `chb06` (`0.4301`), `chb03` (`0.4674`); (b) On the 25 unseen Cohort 3 zero-seizure controls, non-seizure rhythmic artifacts raised control FA to `8.51%` (`6.66%` across all 33 Helsinki controls); (c) `*`In older CHB-MIT children, mature awake posterior alpha (`8–12 Hz`) overlaps the neonatal `0.75–9.5 Hz` seizure band, elevating interictal `≥ 4z` until an age-aware posterior-alpha filter is added.

### Verification Floor
- `python guardian_angel_suite.py --self-test-all`: **16/16 PASS** (including `BabyHorologBattlegroup`, electrodecremental vs. quiet-sleep test, and Lumen's two Tick-0 regressions).
- `python tests/test_full_system_gauntlet.py`: **7/7 suites / 8,242 checks PASS**.
