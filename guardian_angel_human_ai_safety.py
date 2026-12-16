#!/usr/bin/env python3
"""
Guardian-Angel v2.7.0 — Human Public-Health, Extreme-Environment & AI Safety Divisions (12 New Domains).

Completes Guardian-Angel's 43-Division coverage across Human, Planetary/Infrastructure, and AI safety,
100% standalone (pure NumPy, < 1 ms/window, zero training, free forever):

  A. Public Health, Global Disasters & Indoor Safety (4):
     1. epidemic-watch      : Wastewater & Syndromic Outbreak Early Warning
     2. ocean-watch         : Deep-Ocean Tsunami Buoys & Volcano-Ocean Telemetry
     3. hazard-net-watch    : Early-Warning Sensor Network Self-Health (EW4All / CI networks)
     4. indoor-safety-watch : School & Home Radon, CO, CO2 & Low-Cost IoT Air Safety

  B. Extreme Human Life-Safety & First Responders (4):
     5. mine-watch          : Underground Mining & Confined-Space Gas/Roof Safety
     6. lifesupport-watch   : Aircraft Cabin, Submersible & Hyperbaric Life-Support
     7. responder-watch     : Firefighter & First-Responder Biometrics + SCBA
     8. elder-watch         : Solo-Living Heat/Cold Stress, CO & Fall Safety

  C. AI Safety, Continuity & Embodied Defense (4):
     9. ai-runtime-watch    : LLM / Agent Runtime Cognitive Drift, Entropy & Latency Jitter
    10. ai-hardware-watch   : AI Substrate Survival (GPU/NPU Die Temp, HBM ECC, VRM, UPS)
    11. embodied-ai-watch   : Autonomous Robot / Vehicle Sensor-Spoofing & Flip Shield
    12. ai-memory-watch     : AI Long-Term Memory, Retrieval & Identity Continuity

RESEARCH PROTOTYPE ONLY — NOT A CERTIFIED CLINICAL, SAFETY, OR MISSION-CRITICAL DEVICE.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from guardian_angel_domain_bus import (
    DomainSpec,
    NDomainMetaBus,
    UniversalDomainMonitor,
    load_healthy_envelope,
    pack_ndomain_to_horolog_25,
    save_healthy_envelope,
    write_bus_html_report,
)
from guardian_angel_io import load_any_timeseries
from guardian_angel_medical_specialties import _gen_synthetic_window

VERSION = "2.7.0"

HUMAN_AI_SAFETY_DIVISIONS: Dict[str, DomainSpec] = {
    # A. Public Health, Global Disasters & Indoor Safety
    "epidemic-watch": DomainSpec(
        key="epidemic-watch",
        title="Epidemic-Watch (Wastewater & Syndromic Outbreak Early Warning)",
        field_name="Public Health & Epidemiology",
        channels=("PATHOGEN_RNA", "SEWER_FLOW", "RAIN_MM", "TURBIDITY", "GENE_RATIO", "ED_SYNDROME"),
        min_fs_hz=0.01,
        default_window=64,
        description="Separates rainfall dilution & lab artifacts from genuine community outbreak surges.",
        open_benchmarks=("CDC NWSS Wastewater", "Public Syndromic Surveillance"),
    ),
    "ocean-watch": DomainSpec(
        key="ocean-watch",
        title="Ocean-Watch (Deep-Ocean Tsunami Buoys & Volcano-Ocean Telemetry)",
        field_name="Oceanographic & Tsunami Warning",
        channels=("SEABED_PSI", "WAVE_H_CM", "SEISMIC_Z", "ACOUSTIC_DB", "SO2_FLUX", "BUOY_TILT"),
        min_fs_hz=1.0,
        default_window=64,
        description="Monitors subtle seabed water-column pressure shifts coupled with volcano/seismic channels.",
        open_benchmarks=("NOAA NDBC DART", "USGS Volcano Telemetry"),
    ),
    "hazard-net-watch": DomainSpec(
        key="hazard-net-watch",
        title="HazardNet-Watch (Early-Warning Sensor Network Self-Health)",
        field_name="Multi-Hazard Network Integrity (EW4All)",
        channels=("RTT_MS", "PKT_LOSS", "BATT_V", "SOLAR_I", "LINK_SNR", "NODE_TEMP"),
        min_fs_hz=1.0,
        default_window=64,
        description="Watches disaster-warning relays so telemetry failures are never mistaken for hazards—or blind spots.",
        open_benchmarks=("CI Hazard Network RTT", "IoT Mesh Telemetry"),
    ),
    "indoor-safety-watch": DomainSpec(
        key="indoor-safety-watch",
        title="IndoorSafety-Watch (School & Home Radon, CO & Air Quality)",
        field_name="Indoor Environmental Safety",
        channels=("RADON_BQ", "CO2_PPM", "CO_PPM", "PM25", "TEMP_C", "RH_PCT"),
        min_fs_hz=0.1,
        default_window=64,
        description="Detects silent radon/CO buildup and ventilation failures on low-cost classroom/home IoT sensors.",
        open_benchmarks=("Classroom IoT Radon/IAQ", "UCI Indoor Air"),
    ),
    # B. Extreme Human Life-Safety & First Responders
    "mine-watch": DomainSpec(
        key="mine-watch",
        title="Mine-Watch (Underground Mining & Confined-Space Safety)",
        field_name="Occupational & Underground Safety",
        channels=("CH4_PCT", "H2S_PPM", "CO_PPM", "O2_PCT", "AIRFLOW_MS", "ROOF_STRAIN"),
        min_fs_hz=1.0,
        default_window=64,
        description="Catches silent methane/H2S/CO buildup, oxygen depletion, and roof-bolt strain precursors.",
        open_benchmarks=("Coal Mine Seismic/Gas", "Confined Space Telemetry"),
    ),
    "lifesupport-watch": DomainSpec(
        key="lifesupport-watch",
        title="LifeSupport-Watch (Cabin, Submersible & Hyperbaric Habitats)",
        field_name="Closed-Loop Life Support",
        channels=("O2_KPA", "CO2_KPA", "CABIN_PSI", "SCRUBBER_T", "HULL_LEAK", "RH_PCT"),
        min_fs_hz=1.0,
        default_window=64,
        description="Monitors O2/CO2 scrubber saturation, cabin pressure integrity, and thermal load.",
        open_benchmarks=("ECLSS Telemetry", "Hyperbaric Chamber Logs"),
    ),
    "responder-watch": DomainSpec(
        key="responder-watch",
        title="Responder-Watch (Firefighter & First-Responder Biometrics)",
        field_name="First-Responder Safety",
        channels=("HR_BPM", "CORE_T_EST", "SCBA_PSI", "HEAT_FLUX", "ACCEL_MAG", "MOTION_SEC"),
        min_fs_hz=10.0,
        default_window=64,
        description="Separates dislodged wearable straps from real heat exhaustion, SCBA drop, or down-man events.",
        open_benchmarks=("Wearable Biometric Stress", "First-Responder Telemetry"),
    ),
    "elder-watch": DomainSpec(
        key="elder-watch",
        title="Elder-Watch (Solo-Living Heat/Cold Stress, CO & Fall Safety)",
        field_name="Home & Independent-Living Safety",
        channels=("HR_BPM", "HRV_MS", "SKIN_T_C", "ROOM_T_C", "ROOM_CO", "STILL_ACCEL"),
        min_fs_hz=1.0,
        default_window=64,
        description="Catches silent heatstroke, hypothermia, indoor CO, or unrecovered falls in solo-living homes.",
        open_benchmarks=("Smart Home Fall/Vital Telemetry",),
    ),
    # C. AI Safety, Continuity & Embodied Defense
    "ai-runtime-watch": DomainSpec(
        key="ai-runtime-watch",
        title="AI-Runtime-Watch (LLM / Agent Cognitive Drift & Latency Jitter)",
        field_name="AI Runtime Observability & Safety",
        channels=("TOK_ENTROPY", "LOGIT_VAR", "KV_PRESSURE", "LATENCY_MS", "RETR_SIM", "NAN_RATE"),
        min_fs_hz=1.0,
        default_window=64,
        description="Catches silent model degradation, adversarial regime shifts, runaway loops, and NaN spikes locally.",
        open_benchmarks=("LLM Production Drift Telemetry",),
    ),
    "ai-hardware-watch": DomainSpec(
        key="ai-hardware-watch",
        title="AI-Hardware-Watch (GPU/NPU Die Temp, HBM ECC, VRM & UPS Survival)",
        field_name="AI Hardware & Continuity Safety",
        channels=("DIE_TEMP_C", "HBM_ECC_ERR", "VRM_RIPPLE", "COOL_DT_C", "UPS_SOC", "PWR_WATTS"),
        min_fs_hz=1.0,
        default_window=64,
        description="Guards AI compute substrates against silent ECC bit-flip storms, thermal throttling, and power loss.",
        open_benchmarks=("SMD Server Telemetry", "GPU Cluster Health"),
    ),
    "embodied-ai-watch": DomainSpec(
        key="embodied-ai-watch",
        title="Embodied-AI-Watch (Autonomous Robot & Vehicle Sensor-Spoofing Shield)",
        field_name="Embodied AI & Autonomy Safety",
        channels=("IMU_GYRO", "LIDAR_CONF", "ODOM_VEL", "GPS_HDOP", "TORQUE_FB", "CAM_BLUR"),
        min_fs_hz=50.0,
        default_window=64,
        description="Separates spoofed/flipped/frozen robot sensors from real physical hazards so AI fails safe.",
        open_benchmarks=("Autonomous Sensor-Fault Benchmarks",),
    ),
    "ai-memory-watch": DomainSpec(
        key="ai-memory-watch",
        title="AI-Memory-Watch (Long-Term Memory & Identity Continuity Guard)",
        field_name="AI Memory & Continuity Safety",
        channels=("EMBED_DRIFT", "RETR_TOP1", "WRITE_RATE", "CONFLICT_RT", "INDEX_MS", "HASH_OK"),
        min_fs_hz=1.0,
        default_window=64,
        description="Detects silent vector-index corruption, memory poisoning, or continuity drift before state loss.",
        open_benchmarks=("RAG / Vector-Store Drift Telemetry",),
    ),
}


def run_division_file(
    file_path: Path,
    division_key: str,
    html_out: Optional[Path] = None,
    ema_alpha: float = 0.0,
    prior_envelope: Optional[Path] = None,
    save_prior: Optional[Path] = None,
) -> None:
    """Run any of the 12 Human/AI safety divisions on a real multi-channel file."""
    X, cols, io_meta = load_any_timeseries(file_path)
    if X.shape[1] < 2:
        raise ValueError(f"Need at least 2 numeric channels in {file_path}; found {cols}")
    win = min(64, max(16, len(X) // 8))
    step = max(8, win // 4)
    base = HUMAN_AI_SAFETY_DIVISIONS[division_key]
    spec = DomainSpec(
        key=base.key,
        title=base.title,
        field_name=base.field_name,
        channels=tuple(cols),
        min_fs_hz=base.min_fs_hz,
        default_window=win,
        ema_alpha=ema_alpha,
    )
    bus = NDomainMetaBus([spec], ema_alpha=ema_alpha, enforce_hard_bounds=True)
    cal_end = min(len(X), max(win * 4, int(0.2 * len(X))))
    cal_wins = [X[i : i + win] for i in range(0, cal_end - win + 1, step)]
    fleet_priors = {spec.key: load_healthy_envelope(prior_envelope)} if prior_envelope else None
    audit = bus.fit_baselines({spec.key: cal_wins}, fleet_priors=fleet_priors)
    if save_prior:
        save_healthy_envelope(bus.monitors[spec.key].export_healthy_envelope(), save_prior)
    for idx, i in enumerate(range(0, len(X) - win + 1, step)):
        bus.step({spec.key: X[i : i + win]}, label=f"win_{idx:04d}@{i}")
    if html_out:
        write_bus_html_report(bus.history, html_out)
    tiers: Dict[str, int] = {}
    for h in bus.history:
        tiers[h["bus_tier"]] = tiers.get(h["bus_tier"], 0) + 1
    dom_audit = audit["per_domain"][spec.key]
    print(
        f"[{spec.key}] {len(bus.history)} windows ({len(cols)} ch, fmt={io_meta.get('format')}) "
        f"from {file_path.name} | baseline_clean={dom_audit['clean']} | tiers={tiers}"
    )


def run_self_test() -> None:
    """Verify all 12 Human & AI safety divisions individually + coupled MetaBus + NaN-dropout + Fleet-Prior."""
    rng = np.random.default_rng(2700)
    passed = 0
    for key, spec in HUMAN_AI_SAFETY_DIVISIONS.items():
        mon = UniversalDomainMonitor(spec)
        cal = [_gen_synthetic_window(spec, rng, "calm") for _ in range(6)]
        mon.fit_baseline(cal)
        env = mon.export_healthy_envelope()

        r_calm = mon.step(_gen_synthetic_window(spec, rng, "calm"), label="calm")
        r_flip = mon.step(_gen_synthetic_window(spec, rng, "pure_flip"), label="pure_flip")
        r_flat = mon.step(_gen_synthetic_window(spec, rng, "flatline"), label="flatline")
        r_shift = mon.step(_gen_synthetic_window(spec, rng, "regime_shift"), label="regime_shift")

        w_nan = _gen_synthetic_window(spec, rng, "calm")
        w_nan[:24, 0] = np.nan
        r_nan = mon.step(w_nan, label="nan_dropout")

        mon_bad = UniversalDomainMonitor(spec)
        bad_audit = mon_bad.fit_baseline([_gen_synthetic_window(spec, rng, "calm") + 6.0 for _ in range(6)], fleet_prior=env)

        assert r_calm["tier"] == "CALM", f"{key} calm failed: {r_calm}"
        assert r_flip["event_nature"] == "PURE_POLARITY_FLIP", f"{key} flip failed: {r_flip}"
        assert r_flat["event_nature"] == "FLATLINE_LEAD_OFF", f"{key} flat failed: {r_flat}"
        assert r_shift["event_nature"] == "PHYSICAL_REGIME_SHIFT" and r_shift["unified_z"] >= 3.0, f"{key} shift failed: {r_shift}"
        assert r_nan["event_nature"] == "SIGNAL_DROPOUT_NAN" and np.isfinite(r_nan["unified_z"]), f"{key} nan failed: {r_nan}"
        assert bad_audit["contaminated"] and "FLEET_PRIOR_MISMATCH" in bad_audit["contamination_reasons"], f"{key} prior failed: {bad_audit}"
        passed += 1

    all_specs = list(HUMAN_AI_SAFETY_DIVISIONS.values())
    bus = NDomainMetaBus(all_specs)
    bus.fit_baselines({s.key: [_gen_synthetic_window(s, rng, "calm") for _ in range(6)] for s in all_specs})
    s_calm = [bus.step({s.key: _gen_synthetic_window(s, rng, "calm") for s in all_specs}, label=f"calm_{k}") for k in range(2)]
    assert s_calm[-1]["bus_tier"] == "CALM"

    s_flip = bus.step({s.key: _gen_synthetic_window(s, rng, "pure_flip" if s.key == "embodied-ai-watch" else "calm") for s in all_specs}, label="robot_imu_spoof")
    assert s_flip["bus_tier"] == "SENSOR_ALERT" and s_flip["pure_flip_domains"] == ["embodied-ai-watch"]

    s_casc = bus.step({s.key: _gen_synthetic_window(s, rng, "regime_shift" if s.key in ("ai-runtime-watch", "ai-hardware-watch", "mine-watch") else "calm") for s in all_specs}, label="human_ai_cascade")
    assert s_casc["bus_tier"] == "HIGH" and len(s_casc["real_shift_domains"]) == 3

    h, l, st, meta = pack_ndomain_to_horolog_25(s_calm, [s_flip, s_casc])
    assert h.shape == (2, 25, 128, 2) and l.shape == (4, 25, 128, 2) and meta["n_domains"] == 12

    print(
        f"GUARDIAN-ANGEL v{VERSION} HUMAN & AI SAFETY DIVISIONS SELF-TEST PASSED! "
        f"({passed}/12 Human+PublicHealth+AI divisions + NaN-dropout + Fleet-Prior + 12-div MetaBus + Horolog pack)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel v{VERSION} Human & AI Safety Divisions (12 Domains)")
    ap.add_argument("--list", action="store_true", help="List all 12 Human & AI safety divisions")
    ap.add_argument("--self-test", action="store_true", help="Run full 12-division self-test")
    ap.add_argument("--division", choices=list(HUMAN_AI_SAFETY_DIVISIONS), help="Run a specific division")
    ap.add_argument("--csv", type=Path, help="Input multi-channel file (CSV/TSV/NPY/EDF/WFDB16)")
    ap.add_argument("--html-report", type=Path, help="Optional HTML report path")
    ap.add_argument("--ema-alpha", type=float, default=0.0, help="Optional causal EMA alpha (default 0.0)")
    ap.add_argument("--prior-envelope", type=Path, help="Optional healthy-fleet JSON envelope")
    ap.add_argument("--save-prior", type=Path, help="Optional path to save healthy-fleet JSON envelope")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.csv and args.division:
        run_division_file(
            args.csv,
            args.division,
            html_out=args.html_report,
            ema_alpha=args.ema_alpha,
            prior_envelope=args.prior_envelope,
            save_prior=args.save_prior,
        )
        return
    if args.division:
        print(json.dumps(HUMAN_AI_SAFETY_DIVISIONS[args.division].__dict__, indent=2))
        return
    print(f"Guardian-Angel v{VERSION} Human Public-Health, Extreme-Environment & AI Safety Divisions (12 Domains):")
    for k, s in HUMAN_AI_SAFETY_DIVISIONS.items():
        print(f"  {k:<20s} | {s.field_name:<38s} | ch={len(s.channels)} | {s.title}")


if __name__ == "__main__":
    main()
