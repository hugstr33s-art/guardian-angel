#!/usr/bin/env python3
"""
Guardian-Angel v2.6.0 — Universal Physical & Life-Safety Sensor Divisions (14 Non-Medical Domains + Any-File Loader).

Extends Guardian-Angel beyond medicine to every physical sensor system that indirectly protects lives,
100% standalone (pure NumPy, < 1 ms/window) on the Universal N-Domain Bus:
   1. industrial-watch : Rotating Machinery, Pumps, Turbines & Bearings (SKAB-ready)
   2. grid-watch       : Power Grids, Substations & Inverters (3-phase V/I, freq, temp)
   3. battery-watch    : EV & Stationary Battery Packs (cell V, pack I, thermal runaway precursors)
   4. aero-watch       : Aerospace, Drones & Marine Telemetry (IMU, rotors, airspeed, attitude)
   5. structural-watch : Civil & Structural Health (bridges, dams, wind turbines — strain & accel)
   6. seismic-watch    : Seismic, Geophysics & Crustal Deformation (geophones, pressure, conductivity)
   7. robotics-watch   : Robotics & Actuators (joint torque, encoder phase, motor current, temp)
   8. datacenter-watch : Data Center & Server Thermal/Power (CPU/GPU temp, fan RPM, rail V/I, PDU)
   9. water-watch      : Drinking Water, Pipelines & Chemical Safety (pH, turbidity, chlorine, pressure)
  10. wildfire-watch   : Wildfire Ignition, Air Quality & Hazmat Gas (PM2.5, CO, VOC, NO2, temp, RH)
  11. rail-watch       : Rail Hotbox, Axle Bearing & Transit Safety (bearing temp, axle accel, brake PSI)
  12. hydro-watch      : Flash Flood, Levee & Landslide Early Warning (river stage, pore pressure, tilt)
  13. coldchain-watch  : Vaccine, Blood Bank & Food Cold-Chain Integrity (probes, ambient, compressor)
  14. plant-watch      : Boiler, Pressure Vessel & Thermal Plant Safety (coolant flow, pressure, vib)
  + Zero-Config Any-Sensor File mode (`--csv <file.csv|.tsv|.npy|.edf|.hea>`) + Fleet-Prior Envelope JSON.

RESEARCH PROTOTYPE ONLY — NOT A CERTIFIED SAFETY OR CONTROL DEVICE.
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

VERSION = "2.6.0"

SENSOR_DIVISIONS: Dict[str, DomainSpec] = {
    "industrial-watch": DomainSpec(
        key="industrial-watch",
        title="Industrial-Watch (Pumps, Turbines & Rotating Machinery)",
        field_name="Industrial / Predictive Maintenance",
        channels=("ACCEL_1", "ACCEL_2", "CURRENT", "PRESSURE", "TEMP", "FLOW_RATE"),
        min_fs_hz=1.0,
        default_window=64,
        description="Detects bearing wear, cavitation, valve faults, and swapped industrial probes (SKAB-ready).",
        open_benchmarks=("SKAB", "CWRU Bearing", "NASA Turbofan"),
    ),
    "grid-watch": DomainSpec(
        key="grid-watch",
        title="Grid-Watch (Power Grids, Substations & Inverters)",
        field_name="Electrical / Energy Infrastructure",
        channels=("VA_RMS", "VB_RMS", "VC_RMS", "I_LINE", "FREQ_HZ", "XFMR_TEMP"),
        min_fs_hz=60.0,
        default_window=64,
        description="Detects phase unbalance, inverter oscillation, CT polarity swaps, and transformer drift.",
        open_benchmarks=("IEEE Synchrophasor", "UCI Grid Stability"),
    ),
    "battery-watch": DomainSpec(
        key="battery-watch",
        title="Battery-Watch (EV & Storage Thermal Runaway)",
        field_name="Energy Storage / EV Safety",
        channels=("CELL_V_MIN", "CELL_V_MAX", "PACK_I", "TEMP_CORE", "TEMP_EDGE", "GAS_VOC"),
        min_fs_hz=1.0,
        default_window=64,
        description="Catches internal short precursors, cell divergence, and thermal runaway onset early.",
        open_benchmarks=("NASA Battery", "CALCE Battery"),
    ),
    "aero-watch": DomainSpec(
        key="aero-watch",
        title="Aero-Watch (Aerospace, Drones & Marine Telemetry)",
        field_name="Aerospace / Autonomous Vehicles",
        channels=("IMU_PITCH", "IMU_ROLL", "IMU_YAW", "ROTOR_RPM", "AIRSPEED", "ENG_TEMP"),
        min_fs_hz=50.0,
        default_window=64,
        description="Separates inverted IMU axes or dead pitot tubes from real aerodynamic instability.",
        open_benchmarks=("ALFA UAV Fault", "NASA Dashlink"),
    ),
    "structural-watch": DomainSpec(
        key="structural-watch",
        title="Structural-Watch (Bridges, Dams & Wind Turbines)",
        field_name="Civil & Structural Health",
        channels=("STRAIN_1", "STRAIN_2", "ACCEL_X", "ACCEL_Z", "TILT_DEG", "WIND_MS"),
        min_fs_hz=20.0,
        default_window=64,
        description="Detects modal stiffness loss, crack propagation, and cross-span phase shifts.",
        open_benchmarks=("Z24 Bridge", "LANL SHM"),
    ),
    "seismic-watch": DomainSpec(
        key="seismic-watch",
        title="Seismic-Watch (Geophysics & Crustal Monitoring)",
        field_name="Earth & Environmental Monitoring",
        channels=("GEO_Z", "GEO_N", "GEO_E", "PORE_PRESS", "FLOW_CMS", "CONDUCTIVITY"),
        min_fs_hz=20.0,
        default_window=64,
        description="Detects micro-seismic precursors, ground tilt anomalies, and sensor polarity reversals.",
        open_benchmarks=("STEAD Seismic", "USGS Hydro"),
    ),
    "robotics-watch": DomainSpec(
        key="robotics-watch",
        title="Robotics-Watch (Joint Torque, Actuators & Encoders)",
        field_name="Robotics & Mechatronics",
        channels=("TORQUE_J1", "TORQUE_J2", "ENC_VEL", "MOTOR_I", "BUS_V", "ACT_TEMP"),
        min_fs_hz=100.0,
        default_window=64,
        description="Catches backlash, gear-tooth wear, encoder phase inversions, and actuator stalls.",
        open_benchmarks=("UCI Robot Execution Failures",),
    ),
    "datacenter-watch": DomainSpec(
        key="datacenter-watch",
        title="DataCenter-Watch (Server Thermal, Cooling & PDU Power)",
        field_name="Compute & Critical Infrastructure",
        channels=("DIE_TEMP", "COOLANT_T", "FAN_RPM", "RAIL_12V", "PDU_KW", "HUMIDITY"),
        min_fs_hz=1.0,
        default_window=64,
        description="Detects cooling-loop degradation, power-rail ripple, and dead thermistor probes.",
        open_benchmarks=("SMD Server Machine Dataset", "SWaT"),
    ),
    "water-watch": DomainSpec(
        key="water-watch",
        title="Water-Watch (Drinking Water, Pipelines & Chemical Safety)",
        field_name="Public Water & Pipeline Safety",
        channels=("PH", "TURBIDITY", "CHLORINE", "PRESSURE", "COND_US", "FLOW_LPS"),
        min_fs_hz=1.0,
        default_window=64,
        description="Catches contamination spikes, chlorine drop, main breaks, and faulty water-quality probes.",
        open_benchmarks=("SWaT Water Treatment", "WADI Water Distribution"),
    ),
    "wildfire-watch": DomainSpec(
        key="wildfire-watch",
        title="Wildfire-Watch (Wildfire Ignition, Air Quality & Hazmat Gas)",
        field_name="Wildfire / Air & Gas Safety",
        channels=("PM25", "CO_PPM", "VOC_PPB", "NO2_PPB", "TEMP_C", "RH_PCT"),
        min_fs_hz=1.0,
        default_window=64,
        description="Detects early smoke/CO/VOC plumes, toxic gas leaks, and indoor carbon monoxide buildup.",
        open_benchmarks=("UCI Air Quality", "EPA AirNow"),
    ),
    "rail-watch": DomainSpec(
        key="rail-watch",
        title="Rail-Watch (Hotbox Bearings, Axles & Transit Safety)",
        field_name="Rail & Heavy Transit Safety",
        channels=("BEARING_T1", "BEARING_T2", "AXLE_ACCEL", "BRAKE_PSI", "WHEEL_LOAD", "SPEED_KPH"),
        min_fs_hz=20.0,
        default_window=64,
        description="Detects overheated axle bearings (hotboxes), wheel flats, and brake-pressure loss early.",
        open_benchmarks=("MetroPT Air Compressor", "Rail Bearing Vibration"),
    ),
    "hydro-watch": DomainSpec(
        key="hydro-watch",
        title="Hydro-Watch (Flash Flood, Levee & Landslide Early Warning)",
        field_name="Flood & Geotechnical Safety",
        channels=("RIVER_STAGE", "PORE_KPA", "RAIN_MMH", "SOIL_TILT", "SEEP_FLOW", "TURBIDITY"),
        min_fs_hz=1.0,
        default_window=64,
        description="Catches rapid stage rise, levee seepage piping, and slope pore-pressure destabilization.",
        open_benchmarks=("USGS Streamgage", "Landslide Piezometer"),
    ),
    "coldchain-watch": DomainSpec(
        key="coldchain-watch",
        title="ColdChain-Watch (Vaccine, Blood Bank & Food Safety)",
        field_name="Cold-Chain & Biologics Safety",
        channels=("PROBE_1_C", "PROBE_2_C", "AMBIENT_C", "RH_PCT", "COMP_AMPS", "DOOR_OPEN"),
        min_fs_hz=0.1,
        default_window=64,
        description="Detects compressor failure, silent thermal excursions, and failed freezer probes.",
        open_benchmarks=("Refrigeration Fault Telemetry",),
    ),
    "plant-watch": DomainSpec(
        key="plant-watch",
        title="Plant-Watch (Boiler, Pressure Vessel & Thermal Plant Safety)",
        field_name="Process & Thermal Plant Safety",
        channels=("COOL_FLOW", "VESSEL_PSI", "OUTLET_C", "STEAM_VIB", "DRUM_LVL", "RAD_CPS"),
        min_fs_hz=1.0,
        default_window=64,
        description="Monitors coolant flow, vessel pressure, steam vibration, and safety-loop integrity.",
        open_benchmarks=("Tennessee Eastman Process", "SKAB"),
    ),
}


def run_any_sensor_csv(
    csv_path: Path,
    division_key: str = "any-sensor",
    html_out: Optional[Path] = None,
    ema_alpha: float = 0.0,
    prior_envelope: Optional[Path] = None,
    save_prior: Optional[Path] = None,
) -> None:
    """Zero-config causal monitoring for ANY multi-channel file (CSV, TSV, NPY, NPZ, EDF, WFDB16)."""
    X, cols, io_meta = load_any_timeseries(csv_path)
    if X.shape[1] < 2:
        raise ValueError(f"Need at least 2 numeric sensor columns in {csv_path}; found {cols}")

    win = min(64, max(16, len(X) // 8))
    step = max(8, win // 4)

    base_spec = SENSOR_DIVISIONS.get(division_key)
    spec = DomainSpec(
        key=division_key,
        title=base_spec.title if base_spec else f"Universal Any-Sensor Monitor ({csv_path.name})",
        field_name=base_spec.field_name if base_spec else "Universal Multi-Sensor",
        channels=tuple(cols),
        min_fs_hz=base_spec.min_fs_hz if base_spec else 1.0,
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
        f"from {csv_path.name} | baseline_clean={dom_audit['clean']} "
        f"reasons={dom_audit['contamination_reasons']} | tiers={tiers}"
    )


def run_self_test() -> None:
    """Verify all 14 physical sensor divisions individually, on NDomainMetaBus, with NaN dropout & fleet prior."""
    rng = np.random.default_rng(2600)
    passed = 0
    for key, spec in SENSOR_DIVISIONS.items():
        mon = UniversalDomainMonitor(spec)
        cal = [_gen_synthetic_window(spec, rng, "calm") for _ in range(6)]
        mon.fit_baseline(cal)
        env = mon.export_healthy_envelope()

        r_calm = mon.step(_gen_synthetic_window(spec, rng, "calm"), label="calm")
        r_flip = mon.step(_gen_synthetic_window(spec, rng, "pure_flip"), label="pure_flip")
        r_flat = mon.step(_gen_synthetic_window(spec, rng, "flatline"), label="flatline")
        r_shift = mon.step(_gen_synthetic_window(spec, rng, "regime_shift"), label="regime_shift")

        # NaN packet-dropout check (>25% NaN in channel 0 -> SIGNAL_DROPOUT_NAN, no NaN score)
        w_nan = _gen_synthetic_window(spec, rng, "calm")
        w_nan[:24, 0] = np.nan
        r_nan = mon.step(w_nan, label="nan_dropout")

        # 100% in-fault startup check via healthy-fleet reference envelope
        mon_bad = UniversalDomainMonitor(spec)
        bad_start = [_gen_synthetic_window(spec, rng, "calm") + 6.0 for _ in range(6)]
        bad_audit = mon_bad.fit_baseline(bad_start, fleet_prior=env)

        assert r_calm["tier"] == "CALM", f"{key} calm failed: {r_calm}"
        assert r_flip["event_nature"] == "PURE_POLARITY_FLIP", f"{key} pure_flip failed: {r_flip}"
        assert r_flat["event_nature"] == "FLATLINE_LEAD_OFF", f"{key} flatline failed: {r_flat}"
        assert r_shift["event_nature"] == "PHYSICAL_REGIME_SHIFT" and r_shift["unified_z"] >= 3.0, f"{key} shift failed: {r_shift}"
        assert r_nan["event_nature"] == "SIGNAL_DROPOUT_NAN" and np.isfinite(r_nan["unified_z"]), f"{key} nan failed: {r_nan}"
        assert bad_audit["contaminated"] and "FLEET_PRIOR_MISMATCH" in bad_audit["contamination_reasons"], f"{key} fleet prior failed: {bad_audit}"
        passed += 1

    all_specs = list(SENSOR_DIVISIONS.values())
    bus = NDomainMetaBus(all_specs)
    bus.fit_baselines({s.key: [_gen_synthetic_window(s, rng, "calm") for _ in range(6)] for s in all_specs})
    s_calm = [bus.step({s.key: _gen_synthetic_window(s, rng, "calm") for s in all_specs}, label=f"calm_{k}") for k in range(2)]
    assert s_calm[-1]["bus_tier"] == "CALM"

    s_flip = bus.step({s.key: _gen_synthetic_window(s, rng, "pure_flip" if s.key == "water-watch" else "calm") for s in all_specs}, label="water_probe_flip")
    assert s_flip["bus_tier"] == "SENSOR_ALERT" and s_flip["pure_flip_domains"] == ["water-watch"]

    s_casc = bus.step({s.key: _gen_synthetic_window(s, rng, "regime_shift" if s.key in ("wildfire-watch", "grid-watch", "rail-watch") else "calm") for s in all_specs}, label="life_safety_cascade")
    assert s_casc["bus_tier"] == "HIGH" and len(s_casc["real_shift_domains"]) == 3

    h, l, st, meta = pack_ndomain_to_horolog_25(s_calm, [s_flip, s_casc])
    assert h.shape == (2, 25, 128, 2) and l.shape == (4, 25, 128, 2) and meta["n_domains"] == 14

    print(
        f"GUARDIAN-ANGEL v{VERSION} UNIVERSAL SENSOR DIVISIONS SELF-TEST PASSED! "
        f"({passed}/14 life-safety sensor divisions + NaN-dropout + Fleet-Prior + 14-div MetaBus + Horolog pack)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel v{VERSION} Universal Physical & Life-Safety Sensor Divisions")
    ap.add_argument("--list", action="store_true", help="List all 14 physical sensor divisions")
    ap.add_argument("--self-test", action="store_true", help="Run full 14-division self-test")
    ap.add_argument("--division", choices=list(SENSOR_DIVISIONS), help="Run a specific physical sensor division")
    ap.add_argument("--csv", type=Path, help="Input multi-channel file (CSV/TSV/NPY/NPZ/EDF/WFDB .hea)")
    ap.add_argument("--html-report", type=Path, help="Optional HTML report path")
    ap.add_argument("--ema-alpha", type=float, default=0.0, help="Optional causal baseline EMA alpha (default 0.0; try 0.03 for multi-hour warmup)")
    ap.add_argument("--prior-envelope", type=Path, help="Optional healthy-fleet JSON envelope to catch 100%% in-fault startups")
    ap.add_argument("--save-prior", type=Path, help="Optional path to save this healthy baseline as a fleet-prior JSON envelope")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.csv:
        run_any_sensor_csv(
            args.csv,
            division_key=args.division or "any-sensor",
            html_out=args.html_report,
            ema_alpha=args.ema_alpha,
            prior_envelope=args.prior_envelope,
            save_prior=args.save_prior,
        )
        return
    if args.division:
        print(json.dumps(SENSOR_DIVISIONS[args.division].__dict__, indent=2))
        return
    print(f"Guardian-Angel v{VERSION} Universal Physical & Life-Safety Sensor Divisions (14 Non-Medical Domains + Any-File Loader):")
    for k, s in SENSOR_DIVISIONS.items():
        print(f"  {k:<18s} | {s.field_name:<35s} | ch={len(s.channels)} | {s.title}")


if __name__ == "__main__":
    main()
