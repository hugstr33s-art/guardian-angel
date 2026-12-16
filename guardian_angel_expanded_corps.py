#!/usr/bin/env python3
"""
Guardian-Angel v3.0.0 — Expanded Multi-Theater Life-Safety Corps (+72 Divisions).

Combined with Core 7 + Medical 10 + Physical/Infra 14 + Human/AI 12 + Pediatric/Child 17,
this triples the Guardian-Angel Army from 43 -> 132 Distinct Divisions (~780 live channels),
commanded by a 7-Horolog Multi-General High Command (6 Theater Horolog Generals +
1 Supreme Joint Horolog General = 7 x 312 = 2,184 connections), 100% standalone pure NumPy.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR CERTIFIED SAFETY DEVICE.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict

import numpy as np

from guardian_angel_domain_bus import DomainSpec, NDomainMetaBus, UniversalDomainMonitor
from guardian_angel_medical_specialties import _gen_synthetic_window

VERSION = "3.0.0"

EXPANDED_CORPS_DIVISIONS: Dict[str, DomainSpec] = {
    # ==========================================================================
    # THEATER 1: PEDIATRIC, MATERNAL & CHILD PROTECTION (+12)
    # ==========================================================================
    "nicu-bilirubin-watch": DomainSpec("nicu-bilirubin-watch", "NICU Jaundice & Phototherapy Watch", "Neonatology", ("BILI_MGDL", "SKIN_TEMP_C", "HR", "SpO2", "IRRAD_UW", "HYDRATION"), 1.0),
    "nicu-nec-watch": DomainSpec("nicu-nec-watch", "NICU Necrotizing Enterocolitis (NEC) Watch", "Neonatology", ("HRV_RMSSD", "ABD_GIRTH", "CORE_TEMP_C", "RESP", "SpO2", "HR"), 1.0),
    "nicu-ivh-watch": DomainSpec("nicu-ivh-watch", "NICU Cerebral Perfusion & IVH NIRS Watch", "Neonatology", ("RSO2_BRAIN", "MAP", "HR", "SpO2", "EtCO2", "EEG_AMP"), 1.0),
    "ped-cardiac-watch": DomainSpec("ped-cardiac-watch", "Pediatric Congenital Heart (CHD) Watch", "Ped Cardiology", ("SpO2", "HR", "SBP", "RESP", "PERF_IDX", "CORE_TEMP_C"), 1.0),
    "ped-meningitis-watch": DomainSpec("ped-meningitis-watch", "Pediatric Meningitis & Neuro-Sepsis Watch", "Ped Infectious", ("CORE_TEMP_C", "HR", "SBP", "RESP", "GCS_PROXY", "CRT_SEC"), 1.0),
    "ped-rsv-watch": DomainSpec("ped-rsv-watch", "Infant RSV / Bronchiolitis Work-of-Breathing", "Ped Pulmonology", ("RESP", "SpO2", "HR", "RETRACT_IDX", "CO2_TCP", "TEMP_C"), 1.0),
    "ped-poison-watch": DomainSpec("ped-poison-watch", "Pediatric Toxicology & Accidental Ingestion", "Ped Toxicology", ("HR", "RESP", "SpO2", "SBP", "QTC_MS", "PUPIL_MM"), 1.0),
    "fetal-growth-watch": DomainSpec("fetal-growth-watch", "Antepartum Fetal Movement & Doppler Watch", "Maternal-Fetal", ("FHR", "UA_PI", "MCA_PI", "KICK_RATE", "M_SBP", "M_HR"), 1.0),
    "daycare-safety-watch": DomainSpec("daycare-safety-watch", "Daycare Air, Temp, CO & Entry Safety", "Child Facility", ("CO_PPM", "CO2_PPM", "PM25", "ROOM_T_C", "RH_PCT", "DOOR_OPEN"), 1.0),
    "playground-heat-watch": DomainSpec("playground-heat-watch", "Playground Surface Burn & UV/WBGT Watch", "Child Outdoor", ("SURF_TEMP_C", "WBGT_C", "UV_INDEX", "AMBIENT_C", "WIND_MS", "RH_PCT"), 1.0),
    "infant-formula-watch": DomainSpec("infant-formula-watch", "Formula & Donor Milk Pasteurization Cold-Chain", "Infant Nutrition", ("PROBE_1_C", "PROBE_2_C", "PASTEUR_C", "PH", "TURBIDITY", "SEAL_OK"), 1.0),
    "ped-ecmo-watch": DomainSpec("ped-ecmo-watch", "Pediatric ECMO Circuit & Clot Pressure Watch", "Ped Critical Care", ("FLOW_LPM", "PRE_MEM_PSI", "POST_MEM_PSI", "SpO2", "HR", "MAP"), 1.0),

    # ==========================================================================
    # THEATER 2: ADULT CRITICAL CARE, ORGAN & CLINICAL (+12)
    # ==========================================================================
    "burn-icu-watch": DomainSpec("burn-icu-watch", "Burn ICU Fluid Resuscitation & Inhalation", "Burn Critical Care", ("HR", "MAP", "SpO2", "COHB_PCT", "URINE_MLH", "CORE_TEMP_C"), 1.0),
    "stroke-triage-watch": DomainSpec("stroke-triage-watch", "Acute Stroke Hemodynamics & Penumbra Watch", "Neurology", ("SBP", "DBP", "MAP", "HR", "SpO2", "EEG_ASYM"), 1.0),
    "pulm-embolism-watch": DomainSpec("pulm-embolism-watch", "Acute Pulmonary Embolism & RV Strain Watch", "Cardiopulmonary", ("HR", "SpO2", "RESP", "SBP", "EtCO2", "ECG_S1Q3"), 1.0),
    "ventilator-watch": DomainSpec("ventilator-watch", "ICU Mechanical Ventilator Barotrauma & Disconnect", "Respiratory Care", ("PIP_CMH2O", "PEEP_CMH2O", "TV_ML", "RESP", "EtCO2", "SpO2"), 10.0),
    "transplant-organ-watch": DomainSpec("transplant-organ-watch", "Organ Transport Perfusion & Cold-Ischemia", "Transplant", ("PERF_FLOW", "PERF_PSI", "PROBE_1_C", "O2_KPA", "LACTATE_EST", "TILT_DEG"), 1.0),
    "pacemaker-watch": DomainSpec("pacemaker-watch", "Implantable Pacemaker / ICD Capture & Lead Watch", "Electrophysiology", ("HR", "CAPTURE_V", "LEAD_OHM", "BATT_V", "ECG_II", "SENSING_MV"), 10.0),
    "gi-bleed-watch": DomainSpec("gi-bleed-watch", "Occult GI Hemorrhage & Orthostatic Shock", "Gastroenterology", ("HR", "SBP", "DBP", "SHOCK_IDX", "PPG_PI", "SpO2"), 1.0),
    "opioid-overdose-watch": DomainSpec("opioid-overdose-watch", "Wearable Opioid Respiratory Depression Rescue", "Emergency Med", ("RESP", "SpO2", "HR", "ETCO2", "STILL_SEC", "SKIN_T_C"), 1.0),
    "heatstroke-er-watch": DomainSpec("heatstroke-er-watch", "Exertional/Classic Heatstroke Cooling Watch", "Emergency Med", ("CORE_TEMP_C", "HR", "SBP", "RESP", "SpO2", "SKIN_T_C"), 1.0),
    "hypothermia-watch": DomainSpec("hypothermia-watch", "Severe Hypothermia & Rewarming Arrhythmia", "Wilderness Med", ("CORE_TEMP_C", "HR", "SBP", "RESP", "ECG_J_WAVE", "SpO2"), 1.0),
    "blood-transfusion-watch": DomainSpec("blood-transfusion-watch", "Acute Transfusion Reaction (TRALI/Hemolytic)", "Hematology", ("CORE_TEMP_C", "HR", "SBP", "SpO2", "RESP", "FLOW_RATE"), 1.0),
    "ambulance-ems-watch": DomainSpec("ambulance-ems-watch", "Pre-Hospital EMS Transport Multi-Vital Shield", "EMS / Paramedic", ("HR", "SBP", "SpO2", "RESP", "EtCO2", "ACCEL_Z"), 5.0),

    # ==========================================================================
    # THEATER 3: WATER, FOOD, COLD-CHAIN & PUBLIC HEALTH (+12)
    # ==========================================================================
    "lead-water-watch": DomainSpec("lead-water-watch", "School/Home Drinking Water Corrosion & Lead Risk", "Water Safety", ("PH", "ORTHO_PO4", "COND_US", "TURBIDITY", "TEMP_C", "FLOW_LPS"), 1.0),
    "algal-bloom-watch": DomainSpec("algal-bloom-watch", "Freshwater Cyanobacteria & HAB Toxin Watch", "Public Health Water", ("CHLA_UGL", "PHYCO_UGL", "DO_MGL", "PH", "TURBIDITY", "TEMP_C"), 1.0),
    "well-water-watch": DomainSpec("well-water-watch", "Rural Well Nitrate, E. coli Proxy & Drawdown", "Rural Water", ("NO3_MGL", "TURBIDITY", "PH", "COND_US", "WELL_LVL", "TEMP_C"), 1.0),
    "desalination-watch": DomainSpec("desalination-watch", "Desalination RO Membrane Fouling & Salinity", "Water Infrastructure", ("TDS_PPM", "FEED_PSI", "DIFF_PSI", "PH", "CHLORINE", "FLOW_LPS"), 1.0),
    "grain-silo-watch": DomainSpec("grain-silo-watch", "Grain Silo Spontaneous Combustion & Dust Explosion", "Food & Ag Safety", ("CO_PPM", "TEMP_C", "RH_PCT", "DUST_MGM3", "O2_PCT", "CH4_PCT"), 1.0),
    "food-pasteur-watch": DomainSpec("food-pasteur-watch", "Dairy/Food Pasteurization Kill-Step & Spoilage", "Food Safety", ("TEMP_C", "FLOW_LPS", "DIFF_PSI", "PH", "CONDUCT", "VALVE_POS"), 1.0),
    "pharma-cleanroom-watch": DomainSpec("pharma-cleanroom-watch", "Sterile Pediatric Drug Compounding Cleanroom", "Pharma Safety", ("PART_05U", "DIFF_PA", "TEMP_C", "RH_PCT", "AIRFLOW_MS", "DOOR_OPEN"), 1.0),
    "bloodbank-watch": DomainSpec("bloodbank-watch", "Blood Bank & Platelet Agitator Thermal Integrity", "Transfusion Supply", ("PROBE_1_C", "PROBE_2_C", "AGIT_RPM", "DOOR_OPEN", "UPS_SOC", "AMBIENT_C"), 1.0),
    "mosquito-vector-watch": DomainSpec("mosquito-vector-watch", "Malaria/Dengue Vector Climate & Trap Surge", "Vector Epidemiology", ("TRAP_CNT", "TEMP_C", "RH_PCT", "RAIN_MM", "STAGNANT_LVL", "WIND_MS"), 1.0),
    "pollen-asthma-watch": DomainSpec("pollen-asthma-watch", "Hyperlocal Pediatric Asthma Pollen/Ozone Trigger", "Respiratory Env", ("PM25", "O3_PPB", "NO2_PPB", "POLLEN_IDX", "RH_PCT", "TEMP_C"), 1.0),
    "septic-overflow-watch": DomainSpec("septic-overflow-watch", "Combined Sewer Overflow & Beach Pathogen Watch", "Sanitation Safety", ("SEWER_LVL", "RAIN_MMH", "TURBIDITY", "COND_US", "FLOW_LPS", "H2S_PPM"), 1.0),
    "shelter-power-watch": DomainSpec("shelter-power-watch", "Emergency Medical Shelter Microgrid & HVAC", "Disaster Health", ("UPS_SOC", "GEN_FREQ_HZ", "ROOM_T_C", "CO_PPM", "CO2_PPM", "PDU_KW"), 1.0),

    # ==========================================================================
    # THEATER 4: PLANETARY, WEATHER & NATURAL DISASTER (+12)
    # ==========================================================================
    "earthquake-eew-watch": DomainSpec("earthquake-eew-watch", "P-Wave Earthquake Early Warning & Site Shake", "Seismology", ("PGA_G", "PGV_CMS", "GEO_Z", "GEO_N", "GEO_E", "TAU_C"), 50.0),
    "volcano-lahar-watch": DomainSpec("volcano-lahar-watch", "Volcanic Tremor, SO2 Plume & Lahar Mudflow", "Volcanology", ("RSAM_AMP", "SO2_PPM", "TILT_URAD", "INFRA_DB", "FLOW_CMS", "TEMP_C"), 1.0),
    "avalanche-watch": DomainSpec("avalanche-watch", "Snowpack Weak-Layer Glide & Avalanche Infrasound", "Cryosphere Safety", ("SNOW_CM", "TEMP_C", "WIND_MS", "GLIDE_MM", "INFRA_DB", "SEISMIC_Z"), 1.0),
    "landslide-slope-watch": DomainSpec("landslide-slope-watch", "Hillside Pore-Pressure & Inclinometer Landslide", "Geotechnical", ("PORE_KPA", "SOIL_TILT", "RAIN_MMH", "SOIL_MOIST", "ACOUSTIC", "DISP_MM"), 1.0),
    "hurricane-surge-watch": DomainSpec("hurricane-surge-watch", "Coastal Storm Surge & Tide-Gauge Overtopping", "Coastal Hazard", ("TIDE_M", "BARO_HPA", "WIND_MS", "WAVE_H_CM", "RAIN_MMH", "SALINITY"), 1.0),
    "ice-storm-watch": DomainSpec("ice-storm-watch", "Freezing Rain Line-Icing & Blackout Precursor", "Winter Hazard", ("ICE_MM", "TEMP_C", "WIND_MS", "LINE_TENS", "RH_PCT", "RAIN_MMH"), 1.0),
    "dust-storm-watch": DomainSpec("dust-storm-watch", "Haboob Dust Storm Highway Visibility & PM10", "Severe Weather", ("PM10", "PM25", "VIS_M", "WIND_MS", "BARO_HPA", "RH_PCT"), 1.0),
    "lightning-field-watch": DomainSpec("lightning-field-watch", "Youth Sports Field Electric-Field Lightning Guard", "Outdoor Safety", ("EFIELD_KVM", "LIGHTNING_KM", "STRIKE_RT", "BARO_HPA", "WIND_MS", "RAIN_MMH"), 1.0),
    "rip-current-watch": DomainSpec("rip-current-watch", "Beach Rip-Current Surf Energy & Bathymetry Watch", "Marine Safety", ("WAVE_H_CM", "WAVE_PER_S", "CURR_MS", "TIDE_M", "WIND_MS", "WATER_TEMP_C"), 1.0),
    "space-weather-watch": DomainSpec("space-weather-watch", "Geomagnetic Storm GIC & Aviation Radiation Watch", "Space Weather", ("KP_IDX", "BZ_NT", "GIC_AMPS", "PROTON_FLX", "TEC_UNIT", "RAD_USVH"), 1.0),
    "drought-fire-watch": DomainSpec("drought-fire-watch", "Live Fuel Moisture & Extreme Fire-Weather Index", "Wildland Fire", ("FUEL_MOIST", "VPD_KPA", "WIND_MS", "TEMP_C", "RH_PCT", "SOIL_MOIST"), 1.0),
    "sinkhole-karst-watch": DomainSpec("sinkhole-karst-watch", "Karst Aquifer Subsidence & Sinkhole Precursor", "Geohazards", ("WELL_LVL", "TILT_DEG", "STRAIN_1", "MICRO_SEIS", "RAIN_MMH", "TURBIDITY"), 1.0),

    # ==========================================================================
    # THEATER 5: CIVIL INFRASTRUCTURE, TRANSIT & WORKER SAFETY (+12)
    # ==========================================================================
    "tunnel-safety-watch": DomainSpec("tunnel-safety-watch", "Road/Rail Tunnel Fire, Jet-Fan & CO/Visibility", "Tunnel Safety", ("CO_PPM", "VIS_M", "TEMP_C", "AIRFLOW_MS", "NO2_PPB", "FAN_AMPS"), 1.0),
    "bridge-scour-watch": DomainSpec("bridge-scour-watch", "Bridge Pier Flood Scour & Resonant Frequency", "Civil Structures", ("SCOUR_M", "TILT_DEG", "ACCEL_Z", "RIVER_STAGE", "FLOW_MS", "STRAIN_1"), 5.0),
    "pipeline-leak-watch": DomainSpec("pipeline-leak-watch", "Natural Gas / Fuel Pipeline Acoustic & CH4 Leak", "Energy Safety", ("LINE_PSI", "FLOW_RATE", "CH4_PCT", "ACOUSTIC", "GROUND_T", "VALVE_PSI"), 5.0),
    "crane-rigging-watch": DomainSpec("crane-rigging-watch", "Construction Tower Crane Wind, Load & Tipping", "Worker Safety", ("LOAD_PCT", "WIND_MS", "BOOM_TILT", "SLEW_TORQ", "ANCHOR_ST", "TEMP_C"), 5.0),
    "elevator-hoist-watch": DomainSpec("elevator-hoist-watch", "Hospital Elevator & Mine Hoist Rope/Brake Safety", "Vertical Transit", ("ROPE_TENS", "BRAKE_T_C", "ACCEL_Z", "MOTOR_I", "SPEED_MS", "DOOR_LOCK"), 10.0),
    "maritime-hull-watch": DomainSpec("maritime-hull-watch", "Ferry / Ship Bilge Flood, Stability & Engine Fire", "Maritime Safety", ("ROLL_DEG", "BILGE_LVL", "ENG_TEMP", "CO_PPM", "HULL_STRN", "SPEED_KTS"), 1.0),
    "aviation-cabin-watch": DomainSpec("aviation-cabin-watch", "Aircraft Cabin Pressurization, Fume & Ice Watch", "Aviation Safety", ("CABIN_PSI", "O2_KPA", "CO_PPM", "VOC_PPB", "ICE_MM", "VIB_RMS"), 5.0),
    "confined-space-watch": DomainSpec("confined-space-watch", "Utility Vault / Manhole 4-Gas & Worker Down", "Worker Safety", ("O2_PCT", "CO_PPM", "H2S_PPM", "CH4_LEL", "HR_BPM", "STILL_SEC"), 1.0),
    "coldstorage-nh3-watch": DomainSpec("coldstorage-nh3-watch", "Industrial Ammonia Refrigeration Leak Shield", "Hazmat Facility", ("NH3_PPM", "SUCT_PSI", "DISCH_PSI", "PROBE_1_C", "FAN_AMPS", "DOOR_OPEN"), 1.0),
    "substation-sf6-watch": DomainSpec("substation-sf6-watch", "HV Substation Transformer DGA & Arc-Flash Watch", "Power Grid", ("XFMR_TEMP", "H2_PPM", "C2H2_PPM", "SF6_PSI", "I_LINE", "FREQ_HZ"), 1.0),
    "nuclear-cooling-watch": DomainSpec("nuclear-cooling-watch", "Reactor Secondary Cooling Loop & Decay Heat", "Nuclear Safety", ("COOL_FLOW", "OUTLET_C", "VESSEL_PSI", "RAD_USVH", "PUMP_VIB", "UPS_SOC"), 1.0),
    "ev-charger-watch": DomainSpec("ev-charger-watch", "High-Power EV Bus Depot Charging Fire Guard", "Transit Energy", ("CELL_TEMP_C", "CABLE_T_C", "PACK_I", "CELL_V_MAX", "GAS_VOC", "SMOKE_OPT"), 1.0),

    # ==========================================================================
    # THEATER 6: AI SAFETY, ROBOTICS & CYBER-PHYSICAL AUTONOMY (+12)
    # ==========================================================================
    "surgical-bot-watch": DomainSpec("surgical-bot-watch", "Surgical Robot Force-Feedback & Drift Interlock", "Medical Robotics", ("FORCE_N", "TORQUE_J1", "POS_ERR_MM", "LATENCY_MS", "ENC_VEL", "TEMP_C"), 50.0),
    "av-perception-watch": DomainSpec("av-perception-watch", "Autonomous Vehicle Sensor Fusion & School-Zone Guard", "Autonomous Transit", ("LIDAR_CONF", "RADAR_CONF", "CAM_BLUR", "GPS_HDOP", "BRAKE_PSI", "SPEED_KPH"), 10.0),
    "drone-swarm-watch": DomainSpec("drone-swarm-watch", "Medical Delivery Drone Rotor, Battery & Link Shield", "Autonomous Air", ("ROTOR_RPM", "CELL_V_MIN", "CELL_TEMP_C", "LINK_SNR", "IMU_ROLL", "ALT_M"), 10.0),
    "scada-plc-watch": DomainSpec("scada-plc-watch", "Water/Grid SCADA Cyber-Physical Spoofing Shield", "Cyber-Physical", ("CMD_DELTA", "FLOW_RATE", "LINE_PSI", "PKT_JITTER", "CRC_ERR", "VALVE_POS"), 5.0),
    "llm-safety-eval-watch": DomainSpec("llm-safety-eval-watch", "Safety-Critical AI Hallucination & Refusal Drift", "AI Alignment", ("TOK_ENTROPY", "CALIB_ECE", "OOD_SCORE", "REFUSAL_RT", "LATENCY_MS", "NAN_RATE"), 1.0),
    "rag-poison-watch": DomainSpec("rag-poison-watch", "Medical/Safety RAG Index Poisoning & Drift", "AI Integrity", ("EMBED_DRIFT", "RETR_TOP1", "HASH_OK", "CONFLICT_RT", "OUTLIER_Z", "INDEX_MS"), 1.0),
    "ai-power-grid-watch": DomainSpec("ai-power-grid-watch", "AI Cluster PDU Surge & Liquid-Cooling Leak Guard", "AI Infrastructure", ("DIE_TEMP_C", "COOLANT_T", "LEAK_OHM", "PDU_KW", "UPS_SOC", "VRM_RIPPLE"), 1.0),
    "cobot-human-watch": DomainSpec("cobot-human-watch", "Factory/Hospital Cobot Proximity & Pinch-Force Guard", "Human-Robot Safety", ("PROX_M", "FORCE_N", "TORQUE_J1", "SPEED_MS", "ESTOP_OK", "ENC_VEL"), 20.0),
    "prosthetic-bci-watch": DomainSpec("prosthetic-bci-watch", "Neuro-Prosthetic / BCI Impedance & Runaway Guard", "Assistive Tech", ("IMP_KOHM", "EMG_RMS", "TORQUE_J1", "BATT_TEMP", "LATENCY_MS", "CLIP_FRAC"), 20.0),
    "insulin-pump-watch": DomainSpec("insulin-pump-watch", "Closed-Loop Artificial Pancreas Occlusion & Overdose", "Medical Autonomy", ("CGM_MGDL", "CGM_ROC", "IOB_UNITS", "PUMP_PSI", "BASAL_RT", "BATT_V"), 1.0),
    "gnss-spoof-watch": DomainSpec("gnss-spoof-watch", "Hospital/Aviation/Marine GPS Jamming & Spoofing", "PNT Security", ("CNO_DBHZ", "CLK_DRIFT", "IMU_DIFF", "DOP_VAL", "AGC_GAIN", "SAT_CNT"), 5.0),
    "edge-sensor-mesh-watch": DomainSpec("edge-sensor-mesh-watch", "Disaster Sensor Mesh Tamper, Drift & Battery Survival", "IoT Resilience", ("PKT_LOSS", "RTT_MS", "BATT_V", "RSSI_DBM", "CLK_SKEW", "NODE_TEMP"), 1.0),
}


def run_self_test() -> None:
    """Verify all 72 Expanded Corps divisions across calm, flip, flatline, NaN dropout, and shift."""
    rng = np.random.default_rng(3072)
    passed = 0
    for key, spec in EXPANDED_CORPS_DIVISIONS.items():
        mon = UniversalDomainMonitor(spec)
        cal = [_gen_synthetic_window(spec, rng, "calm") for _ in range(5)]
        mon.fit_baseline(cal)
        r_c = mon.step(_gen_synthetic_window(spec, rng, "calm"))
        r_f = mon.step(_gen_synthetic_window(spec, rng, "pure_flip"))
        r_z = mon.step(_gen_synthetic_window(spec, rng, "flatline"))
        r_s = mon.step(_gen_synthetic_window(spec, rng, "regime_shift"))
        w_n = _gen_synthetic_window(spec, rng, "calm"); w_n[:24, 0] = np.nan
        r_n = mon.step(w_n)
        assert r_c["tier"] == "CALM", f"{key} calm failed"
        assert r_f["event_nature"] == "PURE_POLARITY_FLIP", f"{key} flip failed"
        assert r_z["event_nature"] == "FLATLINE_LEAD_OFF", f"{key} flat failed"
        assert r_s["event_nature"] == "PHYSICAL_REGIME_SHIFT" and r_s["unified_z"] >= 3.0, f"{key} shift failed"
        assert r_n["event_nature"] == "SIGNAL_DROPOUT_NAN" and np.isfinite(r_n["unified_z"]), f"{key} nan failed"
        passed += 1
    print(f"GUARDIAN-ANGEL v{VERSION} EXPANDED CORPS SELF-TEST PASSED! ({passed}/72 divisions verified: Calm + Flip + Flat + Shift + NaN)")


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel v{VERSION} — 72 Expanded Multi-Theater Divisions")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--division", choices=list(EXPANDED_CORPS_DIVISIONS))
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.division:
        print(json.dumps(EXPANDED_CORPS_DIVISIONS[args.division].__dict__, indent=2))
        return
    print(f"Guardian-Angel v{VERSION} — 72 Expanded Multi-Theater Divisions:")
    for k, s in EXPANDED_CORPS_DIVISIONS.items():
        print(f"  {k:<24s} | {s.field_name:<25s} | ch={len(s.channels)} | {s.title}")


if __name__ == "__main__":
    main()
