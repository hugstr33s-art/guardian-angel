#!/usr/bin/env python3
"""
Guardian-Angel v3.1.0 — The 300-Division Guardian-Angel Legion (+168 Specialized Life-Safety Divisions).

Combined with Core 7 + Medical 10 + Physical/Infra 14 + Human/AI 12 + Pediatric/Child 17 + Expanded Corps 72,
this expands the Guardian-Angel Army from 132 -> 300 Distinct Divisions (~1,784 simultaneous live channels),
commanded by a 13-Horolog Multi-General High Command (12 Dedicated Theater Horolog Generals +
1 Supreme Joint Horolog General = 13 x 312 = 4,056 connections), 100% standalone pure NumPy.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR CERTIFIED SAFETY DEVICE.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict

import numpy as np

from guardian_angel_domain_bus import DomainSpec, UniversalDomainMonitor
from guardian_angel_medical_specialties import _gen_synthetic_window

VERSION = "3.1.0"

LEGION_DIVISIONS: Dict[str, DomainSpec] = {
    # ==========================================================================
    # THEATER 1: HOROLOG-NICU-BIRTH — PERINATAL, LABOR, MATERNAL & INFANT (+14)
    # ==========================================================================
    "nicu-sepsis-watch": DomainSpec("nicu-sepsis-watch", "NICU Late-Onset Sepsis HRV & Temp Instability", "Neonatology", ("HR", "HRV_RMSSD", "CORE_TEMP_C", "RESP", "SpO2", "PERF_IDX"), 1.0),
    "nicu-pda-watch": DomainSpec("nicu-pda-watch", "Preterm Patent Ductus Arteriosus (PDA) Hemodynamics", "Neonatology", ("SBP", "DBP", "MAP", "HR", "SpO2", "RSO2_BRAIN"), 1.0),
    "nicu-hypoglycemia-watch": DomainSpec("nicu-hypoglycemia-watch", "Neonatal Hypoglycemia & Neuro-Glycopenia Guard", "Neonatology", ("CGM_MGDL", "CGM_ROC", "HR", "CORE_TEMP_C", "RESP", "EEG_AMP"), 1.0),
    "nicu-cooling-hie-watch": DomainSpec("nicu-cooling-hie-watch", "Therapeutic Hypothermia (HIE) Servo-Cooling Shield", "Neonatology", ("CORE_TEMP_C", "SKIN_TEMP_C", "HR", "MAP", "RSO2_BRAIN", "EEG_AMP"), 1.0),
    "nicu-rop-oxygen-watch": DomainSpec("nicu-rop-oxygen-watch", "Preterm Hyperoxia / Retinopathy (ROP) SpO2 Guard", "Neonatology", ("SpO2", "FIO2_PCT", "HR", "RESP", "PAO2_EST", "PERF_IDX"), 1.0),
    "nicu-cpap-watch": DomainSpec("nicu-cpap-watch", "Neonatal Bubble-CPAP Pressure & Airway Leak Guard", "Neonatology", ("PEEP_CMH2O", "FLOW_LPM", "SpO2", "RESP", "HR", "CO2_TCP"), 5.0),
    "nicu-transport-watch": DomainSpec("nicu-transport-watch", "Neonatal Ambulance/Air Isolette Vibration & Thermal", "Neonatal Transport", ("INC_TEMP_C", "SpO2", "HR", "RESP", "ACCEL_Z", "O2_LINE_PSI"), 5.0),
    "labor-preeclampsia-watch": DomainSpec("labor-preeclampsia-watch", "Severe Preeclampsia / Eclampsia MgSO4 Toxicity Guard", "Obstetrics", ("M_SBP", "M_DBP", "M_HR", "RESP", "M_SPO2", "FHR"), 1.0),
    "labor-abruption-watch": DomainSpec("labor-abruption-watch", "Placental Abruption & Uterine Tachysystole Watch", "Obstetrics", ("FHR", "TOCO", "M_HR", "M_SBP", "SHOCK_IDX", "M_SPO2"), 4.0),
    "labor-amniotic-watch": DomainSpec("labor-amniotic-watch", "Amniotic Fluid Embolism Acute Cardiopulmonary Watch", "Obstetrics", ("M_SPO2", "M_SBP", "M_HR", "EtCO2", "FHR", "RESP"), 2.0),
    "labor-cord-prolapse-watch": DomainSpec("labor-cord-prolapse-watch", "Umbilical Cord Compression & Sudden Bradycardia", "Obstetrics", ("FHR", "FHR_VAR", "TOCO", "M_HR", "M_SPO2", "UA_PI"), 4.0),
    "maternal-sepsis-watch": DomainSpec("maternal-sepsis-watch", "Peripartum Chorioamnionitis & Maternal Sepsis", "Maternal-Fetal", ("CORE_TEMP_C", "M_HR", "M_SBP", "RESP", "LACTATE_MMOL", "FHR"), 1.0),
    "infant-choking-watch": DomainSpec("infant-choking-watch", "Infant Airway Obstruction & Acoustic Stridor Guard", "Infant Safety", ("RESP", "SpO2", "HR", "AUDIO_DB", "CHEST_IMP", "STILL_SEC"), 10.0),
    "infant-carseat-watch": DomainSpec("infant-carseat-watch", "Infant Car-Seat Positional Asphyxia & O2 Guard", "Infant Safety", ("SpO2", "RESP", "HR", "TILT_DEG", "CABIN_TEMP_C", "CO2_PPM"), 1.0),

    # ==========================================================================
    # THEATER 2: HOROLOG-PEDIATRIC — PICU, PEDIATRIC SPECIALTIES & SCHOOLS (+14)
    # ==========================================================================
    "ped-status-epilepticus": DomainSpec("ped-status-epilepticus", "Pediatric Status Epilepticus Continuous EEG Guard", "Ped Neurology", ("F3", "F4", "C3", "C4", "SpO2", "HR"), 64.0),
    "ped-tbi-icp-watch": DomainSpec("ped-tbi-icp-watch", "Pediatric Traumatic Brain Injury ICP/CPP Shield", "Ped Neuro-ICU", ("ICP", "CPP", "MAP", "HR", "SpO2", "EtCO2"), 5.0),
    "ped-kawasaki-watch": DomainSpec("ped-kawasaki-watch", "Pediatric Kawasaki / MIS-C Coronary & Shock Watch", "Ped Cardiology", ("CORE_TEMP_C", "HR", "SBP", "SpO2", "PERF_IDX", "ECG_ST"), 1.0),
    "ped-sickle-acs-watch": DomainSpec("ped-sickle-acs-watch", "Pediatric Sickle-Cell Acute Chest Syndrome Watch", "Ped Hematology", ("SpO2", "RESP", "HR", "CORE_TEMP_C", "HB_GDL", "SBP"), 1.0),
    "ped-appendicitis-watch": DomainSpec("ped-appendicitis-watch", "Pediatric Perforated Appendicitis Sepsis Watch", "Ped Surgery", ("CORE_TEMP_C", "HR", "RESP", "SBP", "SHOCK_IDX", "HRV_RMSSD"), 1.0),
    "ped-burn-watch": DomainSpec("ped-burn-watch", "Pediatric Burn Shock & Airway Edema Resuscitation", "Ped Burn Care", ("HR", "MAP", "SpO2", "COHB_PCT", "URINE_MLH", "CORE_TEMP_C"), 1.0),
    "ped-croup-stridor-watch": DomainSpec("ped-croup-stridor-watch", "Pediatric Croup / Epiglottitis Upper Airway Guard", "Ped Airway", ("RESP", "SpO2", "HR", "STRIDOR_DB", "RETRACT_IDX", "CORE_TEMP_C"), 5.0),
    "ped-onco-neutropenia": DomainSpec("ped-onco-neutropenia", "Pediatric Oncology Febrile Neutropenia Sepsis", "Ped Oncology", ("CORE_TEMP_C", "HR", "SBP", "RESP", "SpO2", "PERF_IDX"), 1.0),
    "ped-transplant-watch": DomainSpec("ped-transplant-watch", "Pediatric Organ Transplant Rejection & Shock Watch", "Ped Transplant", ("HR", "SBP", "CORE_TEMP_C", "SpO2", "LACTATE_MMOL", "URINE_MLH"), 1.0),
    "ped-concussion-watch": DomainSpec("ped-concussion-watch", "Youth Sports Impact Telemetry & Concussion Guard", "Youth Sports", ("ACCEL_G", "ROT_RADS", "HR", "PUPIL_MM", "GAIT_VAR", "SpO2"), 50.0),
    "school-air-co2-watch": DomainSpec("school-air-co2-watch", "School Classroom CO2, PM2.5, CO & Ventilation", "School Safety", ("CO2_PPM", "CO_PPM", "PM25", "ROOM_T_C", "RH_PCT", "AIRFLOW_MS"), 1.0),
    "school-water-fountain": DomainSpec("school-water-fountain", "School Drinking Fountain Lead, Cl2 & Boil-Order", "School Safety", ("PH", "CHLORINE", "TURBIDITY", "COND_US", "TEMP_C", "FLOW_LPS"), 1.0),
    "school-gym-heat-watch": DomainSpec("school-gym-heat-watch", "School Athletics WBGT Heatstroke & Hydration Guard", "Youth Sports", ("WBGT_C", "AMBIENT_C", "RH_PCT", "WIND_MS", "UV_INDEX", "SURF_TEMP_C"), 1.0),
    "youth-pool-chlorine": DomainSpec("youth-pool-chlorine", "Community Pool Chlorine Gas Leak & Drain Suction", "Child Recreation", ("CL_GAS_PPM", "PH", "ORP_MV", "SUCT_PSI", "WATER_TEMP_C", "CO2_PPM"), 1.0),

    # ==========================================================================
    # THEATER 3: HOROLOG-CRITICAL-CARE — ADULT ICU, ER, SURGERY & EMS (+14)
    # ==========================================================================
    "icu-ards-watch": DomainSpec("icu-ards-watch", "Adult ARDS Lung-Protective Driving Pressure Watch", "Critical Care", ("PIP_CMH2O", "PEEP_CMH2O", "SpO2", "EtCO2", "RESP", "HR"), 5.0),
    "icu-cardiogenic-shock": DomainSpec("icu-cardiogenic-shock", "Cardiogenic Shock & Impella/IABP Perfusion Watch", "Cardiac ICU", ("MAP", "SBP", "HR", "LACTATE_MMOL", "SpO2", "CVP_MMHG"), 2.0),
    "icu-aortic-dissection": DomainSpec("icu-aortic-dissection", "Acute Aortic Dissection Impulse & BP Asymmetry", "Vascular ICU", ("SBP", "DBP", "MAP", "HR", "BP_DIFF", "SpO2"), 5.0),
    "icu-hyperkalemia-watch": DomainSpec("icu-hyperkalemia-watch", "Lethal Hyperkalemia / Electrolyte Arrhythmia Guard", "Critical Care", ("K_MEQL", "QRS_MS", "HR", "ECG_II", "SBP", "PH_ARTERIAL"), 5.0),
    "icu-dka-adult-watch": DomainSpec("icu-dka-adult-watch", "Adult DKA / HHS Acidosis & Osmolarity Shift Watch", "Endocrine ICU", ("CGM_MGDL", "KETONE_MMOL", "PH_ARTERIAL", "K_MEQL", "HR", "RESP"), 1.0),
    "icu-liver-failure-watch": DomainSpec("icu-liver-failure-watch", "Fulminant Hepatic Failure & Cerebral Edema Watch", "Hepatology ICU", ("ICP", "MAP", "CGM_MGDL", "LACTATE_MMOL", "HR", "SpO2"), 1.0),
    "icu-rhabdo-aki-watch": DomainSpec("icu-rhabdo-aki-watch", "Crush Syndrome / Rhabdomyolysis Hyperkalemia Watch", "Trauma ICU", ("K_MEQL", "URINE_MLH", "HR", "SBP", "CORE_TEMP_C", "ECG_II"), 1.0),
    "icu-malignant-hyper": DomainSpec("icu-malignant-hyper", "OR Malignant Hyperthermia Rapid EtCO2/Temp Spike", "Anesthesia", ("EtCO2", "CORE_TEMP_C", "HR", "SpO2", "MAP", "K_MEQL"), 2.0),
    "icu-anaphylaxis-watch": DomainSpec("icu-anaphylaxis-watch", "Adult Perioperative Anaphylaxis Vasoplegia Watch", "Anesthesia", ("SBP", "MAP", "HR", "SpO2", "PIP_CMH2O", "EtCO2"), 2.0),
    "icu-air-embolism-watch": DomainSpec("icu-air-embolism-watch", "Venous Air Embolism Sudden EtCO2 Drop & Shock", "Neurosurgery", ("EtCO2", "MAP", "HR", "SpO2", "CVP_MMHG", "DOPPLER_DB"), 5.0),
    "icu-tamponade-watch": DomainSpec("icu-tamponade-watch", "Cardiac Tamponade Pulsus Paradoxus & Beck Triad", "Cardiac Surgery", ("SBP", "MAP", "CVP_MMHG", "HR", "SpO2", "PPG_PI"), 5.0),
    "er-carbon-monoxide": DomainSpec("er-carbon-monoxide", "ER Carbon Monoxide & Cyanide Smoke Inhalation", "Toxicology ER", ("COHB_PCT", "LACTATE_MMOL", "SpO2", "HR", "SBP", "RESP"), 1.0),
    "er-massive-transfusion": DomainSpec("er-massive-transfusion", "Massive Transfusion Protocol Hypocalcemia & Shock", "Trauma ER", ("SBP", "HR", "HB_GDL", "CORE_TEMP_C", "LACTATE_MMOL", "SpO2"), 2.0),
    "flight-medevac-watch": DomainSpec("flight-medevac-watch", "Helicopter Medevac Altitude Hypoxia & Pneumothorax", "Air EMS", ("SpO2", "CABIN_PSI", "HR", "SBP", "EtCO2", "PIP_CMH2O"), 5.0),

    # ==========================================================================
    # THEATER 4: HOROLOG-CHRONIC-HOME — HOME MED, ELDER & ASSISTIVE (+14)
    # ==========================================================================
    "home-cpap-apnea-watch": DomainSpec("home-cpap-apnea-watch", "Home CPAP/BiPAP Mask Leak & Central Apnea Guard", "Sleep Medicine", ("FLOW_LPM", "PEEP_CMH2O", "SpO2", "HR", "RESP", "CO2_PPM"), 5.0),
    "home-oxygen-conc-watch": DomainSpec("home-oxygen-conc-watch", "Home Oxygen Concentrator Purity & Fire/Flow Guard", "Home Respiratory", ("O2_PURITY", "FLOW_LPM", "SpO2", "HR", "ROOM_T_C", "UPS_SOC"), 1.0),
    "home-dialysis-watch": DomainSpec("home-dialysis-watch", "Home Hemodialysis Needle-Dislodgement & Air Guard", "Home Nephrology", ("VENOUS_PSI", "BLOOD_LEAK", "SBP", "HR", "FLOW_LPM", "SpO2"), 5.0),
    "home-lvad-pump-watch": DomainSpec("home-lvad-pump-watch", "Home LVAD Heart Pump Power, Suction & Clot Guard", "Home Cardiology", ("PUMP_RPM", "FLOW_LPM", "PUMP_WATTS", "MAP", "BATT_V", "HR"), 5.0),
    "home-trach-vent-watch": DomainSpec("home-trach-vent-watch", "Home Pediatric/Adult Tracheostomy Disconnect Guard", "Home Airway", ("PIP_CMH2O", "EtCO2", "SpO2", "RESP", "HR", "UPS_SOC"), 10.0),
    "home-afib-stroke-watch": DomainSpec("home-afib-stroke-watch", "Ambulatory Silent AFib & Rapid Ventricular Rate", "Home Cardiology", ("HR", "HRV_RMSSD", "PPG_PI", "SpO2", "SBP", "ACCEL_Z"), 5.0),
    "home-heart-failure": DomainSpec("home-heart-failure", "Home CHF Fluid Overload & Orthopnea Early Warning", "Home Cardiology", ("RESP", "SpO2", "HR", "THOR_IMP", "SBP", "WEIGHT_KG"), 1.0),
    "home-copd-exacerbation": DomainSpec("home-copd-exacerbation", "Home COPD Hypercapnia & Exacerbation Shield", "Home Pulmonology", ("SpO2", "RESP", "HR", "CO2_TCP", "PM25", "ROOM_T_C"), 1.0),
    "elder-fall-impact-watch": DomainSpec("elder-fall-impact-watch", "Solo Elder Hard-Fall Impact & Long-Lie Rescue", "Geriatrics", ("ACCEL_G", "STILL_SEC", "HR", "SpO2", "SKIN_T_C", "ROOM_T_C"), 10.0),
    "elder-wandering-cold": DomainSpec("elder-wandering-cold", "Dementia Wandering Hypothermia & Geofence Guard", "Memory Care", ("SKIN_T_C", "AMBIENT_C", "HR", "STEP_RT", "BATT_V", "DOOR_OPEN"), 1.0),
    "elder-med-adherence": DomainSpec("elder-med-adherence", "Smart Dispenser Double-Dose & Vital Drift Guard", "Geriatrics", ("DOSE_CNT", "HR", "SBP", "CGM_MGDL", "SpO2", "STILL_SEC"), 1.0),
    "home-cgm-nocturnal": DomainSpec("home-cgm-nocturnal", "Nocturnal Dead-in-Bed Severe Hypoglycemia Shield", "Home Endocrine", ("CGM_MGDL", "CGM_ROC", "HR", "EDA_US", "SKIN_T_C", "SpO2"), 1.0),
    "home-seizure-mat-watch": DomainSpec("home-seizure-mat-watch", "Bedside Tonic-Clonic Seizure & Post-Ictal Apnea", "Home Epilepsy", ("MAT_VIB", "RESP", "SpO2", "HR", "EDA_US", "AUDIO_DB"), 10.0),
    "home-heating-co-watch": DomainSpec("home-heating-co-watch", "Winter Space-Heater / Furnace CO & Fire Shield", "Home Safety", ("CO_PPM", "SMOKE_OPT", "ROOM_T_C", "O2_PCT", "CH4_LEL", "CO2_PPM"), 1.0),

    # ==========================================================================
    # THEATER 5: HOROLOG-PUBLIC-HEALTH — WATER, FOOD, PHARMA & EPIDEMICS (+14)
    # ==========================================================================
    "municipal-water-main": DomainSpec("municipal-water-main", "Municipal Water Main Pressure Loss & Backflow", "Water Utility", ("LINE_PSI", "CHLORINE", "TURBIDITY", "PH", "FLOW_LPS", "COND_US"), 1.0),
    "dialysis-water-ro": DomainSpec("dialysis-water-ro", "Hospital Dialysis RO Water Chloramine & Endotoxin", "Clinical Water", ("CHLORINE", "COND_US", "PH", "TEMP_C", "DIFF_PSI", "TOC_PPB"), 1.0),
    "infant-milk-bank-watch": DomainSpec("infant-milk-bank-watch", "Human Donor Milk Freezer & Thaw-Integrity Guard", "Maternal Health", ("PROBE_1_C", "PROBE_2_C", "DOOR_OPEN", "UPS_SOC", "AMBIENT_C", "PH"), 1.0),
    "vaccine-ultra-cold": DomainSpec("vaccine-ultra-cold", "Ultra-Low (-80C) mRNA/Biologic Freezer Guard", "Immunization", ("ULT_TEMP_C", "AMBIENT_C", "COMP_AMPS", "DOOR_OPEN", "UPS_SOC", "CO2_BACKUP"), 1.0),
    "insulin-supply-chain": DomainSpec("insulin-supply-chain", "Clinic & Pharmacy Insulin Cold-Chain Freeze/Heat", "Pharma Supply", ("PROBE_1_C", "PROBE_2_C", "RH_PCT", "DOOR_OPEN", "UPS_SOC", "TILT_DEG"), 1.0),
    "hospital-neg-pressure": DomainSpec("hospital-neg-pressure", "Airborne Isolation Room (TB/Ebola) Neg-Pressure", "Infection Control", ("DIFF_PA", "ACH_RATE", "CO2_PPM", "PM25", "DOOR_OPEN", "TEMP_C"), 1.0),
    "hospital-sterilizer": DomainSpec("hospital-sterilizer", "Surgical Autoclave Sterilization Cycle Integrity", "Infection Control", ("STEAM_C", "CHAMBER_PSI", "VAC_KPA", "COND_US", "DOOR_LOCK", "CYCLE_SEC"), 1.0),
    "hospital-med-gas-n2o": DomainSpec("hospital-med-gas-n2o", "Hospital Medical Gas Manifold (O2/N2O/Air) Cross", "Clinical Infra", ("O2_LINE_PSI", "O2_PURITY", "N2O_PSI", "VAC_KPA", "CO_PPM", "DEW_PT_C"), 1.0),
    "school-cafeteria-cold": DomainSpec("school-cafeteria-cold", "School Cafeteria Walk-In Cooler & Botulism Guard", "Food Safety", ("PROBE_1_C", "PROBE_2_C", "DOOR_OPEN", "RH_PCT", "COMP_AMPS", "UPS_SOC"), 1.0),
    "meat-slaughter-cold": DomainSpec("meat-slaughter-cold", "Cold-Chain Meat Processing & Listeria Thermal", "Food Safety", ("PROBE_1_C", "PROBE_2_C", "PH", "AIRFLOW_MS", "RH_PCT", "DOOR_OPEN"), 1.0),
    "wastewater-pathogen": DomainSpec("wastewater-pathogen", "City Wastewater Flow, pH & Outbreak Bio-Sentinel", "Epidemiology", ("FLOW_LPS", "PH", "TURBIDITY", "TEMP_C", "COND_US", "NH4_MGL"), 1.0),
    "clinic-solar-vaccine": DomainSpec("clinic-solar-vaccine", "Off-Grid Rural Solar Clinic Vaccine & O2 Guard", "Global Health", ("PROBE_1_C", "UPS_SOC", "SOLAR_W", "O2_PURITY", "AMBIENT_C", "BATT_V"), 1.0),
    "refugee-camp-water": DomainSpec("refugee-camp-water", "Humanitarian Camp Bladder Chlorination & Cholera", "Humanitarian", ("CHLORINE", "TURBIDITY", "PH", "FLOW_LPS", "TANK_LVL", "TEMP_C"), 1.0),
    "heat-cooling-center": DomainSpec("heat-cooling-center", "Public Cooling Center HVAC, Power & Occupancy", "Disaster Health", ("ROOM_T_C", "WBGT_C", "CO2_PPM", "UPS_SOC", "PDU_KW", "RH_PCT"), 1.0),

    # ==========================================================================
    # THEATER 6: HOROLOG-ENVIRONMENT — AIR, TOXINS, WILDFIRE SMOKE & ECO (+14)
    # ==========================================================================
    "fenceline-benzene-watch": DomainSpec("fenceline-benzene-watch", "Refinery Fenceline Benzene, SO2 & H2S Community", "Air Toxics", ("VOC_PPB", "SO2_PPM", "H2S_PPM", "WIND_MS", "PM25", "TEMP_C"), 1.0),
    "school-radon-basement": DomainSpec("school-radon-basement", "School/Home Sub-Slab Radon & Vapor Intrusion", "Indoor Toxics", ("RADON_BQ", "DIFF_PA", "CO2_PPM", "RH_PCT", "TEMP_C", "VOC_PPB"), 1.0),
    "wildfire-pm25-indoor": DomainSpec("wildfire-pm25-indoor", "Wildfire Smoke HEPA Filtration & Infiltration", "Air Quality", ("PM25", "PM10", "CO_PPM", "CO2_PPM", "DIFF_PA", "FAN_AMPS"), 1.0),
    "urban-ozone-smog-watch": DomainSpec("urban-ozone-smog-watch", "Urban Ground-Level Ozone & NO2 Pediatric Alert", "Air Quality", ("O3_PPB", "NO2_PPM", "PM25", "TEMP_C", "UV_INDEX", "WIND_MS"), 1.0),
    "landfill-methane-watch": DomainSpec("landfill-methane-watch", "Landfill Subsurface Methane Migration & Fire", "Environmental", ("CH4_PCT", "CO_PPM", "H2S_PPM", "GROUND_T", "BARO_HPA", "O2_PCT"), 1.0),
    "acid-mine-drainage": DomainSpec("acid-mine-drainage", "Tailings Pond Acid Mine Drainage & Heavy Metals", "Watershed", ("PH", "COND_US", "TURBIDITY", "ORP_MV", "FLOW_LPS", "POND_LVL"), 1.0),
    "coral-ocean-hypoxia": DomainSpec("coral-ocean-hypoxia", "Coastal Dead-Zone Hypoxia & Marine Heatwave", "Marine Eco", ("DO_MGL", "WATER_TEMP_C", "PH", "SALINITY", "CHLA_UGL", "CURR_MS"), 1.0),
    "river-oil-spill-watch": DomainSpec("river-oil-spill-watch", "River Hydrocarbon Fluorescence & Intake Protection", "Watershed", ("PAH_UGL", "TURBIDITY", "DO_MGL", "FLOW_MS", "PH", "TEMP_C"), 1.0),
    "pesticide-drift-watch": DomainSpec("pesticide-drift-watch", "Agricultural Spray Drift Near Rural Schools", "Ag Toxics", ("VOC_PPB", "PM10", "WIND_MS", "TEMP_C", "RH_PCT", "INV_GRAD"), 1.0),
    "volcanic-vog-so2-watch": DomainSpec("volcanic-vog-so2-watch", "Volcanic Vog SO2 & Fine Acid Aerosol Shield", "Air Quality", ("SO2_PPM", "PM25", "H2S_PPM", "WIND_MS", "RH_PCT", "TEMP_C"), 1.0),
    "urban-heat-island": DomainSpec("urban-heat-island", "Neighborhood Nighttime Heat-Island Mortality Guard", "Climate Health", ("AMBIENT_C", "WBGT_C", "SURF_TEMP_C", "RH_PCT", "WIND_MS", "PM25"), 1.0),
    "mold-damp-housing": DomainSpec("mold-damp-housing", "Public Housing Chronic Dampness & Asthma Mold Risk", "Housing Health", ("RH_PCT", "DEW_PT_C", "ROOM_T_C", "CO2_PPM", "PM25", "VOC_PPB"), 1.0),
    "arctic-permafrost-thaw": DomainSpec("arctic-permafrost-thaw", "Permafrost Subsidence & Methane Release Watch", "Cryosphere", ("GROUND_T", "CH4_PCT", "TILT_DEG", "SOIL_MOIST", "DISP_MM", "AMBIENT_C"), 1.0),
    "glacial-lake-glof": DomainSpec("glacial-lake-glof", "Glacial Lake Outburst Flood (GLOF) Moraine Watch", "Cryosphere", ("LAKE_LVL", "PORE_KPA", "SEISMIC_Z", "FLOW_CMS", "TILT_DEG", "TEMP_C"), 1.0),

    # ==========================================================================
    # THEATER 7: HOROLOG-DISASTER — SEISMIC, FLOOD, STORM & EXTREME (+14)
    # ==========================================================================
    "flash-flood-culvert": DomainSpec("flash-flood-culvert", "Urban Underpass & Low-Water Crossing Flash Flood", "Flood Safety", ("WATER_CM", "RAIN_MMH", "FLOW_MS", "SOIL_MOIST", "BARO_HPA", "TURBIDITY"), 1.0),
    "tsunami-coastal-siren": DomainSpec("tsunami-coastal-siren", "Near-Field Coastal Tsunami Runup & Siren Health", "Tsunami Safety", ("TIDE_M", "WAVE_H_CM", "PGA_G", "BATT_V", "LINK_SNR", "CURR_MS"), 2.0),
    "wildfire-ember-spot": DomainSpec("wildfire-ember-spot", "WUI Wildfire Ember-Storm & Roof Ignition Guard", "Wildfire Safety", ("IR_TEMP_C", "PM25", "WIND_MS", "RH_PCT", "CO_PPM", "VPD_KPA"), 1.0),
    "debris-flow-burnscar": DomainSpec("debris-flow-burnscar", "Post-Fire Burn-Scar Mudslide & Debris Flow", "Geohazards", ("RAIN_MMH", "PORE_KPA", "GEO_Z", "FLOW_CMS", "SOIL_MOIST", "ACOUSTIC"), 5.0),
    "derecho-wind-watch": DomainSpec("derecho-wind-watch", "Severe Derecho Straight-Line Wind & Gust Front", "Severe Weather", ("WIND_MS", "BARO_HPA", "TEMP_C", "RAIN_MMH", "EFIELD_KVM", "RH_PCT"), 1.0),
    "blizzard-whiteout-watch": DomainSpec("blizzard-whiteout-watch", "Highway Blizzard Whiteout & Windchill Survival", "Winter Hazard", ("VIS_M", "WIND_MS", "TEMP_C", "SNOW_CM", "BARO_HPA", "RH_PCT"), 1.0),
    "hail-supercell-watch": DomainSpec("hail-supercell-watch", "Supercell Mesocyclone & Giant Hail Impact Watch", "Severe Weather", ("BARO_HPA", "WIND_MS", "HAIL_IMP", "EFIELD_KVM", "TEMP_C", "RAIN_MMH"), 2.0),
    "dam-spillway-gate": DomainSpec("dam-spillway-gate", "Hydroelectric Dam Spillway Seepage & Uplift Guard", "Dam Safety", ("PORE_KPA", "SEEP_LPS", "LAKE_LVL", "TILT_DEG", "STRAIN_1", "VIB_RMS"), 1.0),
    "levee-piping-watch": DomainSpec("levee-piping-watch", "River Levee Internal Erosion & Boil Detection", "Flood Control", ("PORE_KPA", "RIVER_STAGE", "GROUND_T", "TURBIDITY", "TILT_DEG", "SOIL_MOIST"), 1.0),
    "coastal-cliff-collapse": DomainSpec("coastal-cliff-collapse", "Coastal Bluff Wave-Undercut & Rockfall Watch", "Geohazards", ("DISP_MM", "TILT_DEG", "WAVE_H_CM", "ACOUSTIC", "PORE_KPA", "RAIN_MMH"), 2.0),
    "rockfall-highway-net": DomainSpec("rockfall-highway-net", "Mountain Highway Rockfall Barrier Impact & Strain", "Geohazards", ("STRAIN_1", "ACCEL_Z", "TILT_DEG", "TEMP_C", "RAIN_MMH", "DISP_MM"), 10.0),
    "tornado-shelter-air": DomainSpec("tornado-shelter-air", "Underground Tornado Safe-Room CO2 & Pressure", "Disaster Shelter", ("CO2_PPM", "O2_PCT", "BARO_HPA", "ROOM_T_C", "UPS_SOC", "DOOR_LOCK"), 1.0),
    "solar-emp-grid-watch": DomainSpec("solar-emp-grid-watch", "Extreme Geomagnetic Storm Transformer Saturation", "Space Weather", ("GIC_AMPS", "XFMR_TEMP", "BZ_NT", "KP_IDX", "FREQ_HZ", "THD_PCT"), 1.0),
    "meteor-infrasound-net": DomainSpec("meteor-infrasound-net", "Bolide Airburst & Shockwave Overpressure Sentinel", "Planetary Watch", ("INFRA_DB", "BARO_HPA", "GEO_Z", "OPT_FLUX", "WIND_MS", "ACOUSTIC"), 10.0),

    # ==========================================================================
    # THEATER 8: HOROLOG-ENERGY-GRID — POWER, STORAGE, NUCLEAR & OIL/GAS (+14)
    # ==========================================================================
    "bess-megapack-fire": DomainSpec("bess-megapack-fire", "Grid-Scale BESS Off-Gas H2/CO Thermal Runaway", "Energy Storage", ("H2_PPM", "CO_PPM", "CELL_TEMP_C", "CELL_V_MIN", "CELL_V_MAX", "SMOKE_OPT"), 1.0),
    "hospital-ups-generator": DomainSpec("hospital-ups-generator", "Hospital Emergency Generator & ATS Transfer Shield", "Critical Power", ("GEN_FREQ_HZ", "UPS_SOC", "COOLANT_T", "OIL_PSI", "PDU_KW", "BATT_V"), 2.0),
    "hydrogen-electrolyzer": DomainSpec("hydrogen-electrolyzer", "Green Hydrogen Electrolyzer H2/O2 Crossover Guard", "Clean Energy", ("H2_PPM", "O2_PCT", "STACK_C", "LINE_PSI", "CELL_V_MAX", "FLOW_LPM"), 2.0),
    "lng-cryo-tank-watch": DomainSpec("lng-cryo-tank-watch", "LNG Cryogenic Tank Rollover & Boil-Off Pressure", "Energy Safety", ("TANK_PSI", "CH4_PCT", "CRYO_T_C", "FLOW_RATE", "LEVEL_PCT", "VALVE_POS"), 1.0),
    "wind-turbine-blade": DomainSpec("wind-turbine-blade", "Offshore Wind Turbine Gearbox, Ice & Blade Fatigue", "Renewables", ("VIB_RMS", "STRAIN_1", "GEAR_T_C", "WIND_MS", "ICE_MM", "ROTOR_RPM"), 10.0),
    "solar-inverter-arc": DomainSpec("solar-inverter-arc", "Rooftop/School Solar DC Arc-Fault & Rapid Shutdown", "Renewables", ("DC_AMPS", "DC_VOLTS", "ARC_DB", "INV_TEMP_C", "INSUL_MOHM", "FREQ_HZ"), 10.0),
    "hydro-penstock-watch": DomainSpec("hydro-penstock-watch", "Hydro Turbine Penstock Water-Hammer & Cavitation", "Hydropower", ("LINE_PSI", "VIB_RMS", "FLOW_CMS", "BEARING_C", "STRAIN_1", "ROTOR_RPM"), 10.0),
    "geothermal-well-h2s": DomainSpec("geothermal-well-h2s", "Geothermal Wellhead Blowout & H2S Plume Guard", "Geothermal", ("H2S_PPM", "WELL_PSI", "OUTLET_C", "FLOW_RATE", "GEO_Z", "VALVE_POS"), 2.0),
    "overhead-line-sag": DomainSpec("overhead-line-sag", "Wildfire-Zone Transmission Line Sag & Vegetation", "Power Grid", ("LINE_T_C", "SAG_M", "I_LINE", "WIND_MS", "AMBIENT_C", "ARC_DB"), 2.0),
    "underground-vault-fire": DomainSpec("underground-vault-fire", "City Underground Cable Vault Explosion & CO Guard", "Urban Grid", ("CO_PPM", "H2_PPM", "VAULT_T_C", "SMOKE_OPT", "I_LINE", "WATER_CM"), 1.0),
    "district-steam-pipe": DomainSpec("district-steam-pipe", "Urban District Steam Pipe Water-Hammer & Rupture", "Urban Energy", ("STEAM_C", "LINE_PSI", "VIB_RMS", "ACOUSTIC", "FLOW_RATE", "VAULT_T_C"), 5.0),
    "nuclear-spent-fuel": DomainSpec("nuclear-spent-fuel", "Spent Fuel Pool Level, Cooling & Radiation Guard", "Nuclear Safety", ("POOL_LVL", "OUTLET_C", "RAD_USVH", "COOL_FLOW", "UPS_SOC", "H2_PPM"), 1.0),
    "microgrid-island-watch": DomainSpec("microgrid-island-watch", "Community Microgrid Islanding Frequency & Sync", "Microgrid", ("FREQ_HZ", "ROCOF_HZS", "UPS_SOC", "PDU_KW", "V_PHASE_A", "THD_PCT"), 10.0),
    "refinery-flare-watch": DomainSpec("refinery-flare-watch", "Petrochemical Flare Flameout & Relief Valve Watch", "Process Safety", ("FLAME_IR", "LINE_PSI", "H2S_PPM", "CH4_PCT", "SO2_PPM", "FLOW_RATE"), 2.0),

    # ==========================================================================
    # THEATER 9: HOROLOG-TRANSIT-MOBILITY — RAIL, AIR, SEA, ROADS & BUSES (+14)
    # ==========================================================================
    "rail-track-buckle": DomainSpec("rail-track-buckle", "Heatwave Rail Track Thermal Buckling & Derailment", "Rail Safety", ("RAIL_T_C", "STRAIN_1", "DISP_MM", "VIB_RMS", "AMBIENT_C", "TILT_DEG"), 5.0),
    "rail-grade-crossing": DomainSpec("rail-grade-crossing", "Railroad Grade Crossing Gate, Power & Radar Guard", "Rail Safety", ("GATE_POS", "BATT_V", "TRACK_V", "RADAR_OBJ", "LINK_SNR", "LAMP_AMPS"), 5.0),
    "metro-third-rail": DomainSpec("metro-third-rail", "Subway Tunnel Smoke, Third-Rail Arc & Crowd Air", "Transit Safety", ("SMOKE_OPT", "CO_PPM", "DC_AMPS", "AIRFLOW_MS", "TEMP_C", "VIS_M"), 2.0),
    "schoolbus-brake-watch": DomainSpec("schoolbus-brake-watch", "School Bus Air-Brake Pressure, Wheel Temp & Tires", "Child Transit", ("BRAKE_PSI", "WHEEL_T_C", "TIRE_PSI", "SPEED_KPH", "ACCEL_Z", "BATT_V"), 5.0),
    "hazmat-tanker-watch": DomainSpec("hazmat-tanker-watch", "Highway Hazmat Tanker Rollover, Valve & Leak Guard", "Hazmat Transit", ("ROLL_DEG", "TANK_PSI", "VALVE_POS", "BRAKE_PSI", "WHEEL_T_C", "VOC_PPB"), 5.0),
    "ferry-lithium-deck": DomainSpec("ferry-lithium-deck", "Ro-Ro Ferry Vehicle Deck EV Thermal Runaway Guard", "Maritime Safety", ("IR_TEMP_C", "H2_PPM", "CO_PPM", "SMOKE_OPT", "ROLL_DEG", "BILGE_LVL"), 1.0),
    "port-crane-wind": DomainSpec("port-crane-wind", "Seaport Container Crane Storm Gust & Anti-Sway", "Maritime Infra", ("WIND_MS", "LOAD_PCT", "BOOM_TILT", "BRAKE_T_C", "ROPE_TENS", "VIB_RMS"), 5.0),
    "runway-ice-friction": DomainSpec("runway-ice-friction", "Airport Runway Black-Ice Friction & Wind-Shear", "Aviation Safety", ("SURF_TEMP_C", "FRICT_MU", "ICE_MM", "WIND_MS", "VIS_M", "RAIN_MMH"), 2.0),
    "aircraft-battery-watch": DomainSpec("aircraft-battery-watch", "Avionics & Cargo-Hold Li-Ion Thermal Fire Guard", "Aviation Safety", ("CELL_TEMP_C", "SMOKE_OPT", "CO_PPM", "CABIN_PSI", "CELL_V_MAX", "BATT_I"), 5.0),
    "cablecar-gondola-watch": DomainSpec("cablecar-gondola-watch", "Aerial Tramway / Gondola Cable Slip & Wind Guard", "Transit Safety", ("ROPE_TENS", "WIND_MS", "SPEED_MS", "BRAKE_T_C", "VIB_RMS", "TILT_DEG"), 5.0),
    "suspension-bridge-wind": DomainSpec("suspension-bridge-wind", "Suspension Bridge Flutter, Cable Tension & Ice", "Civil Structures", ("ACCEL_Z", "STRAIN_1", "WIND_MS", "ROPE_TENS", "TILT_DEG", "TEMP_C"), 10.0),
    "parking-garage-load": DomainSpec("parking-garage-load", "Aging Parking Structure Slab Crack & Rebar Strain", "Civil Structures", ("STRAIN_1", "DISP_MM", "TILT_DEG", "ACOUSTIC", "VIB_RMS", "TEMP_C"), 2.0),
    "ev-tunnel-charging": DomainSpec("ev-tunnel-charging", "Underground Garage EV Thermal & HF-Gas Shield", "Urban Transit", ("CO_PPM", "H2_PPM", "SMOKE_OPT", "IR_TEMP_C", "AIRFLOW_MS", "VIS_M"), 1.0),
    "ambulance-fleet-watch": DomainSpec("ambulance-fleet-watch", "EMS Ambulance Medical O2, Inverter & Med-Fridge", "EMS Fleet", ("O2_LINE_PSI", "PROBE_1_C", "UPS_SOC", "BATT_V", "CABIN_TEMP_C", "BRAKE_PSI"), 1.0),

    # ==========================================================================
    # THEATER 10: HOROLOG-WORKER-INDUSTRY — MINES, HAZMAT & FIRST RESPONDERS (+14)
    # ==========================================================================
    "firefighter-mayday": DomainSpec("firefighter-mayday", "Interior Firefighter PASS Motionless, Core-T & Air", "First Responder", ("SCBA_PSI", "HR_BPM", "CORE_T_EST", "STILL_SEC", "CO_PPM", "AMBIENT_C"), 2.0),
    "wildland-crew-watch": DomainSpec("wildland-crew-watch", "Wildland Hotshot Crew Heat-Strain, CO & Wind Shift", "First Responder", ("CORE_T_EST", "HR_BPM", "CO_PPM", "PM25", "WIND_MS", "AMBIENT_C"), 1.0),
    "diver-commercial-watch": DomainSpec("diver-commercial-watch", "Commercial Saturation Diver Gas, Depth & Hypoxia", "Diving Safety", ("O2_KPA", "CO2_KPA", "DEPTH_M", "HR_BPM", "WATER_TEMP_C", "LINE_PSI"), 2.0),
    "trench-collapse-watch": DomainSpec("trench-collapse-watch", "Excavation Trench Wall Tilt & Soil Pore-Pressure", "Construction", ("SOIL_TILT", "DISP_MM", "PORE_KPA", "VIB_RMS", "ACOUSTIC", "SOIL_MOIST"), 5.0),
    "scaffold-wind-load": DomainSpec("scaffold-wind-load", "High-Rise Mast-Climber Scaffold Anchor & Wind", "Construction", ("ANCHOR_ST", "WIND_MS", "TILT_DEG", "LOAD_PCT", "VIB_RMS", "BRAKE_T_C"), 5.0),
    "chem-chlorine-plant": DomainSpec("chem-chlorine-plant", "Chlor-Alkali Plant Cl2 / HCl Scrubber Leak Shield", "Chemical Safety", ("CL_GAS_PPM", "LINE_PSI", "FLOW_RATE", "PH", "WIND_MS", "TEMP_C"), 2.0),
    "chem-cyanide-plating": DomainSpec("chem-cyanide-plating", "Electroplating & Lab HCN / Acid-Mix Gas Guard", "Chemical Safety", ("HCN_PPM", "PH", "AIRFLOW_MS", "O2_PCT", "TEMP_C", "CO_PPM"), 2.0),
    "foundry-molten-metal": DomainSpec("foundry-molten-metal", "Steel Foundry Ladle Water-Steam Explosion Guard", "Heavy Industry", ("IR_TEMP_C", "RH_PCT", "CO_PPM", "H2_PPM", "CRANE_LOAD", "VIB_RMS"), 5.0),
    "sawmill-dust-spark": DomainSpec("sawmill-dust-spark", "Wood/Metal Dust Collector Spark & Deflagration", "Industrial Safety", ("DUST_MGM3", "IR_SPARK", "CO_PPM", "DIFF_PA", "TEMP_C", "AIRFLOW_MS"), 10.0),
    "manure-pit-h2s-watch": DomainSpec("manure-pit-h2s-watch", "Farm Manure Pit Lethal H2S/CH4 Agitation Shield", "Ag Safety", ("H2S_PPM", "CH4_PCT", "CO2_PPM", "O2_PCT", "WIND_MS", "TEMP_C"), 1.0),
    "cold-room-entrapment": DomainSpec("cold-room-entrapment", "Walk-In Freezer Worker Entrapment & Hypothermia", "Worker Safety", ("PROBE_1_C", "DOOR_OPEN", "MOTION_CNT", "NH3_PPM", "CO2_PPM", "STILL_SEC"), 1.0),
    "shipyard-welding-fume": DomainSpec("shipyard-welding-fume", "Ship Hull Confined-Space Welding O2/O3/NO2 Guard", "Marine Industry", ("O2_PCT", "CO_PPM", "NO2_PPM", "O3_PPB", "AIRFLOW_MS", "TEMP_C"), 1.0),
    "biolab-bsl3-watch": DomainSpec("biolab-bsl3-watch", "BSL-3 Containment Airlock Neg-Pressure & HEPA", "Biosafety", ("DIFF_PA", "AIRFLOW_MS", "PART_05U", "DOOR_LOCK", "UPS_SOC", "TEMP_C"), 2.0),
    "semiconductor-silanes": DomainSpec("semiconductor-silanes", "Fab Pyrophoric Silane / Arsine / HF Gas Exhaust", "High-Tech Safety", ("H2_PPM", "TOX_PPB", "DIFF_PA", "AIRFLOW_MS", "IR_SPARK", "TEMP_C"), 5.0),

    # ==========================================================================
    # THEATER 11: HOROLOG-CYBER-INFRA — HOSPITAL IT, 911, TELECOM & SCADA (+14)
    # ==========================================================================
    "hospital-ehr-ransom": DomainSpec("hospital-ehr-ransom", "Hospital EHR / PACS Ransomware Encryption Burst", "Health Cyber", ("IO_ENTROPY", "WRITE_IOPS", "AUTH_FAIL", "LATENCY_MS", "CPU_TEMP", "PKT_LOSS"), 2.0),
    "med-device-network": DomainSpec("med-device-network", "ICU Infusion-Pump VLAN Packet Spoofing & Jitter", "Med-IoT Cyber", ("PKT_JITTER", "CRC_ERR", "CMD_DELTA", "PKT_LOSS", "RTT_MS", "AUTH_FAIL"), 5.0),
    "dispatch-911-psap": DomainSpec("dispatch-911-psap", "911 Emergency Dispatch Trunk, Queue & Power Guard", "Public Safety IT", ("CALL_Q_SEC", "DROP_RATE", "RTT_MS", "UPS_SOC", "CPU_LOAD", "LINK_SNR"), 2.0),
    "water-scada-dosing": DomainSpec("water-scada-dosing", "Water Plant NaOH/Chlorine PLC Dosing Tamper Guard", "Water Cyber", ("CMD_DELTA", "PH", "CHLORINE", "VALVE_POS", "CRC_ERR", "PKT_JITTER"), 2.0),
    "grid-synchrophasor": DomainSpec("grid-synchrophasor", "Grid PMU Synchrophasor GPS Spoof & Replay Guard", "Grid Cyber", ("CLK_DRIFT", "FREQ_HZ", "PHASE_DEG", "PKT_LOSS", "CNO_DBHZ", "CRC_ERR"), 10.0),
    "atc-adsb-spoof-watch": DomainSpec("atc-adsb-spoof-watch", "Air Traffic ADS-B Ghost-Target & RF Jamming Guard", "Aviation Cyber", ("RF_NOISE", "DOP_VAL", "CLK_SKEW", "GHOST_CNT", "LINK_SNR", "PKT_LOSS"), 5.0),
    "maritime-ais-spoof": DomainSpec("maritime-ais-spoof", "Shipping Lane AIS/GNSS Collision Spoofing Guard", "Maritime Cyber", ("IMU_DIFF", "CLK_DRIFT", "CNO_DBHZ", "RADAR_CONF", "SPEED_KTS", "HDG_DIFF"), 2.0),
    "telecom-cell-tower": DomainSpec("telecom-cell-tower", "Disaster-Zone Cell Tower Backhaul & Battery Guard", "Telecom Infra", ("UPS_SOC", "BATT_V", "LINK_SNR", "PKT_LOSS", "CAB_TEMP_C", "VSWR_VAL"), 1.0),
    "subsea-cable-watch": DomainSpec("subsea-cable-watch", "Subsea Fiber Repeater Power-Feed & Anchor Drag", "Global Infra", ("OPT_DB", "LINE_V", "LINE_I", "RTT_MS", "PKT_LOSS", "SEISMIC_Z"), 2.0),
    "satellite-ground-link": DomainSpec("satellite-ground-link", "Emergency Satcom Ground Station Lock & Rain-Fade", "Space Infra", ("CNO_DBHZ", "LINK_SNR", "BER_LOG", "ANT_ERR", "UPS_SOC", "TEMP_C"), 2.0),
    "datacenter-chiller": DomainSpec("datacenter-chiller", "Hospital/Cloud Chiller Plant Thermal & Leak Guard", "Critical Infra", ("COOLANT_T", "FLOW_LPS", "LEAK_OHM", "DIFF_PSI", "PDU_KW", "UPS_SOC"), 1.0),
    "ntp-time-integrity": DomainSpec("ntp-time-integrity", "Clinical/Financial PTP/NTP Clock-Skew Tamper", "Time Security", ("CLK_SKEW", "CLK_DRIFT", "RTT_MS", "STRATUM", "PKT_JITTER", "CNO_DBHZ"), 2.0),
    "tls-cert-outage-watch": DomainSpec("tls-cert-outage-watch", "Critical API Handshake Failure & BGP Route Hijack", "Net Integrity", ("TLS_ERR_RT", "BGP_CHURN", "RTT_MS", "PKT_LOSS", "HTTP_5XX", "DNS_MS"), 2.0),
    "iot-firmware-tamper": DomainSpec("iot-firmware-tamper", "Safety-Sensor Fleet Hash, Power-Sidechannel & Drift", "IoT Security", ("HASH_OK", "CURR_MA", "CLK_SKEW", "NODE_TEMP", "PKT_LOSS", "CRC_ERR"), 2.0),

    # ==========================================================================
    # THEATER 12: HOROLOG-AI-ROBOTICS — AUTONOMOUS MED, ROBOTS & ALIGNMENT (+14)
    # ==========================================================================
    "ai-triage-bias-watch": DomainSpec("ai-triage-bias-watch", "Clinical AI Triage Calibration & Silent-Miss Guard", "Medical AI", ("CALIB_ECE", "OOD_SCORE", "FALSE_NEG", "LATENCY_MS", "TOK_ENTROPY", "NAN_RATE"), 1.0),
    "ai-radiology-drift": DomainSpec("ai-radiology-drift", "Diagnostic Imaging AI Scanner-Shift & OOD Shield", "Medical AI", ("OOD_SCORE", "EMBED_DRIFT", "CONF_MEAN", "LATENCY_MS", "CONTRAST_Z", "NAN_RATE"), 1.0),
    "ai-sepsis-model-watch": DomainSpec("ai-sepsis-model-watch", "Hospital Sepsis-ML Input-Missingness & Drift Guard", "Medical AI", ("MISS_RATE", "CALIB_ECE", "OOD_SCORE", "ALERT_RATE", "LATENCY_MS", "OUTLIER_Z"), 1.0),
    "ai-agent-tool-guard": DomainSpec("ai-agent-tool-guard", "Autonomous Agent Runaway Tool-Loop & Scope Guard", "AI Alignment", ("TOOL_RATE", "LOOP_SCORE", "REFUSAL_RT", "TOK_ENTROPY", "LATENCY_MS", "OOD_SCORE"), 2.0),
    "ai-multiagent-cascade": DomainSpec("ai-multiagent-cascade", "Multi-Agent Swarm Feedback-Loop & Divergence Guard", "AI Alignment", ("CONSENS_Z", "MSG_RATE", "TOK_ENTROPY", "CONFLICT_RT", "LATENCY_MS", "OOD_SCORE"), 2.0),
    "ai-weight-ecc-watch": DomainSpec("ai-weight-ecc-watch", "Safety-Critical AI Silent Data Corruption (SDC)", "AI Hardware", ("ECC_ERR", "DIE_TEMP_C", "VRM_RIPPLE", "NAN_RATE", "OUTLIER_Z", "PDU_KW"), 2.0),
    "robot-elder-care": DomainSpec("robot-elder-care", "Assistive Elder-Care Robot Lift-Force & Balance", "Care Robotics", ("FORCE_N", "PROX_M", "TILT_DEG", "TORQUE_J1", "SPEED_MS", "ESTOP_OK"), 20.0),
    "robot-exoskeleton": DomainSpec("robot-exoskeleton", "Pediatric/Rehab Exoskeleton Joint Limit & Fall", "Rehab Robotics", ("TORQUE_J1", "POS_ERR_MM", "TILT_DEG", "EMG_RMS", "BATT_V", "ESTOP_OK"), 20.0),
    "robot-pharmacy-disp": DomainSpec("robot-pharmacy-disp", "Automated Hospital Pharmacy Dose-Weight & Vision", "Med Robotics", ("WEIGHT_MG", "CAM_CONF", "POS_ERR_MM", "FORCE_N", "CRC_ERR", "LATENCY_MS"), 5.0),
    "robot-warehouse-amr": DomainSpec("robot-warehouse-amr", "Warehouse AMR LiDAR Blindspot & Human-Path Guard", "Mobile Robotics", ("PROX_M", "LIDAR_CONF", "SPEED_MS", "BRAKE_PSI", "CELL_TEMP_C", "ESTOP_OK"), 10.0),
    "drone-aed-rescue": DomainSpec("drone-aed-rescue", "Defibrillator Rescue Drone Wind, Icing & Descent", "Rescue Air", ("ROTOR_RPM", "WIND_MS", "CELL_V_MIN", "IMU_ROLL", "LINK_SNR", "ALT_M"), 10.0),
    "av-schoolbus-adas": DomainSpec("av-schoolbus-adas", "Autonomous/ADAS Pedestrian & School-Zone Braking", "Autonomous Safe", ("LIDAR_CONF", "RADAR_CONF", "PROX_M", "BRAKE_PSI", "SPEED_KPH", "LATENCY_MS"), 10.0),
    "rov-underwater-rescue": DomainSpec("rov-underwater-rescue", "Search-and-Rescue ROV Tether, Leak & Thruster", "Marine Robotics", ("DEPTH_M", "LEAK_OHM", "THRUST_I", "LINK_SNR", "IMU_ROLL", "BATT_V"), 5.0),
    "closed-loop-anesthesia": DomainSpec("closed-loop-anesthesia", "Closed-Loop Anesthesia BIS/Propofol Overdose Guard", "Medical Autonomy", ("BIS_IDX", "MAP", "HR", "SpO2", "EtCO2", "PUMP_PSI"), 2.0),
}


def run_self_test() -> None:
    """Verify all 168 Legion divisions across calm, flip, flatline, NaN dropout, and shift."""
    rng = np.random.default_rng(3168)
    passed = 0
    for key, spec in LEGION_DIVISIONS.items():
        mon = UniversalDomainMonitor(spec)
        cal = [_gen_synthetic_window(spec, rng, "calm") for _ in range(5)]
        mon.fit_baseline(cal)
        r_c = mon.step(_gen_synthetic_window(spec, rng, "calm"))
        r_f = mon.step(_gen_synthetic_window(spec, rng, "pure_flip"))
        r_z = mon.step(_gen_synthetic_window(spec, rng, "flatline"))
        r_s = mon.step(_gen_synthetic_window(spec, rng, "regime_shift"))
        w_n = _gen_synthetic_window(spec, rng, "calm")
        w_n[:24, 0] = np.nan
        r_n = mon.step(w_n)
        assert r_c["tier"] == "CALM", f"{key} calm failed"
        assert r_f["event_nature"] == "PURE_POLARITY_FLIP", f"{key} flip failed"
        assert r_z["event_nature"] == "FLATLINE_LEAD_OFF", f"{key} flat failed"
        assert r_s["event_nature"] == "PHYSICAL_REGIME_SHIFT" and r_s["unified_z"] >= 3.0, f"{key} shift failed"
        assert r_n["event_nature"] == "SIGNAL_DROPOUT_NAN" and np.isfinite(r_n["unified_z"]), f"{key} nan failed"
        passed += 1
    print(f"GUARDIAN-ANGEL v{VERSION} 300-DIVISION LEGION SELF-TEST PASSED! ({passed}/168 new divisions verified: Calm + Flip + Flat + Shift + NaN)")


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel v{VERSION} — 168 Legion Multi-Theater Life-Safety Divisions")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--division", choices=list(LEGION_DIVISIONS))
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.division:
        print(json.dumps(LEGION_DIVISIONS[args.division].__dict__, indent=2))
        return
    print(f"Guardian-Angel v{VERSION} — 168 Legion Life-Safety Divisions:")
    for k, s in LEGION_DIVISIONS.items():
        print(f"  {k:<26s} | {s.field_name:<22s} | ch={len(s.channels)} | {s.title}")


if __name__ == "__main__":
    main()
