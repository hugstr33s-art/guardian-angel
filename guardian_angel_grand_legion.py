#!/usr/bin/env python3
"""
Guardian-Angel v3.2.0 — The 600-Division Grand Legion (+300 Specialized Life-Safety Divisions).

Combined with Core 7 + Medical 10 + Physical/Infra 14 + Human/AI 12 + Pediatric/Child 17 +
Expanded Corps 72 + Legion 168, this doubles the Army again from 300 -> 600 Distinct Divisions
(~3,584 simultaneous live channels), commanded by a 25-Horolog Multi-General High Command
(24 Dedicated Theater Horolog Generals mapped 1-to-1 onto HOROLOG-SUPREME's 24 Primary Traces
+ Trace 25 Global HQ = 25 x 312 = 7,800 connections), 100% standalone pure NumPy.

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR CERTIFIED SAFETY DEVICE.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, Tuple

import numpy as np

from guardian_angel_domain_bus import DomainSpec, UniversalDomainMonitor
from guardian_angel_medical_specialties import _gen_synthetic_window

VERSION = "3.2.0"

# Compact, verified table of +300 distinct real-world life-safety divisions:
# (key, title, field_name, channels_6, min_fs_hz)
_GRAND_LEGION_TABLE: Tuple[Tuple[str, str, str, Tuple[str, ...], float], ...] = (
    # --- 1. HOROLOG-NICU (+13) ---
    ("nicu-bpd-oxygen-watch", "NICU Bronchopulmonary Dysplasia O2 Desat", "Neonatology", ("SpO2", "FIO2_PCT", "RESP", "HR", "CO2_TCP", "PERF_IDX"), 1.0),
    ("nicu-pphn-no-watch", "NICU Persistent Pulmonary Hypertension iNO", "Neonatology", ("SpO2", "NO_PPM", "NO2_PPM", "MAP", "HR", "RSO2_BRAIN"), 1.0),
    ("nicu-umbilical-line", "NICU Umbilical Arterial Line Thrombosis", "Neonatology", ("MAP", "SBP", "PERF_IDX", "SKIN_TEMP_C", "HR", "SpO2"), 5.0),
    ("nicu-phototherapy-burn", "NICU Phototherapy Dehydration & Overheat", "Neonatology", ("BILI_MGDL", "SKIN_TEMP_C", "CORE_TEMP_C", "IRRAD_UW", "HR", "SpO2"), 1.0),
    ("nicu-surfactant-airway", "NICU Surfactant Dosing & Pneumothorax", "Neonatology", ("PIP_CMH2O", "SpO2", "HR", "RESP", "EtCO2", "CHEST_IMP"), 5.0),
    ("nicu-feeding-aspiration", "NICU Gavage Feeding Desat & Bradycardia", "Neonatology", ("SpO2", "HR", "RESP", "CHEST_IMP", "PERF_IDX", "AUDIO_DB"), 5.0),
    ("nicu-intubation-etco2", "NICU Endotracheal Tube Dislodgement Guard", "Neonatology", ("EtCO2", "SpO2", "PIP_CMH2O", "HR", "RESP", "FLOW_LPM"), 10.0),
    ("nicu-tpn-electrolyte", "NICU Parenteral Nutrition Hyperkalemia", "Neonatology", ("K_MEQL", "CGM_MGDL", "HR", "ECG_II", "SpO2", "MAP"), 1.0),
    ("nicu-withdrawal-nas", "Neonatal Abstinence Syndrome Autonomic", "Neonatology", ("HR", "RESP", "CORE_TEMP_C", "MAT_VIB", "AUDIO_DB", "SpO2"), 2.0),
    ("nicu-cdh-vent-watch", "Congenital Diaphragmatic Hernia Lung Guard", "Neonatology", ("PIP_CMH2O", "SpO2", "MAP", "EtCO2", "HR", "RSO2_BRAIN"), 5.0),
    ("nicu-gastroschisis-silo", "NICU Gastroschisis Abdominal Pressure", "Neonatology", ("ABD_PSI", "MAP", "URINE_MLH", "HR", "SpO2", "PERF_IDX"), 1.0),
    ("nicu-exchange-transfuse", "NICU Exchange Transfusion Hemodynamic", "Neonatology", ("HR", "SBP", "K_MEQL", "CGM_MGDL", "CORE_TEMP_C", "SpO2"), 2.0),
    ("nicu-kangaroo-thermal", "Kangaroo Mother Care Preterm Thermal", "Neonatology", ("SKIN_TEMP_C", "HR", "SpO2", "RESP", "M_HR", "AMBIENT_C"), 1.0),

    # --- 2. HOROLOG-MATERNAL-BIRTH (+13) ---
    ("labor-uterine-rupture", "VBAC Uterine Rupture Acute FHR & Shock", "Obstetrics", ("FHR", "TOCO", "M_HR", "M_SBP", "SHOCK_IDX", "M_SPO2"), 4.0),
    ("labor-shoulder-dystocia", "Intrapartum Shoulder Dystocia Resuscitation", "Obstetrics", ("FHR", "FHR_VAR", "TOCO", "M_HR", "M_SBP", "M_SPO2"), 4.0),
    ("labor-oxytocin-hyper", "Oxytocin Tachysystole & Fetal Hypoxia", "Obstetrics", ("TOCO", "FHR", "FHR_VAR", "M_HR", "M_SBP", "PUMP_PSI"), 4.0),
    ("labor-epidural-hypotens", "Epidural Sympathectomy Maternal Hypotension", "Obstetric Anesth", ("M_SBP", "M_DBP", "M_HR", "FHR", "M_SPO2", "RESP"), 2.0),
    ("labor-twin-ttts-watch", "Twin-to-Twin Transfusion Dual-FHR Guard", "Maternal-Fetal", ("FHR", "FHR_VAR", "UA_PI", "MCA_PI", "M_HR", "M_SBP"), 4.0),
    ("labor-hellp-syndrome", "HELLP Syndrome Coagulopathy & Liver Watch", "Maternal-Fetal", ("M_SBP", "M_DBP", "M_HR", "HB_GDL", "URINE_MLH", "FHR"), 1.0),
    ("labor-peripartum-cm", "Peripartum Cardiomyopathy Pulmonary Edema", "Maternal-Fetal", ("M_SPO2", "RESP", "M_HR", "M_SBP", "THOR_IMP", "FHR"), 1.0),
    ("labor-breech-delivery", "Breech Delivery Cord Traction & FHR Guard", "Obstetrics", ("FHR", "FHR_VAR", "TOCO", "M_HR", "M_SBP", "M_SPO2"), 4.0),
    ("postpartum-dvt-pe-watch", "Postpartum Pulmonary Embolism Early Shield", "Obstetrics", ("M_HR", "M_SPO2", "RESP", "M_SBP", "EtCO2", "SHOCK_IDX"), 1.0),
    ("postpartum-hypertension", "Postpartum Late Eclampsia Home BP Guard", "Obstetrics", ("M_SBP", "M_DBP", "M_HR", "M_SPO2", "CORE_TEMP_C", "RESP"), 1.0),
    ("postpartum-endometritis", "Postpartum Uterine Sepsis Fever & Shock", "Obstetrics", ("CORE_TEMP_C", "M_HR", "M_SBP", "SHOCK_IDX", "LACTATE_MMOL", "RESP"), 1.0),
    ("maternal-gestational-dm", "Gestational Diabetes Severe Hypo/Hyper", "Maternal-Fetal", ("CGM_MGDL", "CGM_ROC", "M_HR", "M_SBP", "FHR", "KETONE_MMOL"), 1.0),
    ("birth-home-midwife-kit", "Out-of-Hospital Birth Maternal-Fetal Kit", "Midwifery", ("FHR", "M_HR", "M_SBP", "M_SPO2", "CORE_TEMP_C", "SHOCK_IDX"), 2.0),

    # --- 3. HOROLOG-PICU (+13) ---
    ("picu-myocarditis-watch", "Pediatric Fulminant Myocarditis Arrhythmia", "Ped Cardiology", ("HR", "SBP", "SpO2", "LACTATE_MMOL", "PERF_IDX", "ECG_ST"), 2.0),
    ("picu-drowning-rehab", "Pediatric Submersion Hypoxia & ARDS Watch", "Ped Critical Care", ("SpO2", "PIP_CMH2O", "CORE_TEMP_C", "ICP", "HR", "EtCO2"), 2.0),
    ("picu-botulism-infant", "Infant Botulism Descending Apnea Guard", "Ped Neurology", ("RESP", "SpO2", "EtCO2", "HR", "CHEST_IMP", "EMG_RMS"), 5.0),
    ("picu-intussusception", "Pediatric Intussusception Bowel Shock", "Ped Surgery", ("HR", "SBP", "SHOCK_IDX", "CORE_TEMP_C", "PERF_IDX", "RESP"), 1.0),
    ("picu-hus-renal-watch", "Pediatric Hemolytic Uremic Syndrome AKI", "Ped Nephrology", ("SBP", "K_MEQL", "HB_GDL", "URINE_MLH", "HR", "SpO2"), 1.0),
    ("picu-tumor-lysis-watch", "Pediatric Oncology Tumor Lysis Syndrome", "Ped Oncology", ("K_MEQL", "HR", "ECG_II", "URINE_MLH", "SBP", "PH_ARTERIAL"), 2.0),
    ("picu-crrt-dialysis", "Pediatric CRRT Filter Clot & Hypothermia", "Ped Critical Care", ("CORE_TEMP_C", "MAP", "VENOUS_PSI", "FLOW_LPM", "HR", "SpO2"), 2.0),
    ("picu-foreign-body-air", "Pediatric Bronchial Foreign Body Airway", "Ped Airway", ("SpO2", "RESP", "STRIDOR_DB", "EtCO2", "HR", "PIP_CMH2O"), 5.0),
    ("picu-shaken-tbi-watch", "Infant Abusive Head Trauma ICP/Seizure", "Ped Neuro-ICU", ("ICP", "CPP", "F3", "F4", "SpO2", "HR"), 10.0),
    ("picu-tet-spell-watch", "Tetralogy of Fallot Hypercyanotic Spell", "Ped Cardiology", ("SpO2", "HR", "RESP", "SBP", "PERF_IDX", "RSO2_BRAIN"), 2.0),
    ("picu-svt-adenosine", "Pediatric SVT Conversion & Asystole Watch", "Ped Cardiology", ("HR", "ECG_II", "SBP", "SpO2", "PERF_IDX", "RESP"), 10.0),
    ("picu-toxic-shock-watch", "Pediatric Staph/Strep Toxic Shock Cascade", "Ped Infectious", ("CORE_TEMP_C", "SBP", "HR", "LACTATE_MMOL", "SHOCK_IDX", "SpO2"), 1.0),
    ("picu-post-tonsil-bleed", "Pediatric Post-Tonsillectomy Hemorrhage", "Ped ENT", ("HR", "SBP", "SHOCK_IDX", "SpO2", "HB_GDL", "RESP"), 1.0),

    # --- 4. HOROLOG-CHILD-COMMUNITY (+13) ---
    ("school-bus-co-exhaust", "School Bus Cabin CO & Exhaust Leak Guard", "Child Transit", ("CO_PPM", "CO2_PPM", "PM25", "CABIN_TEMP_C", "NO2_PPM", "RH_PCT"), 1.0),
    ("school-lab-chem-hood", "High-School Chemistry Lab Fume Hood Guard", "School Safety", ("AIRFLOW_MS", "VOC_PPB", "CL_GAS_PPM", "CO_PPM", "H2S_PPM", "DIFF_PA"), 2.0),
    ("school-bleacher-load", "School Stadium Bleacher Crowd & Sway Guard", "School Safety", ("STRAIN_1", "ACCEL_Z", "TILT_DEG", "WIND_MS", "VIB_RMS", "TEMP_C"), 5.0),
    ("school-boiler-co-watch", "School Heating Boiler CO & Pressure Guard", "School Safety", ("CO_PPM", "LINE_PSI", "ROOM_T_C", "CH4_LEL", "SMOKE_OPT", "O2_PCT"), 1.0),
    ("daycare-crib-co2-watch", "Daycare Nap-Room CO2, Temp & Motion Guard", "Child Facility", ("CO2_PPM", "CRIB_TEMP_C", "RH_PCT", "PM25", "AUDIO_DB", "MOTION_CNT"), 1.0),
    ("daycare-hotwater-scald", "Daycare Tap Anti-Scald Water Temp Guard", "Child Facility", ("WATER_TEMP_C", "FLOW_LPS", "VALVE_POS", "LINE_PSI", "PH", "CHLORINE"), 2.0),
    ("youth-camp-wildfire", "Summer Youth Camp Smoke, Heat & Wind Guard", "Youth Recreation", ("PM25", "WBGT_C", "CO_PPM", "WIND_MS", "RH_PCT", "AMBIENT_C"), 1.0),
    ("youth-ice-rink-co-no2", "Indoor Youth Ice Rink Zamboni CO/NO2 Guard", "Youth Sports", ("CO_PPM", "NO2_PPM", "CO2_PPM", "NH3_PPM", "ROOM_T_C", "AIRFLOW_MS"), 1.0),
    ("youth-swim-co-heater", "Indoor Pool Heater CO & Chloramine Guard", "Child Recreation", ("CO_PPM", "CL_GAS_PPM", "RH_PCT", "ROOM_T_C", "AIRFLOW_MS", "CO2_PPM"), 1.0),
    ("stroller-heat-canopy", "Infant Stroller Canopy Micro-Climate Heat", "Infant Safety", ("CABIN_TEMP_C", "WBGT_C", "RH_PCT", "UV_INDEX", "CO2_PPM", "AMBIENT_C"), 1.0),
    ("nursery-humidifier-pm", "Baby Nursery Ultrasonic White-Dust PM2.5", "Infant Safety", ("PM25", "RH_PCT", "CRIB_TEMP_C", "CO2_PPM", "CO_PPM", "VOC_PPB"), 1.0),
    ("amusement-ride-restraint", "Family Amusement Ride Restraint & G-Load", "Public Recreation", ("ACCEL_G", "DOOR_LOCK", "BRAKE_PSI", "SPEED_MS", "VIB_RMS", "STRAIN_1"), 10.0),
    ("splashpad-water-crypto", "Kids Splash-Pad Chlorine, UV & Turbidity", "Child Recreation", ("CHLORINE", "PH", "TURBIDITY", "ORP_MV", "WATER_TEMP_C", "FLOW_LPS"), 1.0),

    # --- 5. HOROLOG-CARDIAC-PULM (+13) ---
    ("cardiac-stemi-monitor", "Acute STEMI ST-Elevation & Ventricular Fib", "Cardiology", ("ECG_II", "ECG_ST", "HR", "SBP", "SpO2", "PPG_PI"), 10.0),
    ("cardiac-torsades-qt", "Drug-Induced Long-QT / Torsades de Pointes", "Electrophysiology", ("QTC_MS", "HR", "ECG_II", "K_MEQL", "SBP", "SpO2"), 10.0),
    ("cardiac-complete-block", "3rd-Degree AV Heart Block Escape Bradycardia", "Cardiology", ("HR", "ECG_II", "SBP", "MAP", "SpO2", "PERF_IDX"), 10.0),
    ("cardiac-tavr-conduction", "Post-TAVR Valve Conduction Block Watch", "Structural Heart", ("HR", "QRS_MS", "SBP", "ECG_II", "SpO2", "MAP"), 10.0),
    ("cardiac-post-cabg-bleed", "Post-CABG Mediastinal Chest-Tube Hemorrhage", "Cardiac Surgery", ("SBP", "CVP_MMHG", "HR", "HB_GDL", "MAP", "SpO2"), 2.0),
    ("cardiac-ecmo-va-watch", "Adult VA-ECMO Differential Hypoxia (Harlequin)", "Cardiac ICU", ("SpO2", "FLOW_LPM", "PRE_MEM_PSI", "MAP", "HR", "RSO2_BRAIN"), 2.0),
    ("pulm-tension-pneumo", "Tension Pneumothorax Peak-Pressure & Shock", "Pulmonology", ("PIP_CMH2O", "SpO2", "SBP", "HR", "EtCO2", "RESP"), 5.0),
    ("pulm-status-asthmaticus", "Adult Status Asthmaticus Auto-PEEP & CO2", "Pulmonology", ("PIP_CMH2O", "EtCO2", "SpO2", "RESP", "HR", "SBP"), 5.0),
    ("pulm-extubation-fail", "ICU Post-Extubation Stridor & Fatigue", "Respiratory Care", ("RESP", "SpO2", "EtCO2", "HR", "STRIDOR_DB", "SBP"), 2.0),
    ("pulm-hfnc-failure", "High-Flow Nasal Cannula ROX-Index Failure", "Respiratory Care", ("SpO2", "FIO2_PCT", "RESP", "HR", "SBP", "CO2_TCP"), 1.0),
    ("pulm-chest-tube-leak", "Thoracic Chest-Tube Suction & Air-Leak", "Thoracic Surgery", ("SUCT_PSI", "FLOW_LPM", "SpO2", "RESP", "HR", "SBP"), 2.0),
    ("pulm-fat-embolism", "Long-Bone Fracture Fat Embolism Hypoxia", "Orthopedic ICU", ("SpO2", "HR", "RESP", "CORE_TEMP_C", "SBP", "EtCO2"), 1.0),
    ("pulm-trali-edema", "Acute Flash Pulmonary Edema Oxygenation", "Cardiopulmonary", ("SpO2", "RESP", "SBP", "HR", "THOR_IMP", "EtCO2"), 2.0),

    # --- 6. HOROLOG-NEURO-TRAUMA (+13) ---
    ("neuro-vasospasm-sah", "Subarachnoid Hemorrhage Cerebral Vasospasm", "Neuro-ICU", ("CPP", "ICP", "MAP", "RSO2_BRAIN", "EEG_ASYM", "HR"), 2.0),
    ("neuro-herniation-cush", "Cushing Triad Brainstem Herniation Guard", "Neuro-ICU", ("ICP", "SBP", "HR", "RESP", "PUPIL_MM", "CPP"), 5.0),
    ("neuro-myasthenia-crisis", "Myasthenic Crisis Respiratory Failure Watch", "Neurology", ("RESP", "SpO2", "EtCO2", "HR", "TV_ML", "SBP"), 2.0),
    ("neuro-gbs-autonomic", "Guillain-Barre Autonomic Storm & Apnea", "Neurology", ("HR", "SBP", "RESP", "SpO2", "EtCO2", "HRV_RMSSD"), 2.0),
    ("neuro-spinal-shock", "Acute Cervical Spine Neurogenic Shock", "Neuro-Trauma", ("SBP", "MAP", "HR", "RESP", "SpO2", "CORE_TEMP_C"), 2.0),
    ("or-awareness-bis-watch", "OR Intraoperative Awareness & Deep Hypnosis", "Anesthesia", ("BIS_IDX", "MAP", "HR", "EtCO2", "SpO2", "EMG_RMS"), 2.0),
    ("or-laryngospasm-watch", "Post-Anesthesia Laryngospasm Negative-Pressure", "Anesthesia", ("SpO2", "EtCO2", "PIP_CMH2O", "HR", "RESP", "AUDIO_DB"), 5.0),
    ("or-local-anesth-last", "Local Anesthetic Systemic Toxicity (LAST)", "Regional Anesth", ("HR", "QRS_MS", "SBP", "ECG_II", "SpO2", "EEG_AMP"), 5.0),
    ("or-surgical-smoke-fire", "OR Laser/Electrocautery Airway Fire Guard", "Surgical Safety", ("O2_PURITY", "IR_TEMP_C", "SMOKE_OPT", "EtCO2", "SpO2", "PIP_CMH2O"), 5.0),
    ("trauma-compartment-syn", "Limb Compartment Syndrome Pressure Guard", "Trauma Surgery", ("ABD_PSI", "MAP", "PERF_IDX", "HR", "SBP", "SKIN_T_C"), 2.0),
    ("trauma-pelvic-bleed", "Unstable Pelvic Fracture Exsanguination", "Trauma ER", ("HR", "SBP", "SHOCK_IDX", "LACTATE_MMOL", "HB_GDL", "SpO2"), 2.0),
    ("trauma-tourniquet-time", "Field Tourniquet Ischemia & Reperfusion", "Tactical EMS", ("PERF_IDX", "K_MEQL", "HR", "SBP", "SKIN_T_C", "SpO2"), 1.0),
    ("er-serotonin-nms-watch", "Serotonin Syndrome / NMS Hyperthermia", "Toxicology ER", ("CORE_TEMP_C", "HR", "SBP", "RESP", "EMG_RMS", "SpO2"), 1.0),

    # --- 7. HOROLOG-CHRONIC-HOME (+12) ---
    ("home-pd-cycler-watch", "Home Peritoneal Dialysis Drain & Peritonitis", "Home Nephrology", ("FLOW_LPM", "LINE_PSI", "CORE_TEMP_C", "SBP", "HR", "TURBIDITY"), 1.0),
    ("home-feeding-pump-tube", "Home Enteral Feeding Tube Occlusion/Aspir", "Home Nursing", ("PUMP_PSI", "FLOW_LPM", "SpO2", "RESP", "HR", "TILT_DEG"), 1.0),
    ("home-chemo-infusion", "Ambulatory Home Chemo Extravasation/Fever", "Home Oncology", ("PUMP_PSI", "CORE_TEMP_C", "HR", "SBP", "SKIN_T_C", "SpO2"), 1.0),
    ("home-anticoag-bleed", "Home Anticoagulation Occult Bleed Tachy", "Home Hematology", ("HR", "SBP", "SHOCK_IDX", "PPG_PI", "SpO2", "STEP_RT"), 1.0),
    ("home-pots-syncope", "POTS / Dysautonomia Pre-Syncope Collapse", "Home Autonomic", ("HR", "SBP", "PPG_PI", "TILT_DEG", "ACCEL_G", "EDA_US"), 5.0),
    ("home-asthma-nocturnal", "Home Nocturnal Asthma Wheeze & Desat", "Home Pulmonology", ("SpO2", "RESP", "HR", "AUDIO_DB", "PM25", "RH_PCT"), 2.0),
    ("home-sleep-bruxism-apn", "Home Pediatric/Adult Obstructive Apnea", "Sleep Medicine", ("SpO2", "RESP", "HR", "AUDIO_DB", "MAT_VIB", "CO2_PPM"), 2.0),
    ("home-pca-opioid-pump", "Home Palliative PCA Pump Oversedation", "Palliative Care", ("RESP", "SpO2", "EtCO2", "HR", "STILL_SEC", "PUMP_PSI"), 1.0),
    ("home-vns-epilepsy-watch", "Vagus Nerve Stimulator Lead & Bradycardia", "Home Neurology", ("HR", "LEAD_OHM", "BATT_V", "SpO2", "RESP", "EDA_US"), 2.0),
    ("home-dbs-parkinson", "Deep Brain Stimulator Battery & Rebound", "Home Neurology", ("BATT_V", "LEAD_OHM", "EMG_RMS", "ACCEL_Z", "HR", "CORE_TEMP_C"), 2.0),
    ("home-cystic-fibrosis", "Home Cystic Fibrosis Pulmonary Exacerbation", "Home Pulmonology", ("SpO2", "RESP", "HR", "CORE_TEMP_C", "WEIGHT_KG", "AUDIO_DB"), 1.0),
    ("home-pregnancy-kick", "Home High-Risk Pregnancy BP & Kick Guard", "Home Obstetrics", ("M_SBP", "M_DBP", "M_HR", "KICK_RATE", "FHR", "M_SPO2"), 1.0),

    # --- 8. HOROLOG-ELDER-ASSISTIVE (+12) ---
    ("elder-bathroom-slip", "Elder Bathroom Slip, Steam-Syncope & Lie", "Geriatrics", ("ACCEL_G", "STILL_SEC", "RH_PCT", "ROOM_T_C", "HR", "WATER_CM"), 5.0),
    ("elder-stove-fire-watch", "Memory-Care Kitchen Stove Burn & CO Guard", "Memory Care", ("IR_TEMP_C", "CO_PPM", "SMOKE_OPT", "CH4_LEL", "ROOM_T_C", "MOTION_CNT"), 1.0),
    ("elder-dehydration-heat", "Solo Elder Summer Dehydration & Heatwave", "Geriatrics", ("ROOM_T_C", "WBGT_C", "HR", "SKIN_T_C", "STEP_RT", "STILL_SEC"), 1.0),
    ("elder-winter-pipe-cold", "Solo Elder Furnace Failure Hypothermia", "Geriatrics", ("ROOM_T_C", "AMBIENT_C", "SKIN_T_C", "HR", "CO_PPM", "UPS_SOC"), 1.0),
    ("elder-pressure-ulcer", "Bedbound Pressure-Ulcer Immobility & Shear", "Nursing Care", ("STILL_SEC", "SKIN_T_C", "RH_PCT", "MAT_VIB", "HR", "TILT_DEG"), 1.0),
    ("elder-delirium-uti", "Nursing Home Silent UTI Sepsis & Delirium", "Geriatrics", ("CORE_TEMP_C", "HR", "RESP", "SBP", "SpO2", "STEP_RT"), 1.0),
    ("elder-wheelchair-tip", "Power Wheelchair Curb Tip-Over & Battery", "Assistive Tech", ("TILT_DEG", "ACCEL_G", "CELL_TEMP_C", "BATT_V", "SPEED_MS", "ESTOP_OK"), 10.0),
    ("elder-stairlift-jam", "Home Stairlift Brake, Obstacle & Overload", "Assistive Tech", ("MOTOR_I", "BRAKE_T_C", "TILT_DEG", "PROX_M", "BATT_V", "SPEED_MS"), 5.0),
    ("assistive-hoyer-lift", "Patient Transfer Sling-Lift Load & Tilt", "Nursing Safety", ("LOAD_PCT", "TILT_DEG", "BATT_V", "MOTOR_I", "ACCEL_Z", "ESTOP_OK"), 5.0),
    ("assistive-bionic-knee", "Microprocessor Prosthetic Knee Stumble", "Assistive Tech", ("TORQUE_J1", "TILT_DEG", "ACCEL_G", "BATT_V", "ENC_VEL", "TEMP_C"), 20.0),
    ("assistive-cochlear-rf", "Neuro-Implant Thermal & RF Coupling Guard", "Assistive Tech", ("SKIN_T_C", "IMP_KOHM", "BATT_V", "RF_NOISE", "CURR_MA", "CLIP_FRAC"), 5.0),
    ("hospice-comfort-vital", "Home Hospice Respiratory Distress Alert", "Palliative Care", ("RESP", "SpO2", "HR", "AUDIO_DB", "ROOM_T_C", "STILL_SEC"), 1.0),

    # --- 9. HOROLOG-WATER-SAFETY (+12) ---
    ("water-filter-breakthru", "Treatment Plant Sand-Filter Turbidity Spike", "Water Utility", ("TURBIDITY", "DIFF_PSI", "FLOW_LPS", "PH", "CHLORINE", "PART_05U"), 1.0),
    ("water-ozone-disinfect", "Water Plant Ozone Contactor & Off-Gas Leak", "Water Utility", ("O3_PPB", "ORP_MV", "FLOW_LPS", "PH", "TEMP_C", "DO_MGL"), 1.0),
    ("water-uv-disinfection", "Drinking Water UV Reactor Lamp & Dose Fail", "Water Utility", ("IRRAD_UW", "TURBIDITY", "FLOW_LPS", "TEMP_C", "LAMP_AMPS", "PH"), 1.0),
    ("water-fluoride-overdose", "Municipal Fluoride Dosing Overfeed Shield", "Water Utility", ("COND_US", "PH", "FLOW_LPS", "VALVE_POS", "TANK_LVL", "CHLORINE"), 1.0),
    ("water-tower-freeze", "Rural Water Tower Freeze, Overflow & Cl2", "Water Utility", ("TANK_LVL", "WATER_TEMP_C", "LINE_PSI", "CHLORINE", "AMBIENT_C", "FLOW_LPS"), 1.0),
    ("water-pfas-carbon-bed", "GAC Filtration Bed Breakthrough & pH Shift", "Water Safety", ("TOC_PPB", "DIFF_PSI", "COND_US", "PH", "FLOW_LPS", "TURBIDITY"), 1.0),
    ("water-arsenic-well", "Community Groundwater Arsenic/ORP Mobilize", "Rural Water", ("ORP_MV", "PH", "COND_US", "WELL_LVL", "TEMP_C", "TURBIDITY"), 1.0),
    ("water-legionella-tower", "Hospital Cooling Tower Legionella Temp/Cl2", "Clinical Water", ("WATER_TEMP_C", "CHLORINE", "PH", "ORP_MV", "TURBIDITY", "COND_US"), 1.0),
    ("water-boil-order-home", "Home Entry-Point Pressure Drop & Boil-Risk", "Home Water", ("LINE_PSI", "TURBIDITY", "CHLORINE", "PH", "FLOW_LPS", "WATER_TEMP_C"), 1.0),
    ("water-aquaculture-do", "Food Fish-Farm Dissolved Oxygen Crash", "Food & Water", ("DO_MGL", "WATER_TEMP_C", "PH", "NH4_MGL", "SALINITY", "FLOW_LPS"), 1.0),
    ("water-irrigation-saline", "Crop Irrigation Nitrate & Salinity Runoff", "Ag Water", ("COND_US", "NO3_MGL", "PH", "FLOW_LPS", "SOIL_MOIST", "TEMP_C"), 1.0),
    ("water-snowmelt-intake", "Mountain Watershed Wildland-Ash Intake", "Watershed", ("TURBIDITY", "PH", "COND_US", "DO_MGL", "FLOW_CMS", "WATER_TEMP_C"), 1.0),

    # --- 10. HOROLOG-COLDCHAIN-PHARMA (+12) ---
    ("coldchain-biologic-ship", "Air-Freight Biologic Cryo-Shipper Dry-Ice", "Pharma Supply", ("PROBE_1_C", "PROBE_2_C", "CO2_PPM", "CABIN_PSI", "TILT_DEG", "ACCEL_G"), 1.0),
    ("coldchain-stemcell-ln2", "Cord-Blood / Stem-Cell LN2 Dewar Boil-Off", "Biobank", ("ULT_TEMP_C", "O2_PCT", "TANK_LVL", "AMBIENT_C", "ROOM_T_C", "UPS_SOC"), 1.0),
    ("coldchain-ivf-cryotank", "Fertility Clinic IVF Cryo-Tank Thermal Guard", "Biobank", ("ULT_TEMP_C", "TANK_LVL", "O2_PCT", "DOOR_OPEN", "UPS_SOC", "AMBIENT_C"), 1.0),
    ("coldchain-antivenom", "Rural Clinic Antivenom & Rabies Cold-Chain", "Global Health", ("PROBE_1_C", "PROBE_2_C", "UPS_SOC", "SOLAR_W", "DOOR_OPEN", "AMBIENT_C"), 1.0),
    ("coldchain-seafood-hist", "Seafood Histamine/Scombroid Cold-Chain", "Food Safety", ("PROBE_1_C", "PROBE_2_C", "PH", "RH_PCT", "DOOR_OPEN", "NH3_PPM"), 1.0),
    ("coldchain-produce-eth", "Fresh Produce Cold-Storage Spoilage & CO2", "Food Safety", ("PROBE_1_C", "CO2_PPM", "O2_PCT", "RH_PCT", "VOC_PPB", "DOOR_OPEN"), 1.0),
    ("coldchain-reefer-truck", "Refrigerated Food/Med Truck Reefer Fail", "Cold Transit", ("PROBE_1_C", "PROBE_2_C", "DOOR_OPEN", "BATT_V", "AMBIENT_C", "VIB_RMS"), 1.0),
    ("pharma-lyophilizer", "Vaccine Freeze-Dryer Vacuum & Shelf Temp", "Pharma Mfg", ("ULT_TEMP_C", "VAC_KPA", "CHAMBER_PSI", "DEW_PT_C", "COMP_AMPS", "UPS_SOC"), 1.0),
    ("pharma-bioreactor-cont", "Monoclonal Antibody Bioreactor pH/DO Crash", "Pharma Mfg", ("PH", "DO_MGL", "TEMP_C", "AGIT_RPM", "DIFF_PSI", "O2_PCT"), 1.0),
    ("food-canning-retort", "Commercial Canning Botulism Retort Pressure", "Food Safety", ("STEAM_C", "CHAMBER_PSI", "FLOW_LPS", "CYCLE_SEC", "DOOR_LOCK", "VALVE_POS"), 2.0),
    ("food-bakery-oven-co", "Commercial Food Oven Gas Leak & CO Shield", "Food Safety", ("CO_PPM", "CH4_LEL", "ROOM_T_C", "AIRFLOW_MS", "FLAME_IR", "O2_PCT"), 1.0),
    ("blood-plasma-freezer", "Plasma Fractionation -30C Vault Integrity", "Transfusion Supply", ("PROBE_1_C", "PROBE_2_C", "DOOR_OPEN", "COMP_AMPS", "UPS_SOC", "AMBIENT_C"), 1.0),

    # --- 11. HOROLOG-HOSPITAL-OPS (+13) ---
    ("hosp-mri-quench-o2", "MRI Magnet Quench Helium O2-Depletion Guard", "Radiology Safety", ("O2_PCT", "DIFF_PA", "ROOM_T_C", "AIRFLOW_MS", "DOOR_OPEN", "CO2_PPM"), 2.0),
    ("hosp-ct-linac-interlock", "Radiotherapy Linac Vault Radiation & Door", "Radiology Safety", ("RAD_USVH", "DOOR_LOCK", "O3_PPB", "ROOM_T_C", "UPS_SOC", "ESTOP_OK"), 2.0),
    ("hosp-or-air-pos-press", "Operating Room Positive-Pressure & HEPA", "Infection Control", ("DIFF_PA", "PART_05U", "ACH_RATE", "ROOM_T_C", "RH_PCT", "DOOR_OPEN"), 1.0),
    ("hosp-vacuum-suction", "Hospital Central Surgical Vacuum Line Loss", "Clinical Infra", ("VAC_KPA", "FLOW_LPM", "PUMP_VIB", "MOTOR_I", "UPS_SOC", "TEMP_C"), 1.0),
    ("hosp-pneumatic-tube", "Hospital Blood/Stat Pneumatic Tube Jam", "Clinical Infra", ("LINE_PSI", "VAC_KPA", "SPEED_MS", "VIB_RMS", "MOTOR_I", "RTT_MS"), 2.0),
    ("hosp-helipad-wind-ice", "Hospital Rooftop Helipad Wind-Shear & Ice", "EMS Infra", ("WIND_MS", "SURF_TEMP_C", "ICE_MM", "VIS_M", "EFIELD_KVM", "BARO_HPA"), 2.0),
    ("hosp-boiler-hotwater", "Hospital Domestic Hot-Water Legionella/Scald", "Clinical Infra", ("WATER_TEMP_C", "LINE_PSI", "FLOW_LPS", "CHLORINE", "PH", "CO_PPM"), 1.0),
    ("hosp-morgue-refrigerat", "Hospital Pathology Cold-Vault & Formalin", "Clinical Infra", ("PROBE_1_C", "VOC_PPB", "AIRFLOW_MS", "DOOR_OPEN", "UPS_SOC", "RH_PCT"), 1.0),
    ("hosp-dialysis-center", "Outpatient Dialysis Clinic Power & Water", "Clinical Infra", ("UPS_SOC", "LINE_PSI", "CHLORINE", "COND_US", "ROOM_T_C", "PDU_KW"), 1.0),
    ("shelter-triage-tent", "Disaster Field Hospital Tent O2 & Climate", "Disaster Health", ("O2_LINE_PSI", "ROOM_T_C", "CO_PPM", "CO2_PPM", "UPS_SOC", "WIND_MS"), 1.0),
    ("shelter-pet-family", "Evacuation Shelter Air Quality & Power", "Disaster Health", ("CO2_PPM", "PM25", "CO_PPM", "ROOM_T_C", "RH_PCT", "UPS_SOC"), 1.0),
    ("clinic-rural-oxygen", "Rural Clinic PSA Oxygen Plant Purity Guard", "Global Health", ("O2_PURITY", "O2_LINE_PSI", "FLOW_LPM", "DEW_PT_C", "COMP_AMPS", "UPS_SOC"), 1.0),
    ("epidemic-er-surge", "Regional ER Syndromic & Bed-Load Surge", "Epidemiology", ("ALERT_RATE", "CALL_Q_SEC", "O2_LINE_PSI", "CO2_PPM", "TEMP_C", "PM25"), 1.0),

    # --- 12. HOROLOG-AIR-TOXICS (+13) ---
    ("air-highway-school-pm", "Highway-Adjacent School Black-Carbon & NO2", "Air Quality", ("PM25", "NO2_PPM", "CO_PPM", "O3_PPB", "WIND_MS", "TEMP_C"), 1.0),
    ("air-port-diesel-sox", "Seaport Neighborhood Diesel PM2.5 & SO2", "Air Quality", ("PM25", "SO2_PPM", "NO2_PPM", "WIND_MS", "RH_PCT", "TEMP_C"), 1.0),
    ("air-airport-ultrafine", "Airport Flight-Path Ultrafine Particle Guard", "Air Quality", ("PART_05U", "PM25", "NO2_PPM", "AUDIO_DB", "WIND_MS", "TEMP_C"), 1.0),
    ("air-smelter-lead-so2", "Industrial Smelter SO2 & Heavy-Metal Dust", "Air Toxics", ("SO2_PPM", "PM10", "PM25", "WIND_MS", "TEMP_C", "RH_PCT"), 1.0),
    ("air-drycleaner-perc", "Urban Ground-Floor PCE/TCE Vapor Intrusion", "Indoor Toxics", ("VOC_PPB", "DIFF_PA", "CO2_PPM", "ROOM_T_C", "RH_PCT", "AIRFLOW_MS"), 1.0),
    ("air-nail-salon-voc", "Indoor Salon/Shop Formaldehyde & VOC Guard", "Indoor Toxics", ("VOC_PPB", "PM25", "CO2_PPM", "AIRFLOW_MS", "RH_PCT", "ROOM_T_C"), 1.0),
    ("air-garage-co-no2", "Apartment Underground Garage CO/NO2 Fan", "Indoor Toxics", ("CO_PPM", "NO2_PPM", "AIRFLOW_MS", "FAN_AMPS", "TEMP_C", "PM25"), 1.0),
    ("air-woodstove-indoor", "Rural Winter Woodstove Indoor PM2.5 & CO", "Indoor Air", ("PM25", "CO_PPM", "CO2_PPM", "ROOM_T_C", "RH_PCT", "SMOKE_OPT"), 1.0),
    ("air-generator-co-home", "Post-Storm Portable Generator CO Intrusion", "Home Safety", ("CO_PPM", "CO2_PPM", "O2_PCT", "ROOM_T_C", "PM25", "NO2_PPM"), 1.0),
    ("air-wildfire-school-ac", "School HVAC Wildfire Damper & Smoke Bypass", "School Safety", ("PM25", "CO_PPM", "CO2_PPM", "DIFF_PA", "AIRFLOW_MS", "ROOM_T_C"), 1.0),
    ("air-construction-silica", "Urban Demolition Silica PM10 Dust Perimeter", "Air Toxics", ("PM10", "PM25", "WIND_MS", "RH_PCT", "AUDIO_DB", "TEMP_C"), 1.0),
    ("air-oilfield-flare-h2s", "Oilfield Community H2S & Methane Plume", "Air Toxics", ("H2S_PPM", "CH4_PCT", "SO2_PPM", "VOC_PPB", "WIND_MS", "TEMP_C"), 1.0),
    ("air-asbestos-abatement", "School/Hospital Asbestos Containment Neg-P", "Indoor Toxics", ("DIFF_PA", "PART_05U", "PM10", "AIRFLOW_MS", "DOOR_OPEN", "RH_PCT"), 1.0),

    # --- 13. HOROLOG-ECO-CLIMATE (+12) ---
    ("eco-wetland-methane", "Peatland / Wetland Drought Fire & CH4 Flux", "Ecology", ("CH4_PCT", "SOIL_MOIST", "GROUND_T", "CO_PPM", "WATER_CM", "AMBIENT_C"), 1.0),
    ("eco-river-thermal-fish", "Power-Plant River Thermal Plume & Fish Kill", "Watershed", ("WATER_TEMP_C", "DO_MGL", "PH", "FLOW_CMS", "COND_US", "TURBIDITY"), 1.0),
    ("eco-estuary-redtide", "Coastal Red-Tide Karenia Aerosol & Hypoxia", "Marine Eco", ("CHLA_UGL", "DO_MGL", "PM25", "WIND_MS", "WATER_TEMP_C", "SALINITY"), 1.0),
    ("eco-forest-beetle-dry", "Conifer Forest Canopy Drought & Fire Stress", "Forestry", ("FUEL_MOIST", "VPD_KPA", "SOIL_MOIST", "AMBIENT_C", "RH_PCT", "WIND_MS"), 1.0),
    ("eco-pollinator-hive", "Agricultural Bee-Hive Thermal & Pesticide", "Ag Ecology", ("ROOM_T_C", "RH_PCT", "CO2_PPM", "AUDIO_DB", "WEIGHT_KG", "VOC_PPB"), 1.0),
    ("eco-greenhouse-co2", "Commercial Food Greenhouse CO2 & Frost", "Agriculture", ("CO2_PPM", "ROOM_T_C", "RH_PCT", "CO_PPM", "SOLAR_W", "SOIL_MOIST"), 1.0),
    ("eco-livestock-barn-nh3", "Livestock Barn Ventilation Power & NH3/H2S", "Agriculture", ("NH3_PPM", "H2S_PPM", "CO2_PPM", "ROOM_T_C", "AIRFLOW_MS", "UPS_SOC"), 1.0),
    ("eco-soil-salinization", "Arid Farmland Aquifer Depletion & Salinity", "Agriculture", ("WELL_LVL", "COND_US", "SOIL_MOIST", "GROUND_T", "PH", "TEMP_C"), 1.0),
    ("eco-mangrove-surge", "Coastal Mangrove Storm Attenuation & Tide", "Coastal Eco", ("TIDE_M", "WAVE_H_CM", "SALINITY", "DO_MGL", "WIND_MS", "TURBIDITY"), 1.0),
    ("eco-lake-limnic-co2", "Volcanic Crater Lake Limnic CO2 Stratify", "Limnology", ("CO2_PPM", "WATER_TEMP_C", "DO_MGL", "PH", "SEISMIC_Z", "COND_US"), 1.0),
    ("eco-ice-shelf-rift", "Polar Ice-Shelf Basal Melt & Rift Calving", "Cryosphere", ("DISP_MM", "TILT_DEG", "WATER_TEMP_C", "SEISMIC_Z", "WIND_MS", "AMBIENT_C"), 1.0),
    ("eco-urban-tree-heat", "Urban Park Microclimate & Drought Stress", "Urban Climate", ("WBGT_C", "SURF_TEMP_C", "SOIL_MOIST", "AMBIENT_C", "RH_PCT", "PM25"), 1.0),

    # --- 14. HOROLOG-SEISMIC-GEO (+13) ---
    ("geo-hospital-base-iso", "Hospital Seismic Base-Isolator Displacement", "Seismology", ("PGA_G", "DISP_MM", "ACCEL_Z", "TILT_DEG", "STRAIN_1", "TAU_C"), 50.0),
    ("geo-school-masonry-eq", "Unreinforced School Building Quake Drift", "Seismology", ("PGA_G", "PGV_CMS", "TILT_DEG", "STRAIN_1", "ACCEL_Z", "DISP_MM"), 50.0),
    ("geo-aftershock-collapse", "Rescue Zone Aftershock Structural Collapse", "Search & Rescue", ("GEO_Z", "TILT_DEG", "DISP_MM", "ACOUSTIC", "STRAIN_1", "DUST_MGM3"), 20.0),
    ("geo-induced-quak-well", "Injection-Well Induced Seismicity Monitor", "Geophysics", ("PGA_G", "GEO_Z", "GEO_N", "WELL_PSI", "FLOW_RATE", "MICRO_SEIS"), 50.0),
    ("geo-volcano-pyroclastic", "Volcano Dome Collapse & Pyroclastic Surge", "Volcanology", ("RSAM_AMP", "INFRA_DB", "IR_TEMP_C", "SO2_PPM", "TILT_URAD", "PM10"), 5.0),
    ("geo-volcano-ash-air", "Volcanic Ash Plume Aviation & Roof Load", "Volcanology", ("PM10", "PM25", "SO2_PPM", "EFIELD_KVM", "WIND_MS", "LOAD_PCT"), 1.0),
    ("geo-submarine-landslide", "Submarine Canyon Slope Tsunami Trigger", "Marine Geo", ("SEISMIC_Z", "TIDE_M", "CURR_MS", "TURBIDITY", "PORE_KPA", "TILT_DEG"), 5.0),
    ("geo-tailings-dam-liq", "Mine Tailings Dam Liquefaction & Seepage", "Geotechnical", ("PORE_KPA", "TILT_DEG", "SEEP_LPS", "MICRO_SEIS", "DISP_MM", "POND_LVL"), 2.0),
    ("geo-quarry-blast-vib", "Quarry Blast Overpressure & Neighbor Crack", "Geotechnical", ("PGV_CMS", "INFRA_DB", "GEO_Z", "DISP_MM", "DUST_MGM3", "ACOUSTIC"), 50.0),
    ("geo-rail-embankment", "Mountain Rail Cut-Slope Saturation Slide", "Geotechnical", ("PORE_KPA", "SOIL_TILT", "RAIN_MMH", "DISP_MM", "STRAIN_1", "VIB_RMS"), 2.0),
    ("geo-snow-roof-collapse", "School/Gym Flat-Roof Snow-Load Collapse", "Structural Geo", ("LOAD_PCT", "SNOW_CM", "STRAIN_1", "DISP_MM", "TILT_DEG", "TEMP_C"), 1.0),
    ("geo-cave-radon-co2", "Show-Cave / Karst Tunnel CO2 & Flood Guard", "Geohazards", ("CO2_PPM", "RADON_BQ", "WATER_CM", "O2_PCT", "AIRFLOW_MS", "TEMP_C"), 1.0),
    ("geo-salt-cavern-store", "Underground Salt-Cavern Subsidence & Gas", "Geotechnical", ("CH4_PCT", "WELL_PSI", "TILT_DEG", "MICRO_SEIS", "DISP_MM", "GROUND_T"), 2.0),

    # --- 15. HOROLOG-STORM-FLOOD (+13) ---
    ("storm-urban-subway-fld", "Subway Portal Flash-Flood Barrier & Pump", "Flood Safety", ("WATER_CM", "RAIN_MMH", "FLOW_MS", "PUMP_VIB", "UPS_SOC", "GATE_POS"), 1.0),
    ("storm-hospital-basement", "Hospital Basement Generator Flood Shield", "Flood Safety", ("WATER_CM", "LEAK_OHM", "UPS_SOC", "RAIN_MMH", "RIVER_STAGE", "HUMID_PCT"), 1.0),
    ("storm-campground-creek", "Canyon Campground Flash-Flood Siren Guard", "Flood Safety", ("RIVER_STAGE", "RAIN_MMH", "FLOW_MS", "TURBIDITY", "BATT_V", "LINK_SNR"), 1.0),
    ("storm-ice-jam-river", "Spring River Ice-Jam Breakup Surge Flood", "Flood Control", ("RIVER_STAGE", "WATER_TEMP_C", "FLOW_MS", "ICE_MM", "ACOUSTIC", "AMBIENT_C"), 1.0),
    ("storm-coastal-seawall", "Coastal Seawall Wave Overtopping & Scour", "Coastal Hazard", ("WAVE_H_CM", "TIDE_M", "SCOUR_M", "PORE_KPA", "WIND_MS", "STRAIN_1"), 2.0),
    ("storm-hurricane-roof", "Hurricane Hospital Roof Uplift & Pressure", "Severe Weather", ("WIND_MS", "BARO_HPA", "DIFF_PA", "STRAIN_1", "ACCEL_Z", "RAIN_MMH"), 5.0),
    ("storm-microburst-field", "Airport / Stadium Downburst Wind-Shear", "Severe Weather", ("WIND_MS", "BARO_HPA", "TEMP_C", "RAIN_MMH", "EFIELD_KVM", "VIS_M"), 5.0),
    ("storm-freezing-bridge", "Highway Bridge Deck Black-Ice Precursor", "Winter Hazard", ("SURF_TEMP_C", "DEW_PT_C", "RH_PCT", "FRICT_MU", "WIND_MS", "RAIN_MMH"), 1.0),
    ("storm-fog-pileup-hwy", "Interstate Dense-Fog Zero-Visibility Guard", "Highway Safety", ("VIS_M", "RH_PCT", "DEW_PT_C", "TEMP_C", "WIND_MS", "RADAR_OBJ"), 1.0),
    ("storm-heat-rail-power", "Extreme Heatwave Overhead Catenary & Grid", "Extreme Heat", ("AMBIENT_C", "LINE_T_C", "SAG_M", "WBGT_C", "PDU_KW", "FREQ_HZ"), 1.0),
    ("storm-cold-snap-gas", "Polar Vortex Natural-Gas Wellhead Freeze", "Winter Hazard", ("AMBIENT_C", "LINE_PSI", "FLOW_RATE", "DEW_PT_C", "VALVE_POS", "UPS_SOC"), 1.0),
    ("storm-waterspout-beach", "Coastal Waterspout / Marine Squall Guard", "Marine Safety", ("WIND_MS", "BARO_HPA", "WAVE_H_CM", "EFIELD_KVM", "VIS_M", "RAIN_MMH"), 2.0),
    ("storm-wildfire-pyrocb", "Pyrocumulonimbus Fire-Storm Lightning", "Wildland Fire", ("EFIELD_KVM", "WIND_MS", "IR_TEMP_C", "PM25", "VPD_KPA", "BARO_HPA"), 2.0),

    # --- 16. HOROLOG-POWER-NUCLEAR (+12) ---
    ("pwr-smr-reactor-core", "Small Modular Reactor Primary Loop Guard", "Nuclear Safety", ("OUTLET_C", "VESSEL_PSI", "COOL_FLOW", "RAD_USVH", "FREQ_HZ", "UPS_SOC"), 2.0),
    ("pwr-nuclear-containment", "Nuclear Containment Pressure, H2 & Rad", "Nuclear Safety", ("VESSEL_PSI", "H2_PPM", "RAD_USVH", "TEMP_C", "O2_PCT", "UPS_SOC"), 1.0),
    ("pwr-hvdc-converter", "HVDC Interconnector Valve-Hall Thermal/Arc", "Power Grid", ("COOLANT_T", "DC_VOLTS", "DC_AMPS", "ARC_DB", "THD_PCT", "SF6_PSI"), 5.0),
    ("pwr-capacitor-bank", "Substation Shunt Capacitor Bank Arc/Swell", "Power Grid", ("I_LINE", "V_PHASE_A", "THD_PCT", "XFMR_TEMP", "ARC_DB", "FREQ_HZ"), 10.0),
    ("pwr-generator-stator", "Steam/Gas Turbine Stator Winding & Vib", "Power Generation", ("VIB_RMS", "BEARING_C", "STATOR_C", "H2_PPM", "FREQ_HZ", "OIL_PSI"), 10.0),
    ("pwr-hydro-dam-governor", "Hydroelectric Governor Overspeed & Load", "Hydropower", ("ROTOR_RPM", "FREQ_HZ", "LINE_PSI", "VIB_RMS", "BEARING_C", "GATE_POS"), 10.0),
    ("pwr-offshore-substation", "Offshore Wind Substation SF6 & Wave Slam", "Renewables", ("SF6_PSI", "XFMR_TEMP", "WAVE_H_CM", "WIND_MS", "H2_PPM", "UPS_SOC"), 2.0),
    ("pwr-solar-farm-tracker", "Utility Solar Hail-Stow & Wind-Flutter", "Renewables", ("WIND_MS", "HAIL_IMP", "TILT_DEG", "DC_AMPS", "INV_TEMP_C", "ARC_DB"), 2.0),
    ("pwr-feeder-recloser", "Wildfire-Zone Distribution Recloser Fault", "Power Grid", ("I_LINE", "V_PHASE_A", "ARC_DB", "WIND_MS", "VPD_KPA", "LINE_T_C"), 10.0),
    ("pwr-nursinghome-backup", "Nursing Home Standby Generator Transfer", "Critical Power", ("GEN_FREQ_HZ", "UPS_SOC", "ROOM_T_C", "CO_PPM", "OIL_PSI", "BATT_V"), 1.0),
    ("pwr-waterplant-backup", "Water Plant Emergency Diesel & Pump Power", "Critical Power", ("GEN_FREQ_HZ", "UPS_SOC", "LINE_PSI", "FLOW_LPS", "COOLANT_T", "BATT_V"), 1.0),
    ("pwr-blackstart-sync", "Grid Black-Start Island Synchronization", "Power Grid", ("FREQ_HZ", "ROCOF_HZS", "PHASE_DEG", "V_PHASE_A", "I_LINE", "THD_PCT"), 10.0),

    # --- 17. HOROLOG-STORAGE-FUEL (+12) ---
    ("stor-home-battery-wall", "Residential Home Battery Thermal & Off-Gas", "Home Energy", ("CELL_TEMP_C", "H2_PPM", "CO_PPM", "CELL_V_MAX", "SMOKE_OPT", "ROOM_T_C"), 1.0),
    ("stor-ebike-charging-rm", "Apartment E-Bike Charging Room Fire Guard", "Urban Fire", ("SMOKE_OPT", "CO_PPM", "H2_PPM", "IR_TEMP_C", "ROOM_T_C", "VOC_PPB"), 1.0),
    ("stor-h2-refuel-station", "Hydrogen Bus Refueling Dispenser Leak/Fire", "Clean Energy", ("H2_PPM", "LINE_PSI", "FLAME_IR", "CRYO_T_C", "FLOW_RATE", "VALVE_POS"), 5.0),
    ("stor-propane-tank-farm", "Bulk Propane BLEVE Thermal & Relief Guard", "Energy Safety", ("TANK_PSI", "CH4_LEL", "IR_TEMP_C", "LEVEL_PCT", "VALVE_POS", "WIND_MS"), 2.0),
    ("stor-jetfuel-depot", "Airport Jet-Fuel Tank Vapor & Static Guard", "Aviation Fuel", ("VOC_PPB", "CH4_LEL", "TANK_LVL", "IR_TEMP_C", "EFIELD_KVM", "LINE_PSI"), 2.0),
    ("stor-gas-compressor", "Pipeline Compressor Station Surge & CH4", "Energy Safety", ("LINE_PSI", "VIB_RMS", "CH4_PCT", "BEARING_C", "FLOW_RATE", "FLAME_IR"), 5.0),
    ("stor-city-gas-reg", "City Natural-Gas Regulator Overpressure", "Urban Energy", ("LINE_PSI", "CH4_PCT", "FLOW_RATE", "VALVE_POS", "VAULT_T_C", "ACOUSTIC"), 5.0),
    ("stor-biogas-digester", "Wastewater Biogas Digester H2S & Over-P", "Clean Energy", ("CH4_PCT", "H2S_PPM", "TANK_PSI", "TEMP_C", "PH", "O2_PCT"), 1.0),
    ("stor-molten-salt-csp", "Concentrated Solar Molten-Salt Freeze/Leak", "Renewables", ("OUTLET_C", "TANK_LVL", "FLOW_RATE", "STRAIN_1", "IR_TEMP_C", "LEAK_OHM"), 1.0),
    ("stor-flywheel-grid", "Grid Flywheel Containment Vacuum & Bearing", "Energy Storage", ("ROTOR_RPM", "VAC_KPA", "VIB_RMS", "BEARING_C", "STATOR_C", "FREQ_HZ"), 10.0),
    ("stor-cng-bus-depot", "CNG Transit Bus Depot Methane Roof Trap", "Transit Energy", ("CH4_PCT", "CH4_LEL", "AIRFLOW_MS", "FAN_AMPS", "LINE_PSI", "FLAME_IR"), 2.0),
    ("stor-battery-recycling", "Li-Ion Battery Shredder HF/Thermal Guard", "Hazmat Facility", ("IR_TEMP_C", "H2_PPM", "CO_PPM", "VOC_PPB", "SMOKE_OPT", "AIRFLOW_MS"), 2.0),

    # --- 18. HOROLOG-RAIL-ROAD (+13) ---
    ("road-rail-wheel-flat", "Freight Rail Wheel-Flat Impact & Axle Crack", "Rail Safety", ("ACCEL_Z", "STRAIN_1", "WHEEL_T_C", "ACOUSTIC", "SPEED_KPH", "VIB_RMS"), 20.0),
    ("road-rail-signal-power", "Rail Positive-Train-Control Signal & Power", "Rail Safety", ("TRACK_V", "BATT_V", "LINK_SNR", "RTT_MS", "CAB_TEMP_C", "UPS_SOC"), 2.0),
    ("road-rail-hazmat-car", "Freight Chlorine/Ammonia Tank Car Leak", "Hazmat Rail", ("CL_GAS_PPM", "NH3_PPM", "TANK_PSI", "WHEEL_T_C", "ACCEL_Z", "BRAKE_PSI"), 2.0),
    ("road-highspeed-catenary", "High-Speed Rail Pantograph Arc & Contact", "Rail Safety", ("ARC_DB", "FORCE_N", "LINE_T_C", "WIND_MS", "SPEED_KPH", "VIB_RMS"), 20.0),
    ("road-truck-runaway", "Mountain Grade Truck Brake Fade & Runaway", "Highway Safety", ("WHEEL_T_C", "BRAKE_PSI", "SPEED_KPH", "TILT_DEG", "ACCEL_Z", "TIRE_PSI"), 5.0),
    ("road-workzone-intrusion", "Highway Work-Zone Vehicle Intrusion Radar", "Worker Safety", ("RADAR_OBJ", "SPEED_KPH", "PROX_M", "AUDIO_DB", "BATT_V", "LINK_SNR"), 10.0),
    ("road-wrongway-ramp", "Freeway Off-Ramp Wrong-Way Driver Radar", "Highway Safety", ("RADAR_OBJ", "SPEED_KPH", "CAM_CONF", "VIS_M", "LINK_SNR", "UPS_SOC"), 10.0),
    ("road-pedestrian-cross", "School Crosswalk Occluded Pedestrian Radar", "Child Transit", ("RADAR_OBJ", "PROX_M", "SPEED_KPH", "LIDAR_CONF", "VIS_M", "BATT_V"), 10.0),
    ("road-bridge-barge-hit", "Navigable Bridge Pier Vessel-Impact Guard", "Civil Structures", ("ACCEL_Z", "STRAIN_1", "TILT_DEG", "RADAR_OBJ", "SCOUR_M", "DISP_MM"), 10.0),
    ("road-tunnel-flood-pump", "Underwater Road Tunnel Sump Flood & CO", "Tunnel Safety", ("WATER_CM", "CO_PPM", "VIS_M", "PUMP_VIB", "AIRFLOW_MS", "UPS_SOC"), 2.0),
    ("road-overpass-clearance", "Low-Bridge Overheight Truck Strike Guard", "Highway Safety", ("PROX_M", "ACCEL_Z", "STRAIN_1", "SPEED_KPH", "RADAR_OBJ", "AUDIO_DB"), 10.0),
    ("road-fire-engine-pump", "Fire Engine Pump-Panel Pressure & Overheat", "Emergency Fleet", ("LINE_PSI", "FLOW_LPM", "COOLANT_T", "OIL_PSI", "BRAKE_PSI", "BATT_V"), 2.0),
    ("road-coach-bus-fatigue", "Long-Haul Bus Steering Sway & Brake Guard", "Transit Safety", ("BRAKE_PSI", "WHEEL_T_C", "SPEED_KPH", "IMU_ROLL", "CO2_PPM", "TIRE_PSI"), 5.0),

    # --- 19. HOROLOG-AIR-SEA (+12) ---
    ("air-rotorcraft-hum", "Rescue Helicopter Gearbox/Rotor HUMS Guard", "Aviation Safety", ("VIB_RMS", "ROTOR_RPM", "GEAR_T_C", "OIL_PSI", "TORQUE_J1", "ALT_M"), 20.0),
    ("air-bleed-fume-cockpit", "Airliner Bleed-Air TCP/CO Cockpit Fume", "Aviation Safety", ("CO_PPM", "VOC_PPB", "PM25", "CABIN_PSI", "O2_KPA", "TEMP_C"), 5.0),
    ("air-deice-wing-sensor", "Regional Aircraft Wing Leading-Edge Icing", "Aviation Safety", ("ICE_MM", "AMBIENT_C", "RH_PCT", "VIB_RMS", "SPEED_KTS", "ALT_M"), 5.0),
    ("air-hangar-foam-fire", "Aircraft Hangar Fuel Spill & Suppression", "Aviation Safety", ("VOC_PPB", "FLAME_IR", "SMOKE_OPT", "LINE_PSI", "CO_PPM", "TEMP_C"), 2.0),
    ("air-vertiport-evtol", "Medical eVTOL Vertiport Battery & Wind", "Autonomous Air", ("CELL_TEMP_C", "WIND_MS", "H2_PPM", "ROTOR_RPM", "LINK_SNR", "CELL_V_MIN"), 5.0),
    ("sea-passenger-stability", "Cruise/Ferry Parametric Roll & Watertight", "Maritime Safety", ("ROLL_DEG", "BILGE_LVL", "DOOR_LOCK", "WAVE_H_CM", "WIND_MS", "SPEED_KTS"), 2.0),
    ("sea-engine-room-mist", "Ship Engine-Room Oil-Mist Explosion Guard", "Maritime Safety", ("SMOKE_OPT", "ENG_TEMP", "OIL_PSI", "FLAME_IR", "CO_PPM", "VIB_RMS"), 2.0),
    ("sea-container-stack", "Container Ship Parametric Stack Collapse", "Maritime Safety", ("ROLL_DEG", "ACCEL_G", "STRAIN_1", "WIND_MS", "WAVE_H_CM", "HULL_STRN"), 5.0),
    ("sea-fishing-icing", "Arctic Fishing Vessel Superstructure Icing", "Maritime Safety", ("ICE_MM", "ROLL_DEG", "WIND_MS", "WATER_TEMP_C", "AMBIENT_C", "BILGE_LVL"), 1.0),
    ("sea-lifeboat-davit", "Offshore Platform Lifeboat Davit & Release", "Maritime Safety", ("ROPE_TENS", "LOAD_PCT", "BRAKE_T_C", "DOOR_LOCK", "WAVE_H_CM", "WIND_MS"), 2.0),
    ("sea-submersible-hull", "Deep-Sea Tourist/Research Sub Hull Acoustic", "Subsea Safety", ("ACOUSTIC", "STRAIN_1", "O2_KPA", "CO2_KPA", "DEPTH_M", "BATT_V"), 10.0),
    ("sea-marina-esd-shock", "Marina Dock Electric-Shock Drowning (ESD)", "Marine Safety", ("LEAK_OHM", "CURR_MA", "LINE_V", "WATER_TEMP_C", "TIDE_M", "RAIN_MMH"), 5.0),

    # --- 20. HOROLOG-RESPONDER-MINE (+12) ---
    ("resp-flashover-thermal", "Structure-Fire Ceiling Flashover Precursor", "First Responder", ("IR_TEMP_C", "CO_PPM", "HCN_PPM", "O2_PCT", "AIRFLOW_MS", "SMOKE_OPT"), 2.0),
    ("resp-collapse-void", "Collapsed-Building Rescue Void Air & Shift", "Search & Rescue", ("CO_PPM", "O2_PCT", "CH4_LEL", "TILT_DEG", "ACOUSTIC", "GEO_Z"), 2.0),
    ("resp-hazmat-suit-heat", "Level-A Hazmat Suit Core-Temp & Air Guard", "First Responder", ("CORE_T_EST", "HR_BPM", "SCBA_PSI", "CO2_PCT", "SKIN_T_C", "STILL_SEC"), 2.0),
    ("resp-swiftwater-rescue", "Swiftwater Rescue Team Stage & Rope Load", "Search & Rescue", ("FLOW_MS", "RIVER_STAGE", "ROPE_TENS", "WATER_TEMP_C", "HR_BPM", "LINK_SNR"), 2.0),
    ("resp-mountain-sar-alt", "High-Altitude SAR Hypoxia & Avalanche", "Search & Rescue", ("SpO2", "HR_BPM", "CORE_T_EST", "ALT_M", "WIND_MS", "AMBIENT_C"), 1.0),
    ("mine-coal-dust-ch4", "Underground Coal Mine Longwall CH4 & Dust", "Mining Safety", ("CH4_PCT", "CO_PPM", "DUST_MGM3", "AIRFLOW_MS", "O2_PCT", "TEMP_C"), 2.0),
    ("mine-refuge-chamber", "Underground Mine Refuge Chamber Life-Supp", "Mining Safety", ("O2_PCT", "CO2_PPM", "CO_PPM", "ROOM_T_C", "UPS_SOC", "DIFF_PA"), 1.0),
    ("mine-rockburst-seismic", "Deep Hard-Rock Mine Microseismic Rockburst", "Mining Safety", ("MICRO_SEIS", "GEO_Z", "STRAIN_1", "DISP_MM", "ACOUSTIC", "DUST_MGM3"), 20.0),
    ("mine-shaft-flood-pump", "Deep Mine Inrush Water Level & Sump Pump", "Mining Safety", ("WATER_CM", "FLOW_LPS", "PUMP_VIB", "MOTOR_I", "UPS_SOC", "TURBIDITY"), 2.0),
    ("work-roofer-heat-fall", "Summer Roofer Harness Fall & Heatstroke", "Worker Safety", ("ACCEL_G", "CORE_T_EST", "HR_BPM", "WBGT_C", "STILL_SEC", "WIND_MS"), 5.0),
    ("work-tower-climber", "Cell-Tower Climber RF, Wind & Fall-Arrest", "Worker Safety", ("ACCEL_G", "WIND_MS", "RF_NOISE", "HR_BPM", "EFIELD_KVM", "STILL_SEC"), 5.0),
    ("work-lineman-arc-prox", "High-Voltage Lineman Proximity & Arc Guard", "Worker Safety", ("EFIELD_KVM", "ARC_DB", "HR_BPM", "WIND_MS", "AMBIENT_C", "STILL_SEC"), 10.0),

    # --- 21. HOROLOG-INDUSTRIAL-CHEM (+13) ---
    ("ind-hf-alkylation", "Refinery Hydrofluoric Acid (HF) Leak Guard", "Chemical Safety", ("TOX_PPB", "LINE_PSI", "FLOW_RATE", "WIND_MS", "TEMP_C", "VALVE_POS"), 2.0),
    ("ind-ethylene-oxide", "Medical Sterilizer Ethylene Oxide Leak", "Chemical Safety", ("VOC_PPB", "CH4_LEL", "DIFF_PA", "AIRFLOW_MS", "ROOM_T_C", "O2_PCT"), 2.0),
    ("ind-phosgene-reactor", "Specialty Chem Phosgene/CO Containment", "Chemical Safety", ("TOX_PPB", "CO_PPM", "CL_GAS_PPM", "DIFF_PA", "LINE_PSI", "AIRFLOW_MS"), 2.0),
    ("ind-polymer-runaway", "Exothermic Batch Reactor Thermal Runaway", "Process Safety", ("OUTLET_C", "VESSEL_PSI", "COOL_FLOW", "AGIT_RPM", "VALVE_POS", "PH"), 5.0),
    ("ind-fertilizer-an-store", "Ammonium Nitrate Warehouse Thermal & NOx", "Hazmat Facility", ("IR_TEMP_C", "NO2_PPM", "NH3_PPM", "SMOKE_OPT", "RH_PCT", "ROOM_T_C"), 1.0),
    ("ind-paper-mill-clo2", "Pulp/Paper Mill ClO2 & H2S Bleach Safety", "Industrial Safety", ("CL_GAS_PPM", "H2S_PPM", "SO2_PPM", "PH", "AIRFLOW_MS", "TEMP_C"), 2.0),
    ("ind-brewery-co2-cellar", "Brewery / Winery Fermentation CO2 Asphyxia", "Worker Safety", ("CO2_PPM", "O2_PCT", "AIRFLOW_MS", "ROOM_T_C", "FAN_AMPS", "DOOR_OPEN"), 1.0),
    ("ind-cement-kiln-co", "Cement Kiln Baghouse CO Explosion Guard", "Heavy Industry", ("CO_PPM", "O2_PCT", "TEMP_C", "DUST_MGM3", "DIFF_PA", "AIRFLOW_MS"), 2.0),
    ("ind-cryo-o2-enrichment", "Air-Separation Plant Liquid-O2 Enrichment", "Cryogenics", ("O2_PCT", "CRYO_T_C", "LINE_PSI", "FLAME_IR", "AIRFLOW_MS", "FLOW_RATE"), 2.0),
    ("ind-hyperbaric-fire", "Clinical Hyperbaric Chamber O2 Fire/Press", "Medical Infra", ("O2_PCT", "CABIN_PSI", "CO2_KPA", "IR_TEMP_C", "RH_PCT", "SMOKE_OPT"), 2.0),
    ("ind-grain-entrapment", "Grain Bin Bridging, CO2 & Auger Safety", "Ag Safety", ("CO2_PPM", "DUST_MGM3", "LEVEL_PCT", "MOTOR_I", "TEMP_C", "O2_PCT"), 1.0),
    ("ind-biolab-bsl4-suit", "BSL-4 Positive-Pressure Suit & Air-Line", "Biosafety", ("DIFF_PA", "LINE_PSI", "O2_PCT", "CO2_PPM", "AIRFLOW_MS", "DOOR_LOCK"), 2.0),
    ("ind-laser-class4-lab", "Industrial Class-4 Laser Interlock & Fume", "Lab Safety", ("OPT_FLUX", "DOOR_LOCK", "PM25", "VOC_PPB", "AIRFLOW_MS", "ESTOP_OK"), 5.0),

    # --- 22. HOROLOG-CYBER-CRITICAL (+12) ---
    ("cyber-icu-ventilator", "Networked Ventilator Command-Tamper Guard", "Med-IoT Cyber", ("CMD_DELTA", "PIP_CMH2O", "PKT_JITTER", "CRC_ERR", "AUTH_FAIL", "RTT_MS"), 5.0),
    ("cyber-bloodbank-db", "Blood-Type / Crossmatch DB Integrity Guard", "Health Cyber", ("HASH_OK", "IO_ENTROPY", "AUTH_FAIL", "LATENCY_MS", "CRC_ERR", "WRITE_IOPS"), 2.0),
    ("cyber-pharmacy-robot", "Hospital Pharmacy Compounding Network Guard", "Health Cyber", ("CMD_DELTA", "HASH_OK", "WEIGHT_MG", "AUTH_FAIL", "CRC_ERR", "RTT_MS"), 2.0),
    ("cyber-traffic-signal", "City Traffic-Signal All-Green Cyber Guard", "Civic Cyber", ("CMD_DELTA", "CRC_ERR", "AUTH_FAIL", "CLK_SKEW", "PKT_LOSS", "UPS_SOC"), 5.0),
    ("cyber-dam-spillway-plc", "Dam Spillway Gate PLC Hijack & Water Guard", "Infra Cyber", ("CMD_DELTA", "GATE_POS", "LAKE_LVL", "CRC_ERR", "AUTH_FAIL", "PKT_JITTER"), 2.0),
    ("cyber-pipeline-scada", "Fuel Pipeline Pressure-Relief PLC Cyber", "Infra Cyber", ("CMD_DELTA", "LINE_PSI", "VALVE_POS", "CRC_ERR", "PKT_JITTER", "AUTH_FAIL"), 5.0),
    ("cyber-rail-interlock", "Rail Switch Interlocking Vital-Relay Cyber", "Transit Cyber", ("CMD_DELTA", "TRACK_V", "CRC_ERR", "CLK_SKEW", "AUTH_FAIL", "PKT_LOSS"), 5.0),
    ("cyber-emergency-siren", "Municipal Tornado/Tsunami Siren Hijack", "Public Safety IT", ("AUTH_FAIL", "CMD_DELTA", "RF_NOISE", "LINK_SNR", "BATT_V", "HASH_OK"), 2.0),
    ("cyber-power-inverter", "Distributed Solar/BESS Fleet Command Spoof", "Grid Cyber", ("CMD_DELTA", "FREQ_HZ", "ROCOF_HZS", "AUTH_FAIL", "PKT_LOSS", "CRC_ERR"), 5.0),
    ("cyber-hospital-hvac", "Hospital Isolation-Room BMS Cyber Tamper", "Health Cyber", ("CMD_DELTA", "DIFF_PA", "ROOM_T_C", "AUTH_FAIL", "PKT_JITTER", "CRC_ERR"), 2.0),
    ("cyber-dns-911-routing", "NG911 VoIP / SIP Emergency Call Routing", "Public Safety IT", ("DNS_MS", "RTT_MS", "DROP_RATE", "TLS_ERR_RT", "BGP_CHURN", "CALL_Q_SEC"), 2.0),
    ("cyber-cloud-gpu-power", "Safety-AI Cloud Cluster Power-Sidechannel", "AI Cyber", ("PDU_KW", "DIE_TEMP_C", "ECC_ERR", "WRITE_IOPS", "AUTH_FAIL", "PKT_LOSS"), 2.0),

    # --- 23. HOROLOG-PNT-SPACE (+12) ---
    ("pnt-hospital-ptp-sync", "Hospital Telemetry PTP/GPS Clock Spoofing", "PNT Security", ("CLK_DRIFT", "CLK_SKEW", "CNO_DBHZ", "SAT_CNT", "RTT_MS", "DOP_VAL"), 5.0),
    ("pnt-drone-corridor-rf", "Medical Drone Corridor GPS/C2 Jamming", "PNT Security", ("CNO_DBHZ", "RF_NOISE", "LINK_SNR", "IMU_DIFF", "AGC_GAIN", "SAT_CNT"), 5.0),
    ("pnt-harbor-pilot-gnss", "Port Approach Pilotage GNSS Spoof Shield", "Maritime PNT", ("IMU_DIFF", "CNO_DBHZ", "DOP_VAL", "HDG_DIFF", "RADAR_CONF", "CLK_DRIFT"), 2.0),
    ("pnt-aviation-ils-jam", "Airport ILS / GBAS Landing Approach Spoof", "Aviation PNT", ("RF_NOISE", "CNO_DBHZ", "DOP_VAL", "ANT_ERR", "CLK_DRIFT", "LINK_SNR"), 5.0),
    ("pnt-leo-sat-collision", "LEO Emergency-Comms Sat Debris & Attitude", "Space Infra", ("IMU_ROLL", "OPT_FLUX", "RAD_USVH", "BATT_V", "LINK_SNR", "TEMP_C"), 2.0),
    ("pnt-polar-flight-rad", "Polar Airline Flight Solar-Proton Radiation", "Space Weather", ("RAD_USVH", "PROTON_FLX", "KP_IDX", "ALT_M", "LINK_SNR", "CABIN_PSI"), 1.0),
    ("pnt-hf-maritime-blackout", "Solar X-Ray Flare HF Rescue Radio Blackout", "Space Weather", ("TEC_UNIT", "KP_IDX", "RF_NOISE", "LINK_SNR", "BER_LOG", "PROTON_FLX"), 1.0),
    ("pnt-rocket-range-safety", "Launch-Range Downrange Weather & Telemetry", "Space Safety", ("WIND_MS", "EFIELD_KVM", "LINK_SNR", "PKT_LOSS", "BARO_HPA", "RADAR_CONF"), 5.0),
    ("pnt-arctic-comms-link", "Arctic Community Satcom & Power Continuity", "Space Infra", ("LINK_SNR", "CNO_DBHZ", "ICE_MM", "UPS_SOC", "AMBIENT_C", "BER_LOG"), 1.0),
    ("pnt-ocean-buoy-sat", "Deep-Ocean DART Tsunami Buoy Sat-Link", "Marine PNT", ("LINK_SNR", "BATT_V", "TIDE_M", "PKT_LOSS", "CLK_SKEW", "WAVE_H_CM"), 1.0),
    ("pnt-timing-5g-grid", "5G-Synced Grid Protection Timing Integrity", "PNT Security", ("CLK_SKEW", "PHASE_DEG", "CNO_DBHZ", "PKT_JITTER", "FREQ_HZ", "SAT_CNT"), 5.0),
    ("pnt-undersea-seismic", "SMART Subsea Cable Seismic/Tsunami Node", "Global Infra", ("SEISMIC_Z", "TIDE_M", "OPT_DB", "LINE_V", "CLK_SKEW", "WATER_TEMP_C"), 5.0),

    # --- 24. HOROLOG-AI-ROBOTICS (+12) ---
    ("ai-nicu-alarm-fatigue", "NICU AI Alarm-Suppression False-Negative", "Medical AI", ("FALSE_NEG", "ALERT_RATE", "CALIB_ECE", "OOD_SCORE", "LATENCY_MS", "MISS_RATE"), 1.0),
    ("ai-drug-dosing-guard", "Pediatric Weight-Based AI Dosing Guardrail", "Medical AI", ("OUTLIER_Z", "CALIB_ECE", "OOD_SCORE", "REFUSAL_RT", "CONFLICT_RT", "NAN_RATE"), 1.0),
    ("ai-ecg-arrhythmia-ood", "Wearable ECG-AI Lead-Noise OOD Rejection", "Medical AI", ("OOD_SCORE", "CONF_MEAN", "EMBED_DRIFT", "FALSE_NEG", "LATENCY_MS", "NAN_RATE"), 2.0),
    ("ai-mental-crisis-guard", "Youth Crisis-Line AI Escalation Integrity", "AI Alignment", ("REFUSAL_RT", "FALSE_NEG", "TOK_ENTROPY", "LATENCY_MS", "OOD_SCORE", "CALIB_ECE"), 1.0),
    ("ai-code-infra-guard", "Autonomous Infra-Ops AI Destructive Action", "AI Alignment", ("TOOL_RATE", "REFUSAL_RT", "LOOP_SCORE", "CONFLICT_RT", "OOD_SCORE", "LATENCY_MS"), 2.0),
    ("ai-vision-adversarial", "Safety-Camera Adversarial Patch & Blur", "AI Integrity", ("CAM_BLUR", "OOD_SCORE", "CONF_MEAN", "EMBED_DRIFT", "OUTLIER_Z", "LATENCY_MS"), 5.0),
    ("robot-hospital-courier", "Hospital Autonomous Med-Delivery Bot Guard", "Med Robotics", ("PROX_M", "LIDAR_CONF", "SPEED_MS", "DOOR_LOCK", "CELL_TEMP_C", "ESTOP_OK"), 10.0),
    ("robot-firefighting-ugv", "Firefighting Ground Robot Thermal & Tether", "Rescue Robotics", ("IR_TEMP_C", "CELL_TEMP_C", "LINK_SNR", "TORQUE_J1", "TILT_DEG", "ESTOP_OK"), 5.0),
    ("robot-bomb-hazmat-ugv", "Hazmat Recon Robot Gripper & Radiation", "Rescue Robotics", ("RAD_USVH", "FORCE_N", "LINK_SNR", "BATT_V", "TILT_DEG", "CO_PPM"), 5.0),
    ("robot-ag-tractor-av", "Autonomous Farm Tractor Human-Proximity", "Ag Robotics", ("PROX_M", "LIDAR_CONF", "RADAR_CONF", "SPEED_KPH", "TILT_DEG", "ESTOP_OK"), 10.0),
    ("robot-powerline-drone", "High-Voltage Inspection Drone Corona & Wind", "Industrial Air", ("EFIELD_KVM", "WIND_MS", "ROTOR_RPM", "CELL_V_MIN", "LINK_SNR", "ALT_M"), 10.0),
    ("robot-closedloop-vent", "Autonomous ICU Ventilator Weaning Guard", "Medical Autonomy", ("PIP_CMH2O", "SpO2", "EtCO2", "RESP", "OOD_SCORE", "LATENCY_MS"), 5.0),
)

GRAND_LEGION_DIVISIONS: Dict[str, DomainSpec] = {
    k: DomainSpec(k, title, field, chs, fs)
    for k, title, field, chs, fs in _GRAND_LEGION_TABLE
}


def run_self_test() -> None:
    """Verify all 300 Grand Legion divisions across calm, flip, flatline, NaN dropout, and shift."""
    rng = np.random.default_rng(3200)
    passed = 0
    for key, spec in GRAND_LEGION_DIVISIONS.items():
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
    print(f"GUARDIAN-ANGEL v{VERSION} 600-DIVISION GRAND LEGION SELF-TEST PASSED! ({passed}/300 new divisions verified: Calm + Flip + Flat + Shift + NaN)")


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel v{VERSION} — 300 Grand Legion Life-Safety Divisions")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--division", choices=list(GRAND_LEGION_DIVISIONS))
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.division:
        print(json.dumps(GRAND_LEGION_DIVISIONS[args.division].__dict__, indent=2))
        return
    print(f"Guardian-Angel v{VERSION} — 300 Grand Legion Life-Safety Divisions:")
    for k, s in GRAND_LEGION_DIVISIONS.items():
        print(f"  {k:<26s} | {s.field_name:<22s} | ch={len(s.channels)} | {s.title}")


if __name__ == "__main__":
    main()
