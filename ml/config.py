"""Central ML configuration and dataset metadata constants.

All file paths are resolved relative to the project root so the package can
run independently of Django. Source datasets under ``Data/`` are strictly
read-only.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data"
MENDELEY_DIR = DATA_DIR / "Soil Moisture, Irrigation Actuator and Weather Dat"
MENDELEY_RAW_DIR = MENDELEY_DIR / "01_raw_data"
MENDELEY_PROCESSED_DIR = MENDELEY_DIR / "02_processed_data"
MENDELEY_PREPROCESSED_DIR = MENDELEY_PROCESSED_DIR / "preprocessed"
MENDELEY_MERGED_DIR = MENDELEY_PROCESSED_DIR / "merged"
MENDELEY_EVENTS_DIR = MENDELEY_PROCESSED_DIR / "irrigation_events"
MENDELEY_REF_CODE_DIR = MENDELEY_DIR / "03_code"

NASA_POWER_FILE = DATA_DIR / "POWER_Point_Daily_20180101_20251231_031d63N_007d99W_LST.csv"

ML_PROCESSED_DIR = PROJECT_ROOT / "ml" / "processed"
ML_ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"
ML_REPORTS_DIR = PROJECT_ROOT / "ml" / "reports"
CLEAN_TRAINING_CSV = ML_PROCESSED_DIR / "clean_zones_1_2_4_5.csv"
MARRAKECH_ETO_CSV = ML_PROCESSED_DIR / "marrakech_eto_daily.csv"
TRAINING_REPORT_JSON = ML_REPORTS_DIR / "training_summary.json"

# Geographical provenance (never merge across origins)
MENDELEY_ORIGIN = {
    "name": "Mendeley Precision-Irrigation Field Trial",
    "country": "Italy",
    "region": "Arnesano, Province of Lecce, Apulia",
    "latitude": 40.349306,
    "longitude": 18.081556,
    "timezone_note": "Europe/Rome naive local timestamps (no DST adjustment)",
    "sampling": "10-minute regular grid (merged) / cleaned irregular subset (preprocessed)",
    "weather_source": "Open-Meteo ERA5 Historical Reanalysis",
}

MOROCCO_ORIGIN = {
    "name": "NASA POWER Point Daily Meteorology",
    "country": "Morocco",
    "region": "Marrakech / Haouz Plain Grid Cell",
    "latitude": 31.63,
    "longitude": -7.99,
    "elevation_m": 836.94,
    "timezone_note": "LST daily records (YEAR + DOY)",
    "sampling": "Daily",
    "weather_source": "MERRA-2 & CERES SYN1deg",
}

# Experimental sector metadata documented in Mendeley README.md & DATA_DICTIONARY.md
SECTOR_METADATA = {
    1: {
        "sector": 1,
        "crop": "Tomato (Open Field)",
        "soil_model": "TOMATO_SOIL",
        "PWP": 20.0,
        "MADP": 40.0,
        "FC": 60.0,
        "SP": 80.0,
        "actual_flow_rate_l_min": 1.1,
        "preprocessed_flow_rate_l_min": 1.1,
    },
    2: {
        "sector": 2,
        "crop": "Tomato (Open Field)",
        "soil_model": "TOMATO_SOIL",
        "PWP": 20.0,
        "MADP": 40.0,
        "FC": 60.0,
        "SP": 80.0,
        "actual_flow_rate_l_min": 1.1,
        "preprocessed_flow_rate_l_min": 1.1,
    },
    3: {
        "sector": 3,
        "crop": "Tomato (Pots)",
        "soil_model": "TOMATO_POT",
        "PWP": 30.0,
        "MADP": 60.0,
        "FC": 80.0,
        "SP": 90.0,
        "actual_flow_rate_l_min": 1.1,
        "preprocessed_flow_rate_l_min": 1.1,
    },
    4: {
        "sector": 4,
        "crop": "Zucchini",
        "soil_model": "ZUCCHINI_SOIL",
        "PWP": 40.0,
        "MADP": 80.0,
        "FC": 90.0,
        "SP": 95.0,
        "actual_flow_rate_l_min": 1.1,
        "preprocessed_flow_rate_l_min": 1.1,
    },
    5: {
        "sector": 5,
        "crop": "Blueberry",
        "soil_model": "BLUEBERRY_SOIL",
        "PWP": 35.0,
        "MADP": 70.0,
        "FC": 90.0,
        "SP": 95.0,
        "actual_flow_rate_l_min": 0.4,
        "preprocessed_flow_rate_l_min": 1.1,  # Discrepancy in published preprocessed CSV
    },
}

# Zone 3 has 0 usable dense 24h-mean rows due to sparse sampling and early probe dropout.
TRAINING_SECTORS = (1, 2, 4, 5)

AGRONOMIC_CLASSES = {
    0: "Danger",
    1: "Stress",
    2: "Optimal",
    3: "Excess",
    4: "Saturation",
}

# Plausibility filters documented in DATA_DICTIONARY.md §3
SENSOR_VALID_RANGES = {
    "ec": (0.0, 1000.0),
    "ph": (3.0, 9.0),
    "soil_moisture": (0.0, 100.0),
}

# Published preprocessed CSV column governance (for auditing compatibility)
PREDICTIVE_FEATURES = [
    "weather_temp",
    "weather_humidity",
    "weather_rain",
    "weather_pressure",
    "weather_wind_speed",
    "weather_radiation",
    "soil_temperature_0-7cm",
    "soil_temperature_7-18cm",
    "ec",
    "ph",
    "soil_moisture",
    "irrigation_duration_minutes",
    "water_vol_past_4h",
]

CALENDAR_FEATURES = ["month", "day", "hour", "day_period", "quarter"]
SCHEDULE_ONLY_FEATURES = ["water_vol_to_24h"]  # Forward-looking leakage
FORBIDDEN_LEAKAGE_COLUMNS = ["real_moisture_delta", "target_point_24h", "target_mean_24h", "target_delta_24h"]
TARGET_COLUMNS = ["target_mean_24h", "target_point_24h"]

# Original 32-feature set kept only as reference metadata for comparison
LEGACY_32_FEATURES = [
    "soil_moisture",
    "ec",
    "ph",
    "weather_temp",
    "weather_humidity",
    "weather_rain",
    "weather_pressure",
    "weather_wind_speed",
    "weather_radiation",
    "soil_temperature_0-7cm",
    "soil_temperature_7-18cm",
    "irrigation_duration_minutes",
    "water_vol_past_4h",
    "water_vol_past_24h",
    "water_vol_past_72h",
    "rain_past_24h_mm",
    "rain_past_72h_mm",
    "temp_mean_past_24h",
    "rh_mean_past_24h",
    "rad_mean_past_24h",
    "sm_mean_past_6h",
    "sm_mean_past_24h",
    "sm_change_past_6h",
    "sm_change_past_24h",
    "hours_since_last_irrigation",
    "hour_sin",
    "hour_cos",
    "pwp",
    "madp",
    "fc",
    "sp",
    "flow_rate",
]

# Archived 10-feature set from baseline prior to MADP/flow_rate ablation
LEGACY_10_FEATURES = [
    "soil_moisture",
    "sm_change_past_24h",
    "sm_change_past_6h",
    "water_vol_past_24h",
    "hours_since_last_irrigation",
    "weather_temp",
    "weather_radiation",
    "ec",
    "madp",
    "flow_rate",
]

# Final scientifically validated 8-feature set selected via Phase A + MADP/flow_rate ablation
# (static MADP threshold separated into post-prediction decision logic; emitter flow_rate excluded).
MODEL_FEATURES = [
    "soil_moisture",
    "sm_change_past_24h",
    "sm_change_past_6h",
    "water_vol_past_24h",
    "hours_since_last_irrigation",
    "weather_temp",
    "weather_radiation",
    "ec",
]

MODEL_FEATURE_SPECS = [
    {"name": "soil_moisture", "label": "Current Soil Moisture", "unit": "%", "min": 0.0, "max": 100.0, "step": "any", "required": True, "formula": "SM(t)"},
    {"name": "sm_change_past_24h", "label": "Current vs. 24h Mean Moisture", "unit": "%", "min": -100.0, "max": 100.0, "step": "any", "required": True, "formula": "SM(t) - mean(SM[t-24h, t))"},
    {"name": "sm_change_past_6h", "label": "Current vs. 6h Mean Moisture", "unit": "%", "min": -100.0, "max": 100.0, "step": "any", "required": True, "formula": "SM(t) - mean(SM[t-6h, t))"},
    {"name": "water_vol_past_24h", "label": "Past 24h Irrigation", "unit": "L", "min": 0.0, "max": 2000.0, "step": "any", "required": True, "formula": "sum(L[t-24h, t])"},
    {"name": "hours_since_last_irrigation", "label": "Hours Since Irrigation", "unit": "h", "min": 0.0, "max": 240.0, "step": "any", "required": True, "formula": "min(240, t - t_last_irrig)"},
    {"name": "weather_temp", "label": "Air Temperature", "unit": "°C", "min": -20.0, "max": 60.0, "step": "any", "required": True, "formula": "ERA5 T2m(t)"},
    {"name": "weather_radiation", "label": "Solar Radiation", "unit": "W/m²", "min": 0.0, "max": 1500.0, "step": "any", "required": True, "formula": "ERA5 direct_radiation(t)"},
    {"name": "ec", "label": "Soil EC (Optional)", "unit": "µS/cm", "min": 0.0, "max": 1000.0, "step": "any", "required": False, "formula": "EC(t)"},
]

REFERENCE_32_REPORT_JSON = ML_REPORTS_DIR / "reference_32_features_summary.json"
REFERENCE_10_REPORT_JSON = ML_REPORTS_DIR / "reference_10_features_summary.json"

# Reference pipeline cleaning parameters (aligned with 03_code/config.py)
SAMPLING_INTERVAL = "10min"
INTERPOLATION_LIMIT = 2
MOISTURE_VALID_RANGE = (0.0, 115.0)
MOISTURE_CLIP_MAX = 100.0
SPIKE_WINDOW = 9
SPIKE_THRESHOLD = 15.0
FLATLINE_WINDOW = 12
TARGET_HORIZON_STEPS = 144
MIN_WINDOW_SAMPLES = 72
PAST_24H_STEPS = 144
PAST_6H_STEPS = 36
MIN_PAST_24H_SAMPLES = 72
MIN_PAST_6H_SAMPLES = 18
ACTIVE_SEASON_CUTOFF = "2025-08-31 23:59:59"

NASA_MISSING_SENTINEL = -999
NASA_VARIABLES = {
    "T2M": "MERRA-2 Temperature at 2 Meters (°C)",
    "T2M_MAX": "MERRA-2 Max Temperature at 2 Meters (°C)",
    "T2M_MIN": "MERRA-2 Min Temperature at 2 Meters (°C)",
    "RH2M": "MERRA-2 Relative Humidity at 2 Meters (%)",
    "PRECTOTCORR": "MERRA-2 Precipitation Corrected (mm/day)",
    "WS2M": "MERRA-2 Wind Speed at 2 Meters (m/s)",
    "ALLSKY_SFC_SW_DWN": "CERES All-Sky Shortwave Downward Irradiance (MJ/m²/day)",
}

# Standard FAO-56 indicative Kc values by crop growth stage (Allen et al., 1998, Table 12)
FAO56_CROP_STAGES = {
    "ini": "Initial Stage",
    "mid": "Mid-Season Stage",
    "end": "Late-Season Stage",
}

FAO56_MOROCCO_CROPS = {
    "olive": {
        "label": "Olive Orchards (40–60% canopy)",
        "kc": 0.70,
        "stages": {"ini": 0.65, "mid": 0.70, "end": 0.70},
        "source": "Allen et al. (1998), FAO-56 Table 12",
    },
    "citrus": {
        "label": "Citrus (~70% canopy, no ground cover)",
        "kc": 0.65,
        "stages": {"ini": 0.70, "mid": 0.65, "end": 0.70},
        "source": "Allen et al. (1998), FAO-56 Table 12",
    },
    "tomato_mid": {
        "label": "Tomato (Open Field)",
        "kc": 1.15,
        "stages": {"ini": 0.60, "mid": 1.15, "end": 0.80},
        "source": "Allen et al. (1998), FAO-56 Table 12",
    },
    "wheat_mid": {
        "label": "Winter Wheat",
        "kc": 1.15,
        "stages": {"ini": 0.40, "mid": 1.15, "end": 0.30},
        "source": "Allen et al. (1998), FAO-56 Table 12",
    },
    "zucchini_mid": {
        "label": "Zucchini / Cucurbits",
        "kc": 1.00,
        "stages": {"ini": 0.50, "mid": 1.00, "end": 0.80},
        "source": "Allen et al. (1998), FAO-56 Table 12",
    },
}
