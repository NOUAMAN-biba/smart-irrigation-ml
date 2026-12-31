# Dataset Inspection & Limitations Report

**Project:** Smart Irrigation Recommendation System for Moroccan Agriculture  
**Phase:** Phase 1 — Infrastructure & Dataset Inspection (Pre-Training)  
**Scope:** Strictly read-only empirical audit of all datasets inside `Data/`

---

## 1. Executive Summary

Two geographically and structurally independent datasets are present in `Data/`:

1. **Mendeley Precision-Irrigation Field Trial (`Data/Soil Moisture, Irrigation Actuator and Weather Dat/`)** — IoT soil probe telemetry, reconstructed irrigation/fertigation valve events, and Open-Meteo ERA5 reanalysis weather for **5 experimental sectors in Arnesano, Lecce, Apulia, Italy** (`40.349306°N, 18.081556°E`) covering **February–September 2025**.
2. **NASA POWER Point Daily Meteorology (`Data/POWER_Point_Daily_20180101_20251231_031d63N_007d99W_LST.csv`)** — Daily satellite/reanalysis meteorology (MERRA-2 & CERES SYN1deg) for **Marrakech / Haouz Plain, Morocco** (`31.63°N, -7.99°W`, grid elevation `836.94 m`) covering **2018-01-01 to 2025-12-31** (2,922 days).

**Key Architectural Decision:**  
These two datasets **must never be merged row-wise**. The Mendeley dataset provides soil moisture, irrigation events, and weather in **Italy** (useful for learning soil–water–weather dynamics and building modeling pipelines), whereas NASA POWER provides long-term **Moroccan** meteorological conditions with **zero soil moisture or irrigation measurements**. Any model trained on the Arnesano data is **not yet validated for Moroccan farms**.

---

## 2. Dataset A — Mendeley Field Trial (Arnesano, Italy)

### 2.1 Geographical & Experimental Context

- **Site:** Arnesano, Province of Lecce, Apulia, Italy (`40.349306°N, 18.081556°E`)
- **Timestamps:** Naive local time (`Europe/Rome`), no DST correction
- **Experimental Sectors (1–5):**
  - **Zone 1 & Zone 2:** Tomato, open field (`TOMATO_SOIL`; PWP=20%, MADP=40%, FC=60%, SP=80%, flow rate `1.1 L/min`)
  - **Zone 3:** Tomato, pots (`TOMATO_POT`; PWP=30%, MADP=60%, FC=80%, SP=90%, flow rate `1.1 L/min`)
  - **Zone 4:** Zucchini (`ZUCCHINI_SOIL`; PWP=40%, MADP=80%, FC=90%, SP=95%, flow rate `1.1 L/min`)
  - **Zone 5:** Blueberry (`BLUEBERRY_SOIL`; PWP=35%, MADP=70%, FC=90%, SP=95%, actual flow rate `0.4 L/min`)
- *(A 6th valve/probe ID ending in `6` exists in raw exports but was not cultivated/monitored consistently and is excluded from processed layers.)*

### 2.2 Layer Breakdown

#### A. `01_raw_data/` (Preserved Untouched Source Data)
- `raw_sensor/MEASUREMENT_all.csv` (~486,894 rows, 25.37 MB) and 7 sensor-type subsets (`ce`, `ph`, `ste`, `sti`, `sue`, `sui`, `sut`).
- `raw_irrigation_actuators/raw_actuators.csv` (~3,055,944 rows, 133.91 MB): platform valve states where only **19.1%** (`is_raw = True`) are physically observed transitions and **80.9%** are platform-inferred states.
- `raw_irrigation_actuators/raw_measurements.csv` (~6,034,225 rows, 243.58 MB): minute-resampled provenance view (8.1% `is_raw = True`), unused by the reference pipeline.
- `raw_irrigation_actuators/raw_nominal_flow_rates.csv` (10 rows): nominal flow registry (`1.1 L/min` for `AIRR*` valves, `1.32 L/min` per `AFIRR00001` fertigation channel; Sector 5's `0.4 L/min` emitter line is not reflected in the raw registry).

#### B. `02_processed_data/irrigation_events/`
- `final_irrigation_events.csv`: **789 validated events** (`432` standard irrigations, `357` fertigations) from `2025-02-17 16:10:00` to `2025-08-31 15:16:00`. Stop reasons: `fertigation_timeout` (417), `physical_valve_closure` (282), `time_restriction` (59), `humidity_threshold` (31). Duration range: `0.25 h` to `9.53 h` (mean `1.13 h`).
- `sector_statistics_report.csv`: Per-sector event summary showing `irrigation_optimal_start_percent` ranging from **5.88%** (Sector 5) and **25.0%** (Sector 3) to **62.22%** (Sector 1) and **65.65%** (Sector 2).

#### C. `02_processed_data/merged/`
- `dataset_zone_{1..5}.csv`: **33,259 rows × 18 columns** each on a continuous 10-minute grid (`2025-02-09 00:00:00` to `2025-09-27 23:00:00`).
- **Missingness:** `soil_moisture` is missing in **63.4%–69.6%** of rows per sector; `ec` is missing in **51.5%–68.1%**; `ph` is missing in **16.1%–19.2%**; on-site air sensors (`outside_temperature`, `inside_temperature`, `outside_humidity`, `inside_humidity`) have **73.1%–93.7%** missingness pooled.
- `liters_total` correctly reaches `11.0 L` per 10-min bin in Zones 1–4 and `4.0 L` in Zone 5 (`0.4 L/min`).

#### D. `02_processed_data/preprocessed/` (Initial ML Candidate Tables — 47,068 Total Rows × 23 Columns)

| File | Rows | Start → End | Soil Moisture (Min/Mean/Max %) | Out-of-Band EC / pH | 144-Row Span (Median / Max) | Spearman ρ (`water_vol_to_24h` vs `real_moisture_delta`) |
|---|---:|---|---|---|---|---:|
| `dataset_zone_1_preprocessed.csv` | 9,531 | 2025-02-28 15:00 → 2025-09-04 18:50 | 7.0 / 32.4 / 80.0 | 0 / 0 | 24.7 h / 524.2 h | -0.011 |
| `dataset_zone_2_preprocessed.csv` | 11,929 | 2025-02-28 14:20 → 2025-09-23 10:10 | 3.0 / 25.5 / 82.0 | 0 / 0 | 24.0 h / 601.0 h | -0.057 |
| `dataset_zone_3_preprocessed.csv` | 1,118 | 2025-02-14 13:10 → 2025-06-25 08:10 | 21.0 / 77.6 / 100.0 | **19 EC / 12 pH** | **335.7 h / 678.0 h** | -0.222 |
| `dataset_zone_4_preprocessed.csv` | 12,676 | 2025-03-01 07:10 → 2025-09-23 14:40 | 35.0 / 76.7 / 100.0 | 0 / 0 | 24.3 h / 416.3 h | +0.132 |
| `dataset_zone_5_preprocessed.csv` | 11,814 | 2025-02-11 09:20 → 2025-09-22 20:00 | 0.0 / 54.1 / 100.0 | **26 EC / 33 pH** | 28.3 h / 639.8 h | +0.079 |

*Note:* All 5 preprocessed CSVs have `144` missing values in `real_moisture_delta` (trailing rows) and `0` missing values in the other 22 columns.

#### E. `03_code/` (Reference Code Only)
- Reference scripts (`config.py`, `00_irrigation_actuators_cleaning.py`, `01_merge_datasets.py`, `02_preprocessing.py`) are preserved as provenance reference and are **not** executed by Django.
- Notably, `03_code/02_preprocessing.py` includes fixes (grid-based 144-step windows, `SENSOR_VALID_RANGES` filtering, and `0.4 L/min` flow rate for Sector 5) that are **not yet reflected** in the published `02_processed_data/preprocessed/` files!

---

## 3. Dataset B — NASA POWER Daily Meteorology (Marrakech, Morocco)

- **File:** `Data/POWER_Point_Daily_20180101_20251231_031d63N_007d99W_LST.csv`
- **Location:** `31.63°N, -7.99°W` (Marrakech / Haouz Plain), MERRA-2 `0.5° × 0.625°` grid average elevation `836.94 m`.
- **Coverage:** `2018-01-01` to `2025-12-31` (**2,922 daily records**, continuous, `0` missing values, `0` `-999` sentinels).
- **Variables (7 meteorological + `YEAR`, `DOY`):**
  - `T2M` (°C): mean `19.52`, min `3.79`, max `36.50`
  - `T2M_MAX` (°C): mean `27.76`, min `5.70`, max `45.35`
  - `T2M_MIN` (°C): mean `13.08`, min `-1.54`, max `29.21`
  - `RH2M` (%): mean `47.32`, min `11.50`, max `94.11`
  - `PRECTOTCORR` (mm/day): mean `0.78`, max `101.74` (annual totals: `422.9` mm in 2018; `195.5` mm in 2019; `388.7` mm in 2020; `254.1` mm in 2021; `271.8` mm in 2022; `238.5` mm in 2023; `192.2` mm in 2024; `314.3` mm in 2025)
  - `WS2M` (m/s at 2 m): mean `2.23`, min `0.72`, max `6.10`
  - `ALLSKY_SFC_SW_DWN` (MJ/m²/day): mean `20.44`, min `2.99`, max `32.84`

---

## 4. Direct 2025 Climate Contrast (Arnesano vs. Marrakech, 2025-02-09 to 2025-09-27)

| Metric | Arnesano, Italy (Open-Meteo ERA5) | Marrakech, Morocco (NASA POWER) |
|---|---|---|
| Mean Air Temperature | `20.86 °C` (range `0.80` to `41.28 °C`) | `22.96 °C` (daily min `3.68`, max `43.76 °C`) |
| Mean Relative Humidity | `64.96 %` | `42.50 %` |
| Precipitation (231-day window) | `~293.2 mm` *(hourly-rate adjusted)* | `125.85 mm` |
| Mean Wind Speed | `3.21 m/s` (`11.57 km/h` @ 10 m) | `2.41 m/s` (@ 2 m) |
| Mean Solar Irradiance | `177.32 W/m²` *(direct radiation)* | `23.89 MJ/m²/d` (`~276.48 W/m²` all-sky) |

Marrakech is significantly hotter, drier (`-22.5` percentage points RH), receives less than half the rainfall during the growing season, and experiences substantially higher solar radiation load — confirming strong **climate domain shift**.

---

## 5. Summary of Dataset Limitations & Phase 2 Prerequisites

1. **No Moroccan Soil or Irrigation Labels:** NASA POWER lacks soil moisture, soil EC/pH, crop types, irrigation triggers, and water-volume targets.
2. **Geographical Domain Shift:** Models trained on Arnesano (Italy) cannot be claimed valid for Moroccan farms without local soil calibration, crop coefficients, and field validation.
3. **Surviving Sensor Overflow Codes in Published Preprocessed CSVs:** Zones 3 and 5 still contain 16-bit fault values (`EC` in `[-32256, 31488]`, `pH` up to `76.76`). Preprocessing before training must enforce `EC ∈ [0, 1000]` and `pH ∈ [3, 9]`.
4. **Irregular 144-Row Horizons in `preprocessed/`:** Because `preprocessed/` dropped missing rows before shifting 144 rows, `target_mean_24h` / `target_point_24h` frequently span multi-day/multi-week gaps (especially Zone 3, median `335.7 h`). Rebuilding true 24-hour grid targets from `02_processed_data/merged/` (mirroring `03_code/02_preprocessing.py`) should be evaluated prior to final training.
5. **Zone 5 Flow-Rate Discrepancy:** Published `dataset_zone_5_preprocessed.csv` computes `water_vol_to_24h` and `water_vol_past_4h` at `1.1 L/min` instead of `0.4 L/min`.
6. **Data Leakage Hazards:** `real_moisture_delta` must never be used as an input feature; `water_vol_to_24h` is forward-looking and must be excluded in purely predictive benchmarks; random train/test splits must be avoided in favor of chronological splits.
7. **Interpolated Rainfall Rate Artifact in `merged/`:** `weather_rain` in `merged/` was linearly interpolated from hourly `mm/h` without dividing by 6 intervals/hour, so summing 10-minute bins overstates rainfall 6×.
8. **Reconstructed Actuators & Nominal Flows:** 80.9% of raw valve records are synthetic platform states, and water volumes rely on nominal emitter rates rather than physical flow meters.
