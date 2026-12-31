# Data Sources & Provenance

This directory separates two geographically independent data sources that are **never** merged row-wise.

---

## 1. NASA POWER Daily Meteorology — Marrakech, Morocco *(Versioned)*

- **File:** `Data/POWER_Point_Daily_20180101_20251231_031d63N_007d99W_LST.csv` (`~138 KB`)
- **Provider / Source:** NASA Langley Research Center (LaRC) POWER Project (`https://power.larc.nasa.gov/`), funded through the NASA Earth Science/Applied Science Program (MERRA-2 assimilation & CERES SYN1deg irradiance).
- **Location:** Marrakech / Haouz Plain grid cell (`31.63°N, -7.99°W`, MERRA-2 `0.5° × 0.625°` average elevation `836.94 m`).
- **Temporal Coverage:** `2018-01-01` to `2025-12-31` (`2,922` daily records, Local Standard Time `YEAR` + `DOY`).
- **Variables:** `T2M`, `T2M_MAX`, `T2M_MIN` (°C), `RH2M` (%), `PRECTOTCORR` (mm/day), `WS2M` (m/s at 2 m), `ALLSKY_SFC_SW_DWN` (MJ/m²/day). Missing sentinel `-999` (`0` missing values in this export).
- **Role in Project:** Inputs for the Moroccan FAO-56 Penman-Monteith $ET_0$ module (`ml/morocco/eto.py`) and `ml/processed/marrakech_eto_daily.csv`. Contains **meteorology only** (no soil moisture or irrigation measurements).
- **Attribution:** *"Data obtained from the NASA Langley Research Center (LaRC) POWER Project funded through the NASA Earth Science/Applied Science Program."*

---

## 2. Mendeley Precision-Irrigation Field Trial — Arnesano, Italy *(Excluded from Git)*

- **Local Folder (ignored by `.gitignore`):** `Data/Soil Moisture, Irrigation Actuator and Weather Dat/`
- **Origin:** Arnesano, Province of Lecce, Apulia, Italy (`40.349306°N, 18.081556°E`, Feb–Sep 2025), plus Open-Meteo ERA5 reanalysis weather (CC BY 4.0).
- **Why Excluded from Git:**
  1. **Size limits:** `01_raw_data/` totals `427.39 MB` (`raw_measurements.csv` = `243.58 MB`, `raw_actuators.csv` = `133.91 MB`, both exceeding GitHub's `100 MB` file limit), and `02_processed_data/` adds `31.41 MB`.
  2. **Attribution & redistribution status:** The local Mendeley `README.md` specifies **CC BY 4.0**, which mandates author/DOI attribution, while `Contributors` and `DOI` are still marked `[TO BE COMPLETED]` in the source export (`LICENSE.txt` and `CITATION.cff` are not included locally). Accordingly, both the Mendeley folder and the derived `ml/processed/clean_zones_1_2_4_5.csv` (`5.47 MB`) remain excluded from Git until complete citation/redistribution terms are verified.
- **Local Setup Note:** Place the extracted Mendeley directory at `Data/Soil Moisture, Irrigation Actuator and Weather Dat/` locally before running `python manage.py inspect_datasets`, `python manage.py train_models`, or `python manage.py test`.
