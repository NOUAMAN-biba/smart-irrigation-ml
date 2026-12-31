# Smart Irrigation Recommendation System for Moroccan Agriculture

Academic Machine Learning project built with **Django**, **SQLite**, **Bootstrap 5**, **Chart.js**, **Pandas**, **NumPy**, **Scikit-learn**, and **XGBoost**.

---

## Architecture & Clear Italy / Morocco Separation

The application strictly separates two independent modules so Italian field measurements and Moroccan weather records are never artificially merged:

1. **Module A — ML Experimental Module (`Arnesano, Italy` — Mendeley Dataset):**
   - Rebuilt cleanly from `Data/.../02_processed_data/merged/dataset_zone_{1,2,4,5}.csv` onto a 10-minute grid (`35,214` rows; EC/pH overflow codes masked, Zone 5 corrected to `0.4 L/min`, sparse Zone 3 excluded).
   - Trains and compares **Ridge Regression**, **Random Forest**, **HistGradientBoosting**, and **XGBoost** on **10 scientifically selected backward-looking features** (reduced from 32 original features via validation-only collinearity & permutation pruning) using a 24h-purged active-season chronological split.
   - Evaluates **Train**, **Validation**, and **Test** metrics, **32-vs-10 feature comparison**, **Alert Confusion Matrix (`< MADP`)**, and **Leave-One-Sector-Out (LOSO)** cross-sector validation.
   - Live inference in `/irrigation/` validates all **10 exact features** (loaded from real held-out test observations or edited explicitly without silently inventing defaults) and clearly states that models are **not field-validated for Marrakech**.

2. **Module B — Morocco Irrigation Planning Module (`Marrakech / Haouz` — NASA POWER):**
   - Uses `Data/POWER_Point_Daily_20180101_20251231_031d63N_007d99W_LST.csv` (`2,922` daily records, 2018–2025).
   - Computes daily **FAO-56 Penman-Monteith Reference Evapotranspiration ($ET_0$)** and estimates crop water requirements ($ET_c = ET_0 \times K_c$), effective rainfall (80%), and net/gross irrigation demand for **Olive**, **Citrus**, **Tomato**, **Wheat**, and **Zucchini**.
   - Explicitly distinguishes measured/reanalysis meteorological inputs from weather-based estimates (no Moroccan soil moisture sensor exists in `Data/`).

---

## Local Installation & Execution

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python manage.py migrate
python manage.py inspect_datasets
python manage.py train_models      # builds 10-feature clean dataset, trains & compares vs 32-feature baseline
python manage.py evaluate_models   # re-evaluates saved .joblib artifacts + LOSO without retraining
python manage.py runserver
```

### Web Pages
- **Dashboard:** `http://127.0.0.1:8000/`
- **Irrigation Recommendations & Planning:** `http://127.0.0.1:8000/irrigation/`
- **Dataset Overview:** `http://127.0.0.1:8000/datasets/`
- **Model Evaluation:** `http://127.0.0.1:8000/evaluation/`

### Run Tests

```powershell
python manage.py test
```
