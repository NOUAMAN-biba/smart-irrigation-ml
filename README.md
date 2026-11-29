# 🌿 Système Intelligent de Recommandation d'Irrigation (Maroc)

Prototype de recommandation d'irrigation intelligente basé sur le Machine Learning et l'Apprentissage par Renforcement pour estimer **quand** et **combien** irriguer une parcelle selon la culture, l'humidité du sol, l'évapotranspiration ($ET_o / ET_c$) et les prévisions météorologiques.

**Contexte géographique et cultural ciblé :**
- **Haouz** : Olivier (climat semi-aride continental)
- **Souss-Massa** : Agrumes (climat aride méditerranéen)
- **Gharb** : Maraîchage (climat subhumide)

---

## 📂 Structure du projet

```text
projet_ML/
├── data/
│   ├── Irrigation_Scheduling_Dataset.csv   # Dataset principal (7 000 × 27)
│   ├── smart_irrigation_dataset.csv        # Données capteurs IoT (17 427 × 7)
│   └── data.csv                            # Capteurs température / humidité
├── smart_irrigation/
│   ├── notebooks/
│   │   └── irrigation_recommendation.ipynb # Notebook complet (EDA, ML, RL, Maroc)
│   ├── src/
│   │   ├── preprocessing.py                # Prétraitement & feature engineering
│   │   ├── models.py                       # RF, Gradient Boosting, XGBoost, LogReg, Ridge
│   │   ├── recommendation.py               # Moteur de recommandation & économie d'eau
│   │   └── rl_irrigation.py                # Extension RL (Q-Learning sur bilan hydrique)
│   ├── models/                             # Métriques JSON & noms de features
│   └── outputs/                            # Graphiques, matrices de confusion, courbes RL
├── .gitignore
└── README.md
```

---

## 📊 Jeux de données utilisés

- **`Irrigation_Scheduling_Dataset.csv`** *(principal)* : 7 000 observations et 27 variables couvrant le sol (`Soil_Moisture`, `Soil_Temperature`, `Soil_pH`, `Soil_EC`), la météo (`Ambient_Temperature`, `Relative_Humidity`, `Wind_Speed`, `Solar_Radiation`, `Rainfall_24h`, `Rainfall_Forecast_24h`), la culture (`Crop_Type`, `Growth_Stage`, `Crop_Coefficient`), l'évapotranspiration (`Evaporation_Demand`) et la cible `Irrigation_Action` (`No_Irrigation`, `Low`, `Medium`, `High`).
- **`smart_irrigation_dataset.csv`** *(IoT temps réel)* : 17 427 mesures temporelles de capteurs d'humidité du sol et d'ouverture de vanne (`valve_open`).

---

## 🤖 Approches & Résultats principaux

1. **Classification multi-classe (4 niveaux : `No_Irrigation`, `Low`, `Medium`, `High`)** :
   - Logistic Regression : **52.64 %** | XGBoost : **52.57 %** | Random Forest : **50.64 %** | Gradient Boosting : **50.36 %**.
   - Les classes `Low` et `Medium` se chevauchent fortement dans ce dataset synthétique ; la variable créée `Hydric_Deficit_Score` est la plus discriminante.
2. **Classification binaire (« Irriguer ? Oui / Non »)** :
   - Gradient Boosting : **83.4 %** (AUC = 0.887, F1 = 0.893)
   - Random Forest : **83.2 %** (AUC = 0.889, F1 = 0.892)
   - Logistic Regression : **81.1 %** (AUC = 0.899, F1 = 0.865)
3. **Régression du volume / besoin hydrique** :
   - Volume recommandé (`Recommended_Volume_mm`) : Random Forest **R² = 0.514** (RMSE = 11.82 mm).
   - Besoin hydrique net (`Net_Water_Need_mm`) : Random Forest **R² = 1.000** (MAE = 0.02 mm).
4. **Données IoT réelles (`smart_irrigation_dataset.csv` → `valve_open`)** :
   - Sans fuite de données (uniquement humidité du sol, lags temporels, moyenne mobile et heure) : Random Forest atteint **98.9 % d'accuracy** (AUC = **0.999**, F1 = **0.970**).
5. **Extension Apprentissage par Renforcement (`Q-Learning` sur bilan hydrique 180 jours)** :
   - **Haouz (Olivier)** : **38.1 %** d'économie d'eau (`7 800` vs `12 600 m³/ha`, 0 jour de stress).
   - **Souss-Massa (Agrumes)** : **35.2 %** d'économie d'eau (`10 200` vs `15 750 m³/ha`, 0 jour de stress).
   - **Gharb (Maraîchage)** : **39.0 %** d'économie d'eau (`9 600` vs `15 750 m³/ha`, 0 jour de stress).

---

## 🚀 Installation et exécution

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib jupyter
```

### Lancer le pipeline ou la démonstration

```bash
# Prétraitement
python smart_irrigation/src/preprocessing.py

# Prototype de recommandation (3 zones marocaines)
python smart_irrigation/src/recommendation.py

# Benchmark Apprentissage par Renforcement (Q-Learning)
python smart_irrigation/src/rl_irrigation.py
```

### Lancer le notebook complet

```bash
jupyter notebook smart_irrigation/notebooks/irrigation_recommendation.ipynb
```
