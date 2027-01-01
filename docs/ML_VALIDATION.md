# Validation Scientifique du Module Machine Learning

**Branche :** `feature/phase-a-ridge-8f-migration` (suite de `feature/ml-validation`)

**Portée :** Prévision d'humidité du sol à 24 h sur données expérimentales italiennes (Arnesano, Apulie)

**Statut de déploiement :** La migration contrôlée (**Stratégie B**) vers **Phase A + Ridge Regression (`alpha=100.0`, 8 features — `no_madp_no_flow_rate`)** est désormais effective en production (`ml/artifacts/ridge_regression.joblib`, `ml/reports/training_summary.json`). Les anciens artefacts 10 features (`HistGradientBoostingRegressor` baseline) et leur rapport sont archivés de façon non destructive dans `ml/backups/baseline_10f/` ainsi que dans `ml/reports/reference_10_features_summary.json` (aux côtés de `reference_32_features_summary.json` et `ablation_and_validation.json`). Les trois modèles ensemblistes (`HistGradientBoosting`, `Random Forest`, `XGBoost`) présents dans `ml/artifacts/` à 8 features sont uniquement des ré-entraînements comparatifs à hyperparamètres réutilisés, sans nouvelle recherche dédiée à 8 features.

**Statut géographique :** **Aucune validation terrain au Maroc n'a été réalisée.** Les données italiennes et les données météorologiques marocaines NASA POWER ne sont jamais mélangées.

---

## 1. Des 10 features initiales aux 8 features de production (Phase A)

Les modèles actifs (`ml/artifacts/*.joblib`) prédisent la variation résiduelle sur la fenêtre future stricte $(t,\, t+24\text{h}]$ ($\Delta SM_{24h} = \text{target\_mean\_24h} - SM_t$) et reconstruisent l'humidité prévue via $\widehat{SM}_{24h} = \text{clip}(SM_t + \widehat{\Delta SM}_{24h}, 0, 100)$.

Toutes les variables dynamiques sont strictement rétrospectives ($\le t$) avec une couverture minimale de `50%` (`72` pas sur 24 h, `18` pas sur 6 h) afin d'exclure toute fuite future (`water_vol_to_24h` et `real_moisture_delta` sont interdits). Les paramètres statiques sectoriels `madp` et `flow_rate` (`LEGACY_10_FEATURES`) ne font **plus** partie des entrées ML : `MADP` intervient exclusivement en aval comme règle agronomique de décision.

| # | Nom technique | Libellé (`MODEL_FEATURE_SPECS`) | Formule / Définition exacte | Unité | Rôle / Provenance | Statut 8f |
|---:|---|---|---|---|---|---|
| 1 | `soil_moisture` | Current Soil Moisture | $SM(t)$ nettoyée `[0,115]`, écrêtée $\le 100$ | `%` | État hydrique courant (`SUT0000n`) | **Actif** |
| 2 | `sm_change_past_24h` | Current vs. 24h Mean Moisture | $SM(t) - \overline{SM}_{[t-24\text{h},\,t]}$ (`min_periods=72`) | `%` | Écart à la moyenne mobile 24 h | **Actif** |
| 3 | `sm_change_past_6h` | Current vs. 6h Mean Moisture | $SM(t) - \overline{SM}_{[t-6\text{h},\,t]}$ (`min_periods=18`) | `%` | Écart à la moyenne mobile 6 h | **Actif** |
| 4 | `water_vol_past_24h` | Past 24h Irrigation | $\sum_{\tau \in [t-24\text{h},\,t]} \text{liters\_total}(\tau)$ | `L` | Volume appliqué (débit Z5 corrigé à `0.4 L/min`) | **Actif** |
| 5 | `hours_since_last_irrigation` | Hours Since Irrigation | $\min(240,\ (t - t_{\text{dernière\_irrigation}}) / 3600)$ | `h` | Temps écoulé depuis la dernière irrigation | **Actif** |
| 6 | `weather_temp` | Air Temperature | Température air à 2 m (`temperature_2m`) | `°C` | Réanalyse horaire Open-Meteo ERA5 (Arnesano) | **Actif** |
| 7 | `weather_radiation` | Solar Radiation | Rayonnement solaire direct (`direct_radiation`) | `W/m²` | Réanalyse horaire Open-Meteo ERA5 (Arnesano) | **Actif** |
| 8 | `ec` | Soil EC (Optional) | Conductivité électrique filtrée $\in [0, 1000]$ (sinon `NaN`) | `µS/cm` | Imputée par médiane Train Phase A (`194.0 µS/cm`) | **Actif** |
| 9 | `madp` | MADP Trigger Threshold | Seuil statique par secteur (`40`, `70`, `80`) | `%` | Conservé uniquement dans `SECTOR_METADATA` / logique post-prédiction | **Exclu du ML** |
| 10 | `flow_rate` | Emitter Flow Rate | Débit nominal secteur (`1.1` en Z1/Z2/Z4 ; `0.4` en Z5) | `L/min` | Variable proxy statique supprimée par ablation | **Exclu du ML** |

---

## 2. Audit du preprocessing et corrections de la Phase A

### Problèmes diagnostiqués sur la baseline (`35 214` lignes dans `clean_zones_1_2_4_5.csv`)
1. **Libellés trompeurs :** `sm_change_past_24h` et `sm_change_past_6h` étaient affichés comme `"24h/6h Moisture Trend"`, alors que leur corrélation avec les différences simples $SM_t - SM_{t-24\text{h}}$ n'est que de `0.437` à `0.617` selon le secteur (`0.692–0.810` à 6 h).
2. **Fenêtres passées sous-échantillonnées (`min_periods=1`) :** après une coupure sonde $> 24$ h, `rolling(..., min_periods=1)` calculait la moyenne sur quelques points — voire `1` seul point (`51` occurrences à 6 h, `1` à 24 h), forçant artificiellement l'écart à `0.0`. Au total, `1 754` lignes (`5.0%`) avaient $<50\%$ de couverture sur 24 h et `1 739` lignes (`4.9%`) avaient $<50\%$ sur 6 h.
3. **Inclusion de l'instant courant `t` dans la cible future :** `FixedForwardWindowIndexer(window_size=144)` sans décalage incluait $SM_t$ dans la fenêtre `[t, t+23h50m]`.
4. **Ordre écrêtage / filtrage :** valeurs $> 115\%$ écrêtées à `100%` avant le filtrage `[0, 115]` (`3` points en Zone 4).

### Corrections implémentées (`ml/preprocessing/builder.py` & `ml/config.py`)
- Validation `[0.0, 115.0]` appliquée **avant** l'écrêtage `(100, 115] -> 100.0`.
- Couverture minimale exigée sur les fenêtres passées : `MIN_PAST_24H_SAMPLES = 72` (`50%` de 144 pas) et `MIN_PAST_6H_SAMPLES = 18` (`50%` de 36 pas) ; exclusion des lignes ne satisfaisant pas ces minima.
- Exclusion stricte de $t$ dans la cible future : `df["soil_moisture"].shift(-1).rolling(window=forward, min_periods=72).mean()` (fenêtre `(t, t+24h]`).
- Libellés de `MODEL_FEATURE_SPECS` corrigés en `"Current vs. 24h Mean Moisture"` et `"Current vs. 6h Mean Moisture"` (avec champ `formula`), en conservant les clés techniques `MODEL_FEATURES` pour ne pas perturber les vues Django.

### Impact quantitatif de la Phase A (sur bornes temporelles fixes purgées de 24 h)
- **Effectifs :** `35 214 → 32 238` lignes (`Z1: 8 237 → 7 222`, `Z2: 8 657 → 8 333`, `Z4: 9 719 → 8 914`, `Z5: 8 601 → 7 769`).
- **Splits fixes (`train <= 2025-08-15 19:10`, `val: 08-16 19:10..08-22 12:20`, `test >= 2025-08-23 12:20`) :**
  - Baseline : `Train = 16 206`, `Val = 3 186`, `Test = 4 433` (Persistance Test `RMSE = 3.837%`, `MAE = 2.304%`, `R² = 0.9812`).
  - Phase A : `Train = 13 429`, `Val = 3 186`, `Test = 4 431` (Persistance Test `RMSE = 3.852%`, `MAE = 2.309%`, `R² = 0.9810`).
- **Effet sur les 4 modèles à 10 features (hyperparamètres de référence) :**
  - `Ridge` : Test RMSE s'améliore nettement (`1.525% → 1.134%`, Skill `60.2% → 70.6%`).
  - `XGBoost` : Test RMSE s'améliore (`1.083% → 1.037%`, Skill `71.8% → 73.1%`).
  - `HistGradientBoosting` : Test RMSE passe de `1.012%` à `1.043%` (effet sain du retrait de `t` et du nettoyage des reprises post-coupure), mais **son LOSO s'améliore sur les 4 secteurs** (`Z1: 2.329% → 1.520%`, `Z2: 0.797% → 0.242%`, `Z4: 3.141% → 2.876%`, `Z5: 3.015% → 2.371%`).
  - `Random Forest` : Test RMSE `1.146% → 1.174%` (`1.043%` après ré-accordage `TimeSeriesSplit(3)`, mais sans gain en LOSO Z4/Z5).

---

## 3. Étude d'ablation (`MADP` & `flow_rate`) et vérification des hyperparamètres

L'expérience complète a été exécutée sans écraser les modèles de production dans `ml/ablation.py` → [`ml/reports/ablation_and_validation.json`](../ml/reports/ablation_and_validation.json).

### Les 4 configurations testées sur les données Phase A (mêmes splits fixes)
1. **`full_10f` (`10` features) :** les 10 variables avec `madp` et `flow_rate`.
2. **`no_madp` (`9` features) :** suppression de `madp` (seuil statique de déclenchement).
3. **`no_flow_rate` (`9` features) :** suppression de `flow_rate` (débit nominal secteur).
4. **`no_madp_no_flow_rate` (`8` features) :** suppression des deux variables statiques de secteur ; le modèle ne voit plus que les signaux hydriques, l'irrigation passée, la météo et l'EC.

### Résultats comparatifs sur Train, Validation et Test (`ablation_phase_a_all_models`)

| Configuration | Modèle | Train RMSE | Val RMSE (`Skill`) | Test RMSE | Test MAE | Test R² | Delta R² | Skill vs Pers. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`full_10f` (10f)** | Ridge (`alpha=100`) | `1.805%` | `0.613%` (`82.0%`) | `1.134%` | `0.636%` | `0.9984` | `0.9130` | `+70.6%` |
| **`full_10f` (10f)** | Random Forest | `1.099%` | `0.883%` (`74.0%`) | `1.174%` | `0.533%` | `0.9982` | `0.9068` | `+69.5%` |
| **`full_10f` (10f)** | HistGradientBoosting | `1.066%` | `0.688%` (`79.7%`) | `1.043%` | `0.513%` | `0.9986` | `0.9265` | `+72.9%` |
| **`full_10f` (10f)** | XGBoost | `0.830%` | `0.713%` (`79.0%`) | `1.037%` | `0.494%` | `0.9986` | `0.9274` | `+73.1%` |
| **`no_madp` (9f)** | Ridge (`alpha=100`) | `1.849%` | `0.526%` (`84.5%`) | `1.019%` | `0.551%` | `0.9987` | `0.9299` | `+73.6%` |
| **`no_madp` (9f)** | HistGradientBoosting | `1.073%` | `0.702%` (`79.3%`) | `1.046%` | `0.551%` | `0.9986` | `0.9260` | `+72.8%` |
| **`no_flow_rate` (9f)** | Ridge (`alpha=100`) | `1.811%` | `0.579%` (`83.0%`) | `1.092%` | `0.591%` | `0.9985` | `0.9194` | `+71.6%` |
| **`no_flow_rate` (9f)** | HistGradientBoosting | `1.063%` | `0.697%` (`79.5%`) | `1.043%` | `0.510%` | `0.9986` | `0.9265` | `+72.9%` |
| **`no_madp_no_flow_rate` (8f)** | **Ridge (`alpha=100`)** ★ | **`1.850%`** | **`0.504%`** (`85.2%`) | **`1.019%`** | **`0.544%`** | **`0.9987`** | **`0.9298`** | **`+73.5%`** |
| **`no_madp_no_flow_rate` (8f)** | Random Forest | `1.132%` | `0.945%` (`72.2%`) | `1.268%` | `0.633%` | `0.9979` | `0.8913` | `+67.1%` |
| **`no_madp_no_flow_rate` (8f)** | HistGradientBoosting | `1.067%` | `0.689%` (`79.7%`) | `1.052%` | `0.562%` | `0.9986` | `0.9252` | `+72.7%` |
| **`no_madp_no_flow_rate` (8f)** | XGBoost | `0.839%` | `0.748%` (`78.0%`) | `1.059%` | `0.548%` | `0.9986` | `0.9243` | `+72.5%` |

*(Persistance Test sur Phase A `n=4 431` : `RMSE = 3.852%`, `MAE = 2.309%`, `R² = 0.9810` ; Persistance Validation `n=3 186` : `RMSE = 3.398%`, `MAE = 1.902%`, `R² = 0.9847`.)*

### Vérification des hyperparamètres sur 10 features (`TimeSeriesSplit`, 3 folds)
- **`Ridge` & `HistGradientBoosting` :** la recherche `TimeSeriesSplit(3)` sur Phase A retrouve **identiquement** les hyperparamètres existants (`alpha=100.0` ; `max_iter=350, max_depth=4, learning_rate=0.03, min_samples_leaf=15, l2_regularization=0.0`).
- **`Random Forest` :** le ré-accordage (`n_estimators=150, min_samples_leaf=5`) améliore Test (`1.174% → 1.043%`), mais dégrade le LOSO Z4 (`3.310% → 3.350%`) et Z5 (`2.772% → 2.869%`).
- **`XGBoost` :** un arbre plus profond (`max_depth=8`) sur-apprend sur la CV (`Val RMSE 0.713% → 0.929%`, `Test RMSE 1.037% → 1.060%`).

---

## 4. Comparaison Ridge vs HistGradientBoosting et résultats LOSO

### Comparaison directe sur les configurations clés (Phase A)

| Métrique | `HistGradientBoosting` (`full_10f`) | `HistGradientBoosting` (`8f`) | **`Ridge` (`no_madp_no_flow_rate` — 8f)** ★ |
|---|---:|---:|---:|
| **Train RMSE / MAE / R²** | `1.066%` / `0.681%` / `0.9983` | `1.067%` / `0.682%` / `0.9983` | `1.850%` / `1.147%` / `0.9947` |
| **Val RMSE / MAE / R² / Skill** | `0.688%` / `0.423%` / `0.9994` / `+79.7%` | `0.689%` / `0.434%` / `0.9994` / `+79.7%` | **`0.504%`** / **`0.372%`** / **`0.9997`** / **`+85.2%`** |
| **Test RMSE / MAE / R²** | `1.043%` / `0.513%` / `0.9986` | `1.052%` / `0.562%` / `0.9986` | **`1.019%`** / `0.544%` / **`0.9987`** |
| **Test Delta R² / Skill vs Pers.** | `0.9265` / `+72.9%` | `0.9252` / `+72.7%` | **`0.9298`** / **`+73.5%`** |
| **Test Alert F1 / Class Acc.** | `0.9905` / `0.9770` | `0.9949` / `0.9856` | `0.9893` / `0.9655` |
| **Test Alert Bal. Acc.** *(biais 99.19%)* | `0.4947` | `0.4990` | `0.5072` |
| **LOSO Z1 (Tomate champ, `n=6 604`)** | `RMSE=1.520%`, `R²=0.9876`, `Skill=+65.8%` | `RMSE=1.520%`, `R²=0.9876`, `Skill=+65.8%` | **`RMSE=0.902%`**, `MAE=0.521%`, **`R²=0.9956`**, **`Skill=+79.7%`** |
| **LOSO Z2 (Tomate champ, `n=5 124`)** | **`RMSE=0.242%`**, **`R²=0.9747`**, `Skill=+71.0%` | **`RMSE=0.236%`**, **`R²=0.9758`**, `Skill=+71.6%` | `RMSE=0.481%`, `MAE=0.411%`, `R²=0.8998`, `Skill=+42.2%` |
| **LOSO Z4 (Courgette, `n=5 616`)** | `RMSE=2.876%`, `R²=-0.2358`, `Skill=+31.0%` | `RMSE=2.830%`, `R²=-0.1969`, `Skill=+32.1%` | **`RMSE=2.100%`**, `MAE=1.311%`, **`R²=0.3412`**, **`Skill=+49.7%`** |
| **LOSO Z5 (Myrtille, `n=4 806`)** | `RMSE=2.371%`, `R²=0.1362`, `Skill=+63.2%` | `RMSE=2.280%`, `R²=0.2010`, `Skill=+64.6%` | **`RMSE=2.141%`**, `MAE=1.450%`, **`R²=0.2956`**, **`Skill=+66.8%`** |

### Détail complet de la candidate scientifique : `no_madp_no_flow_rate` — Ridge Regression (8 features)
- **Test par secteur (`n=4 431`) :**
  - **Z1 (`n=1 222`) :** `RMSE = 0.254%` (Pers. `0.969%`), `MAE = 0.212%`, `R² = -0.1682`, `Delta R² = 0.9310`, `Skill = +73.8%`
  - **Z2 (`n=1 081`) :** `RMSE = 0.451%` (Pers. `0.628%`), `MAE = 0.390%`, `R² = -2.2031`, `Delta R² = 0.4792`, `Skill = +28.2%`
  - **Z4 (`n=1 216`) :** `RMSE = 1.632%` (Pers. `4.444%`), `MAE = 0.782%`, `R² = -0.3493`, `Delta R² = 0.8638`, `Skill = +63.3%`
  - **Z5 (`n=912`) :** `RMSE = 1.081%` (Pers. `6.635%`), `MAE = 0.852%`, `R² = -2.0944`, `Delta R² = 0.9734`, `Skill = +83.7%`
- **Confusion matrix Test global (`target_mean_24h < madp`, `99.19%` positifs) :** `TP=4 336`, `FN=59`, `FP=35`, `TN=1` (`Precision=0.9920`, `Recall=0.9866`, `Specificity=0.0278`, `PR-AUC=0.9995`, `F1=0.9893`).
- **Confusion matrices LOSO :**
  - Z1 : `TN=1 561, FP=0, FN=0, TP=5 043` (`Bal. Acc = 1.0000`)
  - Z2 : `TN=1, FP=0, FN=0, TP=5 123` (`Bal. Acc = 1.0000`)
  - Z4 : `TN=1 766, FP=305, FN=361, TP=3 184` (`Bal. Acc = 0.8754`)
  - Z5 : `TN=350, FP=0, FN=4, TP=4 452` (`Bal. Acc = 0.9996`)

### Pourquoi `Ridge (8 features)` est retenue comme candidate scientifique
1. **Élimination du biais de proxy secteur :** Dans `Ridge 10f`, `madp` recevait un poids standardisé fort (`+2.9594` sur la baseline), créant un biais systématique lorsqu'un nouveau secteur a un autre seuil (`LOSO Z1: 3.139%` avec `madp` contre `0.902%` sans `madp` ni `flow_rate`).
2. **Meilleure généralisation linéaire hors secteur :** Sans constantes de secteur, `Ridge` extrapole linéairement sur les plages hautes d'humidité là où les arbres (`HistGradientBoosting`, `RF`, `XGBoost`) plafonnent aux feuilles observées dans les autres zones (`LOSO Z4: RMSE 2.100% / R² 0.3412` pour `Ridge 8f` contre `2.830% / -0.1969` pour `HistGB 8f`).

---

## 5. Difficultés persistantes en Zones 4 et 5 et risques de biais

1. **Régimes hydriques disjoints entre secteurs :**
   - En saison active, Z1 (`moyenne 31.0%`) et Z2 (`19.0%`) sont très secs, alors que **Z4 (Courgette)** reste entre `60%` et `100%` (moyenne `80.6%`, irrigation moyenne `52.7 L/24h`) et **Z5 (Myrtille)** a un débit réduit (`0.4 L/min`, moyenne `66.7%`, amplitude $\Delta SM_{24h} \in [-32.9\%, +42.8\%]$).
   - Lorsqu'on exclut Z4 ou Z5 en LOSO, aucun des 3 autres secteurs ne couvre cette plage d'humidité ou ce régime hydraulique : le `R²` reste modeste (`0.3412` en Z4, `0.2956` en Z5 même avec le meilleur modèle `Ridge 8f`, et négatif en Z4 pour tous les arbres).
2. **`R²` global trompeur vs `R²` intra-secteur :**
   - Le `R² = 0.9987` sur le Test agrégé provient principalement de l'écart inter-secteurs (`~19%` en Z2 vs `~80%` en Z4). Calculé séparément par secteur sur la fenêtre Test de fin août (où la variance temporelle est faible), le `R²` est négatif (`-0.17` à `-2.20` pour Ridge 8f, `-0.38` à `-3.08` pour HistGB), même si le gain relatif vs persistance (`Delta R² = 0.48–0.97`, `Skill = +28% à +84%`) demeure net.
3. **Biais de politique d'irrigation dans la cible :**
   - Comme l'irrigation future (`water_vol_to_24h`) est exclue pour éviter toute fuite, le modèle prédit la moyenne des 24 h suivantes **sous la politique historique d'irrigation de la ferme d'Arnesano**, et non le dessèchement pur sans irrigation.
4. **Déséquilibre extrême des alertes en fin de saison :**
   - Dans le jeu de Test (`23–31 août`), **`99.19%` (`4 395 / 4 431`)** des lignes ont une cible `< MADP` (et `100%` en Validation). La spécificité et la Balanced Accuracy sur les alertes binaires de ce split (`0.0278` / `0.5072`) ne sont donc pas statistiquement représentatives ; le RMSE, le MAE, le `Delta R²` et le `Skill` restent les métriques principales.

---

## 6. Contrôles hors distribution (OOD — `ml/ood.py`)

### Principe et provenance stricte sans fuite
- Le module [`ml/ood.py`](../ml/ood.py) utilise désormais par défaut **`PHASE_A_TRAIN_OOD_REFERENCE`** (calculée exclusivement sur le split d'entraînement Phase A `ts <= 2025-08-15 19:10:00`, `n=13 429`, médiane `ec = 194.0 µS/cm`, sans fuite vers `Val` ni `Test`), tout en conservant `BASELINE_TRAIN_OOD_REFERENCE` et `compute_training_ood_reference(train_df)` pour comparaison historique.
- La fonction `predict_24h_moisture()` dans [`ml/inference.py`](../ml/inference.py) préserve **l'intégralité des 21 clés existantes plus les 2 champs OOD (23 clés au total)**, applique le contrôle OOD Phase A sur les **8 features ML**, et résout le seuil agronomique `MADP` en aval via `madp_threshold` ou `SECTOR_METADATA[sector]["MADP"]`.

### Seuils empiriques actifs issus de `Phase A Train` (`n=13 429`)

| Variable | Type | Support Train `[min, max]` | Cœur `[p01, p99]` | Catégories connues / Règles |
|---|---|---:|---:|---|
| `soil_moisture` | Continue | `[7.00, 100.00] %` | `[18.00, 89.36] %` | Vérifie aussi `[sm_min, sm_max]` du secteur |
| `sm_change_past_24h` | Continue | `[-23.0926, +30.5547] %` | `[-11.8599, +15.5196] %` | Alerte queue hors `[p01, p99]`, OOD hors `[min, max]` |
| `sm_change_past_6h` | Continue | `[-21.6665, +27.8571] %` | `[-12.1781, +14.9832] %` | Idem |
| `water_vol_past_24h` | Continue | `[0.00, 506.00] L` | `[0.00, 231.00] L` | Queue si `> 231.0 L`, OOD si `> 506.0 L` |
| `hours_since_last_irrigation` | Continue | `[0.00, 240.00] h` | `[0.00, 240.00] h` | Plafonnée à `240 h` |
| `weather_temp` | Continue | `[9.1925, 41.285] °C` | `[13.4208, 37.3725] °C` | OOD si `> 41.285 °C` (fréquent l'été au Maroc) ou `< 9.1925 °C` |
| `weather_radiation` | Continue | `[0.00, 813.325] W/m²` | `[0.00, 782.0333] W/m²` | **ERA5 `direct_radiation` uniquement** (non équivalent à NASA POWER all-sky) |
| `ec` | Continue | `[15.00, 515.00] µS/cm` | `[20.00, 428.00] µS/cm` | Manquante autorisée (`1.62%` Train → médiane `194.0 µS/cm`, statut `near_boundary`) |
| Contexte optionnel | Catégorie | — | — | `sector ∈ {1,2,4,5}`, `soil_model ∈ {TOMATO,ZUCCHINI,BLUEBERRY}_SOIL`, `weather_source ∈ {open_meteo_era5}`, `region` = Arnesano/Italie |

### Limites des seuils OOD (avertissement obligatoire)
- **Les contrôles OOD mesurent une proximité statistique univariée à l'enveloppe d'entraînement d'Arnesano.**
- Un statut `in_distribution` **ne garantit pas** l'absence d'erreur dans des combinaisons multivariées inédites, **ne constitue pas une validation agronomique**, et **ne rend pas le modèle applicable aux sols marocains**.

---

## 7. Limites scientifiques globales et absence de validation au Maroc

1. **Incompatibilité climatique et radiative (Italie vs Maroc) :**
   - Entre février et septembre 2025, Arnesano présente en moyenne `20.86 °C` et `64.96%` d'humidité relative (`~293.2 mm` de pluie), contre `22.96 °C`, `42.50%` HR et `125.85 mm` à Marrakech (`T2M_MAX` jusqu'à `45.35 °C` sur 2018–2025, dépassant le maximum d'entraînement `41.285 °C` d'Arnesano).
   - **Les variables `weather_radiation` (ERA5 *direct radiation* horaire, `0–813 W/m²`) et `ALLSKY_SFC_SW_DWN` de NASA POWER (moyenne journalière *all-sky*, `2.99–32.84 MJ/m²/j` soit `34.6–380.1 W/m²`) ne mesurent pas la même grandeur physique** et ne doivent pas être substituées directement sans calibration.
2. **Absence totale de capteurs de sol marocains :**
   - Le fichier NASA POWER (`2 922` jours) ne contient aucune mesure d'humidité du sol, d'EC, de pH, ni de vanne d'irrigation. Le module marocain repose donc uniquement sur le bilan climatique FAO-56 ($ET_0 / ET_c$) et non sur le modèle ML.
3. **Artéfacts de reconstruction d'actuateurs (Mendeley) :**
   - Dans `01_raw_data/raw_actuators.csv`, `80.9%` des états de vanne sont reconstruits/inférés par la plateforme IoT, et les volumes d'eau reposent sur des débits nominaux (`1.1` / `0.4 L/min`) plutôt que sur des compteurs volumétriques physiques.
4. **Reproductibilité vérifiée de la migration vers 8 features (`feature/phase-a-ridge-8f-migration`) :**
   - `ml/train.py` reconstruit exactement `32 238` lignes (`Z1=7 222`, `Z2=8 333`, `Z4=8 914`, `Z5=7 769`) et utilise `fixed_window_chronological_split` (`13 429` Train / `3 186` Val / `4 431` Test).
   - La comparaison entre `ml/reports/training_summary.json` fraîchement entraîné et `ablation_and_validation.json` (`no_madp_no_flow_rate`) est **exacte au millième près** sur tous les indicateurs de `Ridge 8f` (`Train=1.850%`, `Val=0.504%`, `Test=1.019%`, `MAE=0.544%`, `Delta R²=0.9298`, `Skill=+73.5%`, et LOSO `0.902% / 0.481% / 2.100% / 2.141%`) ainsi que sur les 3 modèles comparatifs à hyperparamètres réutilisés (`Random Forest`, `HistGradientBoosting`, `XGBoost`).
   - Seul `Ridge Regression (L2 Baseline, alpha=100.0)` est le modèle de production scientifiquement validé sur 8 features ; les pages `/`, `/irrigation/`, `/datasets/` et `/evaluation/` distinguent désormais clairement la progression `32f → 10f → 8f`, le seuil agronomique `MADP` hors ML, le module italien ML et le module marocain FAO-56.
