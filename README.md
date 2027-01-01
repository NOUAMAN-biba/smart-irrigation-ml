# Smart Irrigation ML — Projet Universitaire

Projet académique de **Machine Learning**, **Deep Learning** et **planification hydrique FAO-56** dédié à l'aide à la décision en irrigation, comprenant :
- un **notebook principal reproductible** ([`notebooks/TP1_ML_DL.ipynb`](notebooks/TP1_ML_DL.ipynb)) consacré à la prévision à **J+1** du fort déficit hydrique climatique à **Marrakech / Haouz (Maroc)** ;
- une **plateforme web Django + module `ml/`** séparant strictement les données expérimentales de sondes de sol d'**Arnesano (Italie)** et la météorologie **NASA POWER de Marrakech (Maroc)**.

> **Avertissement scientifique :** les modèles de ce projet ne constituent **pas** un système d'irrigation directement validé sur le terrain au Maroc. Aucune donnée de sonde d'humidité du sol marocaine n'est présente dans le dépôt.

---

## 1. Objectif du projet

1. **Module Notebook — Marrakech / Haouz (`notebooks/TP1_ML_DL.ipynb`) :**
   - Explorer la série météorologique journalière **NASA POWER (2018–2025)** enrichie par l'évapotranspiration de référence **$ET_0$ FAO-56 Penman-Monteith**.
   - Prédire dès le jour **J** si le jour **J+1** présentera un **fort déficit hydrique climatique** ($ET_0 - P \ge 4.279\ \text{mm/jour}$, seuil médian calculé uniquement sur `Train 2018–2023`).
   - Comparer de façon équitable (même séparation chronologique purgée, `TimeSeriesSplit(n_splits=5)` sur `Train`, zéro fuite vers `Test`) : **Persistance**, **Régression Logistique**, **Random Forest**, **HistGradientBoosting** et **MLPClassifier** (première approche de Deep Learning tabulaire).
2. **Plateforme Web Django & Module ML expérimental (`apps/`, `config/`, `ml/`) :**
   - **Module A — Italie (`Arnesano`, Mendeley)** : régression d'humidité du sol à 24 h sur **8 variables rétrospectives Phase A** (modèle de production validé : **`Ridge Regression`, `alpha=100.0`** ; comparé à `Random Forest`, `HistGradientBoosting`, `XGBoost` et aux archives `32f`/`10f`), seuil agronomique `MADP` séparé post-prédiction, artefacts dans `ml/artifacts/` et rapports dans `ml/reports/`.
   - **Module B — Maroc (`Marrakech`, NASA POWER)** : calcul physique journalier FAO-56 ($ET_0 / ET_c$, `ml/morocco/eto.py`) et estimation climatique des besoins en eau (sans jamais fusionner les deux jeux de données).

---

## 2. Structure réelle du dépôt

```text
smart-irrigation-ml/
├── notebooks/
│   └── TP1_ML_DL.ipynb                       # Notebook principal (Parties 1, 2 et 3 exécutées)
├── Data/
│   ├── POWER_Point_Daily_20180101_20251231_031d63N_007d99W_LST.csv  # Météo NASA POWER Marrakech (versionnée)
│   └── README.md                             # Provenance des sources et exclusion Git de Mendeley
├── ml/
│   ├── config.py, train.py, ablation.py, inference.py, ood.py
│   ├── preprocessing/                        # Chargement lecture seule & pipeline de nettoyage
│   ├── models/                               # Ridge, Random Forest, HistGradientBoosting, XGBoost
│   ├── evaluation/                           # Métriques et splits chronologiques purgés
│   ├── morocco/eto.py                        # Calcul FAO-56 Penman-Monteith (Marrakech)
│   ├── processed/marrakech_eto_daily.csv     # Série ET0 + déficit climatique précalculée (versionnée)
│   ├── artifacts/*.joblib                    # Modèles 8f Phase A (production validée : Ridge 8f ; comparatifs RF/HGB/XGB)
│   └── reports/*.json                        # Résultats (Phase A 8f active, références 32f & 10f archivées, ablation Phase A/B)
├── apps/, config/, static/, templates/, manage.py  # Plateforme web Django (optionnelle pour le notebook)
├── docs/
│   ├── DATASET_REPORT.md                     # Audit détaillé des jeux de données
│   └── ML_VALIDATION.md                      # Validation scientifique du module ML (Italie)
├── requirements.txt                          # Dépendances Python (socle, notebook et outils optionnels)
└── README.md
```

---

## 3. Prérequis logiciels

- **Python vérifié localement :** **`3.11.9`** (aucune autre version ni autre système d'exploitation n'a été testé dans cet environnement).
- **Dépendances (détail dans `requirements.txt`) :**
  - *Socle Django / ML* : `Django>=5.2,<7.0`, `pandas>=2.2.0`, `numpy>=2.0.0`, `scikit-learn>=1.5.0`, `xgboost>=2.0.0`, `joblib>=1.4.0`.
  - *Nécessaires pour `notebooks/TP1_ML_DL.ipynb`* : `pandas`, `numpy`, `scikit-learn`, `matplotlib>=3.9.0`, `seaborn>=0.13.0`, `scipy>=1.13.0` (`Django` et `xgboost` ne sont **pas** requis par le notebook).
  - *Outils d'interface et d'export* : `jupyter>=1.1.0`, `nbconvert>=7.16.0`.
- *Note sur l'environnement de validation local :* Python `3.11.9` avec `pandas 3.1.1`, `numpy 2.4.6`, `scikit-learn 1.9.1`, `joblib 1.6.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `scipy 1.17.1`, `jupyter 1.1.1`, `nbconvert 7.17.2`. Les paquets `Django` et `xgboost` n'y étaient pas installés ; `torch`/`tensorflow`/`keras` ne sont importés dans aucun fichier du projet et ne sont donc pas listés dans `requirements.txt`.

---

## 4. Création d'un environnement virtuel et installation

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Pour exécuter uniquement `notebooks/TP1_ML_DL.ipynb` sans la plateforme Django ni XGBoost, vous pouvez installer : `pip install pandas numpy scikit-learn matplotlib seaborn scipy jupyter nbconvert`.)*

---

## 5. Lancement de Jupyter et ordre d'exécution

Depuis la racine du dépôt (`smart-irrigation-ml/`) :

```powershell
# Lancer Jupyter Notebook
jupyter notebook

# Ou lancer JupyterLab
jupyter lab
```

**Ordre exact d'exécution :**
1. **Unique notebook actif sur la branche `main` :** `notebooks/TP1_ML_DL.ipynb`.
2. Exécuter les cellules **dans l'ordre (de haut en bas)** :
   - **Partie 1** — Audit des données NASA POWER / $ET_0$ FAO-56 et analyse exploratoire (EDA).
   - **Partie 2** — Variables rétrospectives `J → J+1`, séparation chronologique purgée (`Train 2018–2023` / `Test 2024–2025`, purge du `2023-12-31`), baseline de **Persistance** et **Régression Logistique** (plus lecture seule des rapports `ml/reports/*.json` d'Arnesano).
   - **Partie 3** — Comparaison multi-modèles (**Random Forest**, **HistGradientBoosting**, **MLPClassifier**) avec `TimeSeriesSplit(n_splits=5)`, analyse des erreurs / transitions, importance par permutation, test exact de **McNemar**, sensibilité `gap=0 vs gap=1` et conclusion générale.
3. Le notebook détecte automatiquement la racine du dépôt (qu'il soit lancé depuis `smart-irrigation-ml/` ou `smart-irrigation-ml/notebooks/`) et n'utilise **aucun chemin absolu local**.

*(Note de provenance : `TP1_ML_DL.ipynb` est une reconstruction pédagogique cohérente réalisée à partir des ressources actives de `main`, le fichier TP original n'étant pas présent dans le dépôt. Un ancien prototype `smart_irrigation/notebooks/irrigation_recommendation.ipynb` est conservé uniquement à titre d'archive sur la branche Git `origin/archive/prototype-v1`.)*

---

## 6. Emplacement et obtention des données

| Source | Chemin attendu | Statut Git | Remarques |
|---|---|---|---|
| **NASA POWER Marrakech (2018–2025)** | `Data/POWER_Point_Daily_20180101_20251231_031d63N_007d99W_LST.csv` | **Versionnée** | `2 922` jours continus, `0` valeur manquante |
| **Série $ET_0$ FAO-56 Marrakech** | `ml/processed/marrakech_eto_daily.csv` | **Versionnée** | Générée par `ml/morocco/eto.py` (concordance vérifiée dans le notebook) |
| **Mendeley Field Trial (Arnesano, Italie)** | `Data/Soil Moisture, Irrigation Actuator and Weather Dat/` | **Exclue de Git** | Non requise pour `TP1_ML_DL.ipynb` ; nécessaire uniquement pour réexécuter `python manage.py inspect_datasets`, `train_models` ou `test` (voir [`Data/README.md`](Data/README.md)) |

---

## 7. Commandes utiles (exécution, export et plateforme Django)

### Exécuter ou exporter le notebook sans l'ouvrir
```powershell
# Réexécuter toutes les cellules sur place (en enregistrant sorties et graphiques)
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=360 notebooks/TP1_ML_DL.ipynb

# Exporter le notebook exécuté en HTML pour lecture / remise
python -m nbconvert --to html notebooks/TP1_ML_DL.ipynb
```

### Plateforme web Django (optionnelle — nécessite `Django`, `xgboost` et le dossier Mendeley)
```powershell
python manage.py migrate
python manage.py inspect_datasets
python manage.py train_models      # reconstruit les données Arnesano et réentraîne les 4 modèles
python manage.py evaluate_models   # réévalue les artefacts .joblib sauvegardés
python manage.py runserver
python manage.py test
```
Pages web : `http://127.0.0.1:8000/` (Tableau de bord), `/irrigation/`, `/datasets/`, `/evaluation/`.

---

## 8. Résultats de référence (`notebooks/TP1_ML_DL.ipynb` — Test `2024–2025`, `n = 730` jours)

| Modèle | Accuracy | Precision | Recall | Specificity | Balanced Acc | F1-score | ROC-AUC | PR-AUC | Transitions (`70 j`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Persistance** | 0.9041 | 0.9103 | 0.9103 | 0.8971 | 0.9037 | **0.9103** | — | — | 0.00% |
| **Régression logistique (`C=0.1`)** | 0.9151 | 0.9293 | 0.9103 | 0.9206 | 0.9154 | **0.9197** | 0.9726 | 0.9748 | 27.14% |
| **Random Forest** | 0.9123 | 0.9158 | 0.9205 | 0.9029 | 0.9117 | **0.9182** | 0.9728 | 0.9773 | 20.00% |
| **HistGradientBoosting** | 0.9151 | 0.9249 | 0.9154 | 0.9147 | 0.9150 | **0.9201** | 0.9733 | 0.9755 | 20.00% |
| **MLPClassifier (DL)** | 0.9192 | 0.9254 | 0.9231 | 0.9147 | 0.9189 | **0.9243** | 0.9731 | 0.9756 | 27.14% |

---

## 9. Principales limites scientifiques

- **Déficit hydrique climatique ≠ humidité réelle du sol :** la cible du notebook est dérivée de $ET_0 - P$ (climat uniquement), et **non** d'une mesure directe par sonde d'humidité du sol au Maroc. Les données de Marrakech et d'Arnesano ne sont jamais mélangées.
- **Amélioration du MLP non statistiquement significative :** bien que `MLPClassifier` obtienne le meilleur `F1` sur le jeu de test (`0.9243` contre `0.9197` pour la régression logistique, soit `3` jours nets d'écart sur `730`), le test exact de **McNemar** donne **`p = 0.5078`** (`6` jours réussis uniquement par MLP vs `3` uniquement par LogReg). On ne peut donc pas conclure à une supériorité certaine du Deep Learning sur ce jeu de données.
- **Difficulté sur les transitions météorologiques :** les performances baissent fortement lors des `70` jours de changement de régime (`27.14%` au mieux, ex æquo `LogReg` et `MLP`, contre `98.33%–99.09%` sur les `660` jours stables) ; `51` jours (`7.0%`) sont manqués simultanément par les 4 modèles en l'absence de prévisions météo futures à J+1.
- **Dépendance aux données et à la période étudiée :** les scores reflètent uniquement Marrakech sur `2018–2025` (un seul découpage temporel final `2024–2025`). Aucune validation agronomique terrain n'a été menée pour un déploiement d'irrigation réel.
- **Notes méthodologiques mineures :** la frontière `Train/Test` est strictement purgée d'un jour (`2023-12-31`), tandis que la validation croisée interne `TimeSeriesSplit(n_splits=5)` (`gap=0`) partage une journée frontière (effet mesuré négligeable avec `gap=1` : écart `≤ 0.0006` sur `F1`). La colinéarité entre variables météo limite aussi l'interprétation isolée de l'importance par permutation.
