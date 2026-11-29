"""
Preprocessing module for Smart Irrigation Recommendation System
Contexte: Olivier (Haouz), Agrumes (Souss-Massa), Maraîchage (Gharb)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# Mapping cultures marocaines → profils
# ─────────────────────────────────────────────────────────────────────────────
MOROCCO_CROP_MAPPING = {
    # Haouz
    'Wheat':     {'zone': 'Haouz',       'local_name': 'Blé',       'kc_mid': 1.15, 'kc_end': 0.25},
    'Maize':     {'zone': 'Haouz',       'local_name': 'Maïs',      'kc_mid': 1.20, 'kc_end': 0.35},
    # Souss-Massa
    'Tomato':    {'zone': 'Souss-Massa', 'local_name': 'Tomate',    'kc_mid': 1.15, 'kc_end': 0.70},
    'Groundnut': {'zone': 'Souss-Massa', 'local_name': 'Arachide',  'kc_mid': 1.15, 'kc_end': 0.55},
    # Gharb
    'Rice':      {'zone': 'Gharb',       'local_name': 'Riz',       'kc_mid': 1.20, 'kc_end': 0.70},
    'Sugarcane': {'zone': 'Gharb',       'local_name': 'Canne',     'kc_mid': 1.25, 'kc_end': 0.75},
    'Soybean':   {'zone': 'Gharb',       'local_name': 'Soja',      'kc_mid': 1.15, 'kc_end': 0.50},
    'Cotton':    {'zone': 'Gharb',       'local_name': 'Coton',     'kc_mid': 1.20, 'kc_end': 0.35},
}

# Seuils d'humidité du sol par type de sol (% de la capacité au champ)
SOIL_MOISTURE_THRESHOLDS = {
    'Clay':  {'field_capacity': 0.42, 'wilting_point': 0.21, 'depletion_fraction': 0.50},
    'Sandy': {'field_capacity': 0.12, 'wilting_point': 0.04, 'depletion_fraction': 0.70},
    'Loamy': {'field_capacity': 0.31, 'wilting_point': 0.11, 'depletion_fraction': 0.55},
    'Silty': {'field_capacity': 0.36, 'wilting_point': 0.13, 'depletion_fraction': 0.50},
}

# Mapping des actions d'irrigation
IRRIGATION_LABEL_MAP = {
    'No_Irrigation': 0,
    'Low':           1,
    'Medium':        2,
    'High':          3,
}

# Volume approximatif en mm selon l'action
IRRIGATION_VOLUME_MAP = {
    'No_Irrigation': 0.0,
    'Low':          10.0,
    'Medium':       25.0,
    'High':         45.0,
}


def load_irrigation_scheduling_dataset(path: str) -> pd.DataFrame:
    """Charge et nettoie le dataset Irrigation_Scheduling_Dataset."""
    df = pd.read_csv(path)
    print(f"[INFO] Dataset chargé: {df.shape[0]} lignes × {df.shape[1]} colonnes")
    return df


def enrich_with_morocco_context(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les colonnes contextuelles marocaines."""
    df = df.copy()

    # Ajout zone et nom local de la culture
    df['zone'] = df['Crop_Type'].map(lambda c: MOROCCO_CROP_MAPPING.get(c, {}).get('zone', 'Unknown'))
    df['local_name'] = df['Crop_Type'].map(lambda c: MOROCCO_CROP_MAPPING.get(c, {}).get('local_name', c))
    df['Kc_mid'] = df['Crop_Type'].map(lambda c: MOROCCO_CROP_MAPPING.get(c, {}).get('kc_mid', 1.0))

    # ETc estimée = ETo × Kc (ETo proxy via Evaporation_Demand × correction)
    df['ETc_mm'] = df['Evaporation_Demand'] * df['Kc_mid']

    # Besoin net en eau (mm) = ETc - pluie effective
    effective_rain = df['Rainfall_24h'] * 0.75  # Coefficient d'efficacité
    df['Net_Water_Need_mm'] = np.maximum(0, df['ETc_mm'] - effective_rain)

    # Stress hydrique normalisé [0-1]
    df['Water_Stress_Norm'] = df['Water_Stress_Index'] / 100.0

    # Saison marocaine (approximation)
    df['Season'] = pd.cut(
        df['Day_of_Year'],
        bins=[0, 90, 180, 270, 366],
        labels=['Hiver', 'Printemps', 'Été', 'Automne']
    )

    # Volume recommandé basé sur l'action
    df['Recommended_Volume_mm'] = df['Irrigation_Action'].map(IRRIGATION_VOLUME_MAP)

    # Encode la cible
    df['Irrigation_Label'] = df['Irrigation_Action'].map(IRRIGATION_LABEL_MAP)

    print(f"[INFO] Enrichissement marocain appliqué. Zones: {df['zone'].value_counts().to_dict()}")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Imputation des valeurs manquantes."""
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    # Imputation numérique par médiane
    num_imputer = SimpleImputer(strategy='median')
    df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])

    # Imputation catégorielle par mode
    for col in categorical_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    print(f"[INFO] Valeurs manquantes traitées. Restantes: {df.isnull().sum().sum()}")
    return df


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Encode les variables catégorielles."""
    df = df.copy()
    encoders = {}

    cat_cols = ['Crop_Type', 'Growth_Stage', 'Soil_Type', 'zone', 'Season']
    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[f'{col}_enc'] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    print(f"[INFO] Variables encodées: {cat_cols}")
    return df, encoders


def add_discriminant_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute des features fortement discriminantes basées sur des règles agronomiques.
    Ces features créent des scores composites qui capturent mieux la décision d'irrigation.
    """
    df = df.copy()

    # Score de déficit hydrique composite [0-1] — clé principale
    # Combine humidité sol (inversé), stress, et ETc normalisée
    moisture_deficit = np.clip(1 - df['Soil_Moisture'] / df['Soil_Moisture'].max(), 0, 1)
    stress_norm = df['Water_Stress_Index'] / 100.0
    etc_norm = np.clip(df['Evaporation_Demand'] / df['Evaporation_Demand'].max(), 0, 1)
    rain_relief = np.clip(df['Rainfall_24h'] / 20.0, 0, 1)  # pluie atténue le besoin
    rain_forecast_relief = np.clip(df['Rainfall_Forecast_24h'] / 20.0, 0, 1)

    df['Hydric_Deficit_Score'] = (
        0.35 * moisture_deficit +
        0.30 * stress_norm +
        0.20 * etc_norm -
        0.10 * rain_relief -
        0.05 * rain_forecast_relief
    ).clip(0, 1)

    # Ratio humidité/capacité de terrain (proxy)
    df['Moisture_Depletion_Ratio'] = np.clip(
        (60 - df['Soil_Moisture']) / 60, 0, 1
    )

    # Delta ETc − pluie (besoin net normalisé)
    df['Net_Water_Deficit_Norm'] = np.clip(
        df['Net_Water_Need_mm'] / (df['Net_Water_Need_mm'].max() + 1e-6), 0, 1
    )

    # Urgence temporelle : stress × jours depuis irrigation
    df['Urgency_Score'] = np.clip(
        (df['Water_Stress_Index'] / 100) * np.log1p(df['Days_Since_Last_Irrigation']) / np.log1p(14),
        0, 1
    )

    # Pression atmosphérique vapeur déficit (approximation)
    df['VPD_proxy'] = df['Ambient_Temperature'] * (1 - df['Relative_Humidity'] / 100)

    # Score pluie combiné (actuelle + prévue)
    df['Rain_Score'] = np.clip((df['Rainfall_24h'] + df['Rainfall_Forecast_24h'] * 0.5) / 30, 0, 1)

    # Interaction stress × température
    df['Stress_Temp_Interaction'] = df['Water_Stress_Index'] * df['Ambient_Temperature'] / (100 * 45)

    # Soil moisture × crop coefficient (efficience eau disponible)
    df['Moisture_x_Kc'] = df['Soil_Moisture'] * df['Kc_mid'] / 100

    print(f"[INFO] Features discriminantes ajoutées: Hydric_Deficit_Score, Urgency_Score, VPD_proxy, Rain_Score, etc.")
    return df


def select_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Sélectionne les features pertinentes pour les modèles."""
    feature_cols = [
        # Sol
        'Soil_Moisture', 'Soil_Temperature', 'Soil_pH', 'Soil_EC',
        # Météo
        'Ambient_Temperature', 'Relative_Humidity', 'Wind_Speed',
        'Solar_Radiation', 'Rainfall_24h', 'Rainfall_Forecast_24h',
        # Culture
        'Root_Zone_Depth', 'Leaf_Area_Index', 'Crop_Coefficient',
        'Days_Since_Last_Irrigation', 'Historical_Soil_Moisture',
        # ETp / stress
        'Evaporation_Demand', 'Water_Stress_Index',
        # Engineered (base)
        'ETc_mm', 'Net_Water_Need_mm', 'Water_Stress_Norm', 'Kc_mid',
        # Engineered (discriminant) ← nouvelles
        'Hydric_Deficit_Score', 'Moisture_Depletion_Ratio',
        'Net_Water_Deficit_Norm', 'Urgency_Score',
        'VPD_proxy', 'Rain_Score', 'Stress_Temp_Interaction', 'Moisture_x_Kc',
        # Encodées
        'Crop_Type_enc', 'Growth_Stage_enc', 'Soil_Type_enc', 'zone_enc',
        'Day_of_Year', 'Time_of_Day', 'Field_Slope',
        'Water_Availability', 'Previous_Irrigation_Amount',
    ]

    # Garder seulement les colonnes existantes
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols]
    y_class = df['Irrigation_Label']          # classification (0-3)
    y_reg   = df['Recommended_Volume_mm']     # régression (mm)

    print(f"[INFO] Features: {len(feature_cols)} | Cible classification: {y_class.value_counts().to_dict()}")
    return X, y_class, y_reg


def scale_features(X_train, X_test) -> tuple:
    """Normalise les features."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def full_pipeline(path: str, test_size: float = 0.2, random_state: int = 42):
    """Pipeline complet de prétraitement."""
    print("=" * 60)
    print("PIPELINE DE PRÉTRAITEMENT — SYSTÈME D'IRRIGATION INTELLIGENT")
    print("=" * 60)

    df = load_irrigation_scheduling_dataset(path)
    df = enrich_with_morocco_context(df)
    df = handle_missing_values(df)
    df, encoders = encode_categoricals(df)
    df = add_discriminant_features(df)   # ← features discriminantes
    X, y_class, y_reg = select_features(df)

    X_train, X_test, y_train_c, y_test_c, y_train_r, y_test_r = train_test_split(
        X, y_class, y_reg, test_size=test_size, random_state=random_state, stratify=y_class
    )

    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    print(f"[INFO] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    print("=" * 60)

    return {
        'X_train': X_train, 'X_test': X_test,
        'X_train_scaled': X_train_sc, 'X_test_scaled': X_test_sc,
        'y_train_class': y_train_c, 'y_test_class': y_test_c,
        'y_train_reg': y_train_r, 'y_test_reg': y_test_r,
        'scaler': scaler, 'encoders': encoders,
        'df': df, 'feature_names': list(X.columns),
        'label_map': IRRIGATION_LABEL_MAP
    }


if __name__ == '__main__':
    path = r'C:\Users\Nouaman\Documents\M1\ML\projet_ML\data\Irrigation_Scheduling_Dataset.csv'
    data = full_pipeline(path)
    print("\n[OK] Pipeline terminé avec succès.")
    print(f"Features utilisées ({len(data['feature_names'])}):")
    for f in data['feature_names']:
        print(f"  - {f}")
