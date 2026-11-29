
"""
ML Models for Smart Irrigation Recommendation System
Modèles: Random Forest, Gradient Boosting, Régression Logistique/Ridge
"""

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    mean_squared_error, mean_absolute_error, r2_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# XGBoost (optionnel — installé si disponible)
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[WARN] XGBoost non disponible — pip install xgboost")

# Labels lisibles
LABEL_NAMES = {0: 'Pas d\'irrigation', 1: 'Faible', 2: 'Moyen', 3: 'Élevé'}
LABEL_COLORS = {0: '#2ECC71', 1: '#F39C12', 2: '#3498DB', 3: '#E74C3C'}


# ─────────────────────────────────────────────────────────────────────────────
# MODÈLES DE CLASSIFICATION (Quand irriguer ? Quelle intensité ?)
# ─────────────────────────────────────────────────────────────────────────────

def train_random_forest_classifier(X_train, y_train, **kwargs):
    """Random Forest Classifier — recommandation d'irrigation."""
    params = {
        'n_estimators': 200,
        'max_depth': 15,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'class_weight': 'balanced',
        'random_state': 42,
        'n_jobs': -1,
    }
    params.update(kwargs)
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    print(f"[RF Classifier] Entraîné — {params['n_estimators']} arbres")
    return model


def train_gradient_boosting_classifier(X_train, y_train, **kwargs):
    """Gradient Boosting Classifier."""
    params = {
        'n_estimators': 150,
        'learning_rate': 0.1,
        'max_depth': 5,
        'subsample': 0.8,
        'random_state': 42,
    }
    params.update(kwargs)
    model = GradientBoostingClassifier(**params)
    model.fit(X_train, y_train)
    print(f"[GB Classifier] Entraîné — lr={params['learning_rate']}")
    return model


def train_logistic_regression(X_train_scaled, y_train, **kwargs):
    """Régression Logistique — baseline classifier."""
    params = {
        'max_iter': 1000,
        'class_weight': 'balanced',
        'random_state': 42,
        'C': 1.0,
    }
    params.update(kwargs)
    model = LogisticRegression(**params)
    model.fit(X_train_scaled, y_train)
    print(f"[LogReg] Entraîné — C={params['C']}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# MODÈLES DE RÉGRESSION (Combien irriguer ? → volume en mm)
# ─────────────────────────────────────────────────────────────────────────────

def train_random_forest_regressor(X_train, y_train, **kwargs):
    """Random Forest Regressor — volume d'irrigation en mm."""
    params = {
        'n_estimators': 200,
        'max_depth': 12,
        'min_samples_split': 5,
        'random_state': 42,
        'n_jobs': -1,
    }
    params.update(kwargs)
    model = RandomForestRegressor(**params)
    model.fit(X_train, y_train)
    print(f"[RF Regressor] Entraîné pour prédire le volume")
    return model


def train_gradient_boosting_regressor(X_train, y_train, **kwargs):
    """Gradient Boosting Regressor."""
    params = {
        'n_estimators': 150,
        'learning_rate': 0.08,
        'max_depth': 5,
        'subsample': 0.8,
        'random_state': 42,
    }
    params.update(kwargs)
    model = GradientBoostingRegressor(**params)
    model.fit(X_train, y_train)
    print(f"[GB Regressor] Entraîné pour prédire le volume")
    return model


def train_ridge_regression(X_train_scaled, y_train, **kwargs):
    """Ridge Regression — baseline régression."""
    params = {'alpha': 1.0, 'random_state': 42}
    params.update(kwargs)
    model = Ridge(**params)
    model.fit(X_train_scaled, y_train)
    print(f"[Ridge] Entraîné — alpha={params['alpha']}")
    return model


def train_xgboost_classifier(X_train, y_train, **kwargs):
    """XGBoost Classifier — souvent le meilleur sur données tabulaires."""
    if not HAS_XGB:
        raise ImportError("pip install xgboost")
    params = {
        'n_estimators': 300,
        'learning_rate': 0.05,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'eval_metric': 'mlogloss',
        'random_state': 42,
        'n_jobs': -1,
    }
    params.update(kwargs)
    model = XGBClassifier(**params)
    model.fit(X_train, y_train.astype(int))
    print(f"[XGB Classifier] Entraîné — {params['n_estimators']} estimateurs")
    return model


def train_xgboost_regressor(X_train, y_train, **kwargs):
    """XGBoost Regressor."""
    if not HAS_XGB:
        raise ImportError("pip install xgboost")
    params = {
        'n_estimators': 300,
        'learning_rate': 0.05,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'n_jobs': -1,
    }
    params.update(kwargs)
    model = XGBRegressor(**params)
    model.fit(X_train, y_train)
    print(f"[XGB Regressor] Entraîné pour prédire le volume")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# ÉVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_classifier(model, X_test, y_test, model_name: str, output_dir: str = None):
    """Évalue un modèle de classification et génère les métriques."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n{'─'*50}")
    print(f"ÉVALUATION: {model_name}")
    print(f"{'─'*50}")
    print(f"Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print("\nRapport de classification:")
    target_names = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES.keys())]
    print(classification_report(y_test, y_pred, target_names=target_names))

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names, ax=ax)
    ax.set_title(f'Matrice de Confusion — {model_name}', fontsize=14, fontweight='bold')
    ax.set_ylabel('Réel', fontsize=12)
    ax.set_xlabel('Prédit', fontsize=12)
    plt.tight_layout()

    if output_dir:
        fname = os.path.join(output_dir, f'confusion_{model_name.replace(" ", "_")}.png')
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        print(f"[INFO] Matrice sauvegardée: {fname}")
    plt.show()

    return {'model': model_name, 'accuracy': acc, 'y_pred': y_pred}


def evaluate_regressor(model, X_test, y_test, model_name: str, output_dir: str = None):
    """Évalue un modèle de régression."""
    y_pred = model.predict(X_test)
    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    print(f"\n{'─'*50}")
    print(f"ÉVALUATION RÉGRESSION: {model_name}")
    print(f"{'─'*50}")
    print(f"RMSE : {rmse:.4f} mm")
    print(f"MAE  : {mae:.4f} mm")
    print(f"R²   : {r2:.4f}")

    # Scatter réel vs prédit
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, y_pred, alpha=0.3, color='#3498DB', edgecolors='none', s=20)
    lim = max(y_test.max(), y_pred.max())
    ax.plot([0, lim], [0, lim], 'r--', lw=2, label='Parfait')
    ax.set_xlabel('Volume réel (mm)', fontsize=12)
    ax.set_ylabel('Volume prédit (mm)', fontsize=12)
    ax.set_title(f'{model_name} — Réel vs Prédit', fontsize=14, fontweight='bold')
    ax.legend()
    plt.tight_layout()

    if output_dir:
        fname = os.path.join(output_dir, f'scatter_{model_name.replace(" ", "_")}.png')
        plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.show()

    return {'model': model_name, 'rmse': rmse, 'mae': mae, 'r2': r2, 'y_pred': y_pred}


def plot_feature_importance(model, feature_names: list, model_name: str, top_n: int = 20, output_dir: str = None):
    """Visualise l'importance des features."""
    if not hasattr(model, 'feature_importances_'):
        print(f"[WARN] {model_name} n'a pas de feature_importances_")
        return

    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances.nlargest(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(importances)))
    importances.plot(kind='barh', ax=ax, color=colors)
    ax.set_title(f'Importance des Features — {model_name}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Importance (Gini)', fontsize=12)
    plt.tight_layout()

    if output_dir:
        fname = os.path.join(output_dir, f'features_{model_name.replace(" ", "_")}.png')
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        print(f"[INFO] Importance features sauvegardée: {fname}")
    plt.show()


def compare_models(results: list, metric: str = 'accuracy', output_dir: str = None):
    """Compare plusieurs modèles sur une métrique."""
    df = pd.DataFrame(results)
    df = df.sort_values(metric, ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ['#E74C3C' if i == 0 else '#3498DB' for i in range(len(df))]
    bars = ax.bar(df['model'], df[metric], color=colors, edgecolor='white', linewidth=1.5)

    for bar, val in zip(bars, df[metric]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

    ax.set_title(f'Comparaison des modèles — {metric}', fontsize=14, fontweight='bold')
    ax.set_ylabel(metric, fontsize=12)
    ax.set_ylim(0, min(1.0, df[metric].max() * 1.15))
    ax.set_xlabel('Modèle', fontsize=12)
    plt.tight_layout()

    if output_dir:
        fname = os.path.join(output_dir, f'comparison_{metric}.png')
        plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.show()

    return df


def save_model(model, path: str, name: str):
    """Sauvegarde un modèle."""
    full_path = os.path.join(path, f'{name}.pkl')
    joblib.dump(model, full_path)
    print(f"[INFO] Modèle sauvegardé: {full_path}")
    return full_path


def load_model(path: str):
    """Charge un modèle."""
    return joblib.load(path)
