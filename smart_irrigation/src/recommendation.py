"""
Prototype de recommandation d'irrigation
Génère des recommandations humainement lisibles + estimation d'économie d'eau
Contexte: Maroc — Haouz, Souss-Massa, Gharb
"""

import numpy as np
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# Profils des zones marocaines
# ─────────────────────────────────────────────────────────────────────────────
ZONE_PROFILES = {
    'Haouz': {
        'cultures_typiques': ['Olivier', 'Blé', 'Maïs', 'Amandier'],
        'climat': 'Semi-aride continental',
        'ETo_annuelle_mm': 1450,
        'pluviometrie_mm': 240,
        'methode_irrigation': 'Goutte-à-goutte / aspersion',
        'saison_seche': 'Juin–Septembre',
    },
    'Souss-Massa': {
        'cultures_typiques': ['Agrumes', 'Tomate', 'Poivron', 'Avocat'],
        'climat': 'Aride méditerranéen',
        'ETo_annuelle_mm': 1600,
        'pluviometrie_mm': 180,
        'methode_irrigation': 'Goutte-à-goutte localisé',
        'saison_seche': 'Avril–Octobre',
    },
    'Gharb': {
        'cultures_typiques': ['Maraîchage', 'Riz', 'Betterave', 'Tournesol'],
        'climat': 'Subhumide',
        'ETo_annuelle_mm': 1200,
        'pluviometrie_mm': 600,
        'methode_irrigation': 'Aspersion / gravitaire',
        'saison_seche': 'Juillet–Août',
    },
}

# Économies d'eau estimées vs. irrigation traditionnelle (%)
WATER_SAVING_ESTIMATES = {
    'Haouz': {
        'traditionnel': 8000,   # m³/ha/an
        'intelligent': 5200,    # m³/ha/an (économie ~35%)
        'saving_pct': 35,
    },
    'Souss-Massa': {
        'traditionnel': 10000,
        'intelligent': 6000,
        'saving_pct': 40,
    },
    'Gharb': {
        'traditionnel': 6000,
        'intelligent': 4200,
        'saving_pct': 30,
    },
}

ACTION_DESCRIPTIONS = {
    0: "✅ Pas d'irrigation nécessaire",
    1: "💧 Irrigation légère recommandée",
    2: "💧💧 Irrigation modérée recommandée",
    3: "💧💧💧 Irrigation intensive recommandée",
}

ACTION_VOLUMES = {0: 0, 1: 10, 2: 25, 3: 45}  # mm


class IrrigationRecommender:
    """
    Système de recommandation d'irrigation pour le contexte marocain.
    Combine modèle ML (classification + régression) et règles agronomiques.
    """

    def __init__(self, clf_model=None, reg_model=None, scaler=None,
                 encoders=None, feature_names=None):
        self.clf = clf_model
        self.reg = reg_model
        self.scaler = scaler
        self.encoders = encoders
        self.feature_names = feature_names
        self.history = []

    def _encode_input(self, input_dict: dict) -> np.ndarray:
        """Prépare le vecteur de features à partir d'un dictionnaire d'entrée."""
        row = {}
        # Valeurs par défaut
        defaults = {
            'Soil_Moisture': 35.0, 'Soil_Temperature': 25.0, 'Soil_pH': 6.5,
            'Soil_EC': 1.0, 'Ambient_Temperature': 28.0, 'Relative_Humidity': 55.0,
            'Wind_Speed': 3.0, 'Solar_Radiation': 500.0, 'Rainfall_24h': 0.0,
            'Rainfall_Forecast_24h': 0.0, 'Root_Zone_Depth': 40.0,
            'Leaf_Area_Index': 3.0, 'Crop_Coefficient': 0.9,
            'Days_Since_Last_Irrigation': 3, 'Historical_Soil_Moisture': 35.0,
            'Evaporation_Demand': 5.0, 'Water_Stress_Index': 20.0,
            'ETc_mm': 5.0, 'Net_Water_Need_mm': 4.0, 'Water_Stress_Norm': 0.2,
            'Kc_mid': 1.0, 'Crop_Type_enc': 0, 'Growth_Stage_enc': 2,
            'Soil_Type_enc': 2, 'zone_enc': 0, 'Day_of_Year': 180,
            'Time_of_Day': 8, 'Field_Slope': 2.0, 'Water_Availability': 80.0,
            'Previous_Irrigation_Amount': 20.0,
        }
        defaults.update(input_dict)

        # ETc calculée
        if 'Evaporation_Demand' in input_dict and 'Kc_mid' in input_dict:
            defaults['ETc_mm'] = input_dict['Evaporation_Demand'] * input_dict.get('Kc_mid', 1.0)
            defaults['Net_Water_Need_mm'] = max(0, defaults['ETc_mm'] - input_dict.get('Rainfall_24h', 0) * 0.75)
        if 'Water_Stress_Index' in input_dict:
            defaults['Water_Stress_Norm'] = input_dict['Water_Stress_Index'] / 100.0

        vec = [defaults.get(f, 0) for f in self.feature_names]
        return np.array(vec).reshape(1, -1)

    def predict(self, input_dict: dict, zone: str = 'Haouz', crop_name: str = 'Olivier') -> dict:
        """
        Génère une recommandation d'irrigation complète.

        Args:
            input_dict: dictionnaire des conditions (humidité sol, météo, etc.)
            zone: zone marocaine (Haouz, Souss-Massa, Gharb)
            crop_name: nom de la culture

        Returns:
            dict avec recommandation, volume, économie d'eau, conseils
        """
        X = self._encode_input(input_dict)

        # 1. Prédiction de l'action (classification)
        if self.clf is not None:
            if self.scaler:
                X_sc = self.scaler.transform(X)
                action_proba = self.clf.predict_proba(X_sc)[0]
            else:
                action_proba = self.clf.predict_proba(X)[0]
            action = int(np.argmax(action_proba))
            confidence = float(action_proba[action])
        else:
            # Règle heuristique si pas de modèle
            moisture = input_dict.get('Soil_Moisture', 35)
            stress = input_dict.get('Water_Stress_Index', 20)
            if moisture > 70 or stress < 10:
                action, confidence = 0, 0.80
            elif moisture > 50 or stress < 30:
                action, confidence = 1, 0.75
            elif moisture > 35 or stress < 60:
                action, confidence = 2, 0.70
            else:
                action, confidence = 3, 0.65

        # 2. Prédiction du volume (régression)
        if self.reg is not None:
            volume_pred = float(self.reg.predict(X)[0])
            volume_pred = max(0, volume_pred)
        else:
            volume_pred = ACTION_VOLUMES[action]

        # 3. Économie d'eau
        zone_data = WATER_SAVING_ESTIMATES.get(zone, WATER_SAVING_ESTIMATES['Haouz'])
        saving_pct = zone_data['saving_pct']
        traditional_vol = zone_data['traditionnel'] / 365  # m³/ha/jour
        smart_vol = volume_pred / 1000 * 10000  # mm → m³/ha

        # 4. Construction de la recommandation
        zone_profile = ZONE_PROFILES.get(zone, ZONE_PROFILES['Haouz'])
        now = datetime.now()

        recommendation = {
            'timestamp': now.isoformat(),
            'zone': zone,
            'culture': crop_name,
            # Décision principale
            'action': action,
            'action_label': ACTION_DESCRIPTIONS[action],
            'confiance_pct': round(confidence * 100, 1),
            # Volume
            'volume_recommande_mm': round(volume_pred, 2),
            'volume_recommande_m3_ha': round(volume_pred * 10, 1),
            # Économie
            'saving_vs_traditionnel_pct': saving_pct,
            'volume_traditionnel_m3_ha_jour': round(traditional_vol, 1),
            'volume_intelligent_m3_ha_jour': round(smart_vol, 2),
            # Contexte
            'climat': zone_profile['climat'],
            'methode_recommandee': zone_profile['methode_irrigation'],
            'conditions_actuelles': {
                'humidite_sol_pct': input_dict.get('Soil_Moisture', 'N/A'),
                'temperature_ambiante_C': input_dict.get('Ambient_Temperature', 'N/A'),
                'humidite_air_pct': input_dict.get('Relative_Humidity', 'N/A'),
                'pluie_24h_mm': input_dict.get('Rainfall_24h', 0),
                'previsions_pluie_mm': input_dict.get('Rainfall_Forecast_24h', 0),
                'evapotranspiration_mm': input_dict.get('Evaporation_Demand', 'N/A'),
                'jours_depuis_irrigation': input_dict.get('Days_Since_Last_Irrigation', 'N/A'),
            },
            # Conseils agronomiques
            'conseils': self._generate_advice(action, input_dict, zone, crop_name),
        }

        self.history.append(recommendation)
        return recommendation

    def _generate_advice(self, action: int, conditions: dict, zone: str, crop: str) -> list:
        """Génère des conseils agronomiques contextuels."""
        advice = []
        moisture = conditions.get('Soil_Moisture', 35)
        rain_forecast = conditions.get('Rainfall_Forecast_24h', 0)
        temp = conditions.get('Ambient_Temperature', 25)

        if action == 0:
            advice.append("Le sol est suffisamment humide. Pas d'irrigation requise.")
            if rain_forecast > 10:
                advice.append(f"Pluie prévue ({rain_forecast:.0f} mm) : reportez toute irrigation.")

        elif action == 1:
            advice.append("Irrigation légère conseillée en début de matinée (6h-8h) ou soirée.")
            if zone == 'Souss-Massa':
                advice.append("Privilégiez le goutte-à-goutte localisé pour minimiser l'évaporation.")

        elif action == 2:
            advice.append("Irrigation modérée nécessaire. Vérifiez la conductivité de l'eau.")
            if zone == 'Haouz':
                advice.append("Zone Haouz : vérifiez la disponibilité de l'eau du barrage.")

        elif action == 3:
            advice.append("⚠️ Stress hydrique élevé détecté. Irrigation urgente recommandée.")
            if moisture < 30:
                advice.append(f"Humidité sol critique ({moisture}%) : intervenez dans les 12h.")

        # Conseils généraux selon température
        if temp > 35:
            advice.append(f"Température élevée ({temp}°C) : évitez l'irrigation de midi, risque d'évaporation.")
        if rain_forecast > 20:
            advice.append(f"Fortes pluies prévues ({rain_forecast:.0f} mm) : reportez l'irrigation.")

        return advice

    def format_report(self, rec: dict) -> str:
        """Formate une recommandation en texte lisible."""
        sep = "═" * 60
        lines = [
            sep,
            f"  🌿 RECOMMANDATION D'IRRIGATION — SYSTÈME INTELLIGENT",
            sep,
            f"  📅 Date      : {rec['timestamp'][:19]}",
            f"  📍 Zone      : {rec['zone']}",
            f"  🌱 Culture   : {rec['culture']}",
            sep,
            f"  DÉCISION : {rec['action_label']}",
            f"  Confiance : {rec['confiance_pct']}%",
            sep,
            f"  💧 Volume recommandé : {rec['volume_recommande_mm']} mm",
            f"                       = {rec['volume_recommande_m3_ha']} m³/ha",
            sep,
            f"  💰 ÉCONOMIE D'EAU (vs. irrigation traditionnelle)",
            f"  Économie estimée : {rec['saving_vs_traditionnel_pct']}%",
            sep,
            f"  CONDITIONS ACTUELLES:",
        ]
        for k, v in rec['conditions_actuelles'].items():
            lines.append(f"    • {k}: {v}")

        lines.append(sep)
        lines.append("  CONSEILS AGRONOMIQUES:")
        for c in rec['conseils']:
            lines.append(f"    → {c}")
        lines.append(sep)
        return "\n".join(lines)

    def water_savings_report(self, zone: str, surface_ha: float = 1.0,
                              saison_jours: int = 180) -> dict:
        """
        Calcule l'estimation complète d'économie d'eau sur une saison.

        Args:
            zone: zone marocaine
            surface_ha: superficie en hectares
            saison_jours: durée de la saison d'irrigation en jours

        Returns:
            rapport d'économie d'eau
        """
        data = WATER_SAVING_ESTIMATES.get(zone, WATER_SAVING_ESTIMATES['Haouz'])

        trad_total  = data['traditionnel'] * surface_ha          # m³/saison
        smart_total = data['intelligent']  * surface_ha          # m³/saison
        saving_m3   = trad_total - smart_total
        saving_pct  = data['saving_pct']
        cost_per_m3 = 0.5  # MAD/m³ (tarif agricole Maroc)
        saving_mad  = saving_m3 * cost_per_m3

        return {
            'zone': zone,
            'surface_ha': surface_ha,
            'saison_jours': saison_jours,
            'irrigation_traditionnelle_m3': round(trad_total),
            'irrigation_intelligente_m3': round(smart_total),
            'economie_m3': round(saving_m3),
            'economie_pct': saving_pct,
            'economie_financiere_MAD': round(saving_mad, 2),
            'equivalent_menages': round(saving_m3 / 150),  # 150L/ménage/jour
        }


def demo_recommender(clf_model=None, reg_model=None, scaler=None,
                     encoders=None, feature_names=None):
    """Démonstration du système de recommandation sur 3 zones marocaines."""

    recommender = IrrigationRecommender(
        clf_model=clf_model, reg_model=reg_model,
        scaler=scaler, encoders=encoders, feature_names=feature_names
    )

    scenarios = [
        {
            'name': 'Olivier — Haouz (été, stress modéré)',
            'zone': 'Haouz',
            'crop': 'Olivier',
            'conditions': {
                'Soil_Moisture': 32.0, 'Ambient_Temperature': 38.0,
                'Relative_Humidity': 30.0, 'Rainfall_24h': 0.0,
                'Rainfall_Forecast_24h': 0.0, 'Evaporation_Demand': 8.0,
                'Water_Stress_Index': 55.0, 'Days_Since_Last_Irrigation': 5,
                'Kc_mid': 0.65,
            }
        },
        {
            'name': 'Agrumes — Souss-Massa (printemps, bon état)',
            'zone': 'Souss-Massa',
            'crop': 'Agrumes (orange)',
            'conditions': {
                'Soil_Moisture': 58.0, 'Ambient_Temperature': 26.0,
                'Relative_Humidity': 60.0, 'Rainfall_24h': 5.0,
                'Rainfall_Forecast_24h': 15.0, 'Evaporation_Demand': 5.5,
                'Water_Stress_Index': 20.0, 'Days_Since_Last_Irrigation': 2,
                'Kc_mid': 0.75,
            }
        },
        {
            'name': 'Maraîchage — Gharb (canicule, urgence)',
            'zone': 'Gharb',
            'crop': 'Tomate cerise',
            'conditions': {
                'Soil_Moisture': 22.0, 'Ambient_Temperature': 42.0,
                'Relative_Humidity': 25.0, 'Rainfall_24h': 0.0,
                'Rainfall_Forecast_24h': 0.0, 'Evaporation_Demand': 10.0,
                'Water_Stress_Index': 85.0, 'Days_Since_Last_Irrigation': 8,
                'Kc_mid': 1.15,
            }
        },
    ]

    print("\n" + "🇲🇦 " * 15)
    print("DÉMONSTRATION — SYSTÈME INTELLIGENT D'IRRIGATION (MAROC)")
    print("🇲🇦 " * 15 + "\n")

    for s in scenarios:
        print(f"\n{'='*60}")
        print(f"Scénario: {s['name']}")
        rec = recommender.predict(s['conditions'], zone=s['zone'], crop_name=s['crop'])
        print(recommender.format_report(rec))

    # Rapport d'économie d'eau
    print("\n" + "💧 " * 20)
    print("RAPPORT D'ÉCONOMIE D'EAU — PROJECTION SUR SAISON")
    print("💧 " * 20 + "\n")

    for zone in ['Haouz', 'Souss-Massa', 'Gharb']:
        rpt = recommender.water_savings_report(zone, surface_ha=100, saison_jours=180)
        print(f"\n📍 Zone {zone} — 100 ha")
        print(f"   Irrigation traditionnelle : {rpt['irrigation_traditionnelle_m3']:,} m³")
        print(f"   Irrigation intelligente   : {rpt['irrigation_intelligente_m3']:,} m³")
        print(f"   Économie                  : {rpt['economie_m3']:,} m³ ({rpt['economie_pct']}%)")
        print(f"   Économie financière       : {rpt['economie_financiere_MAD']:,.0f} MAD/saison")
        print(f"   Équivalent ménages        : {rpt['equivalent_menages']:,} ménages/jour économisés")

    return recommender


if __name__ == '__main__':
    demo_recommender()
