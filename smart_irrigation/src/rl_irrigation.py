"""
Extension Apprentissage par Renforcement (RL) — Pilotage dynamique de l'irrigation
Agent Q-Learning sur un environnement de bilan hydrique journalier (FAO-56 simplifié)
Contexte : Haouz (Olivier), Souss-Massa (Agrumes), Gharb (Maraîchage)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# Profils agro-climatiques par zone marocaine
RL_ZONE_CONFIGS = {
    'Haouz': {
        'crop': 'Olivier',
        'kc': 0.65,
        'eto_mean': 5.5,       # mm/jour moyen sur saison
        'eto_amp': 2.5,        # variation saisonnière
        'rain_prob': 0.08,     # probabilité de pluie journalière
        'rain_mean': 8.0,      # mm si pluie
        'fc': 42.0,            # capacité au champ (%)
        'wp': 18.0,            # point de flétrissement (%)
        'target_min': 26.0,    # seuil confortable bas (%)
        'target_max': 38.0,    # seuil confortable haut (%)
        'trad_schedule_days': 5,
        'trad_dose_mm': 35.0,
    },
    'Souss-Massa': {
        'crop': 'Agrumes',
        'kc': 0.75,
        'eto_mean': 6.0,
        'eto_amp': 2.5,
        'rain_prob': 0.05,
        'rain_mean': 6.0,
        'fc': 35.0,
        'wp': 14.0,
        'target_min': 22.0,
        'target_max': 32.0,
        'trad_schedule_days': 4,
        'trad_dose_mm': 35.0,
    },
    'Gharb': {
        'crop': 'Maraîchage',
        'kc': 1.10,
        'eto_mean': 4.5,
        'eto_amp': 2.0,
        'rain_prob': 0.18,
        'rain_mean': 12.0,
        'fc': 40.0,
        'wp': 16.0,
        'target_min': 25.0,
        'target_max': 36.0,
        'trad_schedule_days': 4,
        'trad_dose_mm': 30.0,
    },
}

# Actions discrètes (doses d'irrigation en mm)
RL_ACTIONS_MM = [0.0, 10.0, 20.0, 35.0]


class IrrigationEnv:
    """
    Environnement de simulation du bilan hydrique du sol sur une saison (180 jours).
    État discret : (niveau_humidite, niveau_ETc, pluie_prevue)
    Actions : 0 = 0 mm, 1 = 10 mm, 2 = 20 mm, 3 = 35 mm
    """

    def __init__(self, zone: str = 'Haouz', season_days: int = 180, seed: int = 42):
        self.zone = zone
        self.cfg = RL_ZONE_CONFIGS[zone]
        self.season_days = season_days
        self.rng = np.random.default_rng(seed)
        self.moisture = None
        self.day = 0
        self.next_rain = 0.0

    def reset(self) -> tuple:
        self.day = 0
        # Humidité initiale dans la zone confortable
        self.moisture = float(self.rng.uniform(self.cfg['target_min'] + 2, self.cfg['target_max'] - 2))
        self.next_rain = self._sample_rain()
        return self._get_state()

    def _sample_rain(self) -> float:
        if self.rng.random() < self.cfg['rain_prob']:
            return float(self.rng.exponential(self.cfg['rain_mean']))
        return 0.0

    def _get_etc(self, day: int) -> float:
        # Courbe saisonnière sinusoïdale de l'ETo × Kc
        eto = self.cfg['eto_mean'] + self.cfg['eto_amp'] * np.sin(np.pi * day / self.season_days)
        eto = max(1.5, eto + self.rng.normal(0, 0.4))
        return float(eto * self.cfg['kc'])

    def _get_state(self) -> tuple:
        # Discrétisation de l'humidité (6 niveaux)
        wp, fc = self.cfg['wp'], self.cfg['fc']
        m_ratio = np.clip((self.moisture - wp) / (fc - wp), 0.0, 0.999)
        m_bin = int(m_ratio * 6)  # 0..5

        # Discrétisation de l'ETc (3 niveaux)
        etc = self._get_etc(self.day)
        if etc < 3.5:
            etc_bin = 0
        elif etc < 6.0:
            etc_bin = 1
        else:
            etc_bin = 2

        # Prévision pluie demain (0 = non, 1 = oui > 3mm)
        rain_bin = 1 if self.next_rain > 3.0 else 0
        return (m_bin, etc_bin, rain_bin)

    def step(self, action_idx: int) -> tuple:
        dose_mm = RL_ACTIONS_MM[action_idx]
        etc = self._get_etc(self.day)
        rain_today = self.next_rain
        self.next_rain = self._sample_rain()

        # Bilan hydrique simplifié : 1 mm d'eau ≈ +0.45% d'humidité sur zone racinaire
        gain_pct = (dose_mm + rain_today * 0.75) * 0.45
        loss_pct = etc * 0.45
        new_moisture = self.moisture + gain_pct - loss_pct

        # Pertes par percolation/ruissellement si au-dessus de la capacité au champ
        overflow = max(0.0, new_moisture - self.cfg['fc'])
        self.moisture = float(np.clip(new_moisture, self.cfg['wp'] - 4.0, self.cfg['fc']))

        # Fonction de récompense :
        # + maintien dans la zone cible
        # - pénalité forte si stress hydrique (< target_min) ou flétrissement (< wp)
        # - pénalité proportionnelle à l'eau consommée + gaspillage par percolation
        reward = 0.0
        if self.moisture < self.cfg['wp']:
            reward -= 25.0
        elif self.moisture < self.cfg['target_min']:
            reward -= 8.0 * (self.cfg['target_min'] - self.moisture) / 5.0
        elif self.moisture <= self.cfg['target_max']:
            reward += 4.0
        else:
            reward -= 1.0  # léger excès

        # Coût de l'eau et pénalité de gaspillage
        reward -= 0.08 * dose_mm
        reward -= 1.5 * overflow

        self.day += 1
        done = self.day >= self.season_days
        next_state = self._get_state() if not done else (0, 0, 0)

        info = {
            'day': self.day,
            'moisture': self.moisture,
            'dose_mm': dose_mm,
            'rain_mm': rain_today,
            'etc_mm': etc,
            'stress': self.moisture < self.cfg['target_min'],
        }
        return next_state, reward, done, info


def train_q_learning(zone: str = 'Haouz', episodes: int = 600,
                     alpha: float = 0.15, gamma: float = 0.95,
                     eps_start: float = 1.0, eps_end: float = 0.05,
                     seed: int = 42) -> tuple:
    """Entraîne un agent Q-Learning tabulaire pour une zone marocaine."""
    env = IrrigationEnv(zone=zone, seed=seed)
    # Q-table : (6 humidité × 3 ETc × 2 pluie) × 4 actions
    q_table = np.zeros((6, 3, 2, len(RL_ACTIONS_MM)))
    rng = np.random.default_rng(seed)
    rewards_history = []

    for ep in range(episodes):
        eps = eps_end + (eps_start - eps_end) * np.exp(-3.0 * ep / episodes)
        state = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            if rng.random() < eps:
                action = int(rng.integers(0, len(RL_ACTIONS_MM)))
            else:
                action = int(np.argmax(q_table[state]))

            next_state, reward, done, _ = env.step(action)
            best_next = 0.0 if done else float(np.max(q_table[next_state]))
            td_target = reward + gamma * best_next
            q_table[state][action] += alpha * (td_target - q_table[state][action])

            state = next_state
            total_reward += reward

        rewards_history.append(total_reward)

    return q_table, rewards_history


def evaluate_rl_vs_traditional(zone: str, q_table: np.ndarray, seed: int = 123) -> dict:
    """Compare la politique RL apprise à une irrigation traditionnelle à calendrier fixe."""
    cfg = RL_ZONE_CONFIGS[zone]

    # 1. Simulation Politique RL
    env_rl = IrrigationEnv(zone=zone, seed=seed)
    state = env_rl.reset()
    rl_water_mm = 0.0
    rl_stress_days = 0
    rl_moistures = []
    rl_doses = []
    done = False
    while not done:
        action = int(np.argmax(q_table[state]))
        state, _, done, info = env_rl.step(action)
        rl_water_mm += info['dose_mm']
        rl_stress_days += int(info['stress'])
        rl_moistures.append(info['moisture'])
        rl_doses.append(info['dose_mm'])

    # 2. Simulation Calendrier Traditionnel (dose fixe tous les N jours)
    env_trad = IrrigationEnv(zone=zone, seed=seed)
    env_trad.reset()
    trad_water_mm = 0.0
    trad_stress_days = 0
    trad_moistures = []
    done = False
    # Trouver l'action la plus proche de trad_dose_mm
    trad_action = int(np.argmin([abs(d - cfg['trad_dose_mm']) for d in RL_ACTIONS_MM]))
    day_idx = 0
    while not done:
        action = trad_action if (day_idx % cfg['trad_schedule_days'] == 0) else 0
        _, _, done, info = env_trad.step(action)
        trad_water_mm += info['dose_mm']
        trad_stress_days += int(info['stress'])
        trad_moistures.append(info['moisture'])
        day_idx += 1

    saving_pct = (1.0 - rl_water_mm / max(trad_water_mm, 1e-6)) * 100.0
    return {
        'zone': zone,
        'crop': cfg['crop'],
        'rl_water_mm': round(rl_water_mm, 1),
        'trad_water_mm': round(trad_water_mm, 1),
        'rl_water_m3_ha': round(rl_water_mm * 10.0, 0),
        'trad_water_m3_ha': round(trad_water_mm * 10.0, 0),
        'water_saving_pct': round(saving_pct, 1),
        'rl_stress_days': rl_stress_days,
        'trad_stress_days': trad_stress_days,
        'rl_moistures': rl_moistures,
        'trad_moistures': trad_moistures,
        'rl_doses': rl_doses,
    }


def run_rl_benchmark(output_dir: str = None) -> pd.DataFrame:
    """Entraîne et évalue l'agent RL sur les 3 zones marocaines."""
    summaries = []
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for idx, zone in enumerate(['Haouz', 'Souss-Massa', 'Gharb']):
        q_table, rewards = train_q_learning(zone=zone, episodes=600)
        res = evaluate_rl_vs_traditional(zone=zone, q_table=q_table)
        summaries.append({
            'Zone': res['zone'],
            'Culture': res['crop'],
            'Traditionnel (m³/ha)': int(res['trad_water_m3_ha']),
            'RL Q-Learning (m³/ha)': int(res['rl_water_m3_ha']),
            'Économie eau (%)': res['water_saving_pct'],
            'Jours stress (Trad)': res['trad_stress_days'],
            'Jours stress (RL)': res['rl_stress_days'],
        })

        # Courbe d'humidité sur la saison
        days = np.arange(1, len(res['rl_moistures']) + 1)
        cfg = RL_ZONE_CONFIGS[zone]
        axes[idx].plot(days, res['trad_moistures'], label='Traditionnel', color='#E74C3C', alpha=0.75)
        axes[idx].plot(days, res['rl_moistures'], label='RL Q-Learning', color='#2ECC71', lw=2)
        axes[idx].axhspan(cfg['target_min'], cfg['target_max'], color='#D5F5E3', alpha=0.4, label='Zone cible')
        axes[idx].set_title(f"{zone} ({res['crop']})\nÉconomie: {res['water_saving_pct']}%", fontweight='bold')
        axes[idx].set_xlabel("Jour de la saison")
        axes[idx].set_ylabel("Humidité du sol (%)")
        axes[idx].legend(fontsize=8)

    plt.suptitle("Extension RL (Q-Learning) vs Irrigation Traditionnelle — Saison 180 jours",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, 'rl_vs_traditional.png')
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f"[INFO] Graphique RL sauvegardé: {out_path}")
    plt.close(fig)

    df_summary = pd.DataFrame(summaries)
    print("\n" + "="*70)
    print("EXTENSION RL (Q-LEARNING) — RÉSULTATS SUR 180 JOURS")
    print("="*70)
    print(df_summary.to_string(index=False))
    return df_summary


if __name__ == '__main__':
    out_dir = r'C:\Users\Nouaman\Documents\M1\ML\projet_ML\smart_irrigation\outputs'
    run_rl_benchmark(output_dir=out_dir)
