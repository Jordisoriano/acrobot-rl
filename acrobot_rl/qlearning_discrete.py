"""
Q-learning tabular con discretización del estado continuo de Acrobot-v1.

Adaptado de la Práctica 7 (parte A, LunarLander): tabla Q en un defaultdict
y discretización con np.digitize. Aquí la observación de 6 componentes
[cos th1, sin th1, cos th2, sin th2, w1, w2] se convierte primero en
4 variables (th1, th2, w1, w2) y cada una se divide en `n_bins` intervalos
uniformes.
"""
from collections import defaultdict
import pickle

import numpy as np

# Rangos usados para discretizar (los ángulos cubren [-pi, pi]; las
# velocidades se recortan a un rango que contiene casi todas las visitadas).
W1_MAX = 4 * np.pi    # límite del entorno para w1
W2_MAX = 9 * np.pi    # límite del entorno para w2
VEL_FRACTION = 0.5    # solo se discretiza el 50 % central del rango de velocidad


class QLearningD:
    def __init__(self, n_actions, params, rng):
        self.n_actions = n_actions
        self.alpha = params.get('alpha', 0.1)
        self.gamma = params.get('gamma', 0.99)
        self.n_bins = params.get('n_bins', 8)
        self.rng = rng
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions))
        # Bordes interiores de los intervalos (n_bins - 1 bordes -> n_bins celdas)
        self.ang_edges = np.linspace(-np.pi, np.pi, self.n_bins + 1)[1:-1]
        self.w1_edges = np.linspace(-W1_MAX * VEL_FRACTION, W1_MAX * VEL_FRACTION, self.n_bins + 1)[1:-1]
        self.w2_edges = np.linspace(-W2_MAX * VEL_FRACTION, W2_MAX * VEL_FRACTION, self.n_bins + 1)[1:-1]

    # ------------------------------------------------------------------
    def discretize_state(self, obs):
        c1, s1, c2, s2, w1, w2 = obs
        th1 = np.arctan2(s1, c1)
        th2 = np.arctan2(s2, c2)
        return (int(np.digitize(th1, self.ang_edges)),
                int(np.digitize(th2, self.ang_edges)),
                int(np.digitize(w1, self.w1_edges)),
                int(np.digitize(w2, self.w2_edges)))

    def greedy_action(self, obs):
        q = self.q_table[self.discretize_state(obs)]
        # desempate aleatorio entre acciones con el mismo valor (p. ej. ceros)
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def update(self, obs, action, reward, next_obs, terminated):
        """Regla de Q-learning (ecuación de Bellman muestreada).
        Si el episodio ha terminado de verdad (no truncado), Q(s',.) = 0."""
        s = self.discretize_state(obs)
        s_next = self.discretize_state(next_obs)
        target = reward if terminated else reward + self.gamma * np.max(self.q_table[s_next])
        self.q_table[s][action] += self.alpha * (target - self.q_table[s][action])

    # ------------------------------------------------------------------
    def save_model(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump({'n_bins': self.n_bins, 'q_table': dict(self.q_table)}, f)

    def read_model(self, filename):
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions), data['q_table'])
