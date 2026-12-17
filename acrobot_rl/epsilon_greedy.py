"""
Exploración epsilon-greedy con decaimiento geométrico (como en la Práctica 6).

epsilon_{t+1} = max(epsilon_min, epsilon_t * delta)

delta se calcula para que epsilon pase de epsilon_max a epsilon_min en una
fracción `percentage_target` del total de episodios (regla 25/75).
"""
import numpy as np


class EpsilonGreedyGeom:
    def __init__(self, total_episodes, epsilon_max=1.0, epsilon_min=0.01,
                 percentage_target=0.25, rng=None):
        self.epsilon_max = epsilon_max
        self.epsilon_min = epsilon_min
        self.epsilon = epsilon_max
        n_target = max(1, int(total_episodes * percentage_target))
        self.delta = (epsilon_min / epsilon_max) ** (1.0 / n_target)
        self.rng = rng if rng is not None else np.random.default_rng()

    def random_action(self):
        """True con probabilidad epsilon (explorar)."""
        return self.rng.random() < self.epsilon

    def step(self):
        """Se llama al final de cada episodio."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.delta)
