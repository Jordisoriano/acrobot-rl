"""
Baselines sin aprendizaje.

- RandomAgent: elige una acción uniforme entre {0, 1, 2}.
- EnergyPumpAgent: heurística de "bombeo de energía" escrita a mano. Aplica
  en el codo un par de sentido contrario a la velocidad angular del primer
  eslabón: el segundo eslabón se "recoge" y se "lanza" en contrafase y el
  sistema gana amplitud en cada oscilación, como al impulsar un columpio.
  Se eligió entre 7 reglas de una línea probadas con 20 episodios cada una
  (ver la memoria). No aprende nada: es la referencia de lo que consigue
  una regla simple con conocimiento del problema.
"""
import numpy as np


class RandomAgent:
    def __init__(self, n_actions, rng):
        self.n_actions = n_actions
        self.rng = rng

    def greedy_action(self, obs):
        return int(self.rng.integers(self.n_actions))


class EnergyPumpAgent:
    def greedy_action(self, obs):
        w1 = obs[4]
        # acción 0 = par -1, acción 1 = par 0, acción 2 = par +1
        return 0 if w1 > 0 else 2
