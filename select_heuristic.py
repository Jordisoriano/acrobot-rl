"""
Elección del baseline heurístico.

Se prueban 7 reglas de una línea, sin aprendizaje, en 50 episodios cada una.
Se usan semillas de entorno propias (300000-300049), distintas de las de
entrenamiento y de las de la evaluación final, para no elegir la regla
mirando los datos de test.

    python select_heuristic.py
Salida: results/heuristic_selection.csv
"""
import gymnasium as gym
import numpy as np
import pandas as pd

SEED_BASE = 300_000
N_EPISODES = 50

# obs = [cos th1, sin th1, cos th2, sin th2, w1, w2]; acción 0 = par -1, 1 = 0, 2 = +1
RULES = {
    'par +1 si w1 > 0': lambda o: 2 if o[4] > 0 else 0,
    'par -1 si w1 > 0 (contrario a w1)': lambda o: 0 if o[4] > 0 else 2,
    'par +1 si w2 > 0': lambda o: 2 if o[5] > 0 else 0,
    'par -1 si w2 > 0': lambda o: 0 if o[5] > 0 else 2,
    'par +1 si w1 - w2 > 0': lambda o: 2 if o[4] - o[5] > 0 else 0,
    'par +1 si w1 + w2 > 0': lambda o: 2 if o[4] + o[5] > 0 else 0,
    'par +1 siempre': lambda o: 2,
}

env = gym.make('Acrobot-v1')
rows = []
for name, rule in RULES.items():
    returns = []
    for k in range(N_EPISODES):
        obs, _ = env.reset(seed=SEED_BASE + k)
        total = 0.0
        while True:
            obs, r, term, trunc, _ = env.step(rule(obs))
            total += r
            if term or trunc:
                break
        returns.append(total)
    rows.append({'regla': name, 'retorno_medio': np.mean(returns), 'dt': np.std(returns),
                 'tasa_exito': np.mean(np.array(returns) > -500)})
df = pd.DataFrame(rows).sort_values('retorno_medio', ascending=False)
df.to_csv('results/heuristic_selection.csv', index=False, float_format='%.2f')
print(df.to_string(index=False))
