"""
Comprueba la sobreestimación de los Q-valores de DQN y Double DQN.

Para cada modelo guardado en models/main/ se juegan 20 episodios con la
política voraz y, en cada estado visitado, se compara lo que la red predice,
max_a Q(s_t, a), con el retorno descontado que de verdad se obtuvo desde ese
estado, G_t = sum_k gamma^k r_{t+k}. Si la red sobreestima, la diferencia
media (predicción - real) es positiva.

    python overestimation.py
Salida: results/overestimation.csv y figures/overestimation.png
"""
import glob
import os
import pickle
import re

import gymnasium as gym
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GAMMA = 0.99
N_EPISODES = 20
SEED_BASE = 200_000   # semillas distintas de las de entrenamiento y evaluación


def bias_of(model_path):
    with open(model_path, 'rb') as f:
        net = pickle.load(f)
    env = gym.make('Acrobot-v1')
    pred, real = [], []
    for k in range(N_EPISODES):
        obs, _ = env.reset(seed=SEED_BASE + k)
        qmax, rewards = [], []
        while True:
            q = net.predict(obs.reshape(1, -1))[0]
            qmax.append(q.max())
            obs, r, term, trunc, _ = env.step(int(np.argmax(q)))
            rewards.append(r)
            if term or trunc:
                break
        # retorno descontado desde cada paso (hacia atrás)
        g, G = 0.0, []
        for r in reversed(rewards):
            g = r + GAMMA * g
            G.append(g)
        G.reverse()
        if trunc and not term:
            continue   # en un episodio truncado G_t no es el retorno completo
        pred += qmax
        real += G
    env.close()
    pred, real = np.array(pred), np.array(real)
    return {'sesgo_medio': float(np.mean(pred - real)), 'q_pred_medio': float(np.mean(pred)),
            'g_real_medio': float(np.mean(real)), 'estados': len(pred)}


rows = []
for path in sorted(glob.glob('models/main/*dqn__seed*.pkl')):
    m = re.match(r'(.+)__seed(\d+)\.pkl', os.path.basename(path))
    res = bias_of(path)
    res.update(metodo=m.group(1), semilla=int(m.group(2)))
    rows.append(res)
    print(res)
df = pd.DataFrame(rows)
df.to_csv('results/overestimation.csv', index=False, float_format='%.3f')
summary = df.groupby('metodo')[['sesgo_medio', 'q_pred_medio', 'g_real_medio']].agg(['mean', 'std', 'count'])
print(summary)

# solo semillas con modelo de los dos métodos, para comparar en igualdad
common = sorted(set(df[df.metodo == 'dqn'].semilla) & set(df[df.metodo == 'double_dqn'].semilla))
fig, ax = plt.subplots(figsize=(5, 3.2))
for i, (met, color, name) in enumerate([('dqn', '#d62728', 'DQN'), ('double_dqn', '#2ca02c', 'Double DQN')]):
    v = df[(df.metodo == met) & df.semilla.isin(common)].sort_values('semilla').sesgo_medio.values
    ax.bar(i, v.mean(), yerr=v.std(), color=color, alpha=0.6, capsize=4, label=name)
    ax.scatter(np.full(len(v), i), v, color='k', s=10, zorder=3)
ax.axhline(0, color='k', lw=0.8)
ax.set_xticks([0, 1], ['DQN', 'Double DQN'])
ax.set_ylabel(r'$\max_a Q(s_t,a) - G_t$ (media)')
ax.set_title(f'Sesgo de los Q-valores (semillas {common[0]}–{common[-1]}, {N_EPISODES} ep. cada una)', fontsize=9)
fig.tight_layout()
fig.savefig('figures/overestimation.png', dpi=160)
