"""
Comprueba que el código es determinista: la misma configuración y la misma
semilla deben dar exactamente el mismo resultado.

    python check_determinism.py
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from acrobot_rl.experiment import run_single

EVAL = dict(every_episodes=10, episodes_during_training=3, final_episodes=10)
for method, params, episodes in [('qlearning', {'alpha': 0.1, 'n_bins': 6}, 100),
                                 ('dqn', {'gamma': 0.99, 'target_update_freq': 250}, 25),
                                 ('double_dqn', {'gamma': 0.99, 'target_update_freq': 250}, 25)]:
    runs = [run_single(dict(method=method, params=params, seed=7, train_episodes=episodes, eval=EVAL))
            for _ in range(2)]
    same = (runs[0]['log']['train_return'] == runs[1]['log']['train_return']
            and runs[0]['final_eval']['returns'] == runs[1]['final_eval']['returns'])
    print(f"{method:12s} retorno final {runs[0]['final_eval']['return_mean']:8.2f} / "
          f"{runs[1]['final_eval']['return_mean']:8.2f}  ->  {'IDÉNTICO' if same else 'DISTINTO'}")
