"""
Bucle común de entrenamiento y evaluación para todos los métodos.

Todos los métodos se entrenan y evalúan en las mismas condiciones:
mismo entorno, mismo número de episodios de entrenamiento, mismas semillas y
mismos episodios de evaluación (política voraz, epsilon = 0).
"""
import json
import os
import random
import time

import gymnasium as gym
import numpy as np

from .baselines import EnergyPumpAgent, RandomAgent
from .dqn import QLearningDQN
from .epsilon_greedy import EpsilonGreedyGeom
from .qlearning_discrete import QLearningD

EVAL_SEED_OFFSET = 100_000   # las semillas de evaluación no se usan nunca en entrenamiento


def make_agent(method, params, env, seed, rng):
    n_actions = env.action_space.n
    obs_dim = env.observation_space.shape[0]
    if method == 'random':
        return RandomAgent(n_actions, rng)
    if method == 'heuristic':
        return EnergyPumpAgent()
    if method == 'qlearning':
        return QLearningD(n_actions, params, rng)
    if method == 'dqn':
        return QLearningDQN(obs_dim, n_actions, params, rng, seed, double=False)
    if method == 'double_dqn':
        return QLearningDQN(obs_dim, n_actions, params, rng, seed, double=True)
    raise ValueError(f'Método desconocido: {method}')


def evaluate(agent, env, n_episodes, seed_base):
    """Ejecuta la política voraz. Devuelve retornos, longitudes y éxitos."""
    returns, lengths, successes = [], [], []
    for k in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + k)
        total, steps = 0.0, 0
        while True:
            action = agent.greedy_action(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            steps += 1
            if terminated or truncated:
                break
        returns.append(total)
        lengths.append(steps)
        successes.append(bool(terminated))   # terminated = el extremo alcanzó la altura objetivo
    return returns, lengths, successes


def run_single(run_cfg):
    """Ejecuta un método con una semilla. `run_cfg` es un dict (ver configs/)."""
    method = run_cfg['method']
    params = run_cfg.get('params', {})
    seed = int(run_cfg['seed'])
    env_id = run_cfg.get('env_id', 'Acrobot-v1')
    train_episodes = int(run_cfg.get('train_episodes', 0))
    eval_cfg = run_cfg.get('eval', {})
    eps_cfg = run_cfg.get('epsilon', {})

    # --- semillas (Python, NumPy, entorno) ---
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    env = gym.make(env_id)
    eval_env = gym.make(env_id)
    env.action_space.seed(seed)
    agent = make_agent(method, params, env, seed, rng)

    log = {'train_return': [], 'train_length': [], 'train_steps_cum': [], 'epsilon': [],
           'eval_episode': [], 'eval_steps_cum': [], 'eval_return_mean': []}
    t0 = time.perf_counter()
    total_steps = 0

    if train_episodes > 0:
        eps = EpsilonGreedyGeom(train_episodes, eps_cfg.get('max', 1.0), eps_cfg.get('min', 0.01),
                                eps_cfg.get('percentage_target', 0.25), rng)
        every = int(eval_cfg.get('every_episodes', 25))
        n_eval_during = int(eval_cfg.get('episodes_during_training', 10))
        for episode in range(train_episodes):
            obs, _ = env.reset(seed=seed * 10_000 + episode)
            total, steps = 0.0, 0
            while True:
                if eps.random_action():
                    action = int(env.action_space.sample())      # explorar
                else:
                    action = agent.greedy_action(obs)            # explotar
                next_obs, reward, terminated, truncated, _ = env.step(action)
                agent.update(obs, action, reward, next_obs, terminated)
                obs = next_obs
                total += reward
                steps += 1
                if terminated or truncated:
                    break
            total_steps += steps
            log['train_return'].append(total)
            log['train_length'].append(steps)
            log['train_steps_cum'].append(total_steps)
            log['epsilon'].append(eps.epsilon)
            eps.step()
            # evaluación intermedia con la política voraz (no modifica el agente)
            if (episode + 1) % every == 0 or episode == train_episodes - 1:
                r, _, _ = evaluate(agent, eval_env, n_eval_during, EVAL_SEED_OFFSET + 50_000)
                log['eval_episode'].append(episode + 1)
                log['eval_steps_cum'].append(total_steps)
                log['eval_return_mean'].append(float(np.mean(r)))
    train_time = time.perf_counter() - t0

    # --- evaluación final, separada del entrenamiento ---
    n_final = int(eval_cfg.get('final_episodes', 100))
    returns, lengths, successes = evaluate(agent, eval_env, n_final, EVAL_SEED_OFFSET)

    result = {
        'run_name': run_cfg.get('run_name'),
        'method': method, 'label': run_cfg.get('label', method), 'params': params,
        'seed': seed, 'env_id': env_id, 'train_episodes': train_episodes,
        'train_steps_total': total_steps, 'train_time_s': train_time,
        'final_eval': {'returns': returns, 'lengths': lengths, 'successes': successes,
                       'return_mean': float(np.mean(returns)), 'return_std': float(np.std(returns)),
                       'success_rate': float(np.mean(successes))},
        'log': log,
    }

    out_dir = run_cfg.get('out_dir')
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{run_cfg['run_name']}.json"), 'w') as f:
            json.dump(result, f)
        if run_cfg.get('save_model') and hasattr(agent, 'save_model'):
            model_dir = run_cfg.get('model_dir', 'models')
            os.makedirs(model_dir, exist_ok=True)
            agent.save_model(os.path.join(model_dir, f"{run_cfg['run_name']}.pkl"))
    env.close()
    eval_env.close()
    return result
