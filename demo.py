"""
Muestra un agente entrenado en acción (ventana) o lo guarda como GIF.

    python demo.py --model models/main/double_dqn__seed0.pkl --method double_dqn
    python demo.py --model models/main/qlearning__seed0.pkl --method qlearning --gif figures/qlearning.gif
    python demo.py --method heuristic
"""
import argparse

import gymnasium as gym
import numpy as np
import yaml

from acrobot_rl.experiment import make_agent


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', required=True, choices=['random', 'heuristic', 'qlearning', 'dqn', 'double_dqn'])
    p.add_argument('--model', default=None)
    p.add_argument('--config', default='configs/main.yaml')
    p.add_argument('--episodes', type=int, default=3)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--gif', default=None, help='ruta del GIF; si no se da, abre una ventana')
    args = p.parse_args()

    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    params = cfg['methods'].get(args.method, {}).get('params', {})
    env = gym.make('Acrobot-v1', render_mode='rgb_array' if args.gif else 'human')
    agent = make_agent(args.method, params, env, args.seed, np.random.default_rng(args.seed))
    if args.model:
        agent.read_model(args.model)

    frames = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        total = 0
        while True:
            obs, r, term, trunc, _ = env.step(agent.greedy_action(obs))
            total += r
            if args.gif:
                frames.append(env.render())
            if term or trunc:
                break
        print(f'episodio {ep}: retorno {total:.0f} ({"objetivo alcanzado" if term else "truncado"})')
    env.close()
    if args.gif:
        from PIL import Image
        imgs = [Image.fromarray(f).resize((250, 250)) for f in frames[::2]]
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=40, loop=0)
        print('GIF guardado en', args.gif)


if __name__ == '__main__':
    main()
