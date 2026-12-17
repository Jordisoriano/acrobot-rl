"""
Lanza los experimentos descritos en un fichero YAML.

    python run.py --config configs/main.yaml
    python run.py --config configs/sweep_qlearning.yaml --workers 8

Cada ejecución (método x valor de hiperparámetro x semilla) se guarda en
results/<nombre>/<run_name>.json. Las ejecuciones ya hechas se saltan, así que
se puede interrumpir y relanzar.
"""
import os
# una sola hebra por proceso: las ejecuciones se reparten entre procesos
for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(var, '1')

import argparse
import copy
import itertools
import multiprocessing as mp

import yaml
from tqdm import tqdm

from acrobot_rl.experiment import run_single


def expand_runs(cfg):
    common = {k: cfg[k] for k in ('env_id', 'train_episodes', 'epsilon', 'eval') if k in cfg}
    out_dir = os.path.join('results', cfg['name'])
    runs = []

    def add(label, spec):
        for seed in cfg['seeds']:
            run = copy.deepcopy(common)
            run.update(copy.deepcopy(spec))
            if spec['method'] in ('random', 'heuristic'):
                run['train_episodes'] = 0
            run.update(label=label, seed=seed, out_dir=out_dir,
                       run_name=f'{label}__seed{seed}',
                       save_model=cfg.get('save_model', False),
                       model_dir=os.path.join('models', cfg['name']))
            runs.append(run)

    for label, spec in cfg.get('methods', {}).items():
        add(label, spec)
    # barrido uno a uno: se cambia un hiperparámetro y el resto queda en 'base'
    for param, values in cfg.get('sweep', {}).items():
        for v in values:
            spec = copy.deepcopy(cfg['base'])
            spec.setdefault('params', {})[param] = v
            add(f"{cfg['base']['method']}__{param}={v}", spec)
    # rejilla: todas las combinaciones de los valores de 'grid'
    if 'grid' in cfg:
        names = list(cfg['grid'])
        for combo in itertools.product(*(cfg['grid'][n] for n in names)):
            spec = copy.deepcopy(cfg['base'])
            spec.setdefault('params', {}).update(dict(zip(names, combo)))
            add(cfg['base']['method'] + ''.join(f'__{n}={v}' for n, v in zip(names, combo)), spec)
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--workers', type=int, default=max(1, mp.cpu_count() - 2))
    parser.add_argument('--only', nargs='*', default=None, help='lanzar solo estas etiquetas de método')
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    runs = expand_runs(cfg)
    if args.only:
        runs = [r for r in runs if r['label'] in args.only]
    pending = [r for r in runs if not os.path.exists(os.path.join(r['out_dir'], r['run_name'] + '.json'))]
    print(f"{cfg['name']}: {len(runs)} ejecuciones, {len(pending)} pendientes, {args.workers} procesos")
    if not pending:
        return
    # las más largas (DQN) primero para repartir mejor la carga
    pending.sort(key=lambda r: r['method'] not in ('dqn', 'double_dqn'))
    with mp.Pool(args.workers) as pool:
        for res in tqdm(pool.imap_unordered(run_single, pending), total=len(pending)):
            fe = res['final_eval']
            tqdm.write(f"{res['run_name']:45s} retorno={fe['return_mean']:8.1f} ± {fe['return_std']:6.1f} "
                       f"éxito={fe['success_rate']:.2f} t={res['train_time_s']:.0f}s")


if __name__ == '__main__':
    main()
