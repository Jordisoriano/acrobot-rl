"""
Genera las figuras y tablas de la memoria a partir de results/*.json.

    python make_figures.py

Salidas: figures/*.png, results/summary_main.csv, results/summary_sweeps.csv,
results/table_main.tex
"""
import glob
import json
import os
import pickle
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THRESHOLD = -100   # umbral de eficiencia de muestras (fijado antes del experimento)
FIG = 'figures'
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3,
                     'savefig.dpi': 160, 'savefig.bbox': 'tight'})

NAMES = {'random': 'Aleatorio', 'heuristic': 'Heurística (bombeo)',
         'qlearning': 'Q-learning discretizado', 'qlearning_long': 'Q-learning discretizado (3000 ep.)',
         'dqn': 'DQN', 'double_dqn': 'Double DQN'}
COLORS = {'random': '#888888', 'heuristic': '#444444', 'qlearning': '#1f77b4',
          'qlearning_long': '#17becf', 'dqn': '#d62728', 'double_dqn': '#2ca02c'}


def load(name):
    out = defaultdict(list)
    for path in sorted(glob.glob(os.path.join('results', name, '*.json'))):
        with open(path) as f:
            r = json.load(f)
        out[r['label']].append(r)
    return out


def steps_to_threshold(run):
    """Pasos de entorno hasta que la evaluación intermedia alcanza el umbral."""
    for steps, ret in zip(run['log']['eval_steps_cum'], run['log']['eval_return_mean']):
        if ret >= THRESHOLD:
            return steps
    return None


# ---------------------------------------------------------------------------
def summary_main(main):
    rows = []
    for label, runs in main.items():
        seed_means = [r['final_eval']['return_mean'] for r in runs]
        pooled = np.concatenate([r['final_eval']['returns'] for r in runs])
        reach = [steps_to_threshold(r) for r in runs] if runs[0]['train_episodes'] else []
        reached = [s for s in reach if s is not None]
        rows.append({
            'label': label, 'metodo': NAMES.get(label, label), 'semillas': len(runs),
            'retorno_medio': np.mean(seed_means), 'dt_entre_semillas': np.std(seed_means),
            'dt_episodios': np.std(pooled), 'mejor_semilla': np.max(seed_means),
            'peor_semilla': np.min(seed_means),
            'tasa_exito': np.mean([r['final_eval']['success_rate'] for r in runs]),
            'long_media_ep': np.mean(np.concatenate([r['final_eval']['lengths'] for r in runs])),
            'pasos_entreno': np.mean([r['train_steps_total'] for r in runs]),
            'semillas_umbral': f'{len(reached)}/{len(runs)}' if reach else '-',
            'pasos_hasta_umbral': np.median(reached) if reached else np.nan,
            'tiempo_entreno_s': np.mean([r['train_time_s'] for r in runs]),
        })
    order = ['random', 'heuristic', 'qlearning', 'qlearning_long', 'dqn', 'double_dqn']
    df = pd.DataFrame(rows)
    df['ord'] = df['label'].map({k: i for i, k in enumerate(order)})
    df = df.sort_values('ord').drop(columns='ord')
    df.to_csv('results/summary_main.csv', index=False, float_format='%.3f')

    # tabla LaTeX
    lines = [r'\begin{tabular}{lrrrrrr}', r'\toprule',
             r'Método & Retorno eval. & Éxito & Long. episodio & Pasos entreno & Semillas $\geq -100$ (pasos) & Tiempo (s) \\',
             r'\midrule']
    for _, r in df.iterrows():
        thr = '--' if r['semillas_umbral'] == '-' else (
            f"{r['semillas_umbral']}" + ('' if np.isnan(r['pasos_hasta_umbral']) else f" ({r['pasos_hasta_umbral']/1000:.0f}k)"))
        steps = '--' if r['pasos_entreno'] == 0 else f"{r['pasos_entreno']/1000:.0f}k"
        t = '--' if r['tiempo_entreno_s'] < 1 else f"{r['tiempo_entreno_s']:.0f}"
        lines.append(f"{r['metodo']} & ${r['retorno_medio']:.1f} \\pm {r['dt_entre_semillas']:.1f}$ & "
                     f"{100*r['tasa_exito']:.0f}\\,\\% & {r['long_media_ep']:.0f} & {steps} & {thr} & {t} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    with open('results/table_main.tex', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(df.to_string(index=False))
    return df


def mean_std_curve(runs, key_x, key_y):
    x = np.array(runs[0]['log'][key_x])
    y = np.array([r['log'][key_y] for r in runs])
    return x, y.mean(0), y.std(0)


def smooth(v, w=25):
    v = np.asarray(v, float)
    return np.convolve(v, np.ones(w) / w, mode='valid')


def fig_learning_curves(main):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    learners = [k for k in ['qlearning', 'dqn', 'double_dqn'] if k in main]
    n_seeds = len(next(iter(main.values())))
    # (a) evaluación voraz durante el entrenamiento
    ax = axes[0]
    for k in learners:
        x, m, s = mean_std_curve(main[k], 'eval_episode', 'eval_return_mean')
        ax.plot(x, m, color=COLORS[k], label=NAMES[k])
        ax.fill_between(x, m - s, m + s, color=COLORS[k], alpha=0.15)
    for k in ['random', 'heuristic']:
        if k in main:
            v = np.mean([r['final_eval']['return_mean'] for r in main[k]])
            ax.axhline(v, color=COLORS[k], ls='--', label=f'{NAMES[k]} ({v:.0f})')
    ax.axhline(THRESHOLD, color='k', ls=':', lw=0.8)
    ax.set_xlabel('Episodio de entrenamiento')
    ax.set_ylabel('Retorno de la política voraz (10 ep.)')
    ax.set_title(f'(a) Política voraz cada 25 episodios ({n_seeds} semillas, media ± dt)', fontsize=9)
    ax.set_ylim(-520, -50)
    ax.legend(fontsize=8, loc='lower right')
    # (b) retorno de entrenamiento (con exploración) frente a pasos de entorno
    ax = axes[1]
    for k in learners:
        grid = np.linspace(0, min(r['train_steps_cum'][-1] for r in [r['log'] for r in main[k]]), 200)
        ys = []
        for r in main[k]:
            sm = smooth(r['log']['train_return'])
            xs = np.array(r['log']['train_steps_cum'])[len(r['log']['train_return']) - len(sm):]
            ys.append(np.interp(grid, xs, sm))
        ys = np.array(ys)
        ax.plot(grid / 1000, ys.mean(0), color=COLORS[k], label=NAMES[k])
        ax.fill_between(grid / 1000, ys.mean(0) - ys.std(0), ys.mean(0) + ys.std(0), color=COLORS[k], alpha=0.15)
    for k in ['random', 'heuristic']:
        if k in main:
            v = np.mean([r['final_eval']['return_mean'] for r in main[k]])
            ax.axhline(v, color=COLORS[k], ls='--')
    ax.set_xlabel('Pasos de entorno (miles)')
    ax.set_ylabel('Retorno de entrenamiento (media móvil 25 ep.)')
    ax.set_title('(b) Retorno con exploración ε-greedy frente a pasos', fontsize=9)
    ax.set_ylim(-520, -50)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'learning_curves.png'))
    plt.close(fig)


def fig_sweeps():
    specs = [('sweep_qlearning', 'alpha', r'Tasa de aprendizaje $\alpha$', 'Q-learning', True),
             ('sweep_qlearning', 'n_bins', 'Intervalos por variable (n_bins)', 'Q-learning', False),
             ('sweep_dqn', 'gamma', r'Factor de descuento $\gamma$', 'DQN', False),
             ('sweep_dqn', 'target_update_freq', 'Sincronización de la red objetivo C (pasos)', 'DQN', True)]
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    for ax, (name, param, xlabel, title, logx) in zip(axes.ravel(), specs):
        res = load(name)
        vals, means, stds, seed_pts = [], [], [], []
        for label, runs in res.items():
            if f'__{param}=' not in label:
                continue
            v = float(label.split('=')[1])
            seed_means = [r['final_eval']['return_mean'] for r in runs]
            vals.append(v); means.append(np.mean(seed_means)); stds.append(np.std(seed_means))
            seed_pts.append(seed_means)
            rows.append({'barrido': name, 'parametro': param, 'valor': v, 'retorno_medio': np.mean(seed_means),
                         'dt_entre_semillas': np.std(seed_means),
                         'tasa_exito': np.mean([r['final_eval']['success_rate'] for r in runs]),
                         'semillas': len(runs)})
        if not vals:
            ax.set_visible(False); continue
        idx = np.argsort(vals)
        vals, means, stds = np.array(vals)[idx], np.array(means)[idx], np.array(stds)[idx]
        seed_pts = [seed_pts[i] for i in idx]
        xs = 1 / (1 - vals) if param == 'gamma' else vals
        ax.errorbar(xs, means, yerr=stds, marker='o', capsize=3, color='#1f77b4' if title == 'Q-learning' else '#d62728')
        for v, pts in zip(xs, seed_pts):
            ax.scatter([v] * len(pts), pts, s=8, color='k', alpha=0.35, zorder=3)
        if logx or param == 'gamma':
            ax.set_xscale('log')
        if param == 'gamma':
            ax.set_xticks(xs, [f'{v:g}\n({x:.0f})' for v, x in zip(vals, xs)])
            xlabel = r'Factor de descuento $\gamma$ (horizonte $1/(1-\gamma)$, escala log)'
        else:
            ax.set_xticks(vals, [f'{v:g}' for v in vals])
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Retorno eval. final (100 ep.)')
        ax.set_title(f'{title}: barrido de {param} ({len(seed_pts[0])} semillas)', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'sweeps.png'))
    plt.close(fig)
    pd.DataFrame(rows).to_csv('results/summary_sweeps.csv', index=False, float_format='%.3f')
    print(pd.DataFrame(rows).to_string(index=False))


def fig_qtable(model_path, n_bins):
    """Mapa de V(s) = max_a Q(s,a) sobre (th1, th2) y política voraz sobre (w1, w2)."""
    with open(model_path, 'rb') as f:
        q = pickle.load(f)['q_table']
    V = np.full((n_bins, n_bins), np.nan)
    acc_v = defaultdict(list)
    acc_a = defaultdict(list)
    for (i1, i2, j1, j2), qs in q.items():
        if np.any(qs != 0):
            acc_v[(i1, i2)].append(np.max(qs))
            acc_a[(i1, j1)].append(np.argmax(qs))
    for (i1, i2), v in acc_v.items():
        V[i2, i1] = np.mean(v)
    P = np.full((n_bins, n_bins), np.nan)
    for (i1, j1), a in acc_a.items():
        P[j1, i1] = np.mean(np.array(a) == 2) - np.mean(np.array(a) == 0)   # +1 = siempre par +1, -1 = siempre par -1
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ang = np.linspace(-180, 180, n_bins + 1)
    im = axes[0].imshow(V, origin='lower', extent=[-180, 180, -180, 180], cmap='viridis', aspect='auto')
    axes[0].set_xlabel(r'$\theta_1$ (grados; 0 = colgando)')
    axes[0].set_ylabel(r'$\theta_2$ (grados, relativo al eslabón 1)')
    axes[0].set_title(r'(a) $V(s)=\max_a Q(s,a)$, media sobre las velocidades', fontsize=10)
    fig.colorbar(im, ax=axes[0], label='V (retorno descontado estimado)')
    vmax = 2 * np.pi
    im = axes[1].imshow(P, origin='lower', cmap='coolwarm', vmin=-1, vmax=1, aspect='auto',
                        extent=[-180, 180, -vmax, vmax])
    axes[1].set_xlabel(r'$\theta_1$ (grados)')
    axes[1].set_ylabel(r'$\dot\theta_1$ (rad/s; celdas extremas abiertas)')
    axes[1].set_title('(b) Acción voraz según $\\theta_1$ y $\\dot\\theta_1$\n(+1: siempre par +1, −1: siempre par −1)', fontsize=10)
    axes[1].axhline(0, color='k', lw=0.8)
    fig.colorbar(im, ax=axes[1])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'qlearning_policy_map.png'))
    plt.close(fig)


def fig_eval_boxplot(main):
    order = [k for k in ['random', 'heuristic', 'qlearning', 'qlearning_long', 'dqn', 'double_dqn'] if k in main]
    data = [np.concatenate([r['final_eval']['returns'] for r in main[k]]) for k in order]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    bp = ax.boxplot(data, showfliers=True, patch_artist=True, flierprops={'markersize': 2})
    for patch, k in zip(bp['boxes'], order):
        patch.set_facecolor(COLORS[k]); patch.set_alpha(0.5)
    ax.set_xticks(range(1, len(order) + 1), [NAMES[k] for k in order], rotation=12, fontsize=8)
    n = len(main[order[0]])
    ax.set_ylabel('Retorno por episodio')
    ax.set_title(f'Evaluación final voraz: 100 episodios × {n} semillas por método')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'eval_boxplot.png'))
    plt.close(fig)


if __name__ == '__main__':
    main = load('main')
    if main:
        summary_main(main)
        fig_learning_curves(main)
        fig_eval_boxplot(main)
        models = sorted(glob.glob('models/main/qlearning__seed*.pkl'))
        if models:
            n_bins = main['qlearning'][0]['params']['n_bins']
            fig_qtable(models[0], n_bins)
    fig_sweeps()
