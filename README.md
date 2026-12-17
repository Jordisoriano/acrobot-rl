# Acrobot-v1: Q-learning discretizado, DQN y Double DQN

Trabajo de la asignatura **Introducción a la Inteligencia Artificial**
(Grado en Ciencia de Datos e IA, UMH, curso 2026/27).

Se formula `Acrobot-v1` (Gymnasium) como un MDP y se resuelve con tres métodos
programados desde cero, sin Stable-Baselines3:

| Método | Tipo | Fichero |
|---|---|---|
| Aleatorio y heurística de bombeo de energía | baselines | `acrobot_rl/baselines.py` |
| Q-learning con discretización del estado | tabular (Tema 6) | `acrobot_rl/qlearning_discrete.py` |
| DQN (memoria de repetición + red objetivo) | basado en valor (Tema 7) | `acrobot_rl/dqn.py` |
| **Double DQN** (van Hasselt et al., 2016) | método no visto en clase | `acrobot_rl/dqn.py` (`double=True`) |

La red de DQN es un `MLPRegressor` de scikit-learn, como en la Práctica 7. Todo
se entrena en CPU; no hace falta GPU.

## Instalación

Probado con Python 3.13 en Windows 11.

```bash
git clone https://github.com/Jordisoriano/acrobot-rl.git
cd acrobot-rl
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducir los experimentos

Cada experimento está descrito en un YAML de `configs/` (entorno, episodios,
semillas, exploración, evaluación e hiperparámetros). Nada está escrito a mano
en el código.

```bash
python run.py --config configs/sweep_qlearning.yaml   # barrido de alpha y n_bins (50 ejecuciones)
python run.py --config configs/sweep_dqn.yaml         # barrido de gamma y C (50 ejecuciones)
python run.py --config configs/main.yaml              # experimento final, 10 semillas
python make_figures.py                                # figuras y tablas
```

- `--workers N` fija el número de procesos en paralelo (por defecto, núcleos − 2).
- `--only dqn double_dqn` lanza solo algunos métodos de un YAML.
- Las ejecuciones ya terminadas se saltan, así que se puede interrumpir y relanzar.

Tiempos orientativos en un Intel Core Ultra 7 155H (16 núcleos) con unos 15
procesos: barrido de Q-learning ≈ 2 min; cada ejecución de DQN tarda entre
6 y 50 min según lo que aprenda (los episodios que no llegan al objetivo duran
500 pasos), así que el barrido de DQN lleva alrededor de 1 h y el experimento
final unos 30 min. No lances dos `run.py` a la vez con muchos procesos: se
reparten los mismos núcleos y todo va mucho más lento.

Análisis adicional (sesgo de los Q-valores de DQN y Double DQN):

```bash
python overestimation.py
```

## Resultados principales

Evaluación final con la política voraz: 100 episodios × 10 semillas por método
(retorno: media ± desviación típica entre semillas; el máximo posible está en
torno a −80, el mínimo es −500).

| Método | Retorno | Éxito | Pasos de entrenamiento |
|---|---|---|---|
| Aleatorio | −498.9 ± 1.2 | 1 % | – |
| Heurística (bombeo de energía) | −86.4 | 100 % | – |
| Q-learning discretizado (500 ep.) | −282.0 ± 86.4 | 82 % | 164k |
| Q-learning discretizado (3000 ep.) | −235.9 ± 71.8 | 95 % | 850k |
| DQN | −85.4 ± 3.7 | 100 % | 57k |
| Double DQN | −89.1 ± 11.7 | 99 % | 57k |

Figuras en `figures/` y tabla completa en `results/summary_main.csv`.

Ver un agente entrenado:

```bash
python demo.py --method double_dqn --model models/main/double_dqn__seed0.pkl
python demo.py --method heuristic
python demo.py --method qlearning --model models/main/qlearning__seed0.pkl --gif figures/qlearning.gif
```

## Estructura

```
acrobot_rl/
  epsilon_greedy.py      exploración epsilon-greedy con decaimiento geométrico
  baselines.py           agente aleatorio y heurística
  qlearning_discrete.py  Q-learning tabular con discretización
  dqn.py                 DQN, Double DQN y memoria de repetición
  experiment.py          bucle común de entrenamiento y evaluación, semillas
configs/                 un YAML por experimento
results/<experimento>/   resultados en crudo: un JSON por ejecución (curvas y evaluación)
results/summary_*.csv    resúmenes que usa la memoria
models/main/             modelos entrenados (tablas Q y redes, .pkl)
figures/                 figuras de la memoria
memoria/                 memoria en LaTeX
run.py · make_figures.py · demo.py
```

## Reproducibilidad

- Semillas fijadas para Python, NumPy, el `reset` del entorno, el espacio de
  acciones y la red (`random_state`). La misma configuración da el mismo
  resultado bit a bit en la misma máquina.
- La evaluación final usa 100 episodios con la política voraz (ε = 0) y
  semillas de entorno (100000–100099) que nunca se usan en el entrenamiento.
- `requirements.txt` fija las versiones exactas.

## Uso de IA

Se ha usado un asistente de IA (Claude) para programar, depurar y redactar. Los
detalles están en la memoria, apartado «Declaración de uso de IA».
