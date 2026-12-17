"""
DQN y Double DQN con una red MLPRegressor de scikit-learn.

Adaptado de la Práctica 7 (parte B): red online Q, red objetivo Q^ (copia
congelada que se sincroniza cada C pasos) y memoria de repetición circular.

Double DQN (van Hasselt, Guez y Silver, 2016) solo cambia el objetivo:
    DQN:        y = r + gamma * max_a Q^(s', a)
    Double DQN: y = r + gamma * Q^(s', argmax_a Q(s', a))
La red online elige la acción y la red objetivo la valora, lo que reduce la
sobreestimación que produce el operador max.
"""
import copy
import pickle
import random
import warnings
from collections import deque

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings('ignore', category=ConvergenceWarning)


class ReplayBuffer:
    """Memoria circular de capacidad N (igual que en la Práctica 7)."""
    def __init__(self, capacity, seed):
        self.buffer = deque(maxlen=capacity)
        self.random = random.Random(seed)

    def push(self, state, action, reward, next_state, terminated):
        self.buffer.append((state, action, reward, next_state, terminated))

    def sample(self, batch_size):
        samples = self.random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, terminated = zip(*samples)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(terminated, dtype=float))

    def __len__(self):
        return len(self.buffer)


class QLearningDQN:
    def __init__(self, obs_dim, n_actions, params, rng, seed, double=False):
        self.n_actions = n_actions
        self.double = double
        self.rng = rng
        self.gamma = params.get('gamma', 0.99)
        self.batch_size = params.get('batch_size', 64)
        self.target_update_freq = params.get('target_update_freq', 250)
        self.min_steps_train = params.get('min_steps_train', 1000)
        self.train_freq = params.get('train_freq', 1)
        hidden = tuple(params.get('hidden_layer_sizes', (64, 64)))
        self.q_net = MLPRegressor(hidden_layer_sizes=hidden, activation='relu',
                                  solver='adam',
                                  learning_rate_init=params.get('learning_rate', 1e-3),
                                  max_iter=1, random_state=seed)
        # partial_fit con un dato ficticio para que sklearn cree los pesos
        # con las dimensiones de entrada y salida correctas.
        self.q_net.partial_fit(np.zeros((1, obs_dim)), np.zeros((1, n_actions)))
        self.target_net = copy.deepcopy(self.q_net)
        self.replay_buffer = ReplayBuffer(params.get('replay_buffer_size', 50000), seed)
        self.total_steps = 0

    # ------------------------------------------------------------------
    def greedy_action(self, obs):
        q_values = self.q_net.predict(obs.reshape(1, -1))[0]
        return int(np.argmax(q_values))

    def update(self, obs, action, reward, next_obs, terminated):
        """Guarda la transición y, si toca, hace un paso de gradiente."""
        self.replay_buffer.push(obs, action, reward, next_obs, float(terminated))
        self.total_steps += 1
        if len(self.replay_buffer) >= self.min_steps_train and self.total_steps % self.train_freq == 0:
            self.train_networks()
        # Sincronizar la red objetivo cada C pasos
        if self.total_steps % self.target_update_freq == 0:
            self.target_net = copy.deepcopy(self.q_net)

    def compute_targets(self, rewards, next_states, terminated):
        next_q_target = self.target_net.predict(next_states)
        if self.double:
            # la red online elige a*, la red objetivo la evalúa
            best_actions = np.argmax(self.q_net.predict(next_states), axis=1)
            next_values = next_q_target[np.arange(len(best_actions)), best_actions]
        else:
            next_values = np.max(next_q_target, axis=1)
        # en estados terminales no hay valor futuro
        return rewards + self.gamma * next_values * (1.0 - terminated)

    def train_networks(self):
        states, actions, rewards, next_states, terminated = self.replay_buffer.sample(self.batch_size)
        # Para las acciones NO tomadas, el objetivo es la propia predicción
        # (error cero): así solo se corrige Q(s, a) de la acción realizada.
        target_y = self.q_net.predict(states)
        target_y[np.arange(self.batch_size), actions] = self.compute_targets(rewards, next_states, terminated)
        # Un único paso de descenso de gradiente (Adam) sobre el minilote
        self.q_net.partial_fit(states, target_y)

    # ------------------------------------------------------------------
    def save_model(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self.q_net, f)

    def read_model(self, filename):
        with open(filename, 'rb') as f:
            self.q_net = pickle.load(f)
        self.target_net = copy.deepcopy(self.q_net)
