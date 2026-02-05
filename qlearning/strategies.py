
import random
import numpy as np


def get_epsilon_greedy(state, env, epsilon, Q):
    if random.uniform(0, 1) < epsilon:
        return env.action_space.sample()
    else:
        return np.argmax(Q[state, :])


def get_boltzmann(state, temperature, Q):
    exp_Q = np.exp(Q[state, :] / temperature)
    probabilities = exp_Q / np.sum(exp_Q)
    return np.random.choice(len(Q[state, :]), p=probabilities)
