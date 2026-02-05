import gymnasium as gym
import numpy as np

from strategies import get_epsilon_greedy, get_boltzmann


def train_epsilon_greedy(gamma, alpha, episodes, max_steps, epsilon, epsilon_min = 0, epsilon_decay=1):
    env = gym.make('Taxi-v3')
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    for episode in range(episodes):
        state, _ = env.reset()

        is_done = False
        _steps_counter = 0
        while _steps_counter < max_steps and not is_done:
            action = get_epsilon_greedy(state, env, epsilon, Q)
            next_state, reward, is_terminated, truncated, _ = env.step(action)
            Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state, :]) - Q[state, action])
            state = next_state
            _steps_counter += 1
            is_done = is_terminated or truncated
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
    return Q


def train_boltzmann(gamma, alpha, episodes, max_steps, temperature, temperature_min=0, temperature_decay=1):
    env = gym.make('Taxi-v3')
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    for episode in range(episodes):
        state, _ = env.reset()

        is_done = False
        _step_counter = 0
        while _step_counter < max_steps and not is_done:
            action = get_boltzmann(state, temperature, Q)
            next_state, reward, is_terminated, truncated, _ = env.step(action)
            Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state, :]) - Q[state, action])
            state = next_state
            _step_counter += 1
            is_done = is_terminated or truncated
        temperature = max(temperature_min, temperature*temperature_decay)
    return Q

def play(Q, seed=None, show=False):
    env = gym.make('Taxi-v3', render_mode='human') if show else gym.make('Taxi-v3')
    state, _ = env.reset(seed=seed) if seed is not None else env.reset(seed=seed)

    is_done = False
    total_reward = 0

    while not is_done:
        if show:
            env.render()

        action = np.argmax(Q[state])
        next_state, reward, is_terminated, is_truncated, _ = env.step(action)
        total_reward += reward
        state = next_state
        is_done = is_terminated or is_truncated
    env.close()
    return total_reward
