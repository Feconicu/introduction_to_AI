import argparse

import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt


from Qlearning import train_epsilon_greedy, train_boltzmann, play


parser = argparse.ArgumentParser()
parser.add_argument("--alpha", action="store_true")
parser.add_argument("--gamma", action="store_true")
parser.add_argument("--episodes", action="store_true")
parser.add_argument("--strategy-coef", action="store_true")
args = parser.parse_args()


env = gym.make('Taxi-v3')

alpha = 0.9
gamma = 0.95
epsilon = 1
epsilon_decay = 0.9995
min_epsilon = 0.1
num_episodes = 2_000
max_steps = 200
temperature = 1
temperature_min = 0.1
temperature_decay = 0.9995

Q_eps_greedy = train_epsilon_greedy(gamma, alpha, num_episodes, max_steps, epsilon, epsilon_min=min_epsilon, epsilon_decay=epsilon_decay)
Q_boltzmann = train_boltzmann(gamma, alpha, num_episodes, max_steps, temperature, temperature_min=temperature_min, temperature_decay=temperature_decay)

total_reward = {
    'epsilon': 0,
    'boltzmann': 0,
}


# --------------- AVG boltzmann vs epsilon greedy -----------------

tests_number = 500
for seed in range(tests_number):
    total_reward['epsilon'] += play(Q_eps_greedy, seed=seed, show=False)
    total_reward['boltzmann'] += play(Q_boltzmann, seed=seed, show=False)

print("Avg rewards:")
print(f'epsilon greedy: {total_reward.get("epsilon")/tests_number}')
print(f'Boltzmann: {total_reward.get("boltzmann")/tests_number}')


# --------------- ALPHA -----------------

if args.alpha:
    alpha_results = {
        'epsilon': [],
        'boltzmann': [],
    }
    _alphas = np.linspace(0.1, 1, 20)
    for _alpha in _alphas:
        Q_eps_greedy = train_epsilon_greedy(gamma, _alpha, num_episodes, max_steps, epsilon, epsilon_min=min_epsilon, epsilon_decay=epsilon_decay)
        Q_boltzmann = train_boltzmann(gamma, _alpha, num_episodes, max_steps, temperature, temperature_min=temperature_min, temperature_decay=temperature_decay)
        epsilon_total_reward = 0
        boltzmann_total_reward = 0
        tests_number = 500
        for seed in range(tests_number):
            epsilon_total_reward += play(Q_eps_greedy, seed=seed)
            boltzmann_total_reward += play(Q_boltzmann, seed=seed)
        alpha_results['epsilon'].append(epsilon_total_reward/tests_number)
        alpha_results['boltzmann'].append(boltzmann_total_reward/tests_number)
    plt.xlabel("Alpha")
    plt.ylabel("Avg reward")
    plt.plot(_alphas, alpha_results.get('epsilon', []), label='Epsilon-greedy')
    plt.plot(_alphas, alpha_results.get('boltzmann', []), label='Boltzmann')
    plt.legend()
    plt.savefig('results/alpha.png')
    plt.clf()


# --------------- GAMMA -----------------

if args.gamma:
    gamma_results = {
        'epsilon': [],
        'boltzmann': [],
    }
    gammas = np.linspace(0.1, 1, 50)
    for _gamma in gammas:
        Q_eps_greedy = train_epsilon_greedy(_gamma, alpha, num_episodes, max_steps, epsilon, epsilon_min=min_epsilon, epsilon_decay=epsilon_decay)
        Q_boltzmann = train_boltzmann(_gamma, alpha, num_episodes, max_steps, temperature, temperature_min=temperature_min, temperature_decay=temperature_decay)
        epsilon_total_reward = 0
        boltzmann_total_reward = 0
        tests_number = 500
        for seed in range(tests_number):
            epsilon_total_reward += play(Q_eps_greedy, seed=seed)
            boltzmann_total_reward += play(Q_boltzmann, seed=seed)
        gamma_results['epsilon'].append(epsilon_total_reward/tests_number)
        gamma_results['boltzmann'].append(boltzmann_total_reward/tests_number)
    plt.xlabel("Gamma")
    plt.ylabel("Avg reward")
    plt.plot(gammas, gamma_results.get('epsilon', []), label='Epsilon-greedy')
    plt.plot(gammas, gamma_results.get('boltzmann', []), label='Boltzmann')
    plt.legend()
    plt.savefig('results/gamma.png')
    plt.clf()


# --------------- EPISODES -----------------

if args.episodes:
    episodes_results = {
        'epsilon': [],
        'boltzmann': [],
    }
    episodes = range(0, 2000, 100)
    for episode_num in episodes:
        Q_eps_greedy = train_epsilon_greedy(gamma, alpha, episode_num, max_steps, epsilon, epsilon_min=min_epsilon, epsilon_decay=epsilon_decay)
        Q_boltzmann = train_boltzmann(gamma, alpha, episode_num, max_steps, temperature, temperature_min=temperature_min, temperature_decay=temperature_decay)
        epsilon_total_reward = 0
        boltzmann_total_reward = 0
        tests_number = 500
        for seed in range(tests_number):
            epsilon_total_reward += play(Q_eps_greedy, seed=seed)
            boltzmann_total_reward += play(Q_boltzmann, seed=seed)
        episodes_results['epsilon'].append(epsilon_total_reward/tests_number)
        episodes_results['boltzmann'].append(boltzmann_total_reward/tests_number)
    plt.xlabel("number of episodes")
    plt.ylabel("Avg reward")
    plt.plot(episodes, episodes_results.get('epsilon', []), label='Epsilon-greedy')
    plt.plot(episodes, episodes_results.get('boltzmann', []), label='Boltzmann')
    plt.legend()
    plt.savefig('results/episodes.png')
    plt.clf()


# --------------- STRATEGY COEF -----------------

if args.strategy_coef:
    strategy_coef_results = {
        'epsilon': [],
        'boltzmann': [],
    }
    coefs = np.linspace(0.1, 1, 50)
    for coef in coefs:
        Q_eps_greedy = train_epsilon_greedy(gamma, alpha, num_episodes, max_steps, coef, epsilon_min=0.001, epsilon_decay=epsilon_decay)
        Q_boltzmann = train_boltzmann(gamma, alpha, num_episodes, max_steps, coef, temperature_min=0.001, temperature_decay=temperature_decay)
        epsilon_total_reward = 0
        boltzmann_total_reward = 0
        tests_number = 500
        for seed in range(tests_number):
            epsilon_total_reward += play(Q_eps_greedy, seed=seed)
            boltzmann_total_reward += play(Q_boltzmann, seed=seed)
        strategy_coef_results['epsilon'].append(epsilon_total_reward/tests_number)
        strategy_coef_results['boltzmann'].append(boltzmann_total_reward/tests_number)
    plt.xlabel("Strategy starting coeficient")
    plt.ylabel("Avg reward")
    plt.plot(coefs, strategy_coef_results.get('epsilon', []), label='Epsilon-greedy')
    plt.plot(coefs, strategy_coef_results.get('boltzmann', []), label='Boltzmann')
    plt.legend()
    plt.savefig('results/coefs.png')
    plt.clf()
