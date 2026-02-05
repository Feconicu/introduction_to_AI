
import matplotlib.pyplot as plt

from evolution_algorithm import EvolutionAlgorithm
from input_functions import quadratic_function, rosenbrock_function, ackley_function, cec_2017_f3, cec_2017_f19

from gradient_descent.gradient_descent_solver import GradientDescentSolver


MEAN_OF_FUNCTIONS = 10
POINT = (6.0, 2.0, 3.0, 4.0, 5.0, 3.0, 7.0, 8.0, 9.0, 3.0)



functions = [
    (
        'Quadratic function', 
        [EvolutionAlgorithm(quadratic_function, 100, 0.2, 1, steps=3000).run() for _ in range (MEAN_OF_FUNCTIONS)], 
        GradientDescentSolver(quadratic_function, POINT, 0.1, 0.9, 3000, 0.001).run(),
    ),
    (
        'Rosenbrock function',
        [EvolutionAlgorithm(rosenbrock_function, 100, 0.2, 1, steps=1100).run() for _ in range (MEAN_OF_FUNCTIONS)],
        GradientDescentSolver(rosenbrock_function, POINT, 0.1, 0.9, 1100, 0.001).run(),
    ),
    (
        'Ackley function',
        [EvolutionAlgorithm(ackley_function, 100, 0.2, 1, steps=3000).run() for _ in range (MEAN_OF_FUNCTIONS)],
        GradientDescentSolver(ackley_function, POINT, 0.1, 0.9, 3000, 0.001).run(),
    ),
    (
        'CEC_2017 f3',
        [EvolutionAlgorithm(cec_2017_f3, 100, 0.2, 1, steps=1000).run() for _ in range (MEAN_OF_FUNCTIONS)],
        None,
    ),
    (
        'CEC_2017 f19',
        [EvolutionAlgorithm(cec_2017_f19, 100, 0.2, 1, steps=1000).run() for _ in range (MEAN_OF_FUNCTIONS)],
        None,
    ),
]

for name, evol_results, grad_desc in functions:
    evol_values = [float(sum(ziped))/MEAN_OF_FUNCTIONS for ziped in zip(*(r._history for r in evol_results))]
    plt.clf()
    plt.yscale('log')
    plt.title(name)
    plt.plot(evol_values, marker=None, color='b', label='evolution')
    if grad_desc is not None:
        plt.plot([grad_desc.cost_function(*x) for x in grad_desc.points_history], marker=None, color='r', label='gradient descent')
    plt.xlabel("Steps")
    plt.ylabel("Function value")
    plt.legend()
    plt.grid(True)
    plt.savefig(f'results/{name.replace(" ", "-")}.png')
