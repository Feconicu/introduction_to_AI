
import matplotlib.pyplot as plt

from gradient_descent_solver import GradientDescentSolver
from input_functions import quadratic_function, rosenbrock_function, ackley_function


MAX_STEPS = 1000
MIN_GRAD_MAGNITUDE = 0.001

POINT = (6.0, 2.0, 3.0, 4.0, 5.0, 3.0, 7.0, 8.0, 9.0, 3.0)

step_factor_descent = 1


fun_1 = GradientDescentSolver(quadratic_function, POINT, 1, step_factor_descent, MAX_STEPS, MIN_GRAD_MAGNITUDE)
fun_10 = GradientDescentSolver(quadratic_function, POINT, 10, step_factor_descent, MAX_STEPS, MIN_GRAD_MAGNITUDE)
fun_100 = GradientDescentSolver(quadratic_function, POINT, 100, step_factor_descent, MAX_STEPS, MIN_GRAD_MAGNITUDE)

fun_1.run()
fun_10.run()
fun_100.run()

plt.yscale('log')

plt.plot([fun_1.cost_function(*x) for x in fun_1.points_history], marker=None, linestyle='-', color='r', label='alpha = 1')
plt.plot([fun_10.cost_function(*x) for x in fun_10.points_history], marker=None, linestyle='-', color='g', label='alpha = 10')
plt.plot([fun_100.cost_function(*x) for x in fun_100.points_history], marker=None, linestyle='-', color='b', label='alpha = 100')

plt.legend()
plt.xlabel("Step number")
plt.ylabel("Function value")
plt.grid(True)
plt.savefig("output.png")
