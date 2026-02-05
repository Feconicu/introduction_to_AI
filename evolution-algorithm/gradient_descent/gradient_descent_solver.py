
import autograd.numpy as np

from autograd import grad


class GradientDescentSolver:
    def __init__(self, cost_function, start_point, start_step_factor, step_factor_descent, max_steps, min_grad_magnitude):
        self.max_steps = max_steps
        self.min_grad_magnitude = min_grad_magnitude
        self.cost_function = cost_function
        self.point = start_point
        self.step_factor = start_step_factor
        self.step_factor_descent = step_factor_descent
        self.points_history = [self.point]

    def _calculate_gradient(self, point=None):
        point = point or self.point
        return tuple(float(grad(self.cost_function, i)(*point)) for i in range(len(point)))

    def _calculate_next_point(self):
        move = tuple(-g*self.step_factor for g in self._calculate_gradient())
        new_point = tuple(p + m for p, m in zip(self.point, move))
        return tuple(min(10.0, p) if p > 0 else max(-10.0, p) for p in new_point)

    def step(self):
        new_point = self._calculate_next_point()
        if len(self.points_history) % 10 == 0:
            self.step_factor = self.step_factor * self.step_factor_descent
        self.point = new_point
        self.points_history.append(self.point)

    def _vector_length(self, vector):
        return np.sqrt(sum([x**2 for x in vector]))

    def run(self):
        while True:
            if len(self.points_history) >= self.max_steps + 1:
                print('Reached max steps number.')
                break
            elif self._vector_length(self._calculate_gradient(self.point)) < self.min_grad_magnitude:
                print('Algorithm stopped as magnitude of gradient is low enough.')
                break
            self.step()
        return self
