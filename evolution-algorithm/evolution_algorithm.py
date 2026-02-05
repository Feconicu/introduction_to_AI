
import random
import copy

from operator import attrgetter


class _Individual:
    def __init__(self, point, value=None):
        self.point = point
        self.value = value


class EvolutionAlgorithm:
    def __init__(self, cost_function, number_of_individuals, mutation_chance, mutation_intensity, steps=10000):
        self.cost_function = cost_function
        self.number_of_individuals = number_of_individuals
        self.mutation_chance = mutation_chance
        self.mutation_intensity = mutation_intensity
        self.evals_counter = 0
        self._history = []
        self.max_steps = steps
        self.result = None

    def _initialize_population(self, dims=10, args_range=(-10, 10)):
        min_value , max_value = args_range
        random_points = [tuple(random.uniform(min_value, max_value) for _ in range(dims)) for __ in range(self.number_of_individuals)]
        return [_Individual(p) for p in random_points]

    def _evaluate_individuals(self, individuals):
        for individual in individuals:
            individual.value = self.cost_function(*individual.point)
        self.evals_counter += 1

    def _mutate_individuals(self, individuals):
        for individual in individuals:
            curr_point = individual.point
            individual.point = tuple([a + self.mutation_intensity*random.gauss(0, 0.5) if random.uniform(0, 1) < self.mutation_chance else a for a in list(curr_point)])

    def _succession(self, individuals):
        survivers = []
        _individuals = individuals.copy()
        while len(survivers) < self.number_of_individuals:
            surviver = min([min(random.sample(_individuals, 5), key=attrgetter('value')), min(random.sample(_individuals, 5), key=attrgetter('value'))], key=attrgetter('value'))
            survivers.append(surviver)
            _individuals = [ind for ind in _individuals if ind is not surviver]
        return survivers

    def _selection(self, individuals):
        return copy.deepcopy(individuals)

    def _is_stop_condition(self):
        return self.evals_counter >= self.max_steps

    def run(self):
        population = self._initialize_population()
        self._evaluate_individuals(population)
        while not self._is_stop_condition():
            new_generation = self._selection(population)
            self._mutate_individuals(new_generation)
            self._evaluate_individuals(new_generation)
            population = self._succession(new_generation + population)
            self._history.append(min(population, key=attrgetter('value')).value)
        self.result = min(population, key=attrgetter('value'))
        return self
