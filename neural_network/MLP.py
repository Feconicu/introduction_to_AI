
import random
import math


class Neuron:
    def __init__(self):
        self.threshold = random.uniform(-5, 5)
        self.inputs = []
        self.last_propagated = None

    def add_input(self, neuron):
        self.inputs.append((neuron, random.uniform(-5, 5)))

    def _weighted_sum(self):
        weighted_sum = sum(neuron.propagate()*weight for neuron, weight in self.inputs) + self.threshold
        return weighted_sum

    def propagate(self):
        z = max(-100, min(self._weighted_sum(), 100))
        _outcome = 1 / (1 + math.exp(-1 * z))
        self.last_propagated = _outcome
        return _outcome
    
    def back_propagate(self, passed_derivative, learn_coef):
        signal_derivative = self.last_propagated * (1 - self.last_propagated)
        _updated_inputs = []
        for neuron, weight in self.inputs:
            weight_derivative = signal_derivative * neuron.last_propagated * passed_derivative
            neuron.back_propagate(signal_derivative * weight * passed_derivative, learn_coef)
            _updated_inputs.append((neuron, weight - weight_derivative * learn_coef))
        self.inputs = _updated_inputs
        self.threshold -= passed_derivative * signal_derivative * learn_coef


class InputNeuron:
    def __init__(self, input):
        self.input = input
        self.last_propagated = None

    def propagate(self):
        self.last_propagated = self.input / 10.
        return self.input / 10.

    def back_propagate(self, *args):
        return


class OutputNeuron(Neuron):
    def propagate(self):
        _outcome = self._weighted_sum()
        self.last_propagated = _outcome
        return _outcome

    def back_propagate(self, target, learn_coef):
        approx = self.propagate()
        derivative = approx - target
        _updated_inputs = []
        for neuron, weight in self.inputs:
            _input_derivative = derivative * neuron.last_propagated
            neuron.back_propagate(derivative * weight, learn_coef)
            _updated_inputs.append((neuron, weight - _input_derivative * learn_coef))
        self.inputs = _updated_inputs
        self.threshold -= derivative * learn_coef
