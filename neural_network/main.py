
import math
import numpy
import matplotlib.pyplot as plt 

from MLP import Neuron, InputNeuron, OutputNeuron


def target_function(x):
    return x**2 * math.sin(x) + 100 * math.sin(x) * math.cos(x)

training_args = [x for x in numpy.linspace(0., 10., 1000)]
numpy.random.shuffle(training_args)

output_neuron = OutputNeuron()
input_neuron = InputNeuron(10)
hidden_layer_1_neurons = [Neuron() for _ in range(30)]
# hidden_layer_2_neurons = [Neuron() for _ in range(30)]

# for neuron2 in hidden_layer_2_neurons:
#     output_neuron.add_input(neuron2)
#     for neuron1 in hidden_layer_1_neurons:
#         neuron2.add_input(neuron1)

for neuron in hidden_layer_1_neurons:
    output_neuron.add_input(neuron)
    neuron.add_input(input_neuron)


for epoch in range(1000):
    total_loss = 0
    for x in training_args:
        input_neuron.input = x
        target_value = target_function(x)
        prediction = output_neuron.propagate()
        loss = (prediction - target_value) ** 2 / 2
        total_loss += loss
        output_neuron.back_propagate(target_value, learn_coef=0.01)
    if epoch % 100 == 0:
        print(f'Epoch {epoch}, avg loss = {total_loss / len(training_args):.4f}')
        

plot_args = [x for x in numpy.linspace(0., 10., 10000)]
approx = []
target_values = []
for arg in plot_args:
    input_neuron.input = arg
    approx.append(output_neuron.propagate())
    target_values.append(target_function(arg))

plt.plot(plot_args, approx, label='approximation')
plt.plot(plot_args, target_values, label='target')
plt.legend()
plt.savefig('results/result.png')

