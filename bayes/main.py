
import numpy as np
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo
from sklearn.preprocessing import MinMaxScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier


from utils import predict, prep_distros_data, split_data

TEST_SIZE = 0.3

class TARGETS:
    IRIS_SETOSA = 'Iris-setosa'
    IRIS_VIRGINICA = 'Iris-virginica'
    IRIS_VERSICOLOUR = 'Iris-versicolor'


iris = fetch_ucirepo(id=53)

data_x = MinMaxScaler().fit_transform(iris.data.features)
data_y = np.array(iris.data.targets)


#---------implementation vs GaussianNB-----------

print('----------implementation vs GaussianNB----------')
acc_list = []
for _ in range(5):
    training_data_x, test_data_x, training_data_y, test_data_y = split_data(data_x, data_y, test_size=TEST_SIZE)
    target_distros = prep_distros_data(training_data_x, training_data_y)
    correct_counter = 0
    for x, y in zip(test_data_x, test_data_y):
        y, = y
        if predict(x, target_distros) == y:
            correct_counter += 1
    _acc = correct_counter / len(test_data_x)

    gnb = GaussianNB()
    gnb.fit(training_data_x, training_data_y.ravel())
    sklearn_accuracy = gnb.score(test_data_x, test_data_y.ravel())
    acc_list.append((_acc, sklearn_accuracy))
for impl, gnb in acc_list:
    print(f'implementation accuracy: {impl:.2f}, sklearn GaussianNB: {gnb:.2f}.')


print('\n----------AVG ACC----------')
iterations = 100
total_accuracy = 0
for _ in range(iterations):
    training_data_x, test_data_x, training_data_y, test_data_y = split_data(data_x, data_y, test_size=TEST_SIZE)
    target_distros = prep_distros_data(training_data_x, training_data_y)
    correct_counter = 0
    for x, y in zip(test_data_x, test_data_y):
        y, = y
        if predict(x, target_distros) == y:
            correct_counter += 1
    total_accuracy += correct_counter / len(test_data_x)
print(f'total accuracy over {iterations} tries: {100 * total_accuracy/iterations:.2f}%.', '\n')


print('\n----------TEST SIZE----------')
test_sizes = np.linspace(0.05, 0.95, 20)
accuracy = []
for _test_size in test_sizes:
    iterations = 100
    total_accuracy = 0
    for _ in range(iterations):
        training_data_x, test_data_x, training_data_y, test_data_y = split_data(data_x, data_y, test_size=_test_size)
        target_distros = prep_distros_data(training_data_x, training_data_y)
        correct_counter = 0
        for x, y in zip(test_data_x, test_data_y):
            y, = y
            if predict(x, target_distros) == y:
                correct_counter += 1
        total_accuracy += correct_counter / len(test_data_x)
    accuracy.append(100 * total_accuracy/iterations)
plt.plot([100 * (1 - t) for t in test_sizes], accuracy)
plt.xlabel("Training set size [%]")
plt.ylabel("Avg. accuracy [%]")
plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

plt.savefig('results/test-size.png')
print('saved test size figure to results/test-size.png')


print('\n----------BASE MODELS----------')
baseline_accs = {
    'SVM': [],
    'MLP': [],
}

for _ in range(100):
    training_data_x, test_data_x, training_data_y, test_data_y = split_data(data_x, data_y, test_size=TEST_SIZE)

    svm = SVC()
    svm.fit(training_data_x, training_data_y.ravel())
    baseline_accs['SVM'].append(svm.score(test_data_x, test_data_y.ravel()))

    mlp = MLPClassifier(max_iter=1000, random_state=42)
    mlp.fit(training_data_x, training_data_y.ravel())
    baseline_accs['MLP'].append(mlp.score(test_data_x, test_data_y.ravel()))

for model_name, accs in baseline_accs.items():
    avg_acc = np.mean(accs)
    print(f'{model_name} avg accuracy: {avg_acc:.2%}')
