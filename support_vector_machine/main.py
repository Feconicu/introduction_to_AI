
import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
from ucimlrepo import fetch_ucirepo 
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from kernels import linear_kernel, polynomial_kernel
from svm import solve_svm_dual_problem, predict
from utils import _get_accuracy

os.makedirs("results", exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--polynomial-deg", action="store_true", help="Generate polynomial degree graph")
parser.add_argument("--polynomial-coef", action="store_true", help="Generate polynomial coefficient 0 graph")
parser.add_argument("--C", action="store_true", help="Generate regularization parameter graph")
parser.add_argument("--compare", action="store_true", help="Compare SVM implementation to DummyClassifier and LogisticRegresion")
args = parser.parse_args()


QUALITY_THRESHOLD = 6
DEFAULT_C = 10
DEFAULT_POLYNOMIAL_KERNEL_DEGREE = 4
DEFAULT_POLYNOMIAL_KERNEL_COEF_0 = 2
TEST_SIZE = 0.4


wine_quality = fetch_ucirepo(id=186)

data_x = MinMaxScaler().fit_transform(wine_quality.data.features)
data_y = np.array([1.0 if q > QUALITY_THRESHOLD else -1.0 for q in wine_quality.data.targets.quality])

training_data_x, test_data_x, training_data_y, test_data_y = train_test_split(data_x, data_y, test_size=TEST_SIZE)

polynomial_degree_cases = [(no, lambda x1, x2, degree=no: polynomial_kernel(x1, x2, degree=degree)) for no in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]]
polynomial_coef0_cases = [(no, lambda x1, x2, coef=no: polynomial_kernel(x1, x2, coef0=coef)) for no in [0, 0.1, 0.5, 1, 2, 5, 10]]
C_cases = [0.01, 0.1, 1, 10, 100, 200, 500, 1000]

polynomial_degree_results = {}
polynomial_coef0_results = {}
C_results = {}

if args.polynomial_deg:
    for name, kernel in polynomial_degree_cases:
        alpha, b = solve_svm_dual_problem(training_data_x, training_data_y, C=DEFAULT_C, kernel=kernel)
        predictions = predict(training_data_x, training_data_y, alpha, b, test_data_x, kernel)
        polynomial_degree_results[name] = _get_accuracy(test_data_y, predictions) * 100
    x_axis, y_axis = zip(*polynomial_degree_results.items())
    plt.xlabel('degree')
    plt.ylabel('accuracy [%]')
    plt.plot(x_axis, y_axis, label='Prediction accuracy of polynomial degree')
    plt.legend()
    plt.savefig('results/polynomial-kernel-degree.png')
    plt.clf()

if args.polynomial_coef:
    for name, kernel in polynomial_coef0_cases:
        alpha, b = solve_svm_dual_problem(training_data_x, training_data_y, C=DEFAULT_C, kernel=kernel)
        predictions = predict(training_data_x, training_data_y, alpha, b, test_data_x, kernel)
        polynomial_coef0_results[name] = _get_accuracy(test_data_y, predictions) * 100
    x_axis, y_axis = zip(*polynomial_coef0_results.items())
    plt.xlabel('coef0')
    plt.ylabel('accuracy [%]')
    plt.plot(x_axis, y_axis, label='Prediction accuracy of polynomial coefficient 0')
    plt.legend()
    plt.savefig('results/polynomial-kernel-coef0.png')
    plt.clf()

if args.C:
    for c in C_cases:
        _c_results = {}
        for kernel in [linear_kernel, lambda x1, x2: polynomial_kernel(x1, x2, degree=DEFAULT_POLYNOMIAL_KERNEL_DEGREE, coef0=DEFAULT_POLYNOMIAL_KERNEL_COEF_0)]:
            alpha, b = solve_svm_dual_problem(training_data_x, training_data_y, C=c, kernel=kernel)
            predictions = predict(training_data_x, training_data_y, alpha, b, test_data_x, kernel)
            _c_results['linear' if kernel is linear_kernel else 'polynomial'] = _get_accuracy(test_data_y, predictions) * 100
        C_results[c] = (_c_results.get('linear'), _c_results.get('polynomial'))
    x_axis, y_axis = zip(*C_results.items())
    y_axis_linear, y_axis_polynomial = zip(*y_axis)
    plt.xlabel('C factor')
    plt.ylabel('accuracy [%]')
    plt.plot(x_axis, y_axis_linear, label='linear kernel', marker='o')
    plt.plot(x_axis, y_axis_polynomial, label='polynomial kernel', marker='o')
    plt.legend()
    plt.savefig('results/C.png')
    plt.clf()


if args.compare:
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(training_data_x, training_data_y)
    dummy_result = accuracy_score(test_data_y, dummy.predict(test_data_x)) * 100

    logistic_reg = LogisticRegression()
    logistic_reg.fit(training_data_x, training_data_y)
    logistic_reg_result = accuracy_score(test_data_y, logistic_reg.predict(test_data_x)) * 100

    svm_results = {}
    for kernel in [linear_kernel, lambda x1, x2: polynomial_kernel(x1, x2, degree=DEFAULT_POLYNOMIAL_KERNEL_DEGREE, coef0=DEFAULT_POLYNOMIAL_KERNEL_COEF_0)]:
        alpha, b = solve_svm_dual_problem(training_data_x, training_data_y, C=DEFAULT_C, kernel=kernel)
        predictions = predict(training_data_x, training_data_y, alpha, b, test_data_x, kernel)
        svm_results['linear' if kernel is linear_kernel else 'polynomial'] = _get_accuracy(test_data_y, predictions) * 100

    labels = ("Dummy", "Logistic Regression", "linear kernel SVM", "polynomial kernel SVM")
    accuracies = (
        dummy_result,
        logistic_reg_result,
        svm_results.get('linear', 0),
        svm_results.get('polynomial', 0),
    )

    plt.figure(figsize=(8, 6))
    bars = plt.bar(labels, accuracies, color=["gray", "blue", "orange", "green"])
    plt.ylim(0, 100)
    plt.ylabel("Accuracy [%]")
    plt.title("Prediction accuracy comparasion")

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, height + 1, f"{height:.2f}", ha='center')

    plt.tight_layout()
    plt.savefig('results/compare-models.png')
