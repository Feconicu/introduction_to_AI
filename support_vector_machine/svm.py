
import numpy as np
from cvxopt import matrix, solvers

from kernels import linear_kernel


def _get_gram_matrix(X_data, y, kernel):
    size = len(X_data)
    gram_matrix = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            gram_matrix[i, j] = y[i] * y[j] * kernel(X_data[i], X_data[j])
    return gram_matrix


def _get_b(alpha, training_data_X, training_data_y, C, kernel, tolerance=1e-5):
    support_indices = np.where((alpha > tolerance) & (alpha < C - tolerance))[0]
    b_values = []
    for sup_ind_idx in support_indices:
        _sum = 0
        for j in range(len(training_data_X)):
            if alpha[j] > tolerance:
                _sum += alpha[j] * training_data_y[j] * kernel(training_data_X[j], training_data_X[sup_ind_idx])
        b_values.append(training_data_y[sup_ind_idx] - _sum)
    return np.mean(b_values)


def solve_svm_dual_problem(training_data_X, training_data_y, C=1.0, kernel=linear_kernel):
    size = len(training_data_y)

    P = matrix(_get_gram_matrix(training_data_X, training_data_y, kernel=kernel))
    q = matrix(-np.ones(size))
    G = matrix(np.vstack((-np.eye(size), np.eye(size))))
    h = matrix(np.hstack((np.zeros(size), np.ones(size) * C)))
    A = matrix(training_data_y.reshape(1, -1).astype('double'))
    b = matrix(0.0)

    solvers.options['show_progress'] = False
    solution = solvers.qp(P, q, G, h, A, b)
    optimal_alpha = np.ravel(solution['x'])
    return optimal_alpha, _get_b(optimal_alpha, training_data_X, training_data_y, C, kernel)


def predict(X_train, y_train, alpha, b, X_tests, kernel, tolerance=1e-5):
    result = []
    for to_predict_x in X_tests:
        _sum = 0
        for idx in np.where(alpha > tolerance)[0]:
            _sum += alpha[idx] * y_train[idx] * kernel(X_train[idx], to_predict_x)
        result.append(1.0 if _sum + b >= 0 else -1.0)
    return np.array(result)
