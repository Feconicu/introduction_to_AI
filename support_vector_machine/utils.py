
import numpy as np


def _get_accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def _calculate_primal_from_dual(alpha, X, y, tolerance=1e-5, C=1.0):
    """ Additional function - getting primal solution is not required
    """
    alpha_y = alpha * y
    _X = np.array([alpha_y[idx] * wine for idx, wine in enumerate(X)])
    w = np.sum(_X, axis=0)

    support_indices = np.where((alpha > tolerance) & (alpha < C - tolerance))[0]
    b_values = y[support_indices] - np.dot(X[support_indices], w)
    return (w, np.mean(b_values))
