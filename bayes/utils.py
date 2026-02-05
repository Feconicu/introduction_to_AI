
import numpy as np
from scipy.stats import norm
from sklearn.model_selection import train_test_split


class TARGETS:
    IRIS_SETOSA = 'Iris-setosa'
    IRIS_VIRGINICA = 'Iris-virginica'
    IRIS_VERSICOLOUR = 'Iris-versicolor'


def predict(x, target_distro):
    classified_target = ('', -np.inf)
    for target, params in target_distro.items():
        prior, avg, std = params
        prediction_value = np.log(prior)
        for idx in range(len(avg)):
            prediction_value += norm.logpdf(x[idx], loc=avg[idx], scale=max(std[idx], 1e-6))
        _, _class_prediction_value = classified_target
        if prediction_value > _class_prediction_value:
            classified_target = (target, prediction_value)
    name, _ = classified_target
    return name


def prep_distros_data(training_data_x, training_data_y):
    target_seperated = {
    TARGETS.IRIS_SETOSA: [],
    TARGETS.IRIS_VERSICOLOUR: [],
    TARGETS.IRIS_VIRGINICA: [],
    }

    target_distros = {
        TARGETS.IRIS_SETOSA: [],
        TARGETS.IRIS_VERSICOLOUR: [],
        TARGETS.IRIS_VIRGINICA: [],
    }

    for x, y in zip(training_data_x, training_data_y):
        y, = y
        target_seperated[y].append(x)

    for target, data in target_seperated.items():
        _np_array = np.array(data)
        target_distros[target] = (len(data)/len(training_data_x), np.mean(_np_array, axis=0), np.std(_np_array, axis=0, ddof=0))
    return target_distros

def split_data(data_x, data_y, test_size=0.2):
    all_classes = np.unique(data_y)
    if len(data_y) * (1 - test_size) < len(all_classes):
        raise ValueError(f'It`s impossible to pick at least one training case for each target class with test_size={test_size}.')
    while True:
        training_data_x, test_data_x, training_data_y, test_data_y = train_test_split(data_x, data_y, test_size=test_size)
        if all(label in np.unique(training_data_y) for label in all_classes):
            return training_data_x, test_data_x, training_data_y, test_data_y

