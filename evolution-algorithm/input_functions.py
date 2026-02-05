
import autograd.numpy as np

from cec2017.functions import f3, f19


sqrt = np.sqrt
exp = np.exp
cos = np.cos
pi = np.pi


def cec_2017_f3(*args):
    return f3([args])[0]


def cec_2017_f19(*args):
    return f19([args])[0]


def quadratic_function(*args):
    return sum(map(lambda x: x**2, args))


def rosenbrock_function(*args):
    return sum([100*(args[i+1]-args[i]**2)**2 + (args[i]-1)**2 for i in range(len(args)-1)])


def ackley_function(*args):
    result = -20*exp(-0.2*sqrt((1.0/len(args))*sum([x**2 for x in args]))) - exp((1.0/len(args))*sum([cos(2*pi*x) for x in args])) + 20 + exp(1)
    return result
