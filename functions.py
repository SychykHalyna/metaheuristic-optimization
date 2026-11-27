import math
def rastrigin(x):
    """
    Rastrigin function.

    Global minimum:
    f(x) = 0 when x = (0, 0, ..., 0)
    """
    n = len(x)

    return 10 * n + sum(
        xi ** 2 - 10 * math.cos(2 * math.pi * xi)
        for xi in x
    )
def sphere(x):
    """
    Sphere function.

    Global minimum:
    f(x) = 0 when x = (0, 0, ..., 0)
    """
    return sum(xi ** 2 for xi in x)
def rosenbrock(x):
    """
    Rosenbrock function.

    Global minimum:
    f(x) = 0 when x = (1, 1, ..., 1)
    """
    return sum(
        100 * (x[i + 1] - x[i] ** 2) ** 2
        + (1 - x[i]) ** 2
        for i in range(len(x) - 1)
    )
def ackley(x):
    """
    Ackley function.

    Global minimum:
    f(x) = 0 when x = (0, 0, ..., 0)
    """
    n = len(x)

    sum_squares = sum(xi ** 2 for xi in x)
    sum_cos = sum(math.cos(2 * math.pi * xi) for xi in x)

    term1 = -20 * math.exp(-0.2 * math.sqrt(sum_squares / n))
    term2 = -math.exp(sum_cos / n)

    return term1 + term2 + 20 + math.e