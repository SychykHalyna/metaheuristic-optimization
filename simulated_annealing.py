
import math
import random


def simulated_annealing(
    objective_function,
    dimension,
    lower_bound,
    upper_bound,
    initial_temperature=100.0,
    cooling_rate=0.95,
    iterations=500,
    mutation_strength=0.5,
    callback=None
):
    """
    Runs Simulated Annealing for continuous optimization.

    Returns:
    - best solution;
    - best objective function value;
    - convergence history.
    """

    current_solution = [
        random.uniform(lower_bound, upper_bound)
        for _ in range(dimension)
    ]

    current_value = objective_function(current_solution)

    best_solution = current_solution.copy()
    best_value = current_value

    temperature = initial_temperature
    history = [best_value]

    # Save the initial state for visualization
    if callback is not None:
        callback(
            0,
            [current_solution.copy()],
            best_solution.copy(),
            best_value
        )

    for iteration in range(iterations):
        candidate = current_solution.copy()

        for i in range(dimension):
            candidate[i] += random.gauss(0, mutation_strength)
            candidate[i] = max(
                lower_bound,
                min(upper_bound, candidate[i])
            )

        candidate_value = objective_function(candidate)
        delta = candidate_value - current_value

        if delta < 0:
            accept = True
        elif temperature > 0:
            probability = math.exp(-delta / temperature)
            accept = random.random() < probability
        else:
            accept = False

        if accept:
            current_solution = candidate
            current_value = candidate_value

        if current_value < best_value:
            best_solution = current_solution.copy()
            best_value = current_value

        history.append(best_value)
        temperature *= cooling_rate

        # Save the current state for visualization
        if callback is not None:
            callback(
                iteration + 1,
                [current_solution.copy()],
                best_solution.copy(),
                best_value
            )

    return best_solution, best_value, history
