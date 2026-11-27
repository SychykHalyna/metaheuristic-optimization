import random


def create_individual(dimension, lower_bound, upper_bound):
    """
    Creates one random individual.

    Each individual is represented as a vector
    of real numbers.
    """
    return [
        random.uniform(lower_bound, upper_bound)
        for _ in range(dimension)
    ]


def create_population(
    population_size,
    dimension,
    lower_bound,
    upper_bound
):
    """
    Creates the initial population.
    """
    return [
        create_individual(
            dimension,
            lower_bound,
            upper_bound
        )
        for _ in range(population_size)
    ]
def evaluate_population(population, objective_function):
    """
    Evaluates all individuals in the population.

    Returns a list of pairs:
    (individual, objective function value)
    """
    return [
        (individual, objective_function(individual))
        for individual in population
    ]
def get_best_individual(evaluated_population):
    """
    Returns the individual with the smallest
    objective function value.
    """
    return min(
        evaluated_population,
        key=lambda item: item[1]
    )
def tournament_selection(
    evaluated_population,
    tournament_size=3
):
    """
    Selects one parent using tournament selection.
    """
    participants = random.sample(
        evaluated_population,
        tournament_size
    )

    winner = min(
        participants,
        key=lambda item: item[1]
    )

    return winner[0]
def crossover(parent1, parent2, crossover_probability=0.9):
    """
    Creates a child using arithmetic crossover.

    With the specified probability, the child is
    created as a weighted combination of two parents.
    """
    if random.random() > crossover_probability:
        return parent1.copy()

    alpha = random.random()

    child = [
        alpha * x1 + (1 - alpha) * x2
        for x1, x2 in zip(parent1, parent2)
    ]

    return child

def mutate(
    individual,
    mutation_probability,
    mutation_strength,
    lower_bound,
    upper_bound
):
    """
    Mutates an individual using Gaussian mutation.

    Each coordinate is mutated independently
    with the specified probability.
    """
    mutated = individual.copy()

    for i in range(len(mutated)):
        if random.random() < mutation_probability:
            mutated[i] += random.gauss(
                0,
                mutation_strength
            )

            mutated[i] = max(
                lower_bound,
                min(upper_bound, mutated[i])
            )

    return mutated

def genetic_algorithm(
    objective_function,
    dimension,
    lower_bound,
    upper_bound,
    population_size=50,
    generations=100,
    crossover_probability=0.9,
    mutation_probability=0.1,
    mutation_strength=0.5,
    tournament_size=3,
    callback=None
):
    """
    Runs the complete Genetic Algorithm.

    Returns:
    - best solution;
    - best objective function value;
    - convergence history.
    """

    population = create_population(
        population_size,
        dimension,
        lower_bound,
        upper_bound
    )

    history = []

    for generation in range(generations):
        evaluated_population = evaluate_population(
            population,
            objective_function
        )

        best_individual, best_value = get_best_individual(
            evaluated_population
        )

        history.append(best_value)
        if callback is not None:
            callback(
                generation,
                [individual.copy() for individual in population],
                best_individual.copy(),
                best_value
            )
        new_population = [
            best_individual.copy()
        ]

        while len(new_population) < population_size:
            parent1 = tournament_selection(
                evaluated_population,
                tournament_size
            )

            parent2 = tournament_selection(
                evaluated_population,
                tournament_size
            )

            child = crossover(
                parent1,
                parent2,
                crossover_probability
            )

            child = mutate(
                child,
                mutation_probability,
                mutation_strength,
                lower_bound,
                upper_bound
            )

            new_population.append(child)

        population = new_population

    evaluated_population = evaluate_population(
        population,
        objective_function
    )

    best_individual, best_value = get_best_individual(
        evaluated_population
    )

    history.append(best_value)
    if callback is not None:
        callback(
            generations,
            [individual.copy() for individual in population],
            best_individual.copy(),
            best_value
        )
    return best_individual, best_value, history