
import csv
import random
import time
import statistics

from functions import sphere, rastrigin
from genetic_algorithm import genetic_algorithm
from pso import particle_swarm_optimization
from simulated_annealing import simulated_annealing


DIMENSION = 10
RUNS = 5

FUNCTIONS = {
    "Sphere": (sphere, -5.12, 5.12),
    "Rastrigin": (rastrigin, -5.12, 5.12),
}

EXPERIMENTS = [
    # Genetic Algorithm: population size
    ("GA", "population_size", 20),
    ("GA", "population_size", 50),
    ("GA", "population_size", 100),

    # Genetic Algorithm: mutation probability
    ("GA", "mutation_probability", 0.01),
    ("GA", "mutation_probability", 0.1),
    ("GA", "mutation_probability", 0.3),

    # Particle Swarm Optimization: inertia weight
    ("PSO", "inertia_weight", 0.4),
    ("PSO", "inertia_weight", 0.7),
    ("PSO", "inertia_weight", 0.9),

    # Simulated Annealing: cooling rate
    ("SA", "cooling_rate", 0.90),
    ("SA", "cooling_rate", 0.95),
    ("SA", "cooling_rate", 0.99),
]


def run_algorithm(
    algorithm,
    parameter,
    value,
    objective,
    lower,
    upper
):
    if algorithm == "GA":
        settings = {
            "population_size": 50,
            "generations": 100,
            "crossover_probability": 0.9,
            "mutation_probability": 0.1,
            "mutation_strength": 0.5,
            "tournament_size": 3,
        }
        settings[parameter] = value

        return genetic_algorithm(
            objective,
            DIMENSION,
            lower,
            upper,
            **settings
        )[1]

    if algorithm == "PSO":
        settings = {
            "swarm_size": 50,
            "iterations": 100,
            "inertia_weight": 0.7,
            "cognitive_coefficient": 1.5,
            "social_coefficient": 1.5,
        }
        settings[parameter] = value

        return particle_swarm_optimization(
            objective,
            DIMENSION,
            lower,
            upper,
            **settings
        )[1]

    if algorithm == "SA":
        settings = {
            "initial_temperature": 100.0,
            "cooling_rate": 0.95,
            "iterations": 500,
            "mutation_strength": 0.5,
        }
        settings[parameter] = value

        return simulated_annealing(
            objective,
            DIMENSION,
            lower,
            upper,
            **settings
        )[1]


results = []

total = len(EXPERIMENTS) * len(FUNCTIONS) * RUNS
completed = 0

for algorithm, parameter, value in EXPERIMENTS:
    for function_name, (objective, lower, upper) in FUNCTIONS.items():
        scores = []
        times = []

        for run in range(RUNS):
            random.seed(
                1000 + completed * RUNS + run
            )

            start = time.perf_counter()

            score = run_algorithm(
                algorithm,
                parameter,
                value,
                objective,
                lower,
                upper
            )

            elapsed = time.perf_counter() - start

            scores.append(score)
            times.append(elapsed)

        completed += 1

        row = {
            "Algorithm": algorithm,
            "Parameter": parameter,
            "ParameterValue": value,
            "Function": function_name,
            "Dimension": DIMENSION,
            "Runs": RUNS,
            "Best": min(scores),
            "Worst": max(scores),
            "Mean": statistics.mean(scores),
            "StdDev": statistics.pstdev(scores),
            "MeanTimeSeconds": statistics.mean(times),
        }

        results.append(row)

        print(
            f"{algorithm} | {function_name} | "
            f"{parameter}={value} | "
            f"Mean={row['Mean']:.8f} | "
            f"Time={row['MeanTimeSeconds']:.4f}s"
        )

with open(
    "parameter_experiment_results.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\nExperiments completed!")
print("Results saved to parameter_experiment_results.csv")
