
import time
import random
import statistics
import csv

from functions import sphere, rastrigin, rosenbrock, ackley
from genetic_algorithm import genetic_algorithm
from pso import particle_swarm_optimization
from simulated_annealing import simulated_annealing


# Налаштування експерименту
DIMENSIONS = [2, 10, 30, 50]
RUNS = 5

TESTS = [
    ("Sphere", sphere, -5.12, 5.12),
    ("Rastrigin", rastrigin, -5.12, 5.12),
    ("Rosenbrock", rosenbrock, -5.0, 10.0),
    ("Ackley", ackley, -32.768, 32.768)
]


def run_algorithm(algorithm_name, function, dimension,
                  lower_bound, upper_bound):
    evaluation_count = 0

    def counted_function(solution):
        nonlocal evaluation_count
        evaluation_count += 1
        return function(solution)

    start_time = time.perf_counter()

    if algorithm_name == "GA":
        _, best_value, _ = genetic_algorithm(
            objective_function=counted_function,
            dimension=dimension,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            population_size=50,
            generations=100,
            crossover_probability=0.9,
            mutation_probability=0.1,
            mutation_strength=0.5,
            tournament_size=3
        )

    elif algorithm_name == "PSO":
        _, best_value, _ = particle_swarm_optimization(
            objective_function=counted_function,
            dimension=dimension,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            swarm_size=50,
            iterations=100,
            inertia_weight=0.7,
            cognitive_coefficient=1.5,
            social_coefficient=1.5
        )

    elif algorithm_name == "SA":
        _, best_value, _ = simulated_annealing(
            objective_function=counted_function,
            dimension=dimension,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            initial_temperature=100.0,
            cooling_rate=0.95,
            iterations=500,
            mutation_strength=0.5
        )

    else:
        raise ValueError(f"Невідомий алгоритм: {algorithm_name}")

    elapsed_time = time.perf_counter() - start_time

    return best_value, elapsed_time, evaluation_count


def run_experiments():
    algorithms = ["GA", "PSO", "SA"]
    results = []

    for function_name, function, lower_bound, upper_bound in TESTS:
        for dimension in DIMENSIONS:
            for algorithm_name in algorithms:
                values = []
                times = []
                evaluations = []

                print(
                    f"{function_name} | D={dimension} | "
                    f"{algorithm_name}"
                )

                for run in range(RUNS):
                    # Робимо запуски відтворюваними
                    random.seed(1000 + run)

                    best_value, elapsed_time, evaluation_count = (
                        run_algorithm(
                            algorithm_name,
                            function,
                            dimension,
                            lower_bound,
                            upper_bound
                        )
                    )

                    values.append(best_value)
                    times.append(elapsed_time)
                    evaluations.append(evaluation_count)

                row = {
                    "Function": function_name,
                    "Dimension": dimension,
                    "Algorithm": algorithm_name,
                    "Runs": RUNS,
                    "Best": min(values),
                    "Worst": max(values),
                    "Mean": statistics.mean(values),
                    "StdDev": statistics.stdev(values),
                    "MeanTimeSeconds": statistics.mean(times),
                    "MeanEvaluations": statistics.mean(evaluations)
                }

                results.append(row)

                print(
                    f"  Best: {row['Best']:.10f}\n"
                    f"  Worst: {row['Worst']:.10f}\n"
                    f"  Mean: {row['Mean']:.10f}\n"
                    f"  StdDev: {row['StdDev']:.10f}\n"
                    f"  Mean time: "
                    f"{row['MeanTimeSeconds']:.6f} s\n"
                    f"  Mean evaluations: "
                    f"{row['MeanEvaluations']:.0f}\n"
                )

    return results


def save_results_to_csv(
    results, filename="experiment_results.csv"
):
    if not results:
        print("Немає результатів для збереження.")
        return

    fieldnames = list(results[0].keys())

    with open(filename, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nРезультати збережено у файл: {filename}")


if __name__ == "__main__":
    results = run_experiments()
    save_results_to_csv(results)
