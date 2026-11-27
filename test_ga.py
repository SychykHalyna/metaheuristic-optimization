from functions import sphere, rastrigin, rosenbrock, ackley
from genetic_algorithm import genetic_algorithm


tests = [
    ("Sphere", sphere, -5.12, 5.12),
    ("Rastrigin", rastrigin, -5.12, 5.12),
    ("Rosenbrock", rosenbrock, -5.0, 10.0),
    ("Ackley", ackley, -32.768, 32.768)
]


for name, function, lower_bound, upper_bound in tests:
    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    best_solution, best_value, history = genetic_algorithm(
        objective_function=function,
        dimension=2,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        population_size=50,
        generations=100,
        crossover_probability=0.9,
        mutation_probability=0.1,
        mutation_strength=0.5,
        tournament_size=3
    )

    print("Best solution:", best_solution)
    print(f"Best value: {best_value:.10f}")

    print("Convergence:")
    print(f"Generation 0:   {history[0]:.10f}")
    print(f"Generation 10:  {history[10]:.10f}")
    print(f"Generation 25:  {history[25]:.10f}")
    print(f"Generation 50:  {history[50]:.10f}")
    print(f"Generation 100: {history[100]:.10f}")