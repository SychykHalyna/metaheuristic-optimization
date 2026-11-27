
from functions import sphere, rastrigin, rosenbrock, ackley
from simulated_annealing import simulated_annealing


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

    best_solution, best_value, history = simulated_annealing(
        objective_function=function,
        dimension=2,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
initial_temperature=100.0,
cooling_rate=0.99,
iterations=2000,
mutation_strength=0.5
    )

    print("Best solution:", best_solution)
    print(f"Best value: {best_value:.10f}")

    print("Convergence:")
    for i in [0, 10, 25, 50, 100, 250, 500, 1000, 1500, 2000]:
        print(f"Iteration {i}: {history[i]:.10f}")