from functions import sphere, rastrigin, rosenbrock, ackley
from pso import particle_swarm_optimization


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

    best_solution, best_value, history = particle_swarm_optimization(
        objective_function=function,
        dimension=2,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        swarm_size=50,
        iterations=100,
        inertia_weight=0.7,
        cognitive_coefficient=1.5,
        social_coefficient=1.5
    )

    print("Best solution:", best_solution)
    print(f"Best value: {best_value:.10f}")

    print("Convergence:")
    print(f"Iteration 0:   {history[0]:.10f}")
    print(f"Iteration 10:  {history[10]:.10f}")
    print(f"Iteration 25:  {history[25]:.10f}")
    print(f"Iteration 50:  {history[50]:.10f}")
    print(f"Iteration 100: {history[100]:.10f}")