from functions import sphere
from pso import particle_swarm_optimization


best_solution, best_value, history = particle_swarm_optimization(
    objective_function=sphere,
    dimension=2,
    lower_bound=-5.12,
    upper_bound=5.12,
    swarm_size=50,
    iterations=100,
    inertia_weight=0.7,
    cognitive_coefficient=1.5,
    social_coefficient=1.5
)

print("=" * 50)
print("FULL PSO TEST - SPHERE")
print("=" * 50)

print("\nFinal result:")
print("Best solution:", best_solution)
print(f"Best value: {best_value:.10f}")

print("\nConvergence:")
print(f"Iteration 0:   {history[0]:.10f}")
print(f"Iteration 10:  {history[10]:.10f}")
print(f"Iteration 25:  {history[25]:.10f}")
print(f"Iteration 50:  {history[50]:.10f}")
print(f"Iteration 100: {history[100]:.10f}")