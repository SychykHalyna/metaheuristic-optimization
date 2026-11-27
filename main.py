from functions import sphere, rastrigin, rosenbrock, ackley
from genetic_algorithm import (
    create_population,
    evaluate_population,
    get_best_individual,
    tournament_selection,
    crossover,
    mutate,
    genetic_algorithm
)

x1 = [0, 0]
x2 = [1, 2]
x3 = [-1, 2, -3]

print("Sphere tests:")
print("f([0, 0]) =", sphere(x1))
print("f([1, 2]) =", sphere(x2))
print("f([-1, 2, -3]) =", sphere(x3))

print("\nRastrigin tests:")
print("f([0, 0]) =", rastrigin([0, 0]))
print("f([1, 1]) =", rastrigin([1, 1]))

print("\nRosenbrock tests:")
print("f([1, 1]) =", rosenbrock([1, 1]))
print("f([0, 0]) =", rosenbrock([0, 0]))

print("\nAckley tests:")
print("f([0, 0]) =", ackley([0, 0]))
print("f([1, 1]) =", ackley([1, 1]))

print("\nGenetic Algorithm - Initial Population:")

population = create_population(
    population_size=5,
    dimension=2,
    lower_bound=-5,
    upper_bound=5
)

for i, individual in enumerate(population, start=1):
    print(f"Individual {i}: {individual}")

evaluated_population = evaluate_population(
    population,
    sphere
)

print("\nPopulation evaluation using Sphere:")

for i, (individual, value) in enumerate(
    evaluated_population,
    start=1
):
    print(
        f"Individual {i}: "
        f"f(x) = {value:.6f}"
    )

best_individual, best_value = get_best_individual(
    evaluated_population
)

print("\nBest individual:")
print("x =", best_individual)
print(f"f(x) = {best_value:.6f}")

print("\nTournament Selection:")

parent1 = tournament_selection(
    evaluated_population,
    tournament_size=3
)

parent2 = tournament_selection(
    evaluated_population,
    tournament_size=3
)

print("Parent 1:", parent1)
print("Parent 2:", parent2)

print("Parent 1 f(x) =", sphere(parent1))
print("Parent 2 f(x) =", sphere(parent2))

print("\nCrossover:")

child = crossover(
    parent1,
    parent2,
    crossover_probability=1.0
)

print("Parent 1:", parent1)
print("Parent 2:", parent2)
print("Child:", child)
print("Child f(x) =", sphere(child))

print("\nMutation:")

mutated_child = mutate(
    child,
    mutation_probability=1.0,
    mutation_strength=0.5,
    lower_bound=-5,
    upper_bound=5
)

print("Before mutation:", child)
print("After mutation:", mutated_child)
print("Before mutation f(x) =", sphere(child))
print("After mutation f(x) =", sphere(mutated_child))

print("\n" + "=" * 50)
print("FULL GENETIC ALGORITHM TEST - SPHERE")
print("=" * 50)

best_solution, best_value, history = genetic_algorithm(
    objective_function=sphere,
    dimension=2,
    lower_bound=-5.12,
    upper_bound=5.12,
    population_size=50,
    generations=100,
    crossover_probability=0.9,
    mutation_probability=0.1,
    mutation_strength=0.5,
    tournament_size=3
)

print("\nFinal result:")
print("Best solution:", best_solution)
print(f"Best value: {best_value:.10f}")

print("\nConvergence:")
print(f"Generation 0:   {history[0]:.10f}")
print(f"Generation 10:  {history[10]:.10f}")
print(f"Generation 25:  {history[25]:.10f}")
print(f"Generation 50:  {history[50]:.10f}")
print(f"Generation 100: {history[100]:.10f}")