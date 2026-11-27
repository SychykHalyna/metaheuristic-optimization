from functions import sphere
from pso import (
    create_swarm,
    evaluate_swarm,
    update_particle,
    update_swarm
)
swarm = create_swarm(
    swarm_size=5,
    dimension=2,
    lower_bound=-5,
    upper_bound=5
)

print("Initial PSO swarm:")

for i, particle in enumerate(swarm, start=1):
    print(f"\nParticle {i}")
    print("Position:", particle["position"])
    print("Velocity:", particle["velocity"])
    print("Best position:", particle["best_position"])
    print("Best value:", particle["best_value"])

    global_best_position, global_best_value = evaluate_swarm(
    swarm,
    sphere
)

print("\n" + "=" * 50)
print("SWARM EVALUATION")
print("=" * 50)

for i, particle in enumerate(swarm, start=1):
    print(f"\nParticle {i}")
    print("Position:", particle["position"])
    print("Personal best:", particle["best_position"])
    print(f"Personal best value: {particle['best_value']:.6f}")

print("\nGlobal best:")
print("Position:", global_best_position)
print(f"Value: {global_best_value:.6f}")

print("\n" + "=" * 50)
print("PARTICLE MOVEMENT TEST")
print("=" * 50)

particle = swarm[0]

print("\nBefore movement:")
print("Position:", particle["position"])
print("Velocity:", particle["velocity"])
print("Personal best:", particle["best_position"])
print("Global best:", global_best_position)

update_particle(
    particle=particle,
    global_best_position=global_best_position,
    inertia_weight=0.7,
    cognitive_coefficient=1.5,
    social_coefficient=1.5,
    lower_bound=-5,
    upper_bound=5
)

print("\nAfter movement:")
print("Position:", particle["position"])
print("Velocity:", particle["velocity"])
print("Sphere value:", sphere(particle["position"]))

print("\n" + "=" * 50)
print("FULL SWARM MOVEMENT")
print("=" * 50)

update_swarm(
    swarm=swarm,
    global_best_position=global_best_position,
    inertia_weight=0.7,
    cognitive_coefficient=1.5,
    social_coefficient=1.5,
    lower_bound=-5,
    upper_bound=5
)

new_global_best_position, new_global_best_value = evaluate_swarm(
    swarm,
    sphere
)

for i, particle in enumerate(swarm, start=1):
    print(f"\nParticle {i}")
    print("Position:", particle["position"])
    print(f"Current value: {sphere(particle['position']):.6f}")
    print(f"Personal best value: {particle['best_value']:.6f}")

print("\nPrevious global best:")
print("Position:", global_best_position)
print(f"Value: {global_best_value:.6f}")

print("\nNew global best:")
print("Position:", new_global_best_position)
print(f"Value: {new_global_best_value:.6f}")