import random
def particle_swarm_optimization(
    objective_function,
    dimension,
    lower_bound,
    upper_bound,
    swarm_size=50,
    iterations=100,
    inertia_weight=0.7,
    cognitive_coefficient=1.5,
    social_coefficient=1.5,
    callback=None
):
    """
    Runs the complete Particle Swarm Optimization algorithm.

    Returns:
    - best solution;
    - best objective function value;
    - convergence history.
    """

    swarm = create_swarm(
        swarm_size,
        dimension,
        lower_bound,
        upper_bound
    )

    global_best_position, global_best_value = evaluate_swarm(
        swarm,
        objective_function
    )

    history = [global_best_value]
    if callback is not None:
        callback(
            0,
            [particle["position"].copy() for particle in swarm],
            global_best_position.copy(),
            global_best_value
        )    
    for iteration in range(iterations):
        update_swarm(
            swarm,
            global_best_position,
            inertia_weight,
            cognitive_coefficient,
            social_coefficient,
            lower_bound,
            upper_bound
        )

        current_best_position, current_best_value = evaluate_swarm(
            swarm,
            objective_function
        )

        if current_best_value < global_best_value:
            global_best_value = current_best_value
            global_best_position = current_best_position.copy()

        history.append(global_best_value)
        if callback is not None:
            callback(
                iteration + 1,
                [particle["position"].copy() for particle in swarm],
                global_best_position.copy(),
                global_best_value
            )
    return global_best_position, global_best_value, history

def create_particle(
    dimension,
    lower_bound,
    upper_bound
):
    """
    Creates one particle for PSO.
    """

    position = [
        random.uniform(lower_bound, upper_bound)
        for _ in range(dimension)
    ]

    velocity_range = upper_bound - lower_bound

    velocity = [
        random.uniform(
            -velocity_range,
            velocity_range
        )
        for _ in range(dimension)
    ]

    return {
        "position": position,
        "velocity": velocity,
        "best_position": position.copy(),
        "best_value": None
    }

def create_swarm(
    swarm_size,
    dimension,
    lower_bound,
    upper_bound
):
    """
    Creates the initial swarm of particles.
    """
    return [
        create_particle(
            dimension,
            lower_bound,
            upper_bound
        )
        for _ in range(swarm_size)
    ]
def evaluate_swarm(swarm, objective_function):
    """
    Evaluates all particles and updates
    their personal best positions.

    Returns the global best position
    and its objective function value.
    """
    global_best_position = None
    global_best_value = float("inf")

    for particle in swarm:
        current_value = objective_function(
            particle["position"]
        )

        if (
            particle["best_value"] is None
            or current_value < particle["best_value"]
        ):
            particle["best_value"] = current_value
            particle["best_position"] = (
                particle["position"].copy()
            )

        if particle["best_value"] < global_best_value:
            global_best_value = particle["best_value"]
            global_best_position = (
                particle["best_position"].copy()
            )

    return global_best_position, global_best_value
def update_swarm(
    swarm,
    global_best_position,
    inertia_weight,
    cognitive_coefficient,
    social_coefficient,
    lower_bound,
    upper_bound
):
    """
    Updates all particles in the swarm.
    """

    for particle in swarm:
        update_particle(
            particle,
            global_best_position,
            inertia_weight,
            cognitive_coefficient,
            social_coefficient,
            lower_bound,
            upper_bound
        )

        
def update_particle(
    particle,
    global_best_position,
    inertia_weight,
    cognitive_coefficient,
    social_coefficient,
    lower_bound,
    upper_bound
):
    """
    Updates particle velocity and position
    according to the PSO equations.
    """

    for i in range(len(particle["position"])):
        r1 = random.random()
        r2 = random.random()

        cognitive_component = (
            cognitive_coefficient
            * r1
            * (
                particle["best_position"][i]
                - particle["position"][i]
            )
        )

        social_component = (
            social_coefficient
            * r2
            * (
                global_best_position[i]
                - particle["position"][i]
            )
        )

        particle["velocity"][i] = (
            inertia_weight * particle["velocity"][i]
            + cognitive_component
            + social_component
        )

        particle["position"][i] += particle["velocity"][i]

        particle["position"][i] = max(
            lower_bound,
            min(
                upper_bound,
                particle["position"][i]
            )
        )
        



        