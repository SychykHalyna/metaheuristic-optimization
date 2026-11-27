import csv
import json
import random

from functions import sphere, rastrigin, rosenbrock, ackley


FUNCTIONS = {
    "Sphere": (sphere, -5.12, 5.12, 0.0),
    "Rastrigin": (rastrigin, -5.12, 5.12, 0.0),
    "Rosenbrock": (rosenbrock, -5.0, 10.0, 1.0),
    "Ackley": (ackley, -32.768, 32.768, 0.0)
}

DIMENSIONS = [2, 10, 30, 50]
SAMPLES = 100
SEED = 1000


def generate_test_data(
    filename="generated_test_data.csv"
):
    rng = random.Random(SEED)
    rows = []

    for name, config in FUNCTIONS.items():
        function, lower, upper, minimum = config

        for dimension in DIMENSIONS:

            # Generate reproducible random vectors
            for _ in range(SAMPLES):
                vector = [
                    rng.uniform(lower, upper)
                    for _ in range(dimension)
                ]

                rows.append([
                    name,
                    dimension,
                    "random",
                    json.dumps(vector),
                    function(vector),
                    SEED
                ])

            # Add minimum and boundary points
            control_points = {
                "global_minimum": [minimum] * dimension,
                "lower_boundary": [lower] * dimension,
                "upper_boundary": [upper] * dimension
            }

            for point_type, vector in control_points.items():
                rows.append([
                    name,
                    dimension,
                    point_type,
                    json.dumps(vector),
                    function(vector),
                    SEED
                ])

    # Export generated data to CSV
    with open(
        filename, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "function",
            "dimension",
            "point_type",
            "vector",
            "function_value",
            "seed"
        ])

        writer.writerows(rows)

    print(f"Generated {len(rows)} test records.")
    print(f"Saved to: {filename}")


if __name__ == "__main__":
    generate_test_data()