
import math
import random
import unittest

from functions import sphere, rastrigin, rosenbrock, ackley
from genetic_algorithm import genetic_algorithm, mutate
from pso import particle_swarm_optimization
from simulated_annealing import simulated_annealing


class TestBenchmarkFunctions(unittest.TestCase):

    def test_sphere(self):
        self.assertAlmostEqual(sphere([1, 2, 3]), 14)

    def test_rastrigin(self):
        self.assertAlmostEqual(rastrigin([1, 1]), 2)

    def test_rosenbrock(self):
        self.assertAlmostEqual(rosenbrock([0, 0]), 1)

    def test_ackley(self):
        self.assertTrue(math.isfinite(ackley([1, 1])))
        self.assertGreater(ackley([1, 1]), 0)

    def test_global_minima(self):
        self.assertAlmostEqual(sphere([0, 0]), 0)
        self.assertAlmostEqual(rastrigin([0, 0]), 0)
        self.assertAlmostEqual(rosenbrock([1, 1]), 0)
        self.assertAlmostEqual(ackley([0, 0]), 0)


class TestOptimizationAlgorithms(unittest.TestCase):

    def setUp(self):
        random.seed(1000)

    def run_algorithm(
        self, algorithm, function=sphere,
        dimension=2, lower=-5.12, upper=5.12,
        steps=20
    ):
        if algorithm == "GA":
            return genetic_algorithm(
                function, dimension, lower, upper,
                population_size=20,
                generations=steps
            )

        if algorithm == "PSO":
            return particle_swarm_optimization(
                function, dimension, lower, upper,
                swarm_size=20,
                iterations=steps
            )

        return simulated_annealing(
            function, dimension, lower, upper,
            iterations=steps
        )

    # Typical optimization cases
    def test_solution_correctness(self):
        for algorithm in ("GA", "PSO", "SA"):
            for function in (
                sphere, rastrigin, rosenbrock, ackley
            ):
                with self.subTest(
                    algorithm=algorithm,
                    function=function.__name__
                ):
                    solution, value, history = (
                        self.run_algorithm(algorithm, function)
                    )

                    self.assertEqual(len(solution), 2)
                    self.assertTrue(math.isfinite(value))
                    self.assertAlmostEqual(
                        value, function(solution)
                    )
                    self.assertAlmostEqual(
                        value, history[-1]
                    )

    def test_convergence_history(self):
        for algorithm in ("GA", "PSO", "SA"):
            with self.subTest(algorithm=algorithm):
                _, _, history = self.run_algorithm(algorithm)

                self.assertEqual(len(history), 21)

                for previous, current in zip(
                    history, history[1:]
                ):
                    self.assertLessEqual(current, previous)

    # Boundary cases
    def test_search_bounds(self):
        for algorithm in ("GA", "PSO", "SA"):
            with self.subTest(algorithm=algorithm):

                def bounded_function(x):
                    for coordinate in x:
                        self.assertGreaterEqual(coordinate, -1)
                        self.assertLessEqual(coordinate, 1)
                    return sphere(x)

                self.run_algorithm(
                    algorithm,
                    bounded_function,
                    dimension=10,
                    lower=-1,
                    upper=1
                )

    def test_one_dimension(self):
        for algorithm in ("GA", "PSO", "SA"):
            with self.subTest(algorithm=algorithm):
                solution, value, _ = self.run_algorithm(
                    algorithm, dimension=1
                )

                self.assertEqual(len(solution), 1)
                self.assertAlmostEqual(value, sphere(solution))

    def test_zero_iterations(self):
        for algorithm in ("GA", "PSO", "SA"):
            with self.subTest(algorithm=algorithm):
                solution, value, history = self.run_algorithm(
                    algorithm, steps=0
                )

                self.assertEqual(len(history), 1)
                self.assertAlmostEqual(value, sphere(solution))

    def test_mutation_bounds(self):
        result = mutate(
            [0.0, 0.0],
            mutation_probability=1.0,
            mutation_strength=1000.0,
            lower_bound=-1.0,
            upper_bound=1.0
        )

        for coordinate in result:
            self.assertGreaterEqual(coordinate, -1.0)
            self.assertLessEqual(coordinate, 1.0)

    # Degenerate cases
    def test_constant_function(self):
        for algorithm in ("GA", "PSO", "SA"):
            with self.subTest(algorithm=algorithm):
                _, value, history = self.run_algorithm(
                    algorithm, function=lambda x: 5.0
                )

                self.assertEqual(value, 5.0)
                self.assertTrue(
                    all(v == 5.0 for v in history)
                )

    def test_equal_bounds(self):
        for algorithm in ("GA", "PSO", "SA"):
            with self.subTest(algorithm=algorithm):
                solution, value, _ = self.run_algorithm(
                    algorithm, lower=1.0, upper=1.0
                )

                self.assertEqual(solution, [1.0, 1.0])
                self.assertAlmostEqual(value, 2.0)

    # Reproducibility
    def test_fixed_seed(self):
        for algorithm in ("GA", "PSO", "SA"):
            with self.subTest(algorithm=algorithm):
                random.seed(1000)
                first = self.run_algorithm(algorithm)

                random.seed(1000)
                second = self.run_algorithm(algorithm)

                self.assertEqual(first, second)

    # Objective function evaluation budget
    def test_evaluation_budget(self):
        expected = {
            "GA": 420,
            "PSO": 420,
            "SA": 21
        }

        for algorithm in ("GA", "PSO", "SA"):
            with self.subTest(algorithm=algorithm):
                evaluations = 0

                def counted_function(x):
                    nonlocal evaluations
                    evaluations += 1
                    return sphere(x)

                self.run_algorithm(
                    algorithm, function=counted_function
                )

                self.assertEqual(
                    evaluations, expected[algorithm]
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
