
import math
from time import perf_counter
import random
import numpy as np
from matplotlib.colors import LogNorm

from functions import sphere, rastrigin, rosenbrock, ackley
from genetic_algorithm import genetic_algorithm, create_population, tournament_selection, crossover, mutate
from pso import particle_swarm_optimization, create_swarm, update_swarm
from simulated_annealing import simulated_annealing


# Тестові функції та межі пошуку
FUNCTIONS = {
    "Sphere": (sphere, -5.12, 5.12),
    "Rastrigin": (rastrigin, -5.12, 5.12),
    "Rosenbrock": (rosenbrock, -5.0, 10.0),
    "Ackley": (ackley, -32.768, 32.768)
}


# Стандартні параметри алгоритмів
DEFAULT_PARAMETERS = {
    "GA": {
        "population_size": 50,
        "generations": 100,
        "crossover_probability": 0.9,
        "mutation_probability": 0.1,
        "mutation_strength": 0.5,
        "tournament_size": 3
    },
    "PSO": {
        "swarm_size": 50,
        "iterations": 100,
        "inertia_weight": 0.7,
        "cognitive_coefficient": 1.5,
        "social_coefficient": 1.5
    },
    "SA": {
        "initial_temperature": 100.0,
        "cooling_rate": 0.95,
        "iterations": 500,
        "mutation_strength": 0.5
    }
}


ALGORITHMS = {
    "GA": genetic_algorithm,
    "PSO": particle_swarm_optimization,
    "SA": simulated_annealing
}


COLORS = {
    "GA": "#2563eb",
    "PSO": "#16a34a",
    "SA": "#ea580c"
}


def run_optimization(algorithm_name, function_name, dimension=2, parameters=None, seed=1000, tolerance=1e-06, early_stop=False):
    """Запуск із точним обліком обчислень, часу та станів анімації."""
    random.seed(seed)
    f, lo, hi = FUNCTIONS[function_name]
    p = DEFAULT_PARAMETERS[algorithm_name].copy()
    if parameters is not None:
        p.update(parameters)
    a = algorithm_name
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Точність має бути додатною та скінченною.')
    size = p.get('population_size', p.get('swarm_size', 1))
    steps = p.get('generations', p.get('iterations'))
    budget = size * (steps + 1)
    best = float('inf')
    solution = None
    errors = []
    times = []
    frames = []
    path = []
    start = perf_counter()

    # Облік кожного виклику цільової функції.
    def evaluate(x):
        nonlocal best, solution
        v = f(x)
        if v < best:
            best = v
            solution = list(x)
        errors.append(abs(best))
        times.append(perf_counter() - start)
        return v

    def stopped():
        return early_stop and errors[-1] <= tolerance

    # Збереження вибіркових кадрів і обов’язково кінцевого стану.
    def frame(step, points, current=None, force=False):
        if force or step == 0 or step == steps or (step % max(1, math.ceil(steps / 40)) == 0):
            item = dict(step=step, evaluations=len(errors), best_value=best, best_solution=solution.copy(), points=[list(x) for x in points] if dimension == 2 else [], current=list(current) if current is not None and dimension == 2 else None, path=list(path) if dimension == 2 else [])
            item['positions'] = np.array([current] if a == 'SA' else points, dtype=float) if dimension == 2 else np.empty((0, dimension))
            if frames and frames[-1]['evaluations'] == len(errors):
                frames[-1] = item
            else:
                frames.append(item)
    # Генетичний алгоритм: елітизм, відбір, схрещування та мутація.
    if a == 'GA':
        pop = create_population(size, dimension, lo, hi)
        for step in range(steps + 1):
            evaluated = []
            for x in pop:
                evaluated.append((x, evaluate(x)))
                if stopped():
                    break
            frame(step, pop, force=stopped())
            if stopped() or step == steps:
                break
            new = [min(evaluated, key=lambda z: z[1])[0].copy()]
            while len(new) < size:
                x = tournament_selection(evaluated, p['tournament_size'])
                y = tournament_selection(evaluated, p['tournament_size'])
                new.append(mutate(crossover(x, y, p['crossover_probability']), p['mutation_probability'], p['mutation_strength'], lo, hi))
            pop = new
    elif a == 'PSO':
        swarm = create_swarm(size, dimension, lo, hi)
        for step in range(steps + 1):
            if step:
                update_swarm(swarm, solution.copy(), p['inertia_weight'], p['cognitive_coefficient'], p['social_coefficient'], lo, hi)
            for particle in swarm:
                x = particle['position']
                v = evaluate(x)
                if particle['best_value'] is None or v < particle['best_value']:
                    particle['best_value'] = v
                    particle['best_position'] = x.copy()
                if stopped():
                    break
            frame(step, [q['position'] for q in swarm], force=stopped())
            if stopped():
                break
    else:
        current = [random.uniform(lo, hi) for _ in range(dimension)]
        value = evaluate(current)
        temp = p['initial_temperature']
        if dimension == 2:
            path.append(current.copy())
        frame(0, [], current, True)
        for step in range(1, steps + 1):
            if stopped():
                break
            candidate = [max(lo, min(hi, x + random.gauss(0, p['mutation_strength']))) for x in current]
            v = evaluate(candidate)
            delta = v - value
            if delta < 0 or (temp > 0 and random.random() < math.exp(-delta / temp)):
                current = candidate
                value = v
            if dimension == 2:
                path.append(current.copy())
            temp *= p['cooling_rate']
            frame(step, [], current, force=stopped())
    elapsed = perf_counter() - start
    return dict(algorithm=a, function=function_name, dimension=dimension, seed=seed, parameters=p, best_value=best, error=abs(best), best_solution=solution, time=elapsed, evaluations=len(errors), frames=frames, history=[q['best_value'] for q in frames], evaluation_history=[q['evaluations'] for q in frames], exact_errors=errors, exact_times=times, planned_budget=budget, iterations=frames[-1]['step'], stop_reason='Досягнуто заданої точності' if early_stop and errors[-1] <= tolerance else 'Вичерпано бюджет', run_tolerance=tolerance, early_stop=early_stop)


def compare_algorithms(function_name, dimension=2, seed=1000):
    """Порівняння трьох алгоритмів."""

    results = {}

    for algorithm_name in ALGORITHMS:
        results[algorithm_name] = run_optimization(
            algorithm_name=algorithm_name,
            function_name=function_name,
            dimension=dimension,
            seed=seed
        )

    return results


def create_function_grid(function_name, resolution=150):
    """Формування координатної сітки тестової функції."""

    objective, lower, upper = FUNCTIONS[function_name]

    x = np.linspace(lower, upper, resolution)
    y = np.linspace(lower, upper, resolution)

    X, Y = np.meshgrid(x, y)

    Z = np.array([
        objective([xi, yi])
        for xi, yi in zip(X.ravel(), Y.ravel())
    ]).reshape(X.shape)

    return X, Y, Z


def get_global_minimum(function_name):
    """Координати відомого глобального мінімуму."""

    if function_name == "Rosenbrock":
        return 1.0, 1.0

    return 0.0, 0.0


def draw_search_space(ax, function_name, grid=None):
    """Побудова карти рівнів цільової функції."""

    ax.clear()

    if grid is None:
        grid = create_function_grid(function_name)

    X, Y, Z = grid

    _, lower, upper = FUNCTIONS[function_name]

    positive_z = np.maximum(Z, 1e-12)
    levels = np.geomspace(positive_z.min(), max(positive_z.max(), positive_z.min() * 2), 30)
    ax.contourf(X, Y, positive_z, levels=levels, norm=LogNorm(), cmap="viridis")

    ax.contour(
        X, Y, Z,
        levels=15,
        colors="white",
        alpha=0.2,
        linewidths=0.5
    )

    minimum_x, minimum_y = get_global_minimum(function_name)

    ax.scatter(
        minimum_x,
        minimum_y,
        color="red",
        marker="*",
        s=180,
        edgecolors="white",
        label="Глобальний мінімум",
        zorder=10
    )

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)

    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title(f"Простір пошуку: {function_name}")
    ax.set_aspect("equal", adjustable="box")


def draw_frame(ax, result, frame_index, grid=None):
    """Відображення одного кроку алгоритму."""

    if result["dimension"] != 2:
        ax.clear()
        ax.text(
            0.5, 0.5,
            "Візуалізація доступна для D = 2",
            ha="center",
            va="center",
            transform=ax.transAxes
        )
        return

    algorithm = result["algorithm"]
    function_name = result["function"]

    frames = result["frames"]
    frame_index = max(0, min(frame_index, len(frames) - 1))

    frame = frames[frame_index]

    draw_search_space(ax, function_name, grid)

    positions = frame["positions"]
    best = frame["best_solution"]

    if algorithm == "SA":
        trajectory = np.array(frame["path"], dtype=float)

        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color="white",
            linewidth=1.2,
            alpha=0.8,
            label="Траєкторія"
        )

    labels = {
        "GA": "Особини",
        "PSO": "Частинки",
        "SA": "Поточний розв'язок"
    }

    ax.scatter(
        positions[:, 0],
        positions[:, 1],
        color=COLORS[algorithm],
        edgecolors="white",
        linewidths=0.7,
        s=45,
        label=labels[algorithm],
        zorder=5
    )

    ax.scatter(
        best[0],
        best[1],
        color="yellow",
        edgecolors="black",
        marker="X",
        s=110,
        label="Найкращий розв'язок",
        zorder=9
    )

    ax.set_title(
        f"{algorithm} | {function_name}\n"
        f"Крок: {frame['step']} | "
        f"f(x) = {frame['best_value']:.3e}"
    )

    ax.legend(loc="upper right", fontsize=8)


def draw_convergence(
    ax,
    results,
    by_evaluations=True,
    logarithmic=True
):
    """Побудова графіка збіжності алгоритмів."""

    ax.clear()

    for algorithm_name, result in results.items():

        history = np.array(
            result["history"],
            dtype=float
        )

        if by_evaluations:
            history = np.array(result["exact_errors"], dtype=float)
            x = np.arange(1, len(history) + 1)
        else:
            x = [frame["step"] for frame in result["frames"]]

        if logarithmic:
            y = np.maximum(np.abs(history), 1e-16)
        else:
            y = history

        ax.plot(
            x,
            y,
            label=algorithm_name,
            color=COLORS[algorithm_name],
            linewidth=2
        )

    if logarithmic:
        ax.set_yscale("log")
        ax.set_ylabel("Абсолютна похибка")
    else:
        ax.set_yscale("linear")
        ax.set_ylabel("Найкраще значення f(x)")

    if by_evaluations:
        ax.set_xlabel("Кількість обчислень функції")
    else:
        ax.set_xlabel("Номер кроку")

    ax.set_title("Збіжність алгоритмів")
    ax.grid(True, alpha=0.3)
    ax.legend()


def draw_comparison(ax, results):
    """Порівняння кінцевої точності алгоритмів."""

    ax.clear()

    names = list(results.keys())

    errors = [
        max(results[name]["error"], 1e-16)
        for name in names
    ]

    bars = ax.bar(
        names,
        errors,
        color=[COLORS[name] for name in names]
    )

    ax.set_yscale("log")
    ax.set_ylabel("Абсолютна похибка")
    ax.set_title("Порівняння точності алгоритмів")
    ax.grid(axis="y", alpha=0.3)

    for bar, name in zip(bars, names):
        ax.annotate(
            f"{results[name]['error']:.2e}",
            (
                bar.get_x() + bar.get_width() / 2,
                bar.get_height()
            ),
            ha="center",
            va="bottom",
            fontsize=9
        )


# Перевірка працездатності модуля
if __name__ == "__main__":

    import matplotlib.pyplot as plt

    results = compare_algorithms(
        function_name="Rastrigin",
        dimension=2
    )

    for name, result in results.items():

        print("\n" + "=" * 50)
        print("Алгоритм:", name)
        print("Функція:", result["function"])
        print("Розв'язок:", result["best_solution"])
        print(f"Значення: {result['best_value']:.10e}")
        print(f"Час: {result['time']:.6f} с")
        print("Обчислення:", result["evaluations"])
        print("Збережено станів:", len(result["frames"]))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    grid = create_function_grid("Rastrigin")

    for index, name in enumerate(results):

        result = results[name]

        draw_frame(
            axes[0, index],
            result,
            len(result["frames"]) - 1,
            grid
        )

    draw_convergence(axes[1, 0], results)
    draw_comparison(axes[1, 1], results)

    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.show()
