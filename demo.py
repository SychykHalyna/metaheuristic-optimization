import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import csv
import json
import numpy as np
from analysis import report, metrics

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg,
    NavigationToolbar2Tk
)

from visualization import (
    FUNCTIONS,
    DEFAULT_PARAMETERS,
    run_optimization,
    create_function_grid,
    draw_frame,
    draw_convergence,
    draw_comparison
)


PARAMETER_NAMES = {
    "population_size": "Розмір популяції",
    "generations": "Кількість поколінь",
    "crossover_probability": "Імовірність схрещування",
    "mutation_probability": "Імовірність мутації",
    "mutation_strength": "Сила мутації",
    "tournament_size": "Розмір турніру",
    "swarm_size": "Розмір рою",
    "iterations": "Кількість ітерацій",
    "inertia_weight": "Коефіцієнт інерції",
    "cognitive_coefficient": "Когнітивний коефіцієнт",
    "social_coefficient": "Соціальний коефіцієнт",
    "initial_temperature": "Початкова температура",
    "cooling_rate": "Коефіцієнт охолодження"
}


class OptimizationApp:

    def __init__(self, root):

        self.root = root
        self.root.title(
            "Дослідження метаевристичних алгоритмів"
        )

        self.root.geometry("1400x850")
        self.root.minsize(1000, 650)
        if self.root.tk.call("tk", "windowingsystem") == "win32":
            self.root.state("zoomed")

        self.results = {}
        self.parameter_entries = {}
        self.grid_data = None
        self.animation_id = None
        self.animation_step = 0
        self.search_axes = {}
        self.convergence_ax = None
        self.progress = tk.DoubleVar(value=100)
        self.setting_progress = False

        self.zoom_mode = tk.StringVar(value="Повна область")
        self.tolerance = tk.StringVar(value="1e-6")
        self.stop_mode = tk.StringVar(value="Фіксований бюджет")
        self.algorithm = tk.StringVar(value="Усі алгоритми")
        self.function = tk.StringVar(value="Rastrigin")
        self.dimension = tk.StringVar(value="2")
        self.seed = tk.StringVar(value="1000")
        self.speed = tk.DoubleVar(value=5)

        self.status = tk.StringVar(
            value="Оберіть параметри та запустіть оптимізацію."
        )

        self.parameter_vars = {a: {k: tk.StringVar(value=str(v)) for k, v in params.items()} for a, params in DEFAULT_PARAMETERS.items()}
        self.budget_mode = tk.StringVar(value="Власні параметри")
        self.budget_text = tk.StringVar()
        self.create_interface()
        self.update_parameters()
        for params in self.parameter_vars.values():
            for var in params.values():
                var.trace_add("write", self.update_budget)
        self.update_budget()

    def create_interface(self):

        style = ttk.Style()
        style.theme_use("clam")

        style.configure(
            "TButton",
            font=("Segoe UI", 9),
            padding=3
        )

        style.configure(
            "TLabel",
            font=("Segoe UI", 9)
        )

        style.configure(
            "Treeview",
            rowheight=23,
            font=("Segoe UI", 9)
        )

        header = tk.Frame(
            self.root,
            bg="#172554",
            height=50
        )
        header.pack(fill="x")

        tk.Label(
            header,
            text="METAHEURISTIC OPTIMIZATION LAB",
            font=("Segoe UI", 16, "bold"),
            bg="#172554",
            fg="white"
        ).pack(pady=(4, 0))

        tk.Label(
            header,
            text="Дослідження алгоритмів GA, PSO та SA",
            font=("Segoe UI", 11),
            bg="#172554",
            fg="#bfdbfe"
        ).pack(pady=(0, 4))

        main = ttk.Frame(self.root, padding=10)
        main.pack(fill="both", expand=True)

        sidebar_outer = ttk.Frame(main)
        sidebar_outer.pack(side="left", fill="y", padx=(0, 8))
        sidebar_canvas = tk.Canvas(sidebar_outer, width=310, highlightthickness=0)
        scrollbar = ttk.Scrollbar(sidebar_outer, orient="vertical", command=sidebar_canvas.yview)
        scrollbar.pack(side="right", fill="y")
        sidebar_canvas.pack(side="left", fill="both", expand=True)
        sidebar_canvas.configure(yscrollcommand=scrollbar.set)
        sidebar = ttk.LabelFrame(
            sidebar_canvas,
            text="Налаштування експерименту",
            padding=6
        )
        sidebar_window = sidebar_canvas.create_window((0, 0), window=sidebar, anchor="nw")
        sidebar.bind("<Configure>", lambda e: sidebar_canvas.configure(scrollregion=sidebar_canvas.bbox("all")))
        sidebar_canvas.bind("<Configure>", lambda e: sidebar_canvas.itemconfigure(sidebar_window, width=e.width))

        content = ttk.Frame(main)
        content.pack(side="right", fill="both", expand=True)

        ttk.Label(sidebar, text="Алгоритм").pack(
            anchor="w"
        )

        algorithm_box = ttk.Combobox(
            sidebar,
            textvariable=self.algorithm,
            values=["Усі алгоритми", "GA", "PSO", "SA"],
            state="readonly",
            width=27
        )
        algorithm_box.pack(fill="x", pady=(2, 5))

        algorithm_box.bind(
            "<<ComboboxSelected>>",
            self.update_parameters
        )

        ttk.Label(
            sidebar,
            text="Тестова функція"
        ).pack(anchor="w")

        ttk.Combobox(
            sidebar,
            textvariable=self.function,
            values=list(FUNCTIONS.keys()),
            state="readonly"
        ).pack(fill="x", pady=(2, 5))

        ttk.Label(
            sidebar,
            text="Розмірність задачі"
        ).pack(anchor="w")

        ttk.Combobox(
            sidebar,
            textvariable=self.dimension,
            values=["2", "10", "30", "50"],
            state="readonly"
        ).pack(fill="x", pady=(2, 5))

        ttk.Label(
            sidebar,
            text="Seed — початкове число генератора"
        ).pack(anchor="w")

        ttk.Entry(
            sidebar,
            textvariable=self.seed
        ).pack(fill="x", pady=(2, 5))

        ttk.Label(sidebar, text="Режим порівняння").pack(anchor="w")
        mode_box = ttk.Combobox(sidebar, textvariable=self.budget_mode,
            values=["Власні параметри", "Стандартний експеримент", "Однаковий бюджет (5050)"], state="readonly")
        mode_box.pack(fill="x", pady=(2, 5))
        mode_box.bind("<<ComboboxSelected>>", self.apply_mode)
        ttk.Label(sidebar, textvariable=self.budget_text, wraplength=300).pack(anchor="w")

        self.parameters_frame = ttk.LabelFrame(
            sidebar,
            text="Параметри алгоритму",
            padding=8
        )
        self.parameters_frame.pack(fill="x", pady=5)

        ttk.Button(
            sidebar,
            text="Запустити оптимізацію",
            command=self.run
        ).pack(fill="x", pady=(5, 2))

        ttk.Button(
            sidebar,
            text="Відтворити анімацію",
            command=self.start_animation
        ).pack(fill="x", pady=2)

        ttk.Button(
            sidebar,
            text="Зупинити анімацію",
            command=self.stop_animation
        ).pack(fill="x", pady=2)

        ttk.Button(
            sidebar,
            text="Показати кінцевий стан",
            command=self.show_final
        ).pack(fill="x", pady=2)

        ttk.Button(
            sidebar,
            text="Скинути параметри",
            command=self.reset_parameters
        ).pack(fill="x", pady=2)

        ttk.Label(
            sidebar,
            text="Швидкість анімації"
        ).pack(anchor="w", pady=(4, 0))

        ttk.Scale(
            sidebar,
            from_=1,
            to=10,
            variable=self.speed,
            orient="horizontal"
        ).pack(fill="x", pady=5)

        ttk.Label(sidebar, text="Перегляд кроків (%)").pack(anchor="w")
        ttk.Scale(sidebar, from_=0, to=100, variable=self.progress,
                  command=self.seek).pack(fill="x", pady=3)
        ttk.Label(sidebar, text="Масштаб карт").pack(anchor="w")
        zoom = ttk.Combobox(sidebar, textvariable=self.zoom_mode, state="readonly",
                            values=["Повна область", "Поблизу мінімуму", "Знайдені розв’язки"])
        zoom.pack(fill="x")
        zoom.bind("<<ComboboxSelected>>", lambda e: self.refresh_maps())

        # Область графіків

        graph_frame = ttk.Frame(content)
        graph_frame.pack(fill="both", expand=True)

        self.figure = Figure(
            figsize=(9, 4),
            dpi=100
        )

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=graph_frame
        )

        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

        toolbar = NavigationToolbar2Tk(
            self.canvas,
            graph_frame,
            pack_toolbar=False
        )
        toolbar.update()
        toolbar.pack(side="bottom", fill="x", before=self.canvas.get_tk_widget())

        # Таблиця результатів

        result_frame = ttk.LabelFrame(
            content,
            text="Кінцеві результати оптимізації",
            padding=8
        )
        result_frame.pack(side="bottom", fill="x", pady=(5, 0), before=graph_frame)

        columns = (
            "algorithm",
            "value",
            "error",
            "time",
            "evaluations",
            "solution"
        )

        self.table = ttk.Treeview(
            result_frame,
            columns=columns,
            show="headings",
            height=3
        )

        headings = {
            "algorithm": "Алгоритм",
            "value": "Найкраще f(x)",
            "error": "Похибка",
            "time": "Час, с",
            "evaluations": "Обчислення",
            "solution": "Розв'язок"
        }

        widths = [75, 125, 115, 90, 100, 230]

        for column, width in zip(columns, widths):

            self.table.heading(
                column,
                text=headings[column]
            )

            self.table.column(
                column,
                width=width,
                anchor="center"
            )

        actions = ttk.Frame(result_frame)
        actions.pack(fill="x", pady=(0, 3))
        ttk.Button(actions, text="Аналіз результатів", command=self.show_analysis).pack(side="left")
        ttk.Label(actions, text="Задана похибка:").pack(side="left", padx=(10, 3))
        ttk.Entry(actions, textvariable=self.tolerance, width=10).pack(side="left")
        ttk.Button(actions, text="Графіки метрик", command=self.show_metrics).pack(side="left", padx=5)
        ttk.Combobox(actions, textvariable=self.stop_mode, state="readonly", width=25, values=["Фіксований бюджет", "Задана точність"]).pack(side="left", padx=5)
        export_actions = ttk.Frame(result_frame)
        export_actions.pack(fill="x", pady=(0, 3))
        for label, action in [("Експорт CSV", self.export_csv),
                              ("Експорт PNG", self.export_png),
                              ("Повний розв’язок", self.show_solution)]:
            ttk.Button(export_actions, text=label, command=action).pack(side="left", padx=(0, 5))

        self.table.pack(fill="x")
        self.table.bind("<Double-1>", lambda event: self.show_solution())

        ttk.Label(
            self.root,
            textvariable=self.status,
            padding=3
        ).pack(side="bottom", fill="x", before=main)

        ax = self.figure.add_subplot(111)

        ax.text(
            0.5,
            0.5,
            "Оберіть алгоритм і тестову функцію\n"
            "та запустіть оптимізацію",
            ha="center",
            va="center",
            fontsize=16
        )

        ax.axis("off")
        self.canvas.draw()

    def update_parameters(self, event=None):
        for widget in self.parameters_frame.winfo_children():
            widget.destroy()
        selected = self.algorithm.get()
        names = list(DEFAULT_PARAMETERS) if selected == "Усі алгоритми" else [selected]
        notebook = ttk.Notebook(self.parameters_frame)
        notebook.pack(fill="x")
        for name in names:
            panel = ttk.Frame(notebook, padding=3)
            notebook.add(panel, text=name)
            panel.columnconfigure(0, weight=1)
            for row, key in enumerate(DEFAULT_PARAMETERS[name]):
                ttk.Label(panel, text=PARAMETER_NAMES.get(key, key), wraplength=180).grid(row=row, column=0, sticky="w", pady=2)
                ttk.Entry(panel, width=9, textvariable=self.parameter_vars[name][key]).grid(row=row, column=1, sticky="ew", padx=(4, 0), pady=2)
        self.update_budget()

    def reset_parameters(self):
        self.budget_mode.set("Стандартний експеримент")
        self.apply_mode()

    def apply_mode(self, event=None):
        mode = self.budget_mode.get()
        if mode != "Власні параметри":
            for name, params in DEFAULT_PARAMETERS.items():
                for key, value in params.items():
                    self.parameter_vars[name][key].set(str(value))
            if mode == "Однаковий бюджет (5050)":
                self.parameter_vars["SA"]["iterations"].set("5049")
            self.budget_mode.set(mode)
        self.update_budget()

    def update_budget(self, *args):
        budgets = []
        for name, size_key, step_key in [("GA", "population_size", "generations"), ("PSO", "swarm_size", "iterations"), ("SA", None, "iterations")]:
            try:
                v = self.parameter_vars[name]
                size = int(v[size_key].get()) if size_key else 1
                steps = int(v[step_key].get())
                budgets.append(size * (steps + 1) if size > 0 and steps > 0 else None)
            except ValueError:
                budgets.append(None)
        self.budget_text.set("План обчислень: " + " | ".join(f"{name}: {n if n is not None else '—'}" for name, n in zip(("GA", "PSO", "SA"), budgets)))
        mode = self.budget_mode.get()
        if mode != "Власні параметри":
            for name, params in DEFAULT_PARAMETERS.items():
                for key, default in params.items():
                    expected = 5049 if mode == "Однаковий бюджет (5050)" and name == "SA" and key == "iterations" else default
                    try:
                        matches = float(self.parameter_vars[name][key].get()) == expected
                    except ValueError:
                        matches = False
                    if not matches:
                        self.budget_mode.set("Власні параметри")
                        return

    def get_parameters(self, algorithm):
        parameters = {}
        for key, original in DEFAULT_PARAMETERS[algorithm].items():
            raw = self.parameter_vars[algorithm][key].get().strip().replace(",", ".")
            try:
                parameters[key] = int(raw) if isinstance(original, int) else float(raw)
            except ValueError:
                raise ValueError(f"{algorithm}: некоректний параметр {PARAMETER_NAMES.get(key, key)}")
        self.validate_parameters(parameters)
        return parameters

    def validate_parameters(self, parameters):

        import math

        for key, value in parameters.items():

            if not math.isfinite(value):
                raise ValueError(
                    f"Некоректний параметр: {key}"
                )

            if key in (
                "population_size",
                "swarm_size",
                "tournament_size"
            ) and not 1 <= value <= 500:

                raise ValueError(
                    f"{key}: допустимий діапазон 1–500"
                )

            if key in (
                "iterations",
                "generations"
            ) and not 1 <= value <= 10000:

                raise ValueError(
                    f"{key}: допустимий діапазон 1–10000"
                )

            if key in (
                "crossover_probability",
                "mutation_probability"
            ) and not 0 <= value <= 1:

                raise ValueError(
                    f"{key} має бути від 0 до 1"
                )

            if key == "cooling_rate" and not 0 < value < 1:
                raise ValueError(
                    "Коефіцієнт охолодження має бути між 0 і 1"
                )

            if key == "initial_temperature" and value <= 0:
                raise ValueError(
                    "Температура має бути більшою за 0"
                )

            if value < 0:
                raise ValueError(
                    f"{key} не може бути від'ємним"
                )

        if "tournament_size" in parameters:

            if parameters["tournament_size"] > \
                    parameters["population_size"]:

                raise ValueError(
                    "Розмір турніру не може перевищувати "
                    "розмір популяції"
                )

        size = parameters.get(
            "population_size",
            parameters.get("swarm_size", 1)
        )

        steps = parameters.get(
            "generations",
            parameters.get("iterations", 1)
        )

        if size * (steps + 1) > 200000:
            raise ValueError(
                "Зменшіть розмір популяції або кількість "
                "ітерацій для демонстраційного режиму"
            )

    def run(self):

        self.stop_animation()

        try:

            algorithm = self.algorithm.get()
            function = self.function.get()
            dimension = int(self.dimension.get())
            seed = int(self.seed.get())

            self.status.set("Виконується оптимізація...")
            self.root.update_idletasks()

            if algorithm == "Усі алгоритми":
                algorithms = ["GA", "PSO", "SA"]
            else:
                algorithms = [algorithm]

            new_results = {}

            settings = {name: self.get_parameters(name) for name in algorithms}
            for name in algorithms:

                parameters = settings[name]

                new_results[name] = run_optimization(
                    algorithm_name=name,
                    function_name=function,
                    dimension=dimension,
                    parameters=parameters,
                    seed=seed, tolerance=self.get_tolerance(),
                    early_stop=self.stop_mode.get()=="Задана точність"
                )

            self.results = new_results

            if dimension == 2:
                self.grid_data = create_function_grid(
                    function
                )
            else:
                self.grid_data = None

            self.update_table()
            self.create_graphs()
            self.show_final()

            self.status.set(
                "Оптимізацію завершено. "
                + " | ".join(f"{n}: {r['stop_reason']}" for n,r in self.results.items())
            )

        except Exception as error:

            messagebox.showerror(
                "Помилка",
                str(error)
            )

            self.status.set(
                "Не вдалося виконати оптимізацію."
            )

    def update_table(self):

        for item in self.table.get_children():
            self.table.delete(item)

        for name, result in self.results.items():

            solution = result["best_solution"]

            solution_text = ", ".join(
                f"{value:.4e}"
                for value in solution[:4]
            )

            if len(solution) > 4:
                solution_text += ", ..."

            self.table.insert(
                "",
                "end",
                values=(
                    name,
                    f"{result['best_value']:.4e}",
                    f"{result['error']:.4e}",
                    f"{result['time']:.5f}",
                    result["evaluations"],
                    solution_text
                )
            )

    def create_graphs(self):

        self.figure.clear()
        self.figure.set_layout_engine(None)
        self.search_axes = {}

        count = len(self.results)

        dimension = next(
            iter(self.results.values())
        )["dimension"]

        if dimension == 2:

            if count == 3:

                self.figure.subplots_adjust(left=0.075, right=0.98, bottom=0.12, top=0.88, wspace=0.38, hspace=0.60)
                for index, name in enumerate(self.results):

                    self.search_axes[name] = (
                        self.figure.add_subplot(
                            2, 3, index + 1
                        )
                    )

                convergence_ax = self.figure.add_subplot(
                    2, 3, 4
                )

                comparison_ax = self.figure.add_subplot(
                    2, 3, 5
                )

                info_ax = self.figure.add_subplot(
                    2, 3, 6
                )

                info_ax.axis("off")

                info_ax.text(
                    0.05,
                    0.9,
                    "Умови експерименту\n"
                    + f"Поріг запуску: {next(iter(self.results.values()))['run_tolerance']:.1e}\n"
                    + ("Задана точність\n" if next(iter(self.results.values())).get("early_stop") else "Фіксований бюджет\n")
                    + ("Кінцеві бюджети різні\n" if len({r["evaluations"] for r in self.results.values()}) > 1 else "Кінцеві бюджети однакові\n")
                    + "\n"
                    + "\n".join(f"{name}: {result['evaluations']} обчислень" for name, result in self.results.items())
                    + "\nЧас включає стани анімації.",
                    va="top",
                    transform=info_ax.transAxes,
                    fontsize=8
                )

                draw_comparison(
                    comparison_ax,
                    self.results
                )
                comparison_ax.margins(y=0.25)
                comparison_ax.set_title("Кінцева точність алгоритмів")

            else:

                name = next(iter(self.results))

                self.search_axes[name] = (
                    self.figure.add_subplot(1, 2, 1)
                )

                convergence_ax = self.figure.add_subplot(
                    1, 2, 2
                )

        else:

            if count == 3:

                convergence_ax = self.figure.add_subplot(
                    1, 2, 1
                )

                comparison_ax = self.figure.add_subplot(
                    1, 2, 2
                )

                draw_comparison(
                    comparison_ax,
                    self.results
                )
                comparison_ax.margins(y=0.25)
                comparison_ax.set_title("Кінцева точність алгоритмів")

            else:

                convergence_ax = self.figure.add_subplot(
                    111
                )

        if dimension != 2 or count != 3:
            self.figure.subplots_adjust(left=0.10, right=0.97, bottom=0.20, top=0.88, wspace=0.35)
        self.convergence_ax = convergence_ax
        draw_convergence(
            convergence_ax,
            self.results,
            by_evaluations=True,
            logarithmic=True
        )

    def draw_search_frame(self, ax, result, frame_index, grid):
        draw_frame(ax, result, frame_index, grid)
        mode = self.zoom_mode.get()
        if mode != "Повна область":
            target = 1.0 if result["function"].lower() == "rosenbrock" else 0.0
            points = np.array([r["best_solution"][:2] for r in self.results.values()] + [[target,target]], dtype=float)
            if mode == "Поблизу мінімуму":
                ax.set_xlim(target-0.5, target+0.5)
                ax.set_ylim(target-0.5, target+0.5)
            else:
                center = (points.max(axis=0)+points.min(axis=0))/2
                radius = max(float(np.ptp(points, axis=0).max())*0.65, 1e-7)
                ax.set_xlim(center[0]-radius, center[0]+radius)
                ax.set_ylim(center[1]-radius, center[1]+radius)
        ax.title.set_fontsize(10)
        ax.tick_params(labelsize=8)
        ax.legend(loc="upper right", fontsize=6, framealpha=0.75,
                  borderpad=0.25, labelspacing=0.25, handletextpad=0.3)

    def render_progress(self, fraction):
        if not self.results:
            return
        fraction = max(0.0, min(1.0, fraction))
        details = []
        for (name, result), line in zip(self.results.items(), self.convergence_ax.lines):
            index = int(fraction * (len(result["frames"]) - 1))
            frame = result["frames"][index]
            x = result["evaluation_history"][:index + 1]
            y = np.maximum(np.abs(result["history"][:index + 1]), 1e-16)
            line.set_data(x, y)
            if name in self.search_axes:
                self.draw_search_frame(self.search_axes[name], result, index, self.grid_data)
            details.append(f"{name}: крок {frame['step']}, обчислень {frame['evaluations']}, f={frame['best_value']:.3e}")
        self.setting_progress = True
        try:
            self.progress.set(fraction * 100)
        finally:
            self.setting_progress = False
        self.canvas.draw_idle()
        self.status.set(f"{fraction * 100:.0f}% | " + " | ".join(details))

    def refresh_maps(self):
        if self.results:
            self.stop_animation()
            self.render_progress(self.progress.get()/100)

    def get_tolerance(self):
        value = float(self.tolerance.get().replace(",", "."))
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Задана похибка має бути додатною.")
        return value

    def show_analysis(self):
        if not self.results:
            messagebox.showinfo("Інформація", "Спочатку запустіть оптимізацію.")
            return
        try:
            content = report(self.results, self.get_tolerance())
        except ValueError as error:
            messagebox.showerror("Помилка", str(error))
            return
        window = tk.Toplevel(self.root)
        window.title("Аналіз результатів оптимізації")
        window.geometry("820x650")
        buttons = ttk.Frame(window, padding=6)
        buttons.pack(side="bottom", fill="x")
        def copy():
            window.clipboard_clear()
            window.clipboard_append(content)
        def save():
            path = filedialog.asksaveasfilename(parent=window, defaultextension=".txt", filetypes=[("Текст", "*.txt")])
            if path:
                try:
                    with open(path, "w", encoding="utf-8") as file:
                        file.write(content)
                except OSError as error:
                    messagebox.showerror("Помилка", str(error), parent=window)
        ttk.Button(buttons, text="Копіювати", command=copy).pack(side="left")
        ttk.Button(buttons, text="Зберегти TXT", command=save).pack(side="left", padx=6)
        scroll = ttk.Scrollbar(window)
        scroll.pack(side="right", fill="y")
        text = tk.Text(window, wrap="word", font=("Segoe UI", 11), padx=12, pady=12, yscrollcommand=scroll.set)
        text.pack(fill="both", expand=True)
        scroll.config(command=text.yview)
        text.insert("1.0", content)
        text.config(state="disabled")

    def show_metrics(self):
        if not self.results:
            messagebox.showinfo("Інформація", "Спочатку запустіть оптимізацію.")
            return
        try:
            tolerance = self.get_tolerance()
        except ValueError as error:
            messagebox.showerror("Помилка", str(error))
            return
        data = {n: metrics(r, tolerance) for n,r in self.results.items()}
        window = tk.Toplevel(self.root)
        window.title("Порівняння метрик")
        window.geometry("1100x750")
        fig = Figure(figsize=(8, 6), dpi=100)
        names = list(data)
        colors = [{"GA":"#2563eb", "PSO":"#16a34a", "SA":"#ea580c"}[n] for n in names]
        for i,(key,title) in enumerate([("error","Абсолютна похибка"),("time","Час, с"),("evaluations","Обчислення"),("distance","Відстань до мінімуму"),("first_time","Час до точності, с"),("first","Обчислення до точності")],1):
            ax = fig.add_subplot(2,3,i)
            vals = [data[n][key] for n in names]
            logarithmic = key in ("error", "distance")
            valid = [(j, v) for j, v in enumerate(vals) if v is not None]
            bars = ax.bar([j for j, v in valid],
                          [max(v, 1e-16) if logarithmic else v for j, v in valid],
                          color=[colors[j] for j, v in valid])
            ax.set_xticks(range(len(names)), names)
            ax.set_xlim(-0.5, len(names)-0.5)
            if logarithmic:
                ax.set_yscale("log")
            if key == "error":
                ax.axhline(tolerance, color="gray", linestyle="--", label="Задана похибка")
                ax.legend(fontsize=8)
            ax.bar_label(bars, labels=[f"{v:.3g}" for j, v in valid], fontsize=8)
            if not logarithmic:
                ax.set_ylim(0, max([v for j, v in valid] + [1e-9])*1.25 if valid else 1)
            if not valid:
                ax.set_yticks([])
                ax.text(0.5, 0.5, "Жоден алгоритм не\nдосяг заданої точності",
                        transform=ax.transAxes, ha="center", va="center", fontsize=9)
            else:
                for j, v in enumerate(vals):
                    if v is None:
                        ax.text(j, 0.03, "Не\nдосягнуто", transform=ax.get_xaxis_transform(),
                                ha="center", va="bottom", fontsize=8)
            ax.margins(y=.2)
            ax.set_title(title)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()

    def seek(self, value):
        if self.setting_progress or not self.results:
            return
        self.stop_animation()
        self.render_progress(float(value) / 100)

    def show_final(self):
        self.stop_animation()
        if not self.results:
            return
        self.render_progress(1.0)
        self.canvas.draw()

    def start_animation(self):
        if not self.results:
            messagebox.showinfo("Інформація", "Спочатку запустіть оптимізацію.")
            return
        self.stop_animation()
        self.animation_step = 0
        self.animate()

    def animate(self):
        self.animation_id = None
        max_steps = 40
        self.render_progress(self.animation_step / max_steps)
        if self.animation_step < max_steps:
            self.animation_step += 1
            self.animation_id = self.root.after(int(500 / self.speed.get()), self.animate)

    def export_csv(self):
        if not self.results:
            messagebox.showinfo("Інформація", "Спочатку запустіть оптимізацію.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        fields = ["algorithm", "function", "dimension", "seed", "best_value", "error", "time", "evaluations", "best_solution", "parameters", "stop_reason", "iterations", "run_tolerance", "planned_budget", "early_stop", "analysis_tolerance", "accuracy_reached", "distance", "improvement", "evaluations_to_accuracy", "time_to_accuracy"]
        try:
            tolerance = self.get_tolerance()
            with open(path, "w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fields, delimiter=";")
                writer.writeheader()
                for result in self.results.values():
                    row = {key: result.get(key) for key in fields}
                    m = metrics(result, tolerance)
                    row.update(analysis_tolerance=tolerance,
                               accuracy_reached=m["error"] <= tolerance,
                               distance=m["distance"], improvement=m["improvement"],
                               evaluations_to_accuracy=m["first"],
                               time_to_accuracy=m["first_time"])
                    row["best_solution"] = json.dumps([float(v) for v in row["best_solution"]])
                    row["parameters"] = json.dumps(row["parameters"])
                    writer.writerow(row)
            self.status.set("Кінцеві результати збережено у CSV.")
        except (OSError, ValueError, TypeError) as error:
            messagebox.showerror("Помилка експорту", str(error))

    def export_png(self):
        if not self.results:
            messagebox.showinfo("Інформація", "Спочатку запустіть оптимізацію.")
            return
        self.stop_animation()
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            try:
                self.figure.savefig(path, dpi=200, bbox_inches="tight")
                self.status.set("Поточні графіки збережено у PNG.")
            except (OSError, ValueError) as error:
                messagebox.showerror("Помилка експорту", str(error))

    def show_solution(self):
        if not self.results:
            messagebox.showinfo("Інформація", "Спочатку запустіть оптимізацію.")
            return
        selected = self.table.selection()
        names = [self.table.item(selected[0], "values")[0]] if selected else list(self.results)
        window = tk.Toplevel(self.root)
        window.title("Повний кінцевий вектор розв’язку")
        window.geometry("620x500")
        text = tk.Text(window, wrap="word", font=("Consolas", 11))
        scroll = ttk.Scrollbar(window, command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        text.pack(fill="both", expand=True)
        for name in names:
            result = self.results[name]
            text.insert("end", f"{name} | {result['function']} | D={result['dimension']}\nf(x) = {result['best_value']:.12e}\n")
            for index, value in enumerate(result["best_solution"], 1):
                text.insert("end", f"x{index} = {value:.12e}\n")
            text.insert("end", "\n")
        text.configure(state="disabled")

    def stop_animation(self):

        if self.animation_id is not None:

            self.root.after_cancel(
                self.animation_id
            )

            self.animation_id = None

            self.status.set(
                "Анімацію зупинено."
            )


if __name__ == "__main__":

    root = tk.Tk()

    app = OptimizationApp(root)

    root.mainloop()
