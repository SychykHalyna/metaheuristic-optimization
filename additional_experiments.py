"""Додаткові експерименти ІНДЗ: рівний бюджет і задана точність."""
import csv
import math
import platform
from pathlib import Path
from statistics import mean, pstdev
from visualization import FUNCTIONS, DEFAULT_PARAMETERS, run_optimization

ALGORITHMS = ('GA', 'PSO', 'SA')
DIMENSIONS = (2, 10, 30, 50)
SEEDS = range(1000, 1005)
BUDGET = 5050
TOLERANCE = 1e-3
OUTPUT = Path(__file__).resolve().parent


def save_csv(name, rows):
    with (OUTPUT / name).open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter=';')
        writer.writeheader()
        writer.writerows(rows)


def summarize(group):
    errors = [r['error'] for r in group]
    hits = [r for r in group if r['success']]
    return dict(mean_error=mean(errors), best_error=min(errors),
                worst_error=max(errors), std_error=pstdev(errors),
                mean_time=mean(r['time'] for r in group),
                mean_evaluations=mean(r['evaluations'] for r in group),
                mean_distance=mean(r['distance'] for r in group),
                successes=len(hits), runs=len(group),
                success_percent=100*len(hits)/len(group),
                mean_first_evaluations=mean(r['first_evaluations'] for r in hits) if hits else None,
                mean_first_time=mean(r['first_time'] for r in hits) if hits else None)


def fmt(value):
    return '—' if value is None else f'{value:.8g}'


def main():
    print('Python:', platform.python_version(), '|', platform.platform())
    print(f'Бюджет: {BUDGET}; точність: {TOLERANCE}; seeds: {list(SEEDS)}')
    raw, summary = [], []
    for early_stop in (False, True):
        mode = 'target' if early_stop else 'fixed'
        print('\nРЕЖИМ:', mode, flush=True)
        for function in FUNCTIONS:
            for dimension in DIMENSIONS:
                for algorithm in ALGORITHMS:
                    params = DEFAULT_PARAMETERS[algorithm].copy()
                    if algorithm == 'SA':
                        params['iterations'] = BUDGET - 1
                    group = []
                    for seed in SEEDS:
                        result = run_optimization(algorithm, function, dimension, params, seed, TOLERANCE, early_stop)
                        first = next((i for i, e in enumerate(result['exact_errors']) if e <= TOLERANCE), None)
                        assert result['planned_budget'] == BUDGET
                        assert result['evaluations'] == (first + 1 if early_stop and first is not None else BUDGET)
                        optimum = 1 if function == 'Rosenbrock' else 0
                        row = dict(mode=mode, function=function, dimension=dimension, algorithm=algorithm, seed=seed,
                                   error=result['error'], time=result['time'], evaluations=result['evaluations'],
                                   distance=math.sqrt(sum((x-optimum)**2 for x in result['best_solution'])),
                                   success=first is not None, first_evaluations=first+1 if first is not None else None,
                                   first_time=result['exact_times'][first] if first is not None else None,
                                   stop_reason=result['stop_reason'])
                        raw.append(row)
                        group.append(row)
                    summary.append(dict(mode=mode, function=function, dimension=dimension, algorithm=algorithm, **summarize(group)))
                print(f'{function}, D={dimension}: готово', flush=True)
    save_csv('additional_runs.csv', raw)
    save_csv('additional_summary.csv', summary)
    for mode in ('fixed', 'target'):
        data = [r for r in summary if r['mode'] == mode]
        print('\n' + '='*85 + '\nРЕЖИМ:', mode)
        for field, title in [('mean_error','Середня похибка'), ('best_error','Мінімальна похибка'), ('worst_error','Максимальна похибка'), ('std_error','Стандартне відхилення (pstdev)'), ('mean_time','Середній час, с'), ('mean_evaluations','Середня кількість обчислень'), ('mean_distance','Середня відстань до мінімуму'), ('successes','Успішні запуски (із 5)'), ('mean_first_evaluations','Обчислення до точності (успішні)'), ('mean_first_time','Час до точності, с (успішні)')]:
            print('\n'+title)
            print(f'{"Функція":14} {"D":>3} '+ ' '.join(f'{a:>16}' for a in ALGORITHMS))
            for function in FUNCTIONS:
                for dimension in DIMENSIONS:
                    group = [r for r in data if r['function']==function and r['dimension']==dimension]
                    print(f'{function:14} {dimension:3} '+ ' '.join(f'{fmt(r[field]):>16}' for r in group))
        wins = dict.fromkeys(ALGORITHMS, 0)
        for function in FUNCTIONS:
            for dimension in DIMENSIONS:
                group = [r for r in data if r['function']==function and r['dimension']==dimension]
                best = min(r['mean_error'] for r in group)
                for r in group:
                    if r['mean_error'] == best:
                        wins[r['algorithm']] += 1
        print('\nНайкращі середні похибки (нічиї враховуються для всіх):', wins)
        for algorithm in ALGORITHMS:
            hits = sum(r['successes'] for r in data if r['algorithm']==algorithm)
            total = sum(r['runs'] for r in data if r['algorithm']==algorithm)
            print(f'{algorithm}: успішність {hits}/{total} ({100*hits/total:.2f}%)')
    print(f'\nУсього запусків: {len(raw)}')
    print('CSV:', OUTPUT / 'additional_runs.csv', OUTPUT / 'additional_summary.csv', sep='\n')


if __name__ == '__main__':
    main()
