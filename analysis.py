"""Metrics for a single recorded optimization run."""
import math


def metrics(result, tolerance=1e-6):
    target = 1.0 if result['function'].lower() == 'rosenbrock' else 0.0
    history = [abs(float(v)) for v in result['history']]
    error = abs(float(result['error']))
    first = next((i+1 for i,v in enumerate(result['exact_errors']) if v <= tolerance), None)
    return dict(error=error, time=float(result['time']),
                evaluations=int(result['evaluations']),
                distance=math.dist(result['best_solution'], [target]*result['dimension']),
                improvement=100*(1-error/history[0]) if history and history[0]>0 else None,
                first=first, first_time=result['exact_times'][first-1] if first else None)


def report(results, tolerance=1e-6):
    if not results:
        return 'Немає результатів.'
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Точність має бути додатним скінченним числом.')
    data = {name: metrics(r, tolerance) for name, r in results.items()}
    r = next(iter(results.values()))
    lines = [f"{r['function']} | D={r['dimension']} | Seed={r['seed']}",
             f'Поріг аналізу: {tolerance:.3e}', '']
    for name, m in data.items():
        lines += [name, f"  Похибка: {m['error']:.8e}",
                  f"  Відстань до глобального мінімуму: {m['distance']:.8e}",
                  f"  Час: {m['time']:.6f} с; обчислень: {m['evaluations']}",
                  '  Покращення: ' + (("<100% (округлення)" if m['error']>0 and round(m['improvement'],8)==100 else f"{m['improvement']:.8f}%") if m['improvement'] is not None else 'не визначено (початкова похибка нульова)'),
                  '  Задана точність: ' + ('досягнуто' if m['error'] <= tolerance else 'не досягнуто'),
                  f"  Причина завершення: {results[name]['stop_reason']} (поріг запуску {results[name]['run_tolerance']:.3e})",
                  f"  Крок: {results[name]['iterations']}",
                  '  Час до точності: '+(f"{m['first_time']:.6f} с" if m['first_time'] is not None else 'не досягнуто'),
                  '  Перша зафіксована точність: ' + (str(m['first'])+' обчислень' if m['first'] is not None else 'не зафіксовано'), '']
    if len(data)>1:
        for key, label in [('error','Найменша похибка'),('time','Найменший час'),('evaluations','Найменше обчислень'),('distance','Найменша відстань')]:
            best=min(m[key] for m in data.values())
            lines.append(label+': '+', '.join(n for n,m in data.items() if m[key]==best))
        common=min(m['evaluations'] for m in data.values())
        lines += ['', 'Порівняння за спільним бюджетом (до '+str(common)+' обчислень):']
        for name,r in results.items():
            vals=r['exact_errors'][:common]
            lines.append(f'  {name}: '+(f'{min(vals):.8e}' if vals else 'немає зафіксованого стану'))
        lines.append('Бюджети однакові.' if len({m['evaluations'] for m in data.values()})==1 else 'Увага: кінцеві бюджети різні; кінцева похибка сама по собі не визначає ефективність.')
    lines += ['', 'Карта показує координати, а похибка — значення функції. Маркери можуть перекриватися.']
    if r['function'].lower()=='rosenbrock':
        lines.append('Rosenbrock має вузьку вигнуту долину: навіть мале відхилення від неї може збільшити похибку.')
    lines += ['Час включає збереження станів для анімації. Поріг перевіряється після кожного обчислення.', 'Це один запуск. Для загальних висновків потрібні повторні запуски з різними Seed.']
    return '\n'.join(lines)
