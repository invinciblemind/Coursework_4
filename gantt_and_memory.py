#!/usr/bin/env python3
"""Диаграмма Ганта и память по готовому логу SCIP."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

from check_makespan_lb import LOG_NAME, read_optimum
from gantt_scip import memory_intervals, memory_profile, plt, read_graph
from make_input_lower_bound_no_M import GRAPH_RE


ROOT = Path(__file__).resolve().parent
SOLUTION = re.compile(r"^objective value:[ \t]*(\S+)", re.M)
ASSIGNMENT = re.compile(r"p_(\d+)_(\d+)")
START = re.compile(r"s_(\d+)")
COLORS = [(1, 0, 0), (0.5, 1, 0), (0, 1, 1), (1, 0, 1), (1, 0.5, 0), (0, 1, 0),
          (0, 0.5, 1), (1, 0, 0.5), (0.9, 0.9, 0.1), (0.5, 0, 1), (0, 1, 0.5), (0, 0, 1)]


def draw_horiz_arrow(ax, from_vertex, to_vertex, schedule, makespan, color='blue', style='->'):
    """Прямая линия"""
    from_coords = get_task_coordinates(schedule, from_vertex)
    to_coords = get_task_coordinates(schedule, to_vertex)
    
    arrow = FancyArrowPatch(
        (max(from_coords['x_finish'] - makespan * 0.015, from_coords['x_center']), from_coords['y_center'] + 0.1),
        (min(to_coords['x_start'] + makespan * 0.015, to_coords['x_center']), to_coords['y_center'] + 0.1),
        arrowstyle=style,
        color=color,
        linewidth=1,
        mutation_scale=11,
        connectionstyle="arc3,rad=0"
    )
    ax.add_patch(arrow)

def get_task_coordinates(schedule, vertex):
    """Получить координаты задачи на Gantt-диаграмме"""
    params = schedule[vertex]
    proc = params['processor']
    start = params['start']
    finish = params['finish']
    duration = finish - start
    
    # Y-координата: процессоры идут сверху вниз, но с инвертированной осью
    y_center = 0.75 + proc  # Центр полосы
    y_top = y_center + 0.25  # Верх полосы
    y_bottom = y_center - 0.25  # Низ полосы
    
    return {
        'start': start,
        'finish': finish,
        'duration': duration,
        'x_center': start + duration/2,
        'x_start': start,
        'x_finish': finish,
        'y_center': y_center,
        'y_top': y_top,
        'y_bottom': y_bottom
    }

def draw_vertical_arrow(ax, from_vertex, to_vertex, schedule, color='red', style='->'):
    """Вертикальная стрелка между задачами"""
    from_coords = get_task_coordinates(schedule, from_vertex)
    to_coords = get_task_coordinates(schedule, to_vertex)
    
    y1, y2 = (from_coords['y_bottom'] + 0.02, to_coords['y_top'] - 0.04) if from_coords['y_center'] > to_coords['y_center'] else (from_coords['y_top'] - 0.03, to_coords['y_bottom'] + 0.03)
    
    arrow = FancyArrowPatch(
        (from_coords['x_finish'], y1),
        (to_coords['x_start'], y2),
        arrowstyle=style,
        color=color,
        linewidth=1,
        mutation_scale=11,
        connectionstyle="arc3,rad=0"  # rad=0 для прямой
    )
    ax.add_patch(arrow)

def draw_diagonal_arrow(ax, from_vertex, to_vertex, schedule, color='blue', style='->'):
    """Диагональная стрелка (прямая линия)"""
    from_coords = get_task_coordinates(schedule, from_vertex)
    to_coords = get_task_coordinates(schedule, to_vertex)
    
    y1, y2 = (from_coords['y_bottom'] + 0.02, to_coords['y_top'] - 0.04) if from_coords['y_center'] > to_coords['y_center'] else (from_coords['y_top'] - 0.03, to_coords['y_bottom'] + 0.03)
    
    arrow = FancyArrowPatch(
        (from_coords['x_finish'], y1),
        (to_coords['x_start'] + 0.1, y2),
        arrowstyle=style,
        color=color,
        linewidth=1,
        mutation_scale=11,
        connectionstyle="arc3,rad=0"
    )
    ax.add_patch(arrow)

def draw_arc_arrow(ax, from_vertex, to_vertex, schedule, makespan_limit, color='green', style='->', curvature=0.3):
    """Дугообразная стрелка"""
    from_coords = get_task_coordinates(schedule, from_vertex)
    to_coords = get_task_coordinates(schedule, to_vertex)
    
    length = to_coords['x_start'] - from_coords['x_finish']
    
    arrow = FancyArrowPatch(
        (from_coords['x_finish'] - 0.1, from_coords['y_bottom']),
        (to_coords['x_start'] + 0.2, to_coords['y_bottom']),
        arrowstyle=style,
        color=color,
        linewidth=1,
        mutation_scale=11,
        connectionstyle=f"arc3,rad={-curvature / (length**1.2) * makespan_limit / 5}"  # положительное значение = дуга вверх
    )
    ax.add_patch(arrow)

def draw_vert_arc_arrow(ax, from_vertex, to_vertex, schedule, color='green', style='->', curvature=0.3):
    """Дугообразная стрелка"""
    from_coords = get_task_coordinates(schedule, from_vertex)
    to_coords = get_task_coordinates(schedule, to_vertex)
    
    arrow = FancyArrowPatch(
        (from_coords['x_finish'], from_coords['y_bottom']),
        (to_coords['x_start'], to_coords['y_bottom']),
        arrowstyle=style,
        color=color,
        linewidth=1,
        mutation_scale=11,
        connectionstyle=f"arc3,rad={-curvature}"  # положительное значение = дуга вверх
    )
    ax.add_patch(arrow)


def read_schedule(log, durations, processors, *, relaxed=False):
    optimum = read_optimum(log)
    if optimum is None:
        raise ValueError(f"{log}: нет доказанного оптимума SCIP")

    content = log.read_text(errors="replace")
    matches = list(SOLUTION.finditer(content))
    if not matches:
        raise ValueError(f"{log}: нет напечатанного решения SCIP (команда display solution)")
    solution = matches[-1]
    if abs(float(solution[1]) - optimum) > 1e-6:
        raise ValueError(f"{log}: значение напечатанного решения расходится с оптимумом {optimum}")

    starts, assignments = {}, {}
    for line in content[solution.end():].splitlines():
        if line.strip() == "Statistics" or line.lstrip().startswith("SCIP>"):
            break
        fields = line.split()
        if len(fields) < 2:
            continue
        name, raw = fields[:2]
        start = START.fullmatch(name)
        assignment = ASSIGNMENT.fullmatch(name)
        if start:
            time = float(raw)
            integral = abs(time - round(time)) <= 1e-6
            if time < -1e-6 or (not relaxed and not integral):
                raise ValueError(f"{log}: некорректный старт {name} = {raw}")
            starts[start[1]] = round(time) if integral else time
        elif assignment and float(raw) > 0.5:
            processor, vertex = int(assignment[1]), assignment[2]
            if vertex in assignments or not 1 <= processor <= processors:
                raise ValueError(f"{log}: некорректное назначение {name} = {raw}")
            assignments[vertex] = processor - 1

    if set(assignments) != set(durations) or starts.keys() - durations.keys():
        raise ValueError(f"{log}: расписание неполное или не соответствует входному графу")
    schedule = {}
    by_processor = defaultdict(list)
    for vertex, duration in durations.items():
        start = starts.get(vertex, 0)  # SCIP не печатает нулевые переменные
        finish = start + duration
        processor = assignments[vertex]
        schedule[vertex] = dict(processor=processor, start=start, finish=finish)
        by_processor[processor].append((start, finish))
    if abs(max(task["finish"] for task in schedule.values()) - optimum) > 1e-6:
        raise ValueError(f"{log}: длительность восстановленного расписания расходится с ЦФ")
    for intervals in by_processor.values():
        ordered = sorted(intervals)
        if any(finish > next_start + 1e-6 for (_, finish), (next_start, _) in zip(ordered, ordered[1:])):
            raise ValueError(f"{log}: работы на одном процессоре пересекаются")
    return schedule, optimum


def draw(task, config, variant, durations, buffers, schedule, makespan, processors, memory):
    edges = {(v, child) for v, bufs in buffers.items() for _, children in bufs for child in children}
    for v, child in edges:
        if schedule[v]["finish"] > schedule[child]["start"] + 1e-6:
            raise ValueError(f"В расписании нарушена зависимость {v} → {child}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True, layout="constrained")
    limit = max(1, makespan) * 1.03
    for vertex, item in schedule.items():
        y = 0.5 + item["processor"]
        start, duration = item["start"], durations[vertex]
        ax1.broken_barh([(start, duration)], (y, 0.5), facecolors=COLORS[int(vertex) % len(COLORS)],
                        edgecolors="white", linewidth=0.8)
        ax1.text(start + duration / 2, y + 0.25, vertex, ha="center", va="center",
                 color="white", fontweight="bold")
    for vertex in sorted(schedule.keys() - {child for _, child in edges}, key=int):
        coords = get_task_coordinates(schedule, vertex)
        x, y = coords["x_center"], coords["y_bottom"]
        width = max(makespan * 0.01, 1)
        height = max(0.05 * (processors + 0.5), 0.15)
        ax1.add_patch(Polygon([(x - width / 2, y - height), (x + width / 2, y - height), (x, y)],
                              closed=True, color="black", alpha=0.5))
    for v, child in sorted(edges):
        step = abs(schedule[v]["processor"] - schedule[child]["processor"])
        adjacent = abs(schedule[v]["finish"] - schedule[child]["start"]) <= 1e-6
        if adjacent and step == 0:
            draw_horiz_arrow(ax1, v, child, schedule, makespan, color="black")
        elif adjacent and step == 1:
            draw_vertical_arrow(ax1, v, child, schedule, color="black")
        elif adjacent:
            draw_vert_arc_arrow(ax1, v, child, schedule, color="black", curvature=0.2)
        elif step == 0:
            draw_arc_arrow(ax1, v, child, schedule, limit, color="black", curvature=0.5)
        else:
            draw_diagonal_arrow(ax1, v, child, schedule, color="black")

    ax1.set_yticks([0.75 + k for k in range(processors)],
                   [f"Процессор {k + 1}" for k in range(processors)])
    ax1.set_ylim(processors + 0.5, 0)
    ax1.grid(axis="x", linestyle="--", alpha=0.6)
    ax1.set_title(f"{task} · {config}/{variant} · длительность {makespan}", fontweight="bold")

    starts = {v: item["start"] for v, item in schedule.items()}
    peak = 0
    for a, b, active in memory_profile(memory_intervals(durations, buffers, starts)):
        bottom = 0
        for vertex, index, size in active:
            ax2.add_patch(Rectangle((a, bottom), b - a, size, facecolor="dodgerblue",
                                    edgecolor="black", linewidth=1, alpha=0.7))
            '''
            if b - a >= 0.02 * makespan and size >= 0.02 * memory:
                ax2.text((a + b) / 2, bottom + size / 2, f"{vertex}:{index}",
                         ha="center", va="center", fontsize=6, fontweight="bold")
            '''
            ax2.text((a + b) / 2, bottom + size / 2, f"{vertex}:{index}",
                         ha="center", va="center", fontsize=6, fontweight="bold")
            bottom += size
        peak = max(peak, bottom)
    ax2.axhline(memory, color="red", linewidth=1, label=f"M = {memory}")
    ax2.set_xlim(0, limit)
    ax2.set_ylim(0, max(1, memory, peak) * 1.1)
    ax2.set_xlabel("Время")
    ax2.set_ylabel("Память")
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right")
    return fig, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", help="имя задачи, например layered_15_1_5_333")
    parser.add_argument("--config", default="new_tr_tb", help="подпапка внутри каталога логов")
    parser.add_argument("--variant", default="default", help="перестановка, например rand42")
    parser.add_argument("--relaxed", action="store_true", help="использовать решение без ограничений памяти из logs_lb")
    parser.add_argument("--logs-dir", type=Path, help="заменить стандартный каталог logs или logs_lb")
    parser.add_argument("--graphs-dir", type=Path, default=ROOT / "claude_mix")
    parser.add_argument("--log", type=Path, help="явный путь к логу, имя задачи определяется из имени файла")
    parser.add_argument("--output", "-o", type=Path, help="куда записать PNG")
    args = parser.parse_args()
    task, config, variant = args.task, args.config, args.variant
    if args.log:
        match = LOG_NAME.fullmatch(args.log.name)
        if match is None:
            parser.error("--log: ожидалось имя <задача>_<перестановка>_input.log")
        log_task, variant = match.groups()
        if task is None:
            task = log_task
        config = args.log.parent.name
    params = GRAPH_RE.fullmatch(task or "")
    if params is None:
        parser.error("укажите полное имя графа с типом буферов, P и M для расчёта памяти")
    processors, memory = int(params["p"]), int(params["m"])
    short_task = f"{params['graph']}_{params['p']}"
    relaxed = args.relaxed or bool(args.logs_dir and args.logs_dir.name == "logs_lb")
    if args.log:
        if log_task not in (task, short_task):
            parser.error("лог относится к другому графу или числу процессоров")
        relaxed = relaxed or log_task == short_task or args.log.parent.parent.name == "logs_lb"
    logs_dir = args.logs_dir or ROOT / "experiments/claude_mix_2" / ("logs_lb" if relaxed else "logs")
    log_stem = short_task if relaxed else task
    log = args.log or logs_dir / config / f"{log_stem}_{variant}_input.log"
    graph = args.graphs_dir / f"{task}.txt"
    output = args.output or ROOT / "gantt" / f"{task}_{log.parent.parent.name}_{config}_{variant}.png"
    try:
        durations, buffers = read_graph(graph)
        schedule, makespan = read_schedule(log, durations, processors, relaxed=relaxed)
        fig, peak = draw(task, config, variant, durations, buffers, schedule, makespan, processors, memory)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300, bbox_inches="tight")
        plt.close(fig)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{output} · длительность {makespan} · пик памяти {peak} / {memory}")


if __name__ == "__main__":
    main()
