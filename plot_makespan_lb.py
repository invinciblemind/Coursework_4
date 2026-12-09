#!/usr/bin/env python3
"""Compare matched SCIP runs and plot the speedup including the LB computation."""

import argparse
import csv
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import median

import make_input_times_step3 as generator
from check_makespan_lb import LOG_NAME, model_key, read_optimum_and_time
from plot_pm_grid import CFG, CFG_COLOR, CFG_LABEL, ROOT, SORTS, plt


SUFFIX = "_makespan_lb"


def collect(base):
    for config in CFG:
        for path in sorted((base / "logs2" / (config + SUFFIX)).glob("*_input.log")):
            match = LOG_NAME.fullmatch(path.name)
            if match is None:
                raise ValueError(f"Неизвестный формат имени лога: {path}")
            task, sort = match.groups()
            graph, p, m = task.rsplit("_", 2)
            row = dict(graph=graph, P=int(p), M=int(m), config=config, sort=sort)
            problems = []
            for series, log in (
                ("old", base / "logs" / config / path.name),
                ("lb", base / "logs_lb" / config / path.name),
                ("new", path),
            ):
                objective, time = read_optimum_and_time(log) if log.is_file() else (None, None)
                row[f"{series}_objective"] = objective
                row[f"{series}_seconds"] = time
                if objective is None:
                    problems.append(f"{series}_{'unfinished' if log.is_file() else 'missing'}")
            old, new, lb = (row[f"{series}_objective"] for series in ("old", "new", "lb"))
            if old is not None and new is not None and old != new:
                problems.append("objective_mismatch")
            if lb is not None and any(opt is not None and lb > opt for opt in (old, new)):
                problems.append("invalid_lb")
            if not problems:
                old_time, lb_time, new_time = (row[f"{series}_seconds"] for series in ("old", "lb", "new"))
                if None in (old_time, lb_time, new_time) or old_time <= 0 or new_time <= 0 or lb_time < 0:
                    problems.append("invalid_time")
            row["status"] = ";".join(problems) or "ok"
            yield row


def share_lb_cost(rows, graphs):
    keys, groups = {}, defaultdict(list)
    for row in rows:
        graph, p, m = row["graph"], row["P"], row["M"]
        stem = f"{graph}_{p}_{m}"
        if stem not in keys:
            generator.times, generator.bfrs = {}, {}
            _, _, children, _ = generator.read_parser_input(str(graphs / f"{stem}.txt"), "default")
            keys[stem] = model_key(p, generator.times, children)
        family, buffer = graph.split("_", 2)[:2], graph.split("_", 2)[2]
        group = (*family, p, row["config"], row["sort"])
        groups[group].append((buffer, keys[stem], row))

    spreads = []
    for group, members in groups.items():
        variants = {(buffer, row["M"]) for buffer, _, row in members}
        if (len(members) != 6 or len(variants) != 6
                or Counter(buffer for buffer, _ in variants) != {"1": 3, "N_uniform": 3}):
            raise ValueError(f"{group}: нужна полная группа из шести логов")
        if len({key for _, key, _ in members}) != 1:
            raise ValueError(f"{group}: разные графы или длительности в релаксации")
        if len({row["lb_objective"] for _, _, row in members if row["lb_objective"] is not None}) > 1:
            raise ValueError(f"{group}: разные оптимумы релаксации")
        times = [row["lb_seconds"] for _, _, row in members]
        if all(time is not None and time > 0 for time in times):
            spreads.append(max(times) / min(times))
        source = min((row for buffer, _, row in members if buffer == "1"), key=lambda row: row["M"])
        source_time = source["lb_seconds"]
        for _, _, row in members:
            row["lb_reference_task"] = f'{source["graph"]}_{source["P"]}_{source["M"]}'
            row["lb_reference_seconds"] = source_time
            row["lb_share_seconds"] = row["total_seconds"] = row["speedup"] = None
            if row["status"] == "ok":
                if source_time is None or source_time < 0:
                    row["status"] = "invalid_lb_reference_time"
                    continue
                row["lb_share_seconds"] = source_time / len(members)
                row["total_seconds"] = row["new_seconds"] + row["lb_share_seconds"]
                ratio = row["old_seconds"] / row["total_seconds"]
                row["speedup"] = 1.0 if isclose(ratio, 1.0, rel_tol=1e-12) else ratio
    return len(groups), spreads


def plot_graph(graph, cells, out, limits):
    processors = sorted({p for p, _ in cells})
    memory = sorted({m for _, m in cells})
    fig, axes = plt.subplots(len(processors), len(memory), figsize=(15, 11),
                            sharey=True, squeeze=False, layout="constrained")
    for p, axes_row in zip(processors, axes):
        for m, ax in zip(memory, axes_row):
            ax.set_title(f"P={p}, M={m}")
            ax.set_yscale("log")
            ax.set_ylim(*limits)
            ax.axhline(1, color="#666", lw=1)
            ax.grid(axis="y", alpha=0.25)
            ax.set_xlim(-0.55, 1.55)
            labels = []
            for index, config in enumerate(CFG):
                values = {row["sort"]: row["speedup"] for row in cells.get((p, m), [])
                          if row["config"] == config and row["speedup"] is not None}
                offsets = [-0.28 + 0.56 * i / (len(SORTS) - 1) for i in range(len(SORTS))]
                ax.scatter([index + x for sort, x in zip(SORTS, offsets) if sort in values],
                           [values[sort] for sort in SORTS if sort in values],
                           color=CFG_COLOR[config], s=21, edgecolors="#333", linewidths=0.35, zorder=3)
                label = CFG_LABEL[config]
                if values:
                    center = median(values.values())
                    ax.hlines(center, index - 0.34, index + 0.34, color="black", lw=2, zorder=4)
                    label += f"\nмедиана ×{center:.2f} · {len(values)}/{len(SORTS)}"
                else:
                    label += "\nнет сопоставимых прогонов"
                labels.append(label)
            ax.set_xticks(range(len(CFG)), labels)
    fig.suptitle(f"{graph} · ускорение при одном расчёте LB на шесть задач")
    fig.supylabel("Время без оценки / (время решения с оценкой + время расчёта LB / 6)")
    fig.savefig(out / f"pmgrid_{graph}.png", dpi=110)
    plt.close(fig)


def summarize(rows, label):
    values = [r for r in rows if r["speedup"] is not None]
    ratios = [r["speedup"] for r in values]
    if not ratios:
        return f"{label}: нет сопоставимых времён"
    old = sum(r["old_seconds"] for r in values)
    total = sum(r["total_seconds"] for r in values)
    main = sum(r["new_seconds"] for r in values)
    return (f"{label}: n={len(values)}, быстрее={sum(v > 1 for v in ratios)}, "
            f"равно={sum(v == 1 for v in ratios)}, медленнее={sum(v < 1 for v in ratios)}, "
            f"медиана ×{median(ratios):.4f}, отношение сумм ×{old / total:.4f}, "
            f"без учёта расчёта LB (отношение сумм) ×{old / main:.4f}, "
            f"сумма секунд: {old:.2f} / ({total-main:.2f} + {main:.2f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "experiments/claude_mix_2")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--graphs", type=Path, default=ROOT / "claude_mix")
    args = parser.parse_args()
    out = args.out or args.base / "makespan_lb_comparison"
    rows = list(collect(args.base))
    if not rows:
        parser.error(f"Нет логов с оценкой в {args.base / 'logs2'}")
    group_count, spreads = share_lb_cost(rows, args.graphs)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    statuses = Counter(row["status"] for row in rows)
    compared = sum(row["old_objective"] is not None and row["new_objective"] is not None for row in rows)
    mismatches = sum("objective_mismatch" in row["status"] for row in rows)
    report = [f"Логов logs2: {len(rows)}. Пар с доказанной ЦФ: {compared}. Расхождений ЦФ: {mismatches}.",
              f"Групп из 6 с одинаковой релаксацией: {group_count}.",
              f"Статусы: {dict(statuses)}", summarize(rows, "Все конфигурации")]
    if spreads:
        report.insert(2, f"Разброс max/min времени LB: в пределах 1% "
                      f"{sum(x <= 1.01 for x in spreads)}/{len(spreads)}, "
                      f"медиана ×{median(spreads):.4f}, максимум ×{max(spreads):.4f}.")
    for config in CFG:
        report.append(summarize([r for r in rows if r["config"] == config], config))
    report = "\n".join(report) + "\n"
    (out / "summary.txt").write_text(report)
    print(report, end="")
    if mismatches or any("invalid_lb" in status for status in statuses):
        raise SystemExit("Обнаружены расхождения ЦФ или недопустимые оценки. См. comparison.csv.")

    ratios = [row["speedup"] for row in rows if row["speedup"] is not None]
    if not ratios:
        raise SystemExit("Нет пригодных троек логов для графиков.")
    limits = (min(1, min(ratios)) / 1.1, max(1, max(ratios)) * 1.1)
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["graph"]][(row["P"], row["M"])].append(row)
    plots = out / "plots"
    plots.mkdir(exist_ok=True)
    for graph, cells in sorted(groups.items()):
        plot_graph(graph, cells, plots, limits)
    print(f"Графиков: {len(groups)}. Результаты: {out}")


if __name__ == "__main__":
    main()
