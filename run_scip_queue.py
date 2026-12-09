#!/usr/bin/env python3
"""Общая очередь экспериментов SCIP для всех графов из article_mix.

Каждый эксперимент = (граф, тип new_tr/new_no_tr, упорядочение). Эксперименты
сортируются по возрастанию числа вершин графа и выполняются пулом из N
параллельных процессов: как только один завершается, стартует следующий.
Все эксперименты каждого графа завершаются независимо (никто не убивается).

Запуск:  python3 run_scip_queue.py [-j 8] [--graphs-dir article_mix] [--skip-done] [--dry-run]
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

SCIP_DIR = Path(__file__).resolve().parent
TYPES = ["new_tr", "new_no_tr"]
VARIANTS = ["default", "up_right", "down_left", "tiers", "reverse_tiers"]


def graph_size(path: Path) -> int:
    """Число вершин: число между 1-м и 2-м '_' в имени, иначе число строк - 1."""
    parts = path.stem.split("_")
    if len(parts) > 2 and parts[1].isdigit():
        return int(parts[1])
    with open(path, encoding="utf-8", errors="replace") as f:
        return sum(1 for line in f if line.strip()) - 1


def is_finished(log: Path) -> bool:
    """Эксперимент завершён, если в логе есть строка 'SCIP Status : problem is solved'
    (прерванный/недописанный прогон такой строки не содержит)."""
    try:
        return "problem is solved" in log.read_text(errors="replace")
    except OSError:
        return False


def build_queue(graphs_dir: Path, skip_done: bool, base: Path):
    graphs = sorted((graph_size(p), p.stem) for p in graphs_dir.glob("*.txt"))
    queue = []
    for size, job in graphs:  # sorted: по размеру, затем по имени
        for typ in TYPES:
            for variant in VARIANTS:
                name = f"{job}_{variant}_input"
                lp = base / "inputs" / typ / "order" / f"{name}.lp"
                out = base / "outs" / typ / f"{name}.txt"
                log = base / "logs" / typ / f"{name}.log"
                if not lp.is_file():
                    print(f"[!] нет файла {lp}, пропуск", file=sys.stderr)
                    continue
                if skip_done and is_finished(log):
                    continue
                queue.append((size, job, typ, variant, lp, out, log))
    return queue


def start(exp):  # пути lp/out/log уже содержат base
    size, job, typ, variant, lp, out, log = exp
    out.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)  # SCIP дописывает в -l файл; убираем хвост прерванного прогона
    cmd = [str(SCIP_DIR / "bin" / "scip"), "-s", str(SCIP_DIR / "only_time.set"),
           "-l", str(out), "-f", str(lp)]
    logf = open(log, "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    logf.close()  # дочерний процесс держит свой дескриптор
    return proc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", "--jobs", type=int, default=8, help="параллельных процессов")
    ap.add_argument("--graphs-dir", default="article_mix")
    ap.add_argument("--base", default=".",
                    help="рабочая папка набора экспериментов: <base>/inputs, <base>/logs, <base>/outs "
                         "(по умолчанию корень SCIP - как раньше)")
    ap.add_argument("--skip-done", action="store_true",
                    help="пропускать уже завершённые эксперименты (в логе есть 'problem is solved'); незавершённые перезапускаются")
    ap.add_argument("--dry-run", action="store_true", help="только показать очередь")
    args = ap.parse_args()

    graphs_dir = Path(args.graphs_dir)
    if not graphs_dir.is_absolute():
        graphs_dir = SCIP_DIR / graphs_dir
    base = Path(args.base)
    if not base.is_absolute():
        base = SCIP_DIR / base
    queue = build_queue(graphs_dir, args.skip_done, base)
    total = len(queue)
    print(f"Экспериментов в очереди: {total}, параллельно: {args.jobs}", flush=True)

    if args.dry_run:
        for size, job, typ, variant, *_ in queue:
            print(size, job, typ, variant)
        return

    running = {}  # proc -> (exp, t0)
    pending = iter(queue)
    done = 0
    exhausted = False
    t_all = time.time()
    try:
        while running or not exhausted:
            while not exhausted and len(running) < args.jobs:
                exp = next(pending, None)
                if exp is None:
                    exhausted = True
                    break
                running[start(exp)] = (exp, time.time())
                print(f"[старт] n={exp[0]} {exp[1]} {exp[2]} {exp[3]}", flush=True)
            for proc in list(running):
                rc = proc.poll()
                if rc is not None:
                    exp, t0 = running.pop(proc)
                    done += 1
                    print(f"[готово {done}/{total}] n={exp[0]} {exp[1]} {exp[2]} {exp[3]} "
                          f"rc={rc} {time.time() - t0:.1f}с", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nПрерывание: останавливаю запущенные процессы...", flush=True)
        for proc in running:
            proc.terminate()
        for proc in running:
            proc.wait()
        sys.exit(130)
    print(f"Всё завершено за {time.time() - t_all:.0f}с", flush=True)


if __name__ == "__main__":
    main()
