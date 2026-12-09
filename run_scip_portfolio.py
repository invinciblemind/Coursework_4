#!/usr/bin/env python3
"""Запуск SCIP по схеме "задача за задачей, все 64 упорядочения каждой задачи".

Для каждой задачи (граф из --graphs-dir, в порядке возрастания числа вершин):
  1. одновременно запускаются 10 исходных упорядочений (5 порядков x {tr, no_tr}, без tb);
  2. остальные 54 (tb и случайные перестановки) ждут в общей очереди; как только любой процесс
     завершается, на его место стартует следующее упорядочение из очереди (всего не больше --jobs
     одновременных процессов, по умолчанию 10);
  3. к следующей задаче переходим только когда выполнены ВСЕ упорядочения текущей.
Упорядочение = (комбинация, порядок): комбинации new_{tr|no_tr}_{tb|no_tb}, порядки default, tiers,
reverse_tiers, up_right, down_left, rand2..rand993 (16 штук) -> 64 на задачу.

Пишется:
  <base>/logs/<комбинация>/<граф>_<порядок>_input.log   (stdout SCIP, перезаписывается)
  <base>/outs/<комбинация>/<граф>_<порядок>_input.txt   (-l файл SCIP; можно отключить --no-outs)
  <base>/events/<граф>.jsonl   события start/done/aborted с метками времени - для plot_portfolio.py
Расположение (как на сервере): скрипт лежит в корне SCIP, рядом bin/scip, only_time.set, claude_mix/,
experiments/claude_mix_2/{inputs,logs,outs,plots}.

Возобновление: --skip-done пропускает завершённые эксперименты (в логе есть "problem is solved", либо
"time limit reached" / "memory limit reached"); задачи, у которых завершены все 64, пропускаются целиком.
Остановка: Ctrl+C / SIGTERM / SIGHUP - дочерние SCIP останавливаются, незавершённые не считаются готовыми.

Примеры:
  python3 run_scip_portfolio.py --skip-done --time-limit 3600 --mem-limit 3000
  python3 run_scip_portfolio.py --dry-run
  python3 run_scip_portfolio.py --max-n 10 --limit-tasks 1          # пробный прогон
"""
import argparse
import json
import random
import re
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORIG_SORTS = ["default", "tiers", "reverse_tiers", "up_right", "down_left"]
RAND_SEEDS = [2, 5, 7, 11, 12, 21, 42, 67, 99, 256, 993]
ALL_SORTS = ORIG_SORTS + [f"rand{s}" for s in RAND_SEEDS]


def combo(tr: bool, tb: bool) -> str:
    return f"new_{'tr' if tr else 'no_tr'}_{'tb' if tb else 'no_tb'}"


C_NN, C_TN, C_NB, C_TB = combo(False, False), combo(True, False), combo(False, True), combo(True, True)


def base_variants():
    """10 исходных упорядочений: 5 порядков x {no_tr, tr}, без tb."""
    return [(c, s) for c in (C_NN, C_TN) for s in ORIG_SORTS]


def queue_variants(order: str, seed: int):
    """Остальные 54 упорядочения в порядке очереди."""
    base = set(base_variants())
    if order == "tb-first":  # сначала tb для исходных порядков, затем случайные порядки по сидам
        q = [(c, s) for s in ORIG_SORTS for c in (C_NB, C_TB)]
        q += [(c, f"rand{sd}") for sd in RAND_SEEDS for c in (C_NN, C_TN, C_NB, C_TB)]
    elif order == "by-sort":
        q = [(c, s) for s in ALL_SORTS for c in (C_NN, C_TN, C_NB, C_TB) if (c, s) not in base]
    elif order == "shuffle":
        q = [(c, s) for s in ALL_SORTS for c in (C_NN, C_TN, C_NB, C_TB) if (c, s) not in base]
        random.Random(seed).shuffle(q)
    else:
        raise ValueError(order)
    assert len(q) == 54 and not (set(q) & base), len(q)
    return q


def graph_size(path: Path) -> int:
    parts = path.stem.split("_")
    if len(parts) > 2 and parts[1].isdigit():
        return int(parts[1])
    return sum(1 for ln in path.read_text().splitlines() if ln.strip()) - 1


FINISHED_MARKERS = ("problem is solved", "time limit reached", "memory limit reached")


def log_status(log: Path):
    """Строка 'SCIP Status' лога или None."""
    try:
        text = log.read_text(errors="replace")
    except OSError:
        return None
    m = re.findall(r"SCIP Status\s*:\s*(.*)", text)
    return m[-1].strip() if m else None


def is_finished(log: Path) -> bool:
    st = log_status(log)
    return bool(st) and any(mk in st for mk in FINISHED_MARKERS)


def solve_time(log: Path):
    try:
        m = re.findall(r"Solving Time \(sec\)\s*:\s*([\d.]+)", log.read_text(errors="replace"))
    except OSError:
        return None
    return float(m[-1]) if m else None


class Runner:
    def __init__(self, args):
        self.a = args
        self.base = Path(args.base) if Path(args.base).is_absolute() else ROOT / args.base
        self.stop = False
        self.running = {}  # proc -> (graph, variant, t0)
        self.settings = self.make_settings()
        self.scip = args.scip or str(ROOT / "bin" / "scip")

    # ---- настройки SCIP: only_time.set + лимиты
    def make_settings(self) -> Path:
        src = ROOT / "only_time.set"
        lines = src.read_text().splitlines() if src.is_file() else []
        extra = []
        if self.a.time_limit:
            extra.append(f"limits/time = {self.a.time_limit}")
        if self.a.mem_limit:
            extra.append(f"limits/memory = {self.a.mem_limit}")
        if not extra:
            return src
        self.base.mkdir(parents=True, exist_ok=True)
        out = self.base / "scip_run.set"
        out.write_text("\n".join(lines + extra) + "\n")
        return out

    # ---- пути
    def lp(self, g, v):
        return self.base / "inputs" / v[0] / "order" / f"{g}_{v[1]}_input.lp"

    def log(self, g, v):
        return self.base / "logs" / v[0] / f"{g}_{v[1]}_input.log"

    def out(self, g, v):
        return self.base / "outs" / v[0] / f"{g}_{v[1]}_input.txt"

    def events(self, g):
        return self.base / "events" / f"{g}.jsonl"

    def emit(self, g, **ev):
        p = self.events(g)
        p.parent.mkdir(parents=True, exist_ok=True)
        ev.update(t=time.time(), graph=g)
        with open(p, "a") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    # ---- запуск/остановка процессов
    def start(self, g, v):
        log, out = self.log(g, v), self.out(g, v)
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [self.scip, "-s", str(self.settings)]
        if not self.a.no_outs:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.unlink(missing_ok=True)  # SCIP дописывает в -l файл
            cmd += ["-l", str(out)]
        cmd += ["-f", str(self.lp(g, v))]
        with open(log, "w") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        self.running[proc] = (g, v, t0)
        self.emit(g, event="start", combo=v[0], sort=v[1])
        return proc

    def abort_all(self):
        for proc, (g, v, t0) in list(self.running.items()):
            proc.terminate()
        for proc, (g, v, t0) in list(self.running.items()):
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            self.emit(g, event="aborted", combo=v[0], sort=v[1])
        self.running.clear()

    def handle_signal(self, signum, frame):
        self.stop = True

    # ---- одна задача
    def run_task(self, g, n, variants_todo, total):
        """variants_todo - в порядке очереди (первые 10 - исходные). Возвращает False при остановке."""
        a = self.a
        queue = deque(variants_todo)
        t_task = time.time()
        self.emit(g, event="task_start", n=n, todo=len(queue), total=total, jobs=a.jobs)
        print(f"[{time.strftime('%H:%M:%S')}] ЗАДАЧА {g} (N={n}): к запуску {len(queue)} из {total}", flush=True)
        done = 0
        while queue or self.running:
            while queue and len(self.running) < a.jobs and not self.stop:
                self.start(g, queue.popleft())
            if self.stop:
                print("Получен сигнал остановки: завершаю дочерние процессы...", flush=True)
                self.abort_all()
                return False
            time.sleep(a.poll)
            for proc in list(self.running):
                rc = proc.poll()
                if rc is None:
                    continue
                g_, v, t0 = self.running.pop(proc)
                dur = time.time() - t0
                st = log_status(self.log(g_, v)) or f"нет статуса (rc={rc})"
                self.emit(g_, event="done", combo=v[0], sort=v[1], rc=rc, status=st, wall=dur,
                          solve_time=solve_time(self.log(g_, v)))
                done += 1
                print(f"[{time.strftime('%H:%M:%S')}]   готово {done}/{len(variants_todo)} {v[0]} {v[1]}: "
                      f"{dur:.1f} с, {st}", flush=True)
        print(f"[{time.strftime('%H:%M:%S')}] задача {g} завершена за {time.time() - t_task:.0f} с", flush=True)
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="experiments/claude_mix_2", help="папка набора: inputs/ logs/ outs/ events/")
    ap.add_argument("--graphs-dir", default="claude_mix")
    ap.add_argument("--jobs", "-j", type=int, default=10, help="одновременных процессов SCIP")
    ap.add_argument("--queue-order", choices=["tb-first", "by-sort", "shuffle"], default="tb-first")
    ap.add_argument("--queue-seed", type=int, default=1, help="для --queue-order shuffle")
    ap.add_argument("--skip-done", action="store_true", help="пропускать завершённые эксперименты")
    ap.add_argument("--time-limit", type=int, default=0, help="limits/time (с) для каждого запуска; 0 - без лимита")
    ap.add_argument("--mem-limit", type=int, default=0, help="limits/memory (МБ) для каждого запуска; 0 - без лимита")
    ap.add_argument("--no-outs", action="store_true", help="не писать -l файлы (outs дублируют лог)")
    ap.add_argument("--min-n", type=int, default=0)
    ap.add_argument("--max-n", type=int, default=10 ** 9)
    ap.add_argument("--only", default="", help="имена задач через запятую")
    ap.add_argument("--limit-tasks", type=int, default=0, help="обработать не больше N задач (проба)")
    ap.add_argument("--scip", default="", help="путь к бинарнику scip (по умолчанию <корень>/bin/scip)")
    ap.add_argument("--poll", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gdir = Path(args.graphs_dir) if Path(args.graphs_dir).is_absolute() else ROOT / args.graphs_dir
    runner = Runner(args)
    only = {x for x in args.only.split(",") if x}
    tasks = sorted(((graph_size(p), p.stem) for p in gdir.glob("*.txt")), key=lambda x: (x[0], x[1]))
    tasks = [(n, g) for n, g in tasks if args.min_n <= n <= args.max_n and (not only or g in only)]
    order = base_variants() + queue_variants(args.queue_order, args.queue_seed)
    plan, no_lp = [], 0
    for n, g in tasks:
        missing = [v for v in order if not runner.lp(g, v).is_file()]
        todo = [v for v in order if v not in missing]
        if args.skip_done:
            todo = [v for v in todo if not is_finished(runner.log(g, v))]
        if len(missing) == len(order):
            no_lp += 1
            continue
        if missing:
            print(f"[!] {g}: нет {len(missing)} из {len(order)} .lp (например {missing[0]}), они пропускаются", file=sys.stderr)
        if todo:
            plan.append((n, g, todo))
    if no_lp:
        print(f"Пропущено задач без единого .lp в {runner.base.name}/inputs: {no_lp}", file=sys.stderr)
    if args.limit_tasks:
        plan = plan[:args.limit_tasks]
    total_exp = sum(len(t) for _, _, t in plan)
    print(f"Задач к запуску: {len(plan)}, экспериментов: {total_exp}, параллельно: {args.jobs}, "
          f"лимит времени: {args.time_limit or 'нет'}, памяти: {args.mem_limit or 'нет'} МБ", flush=True)
    if args.dry_run:
        for n, g, todo in plan[:5]:
            print(f"  N={n} {g}: {len(todo)} экспериментов; первые 12: " + ", ".join(f"{c[4:]}/{s}" for c, s in todo[:12]))
        return

    for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sg, runner.handle_signal)
    t_all = time.time()
    for i, (n, g, todo) in enumerate(plan, 1):
        print(f"\n=== задача {i}/{len(plan)} ===", flush=True)
        if not runner.run_task(g, n, todo, len(order)):
            sys.exit(130)
    print(f"\nВсё завершено за {time.time() - t_all:.0f} с", flush=True)


if __name__ == "__main__":
    main()
