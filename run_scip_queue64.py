#!/usr/bin/env python3
"""Общая очередь экспериментов SCIP: 128 упорядочений на задачу (64 при --seeds old), N процессов одновременно.

Все эксперименты всех задач стоят в одной очереди: задачи по возрастанию числа вершин, а внутри очереди
упорядочения каждой задачи идут подряд полным блоком из 128 вариантов (4 комбинации tr/tb x 32 порядка: 5 структурных
+ 27 случайных сидов; --seeds old оставляет прежние 11 сидов, т.е. 64 варианта).
Запускается --jobs процессов (по умолчанию 20); как только любой завершился, стартует следующий из очереди.
Информации о временах старта/завершения отдельно не собирается.

Измерение lb (флаг -lb генератора .lp): --lb yes запускает ТОЛЬКО новые папки inputs/new_*_lb (по 64 на задачу),
--lb no - старые, переименованные в new_*_no_lb, --lb both - оба набора (128 на задачу), --lb legacy (по умолчанию) -
старые имена без суффикса. Логи и outs пишутся в одноимённые подпапки logs/ и outs/.
Упорядочение = (комбинация, порядок): new_{tr|no_tr}_{tb|no_tb} x {default, tiers, reverse_tiers, up_right,
down_left, rand<сид>}; сиды: прежние 11 (2, 5, 7, 11, 12, 21, 42, 67, 99, 256, 993) и новые 16
(3, 4, 8, 13, 16, 32, 36, 47, 49, 64, 128, 512, 911, 999, 1000, 1024) - как RANDOM_SEEDS в make_input_times_step3.py.
Внутри блока задачи: сначала 10 исходных (tr/no_tr, без tb), затем tb для исходных порядков, затем случайные.

Пишется (как раньше):
  <base>/logs/<комбинация>/<граф>_<порядок>_input.log   (stdout SCIP, перезаписывается)
  <base>/outs/<комбинация>/<граф>_<порядок>_input.txt   (-l файл SCIP; отключается --no-outs)

Консоль: строка при старте и при завершении каждого эксперимента, а раз в --status-every секунд - сводка:
сколько готово/осталось, какая задача сейчас в работе, какие эксперименты идут и сколько секунд.

--skip-done пропускает завершённые эксперименты (в логе 'problem is solved', 'time limit reached' или
'memory limit reached'); недописанные (прерванные) запускаются заново.
Остановка: Ctrl+C / SIGTERM / SIGHUP - дочерние SCIP останавливаются, незавершённые не считаются готовыми.

Примеры:
  python3 run_scip_queue64.py --scip "$(which scip)" --skip-done
  python3 run_scip_queue64.py --scip "$(which scip)" --skip-done --time-limit 3600 --mem-limit 2000
  python3 run_scip_queue64.py --dry-run
"""
import argparse
import os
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
RAND_SEEDS_OLD = [2, 5, 7, 11, 12, 21, 42, 67, 99, 256, 993]
RAND_SEEDS_NEW = [3, 4, 8, 13, 16, 32, 36, 47, 49, 64, 128, 512, 911, 999, 1000, 1024]
RAND_SEEDS = RAND_SEEDS_OLD                     # по умолчанию (для скриптов анализа): прежние 64 упорядочения
ALL_SORTS = ORIG_SORTS + [f"rand{s}" for s in RAND_SEEDS]
C_NN, C_TN, C_NB, C_TB = "new_no_tr_no_tb", "new_tr_no_tb", "new_no_tr_tb", "new_tr_tb"
FINISHED_MARKERS = ("problem is solved", "time limit reached", "memory limit reached")


def lb_name(combo: str, lb: str) -> str:
    """Имя комбинации с измерением lb: legacy - без суффикса (старые папки), no - _no_lb, yes - _lb."""
    return combo + {"legacy": "", "no": "_no_lb", "yes": "_lb"}[lb]


def variants_order(kind: str, seed: int, lb: str = "legacy", seeds: str = "old"):
    """Все упорядочения задачи в порядке очереди (первые 10 - исходные).

    seeds: "old" - прежние 11 случайных сидов (64 упорядочения; это значение по умолчанию, на нём построены
    скрипты анализа), "all" - ещё и 16 новых сидов (128 упорядочений), "new" - только упорядочения с новыми сидами
    плюс ничего больше (4 x 16 = 64 варианта, без структурных).
    lb: "legacy" - имена комбинаций без суффикса (как раньше), "no" - с суффиксом _no_lb, "yes" - с _lb,
    "both" - сначала блок _lb, затем блок _no_lb."""
    if lb == "both":
        return variants_order(kind, seed, "yes", seeds) + variants_order(kind, seed, "no", seeds)
    cs = [lb_name(c, lb) for c in (C_NN, C_TN, C_NB, C_TB)]
    c_nn, c_tn, c_nb, c_tb = cs
    rseeds = {"old": RAND_SEEDS_OLD, "all": RAND_SEEDS_OLD + RAND_SEEDS_NEW, "new": RAND_SEEDS_NEW}[seeds]
    sorts = ([] if seeds == "new" else ORIG_SORTS) + [f"rand{sd}" for sd in rseeds]
    base = [] if seeds == "new" else [(c, s) for c in (c_nn, c_tn) for s in ORIG_SORTS]
    if kind == "tb-first":
        rest = [] if seeds == "new" else [(c, s) for s in ORIG_SORTS for c in (c_nb, c_tb)]
        rest += [(c, f"rand{sd}") for sd in rseeds for c in cs]
    else:
        rest = [(c, s) for s in sorts for c in cs if (c, s) not in set(base)]
        if kind == "shuffle":
            random.Random(seed).shuffle(rest)
    order = base + rest
    assert len(order) == 4 * len(sorts) and len(set(order)) == len(order)
    return order


def check_seeds_vs_generator():
    """Предупреждает, если сиды в этом скрипте не совпадают с RANDOM_SEEDS в make_input_times_step3.py."""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_gen_step3", ROOT / "make_input_times_step3.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        gen = set(mod.RANDOM_SEEDS)
    except Exception:  # noqa: BLE001 - генератора может не быть рядом (например, на сервере)
        return
    mine = set(RAND_SEEDS_OLD + RAND_SEEDS_NEW)
    if gen != mine:
        say(f"[!] сиды генератора и этого скрипта различаются: только в генераторе {sorted(gen - mine)}, "
            f"только здесь {sorted(mine - gen)}", file=sys.stderr)


def graph_size(path: Path) -> int:
    parts = path.stem.split("_")
    if len(parts) > 2 and parts[1].isdigit():
        return int(parts[1])
    return sum(1 for ln in path.read_text().splitlines() if ln.strip()) - 1


def log_status(log: Path):
    try:
        m = re.findall(r"SCIP Status\s*:\s*(.*)", log.read_text(errors="replace"))
    except OSError:
        return None
    return m[-1].strip() if m else None


def is_finished(log: Path) -> bool:
    st = log_status(log)
    return bool(st) and any(mk in st for mk in FINISHED_MARKERS)


def say(*a, file=None, **kw):
    """print, не падающий при закрытом выводе (например, после Ctrl+C умер tee в конвейере | tee)."""
    kw.pop("flush", None)
    try:
        print(*a, file=file or sys.stdout, flush=True, **kw)
    except (BrokenPipeError, OSError, ValueError):
        pass


def kill_all(running, state, grace=15.0):
    """Останавливает все процессы SCIP вместе с их группами: SIGTERM, через grace секунд (или при повторном
    Ctrl+C) - SIGKILL. Каждый SCIP запущен в своей сессии, поэтому сигнал шлём по группе (killpg)."""
    import signal as sg
    def send(sig):
        for proc in running:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, sig)
                except (ProcessLookupError, PermissionError):
                    try:
                        proc.send_signal(sig)
                    except Exception:  # noqa: BLE001
                        pass
    send(sg.SIGTERM)
    deadline = time.time() + grace
    while time.time() < deadline and not state.get("force") and any(p.poll() is None for p in running):
        time.sleep(0.2)
    if any(p.poll() is None for p in running):
        send(sg.SIGKILL)
    for proc in running:
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            pass


def fmt_t(sec: float) -> str:
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="experiments/claude_mix_2", help="папка набора: inputs/ logs/ outs/")
    ap.add_argument("--graphs-dir", default="claude_mix")
    ap.add_argument("--jobs", "-j", type=int, default=20, help="одновременных процессов SCIP (по умолчанию 20)")
    ap.add_argument("--scip", default="", help="путь к бинарнику scip (по умолчанию <корень>/bin/scip)")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--no-memory", action="store_true",
                    help="искать задачи без памяти по именам <класс>_<N>_<P> в inputs выбранного --base")
    ap.add_argument("--makespan-lb", action="store_true",
                    help="запускать только модели из папок с суффиксом _makespan_lb; "
                         "--lb по-прежнему выбирает вариант ограничений по памяти")
    ap.add_argument("--variant-order", choices=["tb-first", "by-sort", "shuffle"], default="tb-first",
                    help="порядок 64 упорядочений внутри блока задачи")
    ap.add_argument("--lb", choices=["legacy", "no", "yes", "both"],
                    help="измерение lb (флаг -lb генератора): legacy - папки без суффикса (как раньше); "
                         "yes - только новые папки new_*_lb; no - new_*_no_lb (старые, переименованные); "
                         "both - 128 упорядочений на задачу (_lb, затем _no_lb)")
    ap.add_argument("--seeds", choices=["all", "old", "new"], default="all",
                    help="какие случайные сиды: all - все 27 (128 упорядочений на задачу, по умолчанию), old - прежние 11 "
                         "(64), new - только 16 новых (64 варианта rand<сид> x 4 комбинации)")
    ap.add_argument("--variant-seed", type=int, default=1, help="для --variant-order shuffle")
    ap.add_argument("--time-limit", type=int, default=0, help="limits/time (с); 0 - без лимита")
    ap.add_argument("--mem-limit", type=int, default=0, help="limits/memory (МБ); 0 - без лимита")
    ap.add_argument("--no-outs", action="store_true", help="не писать -l файлы (outs дублируют лог)")
    ap.add_argument("--min-n", type=int, default=0)
    ap.add_argument("--max-n", type=int, default=10 ** 9)
    ap.add_argument("--only", default="", help="имена задач через запятую")
    ap.add_argument("--limit-tasks", type=int, default=0, help="не больше N задач (проба)")
    ap.add_argument("--status-every", type=float, default=60.0, help="период сводки в консоли, с (0 - выкл.)")
    ap.add_argument("--poll", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.no_memory and (args.makespan_lb or args.lb in ("yes", "both")):
        ap.error("--no-memory несовместим с --makespan-lb и --lb yes/both")
    if args.lb is None:
        args.lb = "no" if args.no_memory else "legacy"

    base = Path(args.base) if Path(args.base).is_absolute() else ROOT / args.base
    gdir = Path(args.graphs_dir) if Path(args.graphs_dir).is_absolute() else ROOT / args.graphs_dir
    scip = args.scip or str(ROOT / "bin" / "scip")

    def lp(g, v): return base / "inputs" / v[0] / "order" / f"{g}_{v[1]}_input.lp"
    def log(g, v): return base / "logs" / v[0] / f"{g}_{v[1]}_input.log"
    def out(g, v): return base / "outs" / v[0] / f"{g}_{v[1]}_input.txt"

    # --- настройки SCIP: only_time.set + лимиты
    settings = ROOT / "only_time.set"
    if args.time_limit or args.mem_limit:
        extra = []
        if args.time_limit:
            extra.append(f"limits/time = {args.time_limit}")
        if args.mem_limit:
            extra.append(f"limits/memory = {args.mem_limit}")
        lines = settings.read_text().splitlines() if settings.is_file() else []
        settings = base / "scip_run.set"
        if not args.dry_run:
            base.mkdir(parents=True, exist_ok=True)
            settings.write_text("\n".join(lines + extra) + "\n")

    # --- общая очередь: задачи по возрастанию N, все варианты задачи подряд
    only = {x for x in args.only.split(",") if x}
    order = variants_order(args.variant_order, args.variant_seed, args.lb, args.seeds)
    if args.makespan_lb:
        order = [(combo + "_makespan_lb", sort) for combo, sort in order]
        order = [(combo, sort) for combo, sort in order
                 if (base / "inputs" / combo / "order").is_dir()]
        if not order:
            ap.error(f"в {base / 'inputs'} нет папок *_makespan_lb/order для --lb {args.lb}")
    if args.no_memory:
        directories = {base / "inputs" / combo / "order" for combo, _ in order}
        order = [(combo, sort) for combo, sort in order if (base / "inputs" / combo / "order").is_dir()]
        suffixes = "|".join(re.escape(sort) for sort in sorted({sort for _, sort in order}))
        name = re.compile(rf"([^_]+_(\d+)_\d+)_(?:{suffixes})_input\.lp")
        discovered = set()
        for directory in directories:
            for path in directory.glob("*_input.lp"):
                match = name.fullmatch(path.name)
                if match and path.is_file():
                    discovered.add((int(match[2]), match[1]))
        if not discovered:
            ap.error(f"в {base / 'inputs'} нет .lp без памяти для --lb {args.lb}")
        tasks = sorted(discovered)
    else:
        tasks = sorted((graph_size(p), p.stem) for p in gdir.glob("*.txt"))
    tasks = [(n, g) for n, g in tasks if args.min_n <= n <= args.max_n and (not only or g in only)]
    check_seeds_vs_generator()
    items, left_in_task, task_n, no_lp, partial = [], {}, {}, 0, 0
    ntasks = 0
    for n, g in tasks:
        have = [v for v in order if lp(g, v).is_file()]
        if not have:
            no_lp += 1
            continue
        if len(have) < len(order):
            partial += 1
            if partial <= 3:
                say(f"[!] {g}: нет {len(order) - len(have)} из {len(order)} .lp, они пропускаются", file=sys.stderr)
        todo = [v for v in have if not (args.skip_done and is_finished(log(g, v)))]
        if not todo:
            continue
        if args.limit_tasks and ntasks >= args.limit_tasks:
            break
        ntasks += 1
        left_in_task[g], task_n[g] = len(todo), n
        items += [(n, g, v) for v in todo]
    total = len(items)
    if partial > 3:
        say(f"[!] ... и ещё у {partial - 3} задач нет части .lp (пропускаются)", file=sys.stderr)
    if partial:
        say(f"Задач с неполным набором .lp: {partial} (не хватает файлов - сначала сгенерируйте их make_input_times_step3.py)", file=sys.stderr)
    if no_lp:
        say(f"Пропущено задач без единого .lp в {base.name}/inputs: {no_lp}", file=sys.stderr)
    say(f"Задач в очереди: {ntasks}, экспериментов: {total}, параллельно: {args.jobs}, "
          f"лимит времени: {args.time_limit or 'нет'}, памяти: {args.mem_limit or 'нет'} МБ", flush=True)
    if args.dry_run:
        for n, g, v in items[:5] + items[64:67]:
            say(f"  N={n} {g}: {v[0][4:]}/{v[1]}")
        blocks = {}
        for n, g, v in items:
            blocks.setdefault(g, 0)
            blocks[g] += 1
        sizes = sorted(set(blocks.values()))
        say(f"  блоков задач: {len(blocks)}, размеры блоков: {sizes}")
        return
    if not items:
        say("Нечего запускать.")
        return

    stop = {"flag": False, "force": False}

    def handler(signum, frame):
        if stop["flag"]:
            stop["force"] = True  # повторный сигнал - убить немедленно
        stop["flag"] = True
    for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sg, handler)

    queue = deque(items)
    running = {}  # proc -> (n, g, v, t0)
    done = 0
    done_g = {}
    t_all = time.time()
    last_status = t_all

    def start(n, g, v):
        l, o = log(g, v), out(g, v)
        l.parent.mkdir(parents=True, exist_ok=True)
        cmd = [scip, "-s", str(settings)]
        if not args.no_outs:
            o.parent.mkdir(parents=True, exist_ok=True)
            o.unlink(missing_ok=True)  # SCIP дописывает в -l файл
            cmd += ["-l", str(o)]
        cmd += ["-f", str(lp(g, v))]
        with open(l, "w") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        running[proc] = (n, g, v, time.time())
        say(f"[{time.strftime('%H:%M:%S')}] старт   N={n:<3} {g} {v[0][4:]}/{v[1]}", flush=True)

    def status():
        el = time.time() - t_all
        rate = done / el if el > 0 and done else 0
        eta = f", осталось ~{fmt_t((total - done) / rate)}" if rate else ""
        cur = sorted({(n, g) for n, g, v, t0 in running.values()})
        cur_s = ", ".join(f"{g} ({done_g.get(g, 0)}/{done_g.get(g, 0) + left_in_task[g]})" for n, g in cur[:3])
        say(f"\n--- [{time.strftime('%H:%M:%S')}] готово {done}/{total} ({100 * done / total:.1f}%), "
              f"идёт {len(running)}, в очереди {len(queue)}, прошло {fmt_t(el)}{eta}", flush=True)
        if cur_s:
            say(f"    задачи в работе: {cur_s}", flush=True)
        now = time.time()
        for n, g, v, t0 in sorted(running.values(), key=lambda x: x[3])[:args.jobs]:
            say(f"    {fmt_t(now - t0):>8}  N={n:<3} {g} {v[0][4:]}/{v[1]}", flush=True)
        say(flush=True)

    interrupted = False
    try:
        while queue or running:
            while queue and len(running) < args.jobs and not stop["flag"]:
                start(*queue.popleft())
            if stop["flag"]:
                interrupted = True
                say("\nПолучен сигнал остановки: останавливаю все процессы SCIP "
                    "(повторный Ctrl+C - убить немедленно)...", flush=True)
                break
            time.sleep(args.poll)
            for proc in list(running):
                rc = proc.poll()
                if rc is None:
                    continue
                n, g, v, t0 = running.pop(proc)
                dt = time.time() - t0
                st = log_status(log(g, v)) or f"нет статуса (rc={rc})"
                done += 1
                done_g[g] = done_g.get(g, 0) + 1
                left_in_task[g] -= 1
                say(f"[{time.strftime('%H:%M:%S')}] готово  N={n:<3} {g} {v[0][4:]}/{v[1]}: {dt:.1f} с, {st}  "
                    f"[{done}/{total}]", flush=True)
                if left_in_task[g] == 0:
                    say(f"[{time.strftime('%H:%M:%S')}] === задача {g} (N={n}) полностью выполнена ===", flush=True)
            if args.status_every and time.time() - last_status >= args.status_every:
                last_status = time.time()
                status()
    finally:
        # при любом выходе (сигнал, ошибка, закрытый вывод) не оставляем SCIP-сирот
        if running:
            kill_all(list(running), stop)
    if interrupted:
        say(f"Остановлено: готово {done}/{total}, прервано {len(running)}. "
            f"Для продолжения повторите команду с --skip-done.", flush=True)
        sys.exit(130)
    say(f"\nВсё завершено: {done} экспериментов за {fmt_t(time.time() - t_all)}", flush=True)


if __name__ == "__main__":
    main()
