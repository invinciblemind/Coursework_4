#!/usr/bin/env python3
"""Run 20 SCIP variants per task and stop the portfolio after the first proven optimum."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Empty, Queue
import re
import signal
import subprocess
import sys
import time

from check_makespan_lb import LOG_NAME, read_optimum_and_time
from run_scip_queue64 import C_NB, C_TB, ORIG_SORTS, ROOT, kill_all, say


SORTS = (*ORIG_SORTS, "rand2", "rand11", "rand42", "rand256", "rand999")
TASK = re.compile(r".+?_(\d+)_(?:1|N_uniform)_\d+_\d+")


def discover(inputs, variants, min_n, max_n, only):
    tasks = defaultdict(set)
    configs = {config for config, _ in variants}
    for config in sorted(configs):
        for path in (inputs / config / "order").glob("*_input.lp"):
            match = LOG_NAME.fullmatch(path.with_suffix(".log").name)
            if match is None or match[2] not in SORTS or not path.is_file():
                continue
            task, sort = match.groups()
            size = TASK.fullmatch(task)
            if size and min_n <= int(size[1]) <= max_n and (only is None or only == task):
                tasks[int(size[1]), task].add((config, sort))
    expected = set(variants)
    for (_, task), found in tasks.items():
        missing = expected - found
        if missing:
            names = ", ".join(f"{config}/{sort}" for config, sort in sorted(missing))
            raise ValueError(f"{task}: отсутствуют .lp для {names}")
    return sorted(tasks)


def run_task(task, variants, inputs, logs, scip, state):
    completed = Queue()
    processes = []
    started = time.monotonic()

    def wait_for_exit(proc, config, sort, log, launch):
        code = proc.wait()
        completed.put((config, sort, log, code, time.monotonic() - launch))

    with ThreadPoolExecutor(max_workers=len(variants)) as pool:
        try:
            for config, sort in variants:
                if state["stop"]:
                    return None
                filename = f"{task}_{sort}_input"
                log = logs / config / f"{filename}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                lp = inputs / config / "order" / f"{filename}.lp"
                cmd = [scip, "-s", str(ROOT / "only_time.set"), "-f", str(lp)]
                launch = time.monotonic()
                with log.open("w") as stream:
                    proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                            start_new_session=True)
                processes.append(proc)
                pool.submit(wait_for_exit, proc, config, sort, log, launch)

            remaining = len(processes)
            while remaining and not state["stop"]:
                try:
                    config, sort, log, code, elapsed = completed.get(timeout=0.1)
                except Empty:
                    continue
                remaining -= 1
                try:
                    optimum, seconds = read_optimum_and_time(log) if code == 0 else (None, None)
                except (OSError, ValueError) as exc:
                    say(f"{task} {config}/{sort}: {exc}", file=sys.stderr)
                    continue
                if optimum is not None:
                    return dict(task=task, config=config, sort=sort, objective=optimum,
                                scip_seconds=seconds, process_seconds=elapsed,
                                portfolio_seconds=time.monotonic() - started)
                say(f"{task} {config}/{sort}: без доказанного оптимума (код {code})", file=sys.stderr)
        finally:
            kill_all(processes, state, grace=2)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "experiments/gpt_mix")
    parser.add_argument("--scip", default=str(ROOT / "bin/scip"))
    parser.add_argument("--makespan-lb", action="store_true", help="использовать серию с оценкой длительности")
    parser.add_argument("--min-n", type=int, default=1)
    parser.add_argument("--max-n", type=int, default=sys.maxsize)
    parser.add_argument("--only", help="полное имя одной задачи с P и M")
    parser.add_argument("--skip-done", action="store_true", help="пропустить задачи с сохранённым победителем этой серии")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.min_n <= args.max_n:
        parser.error("ожидается 1 <= --min-n <= --max-n")

    suffix = "_makespan_lb" if args.makespan_lb else ""
    variants = [(config + suffix, sort) for sort in SORTS for config in (C_NB, C_TB)]
    inputs = args.base / "inputs"
    output = args.base / "first_finish"
    winners = output / "winners" / ("makespan_lb" if args.makespan_lb else "baseline")
    try:
        tasks = discover(inputs, variants, args.min_n, args.max_n, args.only)
    except ValueError as exc:
        parser.error(str(exc))
    if not tasks:
        parser.error(f"в {inputs} нет подходящих задач")
    pending = [task for _, task in tasks if not (args.skip_done and (winners / f"{task}.json").is_file())]
    say(f"Задач: {len(tasks)}, пропущено: {len(tasks) - len(pending)}, в очереди: {len(pending)}. "
        f"Вариантов на задачу: {len(variants)}.")
    if args.dry_run:
        for config, sort in variants:
            say(f"  {config}/{sort}")
        return 0

    state = {"stop": False, "force": False}

    def stop(signum, frame):
        state["force"] = state["stop"]
        state["stop"] = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)

    failed = []
    for index, task in enumerate(pending, 1):
        if state["stop"]:
            break
        record = winners / f"{task}.json"
        record.unlink(missing_ok=True)
        say(f"[{index}/{len(pending)}] {task}: запускаю {len(variants)} вариантов")
        winner = run_task(task, variants, inputs, output / "logs", args.scip, state)
        if winner is not None:
            winners.mkdir(parents=True, exist_ok=True)
            temp = record.with_suffix(".tmp")
            temp.write_text(json.dumps(winner, ensure_ascii=False, indent=2) + "\n")
            temp.replace(record)
            say(f"{task}: {winner['config']}/{winner['sort']}, ЦФ {winner['objective']}, "
                f"первое завершение за {winner['portfolio_seconds']:.2f} с")
        elif not state["stop"]:
            failed.append(task)
            say(f"{task}: ни один вариант не доказал оптимальность", file=sys.stderr)

    if state["stop"]:
        return 130
    if failed:
        say(f"Задач без доказанного оптимума: {len(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
