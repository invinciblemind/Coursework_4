#!/usr/bin/env python3
"""Export proven SCIP no-memory optima as makespan lower bounds."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re


LOG_NAME = re.compile(r"(.+?)_(default|reverse_tiers|tiers|up_right|down_left|rand\d+)_input\.log")
MODEL_SIZE = re.compile(
    rb"original problem has (\d+) variables \((\d+) bin, (\d+) int, (\d+) impl, (\d+) cont\) and (\d+) constraints"
)
STATUS = re.compile(rb"^\s*SCIP Status[ \t]*:[ \t]*(.+)$", re.M)
NUMBER = rb"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
PRIMAL = re.compile(rb"^[ \t]*Primal Bound[ \t]*:[ \t]*" + NUMBER, re.M)
DUAL = re.compile(rb"^[ \t]*Dual Bound[ \t]*:[ \t]*" + NUMBER, re.M)


def model_key(processors, durations, children):
    """Fingerprint of the scheduling instance after removing memory."""
    graph = [(node, int(durations[node]), sorted(set(children[node]), key=int))
             for node in sorted(durations, key=int)]
    data = json.dumps([processors, graph], separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def read_optimum(path, expected_size=None):
    return read_optimum_and_time(path, expected_size)[0]


def read_optimum_and_time(path, expected_size=None):
    with path.open("rb") as stream:
        if expected_size is not None:
            size = MODEL_SIZE.search(stream.read(16384))
            if size is None or tuple(map(int, size.groups())) != expected_size:
                raise ValueError(f"{path}: неожиданное число переменных или ограничений")
        stream.seek(max(0, stream.seek(0, 2) - 131072))
        tail = stream.read()
        if not STATUS.search(tail):
            stream.seek(0)
            tail = stream.read()
    statuses = list(STATUS.finditer(tail))
    if not statuses or b"optimal solution found" not in statuses[-1][1]:
        return None, None
    final = tail[statuses[-1].end():]
    primal, dual = PRIMAL.findall(final), DUAL.findall(final)
    if not primal or not dual:
        raise ValueError(f"{path}: нет итоговой прямой или двойственной границы")
    p, d = float(primal[-1]), float(dual[-1])
    opt = round(p)
    if opt < 0 or abs(opt - p) > 1e-6 or abs(opt - d) > 1e-6:
        raise ValueError(f"{path}: ожидался целочисленный доказанный оптимум, primal={p}, dual={d}")
    timing = re.search(rb"^[ \t]*(?:Solving Time \(sec\)|solving)[ \t]*:[ \t]*" + NUMBER, final, re.M)
    return opt, float(timing[1]) if timing else None


def main():
    import make_input_times_step3 as generator

    from make_input_lower_bound_no_M import GRAPH_RE

    root = Path(__file__).resolve().parent
    base = root / "experiments/claude_mix_2"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=Path, default=root / "claude_mix")
    parser.add_argument("--relaxed", type=Path, default=base / "logs_lb")
    parser.add_argument("--output", type=Path, default=base / "makespan_lb.json")
    parser.add_argument("--exclude-log", action="append", default=[],
                        help="exclude an independently checked log by its path relative to --relaxed")
    args = parser.parse_args()
    bounds, references, instances = {}, {}, {}
    sources = defaultdict(list)

    for path in sorted(args.graphs.glob("*.txt")):
        graph = GRAPH_RE.fullmatch(path.stem)
        if graph:
            sources[f"{graph['graph']}_{graph['p']}"].append((path, int(graph["p"])))

    def instance(stem):
        if stem not in instances:
            graph = GRAPH_RE.fullmatch(stem)
            candidates = [(args.graphs / f"{stem}.txt", int(graph["p"]))] if graph else sources.get(stem)
            if not candidates:
                raise ValueError(f"{stem}: нет соответствующих входных графов в {args.graphs}")
            signatures = set()
            for path, processors in candidates:
                generator.times, generator.bfrs = {}, {}
                nodes, edges, children, _ = generator.read_parser_input(str(path), "default")
                n = len(nodes)
                binaries = 2 * n * n + processors * n
                constraints = 4 * n * (n - 1) + len(edges) + 2 * n + processors * (2 * n * n - n)
                shape = (binaries + n + 1, binaries, 1, 0, n, constraints)
                signatures.add((model_key(processors, generator.times, children), shape))
            if len(signatures) != 1:
                raise ValueError(f"{stem}: исходные графы различаются после удаления памяти")
            instances[stem] = signatures.pop()
        return instances[stem]

    count = 0
    excluded = set(args.exclude_log)
    excluded_keys = {}
    for path in sorted(args.relaxed.glob("*/*_input.log")):
        match = LOG_NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"{path}: неизвестный формат имени лога")
        key, shape = instance(match[1])
        relative = path.relative_to(args.relaxed).as_posix()
        if relative in excluded:
            excluded.remove(relative)
            excluded_keys[relative] = key
            continue
        opt = read_optimum(path, shape)
        if opt is None:
            raise ValueError(f"{path}: релаксация не решена до оптимума")
        if key in bounds and bounds[key] != opt:
            raise ValueError(f"{path}: оптимум {opt} расходится с {bounds[key]} из {references[key]}")
        bounds[key], references[key] = opt, path
        count += 1
    if excluded:
        raise ValueError(f"Не найдены исключаемые логи: {sorted(excluded)}")
    for relative, key in excluded_keys.items():
        if key not in bounds:
            raise ValueError(f"{relative}: после исключения не осталось оптимума этой модели")
        print(f"Исключён лог: {relative}")
    if not bounds:
        raise ValueError(f"В {args.relaxed} нет логов релаксации")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(json.dumps({"format": 1, "bounds": bounds}, sort_keys=True, indent=2) + "\n")
    tmp.replace(args.output)
    print(f"Логов релаксации: {count}. Различных моделей без памяти: {len(bounds)}.")
    print(f"Таблица: {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc))
