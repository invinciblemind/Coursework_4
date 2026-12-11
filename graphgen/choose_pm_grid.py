#!/usr/bin/env python3
"""Build a uniform memory grid for existing graphs without changing their contents."""

import argparse
import re
import shutil
from pathlib import Path

from choose_pm import ROOT, Inst, ag, greedy, min_seq_peak


GRAPH_NAME = re.compile(r".+_(\d+)_(?:1|N_uniform)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "graphgen/out/new_graphs")
    parser.add_argument("--emit", type=Path, default=ROOT / "gpt_mix")
    parser.add_argument("--min-n", type=int, default=12)
    parser.add_argument("--max-n", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.min_n <= args.max_n:
        parser.error("ожидается 1 <= --min-n <= --max-n")

    planned = {}
    selected = 0
    approximate = 0
    for path in sorted(args.source.rglob("*.txt")):
        name = GRAPH_NAME.fullmatch(path.stem)
        if name is None or not args.min_n <= int(name[1]) <= args.max_n:
            continue
        graph = ag.Graph(path)
        if graph.n != int(name[1]) or not graph.ids_ok or graph.topo is None:
            parser.error(f"{path}: некорректный граф или число вершин в имени")
        inst = Inst(graph)
        _, _, p_asap = greedy(inst, graph.n)
        p_max = max(2, p_asap)
        p_small = 4 if p_max >= 50 else 2
        processors = sorted({p_small, p_max})
        upper = ag.seq_min_peak(graph)
        m_min, exact = min_seq_peak(inst, upper)
        total_weight = sum(inst.own)
        if total_weight - m_min < 10:
            parser.error(f"{path}: между M_min={m_min} и W={total_weight} нет 11 различных целых значений")
        memory = [m_min + (total_weight - m_min) * i // 10 for i in range(11)]
        for p in processors:
            for m in memory:
                filename = f"{path.stem}_{p}_{m}.txt"
                if filename in planned:
                    parser.error(f"повторяющееся имя выходного файла: {filename}")
                planned[filename] = path
        selected += 1
        approximate += not exact
        print(f"{path.stem}: P={processors}, M={memory}, M_min {'точный' if exact else 'верхняя оценка'}")

    if not planned:
        parser.error(f"в {args.source} нет подходящих графов")
    args.emit.mkdir(parents=True, exist_ok=True)
    for filename, source in planned.items():
        shutil.copyfile(source, args.emit / filename)
    print(f"Вариантов графов: {selected}, файлов: {len(planned)}, "
          f"неточных M_min: {approximate}. Каталог: {args.emit}")


if __name__ == "__main__":
    main()
