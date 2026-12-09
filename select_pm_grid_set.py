#!/usr/bin/env python3
"""Множество h4_pm_grid: все 9 пар (P,M) для 16 базовых графов, 2 конфигурации, 32 перестановки.

Базовые графы - как в h3_small_p_large_m, но вместо N=16 берётся N=15 (для каждой пары класс x буфер: наименьшее,
среднее и наибольшее N среди N<=15: layered/random N=10,13,15; triadag N=10,15). Для КАЖДОГО базового графа берутся
все 9 задач (P1..P3 x M1..M3). Конфигурации: "без tr, tb" (new_no_tr_tb) и "tr, tb" (new_tr_tb);
перестановок 32: 5 структурных + 11 прежних сидов + 16 новых сидов.

Папка experiments/hypotheses/h4_pm_grid/: tasks.csv, selection_report.txt, logs/<комбинация>/..., inputs/<комбинация>/order/...
(жёсткие ссылки; --copy - копии; --no-inputs - без .lp).
Запуск: python3 select_pm_grid_set.py
"""
import argparse
import csv
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_scip_queue64 import variants_order  # noqa: E402
from select_hypothesis_sets import parse, find_combos, existing_tasks, build_groups, spread_levels  # noqa: E402

SORTS32 = []
for c, s in variants_order("tb-first", 1, "legacy", "all"):
    if s not in SORTS32:
        SORTS32.append(s)
CFG = ["new_no_tr_tb", "new_tr_tb"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="experiments/claude_mix_2")
    ap.add_argument("--out", default="experiments/hypotheses/h4_pm_grid")
    ap.add_argument("--max-n", type=int, default=15)
    ap.add_argument("--all", action="store_true",
                    help="все базовые графы (не 16 избранных), но только задачи, у которых в обеих конфигурациях "
                         "завершены все 32 перестановки; для 9-клеточных картинок берутся только полные сетки 3x3")
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--no-inputs", action="store_true")
    a = ap.parse_args()
    base = Path(a.base) if Path(a.base).is_absolute() else ROOT / a.base
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    combos_all = find_combos({(g, c, s): None for g in ["x"] for c in
                              [p.name for p in (base / "logs").iterdir() if p.is_dir()] for s in ["x"]})
    cfg = [c for c in combos_all if c.replace("_no_lb", "") in CFG]
    tasks = [g for g in existing_tasks(base, combos_all) if parse(g) and parse(g)[1] <= a.max_n]
    groups = build_groups(tasks)
    if a.all:
        from analyze_portfolio import load
        data = load(base, False)
        done = lambda g: all((g, c, s) in data and data[(g, c, s)][0] in ("ok", "inf") for c in cfg for s in SORTS32)
        groups = {k: {cell: g for cell, g in v.items() if done(g)} for k, v in groups.items()}
        groups = {k: v for k, v in groups.items() if len(v) == 9}
    by_cb = defaultdict(list)
    for (cls, n, buf) in groups:
        by_cb[(cls, buf)].append(n)
    rows = []
    for (cls, buf), ns in sorted(by_cb.items()):
        for n in (sorted(ns) if a.all else spread_levels(ns)):
            for cell, g in sorted(groups[(cls, n, buf)].items()):
                p = parse(g)
                rows.append((g, cls, n, buf, p[3], p[4], cell[0] + 1, cell[1] + 1))
    missing = [(g, c, s) for g, *_ in rows for c in cfg for s in SORTS32
               if not (base / "logs" / c / f"{g}_{s}_input.log").is_file()]
    print(f"базовых графов: {len({r[1:4] for r in rows})}, задач: {len(rows)}, конфигураций: {len(cfg)}, перестановок: {len(SORTS32)}")
    print(f"недостающих логов: {len(missing)}" + (f", например {missing[:3]}" if missing else ""))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    with open(out / "tasks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["graph", "class", "N", "buffer", "P", "M", "P_rank", "M_rank"])
        w.writerows(rows)
    n_files = 0
    for g, *_ in rows:
        for c in cfg:
            for s in SORTS32:
                for kind, src, dst in [("logs", base / "logs" / c / f"{g}_{s}_input.log", out / "logs" / c / f"{g}_{s}_input.log")] + \
                        ([] if a.no_inputs else [("inputs", base / "inputs" / c / "order" / f"{g}_{s}_input.lp",
                                                  out / "inputs" / c / "order" / f"{g}_{s}_input.lp")]):
                    if not src.is_file():
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if a.copy:
                        shutil.copy2(src, dst)
                    else:
                        try:
                            os.link(src, dst)
                        except OSError:
                            shutil.copy2(src, dst)
                    n_files += 1
    cov = [f"Множество h4_pm_grid: {len(rows)} задач, {n_files} файлов; конфигурации {cfg}; перестановок {len(SORTS32)}",
           "Базовые графы: " + ", ".join(f"{c} N={n} буфер {b}" for c, n, b in sorted({(r[1], r[2], r[3]) for r in rows}))]
    (out / "selection_report.txt").write_text("\n".join(cov))
    print("\n".join(cov), "\nпапка:", out)


if __name__ == "__main__":
    main()
