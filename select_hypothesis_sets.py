#!/usr/bin/env python3
"""Выбор множеств задач для проверки гипотез и сборка папок с их результатами.

Множества выбираются ТОЛЬКО по структуре задач (класс, тип буфера, N, ранги P и M), а не по результатам:
подходят все задачи, у которых есть файлы логов всех 64 упорядочений (в том числе недописанные - при анализе
они будут незавершёнными/цензурированными данными, их нельзя выбрасывать, иначе выборка смещается в сторону
лёгких задач).
Выбор детерминирован (--seed). Единица выбора - "базовый граф" = (класс, N, буфер); у него 9 задач (P1..P3 x M1..M3,
ранги значений внутри базового графа: 1 - малое, 3 - большое).

h1_tb (гипотеза "tb ускоряет почти всегда") - по ОДНОЙ задаче на каждый базовый граф. Тем самым покрыты все классы,
  оба типа буфера, все N; пары (P,M) назначаются по принципу "наименее использованной клетки 3x3", поэтому все 9
  вариантов порядка P-M представлены почти поровну.
h2_tr (гипотеза "tr не нужен") - то же самое, но другим сидом и без задач из h1_tb (выборки независимы).
h3_small_p_large_m (гипотеза "при малом P и большом M всё равно, что запускать") - 16 базовых графов (для каждой пары
  класс x буфер - наименьшее, среднее и наибольшее N), для каждого три задачи по диагонали: P1·M3 (целевая:
  малое P, большое M), P2·M2 (контроль: среднее) и P3·M1 (контроль: большое P, малое M). Контроль нужен, чтобы
  сравнивать разброс времён в целевой клетке с другими.

В каждой папке (<out>/<множество>/):
  tasks.csv, selection_report.txt;
  logs/<комбинация>/<задача>_<порядок>_input.log и inputs/<комбинация>/order/...lp - все 16 "чистых" упорядочений
  для каждой из 4 комбинаций tr/tb (жёсткие ссылки на исходные файлы, места не занимают; --copy - настоящие копии;
  --no-inputs - не включать .lp). Структура совпадает с <base>, поэтому скрипты анализа можно запускать с
  --base experiments/hypotheses/<множество>.

Пример:  python3 select_hypothesis_sets.py            python3 select_hypothesis_sets.py --seed 7 --copy
"""
import argparse
import csv
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analyze_portfolio import load  # noqa: E402

SORTS = ["default", "tiers", "reverse_tiers", "up_right", "down_left"] + \
    [f"rand{s}" for s in (2, 5, 7, 11, 12, 21, 42, 67, 99, 256, 993)]
BASE_COMBOS = ["new_no_tr_no_tb", "new_tr_no_tb", "new_no_tr_tb", "new_tr_tb"]
NAME = re.compile(r"^([a-z]+)(\d*)_(\d+)_(1|N_uniform)_(\d+)_(\d+)$")
TARGET = (0, 2)                         # P1·M3: малое P, большое M
DIAG = [(0, 2), (1, 1), (2, 0)]         # целевая и две контрольные клетки


def parse(g):
    m = NAME.match(g)
    return (m.group(1), int(m.group(3)), m.group(4), int(m.group(5)), int(m.group(6))) if m else None


def find_combos(data):
    present = {c for (_, c, _) in data}
    for suffix in ("", "_no_lb"):
        cs = [c + suffix for c in BASE_COMBOS]
        if all(c in present for c in cs):
            return cs
    raise SystemExit("в логах не найдены 4 базовые комбинации (ни new_*, ни new_*_no_lb)")


def existing_tasks(base, combos):
    """Задачи, у которых есть файлы логов всех 4x16 упорядочений (даже недописанные: выбор не должен зависеть от
    того, чем закончились запуски; незавершённые задачи будут цензурированными данными при анализе)."""
    names = set()
    for f in (base / "logs" / combos[0]).glob("*_default_input.log"):
        names.add(f.name[:-len("_default_input.log")])
    return sorted(g for g in names
                  if all((base / "logs" / c / f"{g}_{s}_input.log").is_file() for c in combos for s in SORTS))


def build_groups(tasks):
    """{(класс, N, буфер): {(ранг P, ранг M): задача}}"""
    raw = defaultdict(list)
    for g in tasks:
        p = parse(g)
        if p:
            raw[(p[0], p[1], p[2])].append((g, p[3], p[4]))
    groups = {}
    for key, items in raw.items():
        pv = sorted({p for _, p, _ in items})
        mv = sorted({m for _, _, m in items})
        groups[key] = {(pv.index(p), mv.index(m)): g for g, p, m in items}
    return groups


def pick_balanced(groups, rng, exclude=frozenset()):
    """по одной задаче на группу; клетка выбирается из наименее использованных"""
    used = Counter()
    chosen = {}
    keys = sorted(groups)
    rng.shuffle(keys)  # порядок обхода не должен зависеть от класса/N
    for key in keys:
        cells = [c for c, g in groups[key].items() if g not in exclude]
        if not cells:
            continue
        low = min(used[c] for c in cells)
        cell = rng.choice(sorted(c for c in cells if used[c] == low))
        used[cell] += 1
        chosen[key] = (cell, groups[key][cell])
    return chosen


def spread_levels(ns):
    """наименьшее, среднее и наибольшее значение из отсортированного списка"""
    ns = sorted(ns)
    if len(ns) <= 3:
        return ns
    return [ns[0], ns[len(ns) // 2], ns[-1]]


def coverage(rows):
    lines = []
    for title, idx in (("класс", 0), ("буфер", 2), ("N", 1), ("ранг P (1 мал.)", 5), ("ранг M (1 мал.)", 6)):
        c = Counter(r[idx] if idx in (0, 1, 2) else r[idx] for r in rows)
        lines.append(f"  {title}: " + ", ".join(f"{k}: {v}" for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))))
    cc = Counter((r[5], r[6]) for r in rows)
    lines.append("  клетки (P,M): " + ", ".join(f"P{p}·M{m}: {cc.get((p, m), 0)}" for p in (1, 2, 3) for m in (1, 2, 3)))
    return lines


def make_folder(out, name, rows, base, combos, copy, with_inputs, note):
    d = out / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    with open(d / "tasks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["graph", "class", "N", "buffer", "P", "M", "P_rank", "M_rank"])
        w.writerows([(r[3],) + tuple(r[:3]) + (r[7], r[8], r[5], r[6]) for r in rows])
    n_files = 0
    for r in rows:
        g = r[3]
        for c in combos:
            for s in SORTS:
                kinds = [("logs", base / "logs" / c / f"{g}_{s}_input.log", d / "logs" / c / f"{g}_{s}_input.log")]
                if with_inputs:
                    kinds.append(("inputs", base / "inputs" / c / "order" / f"{g}_{s}_input.lp",
                                  d / "inputs" / c / "order" / f"{g}_{s}_input.lp"))
                for _, src, dst in kinds:
                    if not src.is_file():
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if copy:
                        shutil.copy2(src, dst)
                    else:
                        try:
                            os.link(src, dst)
                        except OSError:
                            shutil.copy2(src, dst)
                    n_files += 1
    text = [f"Множество {name}: {len(rows)} задач, {n_files} файлов", note, "Покрытие:"] + coverage(rows)
    (d / "selection_report.txt").write_text("\n".join(text))
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="experiments/claude_mix_2")
    ap.add_argument("--out", default="experiments/hypotheses")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--max-n", type=int, default=16)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--copy", action="store_true", help="настоящие копии вместо жёстких ссылок")
    ap.add_argument("--no-inputs", action="store_true", help="не включать .lp")
    ap.add_argument("--dry-run", action="store_true", help="только показать выбор")
    a = ap.parse_args()
    base = Path(a.base) if Path(a.base).is_absolute() else ROOT / a.base
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    data = load(base, a.refresh)
    combos = find_combos(data)
    tasks = [g for g in existing_tasks(base, combos) if parse(g) and a.min_n <= parse(g)[1] <= a.max_n]
    groups = build_groups(tasks)
    print(f"полных задач: {len(tasks)}, базовых графов: {len(groups)}; комбинации: {combos}")

    sets = {}
    # --- h1: по одной задаче на базовый граф
    c1 = pick_balanced(groups, random.Random(a.seed))
    sets["h1_tb"] = [(k[0], k[1], k[2], g, None, cell[0] + 1, cell[1] + 1) for k, (cell, g) in sorted(c1.items())]
    # --- h2: независимый выбор без задач из h1
    used1 = {g for _, g in c1.values()}
    c2 = pick_balanced(groups, random.Random(a.seed + 1000), exclude=used1)
    sets["h2_tr"] = [(k[0], k[1], k[2], g, None, cell[0] + 1, cell[1] + 1) for k, (cell, g) in sorted(c2.items())]
    # --- h3: 16 базовых графов x 3 диагональные клетки
    by_cb = defaultdict(list)
    for (cls, n, buf) in groups:
        by_cb[(cls, buf)].append(n)
    rows3 = []
    for (cls, buf), ns in sorted(by_cb.items()):
        for n in spread_levels(ns):
            for cell in DIAG:
                g = groups[(cls, n, buf)].get(cell)
                if g:
                    rows3.append((cls, n, buf, g, None, cell[0] + 1, cell[1] + 1))
    sets["h3_small_p_large_m"] = rows3
    notes = {
        "h1_tb": "По одной задаче на базовый граф (класс, N, буфер); клетки P-M назначены по принципу наименее используемой.",
        "h2_tr": "Аналогично h1_tb, но другой сид и без задач из h1_tb.",
        "h3_small_p_large_m": "16 базовых графов (для каждой пары класс x буфер: наименьшее, среднее и наибольшее N) x диагональ "
                              "P1·M3 (целевая), P2·M2, P3·M1 (контроль).",
    }
    for name, rows in sets.items():
        rows[:] = [r[:7] + (parse(r[3])[3], parse(r[3])[4]) for r in rows]
        print(f"\n{name}: {len(rows)} задач")
        for line in coverage(rows):
            print(line)
    if a.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)
    done = {(g, c, s_) for (g, c, s_), (k, t, pb) in data.items() if k in ("ok", "inf")}
    for name, rows in sets.items():
        unf = [r[3] for r in rows if sum((r[3], c, s_) in done for c in combos for s_ in SORTS) < 64]
        notes[name] += f" Задач с незавершёнными запусками: {len(unf)}" + (f" ({', '.join(unf)})" if unf else "") + "."
        print(f"{name}: задач с незавершёнными запусками: {len(unf)} {unf}")
    for name, rows in sets.items():
        make_folder(out, name, rows, base, combos, a.copy, not a.no_inputs, notes[name])
    pairs = {n: {r[3] for r in rows} for n, rows in sets.items()}
    print(f"\nпересечения: h1∩h2 = {len(pairs['h1_tb'] & pairs['h2_tr'])}, h1∩h3 = {len(pairs['h1_tb'] & pairs['h3_small_p_large_m'])}, "
          f"h2∩h3 = {len(pairs['h2_tr'] & pairs['h3_small_p_large_m'])}")
    print("папки:", out)


if __name__ == "__main__":
    main()
