#!/usr/bin/env python3
"""Выборочная/полная проверка .lp: max i в p_i_j == P из имени, RHS ограничений памяти == M,
времена вершин == времена из article_mix. Использование: check_lp.py [--all] [--sample N]"""
import argparse, random, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
V = ["default", "up_right", "down_left", "tiers", "reverse_tiers"]
NAME = re.compile(r"^(.*)_(\d+)_(\d+)$")
P_RE = re.compile(r"\bp_(\d+)_(\d+)\b"); MEM_RE = re.compile(r"\baa?_\d+_\d+_\d+_\d+\b.*<=\s*(\d+)\s*$")
L_RE = re.compile(r"^\s*l - s_(\d+) >= (\d+)\s*$")

def check(graph, typ, var):
    base, gdir = BASE, GDIR
    m = NAME.match(graph); P, M = int(m.group(2)), int(m.group(3))
    f = BASE/"inputs"/typ/"order"/f"{graph}_{var}_input.lp"
    if not f.is_file(): return ["нет файла"]
    maxp, mems, durs = 0, set(), {}
    for line in f.open():
        for a, _ in P_RE.findall(line): maxp = max(maxp, int(a))
        if "<=" in line and " a" in line:
            mm = MEM_RE.search(line)
            if mm: mems.add(int(mm.group(1)))
        ml = L_RE.match(line)
        if ml: durs[ml.group(1)] = int(ml.group(2))
    g = [l.split() for l in (GDIR/f"{graph}.txt").read_text().splitlines()[1:] if l.strip()]
    gt = {r[0]: int(r[1]) for r in g}
    err = []
    if maxp != P: err.append(f"max p = {maxp}, P в имени = {P}")
    if mems != {M}: err.append(f"память в LP {sorted(mems)}, M в имени = {M}")
    if durs != {k: v for k, v in gt.items()}: err.append("времена вершин не совпадают с графом")
    return err

ap = argparse.ArgumentParser(); ap.add_argument("--all", action="store_true"); ap.add_argument("--sample", type=int, default=200)
ap.add_argument("--base", default="."); ap.add_argument("--graphs-dir", default="article_mix")
a = ap.parse_args()
BASE = Path(a.base) if Path(a.base).is_absolute() else ROOT / a.base
GDIR = Path(a.graphs_dir) if Path(a.graphs_dir).is_absolute() else ROOT / a.graphs_dir
graphs = sorted(p.stem for p in GDIR.glob("*.txt"))
jobs = [(g, t, v) for g in graphs for t in ("new_tr", "new_no_tr") for v in V]
if not a.all: random.seed(1); jobs = random.sample(jobs, a.sample)
bad = 0
for g, t, v in jobs:
    e = check(g, t, v)
    if e: bad += 1; print("ОШИБКА", t, g, v, e)
print(f"проверено {len(jobs)}, с ошибками {bad}")
