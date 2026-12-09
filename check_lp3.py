#!/usr/bin/env python3
"""Проверка .lp, сгенерированных make_input_times_step3.py (4 папки tr/tb x 16 упорядочений).

Для каждого выбранного графа и каждой комбинации (tr, tb) проверяется:
  * есть все 16 упорядочений; структура файла (Minimize/Subject to/Bounds/Integer/Binary/End);
  * max индекс p_i_j == P из имени, правая часть ограничений памяти == M, времена вершин == графу;
  * инвариант: упорядочения только ПЕРЕСТАВЛЯЮТ строки - отсортированное множество строк у всех 16 одинаково;
  * число различных файлов среди 16 (дубликаты порядков - информативно);
  * tr: границы m_i_j = 1 ровно равны замыканию потомков (tr) или прямым рёбрам (no_tr);
  * tb: границы s_i/l ровно равны пересчитанным (ES, bl, CP) при выведенном из файла UB; CP <= UB <= sum d;
    сколько файлов использует запасной UB = sum d;
  * свойства различаются: no_tb == tb без строк границ tb; no_tr == tr без лишних m=1.
Использование: check_lp3.py --base experiments/claude_mix_2 --graphs-dir claude_mix [--all | --sample N]
"""
import argparse
import hashlib
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SORTS = ["default", "tiers", "reverse_tiers", "up_right", "down_left"] + \
    [f"rand{s}" for s in (2, 5, 7, 11, 12, 21, 42, 67, 99, 256, 993)]
COMBOS = ["new_no_tr_no_tb", "new_no_tr_tb", "new_tr_no_tb", "new_tr_tb"]
NAME = re.compile(r"^(.*)_(\d+)_(\d+)$")
TB_RE = re.compile(r"^\s*(\d+) <= (s_\d+|l) <= (\d+)\s*$")
M_BOUND = re.compile(r"^\s*m_(\d+)_(\d+) = 1\s*$")
MEM_RE = re.compile(r"\baa?_\d+_\d+_\d+_\d+\b.*<=\s*(\d+)\s*$")
L_RE = re.compile(r"^\s*l - s_(\d+) >= (\d+)\s*$")
P_RE = re.compile(r"\bp_(\d+)_\d+\b")


def read_graph(path):
    dur, kids = {}, {}
    for line in path.read_text().splitlines()[1:]:
        if not line.strip():
            continue
        parts = line.split()
        v = int(parts[0]); dur[v] = int(parts[1]); kids[v] = set()
        for chunk in " ".join(parts[2:]).split(", "):
            _, _, ks = chunk.partition(":")
            kids[v] |= {int(k) for k in ks.split()}
    return dur, kids


def expected_bounds(dur, kids):
    n = len(dur)
    order, indeg = [], {v: 0 for v in dur}
    for v in kids:
        for c in kids[v]:
            indeg[c] += 1
    st = [v for v in dur if indeg[v] == 0]
    while st:
        v = st.pop(); order.append(v)
        for c in kids[v]:
            indeg[c] -= 1
            if indeg[c] == 0:
                st.append(c)
    es = {v: 0 for v in dur}
    for v in order:
        for c in kids[v]:
            es[c] = max(es[c], es[v] + dur[v])
    bl = {}
    for v in reversed(order):
        bl[v] = dur[v] + max((bl[c] for c in kids[v]), default=0)
    cp = max(es[v] + bl[v] for v in dur)
    return es, bl, cp


def closure(kids):
    reach = {}
    def go(v):
        if v in reach:
            return reach[v]
        r = set()
        for c in kids[v]:
            r.add(c); r |= go(c)
        reach[v] = r
        return r
    for v in kids:
        go(v)
    return reach


def canon(line):
    """Строки-суммы только из плюсов (память, p-ограничения) сравниваем с точностью до порядка слагаемых."""
    if " - " not in line and " + " in line:
        m = re.match(r"^(\s*)(.*?)\s+(<=|>=|=)\s+(\S+)$", line)
        if m:
            return m.group(1) + " + ".join(sorted(m.group(2).split(" + "))) + f" {m.group(3)} {m.group(4)}"
    return line


def parse_lp(path):
    lines = path.read_text().split("\n")
    sec = {}
    cur = None
    for ln in lines:
        if ln in ("Minimize", "Subject to", "Bounds", "Integer", "Binary", "End"):
            cur = ln; sec[cur] = []
        elif cur and ln.strip():
            sec[cur].append(ln)
    return sec


def check_graph(base, gdir, graph):
    errs, info = [], {}
    m = NAME.match(graph)
    P, M = int(m.group(2)), int(m.group(3))
    dur, kids = read_graph(gdir / f"{graph}.txt")
    es, bl, cp = expected_bounds(dur, kids)
    total = sum(dur.values())
    reach = closure(kids)
    direct_m = {(i, i) for i in dur} | {(i, k) for i in dur for k in kids[i]}
    trans_m = {(i, i) for i in dur} | {(i, k) for i in dur for k in reach[i]}
    contents = {}
    for combo in COMBOS:
        tr, tb = "_tr_" in combo + "_" and not combo.startswith("new_no_tr"), combo.endswith("_tb") and not combo.endswith("no_tb")
        ds = Counter(); sets_ref = None; ubs = set()
        for sort in SORTS:
            f = base / "inputs" / combo / "order" / f"{graph}_{sort}_input.lp"
            if not f.is_file():
                errs.append(f"{combo}/{sort}: нет файла"); continue
            sec = parse_lp(f)
            if set(sec) != {"Minimize", "Subject to", "Bounds", "Integer", "Binary", "End"}:
                errs.append(f"{combo}/{sort}: нарушена структура секций {sorted(sec)}"); continue
            text = f.read_text()
            maxp, mems, durs = 0, set(), {}
            for ln in sec["Subject to"]:
                for a in P_RE.findall(ln):
                    maxp = max(maxp, int(a))
                if "<=" in ln and " a" in ln:
                    mm = MEM_RE.search(ln)
                    if mm: mems.add(int(mm.group(1)))
                ml = L_RE.match(ln)
                if ml: durs[int(ml.group(1))] = int(ml.group(2))
            if maxp != P: errs.append(f"{combo}/{sort}: max p={maxp}, P={P}")
            if mems != {M}: errs.append(f"{combo}/{sort}: память {sorted(mems)} != M={M}")
            if durs != dur: errs.append(f"{combo}/{sort}: времена вершин не совпадают с графом")
            ds[hashlib.md5(text.encode()).hexdigest()] += 1
            # границы
            mb = {tuple(map(int, x.groups())) for x in (M_BOUND.match(l) for l in sec["Bounds"]) if x}
            want_m = trans_m if tr else direct_m
            if mb != want_m:
                errs.append(f"{combo}/{sort}: границы m=1: {len(mb)} против ожидаемых {len(want_m)} (+{len(mb-want_m)} / -{len(want_m-mb)})")
            tbl = [TB_RE.match(l) for l in sec["Bounds"]]
            tbl = [x for x in tbl if x]
            if tb:
                got = {x.group(2): (int(x.group(1)), int(x.group(3))) for x in tbl}
                ub = got.get("l", (None, None))[1]
                ubs.add(ub)
                if got.get("l", (None,))[0] != cp: errs.append(f"{combo}/{sort}: нижняя граница l={got.get('l')} != CP={cp}")
                if ub is None or not (cp <= ub <= total): errs.append(f"{combo}/{sort}: UB={ub} вне [CP={cp}, sum d={total}]")
                else:
                    for v in dur:
                        if got.get(f"s_{v}") != (es[v], ub - bl[v]):
                            errs.append(f"{combo}/{sort}: границы s_{v}={got.get(f's_{v}')} ожидалось {(es[v], ub - bl[v])}"); break
                if len(got) != len(dur) + 1: errs.append(f"{combo}/{sort}: неверное число границ tb {len(got)}")
            elif tbl:
                errs.append(f"{combo}/{sort}: в no_tb есть границы tb")
            # инвариант множества строк
            ln_all = sorted(canon(l) for s_ in ("Subject to", "Bounds", "Integer", "Binary") for l in sec[s_])
            if sets_ref is None: sets_ref = ln_all
            elif ln_all != sets_ref:
                errs.append(f"{combo}/{sort}: набор строк отличается от default (не просто перестановка)")
            contents[(combo, sort)] = ln_all
        if len(ubs) > 1: errs.append(f"{combo}: разные UB в разных упорядочениях {ubs}")
        info[combo] = dict(distinct=len(ds), ub=(next(iter(ubs)) if ubs else None), total=total, cp=cp)
    # различия между комбинациями: no_tb == tb без границ tb; no_tr == tr без лишних m
    def strip(lines, drop_tb, drop_tr_extra):
        out = []
        for l in lines:
            if drop_tb and TB_RE.match(l): continue
            if drop_tr_extra:
                x = M_BOUND.match(l)
                if x and (int(x.group(1)), int(x.group(2))) not in direct_m: continue
            out.append(l)
        return out
    for sort in SORTS:
        if all((c, sort) in contents for c in COMBOS):
            ref = contents[("new_no_tr_no_tb", sort)]
            for c in COMBOS[1:]:
                other = strip(contents[(c, sort)], "_tb" in c and not c.endswith("no_tb"), c.startswith("new_tr"))
                if other != ref:
                    errs.append(f"{c}/{sort}: после удаления свойств не совпадает с no_tr_no_tb"); break
    return errs, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="experiments/claude_mix_2")
    ap.add_argument("--graphs-dir", default="claude_mix")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--sample", type=int, default=25)
    a = ap.parse_args()
    base = Path(a.base) if Path(a.base).is_absolute() else ROOT / a.base
    gdir = Path(a.graphs_dir) if Path(a.graphs_dir).is_absolute() else ROOT / a.graphs_dir
    names = defaultdict(set)
    for f in (base / "inputs" / COMBOS[0] / "order").glob("*_input.lp"):
        m = re.match(r"^(.*?)_(default|reverse_tiers|tiers|up_right|down_left|rand\d+)_input\.lp$", f.name)
        names[m.group(1)].add(m.group(2))
    graphs = sorted(names)
    print(f"графов в {base.name}: {len(graphs)}")
    incomplete = [g for g in graphs if names[g] != set(SORTS)]
    print(f"графов с неполным набором упорядочений: {len(incomplete)}")
    for g in incomplete[:5]:
        print("   ", g, sorted(set(SORTS) - names[g]))
    missing_graph = [g for g in graphs if not (gdir / f"{g}.txt").is_file()]
    print(f"графов без исходного файла в {gdir.name}: {len(missing_graph)}")
    for c in COMBOS[1:]:
        other = {re.match(r"^(.*?)_(?:default|reverse_tiers|tiers|up_right|down_left|rand\d+)_input\.lp$", f.name).group(1)
                 for f in (base / "inputs" / c / "order").glob("*_input.lp")}
        if other != set(graphs):
            print(f"[!] набор графов в {c} отличается от {COMBOS[0]}: {len(other ^ set(graphs))} графов")
    pool = [g for g in graphs if (gdir / f"{g}.txt").is_file()]
    if not a.all:
        random.seed(3)
        pool = random.sample(pool, min(a.sample, len(pool)))
    bad, fallback, dist = 0, 0, Counter()
    for g in pool:
        errs, info = check_graph(base, gdir, g)
        for c, d in info.items():
            dist[d["distinct"]] += 1
        for c in ("new_no_tr_tb", "new_tr_tb"):
            if info.get(c) and info[c]["ub"] == info[c]["total"]:
                fallback += 1
        if errs:
            bad += 1
            print("ОШИБКА", g)
            for e in errs[:6]:
                print("    ", e)
    print(f"\nпроверено графов: {len(pool)} (x4 комбинации x16 упорядочений), с ошибками: {bad}")
    print(f"различных файлов среди 16 упорядочений (по комбинациям): {dict(sorted(dist.items()))}")
    print(f"комбинаций tb, где UB = сумма длительностей (нет расписания ЖА): {fallback} из {2 * len(pool)}")


if __name__ == "__main__":
    main()
