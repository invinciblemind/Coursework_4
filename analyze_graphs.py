#!/usr/bin/env python3
"""Базовый анализ входных графов из article_mix.

1. Корректность генерации: число вершин, формат, длительности [10,100],
   веса буферов [1,100], тип буферов (1 / N_uniform: ceil(sqrt(outdeg)) буферов,
   рёбра распределены поровну), ограничения класса (random: <=2 предков, <=6
   потомков; triadag: точная структура Гаусса-Жордана; layered: слои, рёбра
   "перескоки"), одинаковость копий графа для разных (P,M).
2. Структурная гладкость по N внутри класса: глубина, ширина (макс. антицепь),
   E/N, степени, критический путь, доля перескоков; отклонение от тренда.
3. Сетка (P, M): P_max против ширины графа; M_min против необходимой нижней
   границы и против пика памяти последовательного расписания; M_max против
   пика памяти расписания без ограничений по памяти при данном P.

Результаты: analysis/graph_metrics.csv, analysis/pm_grid.csv, analysis/report.txt,
analysis/structure_<класс>.png.  Запуск:  python3 analyze_graphs.py [--max-n 21]
"""
import argparse
import csv
import hashlib
import heapq
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
NAME_RE = re.compile(r"^([a-z]+)(\d*)_(\d+)_(1|N_uniform)_(\d+)_(\d+)$")


# ---------------------------------------------------------------- чтение
class Graph:
    def __init__(self, path):
        self.path = path
        self.nodes, self.dur, self.bufs, self.ids_ok = [], {}, {}, True
        lines = path.read_text().splitlines()
        self.header_ok = lines[0].split() == ["prog_id", "prog_time", "weight_1:", "child_1", "...", "child_n,", "..."] \
            or lines[0].startswith("prog_id")
        for line in lines[1:]:
            if not line.strip():
                continue
            parts = line.split()
            v = int(parts[0])
            self.nodes.append(v)
            self.dur[v] = int(parts[1])
            bl = []
            for chunk in " ".join(parts[2:]).split(", "):
                size, _, kids = chunk.partition(":")
                kids = [int(k) for k in kids.split()]
                if int(size) == 0 and not kids:
                    continue
                bl.append((int(size), kids))
            self.bufs[v] = bl
        self.n = len(self.nodes)
        self.ids_ok = sorted(self.nodes) == list(range(self.n))
        self.children = {v: [k for _, ks in self.bufs[v] for k in ks] for v in self.nodes}
        self.parents = defaultdict(list)
        for v, ks in self.children.items():
            for k in ks:
                self.parents[k].append(v)
        self.edges = {(v, k) for v, ks in self.children.items() for k in ks}
        self.topo = self._topo()

    def _topo(self):
        indeg = {v: len(set(self.parents[v])) for v in self.nodes}
        st = [v for v in self.nodes if indeg[v] == 0]
        order = []
        while st:
            v = st.pop()
            order.append(v)
            for k in set(self.children[v]):
                indeg[k] -= 1
                if indeg[k] == 0:
                    st.append(k)
        return order if len(order) == self.n else None  # None => цикл

    def signature(self):
        return hashlib.md5(self.path.read_bytes()).hexdigest()


# ------------------------------------------------------------ структура
def levels(g):
    lev = {}
    for v in g.topo:
        lev[v] = max((lev[p] + 1 for p in g.parents[v]), default=0)
    return lev


def max_antichain(g):
    """Ширина = N - max паросочетание в транзитивном замыкании (Дилворт)."""
    reach = {}
    for v in reversed(g.topo):
        r = set()
        for k in g.children[v]:
            r.add(k)
            r |= reach[k]
        reach[v] = r
    match = {}

    def try_(u, seen):
        for w in reach[u]:
            if w in seen:
                continue
            seen.add(w)
            if w not in match or try_(match[w], seen):
                match[w] = u
                return True
        return False

    m = sum(try_(u, set()) for u in g.nodes)
    return g.n - m


def critical_path(g):
    d = {}
    for v in reversed(g.topo):
        d[v] = g.dur[v] + max((d[k] for k in g.children[v]), default=0)
    return max(d.values()), d  # d[v] - bottom level


def graph_metrics(g):
    lev = levels(g)
    depth = max(lev.values()) + 1
    sizes = [sum(1 for v in lev if lev[v] == i) for i in range(depth)]
    skip = sum(1 for (a, b) in g.edges if lev[b] - lev[a] > 1)
    cp, _ = critical_path(g)
    total = sum(g.dur.values())
    outd = [len(set(g.children[v])) for v in g.nodes]
    ind = [len(set(g.parents[v])) for v in g.nodes]
    return dict(
        n=g.n, edges=len(g.edges), density=len(g.edges) / g.n, depth=depth,
        width=max_antichain(g), max_level=max(sizes), sources=sum(1 for x in ind if x == 0),
        sinks=sum(1 for x in outd if x == 0), max_in=max(ind), max_out=max(outd),
        avg_out=sum(outd) / g.n, skip_frac=skip / max(len(g.edges), 1),
        cp=cp, work=total, parallelism=total / cp,
        n_bufs=sum(len(b) for b in g.bufs.values()),
        buf_total=sum(s for b in g.bufs.values() for s, _ in b),
    ), lev, sizes


# -------------------------------------------------------------- проверки
def check_common(g, name_n, buf_type, cls, k_name):
    errs = []
    if g.topo is None:
        errs.append("граф содержит цикл")
        return errs
    if g.n != name_n:
        errs.append(f"число вершин {g.n} != {name_n} из имени")
    if not g.ids_ok:
        errs.append("id вершин не 0..N-1")
    if any(not (10 <= d <= 100) for d in g.dur.values()):
        errs.append(f"длительности вне [10,100]: {min(g.dur.values())}..{max(g.dur.values())}")
    for v, bl in g.bufs.items():
        if any(not (1 <= s <= 100) for s, _ in bl):
            errs.append(f"вес буфера вне [1,100] у вершины {v}")
            break
    for v in g.nodes:
        ks = g.children[v]
        if len(ks) != len(set(ks)):
            errs.append(f"повторные рёбра у {v}")
            break
    for v, bl in g.bufs.items():
        outd = len(g.children[v])
        if buf_type == "1" and len(bl) > 1:
            errs.append(f"тип буфера 1, но у вершины {v} {len(bl)} буферов")
            break
        if buf_type == "N_uniform" and outd:
            want = math.ceil(math.sqrt(outd))
            counts = [len(ks) for _, ks in bl]
            if len(bl) != want or max(counts) - min(counts) > 1:
                errs.append(f"N_uniform: у {v} outdeg={outd}, буферов {len(bl)} (ожид. {want}), по {counts}")
                break
    return errs


def check_class(g, cls, k_name, m, lev, sizes):
    errs, notes = [], []
    if cls == "random":
        if m["max_in"] > 2:
            errs.append(f"random: предков до {m['max_in']} (>2)")
        if m["max_out"] > 6:
            errs.append(f"random: потомков до {m['max_out']} (>6)")
        if not (1.2 <= m["density"] <= 1.8):
            notes.append(f"плотность {m['density']:.2f} вне ~1.2..1.8 (в дипломе 1.47)")
    elif cls == "triadag":
        k = k_name
        want_n = k * (k + 1) // 2
        if g.n != want_n:
            errs.append(f"triadag{k}: N={g.n}, ожидается {want_n}")
        if sizes != list(range(k, 0, -1)):
            errs.append(f"слои {sizes} != {list(range(k, 0, -1))}")
        # точная структура генератора: первая вершина слоя -> все вершины следующего слоя,
        # остальные -> одна вершина v + размер слоя
        exp, nxt, nl = set(), 0, k
        for v in range(want_n):
            if v == nxt:
                nxt += nl
                nl -= 1
                exp |= {(v, c) for c in range(nxt, nxt + nl)}
            else:
                exp.add((v, v + nl))
        if g.edges != exp:
            errs.append(f"рёбра отличаются от структуры Гаусса-Жордана (лишних {len(g.edges - exp)}, недостаёт {len(exp - g.edges)})")
    elif cls == "layered":
        want_layers = int(g.n ** (2 / 3))
        if m["depth"] != want_layers:
            notes.append(f"слоёв {m['depth']}, по формуле int(N^(2/3)) = {want_layers}")
        if m["max_in"] > 12 or m["max_out"] > 12:
            notes.append(f"степень до {max(m['max_in'], m['max_out'])}")
        if not (1.2 <= m["density"] <= 1.8):
            notes.append(f"плотность {m['density']:.2f} вне ~1.2..1.8 (в дипломе 1.49)")
    return errs, notes


# ---------------------------------------------------- память и расписания
def mem_lower_bound(g):
    """Необходимо: при выполнении v живы его буферы и буферы родителей, где v потребитель."""
    best = 0
    for v in g.nodes:
        own = sum(s for s, _ in g.bufs[v])
        par = sum(s for p in set(g.parents[v]) for s, ks in g.bufs[p] if v in ks)
        best = max(best, own + par)
    return best


def seq_peak(g, order):
    pos = {v: i for i, v in enumerate(order)}
    last = {}
    for v in g.nodes:
        for b, (s, ks) in enumerate(g.bufs[v]):
            last[(v, b)] = max(pos[k] for k in ks)
    alive, peak, cur = set(), 0, 0
    for i, v in enumerate(order):
        for b, (s, _) in enumerate(g.bufs[v]):
            alive.add((v, b))
            cur += s
        peak = max(peak, cur)
        for key in [key for key in alive if last[key] == i]:  # освобождаются после выполнения v
            alive.discard(key)
            cur -= g.bufs[key[0]][key[1]][0]
    return peak


def seq_min_peak(g, tries=300, seed=0):
    """Верхняя оценка минимального пика последовательного расписания (эвристика с рестартами)."""
    rnd = random.Random(seed)
    best = None
    for t in range(tries):
        indeg = {v: len(set(g.parents[v])) for v in g.nodes}
        ready = [v for v in g.nodes if indeg[v] == 0]
        done, order = set(), []
        remaining = {(v, b): len(set(ks)) for v in g.nodes for b, (s, ks) in enumerate(g.bufs[v])}
        while ready:
            def delta(v):
                alloc = sum(s for s, _ in g.bufs[v])
                freed = 0
                for p in set(g.parents[v]):
                    for b, (s, ks) in enumerate(g.bufs[p]):
                        if v in ks and remaining[(p, b)] == 1:
                            freed += s
                return alloc - freed
            noise = 0 if t == 0 else rnd.random() * 30 * (t % 5)
            v = min(ready, key=lambda x: delta(x) + rnd.random() * noise)
            ready.remove(v)
            order.append(v)
            for p in set(g.parents[v]):
                for b, (s, ks) in enumerate(g.bufs[p]):
                    if v in ks:
                        remaining[(p, b)] -= 1
            for k in set(g.children[v]):
                indeg[k] -= 1
                if indeg[k] == 0:
                    ready.append(k)
        pk = seq_peak(g, order)
        best = pk if best is None else min(best, pk)
    return best


def list_schedule(g, P):
    """Жадное расписание без ограничения памяти (приоритет - bottom level). -> (makespan, пик памяти, исп. процессоров)."""
    _, bl = critical_path(g)
    indeg = {v: len(set(g.parents[v])) for v in g.nodes}
    ready_t = {v: 0 for v in g.nodes}
    ready = [(-bl[v], v) for v in g.nodes if indeg[v] == 0]
    heapq.heapify(ready)
    free = [0] * P
    start, end = {}, {}
    running = []  # (end, v)
    t = 0
    pending = set(g.nodes)
    events = []
    while pending:
        # назначить всё готовое на свободные процессоры в момент t
        free_procs = [i for i in range(P) if free[i] <= t]
        while ready and free_procs:
            _, v = heapq.heappop(ready)
            i = free_procs.pop()
            start[v], end[v] = t, t + g.dur[v]
            free[i] = end[v]
            pending.discard(v)
            heapq.heappush(events, (end[v], v))
        if not pending and not ready:
            break
        if not events:
            break
        t, v = heapq.heappop(events)
        finished = [v]
        while events and events[0][0] == t:
            finished.append(heapq.heappop(events)[1])
        for v in finished:
            for k in set(g.children[v]):
                indeg[k] -= 1
                if indeg[k] == 0:
                    heapq.heappush(ready, (-bl[k], k))
    makespan = max(end.values())
    # пик памяти
    ev = []
    for v in g.nodes:
        for s, ks in g.bufs[v]:
            ev.append((start[v], 1, s))
            ev.append((max(end[k] for k in ks), 0, -s))  # освобождение раньше выделения при равенстве
    ev.sort()
    cur = peak = 0
    for _, _, d in ev:
        cur += d
        peak = max(peak, cur)
    used = len({1 for _ in range(1)})
    # число реально одновременно работающих (пик параллелизма)
    pts = sorted([(start[v], 1) for v in g.nodes] + [(end[v], -1) for v in g.nodes], key=lambda x: (x[0], x[1]))
    c = m = 0
    for _, d in pts:
        c += d
        m = max(m, c)
    return makespan, peak, m


# ---------------------------------------------------------------- тренды
def trend_outliers(ns, ys, thr):
    """Отклонения от линейного тренда по N (в долях среднего значения) и скачки между соседними N."""
    flags = []
    if len(ns) < 4:
        return flags
    mean_n, mean_y = sum(ns) / len(ns), sum(ys) / len(ys)
    sxx = sum((x - mean_n) ** 2 for x in ns)
    slope = sum((x - mean_n) * (y - mean_y) for x, y in zip(ns, ys)) / sxx if sxx else 0
    for x, y in zip(ns, ys):
        pred = mean_y + slope * (x - mean_n)
        scale = max(abs(pred), 1e-9)
        if abs(y - pred) / scale > thr:
            flags.append((x, y, pred))
    return flags


METRICS = [("depth", "число слоёв"), ("width", "ширина (макс. антицепь)"), ("density", "рёбер / вершин"),
           ("max_out", "макс. исходящая степень"), ("max_in", "макс. входящая степень"),
           ("skip_frac", "доля рёбер-перескоков"), ("parallelism", "работа / крит. путь"),
           ("sources", "число источников")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-n", type=int, default=10**9)
    ap.add_argument("--outdir", default="analysis")
    ap.add_argument("--trend-thr", type=float, default=0.35, help="порог отклонения от тренда (доля)")
    args = ap.parse_args()
    out = ROOT / args.outdir
    out.mkdir(exist_ok=True)
    rep = []

    def say(s=""):
        print(s)
        rep.append(s)

    # --- загрузка, группировка копий по (класс,N,буфер)
    groups = defaultdict(list)
    for p in sorted((ROOT / "article_mix").glob("*.txt")):
        m = NAME_RE.match(p.stem)
        if not m:
            say(f"[!] нестандартное имя {p.name}")
            continue
        cls, k, n, buf, P, M = m.groups()
        if int(n) > args.max_n:
            continue
        groups[(cls, int(k) if k else 0, int(n), buf)].append((int(P), int(M), p))
    say(f"Файлов-графов: {sum(len(v) for v in groups.values())}, разных (класс,N,буфер): {len(groups)}")

    rows, grid_rows, problems, notes = [], [], [], []
    base = {}
    for key, items in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][3])):
        cls, k, n, buf = key
        sigs = {}
        for P, M, p in items:
            sigs.setdefault(Graph(p).signature(), []).append(p.name)
        if len(sigs) > 1:
            problems.append(f"{cls}{k or ''}_{n}_{buf}: копии графа для разных (P,M) НЕ идентичны ({len(sigs)} вариантов)")
        g = Graph(items[0][2])
        errs = check_common(g, n, buf, cls, k)
        if g.topo is None:
            problems += [f"{items[0][2].name}: {e}" for e in errs]
            continue
        m, lev, sizes = graph_metrics(g)
        e2, n2 = check_class(g, cls, k, m, lev, sizes)
        problems += [f"{cls}{k or ''}_{n}_{buf}: {e}" for e in errs + e2]
        notes += [f"{cls}{k or ''}_{n}_{buf}: {e}" for e in n2]
        base[key] = (g, m)
        rows.append(dict(cls=cls, k=k, buf=buf, **m))

        # --- сетка P, M
        Ps = sorted({P for P, _, _ in items})
        Ms = sorted({M for _, M, _ in items})
        W = m["width"]
        lb = mem_lower_bound(g)
        ub = seq_min_peak(g)
        sat = {P: list_schedule(g, P) for P in Ps}
        for P in Ps:
            mk, peak, _ = sat[P]
            for M in Ms:
                grid_rows.append(dict(cls=cls, k=k, n=n, buf=buf, P=P, M=M, width=W, lb_mem=lb,
                                      seq_peak_ub=ub, sat_mem=peak, sat_makespan=mk,
                                      lb_makespan=max(m["cp"], math.ceil(m["work"] / P)),
                                      buf_total=m["buf_total"]))

    # --- запись csv
    with open(out / "graph_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "pm_grid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grid_rows[0]))
        w.writeheader()
        w.writerows(grid_rows)

    say("\n=== 1. Корректность генерации ===")
    say("Нарушения:" if problems else "Нарушений не найдено.")
    for s in problems:
        say("  ! " + s)
    say("Замечания:" if notes else "Замечаний нет.")
    for s in notes[:60]:
        say("  - " + s)
    if len(notes) > 60:
        say(f"  ... ещё {len(notes) - 60}")

    # --- гладкость по N
    say("\n=== 2. Структурная гладкость по N (внутри класса и типа буфера) ===")
    series = defaultdict(list)
    for r in rows:
        series[(r["cls"], r["buf"])].append(r)
    for (cls, buf), rs in sorted(series.items()):
        rs.sort(key=lambda r: r["n"])
        ns = [r["n"] for r in rs]
        say(f"\n{cls}, буфер {buf}: N = {ns[0]}..{ns[-1]} ({len(ns)} графов)")
        for key, label in METRICS:
            ys = [r[key] for r in rs]
            fl = trend_outliers(ns, ys, args.trend_thr) if key in ("depth", "width", "density", "parallelism") else []
            jumps = [(ns[i], ys[i - 1], ys[i]) for i in range(1, len(ys))
                     if max(ys[i - 1], ys[i]) > 0 and abs(ys[i] - ys[i - 1]) / max(ys[i - 1], ys[i]) > 0.5
                     and key in ("depth", "width", "density", "parallelism")]
            if fl or jumps:
                say(f"  {label}: выбросы от тренда " + ", ".join(f"N={x}: {y:.2f} (тренд {p:.2f})" for x, y, p in fl)
                    + ("; " if fl and jumps else "")
                    + ("скачки (>50% между соседними N) " + ", ".join(f"N={x}: {a:.2f}->{b:.2f}" for x, a, b in jumps) if jumps else ""))
        say("  N: depth width dens max_out max_in skip%  par")
        for r in rs:
            say(f"  {r['n']:>3}: {r['depth']:>4} {r['width']:>5} {r['density']:.2f} {r['max_out']:>7} {r['max_in']:>6} "
                f"{100 * r['skip_frac']:>5.0f} {r['parallelism']:.2f}")

    # --- сетка P/M
    say("\n=== 3. Сетка (P, M) ===")
    by_graph = defaultdict(list)
    for r in grid_rows:
        by_graph[(r["cls"], r["k"], r["n"], r["buf"])].append(r)
    bad_lb, hi_p, lo_p, m_below_ub, m_hi, tot = [], [], [], [], [], 0
    for key, rs in sorted(by_graph.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][3])):
        tot += 1
        W = rs[0]["width"]
        Pmax = max(r["P"] for r in rs)
        Ms = sorted({r["M"] for r in rs})
        lb, ub, total = rs[0]["lb_mem"], rs[0]["seq_peak_ub"], rs[0]["buf_total"]
        tag = f"{key[0]}{key[1] or ''}_{key[2]}_{key[3]}"
        if Ms[0] < lb:
            bad_lb.append(f"{tag}: M_min={Ms[0]} < необходимой нижней границы {lb} - допустимого расписания НЕТ")
        if Pmax > W:
            hi_p.append(f"{tag}: P_max={Pmax} > ширины графа {W}")
        elif Pmax < 0.5 * W:
            lo_p.append(f"{tag}: P_max={Pmax} << ширины {W}")
        if Ms[0] < ub:
            m_below_ub.append(f"{tag}: M_min={Ms[0]} < пика лучшего последовательного расписания {ub} (LB {lb}); допустимость не гарантирована")
        for P in sorted({r["P"] for r in rs}):
            sat = next(r for r in rs if r["P"] == P)["sat_mem"]
            if Ms[-1] > 1.3 * sat:
                m_hi.append(f"{tag}, P={P}: M_max={Ms[-1]} > 1.3 x пик без ограничения памяти ({sat})")
    say(f"Проверено наборов (класс,N,буфер): {tot}")
    for title, lst in (("M_min меньше НЕОБХОДИМОЙ границы (расписания не существует)", bad_lb),
                       ("P_max больше ширины графа (лишние процессоры)", hi_p),
                       ("P_max меньше половины ширины (информативно)", lo_p),
                       ("M_min ниже пика последовательного расписания (допустимость не гарантирована)", m_below_ub),
                       ("M_max заметно больше пика без ограничений памяти при данном P (лишние значения)", m_hi)):
        say(f"\n{title}: {len(lst)} из {tot if 'M_max' not in title else sum(len(v) for v in by_graph.values()) // 3 or tot}")
        for s in lst[:25]:
            say("  " + s)
        if len(lst) > 25:
            say(f"  ... ещё {len(lst) - 25}")

    say("\nПравила построения сетки (по диплому) и ширина диапазона M:")
    rule_bad, narrow, ratios = [], [], []
    for key, rs in sorted(by_graph.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][3])):
        Ps = sorted({r["P"] for r in rs})
        Ms = sorted({r["M"] for r in rs})
        tag = f"{key[0]}{key[1] or ''}_{key[2]}_{key[3]}"
        pm = Ps[-1]
        want_p = [4, (4 + pm) // 2, pm] if pm >= 50 else [2, (2 + pm) // 2, pm]
        if Ps != sorted(set(want_p)):
            rule_bad.append(f"{tag}: P={Ps}, по правилу {want_p}")
        if len(Ms) == 3 and Ms[1] != (Ms[0] + Ms[2]) // 2:
            rule_bad.append(f"{tag}: M={Ms}, средний != полусумма крайних")
        ratios.append((Ms[-1] / Ms[0], tag))
        if Ms[-1] / Ms[0] < 1.15:
            narrow.append(f"{tag}: M = {Ms} (M_max/M_min = {Ms[-1] / Ms[0]:.2f})")
    say(f"  нарушений правил P/M: {len(rule_bad)}")
    for sline in rule_bad[:15]:
        say("    " + sline)
    rr = sorted(r for r, _ in ratios)
    say(f"  M_max/M_min: min {rr[0]:.2f}, медиана {rr[len(rr) // 2]:.2f}, max {rr[-1]:.2f}")
    say(f"  узкий диапазон M (M_max/M_min < 1.15, три значения почти не различаются): {len(narrow)} из {len(ratios)}")
    for sline in narrow[:20]:
        say("    " + sline)
    low = []
    for key, rs in by_graph.items():
        P0 = min(r["P"] for r in rs)
        r0 = next(r for r in rs if r["P"] == P0)
        low.append(max(r["M"] for r in rs) / r0["sat_mem"])
    low.sort()
    say(f"  M_max / (пик памяти без ограничений при минимальном P): медиана {low[len(low) // 2]:.2f}, max {low[-1]:.2f}")
    say("\nСводка по классам (медианы): P_max/ширина, M_min/LB, M_min/seq, M_max/пик(P_max)")
    agg = defaultdict(list)
    for key, rs in by_graph.items():
        Pm = max(r["P"] for r in rs)
        Ms = sorted({r["M"] for r in rs})
        r0 = rs[0]
        sat = next(r for r in rs if r["P"] == Pm)["sat_mem"]
        agg[key[0]].append((Pm / r0["width"], Ms[0] / max(r0["lb_mem"], 1), Ms[0] / r0["seq_peak_ub"], Ms[-1] / sat))
    for cls, vals in agg.items():
        med = [sorted(v[i] for v in vals)[len(vals) // 2] for i in range(4)]
        say(f"  {cls:8s} {med[0]:.2f}  {med[1]:.2f}  {med[2]:.2f}  {med[3]:.2f}")

    # --- графики структуры
    for cls in sorted({r["cls"] for r in rows}):
        fig, axes = plt.subplots(2, 4, figsize=(18, 7))
        for ax, (key, label) in zip(axes.flat, METRICS):
            for buf, mk in (("1", "o-"), ("N_uniform", "s--")):
                rs = sorted([r for r in rows if r["cls"] == cls and r["buf"] == buf], key=lambda r: r["n"])
                if rs:
                    ax.plot([r["n"] for r in rs], [r[key] for r in rs], mk, ms=4, label=f"буфер {buf}")
            ax.set_title(label)
            ax.set_xlabel("N")
            ax.grid(alpha=0.3)
        axes.flat[0].legend(fontsize=8)
        fig.suptitle(f"Структура графов класса {cls} по числу вершин")
        fig.tight_layout()
        fig.savefig(out / f"structure_{cls}.png", dpi=130)
        plt.close(fig)

    (out / "report.txt").write_text("\n".join(rep))
    print(f"\nОтчёт: {out / 'report.txt'}")


if __name__ == "__main__":
    main()
