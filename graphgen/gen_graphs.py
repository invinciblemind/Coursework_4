#!/usr/bin/env python3
"""Новые генераторы скелетов графов (старый формат: node<TAB>size<TAB>children...),
пригодные для converter.py. Идея: структура (число слоёв, ширина, число источников,
плотность) задаётся ДЕТЕРМИНИРОВАННЫМИ плавными функциями от N, а случайность
только раскладывает рёбра. Поэтому

  * соседние по N графы похожи по структурным метрикам (нет скачков глубины/ширины),
  * но НЕ являются копиями друг друга: каждый граф порождается независимым seed,
    рёбра у соседних N совпадают лишь случайно, нет "базового" графа, к которому
    дорастают остальные.

Классы:
  layered  - слоистый: L(N)=round(1.15*sqrt(N)) слоёв, размеры слоёв различаются не более чем на 1,
             у каждой вершины не первого слоя есть предок в предыдущем слое, у каждой не
             последней есть потомок в следующем; остальные рёбра добираются до плотности
             DENSITY, доля "перескоков" через 1..MAX_SKIP слоёв задаётся SKIP_FRAC.
  random   - случайный DAG: s(N)=round(RAND_SRC_C*sqrt(N)) источников, остальные вершины имеют 1 или
             2 предка (доля двухпредковых подбирается под плотность), предки выбираются среди
             предыдущих вершин с экспоненциальным предпочтением близких (окно LOCALITY*sqrt(N)),
             потомков не больше MAX_OUT.
  triadag  - Гаусс-Жордан, N=k(k+1)/2, структура детерминирована (как в triadag_generator.py).

Отбор под плавный тренд (по умолчанию, --candidates 200): для каждого N порождается
CANDIDATES независимых графов; по медианам метрик (глубина, ширина, источники, стоки,
max-степени, плотность) строится квадратичный тренд по N, и выбирается кандидат, ближайший
к тренду. Графы остаются независимыми случайными (нет базового графа, который "дорастает"),
но скачков структуры нет. --candidates 1 отключает отбор.

Запуск:
  python3 gen_graphs.py layered --nmin 10 --nmax 40 --out skeletons/layered --seed 1
  python3 gen_graphs.py random  --nmin 10 --nmax 21 --out skeletons/random
  python3 gen_graphs.py triadag --kmin 4 --kmax 10 --out skeletons/triadag
Затем:  python3 converter.py skeletons/layered new_graphs/ --seed 42
"""
import argparse
import math
import random
from pathlib import Path

LAYER_C = 0.8      # число слоёв L = round(LAYER_C * sqrt(N))
DENSITY = 1.5      # целевое E/N для layered
MAX_SKIP = 3       # на сколько слоёв максимум перескакивает ребро
SKIP_FRAC = 0.3    # доля рёбер-перескоков среди дополнительных
MAX_IN_L, MAX_OUT_L = 4, 5
RAND_DENSITY = 1.4
LOCALITY = 4.0
RAND_SRC_C = 1.3   # число источников random: round(RAND_SRC_C * sqrt(N))
MAX_OUT = 6


def layered(n, seed):
    rnd = random.Random(seed * 1_000_003 + n)
    L = max(3, round(LAYER_C * math.sqrt(n)))
    base, extra = divmod(n, L)
    sizes = [base] * L
    for i in rnd.sample(range(L), extra):
        sizes[i] += 1
    layers, v = [], 0
    for s in sizes:
        layers.append(list(range(v, v + s)))
        v += s
    layer_of = {u: i for i, ly in enumerate(layers) for u in ly}
    edges, indeg, outdeg = set(), [0] * n, [0] * n

    def add(a, b):
        if (a, b) in edges or indeg[b] >= MAX_IN_L or outdeg[a] >= MAX_OUT_L:
            return False
        edges.add((a, b)); outdeg[a] += 1; indeg[b] += 1
        return True

    for i in range(1, L):  # каждая вершина имеет предка в предыдущем слое
        for b in layers[i]:
            cands = [a for a in layers[i - 1] if outdeg[a] < MAX_OUT_L]
            add(rnd.choice(cands or layers[i - 1]), b)
    for i in range(L - 1):  # каждая нестоковая вершина имеет потомка в следующем слое
        for a in layers[i]:
            if outdeg[a] == 0:
                cands = [b for b in layers[i + 1] if indeg[b] < MAX_IN_L]
                add(a, rnd.choice(cands or layers[i + 1]))
    target = round(DENSITY * n)
    extra = max(0, target - len(edges))
    n_skip = round(SKIP_FRAC * extra)  # точное число перескоков - меньше шума по N
    for count, skip in ((n_skip, True), (extra - n_skip, False)):
        done, tries = 0, 0
        while done < count and tries < 100 * n:
            tries += 1
            step = rnd.randint(2, MAX_SKIP) if skip else 1
            i = rnd.randrange(L - 1)
            if i + step >= L:
                continue
            if add(rnd.choice(layers[i]), rnd.choice(layers[i + step])):
                done += 1
    return n, edges, rnd


def random_dag(n, seed):
    rnd = random.Random(seed * 1_000_003 + n)
    s = max(2, round(RAND_SRC_C * math.sqrt(n)))
    p2 = min(1.0, max(0.0, RAND_DENSITY * n / (n - s) - 1))
    lam = max(1.0, LOCALITY * math.sqrt(n))
    edges, outdeg = set(), [0] * n
    for v in range(s, n):
        k = 2 if rnd.random() < p2 else 1
        cands = [u for u in range(v) if outdeg[u] < MAX_OUT]
        w = [math.exp(-(v - 1 - u) / lam) for u in cands]
        chosen = set()
        while len(chosen) < min(k, len(cands)):
            chosen.add(rnd.choices(cands, weights=w, k=1)[0])
        for u in chosen:
            edges.add((u, v)); outdeg[u] += 1
    for u in range(s):  # источники без потомков не допускаются
        if outdeg[u] == 0:
            par = {a for a, b in edges}
            cand = [b for b in range(u + 1, n) if sum(1 for a, bb in edges if bb == b) < 2 and (u, b) not in edges]
            if cand:
                b = rnd.choice(cand)
                edges.add((u, b)); outdeg[u] += 1
    return n, edges, rnd


def triadag(k, seed=0):
    rnd = random.Random(seed)
    edges, nxt, nl = set(), 0, k
    for v in range(k * (k + 1) // 2):
        if v == nxt:
            nxt += nl; nl -= 1
            edges |= {(v, c) for c in range(nxt, nxt + nl)}
        else:
            edges.add((v, v + nl))
    return k * (k + 1) // 2, edges, rnd


METRIC_KEYS = ("depth", "width", "sources", "sinks", "max_out", "max_in", "density")


def skeleton_metrics(n, edges, tmpdir):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import analyze_graphs as ag
    kids = {v: [] for v in range(n)}
    for a, b in edges:
        kids[a].append(b)
    lines = ["prog_id prog_time weight_1: child_1 ... child_n, ..."]
    for v in range(n):
        lines.append(f"{v}\t10\t" + (f"1: {' '.join(map(str, kids[v]))}" if kids[v] else "0:"))
    path = Path(tmpdir) / f"g{n}.txt"
    path.write_text("\n".join(lines))
    m, _, _ = ag.graph_metrics(ag.Graph(path))
    return m


def min_width(n):
    """Требуемая ширина (макс. антицепь = max_P_real): >=4 для N<20, >=6 для 20..30, >=8 для больших."""
    return 4 if n < 20 else (6 if n <= 30 else 8)


def family(cls, ns, seed, candidates):
    """{n: (n, edges, rnd)}; при candidates>1 - отбор кандидатов, ближайших к плавному тренду."""
    import tempfile
    gen = layered if cls == "layered" else random_dag
    if candidates <= 1:
        return {n: gen(n, seed) for n in ns}
    import numpy as np
    pool, mets = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for n in ns:
            pool[n] = [gen(n, seed * 10007 + c) for c in range(candidates)]
            mets[n] = [skeleton_metrics(nn, e, tmp) for nn, e, _ in pool[n]]
    trend = {}
    for k in METRIC_KEYS:
        med = [sorted(m[k] for m in mets[n])[candidates // 2] for n in ns]
        c = np.polyfit(ns, med, 2)
        trend[k] = {n: float(np.polyval(c, n)) for n in ns}
    out = {}
    for n in ns:
        def score(i):
            return sum(abs(mets[n][i][k] - trend[k][n]) / max(trend[k][n], 1.0) for k in METRIC_KEYS)
        ok = [i for i in range(candidates) if mets[n][i]["width"] >= min_width(n)] or list(range(candidates))
        out[n] = pool[n][min(ok, key=score)]
    return out


def write_old_format(path, n, edges, rnd):
    kids = {v: [] for v in range(n)}
    for a, b in sorted(edges):
        kids[a].append(b)
    lines = ["node\tsize\tchildren"]
    for v in range(n):
        lines.append(f"{v}\t{rnd.randint(1, 100)}" + "".join(f"\t{c}" for c in kids[v]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cls", choices=["layered", "random", "triadag"])
    ap.add_argument("--nmin", type=int, default=10)
    ap.add_argument("--nmax", type=int, default=40)
    ap.add_argument("--kmin", type=int, default=4)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--candidates", type=int, default=200, help="кандидатов на каждое N для отбора под тренд (1 - без отбора)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if a.cls == "triadag":
        for k in range(a.kmin, a.kmax + 1):
            n, e, r = triadag(k, a.seed)
            write_old_format(out / f"triadag{k}_{n}.txt", n, e, r)
    else:
        ns = list(range(a.nmin, a.nmax + 1))
        for n, (nn, e, r) in family(a.cls, ns, a.seed, a.candidates).items():
            write_old_format(out / f"{a.cls}_{n}.txt", nn, e, r)
    print("готово:", out)


if __name__ == "__main__":
    main()
