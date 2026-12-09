#!/usr/bin/env python3
"""Оценка семейства графов по N: плавность структурных метрик и "несхожесть-копий".

  roughness   - средний |y[N+1]-y[N]| / среднее y, после вычитания квадратичного тренда
                (чем меньше, тем плавнее; сравнивайте со старым набором);
  jaccard     - доля общих рёбер (по одинаковым id) у соседних N: ~1 => "копия с добавкой",
                малые значения => графы независимы;
  worst_jump  - максимальный скачок |y[N+1]-y[N]| / среднее y.

Сравнивает: (а) текущий article_mix, (б) новый генератор для --seeds кандидатов seed.
Запуск: python3 evaluate_family.py layered --nmin 10 --nmax 40 --seeds 30
"""
import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_graphs as ag  # noqa: E402
import gen_graphs as gg  # noqa: E402

KEYS = ["depth", "width", "density", "max_out", "max_in", "sources", "skip_frac", "sinks"]


def to_graph(n, edges, tmp):
    """Скелет -> Graph через новый формат (один буфер, времена 10)."""
    kids = {v: [] for v in range(n)}
    for a, b in edges:
        kids[a].append(b)
    lines = ["prog_id prog_time weight_1: child_1 ... child_n, ..."]
    for v in range(n):
        lines.append(f"{v}\t10\t" + (f"1: {' '.join(map(str, kids[v]))}" if kids[v] else "0:"))
    p = Path(tmp) / f"g{n}.txt"
    p.write_text("\n".join(lines))
    return ag.Graph(p)


def metrics(n, edges, tmp):
    g = to_graph(n, edges, tmp)
    m, _, _ = ag.graph_metrics(g)
    return m


def quad_detrend(ns, ys):
    # квадратичная аппроксимация методом наименьших квадратов (без numpy)
    import numpy as np
    c = np.polyfit(ns, ys, 2)
    return [y - np.polyval(c, x) for x, y in zip(ns, ys)]


def stats(series, edge_sets, ns):
    out = {}
    for k in KEYS:
        ys = [series[n][k] for n in ns]
        mean = sum(ys) / len(ys) or 1
        res = quad_detrend(ns, ys)
        rough = sum(abs(res[i + 1] - res[i]) for i in range(len(res) - 1)) / (len(res) - 1) / mean
        jump = max(abs(ys[i + 1] - ys[i]) for i in range(len(ys) - 1)) / mean
        out[k] = (rough, jump)
    jac = []
    for a, b in zip(ns, ns[1:]):
        ea, eb = edge_sets[a], edge_sets[b]
        jac.append(len(ea & eb) / len(ea | eb))
    return out, sum(jac) / len(jac), max(jac)


def current_set(cls, ns, tmp):
    import re
    series, es = {}, {}
    for n in ns:
        files = sorted((ROOT / "article_mix").glob(f"{cls}_{n}_1_*.txt")) or \
            sorted((ROOT / "article_mix").glob(f"{cls}_{n}_N_uniform_*.txt"))
        g = ag.Graph(files[0])
        series[n], _, _ = ag.graph_metrics(g)
        es[n] = set(g.edges)
    return series, es


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cls", choices=["layered", "random"])
    ap.add_argument("--nmin", type=int, default=10)
    ap.add_argument("--nmax", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=30)
    a = ap.parse_args()
    ns = list(range(a.nmin, a.nmax + 1))
    gen = gg.layered if a.cls == "layered" else gg.random_dag
    with tempfile.TemporaryDirectory() as tmp:
        cur_series, cur_es = current_set(a.cls, ns, tmp)
        cs, cj, cjm = stats(cur_series, cur_es, ns)
        print(f"{'метрика':10s} {'текущий: rough/jump':>22s}   новый (медиана по seed): rough/jump   [лучший seed]")
        results = []
        for seed in range(a.seeds):
            series, es = {}, {}
            for n in ns:
                nn, e, _ = gen(n, seed)
                series[n] = metrics(nn, e, tmp)
                es[n] = set(e)
            s, j, jm = stats(series, es, ns)
            score = sum(s[k][0] for k in ("depth", "width", "density", "max_out", "max_in", "sources"))
            results.append((score, seed, s, j, jm, series))
        results.sort(key=lambda r: r[0])
        med = results[len(results) // 2]
        best = results[0]
        for k in KEYS:
            print(f"{k:10s} {cs[k][0]:10.3f} /{cs[k][1]:6.2f}   {med[2][k][0]:10.3f} /{med[2][k][1]:6.2f}   "
                  f"[{best[2][k][0]:.3f} /{best[2][k][1]:.2f}]")
        print(f"Jaccard соседних N по рёбрам: текущий средн {cj:.3f} (макс {cjm:.3f}); "
              f"новый (медиана seed) средн {med[3]:.3f} (макс {med[4]:.3f})")
        sel = gg.family(a.cls, ns, 1, 200)
        sseries = {n: metrics(nn, e, tmp) for n, (nn, e, _) in sel.items()}
        ses = {n: set(e) for n, (nn, e, _) in sel.items()}
        ss, sj, sjm = stats(sseries, ses, ns)
        print("\nС ОТБОРОМ ПОД ТРЕНД (gen_graphs.py --candidates 200, seed 1):")
        for k in KEYS:
            print(f"{k:10s} {ss[k][0]:10.3f} /{ss[k][1]:6.2f}")
        print(f"Jaccard соседних N: средн {sj:.3f} (макс {sjm:.3f}); суммарная шероховатость "
              f"{sum(ss[k][0] for k in ('depth','width','density','max_out','max_in','sources')):.3f}")
        print("N: depth width dens max_out max_in src sinks skip%")
        for n in ns:
            m = sseries[n]
            print(f"{n:>3}: {m['depth']:>4} {m['width']:>5} {m['density']:.2f} {m['max_out']:>7} {m['max_in']:>6} "
                  f"{m['sources']:>3} {m['sinks']:>4} {100 * m['skip_frac']:>4.0f}")
        print(f"\nЛучший seed по плавности: {best[1]} (суммарная шероховатость {best[0]:.3f}; "
              f"медиана {med[0]:.3f}; текущий набор {sum(cs[k][0] for k in ('depth','width','density','max_out','max_in','sources')):.3f})")
        print("\nN: depth width dens max_out max_in src skip%  (лучший seed)")
        for n in ns:
            m = best[5][n]
            print(f"{n:>3}: {m['depth']:>4} {m['width']:>5} {m['density']:.2f} {m['max_out']:>7} {m['max_in']:>6} "
                  f"{m['sources']:>3} {100 * m['skip_frac']:>4.0f}")


if __name__ == "__main__":
    main()
