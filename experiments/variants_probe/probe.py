#!/usr/bin/env python3
"""Пробный прогон: насколько новые "свойства" LP (как транзитивные ограничения) и перестановки SCIP
меняют время решения. Варианты строятся дописыванием строк в готовые .lp (семантика задачи не меняется)."""
import re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "graphgen"))
import analyze_graphs as ag
import choose_pm as cp

OUT = Path(__file__).resolve().parent
BASE = ROOT / "experiments" / "claude_mix"
GRAPHS = ["layered_14_1_3_257", "layered_15_1_5_227", "layered_10_1_2_162", "random_13_N_uniform_2_409",
          "random_15_1_3_560", "layered_11_1_3_259"]
TL = int(sys.argv[1]) if len(sys.argv) > 1 else 150

def make_variants(graph):
    m = re.match(r"^(.*)_(\d+)_(\d+)$", graph)
    P, M = int(m.group(2)), int(m.group(3))
    g = ag.Graph(ROOT / "claude_mix" / f"{graph}.txt")
    inst = cp.Inst(g)
    n = g.n
    r = cp.greedy(inst, P, M)
    UB = r[0] if r else inst.total_work
    CP, bl = ag.critical_path(g)
    top = {}
    for v in g.topo:
        top[v] = max((top[p] + g.dur[p] for p in set(g.parents[v])), default=0)
    # самый длинный путь i -> k (разность стартов)
    dist = {i: {} for i in range(n)}
    for i in range(n):
        dist[i][i] = 0
        for v in g.topo:
            if v in dist[i]:
                for k in set(g.children[v]):
                    dist[i][k] = max(dist[i].get(k, -1), dist[i][v] + g.dur[v])
    lp = (BASE / "inputs" / "new_no_tr" / "order" / f"{graph}_default_input.lp").read_text().split("\n")
    bi = lp.index("Bounds")
    rows_before, rest = lp[:bi], lp[bi:]
    def build(tb=False, sb=False, trt=False):
        rows, bounds = list(rows_before), []
        if tb:
            bounds += [f"    {top[i]} <= s_{i} <= {UB - bl[i]}" for i in range(n)]
            bounds.append(f"    {CP} <= l <= {UB}")
        if sb:
            for i in range(n):
                for k in range(2, P + 1):
                    prev = " - ".join(f"p_{k-1}_{j}" for j in range(i))
                    rows.append(f"    p_{k}_{i}" + (f" - {prev}" if prev else "") + " <= 0")
        if trt:
            direct = {(i, k) for i in range(n) for k in set(g.children[i])}
            for i in range(n):
                for k, d in dist[i].items():
                    if k != i and d > g.dur[i]:
                        rows.append(f"    s_{k} - s_{i} >= {d}")
        return "\n".join(rows + [rest[0]] + bounds + rest[1:])
    return {"base": build(), "tb": build(tb=True), "sb": build(sb=True), "trt": build(trt=True),
            "tb+sb+trt": build(True, True, True)}, UB

def run(job):
    graph, name, text, extra = job
    d = OUT / "lp"; d.mkdir(exist_ok=True)
    f = d / f"{graph}__{name}.lp"
    f.write_text(text)
    cmd = [str(ROOT / "bin" / "scip"), "-c", f"set limits time {TL}"] + [x for e in extra for x in ("-c", e)] + \
          ["-c", f"read {f}", "-c", "optimize", "-c", "quit"]
    t = time.time()
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    st = re.findall(r"SCIP Status\s*:\s*(.*)", out)
    tm = re.findall(r"Solving Time \(sec\)\s*:\s*([\d.]+)", out)
    pb = re.findall(r"Primal Bound\s*:\s*([-+0-9.e]+)", out)
    (d / f"{graph}__{name}.log").write_text(out)
    return graph, name, (float(tm[-1]) if tm else None), ("optimal" if st and "optimal" in st[-1] else (st[-1] if st else "?")), float(pb[-1]) if pb else None

if __name__ == "__main__":
    jobs, ubs = [], {}
    for gname in GRAPHS:
        vs, UB = make_variants(gname)
        ubs[gname] = UB
        for name, text in vs.items():
            jobs.append((gname, name, text, []))
        for s in (1, 2, 3):
            jobs.append((gname, f"perm{s}", vs["base"], [f"set randomization permutationseed {s}", "set randomization permutevars TRUE"]))
    res = {}
    with ThreadPoolExecutor(8) as ex:
        for graph, name, tm, st, pb in ex.map(run, jobs):
            res[(graph, name)] = (tm, st, pb)
            print(f"{graph:28s} {name:10s} {tm}  {st}  obj={pb}", flush=True)
    names = ["base", "tb", "sb", "trt", "tb+sb+trt", "perm1", "perm2", "perm3"]
    print("\nСВОДКА (время, с; * = не оптимум за лимит)")
    print(f"{'граф':28s} " + " ".join(f"{n:>9s}" for n in names))
    for g in GRAPHS:
        row = []
        for n in names:
            tm, st, pb = res[(g, n)]
            row.append(f"{tm:8.1f}{'' if st == 'optimal' else '*'}")
        print(f"{g:28s} " + " ".join(row))
