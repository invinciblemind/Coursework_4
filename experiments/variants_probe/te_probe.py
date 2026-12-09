#!/usr/bin/env python3
"""Проба свойства "te": границы на моменты завершения работ (переменные max_end_i_j) + сравнение с tb."""
import re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import probe
import analyze_graphs as ag

ROOT, OUT = probe.ROOT, probe.OUT
CONS = re.compile(r"^\s*max_end_(\d+)_(\d+) - s_(\d+) >= (\d+)\s*$")

def te_bounds(graph, lp_text, UB):
    g = ag.Graph(ROOT / "claude_mix" / f"{graph}.txt")
    _, bl = ag.critical_path(g)
    top = {}
    for v in g.topo:
        top[v] = max((top[p] + g.dur[p] for p in set(g.parents[v])), default=0)
    cons = defaultdict(set)
    for ln in lp_text.split("\n"):
        m = CONS.match(ln)
        if m:
            cons[(int(m.group(1)), int(m.group(2)))].add(int(m.group(3)))
    lines = []
    for (i, j), ks in sorted(cons.items()):
        lo = max(top[k] + g.dur[k] for k in ks)             # max_end >= самое раннее завершение потребителей
        hi = UB - min(bl[k] - g.dur[k] for k in ks)          # max_end <= UB - (минимальный "хвост" после завершения)
        assert lo <= hi, (graph, i, j, lo, hi)
        lines.append(f"    {lo} <= max_end_{i}_{j} <= {hi}")
    return lines

def with_bounds(text, extra):
    out, done = [], False
    for ln in text.split("\n"):
        out.append(ln)
        if ln == "Bounds" and not done:
            out += extra; done = True
    return "\n".join(out)

if __name__ == "__main__":
    jobs = []
    for gname in probe.GRAPHS:
        vs, UB = probe.make_variants(gname)
        te = te_bounds(gname, vs["base"], UB)
        jobs += [(gname, "base", vs["base"], []), (gname, "tb", vs["tb"], []),
                 (gname, "te", with_bounds(vs["base"], te), []), (gname, "tb+te", with_bounds(vs["tb"], te), [])]
    res = {}
    with ThreadPoolExecutor(8) as ex:
        for graph, name, tm, st, pb in ex.map(probe.run, jobs):
            res[(graph, name)] = (tm, st, pb)
            print(f"{graph:28s} {name:6s} {tm}  {st}  obj={pb}", flush=True)
    print("\nСВОДКА (с):   base       tb       te    tb+te   оптимум")
    for g in probe.GRAPHS:
        row = [res[(g, n)] for n in ("base", "tb", "te", "tb+te")]
        opts = {r[2] for r in row}
        print(f"{g:28s} " + " ".join(f"{r[0]:8.2f}{'' if r[1]=='optimal' else '*'}" for r in row) + f"   {sorted(opts)}")
