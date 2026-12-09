#!/usr/bin/env python3
"""Проба: насколько помогают ЛП "минимальные задержки" S_v - S_u >= t_u + span(J; P, M).

span(J) считаем сами: ЦЛП-подзадача на индуцированном подграфе J (работы между u и v), те же P и M,
буферы с внешними потомками/родителями отбрасываем (релаксация => нижняя оценка допустима).
"""
import re, subprocess, sys, random, shutil, time, itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import analyze_graphs as ag

OUT = Path(__file__).resolve().parent
BASE = ROOT / "experiments" / "claude_mix_2"
SC = str(ROOT / "bin" / "scip")
GEN = ROOT / "make_input_times_step3.py"
TASKS = ["triadag5_15_1_2_352", "triadag5_15_N_uniform_3_459", "random_14_N_uniform_2_527"]
KMIN, KMAX, MAXPAIRS = 2, 10, 70

def reach(g):
    desc = {}
    for v in reversed(g.topo):
        r = set()
        for k in g.children[v]:
            r.add(k); r |= desc[k]
        desc[v] = r
    return desc

def solve_sub(g, J, P, M, tag):
    """оптимум подзадачи (span) для множества работ J"""
    J = [v for v in g.topo if v in J]
    idx = {v: i for i, v in enumerate(J)}
    lines = ["prog_id prog_time weight_1: child_1 ... child_n, ..."]
    for v in J:
        bufs = []
        for s, ks in g.bufs[v]:
            kk = [idx[k] for k in ks if k in idx]
            if kk:
                bufs.append(f"{s}: {' '.join(map(str, kk))}")
        lines.append(f"{idx[v]}\t{g.dur[v]}\t" + (", ".join(bufs) if bufs else "0:"))
    d = OUT / "sub" / tag; d.mkdir(parents=True, exist_ok=True)
    gf = d / f"sub_{P}_{M}.txt"; gf.write_text("\n".join(lines))
    subprocess.run([sys.executable, str(GEN), "-i", str(gf), "-o", str(d / "lp") + "/"], capture_output=True)
    lp = d / "lp" / f"sub_{P}_{M}_default_input.lp"
    o = subprocess.run([SC, "-c", "set limits time 60", "-c", f"read {lp}", "-c", "optimize", "-c", "quit"], capture_output=True, text=True).stdout
    st = re.findall(r"SCIP Status\s*:\s*(.*)", o)[-1]
    pb = float(re.findall(r"Primal Bound\s*:\s*([-+0-9.e]+)", o)[-1])
    return (int(round(pb)) if "optimal" in st else None)

def compute_lags(task):
    m = re.match(r"^(.*)_(\d+)_(\d+)$", task); P, M = int(m.group(2)), int(m.group(3))
    g = ag.Graph(ROOT / "claude_mix" / f"{task}.txt")
    desc = reach(g)
    anc = {v: {u for u in g.nodes if v in desc[u]} for v in g.nodes}
    # самый длинный путь u -> v (по длительностям, включая u, без v)
    dist = {}
    for u in g.nodes:
        dd = {u: 0}
        for v in g.topo:
            if v in dd:
                for k in g.children[v]:
                    dd[k] = max(dd.get(k, -1), dd[v] + g.dur[v])
        dist[u] = dd
    cand = []
    for u in g.nodes:
        for v in desc[u]:
            J = desc[u] & anc[v]
            if KMIN <= len(J) <= KMAX:
                cand.append((u, v, frozenset(J)))
    random.Random(1).shuffle(cand)
    cand = cand[:MAXPAIRS]
    res = []
    t0 = time.time()
    for i, (u, v, J) in enumerate(cand):
        span = solve_sub(g, J, P, M, f"{task}_{i}")
        if span is None:
            continue
        lag = g.dur[u] + span
        implied = dist[u][v]
        res.append(dict(u=u, v=v, k=len(J), span=span, lag=lag, implied=implied))
    print(f"{task}: P={P} M={M}; кандидатов {len(cand)}, решено {len(res)} за {time.time() - t0:.0f} с; "
          f"строго сильнее цепочки: {sum(1 for r in res if r['lag'] > r['implied'])}; "
          f"макс прирост {max((r['lag'] - r['implied'] for r in res), default=0)}", flush=True)
    return g, res

def read_lp(task, combo):
    return (BASE / "inputs" / combo / "order" / f"{task}_default_input.lp").read_text().split("\n")

def add_rows(lines, rows):
    bi = lines.index("Bounds")
    return "\n".join(lines[:bi] + rows + lines[bi:])

def tb_with_lags(lines, g, lags):
    """пересчитать границы tb с дугами-задержками: ES' и bl' (UB берём из файла)"""
    ub = None
    for ln in lines:
        m = re.match(r"^\s*(\d+) <= l <= (\d+)\s*$", ln)
        if m: ub = int(m.group(2))
    arcs = defaultdict_list = {}
    arc = {}
    for v in g.nodes:
        for k in set(g.children[v]):
            arc[(v, k)] = g.dur[v]
    for r in lags:
        arc[(r["u"], r["v"])] = max(arc.get((r["u"], r["v"]), 0), r["lag"])
    out = {v: [] for v in g.nodes}
    for (a, b), w in arc.items():
        out[a].append((b, w))
    es = {v: 0 for v in g.nodes}
    for v in g.topo:
        for k, w in out[v]:
            es[k] = max(es[k], es[v] + w)
    bl = {}
    for v in reversed(g.topo):
        bl[v] = max([g.dur[v]] + [w + bl[k] for k, w in out[v]])
    cp = max(es[v] + bl[v] for v in g.nodes)
    new = []
    for ln in lines:
        m = re.match(r"^(\s*)(\d+) <= (s_(\d+)|l) <= (\d+)\s*$", ln)
        if m:
            if m.group(3) == "l":
                ln = f"{m.group(1)}{cp} <= l <= {ub}"
            else:
                v = int(m.group(4)); ln = f"{m.group(1)}{es[v]} <= s_{v} <= {ub - bl[v]}"
        new.append(ln)
    return new, cp

def run(job):
    task, name, text = job
    d = OUT / "lp"; d.mkdir(exist_ok=True)
    f = d / f"{task}__{name}.lp"; f.write_text(text)
    o = subprocess.run([SC, "-c", "set limits time 900", "-c", f"read {f}", "-c", "optimize", "-c", "quit"], capture_output=True, text=True).stdout
    st = re.findall(r"SCIP Status\s*:\s*(.*)", o)[-1]; t = float(re.findall(r"Solving Time \(sec\)\s*:\s*([\d.]+)", o)[-1])
    pb = float(re.findall(r"Primal Bound\s*:\s*([-+0-9.e]+)", o)[-1])
    return task, name, t, ("opt" if "optimal" in st else st), pb

if __name__ == "__main__":
    jobs = []
    for task in TASKS:
        g, lags = compute_lags(task)
        good = [r for r in lags if r["lag"] > r["implied"]]
        rows = [f"    s_{r['v']} - s_{r['u']} >= {r['lag']}" for r in good]
        base = read_lp(task, "new_no_tr_no_tb"); tb = read_lp(task, "new_no_tr_tb")
        tbl, cp = tb_with_lags(tb, g, good)
        print(f"   новый нижний предел длины (критический путь с задержками) cp' = {cp}; строк-задержек {len(rows)}", flush=True)
        jobs += [(task, "base", "\n".join(base)), (task, "base+lag", add_rows(base, rows)),
                 (task, "tb", "\n".join(tb)), (task, "tb+lag", add_rows(tb, rows)), (task, "tb+lag+bounds", add_rows(tbl, rows))]
    res = {}
    with ThreadPoolExecutor(8) as ex:
        for task, name, t, st, pb in ex.map(run, jobs):
            res[(task, name)] = (t, st, pb); print(f"{task:28s} {name:14s} {t:8.1f} с {st} obj={pb}", flush=True)
    names = ["base", "base+lag", "tb", "tb+lag", "tb+lag+bounds"]
    print("\nСВОДКА (с):", " ".join(f"{n:>14s}" for n in names), "  оптимум")
    for task in TASKS:
        print(f"{task:28s}", " ".join(f"{res[(task, n)][0]:14.1f}" for n in names), "  ", sorted({res[(task, n)][2] for n in names}))
