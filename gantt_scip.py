#!/usr/bin/env python3
"""Диаграмма Ганта + использование памяти для расписания, найденного SCIP по .lp.

Аналог visualisation/gantt_and_memory.py, но расписание берётся из решения SCIP:
  s_i   - время старта вершины i,
  p_k_i - вершина i выполняется на процессоре k (k = 1..P).
Буфер b вершины v занимает память с момента старта v до окончания последнего
потребителя из этого буфера (граф читается из article_mix/<граф>.txt).

Пример:
  python3 gantt_scip.py layered_19_1_2_494 --time-limit 600
Берётся LP "<класс>_<N>_<буфер>_lp2_<P>_<M>" (в нём действительно зашиты P и M).
"""
import argparse
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
NAME_RE = re.compile(r"^(.*_(?:1|N_uniform))_(\d+)_(\d+)$")
PALETTE = [(1, 0, 0), (0.5, 1, 0), (0, 1, 1), (1, 0, 1), (1, 0.5, 0), (0, 1, 0.5),
           (0, 0.5, 1), (1, 0, 0.5), (0.9, 0.9, 0.1), (0.5, 0, 1), (0, 1, 0), (0, 0, 1)]


def read_graph(path):
    """-> (время вершин, буферы {v: [(размер, [потребители])]})."""
    times, buffers = {}, {}
    for line in path.read_text().splitlines()[1:]:
        if not line.strip():
            continue
        parts = line.split()
        v, times[v] = parts[0], int(parts[1])
        bufs = []
        for chunk in " ".join(parts[2:]).split(", "):
            size, _, kids = chunk.partition(":")
            if int(size) == 0 and not kids.split():
                continue
            bufs.append((int(size), kids.split()))
        buffers[v] = bufs
    return times, buffers


def solve(lp, sol, log, time_limit, scip):
    cmd = [str(scip), "-c", f"read {lp}", "-c", f"set limits time {time_limit}",
           "-c", "optimize", "-c", f"write solution {sol}", "-c", "quit"]
    with open(log, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)


def read_solution(sol):
    s, proc = {}, {}
    makespan = None
    for line in sol.read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        name, val = parts[0], parts[1]
        try:
            val = float(val)
        except ValueError:
            continue
        m = re.fullmatch(r"s_(\d+)", name)
        if m:
            s[m.group(1)] = round(val)
        m = re.fullmatch(r"p_(\d+)_(\d+)", name)
        if m and val > 0.5:
            proc[m.group(2)] = int(m.group(1))
        if name == "l":
            makespan = round(val)
    return s, proc, makespan


def memory_intervals(times, buffers, start):
    """[(v, номер буфера, размер, t_alloc, t_free)]."""
    out = []
    for v, bufs in buffers.items():
        for i, (size, kids) in enumerate(bufs, 1):
            t1 = max((start[k] + times[k] for k in kids), default=start[v] + times[v])
            out.append((v, i, size, start[v], t1))
    return out


def memory_profile(intervals):
    events = sorted({t for *_, a, b in intervals for t in (a, b)})
    prof = []
    for a, b in zip(events, events[1:]):
        active = [(v, i, sz) for v, i, sz, t0, t1 in intervals if t0 <= a < t1]  # [t0, t1)
        prof.append((a, b, active))
    return prof


def draw(name, times, start, proc, makespan, intervals, M, P, out, subtitle):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9), sharex=True,
                                   gridspec_kw={"height_ratios": [max(P, 2), 3]})
    for v, t0 in start.items():
        k = proc[v]
        c = PALETTE[int(v) % len(PALETTE)]
        ax1.barh(k - 1, times[v], left=t0, height=0.7, color=c, edgecolor="white", linewidth=1.5)
        ax1.text(t0 + times[v] / 2, k - 1, v, ha="center", va="center", color="black", fontsize=8,
                 fontweight="bold")
    ax1.set_yticks(range(P))
    ax1.set_yticklabels([f"Процессор {k + 1}" for k in range(P)])
    ax1.invert_yaxis()
    ax1.grid(axis="x", linestyle="--", alpha=0.5)
    ax1.set_title(f"{name}: {subtitle}")

    peak = 0
    for a, b, active in memory_profile(intervals):
        bottom = 0
        for v, i, sz in active:
            ax2.add_patch(Rectangle((a, bottom), b - a, sz, facecolor="dodgerblue", alpha=0.7,
                                    edgecolor="black", linewidth=0.5))
            if (b - a) > makespan * 0.02 and sz > M * 0.03:
                ax2.text((a + b) / 2, bottom + sz / 2, f"{v}:{i}", ha="center", va="center", fontsize=6)
            bottom += sz
        peak = max(peak, bottom)
    ax2.axhline(M, color="red", linewidth=1)
    ax2.text(0, M * 1.02, f"M = {M}", color="red", fontsize=10, va="bottom")
    ax2.set_ylim(0, max(M, peak) * 1.12)
    ax2.set_xlim(0, makespan)
    ax2.set_xlabel("Время")
    ax2.set_ylabel("Память")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return peak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graph", help="имя графа из article_mix, напр. layered_19_1_2_494")
    ap.add_argument("--type", default="new_no_tr", choices=["new_no_tr", "new_tr"])
    ap.add_argument("--variant", default="default")
    ap.add_argument("--time-limit", type=int, default=600)
    ap.add_argument("--lp", help="явный путь к .lp (по умолчанию - lp2-вариант)")
    ap.add_argument("--reuse", action="store_true", help="не решать заново, если .sol уже есть")
    ap.add_argument("--outdir", default="gantt")
    args = ap.parse_args()

    m = NAME_RE.match(args.graph)
    if not m:
        raise SystemExit("не разобрал имя графа")
    prefix, P, M = m.group(1), int(m.group(2)), int(m.group(3))
    lp = Path(args.lp) if args.lp else ROOT / "inputs" / args.type / "order" / \
        f"{prefix}_lp2_{P}_{M}_{args.variant}_input.lp"
    if not lp.is_file():
        raise SystemExit(f"нет файла {lp}")
    outdir = ROOT / args.outdir
    outdir.mkdir(exist_ok=True)
    tag = f"{args.graph}_{args.type}_{args.variant}"
    sol, log = outdir / f"{tag}.sol", outdir / f"{tag}.log"
    if not (args.reuse and sol.is_file()):
        solve(lp, sol, log, args.time_limit, ROOT / "bin" / "scip")
    status = re.findall(r"SCIP Status\s*:\s*(.*)", log.read_text())
    status = status[-1] if status else "?"

    times, buffers = read_graph(ROOT / "article_mix" / f"{args.graph}.txt")
    start, proc, makespan = read_solution(sol)
    for v in times:  # нулевые значения в .sol не пишутся
        start.setdefault(v, 0)
    if len(proc) != len(times):
        raise SystemExit(f"в решении нет полного расписания ({len(proc)} процессоров из {len(times)}); "
                         f"статус SCIP: {status}")
    intervals = memory_intervals(times, buffers, start)
    makespan = makespan or max(start[v] + times[v] for v in start)
    out = outdir / f"{tag}.png"
    peak = draw(args.graph, times, start, proc, makespan, intervals, M, P, out,
                f"P={P}, M={M}, makespan={makespan}, {args.type}/{args.variant}")
    print(f"статус: {status}; makespan={makespan}; пик памяти={peak} (M={M}); "
          f"используется процессоров: {len(set(proc.values()))} из {P}")
    print("сохранено:", out)


if __name__ == "__main__":
    main()
