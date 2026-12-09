#!/usr/bin/env python3
"""Диаграмма "портфеля упорядочений" одной задачи (по событиям run_scip_portfolio.py).

Ось X - время от начала задачи. В момент завершения каждого упорядочения (его x) строится столбец,
высота которого - время работы этого упорядочения от старта до завершения (ось Y - тоже время, в тех же
единицах). Маркеры-треугольники на оси X - моменты старта упорядочений. Чёрная ступенчатая линия -
монотонно невозрастающее "лучшее время среди уже завершившихся": от момента первого завершения; уменьшается,
когда завершается упорядочение быстрее всех предыдущих. Серая пунктирная диагональ y = x - предел высоты:
упорядочения, стартовавшие в момент 0 (исходные 10), лежат строго на ней.

Цвет заливки - комбинация (tr/tb), цвет контура - порядок (5 исходных; случайные - серый контур и метка rN);
штриховка - запуск остановлен по лимиту (время/память). Над столбцом подпись: [T=tr][B=tb] порядок.

Примеры:
  python3 plot_portfolio.py --graph layered_10_1_2_162
  python3 plot_portfolio.py --all --n-max 15 --xunit min
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
COMBO_COLOR = {"new_no_tr_no_tb": "#a8c4ff", "new_tr_no_tb": "#ffd08a",
               "new_no_tr_tb": "#8fd9a8", "new_tr_tb": "#e9a3d6"}
COMBO_LABEL = {"new_no_tr_no_tb": "без tr, без tb", "new_tr_no_tb": "tr, без tb",
               "new_no_tr_tb": "без tr, tb", "new_tr_tb": "tr, tb"}
SORT_EDGE = {"default": "red", "reverse_tiers": "cyan", "tiers": "gold", "down_left": "lime", "up_right": "magenta"}
SORT_SHORT = {"default": "def", "tiers": "tie", "reverse_tiers": "rev", "up_right": "upr", "down_left": "dnl"}
UNITS = {"s": (1.0, "с"), "min": (60.0, "мин"), "h": (3600.0, "ч")}


def short(combo, sort):
    tr = "T" if combo.startswith("new_tr") else "-"
    tb = "B" if combo.endswith("_tb") and not combo.endswith("no_tb") else "-"
    return f"{tr}{tb} " + (SORT_SHORT[sort] if sort in SORT_SHORT else "r" + sort[4:])


def read_events(path):
    ev = []
    for ln in path.read_text().splitlines():
        if ln.strip():
            try:
                ev.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    return ev


def build(events):
    """-> t0, список экспериментов {combo, sort, start, end, status}, незавершённые.
    Паузы между сессиями (остановка и --skip-done позже) вырезаются: ось X - время работы."""
    starts, recs, t0, shift, last_t = {}, [], None, 0.0, None
    for e in events:
        if e["event"] == "task_start" and last_t is not None:
            shift += max(e["t"] - last_t, 0.0)  # пауза между сессиями
        t = e["t"] - shift
        last_t = e["t"]
        k = (e.get("combo"), e.get("sort"))
        if e["event"] == "task_start":
            t0 = t if t0 is None else t0
        elif e["event"] == "start":
            starts[k] = t
            t0 = t if t0 is None else min(t0, t)
        elif e["event"] == "done" and k in starts:
            recs.append(dict(combo=k[0], sort=k[1], start=starts.pop(k), end=t, status=e.get("status", ""),
                             solve=e.get("solve_time")))
        elif e["event"] == "aborted":
            starts.pop(k, None)
    return t0, recs, dict(starts)


def pick_unit(span):
    return "h" if span > 2 * 3600 else ("min" if span > 120 else "s")


def plot_graph(g, events_path, outdir, args):
    t0, recs, running = build(read_events(events_path))
    if not recs:
        return None
    unit = args.xunit if args.xunit != "auto" else pick_unit(max(r["end"] for r in recs) - t0)
    k, ulabel = UNITS[unit]
    for r in recs:
        r["x"] = (r["end"] - t0) / k
        r["y"] = max((r["end"] - r["start"]) / k, 1e-3)
        r["x0"] = (r["start"] - t0) / k
        r["cens"] = ("limit reached" in r["status"]) or ("interrupted" in r["status"])
    recs.sort(key=lambda r: r["x"])
    xmax = max(r["x"] for r in recs)
    fig, ax = plt.subplots(figsize=(args.width, 7.5))
    bw = max(xmax * 0.007, 1e-9)
    for r in recs:
        ax.bar(r["x"], r["y"], width=bw, color=COMBO_COLOR[r["combo"]],
               edgecolor=SORT_EDGE.get(r["sort"], "#555555"), linewidth=1.6, hatch="//" if r["cens"] else None, zorder=3)
        if args.labels:
            ax.annotate(short(r["combo"], r["sort"]), (r["x"], r["y"]), xytext=(0, 3), textcoords="offset points",
                        rotation=90, ha="center", va="bottom", fontsize=6.5)
    starts = defaultdict(list)
    for r in recs:
        starts[r["combo"]].append(r["x0"])
    for c, xs in starts.items():
        ax.plot(xs, [0] * len(xs), transform=ax.get_xaxis_transform(), ls="none", marker="^", ms=6,
                color=COMBO_COLOR[c], mec="k", mew=0.6, clip_on=False, zorder=4)
    # лучшая на данный момент
    best, xs, ys = float("inf"), [], []
    for r in recs:
        if r["y"] < best:
            best = r["y"]
            xs.append(r["x"]); ys.append(best)
    xs.append(xmax); ys.append(best)
    ax.step(xs, ys, where="post", color="black", lw=2.2, zorder=5)
    lo_y = max(min(r["y"] for r in recs) / 2, 1e-3)
    ax.plot([lo_y, xmax], [lo_y, xmax], ls=":", color="gray", lw=1.2, zorder=1)
    if args.logy:
        ax.set_yscale("log")
        lo = min(r["y"] for r in recs)
        ax.set_ylim(lo / 1.6, max(xmax, max(r["y"] for r in recs)) * 4.5)
    ax.set_xlim(-0.01 * xmax, xmax * 1.04)
    ax.set_xlabel(f"Время от начала задачи, {ulabel}   (треугольники на оси - старты упорядочений)")
    ax.set_ylabel(f"Время работы упорядочения (старт -> завершение), {ulabel}")
    ax.text(1.01, 0.02, "подписи над столбцами:\nT = tr, B = tb ('-' нет),\nпорядок: def tie rev upr dnl,\nrN = случайный сид N",
            transform=ax.transAxes, fontsize=8, va="bottom")
    ax.grid(axis="y", alpha=0.3, which="both")
    ax.set_axisbelow(True)
    first = recs[0]
    done_n = len(recs)
    n_cens = sum(r["cens"] for r in recs)
    ttl = f"{g}: завершено {done_n} упорядочений" + (f" (из них по лимиту {n_cens})" if n_cens else "")
    if running:
        ttl += f"; ещё идёт {len(running)}"
    ax.set_title(ttl + f"\nпервое завершение: {first['x']:.3g} {ulabel} ({short(first['combo'], first['sort'])}); "
                       f"лучшее время: {best:.3g} {ulabel}; последнее завершение: {xmax:.3g} {ulabel}", fontsize=10)
    handles = [Patch(facecolor=COMBO_COLOR[c], edgecolor="k", label=COMBO_LABEL[c]) for c in COMBO_COLOR]
    handles += [Patch(facecolor="white", edgecolor=e, linewidth=2, label=s) for s, e in SORT_EDGE.items()]
    handles += [Patch(facecolor="white", edgecolor="#555555", linewidth=2, label="rand<сид> (контур серый)"),
                Patch(facecolor="white", edgecolor="k", hatch="//", label="остановлено по лимиту"),
                Line2D([], [], color="black", lw=2.2, label="лучшее время среди завершённых"),
                Line2D([], [], color="gray", ls=":", label="y = x (старт в момент 0)"),
                Line2D([], [], ls="none", marker="^", color="w", mec="k", label="старт упорядочения")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0, fontsize=8.5)
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{g}.png"
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="experiments/claude_mix_2")
    ap.add_argument("--graph", default="", help="имена задач через запятую")
    ap.add_argument("--all", action="store_true", help="все задачи, для которых есть события")
    ap.add_argument("--n-min", type=int, default=0)
    ap.add_argument("--n-max", type=int, default=10 ** 9)
    ap.add_argument("--xunit", choices=["auto", "s", "min", "h"], default="auto")
    ap.add_argument("--linear-y", dest="logy", action="store_false", help="линейная шкала Y (по умолчанию логарифмическая)")
    ap.add_argument("--no-labels", dest="labels", action="store_false", help="без подписей над столбцами")
    ap.add_argument("--width", type=float, default=17)
    ap.add_argument("--dpi", type=int, default=140)
    ap.add_argument("--outdir", default=None, help="по умолчанию <base>/plots/portfolio")
    args = ap.parse_args()
    base = Path(args.base) if Path(args.base).is_absolute() else ROOT / args.base
    outdir = Path(args.outdir) if args.outdir else base / "plots" / "portfolio"
    names = [x for x in args.graph.split(",") if x]
    if args.all or not names:
        names = sorted(p.stem for p in (base / "events").glob("*.jsonl"))
    made = 0
    for g in names:
        parts = g.split("_")
        n = int(parts[1]) if len(parts) > 2 and parts[1].isdigit() else 0
        if not (args.n_min <= n <= args.n_max):
            continue
        p = base / "events" / f"{g}.jsonl"
        if not p.is_file():
            print(f"[!] нет событий для {g}")
            continue
        out = plot_graph(g, p, outdir, args)
        if out:
            made += 1
            print("сохранено:", out)
        else:
            print(f"[!] {g}: нет ни одного завершённого упорядочения")
    print(f"готово: {made} графиков")


if __name__ == "__main__":
    main()
