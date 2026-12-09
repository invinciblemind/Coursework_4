#!/usr/bin/env python3
"""Графики "как с ростом числа опробованных упорядочений убывает лучшее время" по ЛОГАМ SCIP.

По логам <base>/logs/<комбинация>/<задача>_<порядок>_input.log берутся статус и "Solving Time (sec)".

ОДНА ЗАДАЧА (plot_orderings.py --graph NAME):  два окна с общей осью X и общей осью Y (секунды, логарифм.)
  * верхнее: столбцы - время работы каждого из 64 упорядочений. По X - равные интервалы с подписью
    упорядочения (порядок = очередь запуска: 10 исходных, затем tb, затем случайные; --order);
  * нижнее: монотонно невозрастающая ступенчатая линия "лучшее время среди первых k упорядочений".
    Учитываются только решённые до оптимума запуски; остановленные по лимиту рисуются штриховкой.

ОБОБЩЕНИЕ НА МНОГО ЗАДАЧ (--summary):
  1. summary_heatmap.png   - строки = задачи (по N), столбцы = 64 упорядочения (в порядке очереди), цвет =
     lg(время / лучшее время задачи): сразу видно, какие упорядочения стабильно хороши/плохи и где растёт разброс;
  2. summary_best_curve.png - сколько осталось до лучшего: медиана и межквартильный размах отношения
     "лучшее среди первых k" / "лучшее из 64" по задачам, с разбивкой по числу вершин; слева в порядке очереди,
     справа - ожидание при случайном порядке опробования (точная формула для минимума k случайных из n);
  3. summary_winrate.png    - для каждого упорядочения доля задач, где оно в пределах --win-tol (5%) от лучшего,
     и медианное замедление относительно лучшего.

Примеры:
  python3 plot_orderings.py --graph layered_10_1_2_162
  python3 plot_orderings.py --all --n-max 15
  python3 plot_orderings.py --summary
"""
import argparse
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_scip_queue64 import variants_order, FINISHED_MARKERS  # noqa: E402

COMBO_COLOR = {"new_no_tr_no_tb": "#a8c4ff", "new_tr_no_tb": "#ffd08a",
               "new_no_tr_tb": "#8fd9a8", "new_tr_tb": "#e9a3d6"}
COMBO_LABEL = {"new_no_tr_no_tb": "без tr, без tb", "new_tr_no_tb": "tr, без tb",
               "new_no_tr_tb": "без tr, tb", "new_tr_tb": "tr, tb"}
SORT_EDGE = {"default": "red", "reverse_tiers": "cyan", "tiers": "gold", "down_left": "lime", "up_right": "magenta"}
MIN_T = 0.01  # SCIP округляет до 0.01 с; для логарифмической шкалы


def props(combo):
    p = []
    if combo.startswith("new_tr"):
        p.append("tr")
    if combo.endswith("_tb") and not combo.endswith("no_tb"):
        p.append("tb")
    return ",".join(p) if p else "-"


def label(v):
    return f"{v[1]} [{props(v[0])}]"


def graph_n(g):
    parts = g.split("_")
    return int(parts[1]) if len(parts) > 2 and parts[1].isdigit() else 0


def read_task(base, g, order):
    """{вариант: (время или None, 'ok'|'cens'|'none')}"""
    res = {}
    for v in order:
        f = base / "logs" / v[0] / f"{g}_{v[1]}_input.log"
        try:
            text = f.read_text(errors="replace")
        except OSError:
            res[v] = (None, "none"); continue
        st = re.findall(r"SCIP Status\s*:\s*(.*)", text)
        tm = re.findall(r"Solving Time \(sec\)\s*:\s*([\d.]+)", text)
        if not st or not tm:
            res[v] = (None, "none")
        elif "problem is solved" in st[-1]:
            res[v] = (max(float(tm[-1]), MIN_T), "ok")
        elif any(m in st[-1] for m in FINISHED_MARKERS):
            res[v] = (max(float(tm[-1]), MIN_T), "cens")
        else:
            res[v] = (None, "none")
    return res


def best_curve(order, data):
    """Ступень: лучшее среди решённых до оптимума среди первых k. -> list (None пока ничего нет)."""
    best, out, imps = float("inf"), [], []
    for i, v in enumerate(order):
        t, st = data[v]
        if st == "ok" and t < best:
            best = t
            imps.append(i)
        out.append(best if best < float("inf") else None)
    return out, imps


def ordered(kind, seed=1):
    return variants_order("tb-first" if kind == "queue" else "by-sort", seed)


# ------------------------------------------------------------------ одна задача
def plot_task(base, g, args, outdir):
    order = ordered(args.order)
    data = read_task(base, g, order)
    n_ok = sum(1 for v in order if data[v][1] == "ok")
    n_cens = sum(1 for v in order if data[v][1] == "cens")
    n_none = sum(1 for v in order if data[v][1] == "none")
    if n_ok + n_cens == 0:
        return None
    xs = np.arange(len(order))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(args.width, 10.5), sharex=True, sharey=True,
                                   gridspec_kw={"height_ratios": [3, 2], "hspace": 0.06})
    ts = [t for t, st in data.values() if t]
    ymin, ymax = min(0.8, min(ts) / 1.5), max(ts) * 2.2  # ось времени всегда начинается с 1 с или чуть ниже
    for i, v in enumerate(order):
        t, st = data[v]
        if st == "none":
            ax1.plot([i], [ymin * 1.15], marker="x", color="#999999", ms=5, zorder=3)
            continue
        ax1.bar(i, t, width=0.72, color=COMBO_COLOR[v[0]], edgecolor=SORT_EDGE.get(v[1], "#555555"),
                linewidth=1.5, hatch="//" if st == "cens" else None, zorder=3)
    ok_times = [(data[v][0], i) for i, v in enumerate(order) if data[v][1] == "ok"]
    curve, imps = best_curve(order, data)
    if ok_times:
        t_best, i_best = min(ok_times)
        ax1.bar(i_best, t_best, width=0.72, color="none", edgecolor="black", linewidth=2.6, zorder=4)
    ax1.set_yscale("log")
    ax1.set_ylim(ymin, ymax)
    ax1.set_ylabel("Время работы упорядочения, с")
    ax1.grid(axis="y", alpha=0.3, which="both")
    ax1.set_axisbelow(True)
    # границы групп очереди
    if args.order == "queue":
        for xb in (9.5, 19.5):
            ax1.axvline(xb, color="#888", ls="--", lw=0.8, zorder=1)
        for x0, x1, name in ((-0.5, 9.5, "исходные 10 (без tb)"), (9.5, 19.5, "tb × исходные порядки"),
                             (19.5, 63.5, "случайные порядки (rand<сид> × 4 комбинации)")):
            ax1.text((x0 + x1) / 2, 1.005, name, transform=ax1.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5)
    # нижнее окно: ступень
    pts = [(i, c) for i, c in enumerate(curve) if c is not None]
    if pts:
        x0 = pts[0][0]
        xx = [p[0] for p in pts] + [len(order) - 1]
        yy = [p[1] for p in pts] + [pts[-1][1]]
        ax2.step(xx, yy, where="post", color="black", lw=2.2, zorder=3)
        for i in imps:
            ax2.plot([i], [curve[i]], marker="o", color="black", ms=5, zorder=4)
            ax2.annotate(f"{label(order[i])}\n{curve[i]:.3g} с", (i, curve[i]), xytext=(4, 6), textcoords="offset points",
                         fontsize=7, rotation=0, ha="left", va="bottom")
    ax2.set_yscale("log")
    ax2.set_ylabel("Лучшее время среди первых k, с")
    ax2.grid(axis="y", alpha=0.3, which="both")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([label(v) for v in order], rotation=90, fontsize=7)
    ax2.set_xlim(-0.8, len(order) - 0.2)
    ax2.set_xlabel("Упорядочение (в порядке опробования; k = номер слева направо)")
    # заголовок и статистика
    m = re.match(r"^(.*)_(\d+)_(\d+)$", g)
    pm = f", P={m.group(2)}, M={m.group(3)}" if m else ""
    ttl = f"{g}{pm}: решено до оптимума {n_ok} из {len(order)}"
    if n_cens:
        ttl += f", по лимиту {n_cens}"
    if n_none:
        ttl += f", нет/недописано {n_none}"
    if ok_times:
        first10 = [data[v][0] for v in order[:10] if data[v][1] == "ok"]
        gain = f"; лучший из первых 10: {min(first10):.3g} с → лучший из всех: {t_best:.3g} с (×{min(first10) / t_best:.2g})" if first10 else ""
        ttl += f"\nлучшее: {label(order[i_best])} {t_best:.3g} с{gain}"
    fig.suptitle(ttl, fontsize=11, y=0.945)
    handles = [Patch(facecolor=COMBO_COLOR[c], edgecolor="k", label=COMBO_LABEL[c]) for c in COMBO_COLOR]
    handles += [Patch(facecolor="white", edgecolor=e, linewidth=2, label=s) for s, e in SORT_EDGE.items()]
    handles += [Patch(facecolor="white", edgecolor="#555555", linewidth=2, label="rand<сид> (серый контур)"),
                Patch(facecolor="white", edgecolor="k", hatch="//", label="остановлено по лимиту"),
                Patch(facecolor="none", edgecolor="black", linewidth=2.5, label="лучшее из всех"),
                Line2D([], [], ls="none", marker="x", color="#999999", label="нет результата")]
    ax1.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0, fontsize=8.5)
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{g}.png"
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------ обобщение по задачам
def expected_min_random(vals, k):
    """E[min из k случайных элементов (без возвращения) из vals] - точная формула."""
    v = sorted(vals)
    n = len(v)
    if k > n:
        return float("nan")
    den = math.comb(n, k)
    return sum(v[i] * math.comb(n - 1 - i, k - 1) for i in range(n - k + 1)) / den


def collect(base, args):
    order = ordered(args.order)
    graphs = set()
    for combo in COMBO_COLOR:
        for f in (base / "logs" / combo).glob("*_input.log"):
            m = re.match(r"^(.*?)_(?:default|reverse_tiers|tiers|up_right|down_left|rand\d+)_input\.log$", f.name)
            if m:
                graphs.add(m.group(1))
    tasks = []
    for g in sorted(graphs, key=lambda x: (graph_n(x), x)):
        if not (args.n_min <= graph_n(g) <= args.n_max):
            continue
        data = read_task(base, g, order)
        vec = [data[v][0] if data[v][1] in ("ok", "cens") else float("nan") for v in order]
        ok = [data[v][1] == "ok" for v in order]
        if sum(ok) >= args.min_done:
            tasks.append((g, graph_n(g), np.array(vec), np.array(ok)))
    return order, tasks


def summary(base, args, outdir):
    order, tasks = collect(base, args)
    if not tasks:
        print("нет задач с достаточным числом завершённых упорядочений (--min-done)")
        return
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"задач для обобщения: {len(tasks)} (N от {tasks[0][1]} до {tasks[-1][1]})")
    K = len(order)
    A = np.vstack([t[2] for t in tasks])  # задачи x упорядочения
    OK = np.vstack([t[3] for t in tasks])
    Ns = [t[1] for t in tasks]
    best = np.nanmin(np.where(OK, A, np.nan), axis=1)

    # 1. тепловая карта
    R = np.log10(A / best[:, None])
    fig, ax = plt.subplots(figsize=(args.width, max(5, 0.07 * len(tasks) + 3)))
    cmap = plt.get_cmap("viridis_r").copy()
    cmap.set_bad("#dddddd")
    im = ax.imshow(np.clip(R, 0, 3), aspect="auto", cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    ax.set_xticks(range(K))
    ax.set_xticklabels([label(v) for v in order], rotation=90, fontsize=6.5)
    ybound = [i for i in range(len(Ns)) if i == 0 or Ns[i] != Ns[i - 1]]
    ax.set_yticks(ybound)
    ax.set_yticklabels([f"N={Ns[i]}" for i in ybound], fontsize=7)
    for i in ybound[1:]:
        ax.axhline(i - 0.5, color="white", lw=0.6)
    for xb in (9.5, 19.5):
        ax.axvline(xb, color="white", lw=1.2)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
    cb.set_label("lg(время / лучшее время задачи)\n0 = лучшее, 1 = в 10 раз хуже, 3+ = в 1000 раз")
    ax.set_title("Относительное время упорядочений по задачам (серое - нет результата)")
    fig.tight_layout()
    p1 = outdir / "summary_heatmap.png"
    fig.savefig(p1, dpi=args.dpi)
    plt.close(fig)

    # 2. кривая "лучшее среди первых k / лучшее из всех"
    def q_curve(rows, mode):
        out = []
        for a, ok, b in rows:
            if mode == "queue":
                cur, c = float("inf"), []
                for i in range(K):
                    if ok[i] and a[i] < cur:
                        cur = a[i]
                    c.append(cur / b)
            else:
                vals = list(a[ok])
                c = [expected_min_random(vals, k) / b if k <= len(vals) else float("nan") for k in range(1, K + 1)]
            out.append(c)
        return np.array(out, dtype=float)
    rows = [(A[i], OK[i], best[i]) for i in range(len(tasks))]
    groups = sorted(set(Ns))
    if len(groups) > 6:  # объединяем в 4-5 интервалов
        qs = np.quantile(Ns, np.linspace(0, 1, 5))
        bins = [(int(qs[i]), int(qs[i + 1]) if i == 3 else int(qs[i + 1]) - 1) for i in range(4)]
        bins = [b for b in bins if b[0] <= b[1]]
    else:
        bins = [(n, n) for n in groups]
    fig, axes = plt.subplots(1, 2, figsize=(args.width, 6.5), sharey=True)
    cols = plt.get_cmap("viridis")(np.linspace(0.05, 0.9, max(len(bins), 1)))
    for ax, mode, ttl in ((axes[0], "queue", "в порядке очереди (10 исходных, tb, случайные)"),
                          (axes[1], "random", "в случайном порядке опробования (ожидание)")):
        C = q_curve(rows, mode)
        for (lo, hi), col in zip(bins, cols):
            idx = [i for i, n in enumerate(Ns) if lo <= n <= hi]
            if not idx:
                continue
            med = np.nanmedian(C[idx], axis=0)
            q1, q3 = np.nanpercentile(C[idx], 25, axis=0), np.nanpercentile(C[idx], 75, axis=0)
            ax.plot(range(1, K + 1), med, color=col, lw=2, label=f"N={lo}" if lo == hi else f"N={lo}..{hi}")
            ax.fill_between(range(1, K + 1), q1, q3, color=col, alpha=0.15)
        ax.set_yscale("log")
        ax.set_xlabel("Число опробованных упорядочений k")
        ax.set_title(ttl)
        ax.grid(alpha=0.3, which="both")
        for xb in (10, 20):
            ax.axvline(xb, color="#888", ls="--", lw=0.8)
    axes[0].set_ylabel("лучшее среди первых k / лучшее из всех (1 = уже нашли лучшее)")
    axes[1].legend(title="число вершин", loc="upper right", fontsize=9)
    fig.suptitle("Во сколько раз лучшее найденное время хуже окончательного лучшего (медиана и межквартильный размах по задачам)")
    fig.tight_layout()
    p2 = outdir / "summary_best_curve.png"
    fig.savefig(p2, dpi=args.dpi)
    plt.close(fig)

    # 3. доля побед и медианное замедление
    rel = A / best[:, None]
    win = np.nanmean(np.where(np.isnan(rel), np.nan, (rel <= 1 + args.win_tol).astype(float)), axis=0)
    slow = np.nanmedian(rel, axis=0)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(args.width, 9), sharex=True, gridspec_kw={"hspace": 0.08})
    xs = np.arange(K)
    for i, v in enumerate(order):
        a1.bar(i, win[i] * 100, color=COMBO_COLOR[v[0]], edgecolor=SORT_EDGE.get(v[1], "#555"), linewidth=1.4, zorder=3)
        a2.bar(i, slow[i], color=COMBO_COLOR[v[0]], edgecolor=SORT_EDGE.get(v[1], "#555"), linewidth=1.4, zorder=3)
    a1.set_ylabel(f"% задач, где в пределах {int(args.win_tol * 100)}% от лучшего")
    a2.set_ylabel("медиана: время / лучшее время задачи")
    a2.set_yscale("log")
    lo2, hi2 = a2.get_ylim()
    a2.set_ylim(min(lo2, 0.8), hi2)
    a2.axhline(1, color="k", lw=0.8)
    for a in (a1, a2):
        a.grid(axis="y", alpha=0.3, which="both")
        a.set_axisbelow(True)
    a2.set_xticks(xs)
    a2.set_xticklabels([label(v) for v in order], rotation=90, fontsize=7)
    a2.set_xlim(-0.8, K - 0.2)
    a1.legend(handles=[Patch(facecolor=COMBO_COLOR[c], edgecolor="k", label=COMBO_LABEL[c]) for c in COMBO_COLOR],
              loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0, fontsize=8.5)
    a1.set_title(f"Какие упорядочения чаще всего (почти) лучшие; задач: {len(tasks)}")
    p3 = outdir / "summary_winrate.png"
    fig.savefig(p3, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    for p in (p1, p2, p3):
        print("сохранено:", p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="experiments/claude_mix_2")
    ap.add_argument("--graph", default="", help="имена задач через запятую")
    ap.add_argument("--all", action="store_true", help="графики для всех задач, у которых есть логи")
    ap.add_argument("--summary", action="store_true", help="обобщающие графики по многим задачам")
    ap.add_argument("--order", choices=["queue", "by-sort"], default="queue",
                    help="порядок упорядочений по оси X (queue: исходные 10, tb, случайные)")
    ap.add_argument("--n-min", type=int, default=0)
    ap.add_argument("--n-max", type=int, default=10 ** 9)
    ap.add_argument("--min-done", type=int, default=60, help="для --summary: минимум решённых упорядочений в задаче")
    ap.add_argument("--win-tol", type=float, default=0.05)
    ap.add_argument("--width", type=float, default=19)
    ap.add_argument("--dpi", type=int, default=140)
    ap.add_argument("--outdir", default=None, help="по умолчанию <base>/plots/orderings")
    args = ap.parse_args()
    base = Path(args.base) if Path(args.base).is_absolute() else ROOT / args.base
    outdir = Path(args.outdir) if args.outdir else base / "plots" / "orderings"
    if args.summary:
        summary(base, args, outdir)
        return
    names = [x for x in args.graph.split(",") if x]
    if args.all or not names:
        found = set()
        for combo in COMBO_COLOR:
            for f in (base / "logs" / combo).glob("*_input.log"):
                m = re.match(r"^(.*?)_(?:default|reverse_tiers|tiers|up_right|down_left|rand\d+)_input\.log$", f.name)
                if m:
                    found.add(m.group(1))
        names = sorted(found, key=lambda x: (graph_n(x), x))
    made = 0
    for g in names:
        if not (args.n_min <= graph_n(g) <= args.n_max):
            continue
        out = plot_task(base, g, args, outdir)
        if out:
            made += 1
            print("сохранено:", out)
        else:
            print(f"[!] {g}: нет результатов")
    print(f"готово: {made} графиков")


if __name__ == "__main__":
    main()
