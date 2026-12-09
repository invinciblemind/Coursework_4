#!/usr/bin/env python3
"""Диаграммы зависимости времени решения ЦЛП (SCIP) от числа вершин графа.

Данные: logs/{new_tr,new_no_tr}/<граф>_<упорядочение>_input.log (строки
"Solving Time (sec)" и "SCIP Status"; log перезаписывается при повторном прогоне,
в отличие от outs, куда SCIP дописывает). Имя графа: <класс>_<N>_<буфер>_<P>_<M>,
где буфер = "1" или "N_uniform"; P и M - значения сетки параметров (по 3 на
каждую комбинацию класс/N/буфер; ранги 0,1,2 = малое/среднее/большое).
Классы triadag4..triadag10 объединяются в один класс "triadag".

Для каждого класса строится по одной фигуре на вид диаграммы, внутри - по одной
панели на тип буфера:
  agg   - X: число вершин, на каждое N 10 столбцов (транзитивность x
          упорядочение); высота = среднее геометрическое по графам (P,M),
          усы = min..max. Заливка = транзитивность, контур = упорядочение
          (как в работе Сенюшкиной).
  best  - как рис. 16/17 диплома: по группе из 2 столбцов (без/с транзитивностью)
          на каждый граф, высота = лучшее время среди упорядочений, цвет контура
          = победившее упорядочение. Подпись под группой: ранги P и M; ниже N.
  lines - линии среднего геом. времени от N для каждой из 10 конфигураций.

Пример:  python3 plot_results.py --max-n 20
"""
import argparse
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
TYPES = ["new_no_tr", "new_tr"]  # порядок столбцов: без транзитивности, с ней
TYPE_LABEL = {"new_no_tr": "без транзитивности", "new_tr": "с транзитивностью"}
TYPE_COLOR = {"new_no_tr": "#a8c4ff", "new_tr": "#ffd08a"}  # светлые заливки: чёрные усы и цветные контуры читаются
VARIANTS = ["default", "reverse_tiers", "tiers", "down_left", "up_right"]
VAR_COLOR = {"default": "red", "reverse_tiers": "cyan", "tiers": "gold",
             "down_left": "lime", "up_right": "magenta"}
BAR_FILL = 0.62  # доля шага, занятая столбцом (остальное - зазор)
N_GAP = 1.5  # доп. пробел между группами с разным N (в best)
MIN_TIME = 0.01  # SCIP округляет до 0.01 с; нужно для логарифмической шкалы

GRAPH_RE = re.compile(r"^([a-z]+)\d*_(\d+)_(1|N_uniform)_(\d+)_(\d+)$")
TIME_RE = re.compile(r"Solving Time \(sec\)\s*:\s*([0-9.eE+-]+)")
STATUS_RE = re.compile(r"SCIP Status\s*:\s*(.*)")


def parse_graph(stem):
    m = GRAPH_RE.match(stem)
    if not m:
        return None
    cls, n, buf, p, mm = m.groups()
    return cls, int(n), buf, int(p), int(mm)


def read_result(path):
    """Время решения или None, если эксперимент не завершён оптимально."""
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    st, tm = STATUS_RE.findall(text), TIME_RE.findall(text)
    if not st or not tm or "optimal solution found" not in st[-1]:
        return None
    return max(float(tm[-1]), MIN_TIME)


def load(max_n, min_n, allow_incomplete, base):
    """-> {graph_key: {(type, variant): time}} только для завершённых экспериментов."""
    res = defaultdict(dict)
    for typ in TYPES:
        for f in (base / "logs" / typ).glob("*_input.log"):
            stem = f.name[: -len("_input.log")]
            variant = next((v for v in sorted(VARIANTS, key=len, reverse=True)
                            if stem.endswith("_" + v)), None)
            if variant is None:
                continue
            key = parse_graph(stem[: -len(variant) - 1])
            if key is None or not (min_n <= key[1] <= max_n):
                continue
            t = read_result(f)
            if t is not None:
                res[key][(typ, variant)] = t
    full = len(TYPES) * len(VARIANTS)
    kept = {k: v for k, v in res.items() if allow_incomplete or len(v) == full}
    print(f"Графов с хотя бы одним результатом: {len(res)}, "
          f"используется: {len(kept)}"
          + ("" if allow_incomplete else " (только с полным набором из 10 экспериментов)"))
    return kept


def add_ranks(res):
    """Графы -> записи с рангами P и M внутри (класс, N, буфер)."""
    groups = defaultdict(set)
    for cls, n, buf, p, m in res:
        groups[(cls, n, buf)].add((p, m))
    out = {}
    for (cls, n, buf), pms in groups.items():
        ps = sorted({p for p, _ in pms})
        ms = sorted({m for _, m in pms})
        for p, m in pms:
            out[(cls, n, buf, p, m)] = (ps.index(p), ms.index(m))
    return out


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def finish(ax, ylabel=True):
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, 0.8), hi)  # ось времени всегда начинается с 1 с или чуть ниже, а не с большого значения
    if ylabel:
        ax.set_ylabel("Время в секундах (логарифмическая шкала)")
    ax.grid(axis="y", which="major", alpha=0.3)
    ax.set_axisbelow(True)


def put_legend(ax, handles):
    """Легенда в отдельном месте справа от панели - никогда не заходит на диаграмму."""
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0,
              fontsize=9, frameon=True)


def legend_handles(types=True, variants=True):
    h = []
    if types:
        h += [Patch(facecolor=TYPE_COLOR[t], edgecolor="k", label=TYPE_LABEL[t]) for t in TYPES]
    if variants:
        h += [Patch(facecolor="white", edgecolor=VAR_COLOR[v], linewidth=2, label=v) for v in VARIANTS]
    return h


def buffers_of(res, cls):
    return [b for b in ("1", "N_uniform") if any(k[0] == cls and k[2] == b for k in res)]


def plot_agg(res, cls, outdir, suffix):
    bufs = buffers_of(res, cls)
    n_max = max(len({k[1] for k in res if k[0] == cls and k[2] == b}) for b in bufs)
    fig, axes = plt.subplots(len(bufs), 1, figsize=(max(16, 1.9 * n_max), 4.5 * len(bufs)), squeeze=False)
    cfgs = [(t, v) for v in VARIANTS for t in TYPES]  # соседние: одно упорядочение
    for ax, buf in zip(axes[:, 0], bufs):
        ns = sorted({k[1] for k in res if k[0] == cls and k[2] == buf})
        w = 0.84 / len(cfgs)  # шаг столбцов; сам столбец уже шага - остаётся зазор
        for xi, n in enumerate(ns):
            graphs = [v for k, v in res.items() if k[:3] == (cls, n, buf)]
            for ci, cfg in enumerate(cfgs):
                ts = [g[cfg] for g in graphs if cfg in g]
                if not ts:
                    continue
                gm = gmean(ts)
                x = xi - 0.42 + w * (ci + 0.5)
                ax.bar(x, gm, w * BAR_FILL, color=TYPE_COLOR[cfg[0]], edgecolor=VAR_COLOR[cfg[1]],
                       linewidth=1.5, yerr=[[max(gm - min(ts), 0)], [max(max(ts) - gm, 0)]],
                       error_kw=dict(elinewidth=1.0, capsize=2, capthick=1.0, ecolor="black"))
        ax.set_xticks(range(len(ns)))
        ax.set_xticklabels([f"{n}\n({sum(1 for k in res if k[:3] == (cls, n, buf))} гр.)" for n in ns])
        ax.set_xlabel("Число вершин (в скобках - число графов P x M)")
        ax.set_title(f"{cls}, буфер: {buf}")
        finish(ax)
        put_legend(ax, legend_handles())
    fig.suptitle(f"Класс {cls}: среднее геом. время решения (усы - min..max по графам)")
    fig.tight_layout()
    save(fig, outdir / f"{cls}_agg{suffix}.png")


def plot_best(res, ranks, cls, outdir, suffix):
    bufs = buffers_of(res, cls)
    keys_by_buf = {b: sorted((k for k in res if k[0] == cls and k[2] == b),
                             key=lambda k: (k[1], ranks[k])) for b in bufs}
    width = max(18, 0.4 * max(len(v) for v in keys_by_buf.values()) + 3)
    fig, axes = plt.subplots(len(bufs), 1, figsize=(width, 4.8 * len(bufs)), squeeze=False)
    for ax, buf in zip(axes[:, 0], bufs):
        keys = keys_by_buf[buf]
        ticks, tlabels, n_pos = [], [], defaultdict(list)
        offset, prev_n = 0.0, None
        for gi, k in enumerate(keys):
            if prev_n is not None and k[1] != prev_n:
                offset += N_GAP  # большой пробел между группами по числу вершин
            prev_n = k[1]
            x0 = gi + offset
            for ti, typ in enumerate(TYPES):
                cand = {v: res[k][(typ, v)] for v in VARIANTS if (typ, v) in res[k]}
                if not cand:
                    continue
                win = min(cand, key=cand.get)
                ax.bar(x0 + (ti - 0.5) * 0.46, cand[win], 0.38,
                       color=TYPE_COLOR[typ], edgecolor=VAR_COLOR[win], linewidth=1.5)
            ticks.append(x0)
            tlabels.append(f"{ranks[k][0]}{ranks[k][1]}")
            n_pos[k[1]].append(x0)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tlabels, fontsize=6)
        for n, pos in n_pos.items():  # число вершин под группой графов
            ax.annotate(str(n), (sum(pos) / len(pos), 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -26), textcoords="offset points", ha="center", fontsize=9)
        ax.set_xlim(-0.7, ticks[-1] + 0.7)
        ax.set_xlabel("Число вершин; ниже - подпись графа: ранг P, ранг M (0 - малое, 2 - большое)", labelpad=22)
        ax.set_title(f"{cls}, буфер: {buf}")
        finish(ax)
        put_legend(ax, legend_handles())
    fig.suptitle(f"Класс {cls}: время лучшего упорядочения (цвет контура - победившее)")
    fig.tight_layout()
    save(fig, outdir / f"{cls}_best{suffix}.png")


def plot_lines(res, cls, outdir, suffix):
    bufs = buffers_of(res, cls)
    fig, axes = plt.subplots(1, len(bufs), figsize=(8 * len(bufs), 5.5), squeeze=False, sharey=True)
    for ax, buf in zip(axes[0], bufs):
        ns = sorted({k[1] for k in res if k[0] == cls and k[2] == buf})
        for v in VARIANTS:
            for typ in TYPES:
                pts = []
                for n in ns:
                    ts = [g[(typ, v)] for k, g in res.items() if k[:3] == (cls, n, buf) and (typ, v) in g]
                    if ts:
                        pts.append((n, gmean(ts)))
                if pts:
                    ax.plot(*zip(*pts), marker="o", ms=4, color=VAR_COLOR[v],
                            ls="-" if typ == "new_tr" else "--")
        ax.set_xlabel("Число вершин")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_title(f"{cls}, буфер: {buf}")
        finish(ax, ylabel=(ax is axes[0][0]))
    h = [plt.Line2D([], [], color=VAR_COLOR[v], label=v) for v in VARIANTS]
    h += [plt.Line2D([], [], color="k", ls="-", label=TYPE_LABEL["new_tr"]),
          plt.Line2D([], [], color="k", ls="--", label=TYPE_LABEL["new_no_tr"])]
    put_legend(axes[0][-1], h)
    fig.suptitle(f"Класс {cls}: среднее геом. время решения по числу вершин")
    fig.tight_layout()
    save(fig, outdir / f"{cls}_lines{suffix}.png")


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("сохранено:", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-n", type=int, default=10**9, help="максимальное число вершин (например 20)")
    ap.add_argument("--min-n", type=int, default=0, help="минимальное число вершин")
    ap.add_argument("--kinds", default="agg,best,lines", help="виды диаграмм через запятую")
    ap.add_argument("--classes", default="", help="классы через запятую (по умолчанию все)")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="учитывать и графы, у которых завершены не все 10 экспериментов")
    ap.add_argument("--base", default=".", help="рабочая папка набора (<base>/logs/...); по умолчанию корень SCIP")
    ap.add_argument("--outdir", default=None, help="куда сохранять графики (по умолчанию <base>/plots)")
    args = ap.parse_args()

    base = Path(args.base)
    if not base.is_absolute():
        base = ROOT / base
    res = load(args.max_n, args.min_n, args.allow_incomplete, base)
    if not res:
        raise SystemExit("нет завершённых экспериментов")
    ranks = add_ranks(res)
    classes = sorted({k[0] for k in res})
    if args.classes:
        classes = [c for c in args.classes.split(",") if c in classes]
    outdir = Path(args.outdir) if args.outdir else base / "plots"
    if not outdir.is_absolute():
        outdir = ROOT / outdir
    suffix = f"_n{args.min_n}-{args.max_n}" if args.max_n < 10**9 or args.min_n else ""
    kinds = set(args.kinds.split(","))
    for cls in classes:
        if "agg" in kinds:
            plot_agg(res, cls, outdir, suffix)
        if "best" in kinds:
            plot_best(res, ranks, cls, outdir, suffix)
        if "lines" in kinds:
            plot_lines(res, cls, outdir, suffix)


if __name__ == "__main__":
    main()
