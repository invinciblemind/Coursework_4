#!/usr/bin/env python3
"""Графики по множеству h4_pm_grid: разброс времён 32 перестановок в двух конфигурациях для всех 9 пар (P,M).

Конфигурации: "без tr, tb" и "tr, tb". Для каждого базового графа (класс, N, буфер) - одна картинка 3x3: строки - три
значения P (по возрастанию сверху вниз), столбцы - три значения M (по возрастанию слева направо). В каждой клетке две
группы точек (по 32 перестановки, все точки - кружки); время нормировано на лучшее время этой задачи среди всех 64 точек
(во сколько раз хуже лучшего), ось Y общая для картинки, логарифмическая, начинается с 1. Чёрная черта - медиана группы,
серая линия - размах. В тексте клетки: разброс max/min по 64 точкам и лучшее время с указанием конфигурации.

--summary: сводные графики по всем базовым графам:
  summary_spread.png - тепловые карты 3x3 (по одной на конфигурацию): медиана по базовым графам разброса max/min внутри
                       конфигурации (32 точки) для каждой клетки (значения P и M - по рангу: малое/среднее/большое);
  summary_cells.png  - разброс max/min по базовым графам: точки по клеткам, чтобы видеть выбросы;
  summary_table.csv  - все числа.

Примеры:
  python3 plot_pm_grid.py                       # картинки для всех базовых графов + сводки
  python3 plot_pm_grid.py --graphs layered_15_1 # только один
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from plot_hypotheses import read_log  # noqa: E402
from run_scip_queue64 import variants_order  # noqa: E402

SORTS = []
for _c, _s in variants_order("tb-first", 1, "legacy", "all"):
    if _s not in SORTS:
        SORTS.append(_s)
ORIG = SORTS[:5]
OLD_RAND = [s for s in SORTS[5:] if int(s[4:]) in (2, 5, 7, 11, 12, 21, 42, 67, 99, 256, 993)]
NEW_RAND = [s for s in SORTS[5:] if s not in OLD_RAND]
OLD16 = ORIG + OLD_RAND
CFG = ["new_no_tr_tb", "new_tr_tb"]
CFG_LABEL = {"new_no_tr_tb": "без tr, tb", "new_tr_tb": "tr, tb"}
CFG_COLOR = {"new_no_tr_tb": "#3fae6a", "new_tr_tb": "#d45cb0"}


def kind_of(s):
    return "orig" if s in ORIG else ("old" if s in OLD_RAND else "new")


def load_set(setdir):
    rows = list(csv.DictReader(open(setdir / "tasks.csv")))
    combos = []
    for c in CFG:
        for sfx in ("", "_no_lb"):
            if (setdir / "logs" / (c + sfx)).is_dir():
                combos.append(c + sfx)
                break
    by = defaultdict(dict)
    for r in rows:
        by[(r["class"], int(r["N"]), r["buffer"])][(int(r["P_rank"]), int(r["M_rank"]))] = r
    return by, combos


def task_data(setdir, combos, task):
    return {(ci, s): read_log(setdir / "logs" / c / f"{task}_{s}_input.log") for ci, c in enumerate(combos) for s in SORTS}


def info(data):
    ok = {k: v[1] for k, v in data.items() if v[0] in ("ok", "inf") and v[1]}
    if not ok:
        return None
    best = min(ok.values())
    res = dict(best=best, mx=max(ok.values()), n=len(ok), n_unf=len(data) - len(ok), ok=ok)
    res["best_cfg"] = min(ok, key=ok.get)[0]
    for ci in (0, 1):
        vs = [v for (c, s), v in ok.items() if c == ci]
        res[f"spread{ci}"] = max(vs) / min(vs) if vs else np.nan
        res[f"med{ci}"] = float(np.median(vs)) / best if vs else np.nan
    return res


def plot_base(key, cells, setdir, combos, args, out):
    fig, axes = plt.subplots(3, 3, figsize=(19, 15), sharey=True)
    data_cell, ymax = {}, 2.0
    for (pr, mr), r in cells.items():
        d = task_data(setdir, combos, r["graph"])
        data_cell[(pr, mr)] = (r, d, info(d))
        i = data_cell[(pr, mr)][2]
        if i:
            ymax = max(ymax, i["mx"] / i["best"])
            for k, v in d.items():
                if v[0] not in ("ok", "inf") and v[1]:
                    ymax = max(ymax, v[1] / i["best"])
    rng = np.random.default_rng(1)
    for pr in (1, 2, 3):
        for mr in (1, 2, 3):
            ax = axes[pr - 1][mr - 1]
            if (pr, mr) not in data_cell:
                ax.axis("off"); continue
            r, d, i = data_cell[(pr, mr)]
            ax.set_title(f"P={r['P']}, M={r['M']}", fontsize=10)
            if not i:
                ax.text(0.5, 0.5, "нет завершённых запусков", ha="center", transform=ax.transAxes)
                continue
            med_handles = []
            for ci in (0, 1):
                for s in SORTS:
                    v = d[(ci, s)]
                    x = ci + rng.uniform(-0.28, 0.28)
                    if v[0] in ("ok", "inf") and v[1]:
                        ax.scatter(x, v[1] / i["best"], s=34, marker="o", color=CFG_COLOR[CFG[ci]],
                                   edgecolor="k", linewidth=0.4, zorder=3)
                    elif v[1]:
                        ax.scatter(x, v[1] / i["best"], s=50, marker="^", facecolors="none", edgecolors="#c0392b", zorder=4)
                vals = [v / i["best"] for (c, s), v in i["ok"].items() if c == ci]
                if vals:
                    ax.hlines(np.median(vals), ci - 0.38, ci + 0.38, color="k", lw=2, zorder=4)
                    ax.vlines(ci, min(vals), max(vals), color="#999", lw=1, zorder=2)
                    med = float(np.median([v for (c, s), v in i["ok"].items() if c == ci]))
                    med_handles.append(Line2D([], [], ls="none", marker="o", ms=7, color=CFG_COLOR[CFG[ci]], mec="k", mew=0.4,
                                              label=f"{CFG_LABEL[CFG[ci]]}: медиана {med:.1f} с, медиана/лучший ×{med / i['best']:.2f}"))
            ax.set_yscale("log")
            ax.set_ylim(0.9, 0.9 * (ymax * 1.5 / 0.9) ** 1.25)   # запас сверху под текст и легенду
            ax.axhline(1, color="k", lw=0.6)
            ax.set_xticks([0, 1]); ax.set_xticklabels([CFG_LABEL[c] for c in CFG], fontsize=9)
            ax.set_xlim(-0.6, 1.6)
            ax.grid(axis="y", alpha=0.3, which="both")
            cfg_name = CFG_LABEL[CFG[i["best_cfg"]]]
            txt = f"разброс max/min: ×{i['mx'] / i['best']:.1f}\nлучшее {i['best']:.1f} с ({cfg_name})"
            if i["n_unf"]:
                txt += f"\nне завершено: {i['n_unf']}"
            ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=8,
                    bbox=dict(boxstyle="round", fc="white", ec="#bbb", alpha=0.92))
            ax.legend(handles=med_handles, loc="upper right", fontsize=8, framealpha=0.92, handletextpad=0.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("время / лучшее время задачи")
    handles = [Line2D([], [], color="k", lw=2, label="медиана группы"),
               Line2D([], [], ls="none", marker="^", mfc="none", mec="#c0392b", label="не завершён")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10)
    cls, n, buf = key
    fig.suptitle(f"{cls} N={n} буфер {buf}: разброс времён 32 перестановок в двух конфигурациях для 9 пар (P, M)", fontsize=11)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"pmgrid_{cls}_{n}_{buf}.png"
    fig.savefig(p, dpi=args.dpi)
    plt.close(fig)
    return p


def summaries(by, setdir, combos, args, out):
    from matplotlib.colors import LogNorm
    spread = {ci: defaultdict(list) for ci in (0, 1)}
    rows = []
    for key, cells in sorted(by.items()):
        for (pr, mr), r in cells.items():
            i = info(task_data(setdir, combos, r["graph"]))
            if not i:
                continue
            for ci in (0, 1):
                spread[ci][(pr, mr)].append(i[f"spread{ci}"])
                rows.append((key, r["graph"], pr, mr, ci, i[f"spread{ci}"]))
    names_p = ["малое", "среднее", "большое"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    vmax = max(np.nanmedian(v) for st in spread.values() for v in st.values())
    for ci, ax in zip((0, 1), axes):
        Z = np.full((3, 3), np.nan)
        for (pr, mr), vs in spread[ci].items():
            Z[pr - 1, mr - 1] = np.nanmedian(vs)
        im = ax.imshow(Z, cmap="YlOrRd", norm=LogNorm(vmin=1.0, vmax=max(vmax, 1.5)))
        for pr in range(3):
            for mr in range(3):
                ax.text(mr, pr, f"×{Z[pr, mr]:.1f}", ha="center", va="center", fontsize=13)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"M {n}" for n in names_p])
        ax.set_yticks(range(3)); ax.set_yticklabels([f"P {n}" for n in names_p])
        ax.set_title(CFG_LABEL[CFG[ci]])
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"Медиана разброса max/min внутри конфигурации (32 перестановки); по {len(next(iter(spread[0].values())))} базовым графам",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "summary_spread.png", dpi=args.dpi)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ci, ax in zip((0, 1), axes):
        for j, (pr, mr) in enumerate([(p, m) for p in (1, 2, 3) for m in (1, 2, 3)]):
            vs = spread[ci].get((pr, mr), [])
            ax.scatter(np.full(len(vs), j) + np.random.default_rng(2).uniform(-0.2, 0.2, len(vs)), vs, s=36,
                       color=CFG_COLOR[CFG[ci]], edgecolor="k", linewidth=0.4, zorder=3)
            if vs:
                ax.hlines(np.median(vs), j - 0.3, j + 0.3, color="k", lw=2, zorder=4)
        ax.set_yscale("log")
        ax.set_xticks(range(9))
        ax.set_xticklabels([f"P {names_p[p - 1]}\nM {names_p[m - 1]}" for p in (1, 2, 3) for m in (1, 2, 3)], rotation=60, fontsize=8)
        ax.set_title(CFG_LABEL[CFG[ci]])
        ax.grid(axis="y", alpha=0.3, which="both")
    axes[0].set_ylabel("разброс max/min по 32 перестановкам (по одной точке на базовый граф)")
    fig.suptitle("Разброс времён внутри конфигурации по клеткам (P, M); чёрная черта - медиана", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "summary_cells.png", dpi=args.dpi)
    plt.close(fig)
    with open(out / "summary_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["base_graph", "task", "P_rank", "M_rank", "config", "spread_max_min"])
        for key, g, pr, mr, ci, sp in rows:
            w.writerow(["_".join(map(str, key)), g, pr, mr, CFG_LABEL[CFG[ci]], f"{sp:.3f}"])
    for ci in (0, 1):
        print(CFG_LABEL[CFG[ci]], "медианный разброс по клеткам (P ранг, M ранг):",
              {f"P{p}M{m}": round(float(np.nanmedian(spread[ci][(p, m)])), 1) for p in (1, 2, 3) for m in (1, 2, 3)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set-dir", default="experiments/hypotheses/h4_pm_grid")
    ap.add_argument("--graphs", default="", help="базовые графы класс_N_буфер через запятую (по умолчанию все)")
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--only-summary", action="store_true")
    ap.add_argument("--dpi", type=int, default=100)
    a = ap.parse_args()
    setdir = Path(a.set_dir) if Path(a.set_dir).is_absolute() else ROOT / a.set_dir
    by, combos = load_set(setdir)
    out = setdir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    if not a.only_summary:
        want = {x for x in a.graphs.split(",") if x}
        for key, cells in sorted(by.items()):
            if want and f"{key[0]}_{key[1]}_{key[2]}" not in want:
                continue
            print("сохранено:", plot_base(key, cells, setdir, combos, a, out))
    if not a.no_summary:
        summaries(by, setdir, combos, a, out)
        print("сводки:", out)


if __name__ == "__main__":
    main()
