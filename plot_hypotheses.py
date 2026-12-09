#!/usr/bin/env python3
"""Графики для проверки гипотез по множествам задач из select_hypothesis_sets.py.

Гипотеза 1 (--hyp tb, множество h1_tb): "ограничения tb разумно использовать почти всегда".
  Для задачи берутся 32 ПАРЫ экспериментов, различающихся только tb: (tr/без tr) x (16 перестановок);
  в паре время без tb и время с tb. График для задачи:
    слева   - диаграмма рассеяния (x: время без tb, y: с tb, обе оси log), диагональ y=x; точки ниже диагонали -
              tb быстрее; цвет - с tr/без tr, форма - структурные/случайные перестановки; пунктиры - ускорение в 2 и 10 раз;
    середина - отношение t(с tb) / t(без tb) по каждой из 16 перестановок (ниже линии 1 - tb быстрее);
    справа  - сводка: доля пар, где tb быстрее, где быстрее в 2+ раза, медианное и среднее геометрическое отношения.
  Гипотеза верна, если в большинстве пар tb быстрее (и по задачам в целом: режим --summary).

Гипотеза 2 (--hyp tr, множество h2_tr): "особого смысла добавлять tr нет": те же 32 пары, различающиеся только tr
  ((tb/без tb) x 16 перестановок). Дополнительно показана полоса "примерно одинаково" (±--tol, по умолчанию 10%);
  гипотеза верна, если в большинстве пар отношение попадает в полосу.

Гипотеза 3 (--hyp pm, множество h3_small_p_large_m): "при малом P и большом M всё равно, какое упорядочение/набор ограничений".
  Для базового графа (класс, N, буфер) три задачи: P1·M3 (целевая: малое P, большое M), P2·M2 и P3·M1 (контроль).
  Для каждой задачи показаны времена всех 64 запусков по 4 конфигурациям tr/tb, нормированные на лучшее время задачи
  (общая ось: во сколько раз хуже лучшего), так что разброс виден напрямую и сопоставим между задачами.
  Незавершённые запуски (убиты/недописаны/по лимиту) показаны полыми треугольниками вверху на уровне нижней оценки
  (время, дошедшее до обрыва). Гипотеза верна, если в целевой клетке разброс мал и заметно меньше, чем в контрольных.

Режим --summary: сводные графики по всему множеству (h1/h2: по одному значению на задачу; h3: разброс max/min по клеткам).

Примеры:
  python3 plot_hypotheses.py --hyp tb --tasks layered_15_N_uniform_5_501,random_14_N_uniform_3_527
  python3 plot_hypotheses.py --hyp tr --tasks layered_15_1_3_275
  python3 plot_hypotheses.py --hyp pm --graphs layered_13_1,layered_16_1
  python3 plot_hypotheses.py --hyp tb --summary
Результат: <множество>/plots/<hyp>_*.png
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
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
SORTS = ["default", "tiers", "reverse_tiers", "up_right", "down_left"] + \
    [f"rand{s}" for s in (2, 5, 7, 11, 12, 21, 42, 67, 99, 256, 993)]
BASE_COMBOS = ["new_no_tr_no_tb", "new_tr_no_tb", "new_no_tr_tb", "new_tr_tb"]
CFG_LABEL = {"new_no_tr_no_tb": "без tr, без tb", "new_tr_no_tb": "tr, без tb",
             "new_no_tr_tb": "без tr, tb", "new_tr_tb": "tr, tb"}
CFG_COLOR = {"new_no_tr_no_tb": "#5b8def", "new_tr_no_tb": "#f5a623", "new_no_tr_tb": "#3fae6a", "new_tr_tb": "#d45cb0"}
MIN_T = 0.01
DEFAULT_SETS = {"tb": "h1_tb", "tr": "h2_tr", "pm": "h3_small_p_large_m"}
TIME_COL = re.compile(r"^\s*\*?\s*([\d.]+)([smhd])\s*\|", re.M)


def to_sec(v, u):
    return float(v) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[u]


def read_log(path):
    """-> (kind, time): kind = ok|inf (решено), cens (по лимиту), killed (нет статуса: время - нижняя оценка)."""
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return ("none", None)
    st = re.findall(r"SCIP Status\s*:\s*(.*)", text)
    tm = re.findall(r"Solving Time \(sec\)\s*:\s*([\d.]+)", text)
    if st and tm:
        s = st[-1]
        if "optimal solution found" in s:
            return ("ok", max(float(tm[-1]), MIN_T))
        if "infeasible" in s and "problem is solved" in s:
            return ("inf", max(float(tm[-1]), MIN_T))
        return ("cens", max(float(tm[-1]), MIN_T))
    last = TIME_COL.findall(text)
    return ("killed", to_sec(*last[-1]) if last else None)


def find_combos(setdir):
    for sfx in ("", "_no_lb"):
        cs = [c + sfx for c in BASE_COMBOS]
        if all((setdir / "logs" / c).is_dir() for c in cs):
            return cs
    raise SystemExit(f"в {setdir}/logs нет четырёх базовых комбинаций")


def load_task(setdir, combos, task):
    return {(ci, s): read_log(setdir / "logs" / c / f"{task}_{s}_input.log") for ci, c in enumerate(combos) for s in SORTS}


def cfg_index(tr, tb):
    return (1 if tr else 0) + (2 if tb else 0)   # BASE_COMBOS: nn=0, tn=1, nb=2, tb=3


def axis_lo(vals):
    return min(0.8, min(vals) / 1.5)


# ------------------------------------------------------------------ гипотезы 1 и 2
def pairs_for(data, hyp):
    """список пар (перестановка, значение другого фактора, t_без, t_с, статусы); фактор = tb (hyp tb) или tr (hyp tr)"""
    out = []
    for other in (0, 1):
        for s in SORTS:
            if hyp == "tb":
                a, b = data[(cfg_index(other, 0), s)], data[(cfg_index(other, 1), s)]
            else:
                a, b = data[(cfg_index(0, other), s)], data[(cfg_index(1, other), s)]
            out.append((s, other, a, b))
    return out


def pair_stats(pairs):
    r = [b[1] / a[1] for s, o, a, b in pairs if a[0] in ("ok", "inf") and b[0] in ("ok", "inf")]
    return np.array(r)


def plot_pairs(task, data, hyp, args, out):
    fac = "tb" if hyp == "tb" else "tr"
    oth = "tr" if hyp == "tb" else "tb"
    pairs = pairs_for(data, hyp)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.4), gridspec_kw={"width_ratios": [1.15, 1.4, 0.85]})
    ax, bx, tx = axes
    solved, cens = [], []
    for s, o, a, b in pairs:
        (solved if a[0] in ("ok", "inf") and b[0] in ("ok", "inf") else cens).append((s, o, a, b))
    allt = [v[1] for s, o, a, b in pairs for v in (a, b) if v[1]]
    lo, hi = axis_lo(allt), max(allt) * 2.5
    ax.plot([lo, hi], [lo, hi], color="k", lw=1)
    for k_, ls in ((2, "--"), (10, ":")):
        ax.plot([lo, hi], [lo / k_, hi / k_], color="#777", ls=ls, lw=0.9)
        ax.plot([lo, hi], [lo * k_, hi * k_], color="#bbb", ls=ls, lw=0.9)
    if hyp == "tr":
        xs = np.array([lo, hi])
        ax.fill_between(xs, xs / (1 + args.tol), xs * (1 + args.tol), color="#3fae6a", alpha=0.18, zorder=1)
    for s, o, a, b in solved:
        ax.scatter(a[1], b[1], s=46, marker="o" if s.startswith("rand") else "s", c="#f5a623" if o else "#5b8def",
                   edgecolor="k", linewidth=0.5, zorder=3, alpha=0.9)
    for s, o, a, b in cens:  # хотя бы один запуск не завершён: полые треугольники на нижних оценках
        if a[1] and b[1]:
            ax.scatter(a[1], b[1], s=50, marker="^", facecolors="none", edgecolors="#c0392b", linewidth=1.3, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(f"время без {fac}, с"); ax.set_ylabel(f"время с {fac}, с")
    ax.set_title(f"пары, различающиеся только {fac} (ниже диагонали - {fac} быстрее)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    handles = [Line2D([], [], ls="none", marker="o", mfc="#5b8def", mec="k", label=f"без {oth}"),
               Line2D([], [], ls="none", marker="o", mfc="#f5a623", mec="k", label=f"с {oth}"),
               Line2D([], [], ls="none", marker="s", mfc="w", mec="k", label="структурные порядки"),
               Line2D([], [], ls="none", marker="o", mfc="w", mec="k", label="случайные"),
               Line2D([], [], color="#777", ls="--", label="в 2 раза"), Line2D([], [], color="#777", ls=":", label="в 10 раз")]
    if hyp == "tr":
        handles.append(Patch(facecolor="#3fae6a", alpha=0.3, label=f"±{int(args.tol * 100)}% (практически одинаково)"))
    if cens:
        handles.append(Line2D([], [], ls="none", marker="^", mfc="none", mec="#c0392b", label="не завершён"))
    ax.legend(handles=handles, loc="upper left", fontsize=8)
    # отношения по перестановкам
    ratio_all = []
    for i, s in enumerate(SORTS):
        for s_, o, a, b in solved:
            if s_ == s:
                r = b[1] / a[1]
                ratio_all.append(r)
                bx.scatter(i + (0.12 if o else -0.12), r, s=48, c="#f5a623" if o else "#5b8def", edgecolor="k", linewidth=0.5, zorder=3)
    bx.axhline(1, color="k", lw=1)
    if hyp == "tr":
        bx.axhspan(1 / (1 + args.tol), 1 + args.tol, color="#3fae6a", alpha=0.18)
    bx.set_yscale("log")
    bx.set_xticks(range(16)); bx.set_xticklabels(SORTS, rotation=90, fontsize=8)
    bx.set_ylabel(f"время с {fac} / время без {fac}  (ниже 1 - {fac} быстрее)")
    bx.set_title("то же по каждой перестановке (две точки: без/с " + oth + ")", fontsize=10)
    bx.grid(axis="y", alpha=0.3, which="both")
    # сводка
    r = np.array(ratio_all)
    tx.axis("off")
    if len(r):
        lines = [f"Задача: {task}", f"пар (tr/tb × 16 перестановок): {len(pairs)}",
                 f"учтено (оба решены): {len(r)}; незавершённых пар: {len(cens)}", "",
                 f"{fac} быстрее: {np.sum(r < 1)} из {len(r)} ({100 * np.mean(r < 1):.0f}%)",
                 f"{fac} быстрее в 2+ раза: {np.sum(r <= 0.5)} ({100 * np.mean(r <= 0.5):.0f}%)",
                 f"{fac} медленнее более чем в 1.1: {np.sum(r > 1.1)} ({100 * np.mean(r > 1.1):.0f}%)",
                 f"в пределах ±{int(args.tol * 100)}%: {np.sum(np.abs(r - 1) <= args.tol)} ({100 * np.mean(np.abs(r - 1) <= args.tol):.0f}%)", "",
                 f"медиана отношения: ×{np.median(r):.2f}", f"среднее геометрическое: ×{np.exp(np.mean(np.log(r))):.2f}",
                 f"лучшее время без {fac}: {min(a[1] for s, o, a, b in solved):.1f} с",
                 f"лучшее время с {fac}: {min(b[1] for s, o, a, b in solved):.1f} с"]
        if hyp == "tb":
            verdict = "по этой задаче гипотеза подтверждается" if np.mean(r < 1) > 0.5 else "по этой задаче гипотеза НЕ подтверждается"
        else:
            verdict = ("по этой задаче гипотеза подтверждается (tr почти ничего не меняет)" if np.mean(np.abs(r - 1) <= args.tol) > 0.5
                       else "по этой задаче гипотеза НЕ подтверждается (tr заметно меняет время)")
        lines += ["", verdict]
    else:
        lines = ["нет пар с обоими решёнными запусками"]
    tx.text(0.0, 1.0, "\n".join(lines), va="top", fontsize=10, family="monospace")
    m = re.match(r"^(.*)_(\d+)_(\d+)$", task)
    fig.suptitle(f"{task}" + (f" (P={m.group(2)}, M={m.group(3)})" if m else "") + f": влияние {fac}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{hyp}_{task}.png"
    fig.savefig(p, dpi=args.dpi)
    plt.close(fig)
    return p, r


# ------------------------------------------------------------------ гипотеза 3
def spread_info(data):
    vals = {k: v for k, v in data.items() if v[0] in ("ok", "inf") and v[1]}
    if not vals:
        return None
    t = np.array([v[1] for v in vals.values()])
    return dict(best=t.min(), mx=t.max(), med=float(np.median(t)), n=len(t), n_unf=64 - len(t))


def plot_pm(base_key, tasks, setdir, combos, args, out):
    """tasks: список (ячейка, задача) - целевая и контрольные"""
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks) + 1.5, 6.8), sharey=True)
    axes = np.atleast_1d(axes)
    cell_name = {(0, 2): "P1·M3: малое P, большое M (цель)", (1, 1): "P2·M2 (контроль)", (2, 0): "P3·M1: большое P, малое M (контроль)"}
    info_all = {}
    ymax = 1.0
    datas = []
    for cell, task in tasks:
        data = load_task(setdir, combos, task)
        datas.append(data)
        si = spread_info(data)
        if si:
            ymax = max(ymax, si["mx"] / si["best"])
        unf = [(k, v) for k, v in data.items() if v[0] not in ("ok", "inf")]
        lbs0 = [v[1] for k, v in unf if v[1]]
        for k, v in unf:
            if v[1] and si:
                ymax = max(ymax, v[1] / si["best"])
        if not si and lbs0:
            ymax = max(ymax, max(lbs0) / min(lbs0))
    for ax, (cell, task), data in zip(axes, tasks, datas):
        si = spread_info(data)
        rng = np.random.default_rng(1)
        m = re.match(r"^(.*)_(\d+)_(\d+)$", task)
        if not si:
            lbs = [v[1] for v in data.values() if v[1]]
            ref = min(lbs) if lbs else 1.0
            for (ci, s), v in data.items():
                if v[1]:
                    ax.scatter(ci + rng.uniform(-0.25, 0.25), v[1] / ref, s=60, marker="^", facecolors="none",
                               edgecolors="#c0392b", linewidth=1.3, zorder=4)
            ax.set_xticks(range(4))
            ax.set_xticklabels([CFG_LABEL[c] for c in combos], rotation=20, fontsize=9)
            ax.set_yscale("log"); ax.set_ylim(0.9, ymax * 1.6); ax.axhline(1, color="k", lw=0.6)
            ax.grid(axis="y", alpha=0.3, which="both")
            lo_h, hi_h = (min(lbs) / 3600, max(lbs) / 3600) if lbs else (0, 0)
            ax.set_title(f"{cell_name[cell]}\n{task}" + (f" (P={m.group(2)}, M={m.group(3)})" if m else ""), fontsize=9)
            ax.text(0.03, 0.97, f"НИ ОДИН из 64 запусков не завершён\n(нижние оценки времени {lo_h:.1f}-{hi_h:.1f} ч,\n"
                    f"нормировано на наименьшую из них)", transform=ax.transAxes, va="top", fontsize=8.5,
                    bbox=dict(boxstyle="round", fc="#fdecea", ec="#c0392b", alpha=0.95))
            continue
        for ci in range(4):
            xs, ys, xu, yu = [], [], [], []
            for s in SORTS:
                v = data[(ci, s)]
                if v[0] in ("ok", "inf"):
                    xs.append(ci + rng.uniform(-0.25, 0.25)); ys.append(v[1] / si["best"])
                elif v[1]:
                    xu.append(ci + rng.uniform(-0.25, 0.25)); yu.append(v[1] / si["best"])
            ax.scatter(xs, ys, s=44, color=CFG_COLOR[combos[ci]], edgecolor="k", linewidth=0.4, zorder=3)
            ax.scatter(xu, yu, s=60, marker="^", facecolors="none", edgecolors="#c0392b", linewidth=1.3, zorder=4)
            if ys:
                ax.hlines(np.median(ys), ci - 0.35, ci + 0.35, color="k", lw=2, zorder=4)
                ax.vlines(ci, min(ys), max(ys), color="#999", lw=1, zorder=2)
        ax.set_xticks(range(4))
        ax.set_xticklabels([CFG_LABEL[c] for c in combos], rotation=20, fontsize=9)
        ax.set_yscale("log")
        ax.set_ylim(0.9, ymax * 1.6)
        ax.axhline(1, color="k", lw=0.6)
        ax.grid(axis="y", alpha=0.3, which="both")
        ttl = f"{cell_name[cell]}\n{task}" + (f" (P={m.group(2)}, M={m.group(3)})" if m else "")
        txt = (f"разброс max/min = ×{si['mx'] / si['best']:.1f}; медиана/min = ×{si['med'] / si['best']:.1f}\n"
               f"лучшее время {si['best']:.1f} с; решено {si['n']} из 64")
        if si["n_unf"]:
            txt += f"; не завершено {si['n_unf']}"
        ax.set_title(ttl, fontsize=9)
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=8.5,
                bbox=dict(boxstyle="round", fc="white", ec="#bbb", alpha=0.9))
        info_all[task] = si
    axes[0].set_ylabel("время / лучшее время этой задачи (во сколько раз хуже лучшего)")
    fig.suptitle(f"{base_key}: разброс времён 64 запусков (по 16 перестановок в 4 конфигурациях); чёрная черта - медиана, "
                 f"полые треугольники - не завершены (нижняя оценка)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"pm_{base_key}.png"
    fig.savefig(p, dpi=args.dpi)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ сводки
def summary_pairs(setdir, combos, hyp, args, out):
    tasks = [r["graph"] for r in csv.DictReader(open(setdir / "tasks.csv"))]
    rows = []
    allr = []
    for t in tasks:
        data = load_task(setdir, combos, t)
        r = pair_stats(pairs_for(data, hyp))
        if len(r):
            rows.append((t, float(np.exp(np.mean(np.log(r)))), float(np.mean(r < 1)), float(np.mean(np.abs(r - 1) <= args.tol)), len(r)))
            allr.extend(r)
    rows.sort(key=lambda x: x[1])
    fac = hyp
    fig, ax = plt.subplots(figsize=(11, max(6, 0.28 * len(rows) + 2)))
    cols = {"layered": "#5b8def", "random": "#f5a623", "triadag": "#3fae6a"}
    for i, (t, gm, f1, f2, n) in enumerate(rows):
        ax.scatter(gm, i, s=60, c=cols.get(re.match(r"[a-z]+", t).group(0), "#888"), edgecolor="k", zorder=3)
        ax.text(max(gm, 1) * 1.15 if False else 1.0, i, "", fontsize=0)
    ax.axvline(1, color="k", lw=1)
    if hyp == "tr":
        ax.axvspan(1 / (1 + args.tol), 1 + args.tol, color="#3fae6a", alpha=0.18)
    ax.set_xscale("log")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{t}  ({100 * f1:.0f}% пар быстрее)" if hyp == "tb" else f"{t}  ({100 * f2:.0f}% пар в ±{int(args.tol * 100)}%)"
                        for t, gm, f1, f2, n in rows], fontsize=7.5)
    ax.set_xlabel(f"среднее геометрическое отношения t(с {fac}) / t(без {fac}) по 32 парам задачи (меньше 1 - {fac} быстрее)")
    ax.grid(axis="x", alpha=0.3, which="both")
    r = np.array(allr)
    ttl = (f"{fac}: по всем парам {len(r)}: быстрее в {100 * np.mean(r < 1):.0f}%, в 2+ раза быстрее в {100 * np.mean(r <= 0.5):.0f}%, "
           f"в пределах ±{int(args.tol * 100)}%: {100 * np.mean(np.abs(r - 1) <= args.tol):.0f}%; медиана ×{np.median(r):.2f}")
    ax.set_title(ttl, fontsize=9.5)
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", mfc=c, mec="k", label=k) for k, c in cols.items()], loc="lower right")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{hyp}_summary.png"
    fig.savefig(p, dpi=args.dpi)
    plt.close(fig)
    print(ttl)
    return p


def summary_pm(setdir, combos, args, out):
    rows = list(csv.DictReader(open(setdir / "tasks.csv")))
    by = defaultdict(dict)
    for r in rows:
        by[(r["class"], int(r["N"]), r["buffer"])][(int(r["P_rank"]) - 1, int(r["M_rank"]) - 1)] = r["graph"]
    keys = sorted(by)
    names = {(0, 2): "P1·M3 (цель)", (1, 1): "P2·M2", (2, 0): "P3·M1"}
    cols = {(0, 2): "#c0392b", (1, 1): "#888", (2, 0): "#3fae6a"}
    fig, ax = plt.subplots(figsize=(14, 6))
    vals = defaultdict(list)
    for xi, k in enumerate(keys):
        for j, cell in enumerate([(0, 2), (1, 1), (2, 0)]):
            g = by[k].get(cell)
            if not g:
                continue
            data = load_task(setdir, combos, g)
            si = spread_info(data)
            unf = [v for v in data.values() if v[0] not in ("ok", "inf")]
            if si:
                sp = si["mx"] / si["best"]
                vals[cell].append(sp)
                ax.scatter(xi + (j - 1) * 0.22, sp, s=60, color=cols[cell], edgecolor="k", zorder=3)
                if unf:  # есть незавершённые: разброс не меньше
                    ax.scatter(xi + (j - 1) * 0.22, sp, s=110, marker="^", facecolors="none", edgecolors="#c0392b", zorder=4)
            else:
                ax.scatter(xi + (j - 1) * 0.22, 1e5, marker="X", color=cols[cell], s=90, zorder=4)
    ax.set_yscale("log")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"{c} N={n}\nбуфер {b}" for c, n, b in keys], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("разброс времён 64 запусков: max / min (раз)")
    ax.grid(axis="y", alpha=0.3, which="both")
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", mfc=cols[c], mec="k", label=names[c]) for c in cols] +
              [Line2D([], [], ls="none", marker="^", mfc="none", mec="#c0392b", ms=9, label="есть незавершённые (разброс больше)"),
               Line2D([], [], ls="none", marker="X", color="#888", label="не завершён ни один")], loc="upper left", fontsize=8.5)
    med = {names[c]: np.median(v) for c, v in vals.items() if v}
    ax.set_title("Разброс времён по базовым графам в разных клетках P-M; медианы: " + ", ".join(f"{k}: ×{v:.0f}" for k, v in med.items()),
                 fontsize=10)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    p = out / "pm_summary.png"
    fig.savefig(p, dpi=args.dpi)
    plt.close(fig)
    print("медианный разброс max/min:", med)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hyp", choices=["tb", "tr", "pm"], required=True)
    ap.add_argument("--set-dir", default=None, help="папка множества (по умолчанию experiments/hypotheses/<h1_tb|h2_tr|h3_small_p_large_m>)")
    ap.add_argument("--tasks", default="", help="задачи через запятую (для tb/tr)")
    ap.add_argument("--graphs", default="", help="базовые графы класс_N_буфер через запятую (для pm), напр. layered_13_1")
    ap.add_argument("--summary", action="store_true", help="сводные графики по всему множеству")
    ap.add_argument("--tol", type=float, default=0.10, help="допуск \"практически одинаково\" для tr")
    ap.add_argument("--dpi", type=int, default=120)
    a = ap.parse_args()
    setdir = Path(a.set_dir) if a.set_dir else ROOT / "experiments" / "hypotheses" / DEFAULT_SETS[a.hyp]
    if not setdir.is_absolute():
        setdir = ROOT / setdir
    combos = find_combos(setdir)
    out = setdir / "plots"
    if a.summary:
        p = summary_pm(setdir, combos, a, out) if a.hyp == "pm" else summary_pairs(setdir, combos, a.hyp, a, out)
        print("сохранено:", p)
        return
    if a.hyp == "pm":
        rows = list(csv.DictReader(open(setdir / "tasks.csv")))
        by = defaultdict(list)
        for r in rows:
            by[f"{r['class']}_{r['N']}_{r['buffer']}"].append(((int(r["P_rank"]) - 1, int(r["M_rank"]) - 1), r["graph"]))
        keys = [x for x in a.graphs.split(",") if x] or sorted(by)
        for k in keys:
            if k not in by:
                print(f"[!] нет базового графа {k}"); continue
            order = {(0, 2): 0, (1, 1): 1, (2, 0): 2}
            print("сохранено:", plot_pm(k, sorted(by[k], key=lambda x: order.get(x[0], 9)), setdir, combos, a, out))
        return
    names = [x for x in a.tasks.split(",") if x] or [r["graph"] for r in csv.DictReader(open(setdir / "tasks.csv"))]
    for t in names:
        data = load_task(setdir, combos, t)
        p, r = plot_pairs(t, data, a.hyp, a, out)
        print(f"сохранено: {p}  (пар учтено {len(r)}" + (f", {a.hyp} быстрее в {100 * np.mean(r < 1):.0f}%, медиана ×{np.median(r):.2f})" if len(r) else ")"))


if __name__ == "__main__":
    main()
