#!/usr/bin/env python3
"""Сколько перестановок из 16 нужно в каждой из 4 конфигураций ограничений (tr / tb).

Конфигурация = (добавлены ли транзитивные ограничения tr, добавлены ли ограничения tb) - 4 штуки.
Перестановка = один из 16 порядков (default, tiers, reverse_tiers, up_right, down_left, rand2 ... rand993).
Для каждой задачи и конфигурации есть 16 времён решения (из логов SCIP).

1. УПОРЯДОЧЕНИЕ перестановок от лучших к худшим по задачам-подмножеству (--train-max-n, по умолчанию N<=14).
   Жадный выбор: на каждом шаге добавляется перестановка, после которой среднее по задачам
   ln(лучшее в группе / лучшее из всех 16 в этой конфигурации) минимально (учитывает взаимодополняемость).
   Получаются: порядок для каждой из 4 конфигураций и ОБЩИЙ компромиссный порядок (жадный выбор по задачам
   всех 4 конфигураций вместе; альтернатива --common rank: средний ранг).
2. НАСЫЩЕНИЕ: для k = 1..16 потери "лучшее среди первых k / лучшее из 16" (GM, медиана, доли в пределах 1.1x/1.5x)
   на обучающих задачах и на проверочных (N > --train-max-n), по каждой конфигурации; минимальное k, после
   которого потери меньше порога.
3. ГРАФИКИ (<base>/plots/perm_selection/):
   tasks/<задача>.png - для задачи 4 окна (по конфигурациям): по X 16 перестановок в общем порядке, столбцы -
                        время каждой, чёрная ступенчатая линия - лучшее время в группе первых k;
   heatmap_k<k>.png   - тепловая карта: строки - графы (класс, N, буфер), столбцы - 4 конфигурации x 9 пар (P,M),
                        цвет - во сколько раз лучшее среди первых k хуже лучшего из 16;
   curves.png         - медиана и квартили потерь по k для каждой конфигурации (обучение / проверка);
   ranking.png        - замедление каждой перестановки по конфигурациям.
Выходные файлы: <base>/perm_selection/ (report.txt, perm_order_common.csv, perm_order_<конфигурация>.csv).

Проверка готового порядка на других задачах: --order-file <base>/perm_selection/perm_order_common.csv
--min-n 17 --max-n 20 (ничего заново не выбирается).

Примеры:
  python3 analyze_perms.py
  python3 analyze_perms.py --train-max-n 14 --k-list 3,5,8 --tasks layered_16_1_3_335
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analyze_portfolio import load, graph_n, greedy_select  # noqa: E402

SORTS = ["default", "tiers", "reverse_tiers", "up_right", "down_left"] + \
    [f"rand{s}" for s in (2, 5, 7, 11, 12, 21, 42, 67, 99, 256, 993)]
CONFIGS = ["new_no_tr_no_tb", "new_tr_no_tb", "new_no_tr_tb", "new_tr_tb"]
CFG_LABEL = {"new_no_tr_no_tb": "без tr, без tb", "new_tr_no_tb": "tr, без tb",
             "new_no_tr_tb": "без tr, tb", "new_tr_tb": "tr, tb"}
CFG_COLOR = {"new_no_tr_no_tb": "#a8c4ff", "new_tr_no_tb": "#ffd08a", "new_no_tr_tb": "#8fd9a8", "new_tr_tb": "#e9a3d6"}
SORT_EDGE = {"default": "red", "reverse_tiers": "cyan", "tiers": "gold", "down_left": "lime", "up_right": "magenta"}
MIN_T = 0.01
BIG = 50.0  # ln-штраф за незавершённый запуск


def short(s):
    return s if not s.startswith("rand") else "r" + s[4:]


def parse_name(g):
    m = re.match(r"^([a-z]+)(\d*)_(\d+)_(1|N_uniform)_(\d+)_(\d+)$", g)
    return (m.group(1), int(m.group(3)), m.group(4), int(m.group(5)), int(m.group(6))) if m else None


def build(base, args):
    data = load(base, args.refresh)
    by = defaultdict(dict)
    for (g, c, s), (kind, t, pb) in data.items():
        by[g][(c, s)] = (kind, t)
    tasks, T = [], []
    for g in sorted(by, key=lambda x: (graph_n(x), x)):
        n = graph_n(g)
        if not (args.min_n <= n <= args.max_n):
            continue
        d = by[g]
        if any((c, s) not in d for c in CONFIGS for s in SORTS):
            continue
        arr = np.full((4, 16), np.inf)
        for ci, c in enumerate(CONFIGS):
            for si, s in enumerate(SORTS):
                kind, t = d[(c, s)]
                if kind in ("ok", "inf") or (args.count_limit and kind == "lim"):
                    arr[ci, si] = max(t, MIN_T)
        tasks.append(g)
        T.append(arr)
    return tasks, np.array(T)  # [задачи, 4, 16]


def lnratio(T):
    """ln(время / лучшее из 16 в этой конфигурации); строки с полностью незавершёнными -> NaN."""
    best = T.min(axis=2, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        L = np.log(T / best)
    L[~np.isfinite(best[:, :, 0])] = np.nan
    return L


def cum_curve(L, order):
    """для порядка (список индексов) - ln потерь минимума по первым k, k=1..16: shape [..., 16]"""
    return np.minimum.accumulate(L[..., order], axis=-1)


def stats(lr):
    lr = lr[np.isfinite(lr)]
    if lr.size == 0:
        return None
    r = np.exp(lr)
    return dict(gm=float(np.exp(lr.mean())), med=float(np.median(r)), p90=float(np.quantile(r, 0.9)), mx=float(r.max()),
                le11=float(np.mean(r <= 1.1)), le15=float(np.mean(r <= 1.5)), n=int(lr.size))


def rank_order(L):
    score = np.nanmean(np.where(np.isfinite(L), L, BIG), axis=0)
    return list(np.argsort(score))


def plot_task(g, Tt, order_c, args, outdir, per_cfg_orders=None):
    fig, axes = plt.subplots(2, 2, figsize=(args.width, 9), sharey=True, sharex=True)
    finite = Tt[np.isfinite(Tt)]
    ymin, ymax = min(0.8, finite.min() / 1.5), finite.max() * 2.0
    for ci, ax in enumerate(axes.flat):
        order = per_cfg_orders[ci] if per_cfg_orders is not None else order_c
        t = Tt[ci][order]
        xs = np.arange(16)
        for i, v in enumerate(order):
            if np.isfinite(t[i]):
                ax.bar(i, t[i], width=0.7, color=CFG_COLOR[CONFIGS[ci]], alpha=0.45, edgecolor=SORT_EDGE.get(SORTS[v], "#888"),
                       linewidth=1.0, zorder=2)
            else:
                ax.plot([i], [ymin * 1.15], marker="x", color="#999", ms=6, zorder=3)
        cur, xx, yy = np.inf, [], []
        for i in range(16):
            if np.isfinite(t[i]) and t[i] < cur:
                cur = t[i]
                xx.append(i); yy.append(cur)
        if xx:
            xx.append(15); yy.append(cur)
            ax.step(xx, yy, where="post", color="black", lw=2.4, zorder=4)
            for i, y in zip(xx[:-1], yy[:-1]):
                ax.plot([i], [y], "o", color="black", ms=4, zorder=5)
        ax.set_yscale("log")
        ax.set_ylim(ymin, ymax)
        ax.set_title(CFG_LABEL[CONFIGS[ci]], fontsize=10)
        ax.grid(axis="y", alpha=0.3, which="both")
        ax.set_axisbelow(True)
        ax.set_xticks(range(16))
        ax.set_xticklabels([SORTS[v] for v in order], rotation=90, fontsize=7.5)
        ax.set_xlim(-0.7, 15.7)
    for ax in axes[:, 0]:
        ax.set_ylabel("время, с")
    for ax in axes[1, :]:
        ax.set_xlabel("перестановки в порядке добавления в группу")
    p = parse_name(g)
    pm = f", P={p[3]}, M={p[4]}" if p else ""
    fig.suptitle(f"{g}{pm}: лучшее время в группе первых k перестановок (чёрная ступень) и время каждой (столбцы)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{g}.png", dpi=args.dpi)
    plt.close(fig)


def heatmap(tasks, Rk, k, path, order_label):
    """Rk[task, 4] = во сколько раз лучшее среди первых k хуже лучшего из 16."""
    from matplotlib.colors import LogNorm
    info = {}
    for t, g in enumerate(tasks):
        p = parse_name(g)
        if p:
            info[g] = (p[0], p[1], p[2], p[3], p[4], t)
    rows = sorted({v[:3] for v in info.values()},
                  key=lambda x: (["layered", "random", "triadag"].index(x[0]) if x[0] in ("layered", "random", "triadag") else 9, x[1], x[2]))
    pv, mv = defaultdict(set), defaultdict(set)
    for g, (cls, n, buf, P, M, t) in info.items():
        pv[(cls, n, buf)].add(P); mv[(cls, n, buf)].add(M)
    ridx = {r: i for i, r in enumerate(rows)}
    Z = np.full((len(rows), 36), np.nan)
    for g, (cls, n, buf, P, M, t) in info.items():
        pi = sorted(pv[(cls, n, buf)]).index(P)
        mi = sorted(mv[(cls, n, buf)]).index(M)
        for ci in range(4):
            Z[ridx[(cls, n, buf)], ci * 9 + pi * 3 + mi] = Rk[t, ci]
    fig, ax = plt.subplots(figsize=(21, max(6, 0.3 * len(rows) + 3)))
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#e6e6e6")
    im = ax.imshow(Z, aspect="auto", cmap=cmap, norm=LogNorm(vmin=1.0, vmax=max(2.5, float(np.nanmax(Z)))))
    for i in range(Z.shape[0]):
        for j in range(36):
            if np.isfinite(Z[i, j]) and Z[i, j] >= 1.05:
                ax.text(j, i, f"{Z[i, j]:.2f}".rstrip("0").rstrip("."), ha="center", va="center", fontsize=5.5)
    for x in range(1, 4):
        ax.axvline(x * 9 - 0.5, color="white", lw=3)
    for x in range(36):
        if x % 3 == 0 and x % 9:
            ax.axvline(x - 0.5, color="white", lw=1)
    ax.set_xticks(range(36))
    ax.set_xticklabels([f"P{(j % 9) // 3 + 1}M{j % 3 + 1}" for j in range(36)], fontsize=6.5, rotation=90)
    for ci in range(4):
        ax.text(ci * 9 + 4, -1.4, CFG_LABEL[CONFIGS[ci]], ha="center", va="bottom", fontsize=10, fontweight="bold")
    prev = None
    for i, (cls, n, buf) in enumerate(rows):
        if prev is not None and cls != prev:
            ax.axhline(i - 0.5, color="white", lw=2.5)
        prev = cls
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{c} N={n} буфер {b}" for c, n, b in rows], fontsize=7.5)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.02)
    cb.set_label("во сколько раз лучшее среди первых k хуже\nлучшего из 16 (1 = нашли лучшее)")
    ax.set_title(f"k = {k} перестановок ({order_label}): min(первые k) / min(все 16) для каждой задачи; "
                 f"в клетке число, если ≥ 1.05 (P1..P3, M1..M3 - ранги значений)", fontsize=10, pad=34)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="experiments/claude_mix_2")
    ap.add_argument("--refresh", action="store_true", help="перечитать логи (иначе кэш times_cache.csv)")
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--max-n", type=int, default=16)
    ap.add_argument("--train-max-n", type=int, default=14, help="по задачам с N <= этого значения выбирается порядок")
    ap.add_argument("--common", choices=["greedy", "rank"], default="greedy", help="как строить общий порядок")
    ap.add_argument("--order-file", default=None, help="не выбирать заново: взять общий порядок из csv (rank,sort)")
    ap.add_argument("--k-list", default="3,5,8", help="для каких k строить тепловые карты")
    ap.add_argument("--tasks", default="", help="построить графики только для этих задач (через запятую)")
    ap.add_argument("--no-task-plots", action="store_true")
    ap.add_argument("--per-config-order", action="store_true", help="на графиках задач у каждой конфигурации свой порядок")
    ap.add_argument("--count-limit", action="store_true", help="остановленные по лимиту считать завершёнными")
    ap.add_argument("--width", type=float, default=17)
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    base = Path(a.base) if Path(a.base).is_absolute() else ROOT / a.base
    out = base / "perm_selection"
    plots = base / "plots" / "perm_selection"
    out.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    sfx = f"_{a.tag}" if a.tag else ""

    tasks, T = build(base, a)
    if len(tasks) == 0:
        raise SystemExit("нет задач с полным набором из 64 логов в диапазоне N")
    Ns = np.array([graph_n(g) for g in tasks])
    L = lnratio(T)                      # [задачи, 4, 16]
    train = Ns <= a.train_max_n
    test = ~train
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"Задач: {len(tasks)} (N от {Ns.min()} до {Ns.max()}); обучающих (N<={a.train_max_n}): {int(train.sum())}; проверочных: {int(test.sum())}")
    nunf = int(np.sum(~np.isfinite(T)))
    if nunf:
        say(f"Незавершённых запусков (время = ∞): {nunf}")

    # ---------- порядки
    eval_only = a.order_file is not None
    if eval_only:
        common = [SORTS.index(r["sort"]) for r in csv.DictReader(open(a.order_file))]
        order_cfg = [common] * 4
        say(f"Общий порядок взят из {a.order_file}")
    else:
        if train.sum() == 0:
            raise SystemExit("нет обучающих задач")
        order_cfg = []
        for ci in range(4):
            Lc = L[train][:, ci, :]
            Lc = Lc[np.all(np.isfinite(np.where(np.isnan(Lc), 0, Lc)), axis=1) & ~np.isnan(Lc).all(axis=1)]
            order_cfg.append(greedy_select(np.where(np.isnan(Lc), BIG, Lc), 16))
        Lall = L[train].reshape(-1, 16)
        Lall = Lall[~np.isnan(Lall).all(axis=1)]
        if a.common == "greedy":
            common = greedy_select(np.where(np.isnan(Lall), BIG, Lall), 16)
        else:
            common = rank_order(Lall)
        say(f"Общий порядок: метод {a.common}")
    say("\n=== Порядки перестановок (от лучшей к худшей) ===")
    say(f"{'#':>2} {'общий':<14}" + "".join(f"{CFG_LABEL[c]:<18}" for c in CONFIGS))
    for k in range(16):
        say(f"{k + 1:>2} {SORTS[common[k]]:<14}" + "".join(f"{SORTS[order_cfg[ci][k]]:<18}" for ci in range(4)))
    if not eval_only:
        with open(out / f"perm_order_common{sfx}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["rank", "sort"])
            for k, i in enumerate(common, 1):
                w.writerow([k, SORTS[i]])
        for ci, c in enumerate(CONFIGS):
            with open(out / f"perm_order_{c[4:]}{sfx}.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["rank", "sort"])
                for k, i in enumerate(order_cfg[ci], 1):
                    w.writerow([k, SORTS[i]])

    # ---------- кривые потерь по k
    def curves(mask, order_for):
        res = {}
        for ci in range(4):
            Lc = L[mask][:, ci, :]
            ok = ~np.isnan(Lc).all(axis=1)
            cur = cum_curve(np.where(np.isnan(Lc[ok]), BIG, Lc[ok]), order_for(ci))
            res[ci] = cur                       # [задачи, 16] ln-потери
        return res
    common_for = lambda ci: common  # noqa: E731
    own_for = lambda ci: order_cfg[ci]  # noqa: E731
    sets = [("обучение", train)] if not eval_only else []
    if test.sum():
        sets.append(("проверка", test) if not eval_only else ("проверка (N≥%d)" % Ns.min(), test | train))
    sat = {}
    for name, mask in sets:
        say(f"\n=== Потери: лучшее среди первых k перестановок / лучшее из 16 ({name}, {int(mask.sum())} задач; общий порядок) ===")
        cv = curves(mask, common_for)
        hdr = "k:                        " + " ".join(f"{k:>5}" for k in range(1, 17))
        say(hdr)
        for ci in range(4):
            gms = [stats(cv[ci][:, k - 1])["gm"] for k in range(1, 17)]
            say(f"{CFG_LABEL[CONFIGS[ci]]:<26}" + " ".join(f"{g:5.2f}" for g in gms))
            for thr in (1.10, 1.05, 1.02):
                kk = next((k for k in range(1, 17) if gms[k - 1] <= thr), None)
                sat[(name, ci, thr)] = kk
        rng = np.random.default_rng(1)
        rows = []
        for ci in range(4):
            Lc = L[mask][:, ci, :]
            Lc = np.where(np.isnan(Lc[~np.isnan(Lc).all(axis=1)]), BIG, Lc[~np.isnan(Lc).all(axis=1)])
            g = np.zeros(16)
            for _ in range(300):
                cur = cum_curve(Lc, list(rng.permutation(16)))
                g += np.exp(cur.mean(axis=0))
            rows.append(g / 300)
        say("для сравнения: СЛУЧАЙНЫЙ порядок перестановок (среднее по 300 порядкам, GM):")
        for ci in range(4):
            say(f"{CFG_LABEL[CONFIGS[ci]]:<26}" + " ".join(f"{x:5.2f}" for x in rows[ci]))
        for thr in (1.10, 1.05, 1.02):
            say(f"  наименьшее k, при котором GM потерь ≤ {thr}: " + ", ".join(
                f"{CFG_LABEL[CONFIGS[ci]]}: {sat[(name, ci, thr)]}" for ci in range(4)))
        for ci in range(4):
            s5 = {k: stats(cv[ci][:, k - 1]) for k in (1, 3, 5, 8)}
            say(f"  {CFG_LABEL[CONFIGS[ci]]:<16}" + " | ".join(
                f"k={k}: ≤1.1x {100 * s['le11']:.0f}%, ≤1.5x {100 * s['le15']:.0f}%, макс {s['mx']:.1f}x" for k, s in s5.items()))

    if not eval_only:
        say("\n=== Потери при общем порядке и при собственном порядке конфигурации (GM, обучение) ===")
        cvc, cvo = curves(train, common_for), curves(train, own_for)
        for ci in range(4):
            say(f"{CFG_LABEL[CONFIGS[ci]]:<16}" + " ".join(
                f"k={k}: общий {stats(cvc[ci][:, k - 1])['gm']:.2f} / свой {stats(cvo[ci][:, k - 1])['gm']:.2f}" + (" |" if k != 8 else "")
                for k in (1, 3, 5, 8)))

    # ---------- плохие случаи при k=5 (общий порядок)
    kbad = 5
    cur_all = np.stack([np.minimum.accumulate(np.where(np.isnan(L[:, ci, :]), BIG, L[:, ci, :])[:, common], axis=1)
                        for ci in range(4)], axis=1)       # [задачи, 4, 16]
    Rk5 = np.exp(cur_all[:, :, kbad - 1])
    bad = [(Rk5[t, ci], tasks[t], ci) for t in range(len(tasks)) for ci in range(4) if Rk5[t, ci] > 2.0]
    bad.sort(reverse=True)
    say(f"\n=== Плохие случаи: k={kbad}, лучшее среди первых {kbad} хуже лучшего из 16 более чем в 2 раза: {len(bad)} из {4 * len(tasks)} ===")
    for r, g, ci in bad[:15]:
        t = T[tasks.index(g), ci]
        bi = int(np.argmin(t))
        say(f"  {g:<30} {CFG_LABEL[CONFIGS[ci]]:<16} ×{r:.1f}; лучшая из 16: {SORTS[bi]} ({t[bi]:.1f} с), позиция в общем порядке: {common.index(bi) + 1}")

    # ---------- графики
    ks = [int(x) for x in a.k_list.split(",") if x]
    for k in ks:
        heatmap(tasks, np.exp(cur_all[:, :, k - 1]), k, plots / f"heatmap_k{k}{sfx}.png", "общий порядок")

    fig, axes = plt.subplots(1, 2, figsize=(a.width, 6), sharey=True)
    for ax, (name, mask) in zip(axes, [("N ≤ %d (обучение)" % a.train_max_n, train), ("N > %d (проверка)" % a.train_max_n, test)]):
        if mask.sum() == 0:
            ax.set_title(f"{name}: нет задач"); continue
        for ci in range(4):
            r = np.exp(cur_all[mask][:, ci, :])
            ax.plot(range(1, 17), np.exp(np.mean(np.log(r), axis=0)), color=CFG_COLOR[CONFIGS[ci]], lw=2.4, marker="o", ms=4,
                    label=CFG_LABEL[CONFIGS[ci]] + " (GM)")
            ax.fill_between(range(1, 17), np.quantile(r, 0.25, axis=0), np.quantile(r, 0.75, axis=0), color=CFG_COLOR[CONFIGS[ci]], alpha=0.2)
        ax.set_yscale("log")
        ax.axhline(1, color="k", lw=0.6)
        ax.set_xticks(range(1, 17))
        ax.set_xlabel("число перестановок в группе k (общий порядок)")
        ax.set_title(f"{name}: {int(mask.sum())} задач")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("лучшее среди первых k / лучшее из 16\n(линия - GM, полоса - межквартильный размах)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(plots / f"curves{sfx}.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 5.5))
    Lf = np.where(np.isnan(L), BIG, L)
    gm = np.exp(Lf.mean(axis=0))                 # [4, 16]
    w = 0.2
    for ci in range(4):
        ax.bar(np.arange(16) + (ci - 1.5) * w, gm[ci][common], width=w, color=CFG_COLOR[CONFIGS[ci]], edgecolor="k", linewidth=0.4,
               label=CFG_LABEL[CONFIGS[ci]])
    ax.set_xticks(range(16))
    ax.set_xticklabels([SORTS[i] for i in common], rotation=90, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("GM замедления (время / лучшее из 16 в конфигурации)")
    ax.set_title("Перестановки в общем порядке; замедление по всем задачам")
    ax.legend()
    ax.grid(axis="y", alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(plots / f"ranking{sfx}.png", dpi=140)
    plt.close(fig)

    if not a.no_task_plots:
        names = [x for x in a.tasks.split(",") if x] or tasks
        tdir = plots / "tasks"
        for g in names:
            if g not in tasks:
                print(f"[!] нет данных для {g}")
                continue
            plot_task(g, T[tasks.index(g)], common, a, tdir, order_cfg if a.per_config_order else None)
        print(f"графики задач: {tdir} ({len(names)} шт.)")

    (out / f"report{sfx}.txt").write_text("\n".join(lines))
    print(f"\nОтчёт: {out / f'report{sfx}.txt'}; графики: {plots}")


if __name__ == "__main__":
    main()
