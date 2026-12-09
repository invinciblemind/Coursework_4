#!/usr/bin/env python3
"""Диаграммы "какие из 32 упорядочений чаще близки к лучшему" - по одной картинке на класс графов.

Для каждой задачи и случая ("без tr, с tb" - new_no_tr_tb, "с tr, с tb" - new_tr_tb) лучшее время берётся только среди
32 упорядочений ЭТОГО же случая (времена как есть, без поправок). Упорядочение считается близким к лучшему, если его
время <= (1 + --tol) x лучшее (по умолчанию 110%). На каждой картинке (слоистые, случайные, треугольные) два графика:
отдельно "без tr, с tb" и отдельно "с tr, с tb" (--combined добавляет третий: оба случая вместе); для каждого из 32
упорядочений - ПРОЦЕНТ задач класса, где оно было близко к лучшему: слоистые и случайные - 54 задачи на случай
(6 графов x 9 пар (P,M)), треугольные - 36 (4 графа x 9).

Запуск: python3 plot_perm_bars.py [--tol 0.10] [--base experiments/hypotheses/h4_pm_grid]
Результат: <base>/analysis/perm_bars_layered.png, perm_bars_random.png, perm_bars_triadag.png и perm_bars_by_class.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analyze_fastest_perms import SORTS, GROUP, get_tasks  # noqa: E402
from analyze_portfolio import load  # noqa: E402

CFG = {"no_tr_tb": ("без tr, с tb", "#3fae6a"), "tr_tb": ("с tr, с tb", "#d45cb0")}
CLASS = {"layered": "слоистые", "random": "случайные", "triadag": "треугольные"}
MIN_T = 0.01


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="experiments/hypotheses/h4_pm_grid")
    ap.add_argument("--tol", type=float, default=0.10)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--combined", action="store_true", help="добавить третий график (оба случая вместе)")
    a = ap.parse_args()
    base = Path(a.base) if Path(a.base).is_absolute() else ROOT / a.base
    out = base / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    data = load(base, a.refresh)
    info, _ = get_tasks(base, data)
    present = {c for (_, c, _) in data}
    close = {}      # (конфигурация, задача) -> булев вектор [32]
    for cfg in CFG:
        combo = next((f"new_{cfg}{sfx}" for sfx in ("", "_no_lb") if f"new_{cfg}{sfx}" in present), None)
        if combo is None:
            raise SystemExit(f"нет логов конфигурации {cfg}")
        for g in info:
            row = np.array([max(data[(g, combo, s)][1], MIN_T) if (g, combo, s) in data and data[(g, combo, s)][0] in ("ok", "inf")
                            else np.nan for s in SORTS])
            if not np.isnan(row).any():
                close[(cfg, g)] = row <= row.min() * (1 + a.tol)
    pct_all = {}
    for cls in CLASS:
        for cfg in CFG:
            hs = [h for (c, g), h in close.items() if c == cfg and info[g][0] == cls]
            pct_all[(cls, cfg)] = (100 * np.mean(hs, axis=0), len(hs))
        hs = [h for (c, g), h in close.items() if info[g][0] == cls]
        pct_all[(cls, "both")] = (100 * np.mean(hs, axis=0), len(hs))
    ymax = max(v[0].max() for v in pct_all.values())
    panels = list(CFG.items()) + ([("both", ("оба случая вместе", "#6c7a89"))] if a.combined else [])
    rows = []
    for cls in CLASS:
        fig, axes = plt.subplots(len(panels), 1, figsize=(14, 3.6 * len(panels) + 0.8), sharex=True, sharey=True)
        for ax, (cfg, (lab, col)) in zip(np.atleast_1d(axes), panels):
            pct, n = pct_all[(cls, cfg)]
            ax.bar(range(32), pct, width=0.75, color=col, edgecolor="k", linewidth=0.3, zorder=3)
            ax.set_ylim(0, ymax * 1.1)
            ax.set_ylabel("% задач")
            ax.set_title(f"{lab}: {n} задач" + (f" ({n // 9} графов × 9 пар (P, M))" if cfg != "both" else
                                                  f" ({n // 18} графов × 9 пар (P, M) × 2 случая)"), fontsize=11)
            ax.grid(axis="y", alpha=0.3, zorder=0)
            for i in range(32):
                rows.append([CLASS[cls], lab, SORTS[i], GROUP[i], f"{pct[i]:.1f}", int(round(pct[i] * n / 100)), n])
        ax = np.atleast_1d(axes)[-1]
        ax.set_xticks(range(32))
        ax.set_xticklabels(SORTS, rotation=90, fontsize=9)
        fig.suptitle(f"{CLASS[cls].capitalize()} графы: доля задач, где упорядочение ≤ {100 + int(round(100 * a.tol))}% от лучшего среди 32 "
                     f"(в том же случае)", fontsize=10.5)
        fig.tight_layout(rect=[0, 0, 1, 0.965])
        fig.savefig(out / f"perm_bars_{cls}.png", dpi=120)
        plt.close(fig)
    with open(out / "perm_bars_by_class.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["class", "config", "perm", "group", "percent_close_to_best", "tasks_close", "tasks_total"])
        wr.writerows(rows)
    for cls in CLASS:
        for cfg, (lab, _) in CFG.items():
            pct, n = pct_all[(cls, cfg)]
            top = np.argsort(-pct)[:5]
            print(f"{CLASS[cls]:<12} {lab:<13} задач {n}: " + ", ".join(f"{SORTS[j]} {pct[j]:.0f}%" for j in top) + f"; среднее {pct.mean():.1f}%")
    print("диаграммы:", out / "perm_bars_<класс>.png")


if __name__ == "__main__":
    main()
