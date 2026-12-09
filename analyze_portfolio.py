#!/usr/bin/env python3
"""Анализ: какие K (по умолчанию 20) упорядочений из 64 дают почти самое быстрое решение задачи.

Идея запуска: для каждой задачи одновременно запускаются K упорядочений, первое завершившееся даёт значение
целевой функции, остальные прерываются. Скрипт по логам полного прогона (все 64 упорядочения всех задач)
выбирает такие K и честно оценивает потери по сравнению с лучшим из всех 64.

Время упорядочения - "Solving Time (sec)" из лога (остановленные по лимиту считаются завершёнными за это время
только если --count-limit; по умолчанию задачи, где не завершилось ни одно упорядочение, исключаются, а
остановленные упорядочения получают время "бесконечность").

Выбор: жадный (forward selection) минимизирует среднее ln(min по портфелю / лучшее по задаче) - т.е. учитывает
взаимодополняемость упорядочений, а не только их средний рейтинг. Для сравнения - простые рейтинги (по среднему
ln времени, по числу побед), случайные наборы и исходные 10.

Проверка на новых данных (например, на больших N): --portfolio-file <base>/portfolio_selection/portfolio_20.csv
оценивает УЖЕ выбранный портфель на задачах из --min-n/--max-n, ничего заново не выбирая.

Графики (<base>/plots/portfolio_selection/): task_heatmap_K<K>.png - по каждой задаче, во сколько раз лучшее из K
хуже лучшего из 64; loss_vs_size.png - потери от размера портфеля; ratio_ecdf.png - распределение потерь; variants_ranking.png -
упорядочения по среднему замедлению. Результаты: <base>/portfolio_selection/ (report.txt, portfolio_K.csv, bad_cases.csv, times_cache.csv).

Примеры:
  python3 analyze_portfolio.py                                   # выбор портфеля по задачам 10<=N<=15
  python3 analyze_portfolio.py --min-n 16 --portfolio-file experiments/claude_mix_2/portfolio_selection/portfolio_20.csv
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_scip_queue64 import variants_order  # noqa: E402

ORDER = variants_order("tb-first", 1)
COMBOS = sorted({c for c, _ in ORDER})
NAME_RE = re.compile(r"^(.*?)_(default|reverse_tiers|tiers|up_right|down_left|rand\d+)_input\.log$")
MIN_T = 0.01


def vlabel(v):
    p = []
    if v[0].startswith("new_tr"):
        p.append("tr")
    if v[0].endswith("_tb") and not v[0].endswith("no_tb"):
        p.append("tb")
    return f"{v[1]}[{','.join(p) if p else '-'}]"


def parse_one(path):
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return None
    st = re.findall(r"SCIP Status\s*:\s*(.*)", text)
    tm = re.findall(r"Solving Time \(sec\)\s*:\s*([\d.]+)", text)
    pb = re.findall(r"Primal Bound\s*:\s*([-+0-9.e]+)", text)
    if not st or not tm:
        return None
    s = st[-1].strip()
    kind = "ok" if "optimal solution found" in s else ("inf" if "infeasible" in s else
                                                         ("lim" if "limit reached" in s else "none"))
    try:
        primal = float(pb[-1]) if pb else float("nan")
    except ValueError:      # "Primal Bound : -" (решения нет)
        primal = float("nan")
    return kind, float(tm[-1]), primal


def load(base, refresh):
    cache = base / "portfolio_selection" / "times_cache.csv"
    if cache.is_file() and not refresh:
        rows = list(csv.DictReader(open(cache)))
        return {(r["graph"], r["combo"], r["sort"]): (r["kind"], float(r["time"]), float(r["primal"])) for r in rows}
    files = []
    for c in COMBOS:
        for f in (base / "logs" / c).glob("*_input.log"):
            m = NAME_RE.match(f.name)
            if m:
                files.append((m.group(1), c, m.group(2), str(f)))
    print(f"читаю логи: {len(files)} файлов ...", flush=True)
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(parse_one, [f[3] for f in files], chunksize=64))
    data = {}
    for (g, c, s, _), r in zip(files, res):
        if r:
            data[(g, c, s)] = r
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["graph", "combo", "sort", "kind", "time", "primal"])
        for (g, c, s), (k, t, p) in sorted(data.items()):
            w.writerow([g, c, s, k, t, p])
    return data


def graph_n(g):
    parts = g.split("_")
    return int(parts[1]) if len(parts) > 2 and parts[1].isdigit() else 0


def group_of(g):
    return re.sub(r"_\d+_\d+$", "", g)  # класс_N_буфер без P и M


# ----------------------------------------------------------------- выбор портфеля
def greedy_select(L, k, w=None):
    """L[task, variant] = ln(время / лучшее); жадно минимизируем среднее ln(min по портфелю)."""
    n, m = L.shape
    cur = np.full(n, np.inf)
    chosen = []
    for _ in range(k):
        best_c, best_v = None, np.inf
        for c in range(m):
            if c in chosen:
                continue
            new = np.minimum(cur, L[:, c])
            v = np.average(np.where(np.isfinite(new), new, 50.0), weights=w)
            if v < best_v - 1e-12:
                best_c, best_v = c, v
        chosen.append(best_c)
        cur = np.minimum(cur, L[:, best_c])
    return chosen


def rank_select(L, k, mode):
    if mode == "geo":      # по среднему ln-замедлению
        score = np.mean(np.where(np.isfinite(L), L, 50.0), axis=0)
        return list(np.argsort(score)[:k])
    if mode == "wins":     # по числу побед (в пределах 5%)
        score = -np.sum(L <= np.log(1.05), axis=0)
        return list(np.argsort(score, kind="stable")[:k])
    raise ValueError(mode)


def port_ratio(L, S):
    """ln(min по портфелю / лучшее) по задачам."""
    return np.min(L[:, S], axis=1)


def stats_line(lr, T=None, S=None, tbest=None):
    r = np.exp(lr)
    out = dict(gm=float(np.exp(np.mean(lr))), med=float(np.median(r)), p90=float(np.quantile(r, 0.9)),
               p99=float(np.quantile(r, 0.99)), mx=float(r.max()),
               le105=float(np.mean(r <= 1.05)), le15=float(np.mean(r <= 1.5)), le2=float(np.mean(r <= 2)),
               le10=float(np.mean(r <= 10)))
    return out


def fmt(s):
    return (f"GM {s['gm']:.2f}x | медиана {s['med']:.2f}x | p90 {s['p90']:.2f}x | p99 {s['p99']:.1f}x | макс {s['mx']:.1f}x | "
            f"доля ≤1.05x: {100 * s['le105']:.0f}%, ≤1.5x: {100 * s['le15']:.0f}%, ≤2x: {100 * s['le2']:.0f}%, ≤10x: {100 * s['le10']:.0f}%")


def plot_task_heatmap(tasks, r_final, K, path, title_note=""):
    """Тепловая карта: для каждой задачи (строка - граф: класс, N, буфер; столбец - одна из 9 пар P,M)
    во сколько раз лучшее время среди выбранных K упорядочений хуже лучшего из всех 64."""
    from matplotlib.colors import LogNorm
    info = {}
    for t, g in enumerate(tasks):
        m = re.match(r"^([a-z]+)(\d*)_(\d+)_(1|N_uniform)_(\d+)_(\d+)$", g)
        if not m:
            continue
        cls, k, n, buf, P, M = m.groups()
        info[g] = (cls, int(n), buf, int(P), int(M), t)
    rows = sorted({(v[0], v[1], v[2]) for v in info.values()},
                  key=lambda x: (["layered", "random", "triadag"].index(x[0]) if x[0] in ("layered", "random", "triadag") else 9,
                                 x[1], x[2]))
    pvals, mvals = defaultdict(set), defaultdict(set)
    for g, (cls, n, buf, P, M, t) in info.items():
        pvals[(cls, n, buf)].add(P)
        mvals[(cls, n, buf)].add(M)
    Z = np.full((len(rows), 9), np.nan)
    ridx = {r: i for i, r in enumerate(rows)}
    for g, (cls, n, buf, P, M, t) in info.items():
        pi = sorted(pvals[(cls, n, buf)]).index(P)
        mi = sorted(mvals[(cls, n, buf)]).index(M)
        Z[ridx[(cls, n, buf)], pi * 3 + mi] = r_final[t]
    fig, ax = plt.subplots(figsize=(10.5, max(6, 0.33 * len(rows) + 2.5)))
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#e6e6e6")
    im = ax.imshow(Z, aspect="auto", cmap=cmap, norm=LogNorm(vmin=1.0, vmax=max(2.5, float(np.nanmax(Z)))))
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if np.isfinite(Z[i, j]):
                ax.text(j, i, "1" if Z[i, j] < 1.005 else f"{Z[i, j]:.2f}".rstrip("0").rstrip("."), ha="center",
                        va="center", fontsize=6.5, color="black")
    ax.set_xticks(range(9))
    ax.set_xticklabels([f"P{pi + 1}·M{mi + 1}" for pi in range(3) for mi in range(3)], fontsize=8)
    for x in (2.5, 5.5):
        ax.axvline(x, color="white", lw=2)
    prev = None
    for i, (cls, n, buf) in enumerate(rows):
        if prev is not None and cls != prev:
            ax.axhline(i - 0.5, color="white", lw=2.5)
        prev = cls
    ax.set_xlabel("номер значения P (1 - малое, 3 - большое) и M (1 - малое, 3 - большое)")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{c} N={n} буфер {b}" for c, n, b in rows], fontsize=7.5)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.04)
    cb.set_label("во сколько раз лучшее из выбранных хуже лучшего из 64\n(1 = портфель содержит лучшее упорядочение)")
    ax.set_title(f"Потери портфеля из {K} упорядочений по каждой задаче: min(портфель) / min(все 64){title_note}", fontsize=10.5)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def load_portfolio(path):
    rows = list(csv.DictReader(open(path)))
    idx = []
    for r in rows:
        v = (r["combo"], r["sort"])
        if v not in ORDER:
            raise SystemExit(f"в {path}: неизвестное упорядочение {v}")
        idx.append(ORDER.index(v))
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="experiments/claude_mix_2")
    ap.add_argument("--k", type=int, default=20, help="размер портфеля (число процессоров)")
    ap.add_argument("--refresh", action="store_true", help="перечитать логи (иначе кэш times_cache.csv)")
    ap.add_argument("--min-n", type=int, default=10, help="минимальное число вершин задач в анализе")
    ap.add_argument("--max-n", type=int, default=15, help="максимальное число вершин задач в анализе")
    ap.add_argument("--tag", default="", help="суффикс имён выходных файлов (portfolio_20_<tag>.csv, report_<tag>.txt, ...), чтобы не перезаписывать основной результат")
    ap.add_argument("--portfolio-file", default=None, help="оценить уже выбранный портфель (csv: rank,combo,sort), не выбирая заново")
    ap.add_argument("--bad-ratio", type=float, default=2.0, help="порог \"плохого случая\": min портфеля / min всех")
    ap.add_argument("--count-limit", action="store_true", help="остановленные по лимиту считать завершёнными")
    ap.add_argument("--random-trials", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    base = Path(a.base) if Path(a.base).is_absolute() else ROOT / a.base
    out = base / "portfolio_selection"
    plots = base / "plots" / "portfolio_selection"
    out.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    data = load(base, a.refresh)
    eval_mode = a.portfolio_file is not None
    sfx = ("_eval" if eval_mode else "") + (f"_{a.tag}" if a.tag else "")

    by_task = defaultdict(dict)
    for (g, c, s), (kind, t, pb) in data.items():
        by_task[g][(c, s)] = (kind, t)
    tasks, mat, skipped = [], [], Counter()
    for g in sorted(by_task, key=lambda x: (graph_n(x), x)):
        if not (a.min_n <= graph_n(g) <= a.max_n):
            continue
        d = by_task[g]
        if any(v not in d for v in ORDER):
            skipped["неполная (меньше 64 логов)"] += 1
            continue
        row = []
        for v in ORDER:
            kind, t = d[v]
            ok = kind in ("ok", "inf") or (a.count_limit and kind == "lim")
            row.append(max(t, MIN_T) if ok else np.inf)
        if not np.isfinite(min(row)):
            skipped["ни одно не завершилось"] += 1
            continue
        tasks.append(g)
        mat.append(row)
    if not tasks:
        raise SystemExit("нет задач с полным набором из 64 логов в заданном диапазоне N")
    T = np.array(mat)
    best = T.min(axis=1)
    L = np.log(T / best[:, None])
    Ns = np.array([graph_n(g) for g in tasks])
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"Задач в анализе: {len(tasks)} (N от {Ns.min()} до {Ns.max()}, фильтр {a.min_n}..{a.max_n}), упорядочений: {len(ORDER)}")
    say(f"Пропущено: {dict(skipped)}; число разных графов (класс,N,буфер): {len(set(group_of(g) for g in tasks))}")
    nunf = int(np.sum(~np.isfinite(T)))
    if nunf:
        say(f"Незавершённых запусков (время = ∞): {nunf}")

    # ---------- статистика по упорядочениям
    say("\n=== Упорядочения по среднему замедлению (GM = геометрическое среднее time/лучшее по задаче) ===")
    Lf = np.where(np.isfinite(L), L, 50.0)
    gm = np.exp(Lf.mean(axis=0))
    wins = np.sum(L <= np.log(1.05), axis=0)
    first = np.sum(L <= 1e-12, axis=0)
    idx = np.argsort(gm)
    say(f"{'#':>3} {'упорядочение':<26} {'GM':>8} {'побед(≤5%)':>11} {'строго лучшее':>13}")
    for rnk, i in enumerate(idx[:25], 1):
        say(f"{rnk:>3} {vlabel(ORDER[i]) + ' ' + ORDER[i][0][4:]:<26} {gm[i]:>8.2f} {wins[i]:>11} {first[i]:>13}")
    say("  ...")
    for i in idx[-5:]:
        say(f"    {vlabel(ORDER[i]) + ' ' + ORDER[i][0][4:]:<26} {gm[i]:>8.2f} {wins[i]:>11} {first[i]:>13}")
    by_combo = defaultdict(list)
    for i, v in enumerate(ORDER):
        by_combo[v[0]].append(gm[i])
    say("средний GM по комбинациям: " + ", ".join(f"{c[4:]}: {np.exp(np.mean(np.log(v))):.2f}" for c, v in sorted(by_combo.items())))

    # ---------- портфель
    K = a.k
    rng = np.random.default_rng(a.seed)
    base10 = list(range(10))
    if eval_mode:
        S = load_portfolio(a.portfolio_file)
        K = len(S)
        say(f"\n=== Оценка ЗАДАННОГО портфеля из {K} упорядочений ({a.portfolio_file}) на этих задачах ===")
        say(f"{'портфель':12s}: " + fmt(stats_line(port_ratio(L, S))))
    else:
        methods = {"greedy": lambda Ltr: greedy_select(Ltr, K), "top-geo": lambda Ltr: rank_select(Ltr, K, "geo"),
                   "top-wins": lambda Ltr: rank_select(Ltr, K, "wins")}
        sel_all = {name: f(L) for name, f in methods.items()}
        say(f"\n=== Потери портфеля из {K}: min по портфелю / лучшее из 64 (портфель выбран по этим же задачам) ===")
        for name, Sx in sel_all.items():
            say(f"{name:9s}: " + fmt(stats_line(port_ratio(L, Sx))))
        S = sel_all["greedy"]
    say(f"{'исходные 10':12s}: " + fmt(stats_line(port_ratio(L, base10))))
    rnd = [port_ratio(L, list(rng.choice(len(ORDER), K, replace=False))) for _ in range(a.random_trials)]
    say(f"{'случайные':12s}: " + fmt(stats_line(np.concatenate(rnd))) + f"  (по {a.random_trials} случайным наборам из {K})")

    say(f"\n=== Портфель из {K}{'' if eval_mode else ' (greedy)'}, порядок {'в файле' if eval_mode else 'добавления'} ===")
    cur = np.full(len(tasks), np.inf)
    rows = []
    for j, i in enumerate(S, 1):
        newly = np.sum(L[:, i] < cur - 1e-12)
        cur = np.minimum(cur, L[:, i])
        say(f"{j:>2}. {vlabel(ORDER[i]):<22} комбинация {ORDER[i][0][4:]:<11} улучшает {newly:>3} задач; "
            f"GM портфеля {np.exp(np.mean(np.minimum(cur, 50))):.3f}x")
        rows.append((j, ORDER[i][0], ORDER[i][1]))
    if not eval_mode:
        with open(out / f"portfolio_{K}{sfx}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "combo", "sort"])
            w.writerows(rows)
    comp = Counter(ORDER[i][0][4:] for i in S)
    say("состав по комбинациям: " + ", ".join(f"{c}: {n}" for c, n in comp.items()))
    sorts_in = Counter("rand" if ORDER[i][1].startswith("rand") else ORDER[i][1] for i in S)
    say("состав по порядкам: " + ", ".join(f"{c}: {n}" for c, n in sorts_in.items()))

    # ---------- кривая по размеру портфеля (жадный порядок на этих задачах)
    ks = list(range(1, len(ORDER) + 1))
    Sfull = greedy_select(L, len(ORDER))
    curve = [float(np.exp(np.mean(port_ratio(L, Sfull[:k])))) for k in ks]
    say("\nGM потерь vs размер портфеля (жадный выбор): " + "; ".join(
        f"k={k}: {curve[k - 1]:.2f}" for k in (1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 64)))

    r_fin = np.exp(port_ratio(L, S))
    plot_task_heatmap(tasks, r_fin, K, plots / f"task_heatmap_K{K}{sfx}.png")

    # ---------- плохие случаи
    bad = np.where(r_fin > a.bad_ratio)[0]
    say(f"\n=== Плохие случаи: min по портфелю хуже лучшего из 64 более чем в {a.bad_ratio:g} раз: {len(bad)} из {len(tasks)} ===")
    bad = bad[np.argsort(-r_fin[bad])]
    brows = []
    for t in bad:
        bi = int(np.argmin(T[t]))
        pm = S[int(np.argmin(T[t, S]))]
        say(f"  {tasks[t]:<30} N={Ns[t]:<3} лучшее из 64: {vlabel(ORDER[bi])} {ORDER[bi][0][4:]} {T[t, bi]:.1f} с | "
            f"в портфеле лучшее: {vlabel(ORDER[pm])} {T[t, pm]:.1f} с | ×{r_fin[t]:.1f}")
        brows.append([tasks[t], Ns[t], vlabel(ORDER[bi]), ORDER[bi][0], T[t, bi], vlabel(ORDER[pm]), T[t, pm], r_fin[t]])
    with open(out / f"bad_cases{sfx}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "N", "best64", "best64_combo", "best64_time", "portfolio_best", "portfolio_time", "ratio"])
        w.writerows(brows)
    if len(bad):
        cls = Counter(re.match(r"[a-z]+", tasks[t]).group(0) for t in bad)
        tot = Counter(re.match(r"[a-z]+", g).group(0) for g in tasks)
        say("  распределение по классам: " + ", ".join(f"{c}: {cls.get(c, 0)}/{tot[c]}" for c in tot))
        nn = Counter(int(Ns[t]) for t in bad)
        say("  по N: " + ", ".join(f"N={n}: {nn.get(n, 0)}/{int(np.sum(Ns == n))}" for n in sorted(set(Ns))))

    # ---------- экономия по времени
    tp = T[:, S].min(axis=1)
    t10 = T[:, base10].min(axis=1)
    say(f"\n=== Суммарное время (параллельный запуск, ждём первое завершение) ===")
    say(f"сумма лучших из 64: {best.sum():.0f} с; сумма лучших из портфеля {K}: {tp.sum():.0f} с (×{tp.sum() / best.sum():.2f}); "
        f"сумма лучших из исходных 10: {t10.sum():.0f} с (×{t10.sum() / best.sum():.2f})")

    # ---------- графики
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(ks, curve)
    ax.axvline(K, color="gray", ls="--", lw=0.8)
    ax.axhline(1, color="k", lw=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("Размер портфеля (число упорядочений, запущенных параллельно)")
    ax.set_ylabel("GM потерь: min по портфелю / лучшее из 64")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(plots / f"loss_vs_size{sfx}.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    curves = {f"портфель из {K}": port_ratio(L, S), "исходные 10": port_ratio(L, base10),
              "случайные наборы": np.concatenate(rnd)}
    if not eval_mode:
        curves["top-geo"] = port_ratio(L, sel_all["top-geo"])
    for name, r in curves.items():
        xs = np.sort(np.exp(r))
        ax.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", label=name,
                color="gray" if name.startswith("исход") else None, ls="--" if name.startswith("исход") else "-")
    ax.set_xscale("log")
    ax.set_xlabel(f"min по портфелю / лучшее из 64 (во сколько раз хуже)")
    ax.set_ylabel("доля задач")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots / f"ratio_ecdf{sfx}.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(12, 0.3 * len(ORDER)), 6))
    colors = {"new_no_tr_no_tb": "#a8c4ff", "new_tr_no_tb": "#ffd08a", "new_no_tr_tb": "#8fd9a8", "new_tr_tb": "#e9a3d6"}
    order_idx = list(np.argsort(gm))
    for pos, i in enumerate(order_idx):
        ax.bar(pos, gm[i], color=colors[ORDER[i][0]], edgecolor="black" if i in S else "none", linewidth=2.0 if i in S else 0)
    ax.set_xticks(range(len(order_idx)))
    ax.set_xticklabels([vlabel(ORDER[i]) for i in order_idx], rotation=90, fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("GM замедления (время / лучшее по задаче)")
    ax.set_title(f"Упорядочения по среднему замедлению; чёрный контур - вошедшие в портфель из {K}")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()], labels=[k[4:] for k in colors],
              loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(plots / f"variants_ranking{sfx}.png", dpi=140)
    plt.close(fig)

    (out / f"report{sfx}.txt").write_text("\n".join(lines))
    print(f"\nОтчёт: {out / f'report{sfx}.txt'}; графики: {plots}")


if __name__ == "__main__":
    main()
