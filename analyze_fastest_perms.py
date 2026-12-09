#!/usr/bin/env python3
"""Какие из 32 упорядочений чаще всего оказываются среди самых быстрых?

Данные: логи SCIP. Для каждой пары (задача, конфигурация) известны времена 32 перестановок (5 структурных, 11 прежних
сидов, 16 новых сидов). "Образец" = (задача, конфигурация). По умолчанию конфигурации "без tr, tb" и "tr, tb", а задачи -
множество h4_pm_grid (144 задачи); можно взять и всю папку набора (--base experiments/claude_mix_2 --min-n 10 --max-n 15).

Категория "самые быстрые и примыкающие" (в каждом образце):
  A (основная): все перестановки со временем <= (1 + --tol) x лучшее время образца (по умолчанию 10%);
  B: --top самых быстрых по рангу (по умолчанию 3).
Для каждой перестановки считается доля образцов, где она в категории, и сравнивается с ожиданием, если бы перестановки
были равноценны (ожидание = средний размер категории / 32). Значимость - перестановочный тест: внутри каждого образца
случайно перемешиваются метки перестановок (размер категории сохраняется), так получается распределение доли попаданий
и порог для МАКСИМУМА/МИНИМУМА по 32 перестановкам (поправка на множественное сравнение).

ВАЖНО: прежние 16 перестановок (5 структурных + 11 сидов) и новые 16 сидов считались в РАЗНЫЕ дни (разница около месяца),
и у них обнаруживается систематический сдвиг времени (новые в среднем медленнее). Прямое сравнение "прежние против новых"
поэтому ненадёжно. Скрипт (1) оценивает этот сдвиг, (2) считает всё ВНУТРИ каждого пакета (16 прежних, 16 новых), где
условия одинаковы, и (3) для объединения всех 32 делит времена новых на оцененный коэффициент сдвига.

Дополнительно:
  * "подъём" (lift) по группам: структурные / прежние сиды / новые сиды (доля попаданий группы / доля группы в наборе);
  * подъёмы по срезам (класс, буфер, N, значение P, значение M): отдельные структурные порядки и группы;
  * воспроизводимость: средний коэффициент ранговой корреляции Спирмена времён 32 перестановок между образцами одной
    задачи в разных конфигурациях, между задачами одного графа (разные P,M) и между задачами разных графов.
    Если корреляция заметна только внутри одной задачи, значит "хорошие" перестановки свои у каждой задачи, универсального
    лучшего порядка нет.

Выходные файлы (<set-dir>/analysis/): report.txt, perm_stats.csv, perm_hit_rate.png, perm_hit_heatmap.png, perm_correlation.png.

Примеры:
  python3 analyze_fastest_perms.py
  python3 analyze_fastest_perms.py --tol 0.05 --top 5
  python3 analyze_fastest_perms.py --base experiments/claude_mix_2 --min-n 10 --max-n 15 --configs no_tr_tb,tr_tb,tr_no_tb,no_tr_no_tb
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

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analyze_portfolio import load, graph_n  # noqa: E402
from run_scip_queue64 import variants_order  # noqa: E402

SORTS = []
for _c, _s in variants_order("tb-first", 1, "legacy", "all"):
    if _s not in SORTS:
        SORTS.append(_s)
OLD_SEEDS = {2, 5, 7, 11, 12, 21, 42, 67, 99, 256, 993}
GROUP = ["структурные" if s in SORTS[:5] else ("прежние сиды" if int(s[4:]) in OLD_SEEDS else "новые сиды") for s in SORTS]
GROUP_COLOR = {"структурные": "#e67e22", "прежние сиды": "#5b8def", "новые сиды": "#8e44ad"}
CFG_LABEL = {"no_tr_tb": "без tr, tb", "tr_tb": "tr, tb", "tr_no_tb": "tr, без tb", "no_tr_no_tb": "без tr, без tb"}
NAME = re.compile(r"^([a-z]+)(\d*)_(\d+)_(1|N_uniform)_(\d+)_(\d+)$")
MIN_T = 0.01


def rank_avg(x):
    """средние ранги (1..n), ничьи делят ранг поровну"""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ranks


def spearman(a, b):
    ra, rb = rank_avg(a), rank_avg(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d else np.nan


def get_tasks(setdir, base_data):
    """-> {задача: (класс, N, буфер, P, M)}, ранги P, M внутри базового графа"""
    if (setdir / "tasks.csv").is_file():
        names = [r["graph"] for r in csv.DictReader(open(setdir / "tasks.csv"))]
    else:
        names = sorted({g for (g, c, s) in base_data})
    info = {}
    for g in names:
        m = NAME.match(g)
        if m:
            info[g] = (m.group(1), int(m.group(3)), m.group(4), int(m.group(5)), int(m.group(6)))
    pv, mv = defaultdict(set), defaultdict(set)
    for g, (cls, n, buf, P, M) in info.items():
        pv[(cls, n, buf)].add(P)
        mv[(cls, n, buf)].add(M)
    ranks = {g: (sorted(pv[(c, n, b)]).index(P) + 1, sorted(mv[(c, n, b)]).index(M) + 1) for g, (c, n, b, P, M) in info.items()}
    return info, ranks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="experiments/hypotheses/h4_pm_grid", help="папка с logs/ (и tasks.csv для множества)")
    ap.add_argument("--configs", default="no_tr_tb,tr_tb", help="конфигурации через запятую: no_tr_tb, tr_tb, tr_no_tb, no_tr_no_tb")
    ap.add_argument("--tol", type=float, default=0.10, help="категория A: время <= (1+tol) x лучшее")
    ap.add_argument("--top", type=int, default=3, help="категория B: столько самых быстрых")
    ap.add_argument("--min-n", type=int, default=0)
    ap.add_argument("--max-n", type=int, default=10 ** 9)
    ap.add_argument("--shuffles", type=int, default=3000)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    base = Path(a.base) if Path(a.base).is_absolute() else ROOT / a.base
    out = base / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    cfgs = [c for c in a.configs.split(",") if c]
    data = load(base, a.refresh)
    info, ranks = get_tasks(base, data)
    combo_of = {}
    present = {c for (_, c, _) in data}
    for c in cfgs:
        for sfx in ("", "_no_lb"):
            if f"new_{c}{sfx}" in present:
                combo_of[c] = f"new_{c}{sfx}"
                break
        else:
            raise SystemExit(f"нет логов конфигурации {c}")

    samples = []   # (задача, конфигурация, вектор времён [32])
    skipped = 0
    for g, (cls, n, buf, P, M) in sorted(info.items(), key=lambda kv: (graph_n(kv[0]), kv[0])):
        if not (a.min_n <= n <= a.max_n):
            continue
        for c in cfgs:
            row = []
            for s in SORTS:
                v = data.get((g, combo_of[c], s))
                row.append(max(v[1], MIN_T) if v and v[0] in ("ok", "inf") else np.nan)
            if np.isnan(row).any():
                skipped += 1
                continue
            samples.append((g, c, np.array(row)))
    S = len(samples)
    if S == 0:
        raise SystemExit("нет полных образцов (нужны все 32 перестановки)")
    T = np.array([s[2] for s in samples])                 # [образцы, 32]
    cfg_of = np.array([s[1] for s in samples])
    idx_old = [i for i in range(32) if GROUP[i] != "новые сиды"]
    idx_new = [i for i in range(32) if GROUP[i] == "новые сиды"]
    idx_oldrand = [i for i in range(32) if GROUP[i] == "прежние сиды"]
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    tasks_n = len({s[0] for s in samples})
    say(f"Образцов (задача × конфигурация): {S}; задач: {tasks_n}; конфигураций: {cfgs}; пропущено неполных: {skipped}")
    say(f"Категория A: время ≤ {1 + a.tol:.2f} × лучшее в образце; категория B: {a.top} самых быстрых по рангу\n")
    rng = np.random.default_rng(a.seed)

    # ---------- 1. сдвиг между пакетами
    ratio = np.log(np.median(T[:, idx_new], axis=1) / np.median(T[:, idx_oldrand], axis=1))
    kappa = {c: float(np.exp(np.median(ratio[cfg_of == c]))) for c in cfgs}
    say("=== 1. Сдвиг времени между пакетами (медиана новых 16 сидов / медиана прежних 11 сидов в образце) ===")
    say(f"  по всем образцам: медианное отношение ×{np.exp(np.median(ratio)):.3f}; доля образцов, где новые медленнее: {100 * np.mean(ratio > 0):.0f}%")
    for c in cfgs:
        say(f"  {CFG_LABEL[c]}: ×{kappa[c]:.3f}")
    tbest = T.min(axis=1)
    for lo, hi in ((0, 5), (5, 30), (30, 200), (200, 1e12)):
        m = (tbest >= lo) & (tbest < hi)
        if m.sum():
            say(f"  лучшее время образца {lo}-{hi if hi < 1e11 else '∞'} с: образцов {int(m.sum())}, отношение ×{np.exp(np.median(ratio[m])):.3f}")
    say("  Если бы все 27 сидов были равноценны и условия одинаковы, отношение было бы ≈1. Сдвиг означает, что новый пакет считался"
        "\n  в других условиях (нагрузка машины и т.п.): сравнивать пакеты напрямую нельзя.\n")
    Tc = T.copy()
    for c in cfgs:
        m = cfg_of == c
        Tc[np.ix_(m, idx_new)] = T[np.ix_(m, idx_new)] / kappa[c]

    def hits(Tm, tol, top):
        best = Tm.min(axis=1, keepdims=True)
        HA = Tm <= best * (1 + tol)
        rk = np.argsort(np.argsort(Tm, axis=1, kind="stable"), axis=1)
        return HA, rk < top

    def analyze(title, Tm, perm_idx, groups_to_report):
        """Tm [образцы, k]; perm_idx - номера перестановок в SORTS (для подписей)."""
        k = Tm.shape[1]
        HA, HB = hits(Tm, a.tol, a.top)
        say(f"=== {title}: {k} перестановок, образцов {S}; категория A в среднем {HA.sum(1).mean():.2f} перестановок на образец ===")
        res = {}
        for name, H in (("A", HA), ("B", HB)):
            exp = H.sum(1).mean() / k
            mx, mn = [], []
            for _ in range(a.shuffles):
                f = rng.permuted(H, axis=1).mean(axis=0)
                mx.append(f.max()); mn.append(f.min())
            hi, lo = np.quantile(mx, 0.975), np.quantile(mn, 0.025)
            res[name] = (H, hi, lo, exp)
            say(f"  Категория {name}: ожидание при равноценных {100 * exp:.1f}%; интервал по максимуму/минимуму из {k}: {100 * lo:.1f}%..{100 * hi:.1f}%")
            if name == "A":
                freq = H.mean(axis=0)
                for rnk, j in enumerate(np.argsort(-freq), 1):
                    i = perm_idx[j]
                    per = "  ".join(f"{CFG_LABEL[c]}: {100 * H[cfg_of == c, j].mean():.0f}%" for c in cfgs)
                    flag = " ▲" if freq[j] > hi else (" ▼" if freq[j] < lo else "")
                    say(f"    {rnk:>2} {SORTS[i]:<14} {GROUP[i]:<13} {int(H[:, j].sum()):>4} {100 * freq[j]:>5.1f}%{flag}   {per}")
                    csv_rows.append([title, SORTS[i], GROUP[i], int(H[:, j].sum()), f"{freq[j]:.4f}", f"{exp:.4f}"])
        say("    (▲/▼ - значимо чаще/реже ожидаемого с поправкой на множественное сравнение)")
        for name in (("A", "B") if len(groups_to_report) > 1 else ()):
            H = res[name][0]
            tot = H.sum()
            parts = []
            for g in groups_to_report:
                jj = [j for j, i in enumerate(perm_idx) if GROUP[i] == g]
                if not jj:
                    continue
                lift = (H[:, jj].sum() / tot) / (len(jj) / k)
                nul = np.array([(rng.permuted(H, axis=1)[:, jj].sum() / tot) / (len(jj) / k) for _ in range(300)])
                lo, hi = np.quantile(nul, [0.025, 0.975])
                parts.append(f"{g} ({len(jj)}): ×{lift:.2f} [{lo:.2f}-{hi:.2f}]" + (" ЗНАЧИМО" if lift < lo or lift > hi else ""))
            say(f"    подъём по группам, категория {name} (×1 - как ожидалось; в скобках 95% интервал при равноценности): " + "; ".join(parts))
        wins = np.zeros(k)
        for r in range(Tm.shape[0]):
            wins[np.argmin(Tm[r])] += 1
        say("    чаще всего строго самые быстрые: " + ", ".join(f"{SORTS[perm_idx[j]]} ({int(wins[j])})" for j in np.argsort(-wins)[:6] if wins[j] > 0)
            + f"  (ожидание {S / k:.1f})\n")
        return res

    csv_rows = []
    res_old = analyze("2. ВНУТРИ прежнего пакета (5 структурных + 11 сидов)", T[:, idx_old], idx_old, ["структурные", "прежние сиды"])
    res_new = analyze("3. ВНУТРИ нового пакета (16 новых сидов)", T[:, idx_new], idx_new, ["новые сиды"])
    res_all = analyze("4. ВСЕ 32, после выравнивания пакетов (новые поделены на коэффициент сдвига)", Tc, list(range(32)),
                      ["структурные", "прежние сиды", "новые сиды"])
    HA_ = res_all["A"][0]
    exp = res_all["A"][3]

    # ---------- срезы (по объединённым 32 после выравнивания)
    strata = {"класс": lambda g: info[g][0], "буфер": lambda g: info[g][2], "N": lambda g: info[g][1],
              "ранг P": lambda g: ranks[g][0], "ранг M": lambda g: ranks[g][1]}
    say("=== 5. Структурные порядки по срезам (внутри прежнего пакета, категория A) ===")
    HAo = res_old["A"][0]
    expo = res_old["A"][3]
    say(f"  доля образцов, где порядок в категории A (ожидание {100 * expo:.0f}%); образцов в срезе в скобках:")
    for j in range(5):
        parts = []
        for sname in ("класс", "буфер", "ранг P", "ранг M"):
            fn = strata[sname]
            for v in sorted({fn(s[0]) for s in samples}):
                rows = [r for r, s in enumerate(samples) if fn(s[0]) == v]
                parts.append(f"{sname[:6]} {v}: {100 * HAo[rows, j].mean():.0f}%")
        say(f"  {SORTS[idx_old[j]]:<14} " + ", ".join(parts))
    say("  Подъём группы \"структурные\" по срезам внутри прежнего пакета (×1 - как ожидалось):")
    tot_by = {}
    for sname, fn in strata.items():
        parts = []
        for v in sorted({fn(s[0]) for s in samples}):
            rows = [r for r, s in enumerate(samples) if fn(s[0]) == v]
            Hs = HAo[rows]
            lift = (Hs[:, :5].sum() / Hs.sum()) / (5 / 16)
            parts.append(f"{v}: ×{lift:.2f}")
        say(f"    {sname:<7} " + ", ".join(parts))
    say("")

    # ---------- воспроизводимость внутри пакетов
    say("=== 6. Воспроизводимость: средний ρ Спирмена времён перестановок ВНУТРИ пакета (так общий сдвиг пакета не влияет) ===")
    idx = defaultdict(list)
    for r, (g, c, _) in enumerate(samples):
        idx[(g, c)].append(r)
    base_of = {g: info[g][:3] for g in info}
    corr_data = []
    for pname, pidx in (("прежний пакет (16)", idx_old), ("новый пакет (16 сидов)", idx_new)):
        same_task, same_graph, other_graph = [], [], []
        if len(cfgs) > 1:
            for g in {k[0] for k in idx}:
                for c1 in range(len(cfgs)):
                    for c2 in range(c1 + 1, len(cfgs)):
                        if (g, cfgs[c1]) in idx and (g, cfgs[c2]) in idx:
                            same_task.append(spearman(T[idx[(g, cfgs[c1])][0]][pidx], T[idx[(g, cfgs[c2])][0]][pidx]))
        for c in cfgs:
            tl = sorted(g for (g, cc) in idx if cc == c)
            for x in range(len(tl)):
                for y in range(x + 1, len(tl)):
                    v = spearman(T[idx[(tl[x], c)][0]][pidx], T[idx[(tl[y], c)][0]][pidx])
                    (same_graph if base_of[tl[x]] == base_of[tl[y]] else other_graph).append(v)
        say(f"  {pname}:")
        for nm, arr in (("одна задача, разные конфигурации", same_task), ("один граф, разные (P,M)", same_graph),
                        ("разные графы", other_graph)):
            arr = np.array([v for v in arr if np.isfinite(v)])
            say(f"    {nm:<36}: ρ = {arr.mean():+.3f}  (пар: {len(arr)}; медиана {np.median(arr):+.3f}, 90% интервал {np.quantile(arr, 0.05):+.2f}..{np.quantile(arr, 0.95):+.2f})")
            corr_data.append((pname, nm, arr))
    say("  (ρ≈0 - порядок перестановок у разных образцов не связан, т.е. универсально лучших нет; положительное - есть общие хорошие/плохие)\n")

    # ---------- устойчивость рейтинга: split-half по базовым графам
    say("=== 7. Устойчивость рейтинга перестановок: ρ Спирмена между долями попаданий (категория A) на двух случайных половинах графов ===")
    gb = sorted({base_of[s[0]] for s in samples})
    rows_by_g = {kb: [r for r, s in enumerate(samples) if base_of[s[0]] == kb] for kb in gb}
    for pname, res_p in (("прежний пакет (16)", res_old), ("новый пакет (16 сидов)", res_new)):
        H = res_p["A"][0]
        rhos = []
        for _ in range(1000):
            perm = rng.permutation(len(gb))
            h1 = [r for kb in np.array(gb, dtype=object)[perm[:len(gb) // 2]] for r in rows_by_g[tuple(kb)]]
            h2 = [r for kb in np.array(gb, dtype=object)[perm[len(gb) // 2:]] for r in rows_by_g[tuple(kb)]]
            rhos.append(spearman(H[h1].mean(axis=0), H[h2].mean(axis=0)))
        rhos = np.array([x for x in rhos if np.isfinite(x)])
        say(f"  {pname}: средний ρ между половинами = {rhos.mean():+.3f} (95% интервал {np.quantile(rhos, 0.025):+.2f}..{np.quantile(rhos, 0.975):+.2f}); "
            f"доля разбиений с ρ>0.5: {100 * np.mean(rhos > 0.5):.0f}%")
    say("  (если у перестановок есть устойчивое качество, ρ между половинами близок к 1; ≈0 - рейтинг определяется шумом)\n")

    with open(out / "perm_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["analysis", "perm", "group", "hits_A", "rate_A", "expected_rate"])
        w.writerows(csv_rows)

    # ---------- графики
    from matplotlib.patches import Patch
    def bars(ax, res, perm_idx, ttl):
        H, hi, lo, ex = res["A"]
        fr = H.mean(axis=0)
        ax.bar(range(len(perm_idx)), 100 * fr, color=[GROUP_COLOR[GROUP[i]] for i in perm_idx], edgecolor="k", linewidth=0.4, zorder=3)
        ax.axhline(100 * ex, color="k", lw=1.2)
        ax.axhspan(100 * lo, 100 * hi, color="#999", alpha=0.25)
        ax.set_xticks(range(len(perm_idx)))
        ax.set_xticklabels([SORTS[i] for i in perm_idx], rotation=90, fontsize=8)
        ax.set_ylabel("% образцов в категории A")
        ax.set_title(ttl, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    handles = [Patch(color=c, label=g) for g, c in GROUP_COLOR.items()] + [plt.Line2D([], [], color="k", label="ожидание при равноценных"),
                                                                           Patch(color="#999", alpha=0.25, label="95% интервал при равноценности")]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [16, 16]})
    bars(axes[0], res_old, idx_old, "прежний пакет: 5 структурных + 11 сидов (доля среди 16)")
    bars(axes[1], res_new, idx_new, "новый пакет: 16 новых сидов (доля среди 16)")
    axes[0].legend(handles=handles, fontsize=8, loc="upper right")
    fig.suptitle(f"Как часто перестановка среди самых быстрых (≤ {1 + a.tol:.2f} × лучшее в пакете); образцов: {S}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "perm_hit_rate.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 5.5))
    bars(ax, res_all, list(range(32)), f"все 32 после выравнивания пакетов (новые поделены на ×{np.mean(list(kappa.values())):.2f})")
    ax.legend(handles=handles, fontsize=8, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "perm_hit_rate_pooled.png", dpi=120)
    plt.close(fig)

    keys_b = sorted({base_of[s[0]] for s in samples}, key=lambda k: (k[0], k[1], k[2]))
    Z = np.full((32, len(keys_b)), np.nan)
    for j, kb in enumerate(keys_b):
        rows = [r for r, s in enumerate(samples) if base_of[s[0]] == kb]
        Z[:, j] = HA_[rows].mean(axis=0)
    fig, ax = plt.subplots(figsize=(max(9, 0.55 * len(keys_b) + 4), 10))
    im = ax.imshow(Z, aspect="auto", cmap="YlOrRd", vmin=0, vmax=max(0.5, np.nanmax(Z)))
    ax.set_xticks(range(len(keys_b)))
    ax.set_xticklabels([f"{c} N={n}\nбуфер {b}" for c, n, b in keys_b], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(32))
    ax.set_yticklabels(SORTS, fontsize=8)
    for t, g in zip(ax.get_yticklabels(), GROUP):
        t.set_color(GROUP_COLOR[g])
    for j in range(Z.shape[1]):
        for i in range(32):
            if Z[i, j] >= 0.3:
                ax.text(j, i, f"{100 * Z[i, j]:.0f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, ax=ax, fraction=0.03, label="доля образцов графа, где перестановка в категории A (после выравнивания)")
    ax.set_title("Какие перестановки быстрые на каких графах (в клетке % ≥ 30)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "perm_hit_heatmap.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    data_b, labs, cols = [], [], []
    for pname, nm, arr in corr_data:
        data_b.append(arr)
        labs.append(("прежн. " if pname.startswith("прежн") else "новый ") + {"одна задача, разные конфигурации": "одна задача,\nразные конфиг.",
                                                                         "один граф, разные (P,M)": "один граф,\nразные (P,M)",
                                                                         "разные графы": "разные\nграфы"}[nm])
        cols.append("#a8c4ff" if pname.startswith("прежн") else "#d7b8ee")
    bp = ax.boxplot(data_b, tick_labels=labs, showmeans=True, patch_artist=True)
    for p_, c_ in zip(bp["boxes"], cols):
        p_.set_facecolor(c_)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("коэффициент Спирмена времён 16 перестановок")
    ax.set_title("Воспроизводимость порядка перестановок внутри пакета (ρ≈0 - нет общих лучших перестановок)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "perm_correlation.png", dpi=120)
    plt.close(fig)

    (out / "report.txt").write_text("\n".join(lines))
    print(f"\nОтчёт и графики: {out}")


if __name__ == "__main__":
    main()
