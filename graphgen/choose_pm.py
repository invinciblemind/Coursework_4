#!/usr/bin/env python3
"""Подбор сетки (P, M) для графов в новом формате (prog_id prog_time w: детей, ...).

P  : max_P_real - макс. число одновременно выполняемых работ без ограничения памяти
     (--p-source asap: пик параллелизма жадного расписания на неограниченных P и M, как в
     finding_M_and_P.py; width: ширина графа, макс. антицепь). Сетка как в курсовой:
       max_P_real >= 50: [4, (4+P)//2, P];  иначе [2, (2+P)//2, P].
M_min : наименьший M, при котором расписание существует = минимум по топологическим
     порядкам пика памяти ПОСЛЕДОВАТЕЛЬНОГО выполнения (последовательное расписание есть при
     любом P; любое параллельное расписание не лучше, т.к. его последовательная сериализация
     держит не больше памяти). Точный поиск (Дейкстра по минимаксу, лимит состояний/времени),
     иначе - верхняя оценка эвристикой (значение допустимо, возможно чуть завышено).
M_max : порог насыщения: наименьший M (двоичный поиск), при котором жадное расписание на P_max
     процессорах укладывается в (1+tol) от своей же длины на неограниченной памяти; дальше память
     бесполезна. Верхняя граница поиска - пик памяти расписания без ограничений.
M_mid : geo (по умолчанию) - среднее геометрическое (на проверке ЦЛП эффект роста M концентрируется
     у малых M, поэтому геометрическое ближе к "середине эффекта", чем арифметическое); knee - M, при котором длина жадного расписания сокращается ровно наполовину
     от M_min к M_max (эксперимент., жадный планировщик в тупиках на малых M неточен); arith - среднее арифметическое.
Все вычисления - миллисекунды (жадный планировщик на Python), без запуска ЦЛП.

Примеры:
  python3 choose_pm.py out/new_graphs/layered --csv pm_layered.csv
  python3 choose_pm.py out/new_graphs/layered --emit out/with_pm/layered     # <имя>_<P>_<M>.txt
  python3 choose_pm.py --validate-article-mix                                  # сравнение со старой сеткой
"""
import argparse
import csv
import heapq
import math
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import analyze_graphs as ag  # noqa: E402


# --------------------------------------------------------------- модель
class Inst:
    def __init__(self, g):
        self.g = g
        self.n = g.n
        self.dur = [g.dur[v] for v in range(g.n)]
        self.own = [sum(s for s, _ in g.bufs[v]) for v in range(g.n)]
        self.parents = [sorted(set(g.parents[v])) for v in range(g.n)]
        self.children = [sorted(set(g.children[v])) for v in range(g.n)]
        # буферы: (производитель, размер, маска потребителей)
        self.buffers = []
        for v in range(g.n):
            for s, ks in g.bufs[v]:
                self.buffers.append((v, s, sum(1 << k for k in set(ks))))
        self.consumed_by = [[] for _ in range(g.n)]  # v -> индексы буферов, потребляемых v
        for i, (_, _, cm) in enumerate(self.buffers):
            for k in range(g.n):
                if cm >> k & 1:
                    self.consumed_by[k].append(i)
        _, self.bl = ag.critical_path(g)  # bottom level (приоритет)
        self.total_work = sum(self.dur)


# ------------------------------------------------ M_min: последовательные порядки
def min_seq_peak(inst, ub, max_states=1_500_000, time_limit=6.0):
    """Минимаксный поиск по множествам выполненных работ. -> (значение, точно ли)."""
    n = inst.n
    full = (1 << n) - 1
    pmask = [sum(1 << p for p in inst.parents[v]) for v in range(n)]
    heap = [(0, 0, 0)]  # (пик, база памяти, множество)
    seen = set()
    t0 = time.time()
    while heap:
        peak, base, S = heapq.heappop(heap)
        if S in seen:
            continue
        seen.add(S)
        if S == full:
            return peak, True
        if len(seen) > max_states or time.time() - t0 > time_limit:
            return ub, False
        for v in range(n):
            if S >> v & 1 or pmask[v] & ~S:
                continue
            mem = base + inst.own[v]
            np_ = max(peak, mem)
            if np_ > ub:
                continue
            S2 = S | (1 << v)
            freed = sum(inst.buffers[i][1] for i in inst.consumed_by[v] if inst.buffers[i][2] & ~S2 == 0)
            heapq.heappush(heap, (np_, mem - freed, S2))
    return ub, False


# --------------------------------------------------------- жадный планировщик
def greedy(inst, P, M=None):
    """Список-планировщик (приоритет - bottom level) с лимитом памяти M (None - без лимита).
    -> (makespan, пик памяти, пик параллелизма) или None при тупике (не хватило памяти)."""
    n = inst.n
    remaining = [bin(cm).count("1") for _, _, cm in inst.buffers]
    ready = [(-inst.bl[v], v) for v in range(n) if not inst.parents[v]]
    heapq.heapify(ready)
    npar = [len(inst.parents[v]) for v in range(n)]
    running = []  # (конец, v)
    t, mem, peak, conc, maxconc, done = 0, 0, 0, 0, 0, 0
    while done < n:
        deferred = []
        while ready and conc < P:
            pr, v = heapq.heappop(ready)
            if M is not None and mem + inst.own[v] > M:
                deferred.append((pr, v))
                continue
            mem += inst.own[v]
            peak = max(peak, mem)
            conc += 1
            maxconc = max(maxconc, conc)
            heapq.heappush(running, (t + inst.dur[v], v))
        for item in deferred:
            heapq.heappush(ready, item)
        if not running:
            return None  # тупик
        t, v = heapq.heappop(running)
        finished = [v]
        while running and running[0][0] == t:
            finished.append(heapq.heappop(running)[1])
        for v in finished:
            conc -= 1
            done += 1
            for i in inst.consumed_by[v]:
                remaining[i] -= 1
                if remaining[i] == 0:
                    mem -= inst.buffers[i][1]
            for k in inst.children[v]:
                npar[k] -= 1
                if npar[k] == 0:
                    heapq.heappush(ready, (-inst.bl[k], k))
    return t, peak, maxconc


def saturation_memory(inst, P, m_lo, tol):
    """Наименьший M (двоичный поиск), при котором жадное расписание не хуже (1+tol)*C(inf)."""
    unl = greedy(inst, P, None)
    c_inf, hi = unl[0], unl[1]
    target = c_inf * (1 + tol)
    lo = m_lo
    r = greedy(inst, P, lo)
    if r is not None and r[0] <= target:
        return lo, c_inf
    while hi - lo > max(1, round(0.005 * hi)):
        mid = (lo + hi) // 2
        r = greedy(inst, P, mid)
        if r is not None and r[0] <= target:
            hi = mid
        else:
            lo = mid
    return hi, c_inf


def knee_memory(inst, P, m_min, m_max):
    """M, при котором жадная длина расписания сокращается наполовину между M_min и M_max."""
    pts = []
    ratio = (m_max / m_min) ** (1 / 20)
    for i in range(21):
        m = round(m_min * ratio ** i)
        r = greedy(inst, P, m)
        if r is not None:
            pts.append((m, r[0]))
    if len(pts) < 2:
        return None
    c_hi = max(c for _, c in pts)
    c_lo = min(c for _, c in pts)
    if c_hi - c_lo < 0.02 * c_lo:
        return None
    half = c_lo + (c_hi - c_lo) / 2
    for m, c in pts:
        if c <= half:
            return m
    return None


# ------------------------------------------------------------------- сетка
def choose(g, p_source="asap", mid_mode="geo", tol=0.01, exact_limit=1_500_000):
    inst = Inst(g)
    width = ag.max_antichain(g)
    unl = greedy(inst, max(g.n, 2), None)
    p_asap = unl[2]
    p_real = p_asap if p_source == "asap" else width
    PP = [4, (4 + p_real) // 2, p_real] if p_real >= 50 else [2, (2 + p_real) // 2, p_real]
    PP = sorted(set(PP))

    ub = ag.seq_min_peak(g, tries=300)
    m_min, exact = min_seq_peak(inst, ub, max_states=exact_limit)
    lb = ag.mem_lower_bound(g)

    p_top = PP[-1]
    m_max, c_inf = saturation_memory(inst, p_top, m_min, tol)
    m_max = max(m_max, m_min)
    if m_max - m_min < 2:
        m_max = m_min + 2
    if mid_mode == "geo":
        m_mid = round(math.sqrt(m_min * m_max))
    elif mid_mode == "arith":
        m_mid = (m_min + m_max) // 2
    else:
        m_mid = knee_memory(inst, p_top, m_min, m_max) or (m_min + m_max) // 2
        m_mid = min(max(m_mid, m_min + 1), m_max - 1)
    MM = [m_min, m_mid, m_max]
    grid = {}
    for p in PP:
        for m in MM:
            r = greedy(inst, p, m)
            grid[(p, m)] = r[0] if r else None
    sat = {p: saturation_memory(inst, p, m_min, tol)[0] for p in PP}
    return dict(n=g.n, width=width, p_asap=p_asap, p_real=p_real, PP=PP, MM=MM, m_min=m_min, m_min_exact=exact,
                lb=lb, seq_heur=ub, m_sat_by_p=sat, c_inf=c_inf, grid=grid,
                work=inst.total_work, cp=ag.critical_path(g)[0])


def report_line(name, r):
    gm = [[r["grid"][(p, m)] for m in r["MM"]] for p in r["PP"]]
    gm_s = " | ".join(" ".join("--" if c is None else str(c) for c in row) for row in gm)
    ex = "точн." if r["m_min_exact"] else "эвр."
    return (f"{name:28s} N={r['n']:>3} ширина={r['width']:>2} P_asap={r['p_asap']:>2} P={r['PP']} "
            f"M={r['MM']} (M_min {ex}, LB {r['lb']}, насыщ. по P {list(r['m_sat_by_p'].values())}) "
            f"makespan(P x M): {gm_s}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graphs", nargs="?", help="папка с графами в новом формате (*_1.txt, *_N_uniform.txt)")
    ap.add_argument("--p-source", choices=["asap", "width"], default="asap")
    ap.add_argument("--mid", choices=["knee", "arith", "geo"], default="geo")
    ap.add_argument("--tol", type=float, default=0.01, help="допуск насыщения по длине расписания")
    ap.add_argument("--csv")
    ap.add_argument("--emit", help="папка: записать копии графов <имя>_<P>_<M>.txt")
    ap.add_argument("--validate-article-mix", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="обработать не более N графов (для проверки)")
    a = ap.parse_args()

    if a.validate_article_mix:
        src = {}
        for p in sorted((ROOT / "article_mix").glob("*.txt")):
            m = re.match(r"^(.*)_(\d+)_(\d+)$", p.stem)
            src.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(3)), p))
        items = [(k, v[0][2], sorted({x[0] for x in v}), sorted({x[1] for x in v})) for k, v in sorted(src.items())]
    else:
        if not a.graphs:
            ap.error("укажите папку с графами")
        items = [(p.stem, p, None, None) for p in sorted(Path(a.graphs).glob("*.txt"))]
    if a.limit:
        items = items[:a.limit]

    rows = []
    t_all = time.time()
    for name, path, old_P, old_M in items:
        t0 = time.time()
        r = choose(ag.Graph(path), a.p_source, a.mid, a.tol)
        dt = time.time() - t0
        line = report_line(name, r) + f"  [{dt:.2f} с]"
        if old_P is not None:
            line += f"\n{'':28s} старая сетка: P={old_P} M={old_M}"
        print(line)
        rows.append((name, r, old_P, old_M))
        if a.emit:
            out = Path(a.emit)
            out.mkdir(parents=True, exist_ok=True)
            for p in r["PP"]:
                for m in r["MM"]:
                    shutil.copy(path, out / f"{name}_{p}_{m}.txt")
    print(f"\nГрафов: {len(rows)}, суммарное время подбора {time.time() - t_all:.1f} с")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["graph", "N", "width", "p_asap", "P1", "P2", "P3", "M_min", "M_mid", "M_max", "M_min_exact", "LB_mem",
                        "M_min_seq_heur", "old_P", "old_M"])
            for name, r, op, om in rows:
                P3 = (r["PP"] + [""] * 3)[:3]
                w.writerow([name, r["n"], r["width"], r["p_asap"], *P3, *r["MM"], r["m_min_exact"], r["lb"], r["seq_heur"],
                            op, om])


if __name__ == "__main__":
    main()
