#!/usr/bin/env python3
"""Проверка: все 64 упорядочения одной задачи дают одно и то же значение целевой функции.

По логам <base>/logs/<комбинация>/<задача>_<порядок>_input.log для КАЖДОЙ задачи:
  * запуски, решённые до оптимума ("problem is solved [optimal solution found]"), должны иметь одинаковое
    значение Primal Bound и Dual Bound (допуск --tol), а gap равен 0;
  * запуски "problem is solved [infeasible]" тоже считаются результатом: либо ВСЕ решённые infeasible,
    либо ни одного (смесь optimal и infeasible - ошибка, обычно признак неверного UB в tb или другого
    расхождения в модели);
  * остановленные по лимиту (time/memory limit) проверяются на согласованность с найденным оптимумом:
    Primal Bound >= оптимума, Dual Bound <= оптимума (иначе ошибка);
  * недописанные/отсутствующие логи считаются "неполными" (не ошибка; --require-complete делает их ошибкой);
  * --ref-base: дополнительно сравнивает оптимум с оптимумом из старого набора экспериментов
    (<ref-base>/logs/new_tr|new_no_tr/..., 5 исходных порядков), если он есть.

Код возврата 0, если нарушений нет, иначе 1. Сводка по задачам: --csv.

Примеры:
  python3 check_objectives.py
  python3 check_objectives.py --ref-base experiments/claude_mix --csv objectives.csv
  python3 check_objectives.py --graph layered_10_1_2_162 --verbose
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_scip_queue64 import variants_order  # noqa: E402

ORDER = variants_order("tb-first", 1)
NAME_RE = re.compile(r"^(.*?)_(?:default|reverse_tiers|tiers|up_right|down_left|rand\d+)_input\.log$")
NUM = r"([-+]?[0-9.]+(?:[eE][-+]?\d+)?|[-+]?inf(?:inity)?)"


def graph_n(g):
    parts = g.split("_")
    return int(parts[1]) if len(parts) > 2 and parts[1].isdigit() else 0


def parse_log(path):
    """-> dict(kind=ok|infeasible|limit|none, primal, dual, gap, status)"""
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return dict(kind="none", status="нет файла")
    st = re.findall(r"SCIP Status\s*:\s*(.*)", text)
    if not st:
        return dict(kind="none", status="нет статуса (недописан)")
    st = st[-1].strip()
    pb = re.findall(r"Primal Bound\s*:\s*" + NUM, text)
    db = re.findall(r"Dual Bound\s*:\s*" + NUM, text)
    gp = re.findall(r"Gap\s*:\s*" + NUM + r"\s*%", text)
    val = lambda xs: float(xs[-1].replace("infinity", "inf")) if xs else None  # noqa: E731
    d = dict(status=st, primal=val(pb), dual=val(db), gap=val(gp))
    if "optimal solution found" in st:
        d["kind"] = "ok"
    elif "infeasible" in st:
        d["kind"] = "infeasible"
    elif "limit reached" in st:
        d["kind"] = "limit"
    else:
        d["kind"] = "none"
    return d


def close(a, b, tol):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def check_task(base, g, tol, ref_base=None):
    errs, info = [], {}
    res = {v: parse_log(base / "logs" / v[0] / f"{g}_{v[1]}_input.log") for v in ORDER}
    ok = {v: r for v, r in res.items() if r["kind"] == "ok"}
    inf = {v: r for v, r in res.items() if r["kind"] == "infeasible"}
    lim = {v: r for v, r in res.items() if r["kind"] == "limit"}
    none = [v for v, r in res.items() if r["kind"] == "none"]
    info.update(n_ok=len(ok), n_inf=len(inf), n_lim=len(lim), n_none=len(none))
    if ok and inf:
        errs.append(f"смесь результатов: {len(ok)} optimal и {len(inf)} infeasible")
    opt = None
    if ok:
        vals = sorted((r["primal"], v) for v, r in ok.items())
        lo, hi = vals[0][0], vals[-1][0]
        info.update(opt_min=lo, opt_max=hi)
        if not close(lo, hi, tol):
            errs.append(f"целевая функция различается: min {lo:g} ({vals[0][1][0][4:]}/{vals[0][1][1]}), "
                        f"max {hi:g} ({vals[-1][1][0][4:]}/{vals[-1][1][1]}); "
                        f"значения: " + ", ".join(f"{k:g}×{sum(1 for x, _ in vals if close(x, k, tol))}" for k in sorted({x for x, _ in vals})[:6]))
        opt = vals[0][0]
        for v, r in ok.items():
            if r["dual"] is not None and not close(r["dual"], r["primal"], tol):
                errs.append(f"{v[0][4:]}/{v[1]}: dual {r['dual']:g} != primal {r['primal']:g} при optimal")
            if r["gap"] not in (None, 0.0) and abs(r["gap"]) > 1e-6:
                errs.append(f"{v[0][4:]}/{v[1]}: gap {r['gap']}% при optimal")
        for v, r in lim.items():  # согласованность недорешённых с оптимумом
            if r["primal"] is not None and r["primal"] < 1e19 and r["primal"] < opt - tol * max(1, abs(opt)):
                errs.append(f"{v[0][4:]}/{v[1]} (по лимиту): primal {r['primal']:g} < оптимума {opt:g}")
            if r["dual"] is not None and r["dual"] > opt + tol * max(1, abs(opt)):
                errs.append(f"{v[0][4:]}/{v[1]} (по лимиту): dual {r['dual']:g} > оптимума {opt:g}")
    info["opt"] = opt
    # сравнение со старым набором
    if ref_base is not None and opt is not None:
        refs = []
        for combo in ("new_tr", "new_no_tr"):
            for s in ("default", "tiers", "reverse_tiers", "up_right", "down_left"):
                r = parse_log(ref_base / "logs" / combo / f"{g}_{s}_input.log")
                if r["kind"] == "ok":
                    refs.append(r["primal"])
        info["ref_n"] = len(refs)
        if refs:
            info["ref_opt"] = refs[0]
            if any(not close(x, refs[0], tol) for x in refs):
                errs.append(f"внутри старого набора оптимумы различаются: {sorted(set(refs))}")
            elif not close(refs[0], opt, tol):
                errs.append(f"оптимум {opt:g} != оптимума из старого набора {refs[0]:g}")
    return errs, info, none


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="experiments/claude_mix_2")
    ap.add_argument("--ref-base", default=None, help="папка старого набора для сравнения оптимумов, напр. experiments/claude_mix")
    ap.add_argument("--graph", default="", help="имена задач через запятую (по умолчанию все, у которых есть логи)")
    ap.add_argument("--n-min", type=int, default=0)
    ap.add_argument("--n-max", type=int, default=10 ** 9)
    ap.add_argument("--tol", type=float, default=1e-6, help="относительный допуск сравнения значений")
    ap.add_argument("--require-complete", action="store_true", help="неполные задачи (меньше 64 результатов) считать ошибкой")
    ap.add_argument("--csv", default=None, help="сводка по задачам")
    ap.add_argument("--verbose", action="store_true", help="печатать и корректные задачи")
    a = ap.parse_args()
    base = Path(a.base) if Path(a.base).is_absolute() else ROOT / a.base
    ref = None
    if a.ref_base:
        ref = Path(a.ref_base) if Path(a.ref_base).is_absolute() else ROOT / a.ref_base
    names = [x for x in a.graph.split(",") if x]
    if not names:
        found = set()
        for combo in {c for c, _ in ORDER}:
            for f in (base / "logs" / combo).glob("*_input.log"):
                m = NAME_RE.match(f.name)
                if m:
                    found.add(m.group(1))
        names = sorted(found, key=lambda x: (graph_n(x), x))
    names = [g for g in names if a.n_min <= graph_n(g) <= a.n_max]
    if not names:
        print("нет задач с логами в", base)
        return 1
    bad, incomplete, rows, no_ref = 0, 0, [], 0
    for g in names:
        errs, info, none = check_task(base, g, a.tol, ref)
        complete = not none
        if not complete:
            incomplete += 1
            if a.require_complete:
                errs.append(f"неполная задача: нет результата у {len(none)} из 64")
        if ref is not None and info.get("opt") is not None and not info.get("ref_n"):
            no_ref += 1
        rows.append((g, graph_n(g), info, errs))
        if errs:
            bad += 1
            print(f"ОШИБКА {g} (N={graph_n(g)}): решено {info['n_ok']}, infeasible {info['n_inf']}, по лимиту {info['n_lim']}, нет {info['n_none']}")
            for e in errs[:8]:
                print("    ", e)
            if len(errs) > 8:
                print(f"     ... ещё {len(errs) - 8}")
        elif a.verbose:
            print(f"ок     {g}: оптимум {info['opt']}, решено {info['n_ok']}/64, по лимиту {info['n_lim']}, нет {info['n_none']}")
    tot_ok = sum(r[2]["n_ok"] for r in rows)
    print(f"\nзадач проверено: {len(names)}; с нарушениями: {bad}; неполных (меньше 64 результатов): {incomplete}")
    print(f"всего решённых до оптимума запусков: {tot_ok}")
    if ref is not None:
        print(f"сравнение со старым набором {ref.name}: нет старых результатов для {no_ref} задач")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["graph", "N", "n_ok", "n_infeasible", "n_limit", "n_missing", "opt_min", "opt_max", "ref_opt", "ok"])
            for g, n, info, errs in rows:
                w.writerow([g, n, info["n_ok"], info["n_inf"], info["n_lim"], info["n_none"], info.get("opt_min"),
                            info.get("opt_max"), info.get("ref_opt"), "нет" if errs else "да"])
        print("сводка:", a.csv)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
