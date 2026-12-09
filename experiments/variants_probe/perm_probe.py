import re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import probe
ROOT, OUT = probe.ROOT, probe.OUT
def run(job):
    g, s = job
    st = OUT / f"perm{s}.set"; st.write_text(f"randomization/permutationseed = {s}\nrandomization/permutevars = TRUE\nrandomization/permuteconss = TRUE\n")
    f = OUT / "lp" / f"{g}__base.lp"
    out = subprocess.run([str(ROOT/"bin"/"scip"), "-s", str(st), "-c", "set limits time 150", "-c", f"read {f}", "-c", "optimize", "-c", "quit"], capture_output=True, text=True).stdout
    tm = re.findall(r"Solving Time \(sec\)\s*:\s*([\d.]+)", out); stt = re.findall(r"SCIP Status\s*:\s*(.*)", out)
    return g, s, float(tm[-1]) if tm else None, ("optimal" if stt and "optimal" in stt[-1] else "?")
jobs = [(g, s) for g in probe.GRAPHS for s in (1, 2, 3)]
with ThreadPoolExecutor(8) as ex:
    for r in ex.map(run, jobs): print(*r, flush=True)
