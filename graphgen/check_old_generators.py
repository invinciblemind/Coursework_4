#!/usr/bin/env python3
"""Проверка: порождены ли графы article_mix старыми генераторами (layered/random/triadag_generator.py).
Скелеты (множества рёбер) воспроизводятся теми же вызовами random с seed 42 и сравниваются с article_mix."""
import random, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

def layered_skeleton(num_of_v):
    random.seed(42)
    num_of_l = int(num_of_v ** (2 / 3)); mid = num_of_v // num_of_l
    layers, V, ii = [], list(range(num_of_v)), 0
    for i in range(num_of_l):
        if i == num_of_l - 1:
            k = num_of_v - ii
        else:
            k = random.randint(mid * 2 // 3, mid * 3 // 2)
            if (num_of_v - ii - k) / (num_of_l - i - 1) < mid * 2 // 3:
                k = mid * 2 // 3
        layers.append(V[ii:ii + k]); ii += k
    graph, avail = {}, set(V)
    for layer in list(reversed(layers))[:-1]:
        avail -= set(layer)
        for v in reversed(layer):
            nb = min(1, len(avail))
            for par in sorted(set(random.choices(sorted(avail), weights=[i ** 2 for i in sorted(avail)], k=nb))):
                graph.setdefault(par, []).append(v)
    avail = set(V)
    for layer in layers[:-1]:
        avail -= set(layer)
        for v in layer:
            nb = min(1, len(avail))
            for ch in sorted(set(random.choices(sorted(avail), weights=[i ** 2 for i in sorted(avail)], k=nb))):
                graph.setdefault(v, []).append(ch)
    return {(a, b) for a, cs in graph.items() for b in cs}

def random_skeleton(num_of_v):
    random.seed(42)
    variants, roots, edges = [1, 0], set(range(num_of_v)), set()
    for v1 in range(num_of_v - 2, -1, -1):
        random.randint(1, 100)
        kids = []
        for v2 in range(v1 + 1, num_of_v):
            p = (num_of_v - v1) * v2 / num_of_v ** 2 if v2 in roots else random.random() / num_of_v
            if random.choices(variants, weights=[p, 1 - p], k=1)[0]:
                kids.append(v2); roots.discard(v2)
        if not kids:
            vv = random.choices(list(range(v1 + 1, num_of_v)), weights=[i ** 2 for i in range(num_of_v - 1, v1, -1)], k=1)[0]
            kids.append(vv); roots.discard(vv)
        edges |= {(v1, k) for k in kids}
    return edges

def triadag_skeleton(k):
    edges, nxt, nl = set(), 0, k
    for v in range(k * (k + 1) // 2):
        if v == nxt:
            nxt += nl; nl -= 1
            edges |= {(v, c) for c in range(nxt, nxt + nl)}
        else:
            edges.add((v, v + nl))
    return edges

def read_edges(path):
    es = set()
    for line in path.read_text().splitlines()[1:]:
        if not line.strip(): continue
        parts = line.split()
        for chunk in " ".join(parts[2:]).split(", "):
            _, _, kids = chunk.partition(":")
            es |= {(int(parts[0]), int(k)) for k in kids.split()}
    return es

if __name__ == "__main__":
    gens = {"layered": layered_skeleton, "random": random_skeleton}
    seen = {}
    for p in sorted((ROOT / "article_mix").glob("*.txt")):
        m = re.match(r"^([a-z]+)(\d*)_(\d+)_(1|N_uniform)_", p.stem)
        cls, k, n, buf = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        key = (cls + k, n, buf)
        if key in seen: continue
        seen[key] = 1
        got = read_edges(p)
        want = triadag_skeleton(int(k)) if cls == "triadag" else gens[cls](n)
        inter = len(got & want)
        status = "ИДЕНТИЧЕН" if got == want else f"РАЗНЫЕ (общих {inter}, в файле {len(got)}, из генератора {len(want)})"
        if buf == "1" or cls == "triadag":
            print(f"{cls}{k}_{n}: {status}")
