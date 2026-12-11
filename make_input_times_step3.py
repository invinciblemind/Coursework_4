from re import findall
import os
import re
import ast
import json
import hashlib
import random
import argparse
import multiprocessing
from copy import deepcopy
from pathlib import Path
from typing import List, Dict
import math


# ----------------------------------------------------------------------------
# НАСТРОЙКИ НОВОГО ГЕНЕРАТОРА (step3)
# ----------------------------------------------------------------------------
# Папка с json-расписаниями ЖА (EFT) - сюда впишите путь. Файлы: <GREEDY_DIR>/<имя графа с P и M>.json,
# например layered_10_1_2_162.json, формат как читает finding_M_and_P.py (поле 'makespan').
# Можно переопределить флагом --greedy-dir. Если папка пуста или json нет - UB = сумма длительностей.
GREEDY_DIR = str(Path(__file__).resolve().with_name("best3"))

# Сиды случайных перестановок -> упорядочения rand<сид> (суффикс файла _rand<сид>_input.lp)
# RANDOM_SEEDS = sorted([2, 5, 7, 11, 12, 21, 42, 67, 99, 256, 993] + [3, 4, 8, 13, 16, 32, 36, 47, 49, 64, 128, 512, 911, 999, 1000, 1024])
RANDOM_SEEDS = sorted([2, 11, 42, 256, 999])
SORTS = ["default", "tiers", "reverse_tiers", "up_right", "down_left"] + [f"rand{sd}" for sd in RANDOM_SEEDS]

WARN_LOG = None  # путь к логу предупреждений об UB, задаётся в __main__
_warned = set()


def warn(msg: str, key=None):
    """Печатает предупреждение (один раз на ключ) и дописывает его в WARN_LOG."""
    if key is not None:
        if key in _warned:
            return
        _warned.add(key)
    print("WARNING:", msg)
    if WARN_LOG:
        with open(WARN_LOG, "a") as f:
            f.write(msg + "\n")


def key_of(seed: int, salt: str, node: str) -> float:
    """Ключ случайной сортировки; зависит только от (seed, salt, node), не от порядка строк и версии Python."""
    return random.Random(f"{seed}|{salt}|{node}").random()



def tier_sort(
    nodes: List[str],
    children: Dict[str, List[str]],
    reverse_nodes: bool = False
) -> (List[str], Dict[str, List[str]]):
    """
    Сортирует узлы графа по уровням (tiers) и возвращает отсортированные узлы и их потомков.

    :param nodes: Список узлов графа.
    :param children: Словарь, где ключ — узел, значение — список его потомков.
    :param reverse_nodes: Если True, сортировка выполняется в обратном порядке.
    :return: Кортеж из двух элементов:
    - sort_nodes: Отсортированный список узлов.
    - sort_children: Словарь, где ключ — узел, значение — отсортированный список его потомков.
    """
    tiers = {}
    node_tier = {}
    sort_nodes = []
    lvl = 0
    count = 0
    parents = {}
    connections = children
    for node in nodes:
        parents[node] = []
    if reverse_nodes:
        for node in nodes:
            for child in children[node]:
                parents[child].append(node)
        connections = parents

    while count != len(nodes):
        tiers[lvl] = []
        if lvl == 0:
            for i in range(len(nodes)):
                flag = True
                for group in connections.values():
                    if nodes[i] in group:
                        flag = False
                        break
                if flag and nodes[i] not in sort_nodes:
                    tiers[lvl].append(nodes[i])
                    node_tier[nodes[i]] = lvl
                    sort_nodes.append(nodes[i])
                    count += 1
        else:
            for node in tiers[lvl - 1]:
                for child in connections[node]:
                    if child not in sort_nodes:
                        tiers[lvl].append(child)
                        node_tier[child] = lvl
                        sort_nodes.append(child)
                        count += 1
        lvl += 1
    sort_children = {}
    for node in sort_nodes:
        prev = None
        tmp_node_tier = {}
        sort_children[node] = children[node]
        for child in children[node]:
            tmp_node_tier[child] = node_tier[child]
        if sort_children[node] is not None:
            tmp_node_tier = dict(
                sorted(tmp_node_tier.items(), key=lambda item: item[1])
            )
            sort_children[node] = list(tmp_node_tier.keys())
    return sort_nodes, sort_children


def read_parser_input(
    file_path: str,
    sort: str
) -> (List[str], Dict[str, str], Dict[str, List[str]], List[str]):
    """
    Читает входной файл и возвращает данные в виде списка узлов, словаря размеров, словаря потомков и списка родителей.

    :param file_path: Путь к входному файлу.
    :param sort: Способ сортировки узлов. Возможные значения: "default", "tiers", "reverse_tiers", "up_right", "down_left", "rand<сид>".
    :return: Кортеж из четырех элементов:
    - nodes: Список узлов.
    - sizes: Словарь размеров узлов.
    - children: Словарь потомков.
    - root_parents: Список узлов, не имеющих родителей.
    """
    global bfrs, times
    f = open(file_path, "r")
    nodes = []
    sizes = {}
    children = {}
    nodes_with_par = set()
    lines = f.readlines()[1:]
    if sort == "up_right":
        lines.reverse()
    for line in lines:
        split_line = line.split()
        node = split_line[0]
        time = split_line[1]
        times[node] = time
        nodes.append(node)
        children[node] = []
        buffers = ' '.join(split_line[2:]).split(', ')
        if buffers == ['0:']:
            bfrs[node] = (0,)
            continue
        i = 0
        bfrs[node] = (len(buffers),)
        for buf in buffers:
            i += 1
            size, vertexes = buf.split(': ')
            vertexes = vertexes.split()
            for v in vertexes:
                nodes_with_par.add(v)
                sizes[(node, v)] = i
            children[node] += vertexes
            bfrs[node] += (size,)
        if sort == "down_left":
            children[node].reverse()
    f.close()
    if sort == "tiers":
        nodes, children = tier_sort(nodes, children)
    elif sort == "reverse_tiers":
        nodes, children = tier_sort(nodes, children, True)
    elif sort.startswith("rand"):
        seed = int(sort[4:])
        nodes = sorted(nodes, key=lambda v: key_of(seed, "node", v))
        for v in children:
            children[v] = sorted(children[v], key=lambda c: key_of(seed, "child", f"{v}>{c}"))
    root_parents = list(set(nodes) - nodes_with_par)
    # print(nodes, sizes, children, root_parents, times, bfrs, sep='\n\n')
    return nodes, sizes, children, root_parents


def find_all_children(
    i: str,
    children: Dict[str, List[str]],
    visited: Dict[str, bool]):
    """
    Рекурсивно находит всех потомков для заданного узла i и обновляет словарь children.

    :param i: Узел, для которого ищутся потомки.
    :param children: Словарь потомков.
    :param visited: Словарь для отслеживания посещенных узлов.
    """
    for j in children[i]:
        if not visited[j]:
            visited[j] = True
            find_all_children(j, children, visited)
        for transit_child in children[j]:
            if transit_child not in children[i]:
                children[i].append(transit_child)


def define_m(
    children: Dict[str, List[str]],
    nodes: List[str],
    root_parents: List[str]
) -> (List[str], List[str], List[str]):
    """
    Генерирует ограничения для переменных m, которые представляют отношения частичного порядка между узлами.

    :param children: Словарь потомков.
    :param nodes: Список узлов.
    :param root_parents: Список узлов, не имеющих родителей.
    :return: Кортеж из трех элементов:
    - m_bounds: Ограничения для переменных m.
    - m_binary: Бинарные переменные m.
    - m_subj: Уравнения для переменных m.
    """
    global times
    D = sum(list(map(int, list(times.values()))))
    m_bounds = []
    m_binary = []
    m_subj = []
    all_children = deepcopy(children)
    visited = {node: False for node in nodes}
    for node in root_parents:
        visited[node] = True
        find_all_children(node, all_children, visited)
    for i in nodes:
        for j in nodes:
            reach = all_children[i] if args.transitive else children[i]
            if i == j or j in reach:
                m_bounds.append("m_" + str(i) + "_" + str(j) + " = 1")
            if i != j:
                m_subj.append(
                    str(D) +
                    " m_"
                    + str(i)
                    + "_"
                    + str(j)
                    + " - s_"
                    + str(j)
                    + " + s_"
                    + str(i)
                    + " >= 0"
                )
                m_subj.append(f's_{j} - s_{i} - {D} m_{i}_{j} >= {1 - D}')
            m_binary.append("m_" + str(i) + "_" + str(j))
    return m_bounds, m_binary, m_subj


def define_p(
    nodes: List[str],
) -> (List[str], List[str]):
    """
    Генерирует ограничения для переменных m, которые представляют отношения частичного порядка между узлами.

    :param children: Словарь потомков.
    :param nodes: Список узлов.
    :param root_parents: Список узлов, не имеющих родителей.
    :return: Кортеж из трех элементов:
    - m_bounds: Ограничения для переменных m.
    - m_binary: Бинарные переменные m.
    - m_subj: Уравнения для переменных m.
    """
    global P
    p_binary = []
    p_subj = []
    for j in nodes:
        m = []
        for i in range(1, P + 1):
            p_binary.append("p_" + str(i) + "_" + str(j))
            m.append("p_" + str(i) + "_" + str(j))
        p_subj.append(' + '.join(m) + ' = 1')
    return p_binary, p_subj


def define_t(
    nodes: List[str],
) -> (List[str], List[str]):
    """
    Генерирует ограничения для переменных m, которые представляют отношения частичного порядка между узлами.

    :param children: Словарь потомков.
    :param nodes: Список узлов.
    :param root_parents: Список узлов, не имеющих родителей.
    :return: Кортеж из трех элементов:
    - m_bounds: Ограничения для переменных m.
    - m_binary: Бинарные переменные m.
    - m_subj: Уравнения для переменных m.
    """
    global P, times
    D = sum(list(map(int, list(times.values()))))
    t_binary = []
    t_subj = []
    for j in nodes:
        for k in nodes:
            if j != k:
                # t_binary.append("z_" + str(j) + "_" + str(k))
                # t_subj.append(f'{D} z_{j}_{k} - s_{j} + s_{k} >= {1 - int(times[k])}')
                # t_subj.append(f's_{j} - s_{k} - {D} z_{j}_{k} >= {int(times[k]) - D}')
                pass
            for i in range(1, P + 1):
                t_subj.append(
                    "t_"
                    + str(j)
                    + "_"
                    + str(k)
                    + " - p_"
                    + str(i)
                    + "_"
                    + str(j)
                    + " - p_"
                    + str(i)
                    + "_"
                    + str(k)
                    + " >= -1"
                )
                if j != k:
                    t_subj.append(
                        "t_"
                        + str(j)
                        + "_"
                        + str(k)
                        + " - p_"
                        + str(i)
                        + "_"
                        + str(j)
                        + " + p_"
                        + str(i)
                        + "_"
                        + str(k)
                        + " <= 1"
                    )
            t_binary.append("t_" + str(j) + "_" + str(k))
    return t_binary, t_subj

def define_s(nodes, sizes):
    global times, bfrs
    D = sum(map(int, times.values()))
    s_int = []
    s_subj_7 = []      # ограничения частичного порядка (7)
    s_subj_8 = []      # (8)
    s_subj_9 = []      # (9)
    buffer_consumers = {}  # (i, j) -> список k-потребителей

    # Собираем для каждого буфера (i, j) список потребителей
    for (i, k), j in sizes.items():
        buffer_consumers.setdefault((i, j), []).append(k)

    # Переменные для каждой работы
    for i in nodes:
        s_int.append(f's_{i}')
        for j in range(1, bfrs[i][0] + 1):
            start_var = f'start_{i}_{j}'
            end_var   = f'max_end_{i}_{j}'
            s_int.append(start_var)
            s_int.append(end_var)
            # start = s_i + d_i
            s_subj_7.append(f'{start_var} - s_{i} = 0')
            # max_end >= finish каждого потребителя
            for k in buffer_consumers.get((i, j), []):
                s_subj_7.append(f'{end_var} - s_{k} >= {times[k]}')

    # Ограничения (7) – частичный порядок (передача ресурсов)
    for (i, k), j in sizes.items():
        s_subj_7.append(f's_{k} - s_{i} >= {times[i]}')
    

    # Ограничения (8) и (9) – взаимное исключение на одном процессоре
    for i in nodes:
        for j in nodes:
            if i == j:
                continue
            s_subj_8.append(
                f's_{i} - s_{j} + {D} m_{i}_{j} - {D} t_{i}_{j} >= {-D + int(times[j])}'
            )
            s_subj_9.append(
                f's_{j} - s_{i} - {D} m_{i}_{j} - {D} t_{i}_{j} >= {-2*D + int(times[i])}'
            )

    return s_int, s_subj_7, s_subj_8, s_subj_9

def define_l(
    nodes: List[str]
) -> List[str]:
    """
    Генерирует ограничения для целевой функции l.

    :param nodes: Список узлов.
    :return: Список строк, представляющих ограничения для целевой функции l.
    """
    global times
    l_subj = []
    for k in nodes:
        l_subj.append('l - s_'
            + str(k)
            + ' >= '
            + str(times[k]))
    return l_subj


def read_greedy_makespan(stem: str):
    """Длина расписания ЖА (EFT) из json <GREEDY_DIR>/<stem>.json или None."""
    if not args.greedy_dir:
        return None
    path = Path(args.greedy_dir) / (stem + ".json")
    if not path.is_file():
        return None
    try:
        text = path.read_text().split("\n")[0]
        try:
            dct = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            dct = json.loads(text)
        name = list(dct.keys())[0]
        return int(math.ceil(float(dct[name]["makespan"])))
    except Exception as e:  # noqa: BLE001
        warn(f"tb: не удалось прочитать {path}: {e}", key=("bad", stem))
        return None


def topo_order(nodes: List[str], children: Dict[str, List[str]]) -> List[str]:
    indeg = {v: 0 for v in nodes}
    for v in nodes:
        for c in set(children[v]):
            indeg[c] += 1
    order, stack = [], sorted((v for v in nodes if indeg[v] == 0), key=int)
    while stack:
        v = stack.pop()
        order.append(v)
        for c in set(children[v]):
            indeg[c] -= 1
            if indeg[c] == 0:
                stack.append(c)
    if len(order) != len(nodes):
        raise ValueError("граф содержит цикл")
    return order


def define_tb(nodes: List[str], children: Dict[str, List[str]], stem: str, makespan_lb=None) -> List[str]:
    """Границы tb для секции Bounds: ES_i <= s_i <= UB - bl_i и CP <= l <= UB.

    ES_i - самое раннее начало (длиннейший путь до i без самой i), bl_i - нижний уровень (длиннейший
    путь от i до стока вместе с d_i), CP = max(ES_i + bl_i). UB - длина расписания ЖА (EFT) для этого
    графа/P/M из GREEDY_DIR, иначе сумма длительностей (допустима всегда)."""
    global times
    d = {v: int(times[v]) for v in nodes}
    order = topo_order(nodes, children)
    es = {v: 0 for v in nodes}
    for v in order:
        for c in set(children[v]):
            es[c] = max(es[c], es[v] + d[v])
    bl = {}
    for v in reversed(order):
        bl[v] = d[v] + max((bl[c] for c in set(children[v])), default=0)
    cp = max(es[v] + bl[v] for v in nodes)
    total = sum(d.values())
    ub = read_greedy_makespan(stem)
    if ub is None:
        warn(f"tb: нет расписания ЖА для {stem} (GREEDY_DIR='{args.greedy_dir or ''}'), UB = сумма длительностей = {total}",
             key=("missing", stem))
        ub = total
    elif ub < cp:
        warn(f"tb: makespan ЖА {ub} < критического пути {cp} для {stem} (расписание не от этого графа?), UB = {total}",
             key=("inconsistent", stem))
        ub = total
    if makespan_lb is not None and ub < makespan_lb:
        raise ValueError(f"{stem}: верхняя граница tb {ub} меньше проверенной нижней оценки {makespan_lb}")
    lines = [f"{es[v]} <= s_{v} <= {ub - bl[v]}" for v in nodes]
    lines.append(f"{cp} <= l <= {ub}")
    return lines


def define_y(children, nodes, sizes):
    global M, times, bfrs
    D = sum(map(int, times.values()))
    y_subj = []
    y_binary = []
    r_subj = []

    # Словарь: (i, j) -> вес буфера
    buffer_weight = {}
    for (i, k), j in sizes.items():
        buffer_weight[(i, j)] = int(bfrs[i][j])

    # Все буферы
    buffers = list(buffer_weight.keys())

    for (i, j) in buffers:
        for (p, q) in buffers:
            z = f'z_{i}_{j}_{p}_{q}'
            zz = f'zz_{i}_{j}_{p}_{q}'
            a  = f'a_{i}_{j}_{p}_{q}'
            # u2 = f'u2_{i}_{j}_{p}_{q}'
            # v2 = f'v2_{i}_{j}_{p}_{q}'
            aa = f'aa_{i}_{j}_{p}_{q}'

            y_binary.extend([z, zz, a, aa])

            y_subj.append(f'start_{p}_{q} - start_{i}_{j} - {D + 1} {z} >= {-D}')
            y_subj.append(f'{D + 1} {a} + {D + 1} {z} + start_{i}_{j} - max_end_{p}_{q} >= 0')
            
            y_subj.append(f'start_{p}_{q} - max_end_{i}_{j} - {D + 1} {zz} >= {-D}')
            y_subj.append(f'{D + 1} {aa} + {D + 1} {zz} + max_end_{i}_{j} - max_end_{p}_{q} >= 0')

    # Ограничения на пиковую память
    for (i, j) in buffers:
        sum_start = []
        sum_end   = []
        for (p, q) in buffers:
            sum_start.append(f'{buffer_weight[(p,q)]} a_{i}_{j}_{p}_{q}')
            sum_end.append(f'{buffer_weight[(p,q)]} aa_{i}_{j}_{p}_{q}')
        r_subj.append(f'{" + ".join(sum_start)} <= {M}')
        r_subj.append(f'{" + ".join(sum_end)} <= {M}')

    return [], y_subj, y_binary, r_subj


def contraction_exceeds_memory(nodes, preds, buffers, group, max_states):
    """Проверяет M_min(G/group) > M: перебирает идеалы G/group, достижимые с пиком не больше M.

    Перебор точный: последовательные топологические порядки дают тот же минимум пика, что и любые
    параллельные расписания (лемма 1 в memory_bounds_proof). Стоимость шага из идеала F равна памяти
    живых буферов идеала плюс выходы запускаемой вершины.

    :param preds: Словарь непосредственных предков работ.
    :param buffers: Список (производитель, потребители, вес).
    :param group: Антицепь работ, стягиваемая в одну вершину.
    :return: True - пик больше M; False - есть порядок с пиком не больше M; None - превышен max_states.
    """
    others = [v for v in nodes if v not in group]
    index = {v: 0 for v in group}
    index.update({v: k + 1 for k, v in enumerate(others)})
    count = len(others) + 1
    full = (1 << count) - 1
    pred_mask = [0] * count
    for v in nodes:
        for u in preds[v]:
            if index[u] != index[v]:
                pred_mask[index[v]] |= 1 << index[u]
    out = [0] * count
    masks = []
    for producer, consumers, weight in buffers:
        out[index[producer]] += weight
        masks.append((1 << index[producer], sum({1 << index[c] for c in consumers}), weight))

    seen = {0}
    stack = [0]
    while stack:
        ideal = stack.pop()
        live = sum(w for producer, consumers, w in masks if producer & ideal and consumers & ~ideal)
        for v in range(count):
            bit = 1 << v
            if ideal & bit or pred_mask[v] & ~ideal or live + out[v] > M:
                continue
            nxt = ideal | bit
            if nxt == full:
                return False
            if nxt not in seen:
                if len(seen) >= max_states:
                    return None
                seen.add(nxt)
                stack.append(nxt)
    return True


def find_forbidden_groups(nodes, children, sizes, stem):
    """Минимальные по включению антицепи Q, 2 <= |Q| <= P, с M_min(G/Q) > M.

    Такие Q не могут выполняться одновременно ни в одном расписании с памятью M (лемма 3). Антицепи
    больше P не нужны: их одновременное выполнение уже запрещают ограничения на процессоры. Надмножества
    запрещённой группы не проверяются, их ограничение следует из ограничения для подмножества.
    Если перебор для группы упёрся в лимит, она не запрещается: это лишь убирает одно отсечение.
    """
    order = sorted(nodes, key=int)
    position = {v: k for k, v in enumerate(order)}
    descendants = {v: set() for v in nodes}
    for v in reversed(topo_order(nodes, children)):
        for c in children[v]:
            descendants[v] |= {c} | descendants[c]
    preds = {v: set() for v in nodes}
    for v in nodes:
        for c in children[v]:
            preds[c].add(v)

    consumers = {}
    for (i, k), j in sizes.items():
        consumers.setdefault((i, j), []).append(k)
    buffers = [(i, cs, int(bfrs[i][j])) for (i, j), cs in consumers.items()]

    forbidden, skipped = [], 0
    level = [(v,) for v in order]
    for _ in range(2, P + 1):
        next_level = []
        for prefix in level:
            for v in order[position[prefix[-1]] + 1:]:
                group = prefix + (v,)
                if any(v in descendants[u] or u in descendants[v] for u in prefix):
                    continue
                if any(set(q) <= set(group) for q in forbidden):
                    continue
                result = contraction_exceeds_memory(nodes, preds, buffers, group, args.lb_max_states)
                if result:
                    forbidden.append(group)
                else:
                    next_level.append(group)
                    skipped += result is None
        level = next_level
    if skipped:
        warn(f"lb: для {stem} не проверено групп из-за лимита --lb-max-states: {skipped}", key=("lb", stem))
    print(f"lb: {stem}: групп Q: {len(forbidden)}, работ в них: {len({v for q in forbidden for v in q})}")
    return forbidden


def define_lb(groups):
    """Неравенство (11) из memory_bounds_proof для запрещённых групп Q.

    b_i_j = 1, если [s_i, s_i + d_i) покрывает момент s_j; zb_i_j - вспомогательная переменная. Это
    ограничения на a и z из define_y с заменой start_p_q -> s_i, max_end_p_q -> s_i + d_i,
    start_i_j -> s_j. Как и a, переменная b принудительно равна 1 при покрытии, а иначе свободна, что
    достаточно для ограничений вида "сумма <= константа".

    Проверяются только старты работ из Q: если все работы Q активны в общий момент, то они активны и
    в момент max s_q. Работа j всегда покрывает свой старт, поэтому b_j_j не вводится, а правая часть
    равна |Q| - 2.
    """
    global times
    D = sum(map(int, times.values()))
    pairs = {(i, j) for group in groups for i in group for j in group if i != j}
    lb_binary = []
    lb_subj = []
    for i, j in sorted(pairs, key=lambda pair: (int(pair[0]), int(pair[1]))):
        b, zb = f'b_{i}_{j}', f'zb_{i}_{j}'
        lb_binary.extend([b, zb])
        lb_subj.append(f's_{i} - s_{j} - {D + 1} {zb} >= {-D}')
        lb_subj.append(f'{D + 1} {b} + {D + 1} {zb} + s_{j} - s_{i} >= {times[i]}')
    for group in groups:
        for j in group:
            terms = ' + '.join(f'b_{i}_{j}' for i in group if i != j)
            lb_subj.append(f'{terms} <= {len(group) - 2}')
    return lb_binary, lb_subj


def write_solver_input(
    file_path: str,
    children: Dict[str, List[str]],
    sizes: Dict[str, str],
    nodes: List[str],
    parents: List[str],
    stem: str = "",
    lb_groups=(),
    makespan_lb=None):
    """
    Записывает сгенерированные данные в файл в формате `.lp`.

    :param file_path: Путь к выходному файлу.
    :param children: Словарь потомков.
    :param sizes: Словарь размеров узлов.
    :param nodes: Список узлов.
    :param parents: Список узлов, не имеющих родителей.
    :param stem: Имя графа без расширения.
    :param lb_groups: Группы работ Q, которые не могут выполняться одновременно (флаг -lb).
    :param makespan_lb: Оптимальная длительность задачи без ограничений памяти.
    """

    sizes = {(i, k): sizes[(i, k)] for i in nodes for k in children[i]}
    # m  (1)(2)(3)
    m_bounds, m_binary, m_subj = define_m(children, nodes, parents)
    # s  (7)(8)(9)
    s_int, s_subj_7, s_subj_8, s_subj_9 = define_s(nodes, sizes)
    # l  (16)
    l_subj = define_l(nodes)
    # y
    y_bounds, y_subj, y_binary, r_subj = define_y(children, nodes, sizes)
    p_binary, p_subj = define_p(nodes)
    t_binary, t_subj = define_t(nodes)
    lb_binary, lb_subj = define_lb(lb_groups)
    tb_bounds = define_tb(nodes, children, stem, makespan_lb) if args.tb else []
    print(file_path)

    f = open(file_path, "w+")

    f.write("Minimize\n")
    f.write("    l\n")

    f.write("Subject to\n")
    if makespan_lb is not None:
        f.write(f"    makespan_lb: l >= {makespan_lb}\n")
    for i in m_subj:
        f.write("    " + i + "\n")
    for i in s_subj_7:
        f.write("    " + i + "\n")
    for i in s_subj_8:
        f.write("    " + i + "\n")
    for i in s_subj_9:
        f.write("    " + i + "\n")
    for i in l_subj:
        f.write("    " + i + "\n")
    for i in p_subj:
        f.write("    " + i + "\n")
    for i in t_subj:
        f.write("    " + i + "\n")
    for i in y_subj:
        f.write("    " + i + "\n")
    for i in r_subj:
        f.write("    " + i + "\n")
    for i in lb_subj:
        f.write("    " + i + "\n")

    f.write("Bounds\n")
    for i in m_bounds:
        f.write("    " + i + "\n")
    for i in y_bounds:
        f.write("    " + i + "\n")
    for i in tb_bounds:
        f.write("    " + i + "\n")

    f.write("Integer\n")
    f.write("    l\n")
    for i in s_int:
        f.write("    " + i + "\n")

    f.write("Binary\n")
    for i in m_binary:
        f.write("    " + i + "\n")
    for i in p_binary:
        f.write("    " + i + "\n")
    for i in t_binary:
        f.write("    " + i + "\n")
    for i in y_binary:
        f.write("    " + i + "\n")
    for i in lb_binary:
        f.write("    " + i + "\n")

    f.write("End\n")
    f.close()


PM_RE = re.compile(r"_(\d+)_(\d+)$")


def lp_is_complete(path: str, makespan_lb=None) -> bool:
    """Файл .lp существует и дописан до конца (последняя строка - End)."""
    try:
        size = os.path.getsize(path)
        if size < 20:
            return False
        with open(path, "rb") as f:
            if makespan_lb is not None:
                row = f"    makespan_lb: l >= {makespan_lb}\n".encode()
                if row not in f.read(256).splitlines(keepends=True):
                    return False
            f.seek(max(0, size - 16))
            return f.read().rstrip().endswith(b"End")
    except OSError:
        return False


def process_file(task):
    """Все упорядочения одного графа для одной комбинации (tr, tb)."""
    global P, M, bfrs, times
    tr, tb, file_path, outdir, makespan_lb = task
    args.transitive, args.tb = tr, tb
    file_name = os.path.basename(file_path)
    stem = file_name[:file_name.rfind(".")] if "." in file_name else file_name
    m = PM_RE.search(stem)
    if m:  # P и M берутся из имени графа (<...>_<P>_<M>); иначе остаются константы из __main__
        P, M = int(m.group(1)), int(m.group(2))
    else:
        warn(f"в имени {stem} нет суффикса _P_M, используются константы P={P}, M={M}", key=("pm", stem))
    lb_groups = None  # не зависят от упорядочения, считаются один раз на граф (и только если есть что генерировать)
    skipped = 0
    for sort in SORTS:
        path = outdir + stem + "_" + sort + "_input.lp"
        if args.skip_existing and lp_is_complete(path, makespan_lb):
            skipped += 1
            continue
        bfrs, times = {}, {}
        nodes, sizes, children, parents = read_parser_input(file_path, sort)
        if lb_groups is None:
            lb_groups = find_forbidden_groups(nodes, children, sizes, stem) if args.lb else []
        tmp = path + ".tmp"  # пишем во временный файл: прерванная генерация не оставит "готовый" недописанный .lp
        write_solver_input(tmp, children, sizes, nodes, parents, stem, lb_groups, makespan_lb)
        os.replace(tmp, path)
    if skipped:
        print(f"{stem}: уже существует {skipped} из {len(SORTS)} упорядочений, пропущено")
    return stem


def list_inputs(input_arg: str) -> List[str]:
    if os.path.isdir(input_arg):
        return sorted(os.path.join(input_arg, f) for f in os.listdir(input_arg) if not f.startswith("."))
    return [input_arg]


def combo_name(reduce: str, tr: bool, tb: bool, lb: bool = False, makespan_lb: bool = False) -> str:
    name = f"{reduce}_{'tr' if tr else 'no_tr'}_{'tb' if tb else 'no_tb'}_{'lb' if lb else 'no_lb'}"
    return name + ("_makespan_lb" if makespan_lb else "")


def select_inputs(paths, max_n, bounds_path):
    if max_n is None and bounds_path is None:
        return [(path, None) for path in paths]

    from check_makespan_lb import model_key

    global times, bfrs
    bounds = None
    if bounds_path is not None:
        data = json.loads(bounds_path.read_text())
        if not isinstance(data, dict) or data.get("format") != 1 or not isinstance(data.get("bounds"), dict):
            raise ValueError(f"{bounds_path}: неверный формат таблицы нижних оценок")
        bounds = data["bounds"]
    selected = []
    for path in paths:
        times, bfrs = {}, {}
        nodes, _, children, _ = read_parser_input(path, "default")
        if max_n is not None and len(nodes) > max_n:
            continue
        bound = None
        if bounds is not None:
            pm = PM_RE.search(Path(path).stem)
            if pm is None:
                raise ValueError(f"{path}: для поиска нижней оценки нужен суффикс _P_M")
            bound = bounds.get(model_key(int(pm[1]), times, children))
            if type(bound) is not int or not 0 <= bound <= sum(map(int, times.values())):
                raise ValueError(f"{path}: нет подходящей нижней оценки в {bounds_path}")
        selected.append((path, bound))
    return selected


if __name__ == "__main__":
    # константы-запас: используются только если в имени графа нет суффикса _P_M
    M = 381
    P = 2
    bfrs = {}
    times = {}
    """
    Основной блок. Флаги -tr и -tb независимы и применяются одновременно (границы m и границы s не
    пересекаются и не конфликтуют; порядок применения не важен). Упорядочений 16 (см. SORTS).
    Флаг -lb независим от них и добавляет к модели неравенства (11) из memory_bounds_proof, каталоги
    результатов по умолчанию получают суффикс _lb.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('-tr', '--transitive', action='store_true', help='set m_i_j=1 for transitive edges')
    parser.add_argument('-tb', '--tb', action='store_true',
                        help='tighten bounds: ES_i <= s_i <= UB - bl_i, CP <= l <= UB (UB from greedy json or sum of durations)')
    parser.add_argument('-lb', '--lb', action='store_true',
                        help='add constraints forbidding simultaneous execution of antichains Q with M_min(G/Q) > M')
    parser.add_argument('--makespan-lb-file', type=Path,
                        help='add l >= LB using the verified JSON exported by check_makespan_lb.py')
    parser.add_argument('--max-n', type=int, help='generate models only for graphs with at most N vertices')
    parser.add_argument('--lb-max-states', type=int, default=200000,
                        help='limit of order ideals explored per group Q for -lb; a group over the limit gets no constraint')
    parser.add_argument('--all-combos', action='store_true',
                        help='generate all 4 combinations of -tr/-tb into <out-base>/<reduce>_{tr|no_tr}_{tb|no_tb}[_lb]/order/')
    parser.add_argument('--out-base', type=str, default=None, help='base directory for --all-combos (default: ./outputs)')
    parser.add_argument('--greedy-dir', type=str, default=GREEDY_DIR, help='directory with greedy EFT json schedules')
    parser.add_argument('--skip-existing', action='store_true',
                        help='do not regenerate .lp files that already exist and are complete (ends with "End"); '
                             'only missing orderings (e.g. new random seeds) are generated. Existing files must have been '
                             'made with the same -tr/-tb/-lb flags, P/M, greedy json and lb limits')
    parser.add_argument('--workers', type=int, default=1, help='number of parallel processes over graph files')
    parser.add_argument('-r', '--reduce', type=str, default='new', help='set reduce "new" or "old"')
    parser.add_argument('-o', '--output', type=str, default=None,
                        help='output directory for .lp files (single combination); default outputs/<reduce>_{tr|no_tr}_{tb|no_tb}[_lb]/order/')
    parser.add_argument('-i', '--input', required=True, type=str, help='path to input file or directory')
    args = parser.parse_args()
    curpath = os.getcwd()
    if args.reduce != "old" and args.reduce != "new":
        print('Please, use only "new" or "old" for reduce flag')
        exit(1)
    if not os.path.isfile(args.input) and not os.path.isdir(args.input):
        print("Received input path isn't a directory or file. Try to enter absolute path")
        exit(1)

    if args.max_n is not None and args.max_n < 1:
        parser.error("--max-n must be positive")
    try:
        inputs = select_inputs(list_inputs(args.input), args.max_n, args.makespan_lb_file)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not inputs:
        parser.error("no graphs match the selection")

    tasks, base = [], (args.out_base or os.path.join(curpath, "outputs"))
    combos = [(tr, tb) for tr in (False, True) for tb in (False, True)] if args.all_combos \
        else [(args.transitive, args.tb)]
    for tr, tb in combos:
        name = combo_name(args.reduce, tr, tb, args.lb, args.makespan_lb_file is not None)
        if args.all_combos:
            outdir = os.path.join(base, name, "order") + "/"
        elif args.output is None:
            outdir = os.path.join(curpath, "outputs", name, "order") + "/"
        else:
            outdir = args.output if args.output.endswith("/") else args.output + "/"
        Path(outdir).mkdir(parents=True, exist_ok=True)
        tasks += [(tr, tb, f, outdir, bound) for f, bound in inputs]
    WARN_LOG = os.path.join(base, "tb_ub_warnings.log")
    Path(base).mkdir(parents=True, exist_ok=True)
    if args.workers > 1:
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            for _ in pool.imap_unordered(process_file, tasks):
                pass
    else:
        for t in tasks:
            process_file(t)
