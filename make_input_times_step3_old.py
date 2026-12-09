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
GREEDY_DIR = '/Users/maxbig/Coursework_multiprocessing/Coursework/build/Answer/greedy/schedules/best'

# Сиды случайных перестановок -> упорядочения rand<сид> (суффикс файла _rand<сид>_input.lp)
RANDOM_SEEDS = [2, 5, 7, 11, 12, 21, 42, 67, 99, 256, 993]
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


def define_tb(nodes: List[str], children: Dict[str, List[str]], stem: str) -> List[str]:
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


def write_solver_input(
    file_path: str,
    children: Dict[str, List[str]],
    sizes: Dict[str, str],
    nodes: List[str],
    parents: List[str],
    stem: str = ""):
    """
    Записывает сгенерированные данные в файл в формате `.lp`.

    :param file_path: Путь к выходному файлу.
    :param children: Словарь потомков.
    :param sizes: Словарь размеров узлов.
    :param nodes: Список узлов.
    :param parents: Список узлов, не имеющих родителей.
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
    print(file_path)

    f = open(file_path, "w+")

    f.write("Minimize\n")
    f.write("    l\n")

    f.write("Subject to\n")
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

    f.write("Bounds\n")
    for i in m_bounds:
        f.write("    " + i + "\n")
    for i in y_bounds:
        f.write("    " + i + "\n")
    if args.tb:
        for i in define_tb(nodes, children, stem):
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

    f.write("End\n")
    f.close()


PM_RE = re.compile(r"_(\d+)_(\d+)$")


def process_file(task):
    """Все упорядочения (SORTS) одного графа для одной комбинации (tr, tb). task = (tr, tb, input_path, outdir)."""
    global P, M, bfrs, times
    tr, tb, file_path, outdir = task
    args.transitive, args.tb = tr, tb
    file_name = os.path.basename(file_path)
    stem = file_name[:file_name.rfind(".")] if "." in file_name else file_name
    m = PM_RE.search(stem)
    if m:  # P и M берутся из имени графа (<...>_<P>_<M>); иначе остаются константы из __main__
        P, M = int(m.group(1)), int(m.group(2))
    else:
        warn(f"в имени {stem} нет суффикса _P_M, используются константы P={P}, M={M}", key=("pm", stem))
    for sort in SORTS:
        bfrs, times = {}, {}
        nodes, sizes, children, parents = read_parser_input(file_path, sort)
        path = outdir + stem + "_" + sort + "_input.lp"
        write_solver_input(path, children, sizes, nodes, parents, stem)
    return stem


def list_inputs(input_arg: str) -> List[str]:
    if os.path.isdir(input_arg):
        return sorted(os.path.join(input_arg, f) for f in os.listdir(input_arg) if not f.startswith("."))
    return [input_arg]


def combo_name(reduce: str, tr: bool, tb: bool) -> str:
    return f"{reduce}_{'tr' if tr else 'no_tr'}_{'tb' if tb else 'no_tb'}"


if __name__ == "__main__":
    # константы-запас: используются только если в имени графа нет суффикса _P_M
    M = 490
    P = 5
    bfrs = {}
    times = {}
    """
    Основной блок. Флаги -tr и -tb независимы и применяются одновременно (границы m и границы s не
    пересекаются и не конфликтуют; порядок применения не важен). Упорядочений 16 (см. SORTS).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('-tr', '--transitive', action='store_true', help='set m_i_j=1 for transitive edges')
    parser.add_argument('-tb', '--tb', action='store_true',
                        help='tighten bounds: ES_i <= s_i <= UB - bl_i, CP <= l <= UB (UB from greedy json or sum of durations)')
    parser.add_argument('--all-combos', action='store_true',
                        help='generate all 4 combinations of -tr/-tb into <out-base>/<reduce>_{tr|no_tr}_{tb|no_tb}/order/')
    parser.add_argument('--out-base', type=str, default=None, help='base directory for --all-combos (default: ./outputs)')
    parser.add_argument('--greedy-dir', type=str, default=GREEDY_DIR, help='directory with greedy EFT json schedules')
    parser.add_argument('--workers', type=int, default=1, help='number of parallel processes over graph files')
    parser.add_argument('-r', '--reduce', type=str, default='new', help='set reduce "new" or "old"')
    parser.add_argument('-o', '--output', type=str, default=None,
                        help='output directory for .lp files (single combination); default outputs/<reduce>_{tr|no_tr}_{tb|no_tb}/order/')
    parser.add_argument('-i', '--input', required=True, type=str, help='path to input file or directory')
    args = parser.parse_args()
    curpath = os.getcwd()
    if args.reduce != "old" and args.reduce != "new":
        print('Please, use only "new" or "old" for reduce flag')
        exit(1)
    if not os.path.isfile(args.input) and not os.path.isdir(args.input):
        print("Received input path isn't a directory or file. Try to enter absolute path")
        exit(1)

    tasks, base = [], (args.out_base or os.path.join(curpath, "outputs"))
    combos = [(tr, tb) for tr in (False, True) for tb in (False, True)] if args.all_combos \
        else [(args.transitive, args.tb)]
    for tr, tb in combos:
        if args.all_combos:
            outdir = os.path.join(base, combo_name(args.reduce, tr, tb), "order") + "/"
        elif args.output is None:
            outdir = os.path.join(curpath, "outputs", combo_name(args.reduce, tr, tb), "order") + "/"
        else:
            outdir = args.output if args.output.endswith("/") else args.output + "/"
        Path(outdir).mkdir(parents=True, exist_ok=True)
        tasks += [(tr, tb, f, outdir) for f in list_inputs(args.input)]
    WARN_LOG = os.path.join(base, "tb_ub_warnings.log")
    Path(base).mkdir(parents=True, exist_ok=True)
    if args.workers > 1:
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            for _ in pool.imap_unordered(process_file, tasks):
                pass
    else:
        for t in tasks:
            process_file(t)
