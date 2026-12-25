#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Текстовый дайджест MPE2-профиля (.clog2): суммарные времена стадий по всем
рангам, число вызовов, MPI-операции, стена времени на ранг.

Запуск:  python3 profile_digest.py prof/lab3_v1.clog2 [файл_вывода.txt]
Без второго аргумента пишет только на stdout.
"""

import os
import re
import subprocess
import sys

JAR = "/tmp/mpe2-2.4.9b/src/slog2sdk/lib/clog2print.jar"

HEADER = re.compile(
    r"RecHeader\[ time=([0-9.eE+-]+), icomm=\d+, rank=(\d+), thread=\d+, "
    r"rectype=\d+ \]")
BARE = re.compile(r"RecBare\[ etype=(-?\d+) \]")
DEFSTATE = re.compile(
    r"RecDefState\[ stateID=\d+, startetype=(\d+), finaletype=(\d+), "
    r"color=\w+, name=(.*), format=(\w+) \]")

ORDER = [
    "Setup / grid", "Generate A, B", "Distribute A", "Distribute B",
    "Compute C_block", "Gather C", "Check / report",
    "MPI_Cart_create", "MPI_Cart_coords", "MPI_Comm_split_type",
    "MPI_Scatter", "MPI_Bcast", "MPI_Gatherv", "MPI_Comm_free",
]


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: profile_digest.py <файл.clog2> [файл_вывода.txt]")
    path = sys.argv[1]
    outfile = sys.argv[2] if len(sys.argv) > 2 else None

    out = subprocess.run(["java", "-jar", JAR, path],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    text = out.stdout.decode("latin-1", "replace")

    states = {}   # startetype -> (name, finaletype)
    finmap = {}   # finaletype -> name
    for m in DEFSTATE.finditer(text):
        st, ft, name = int(m.group(1)), int(m.group(2)), m.group(3).strip()
        states[st] = (name, ft)
        finmap[ft] = name

    sums = {}     # name -> [сумма, макс, вызовов]
    opens = {}    # rank -> {startetype: время}
    wall = {}     # rank -> [первое, последнее]
    cur_t, cur_rank = None, None
    for line in text.splitlines():
        h = HEADER.search(line)
        if h:
            cur_t = float(h.group(1))
            cur_rank = int(h.group(2))
            continue
        b = BARE.search(line)
        if not b or cur_t is None:
            continue
        # реальное событие: обновляем стену времени ранга
        t, rank = cur_t, cur_rank
        if rank in wall:
            wall[rank][1] = t
        else:
            wall[rank] = [t, t]
        e = int(b.group(1))
        if e in states:
            opens.setdefault(rank, {})[e] = t
        elif e in finmap:
            name = finmap[e]
            st = [k for k, v in states.items() if v[1] == e]
            d = t - opens[rank].pop(st[0], t) if rank in opens else 0.0
            # MPE пишет пустые пары ~100 нс на каждый описанный
            # state во всех рангах (артефакт MPE_Describe_state) --
            # их в сводку не берем
            if d < 1e-6:
                continue
            s = sums.setdefault(name, [0.0, 0.0, 0])
            s[0] += d
            s[1] = max(s[1], d)
            s[2] += 1

    lines = []
    lines.append("=== %s ===" % os.path.basename(path))
    lines.append("процессов: %d" % len(wall))
    lines.append("")
    lines.append("%-18s %12s %14s %8s" %
                 ("стадия", "сумма, с", "макс на ранг, с", "записей"))
    for name in ORDER:
        if name in sums:
            total, mx, cnt = sums[name]
            lines.append("%-18s %12.4f %14.4f %8d" % (name, total, mx, cnt))
    for name in sorted(sums):
        if name not in ORDER:
            total, mx, cnt = sums[name]
            lines.append("%-18s %12.4f %14.4f %8d" % (name, total, mx, cnt))
    lines.append("")
    lines.append("примечание: MPI-состояния (Bcast/Gatherv) -mpilog логирует "
                 "внутренние")
    lines.append("вызовы, поэтому записей может быть больше, чем вызовов из "
                 "кода")
    lines.append("(реально: %d Scatter, %d Bcast, %d Gatherv для сетки 4x4)"
                 % (8, 8, 5))
    lines.append("")
    if wall:
        wt = [v[1] - v[0] for v in wall.values()]
        lines.append("стена времени на ранг: min=%.3f s, avg=%.3f s, max=%.3f s"
                     % (min(wt), sum(wt) / len(wt), max(wt)))
    result = "\n".join(lines) + "\n"
    sys.stdout.write(result)
    if outfile:
        with open(outfile, "w") as f:
            f.write(result)
        print("сохранено: %s" % outfile)


if __name__ == "__main__":
    main()
