#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Сравнение трех вариантов оптимизации lab3:
читает results/study_v{1,2,3}.csv (заполняет variant_run.sh) и печатает
сводную таблицу: время на 1 и 16 ядрах, ускорение, эффективность,
GFLOPS на 16 ядрах и относительный выигрыш каждого шага оптимизации.

Запуск: python3 compare_variants.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

NAMES = {
    1: "V1 нативный базовый (без блочности)",
    2: "V2 + L2-кеш (плитка под L2, разворот)",
    3: "V3 + L2-кеш + AVX2 (FMA-регистры)",
}
HEADER = ["tag", "n1", "n2", "n3", "p1", "p2", "np", "flops", "time", "check"]


def load(k):
    path = os.path.join(HERE, "results", "study_v%d.csv" % k)
    if not os.path.exists(path):
        return None
    rows = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("tag,"):
                continue
            vals = line.split(",")
            rec = {}
            for i, key in enumerate(HEADER):
                rec[key] = vals[i].split("=", 1)[1] if "=" in vals[i] else vals[i]
            rec["np"] = int(rec["np"])
            rec["p1"] = int(rec["p1"])
            rec["p2"] = int(rec["p2"])
            rec["n1"] = int(rec["n1"])
            rec["n2"] = int(rec["n2"])
            rec["n3"] = int(rec["n3"])
            rec["time"] = float(rec["time"])
            rec["flops"] = float(rec["flops"])
            rows[(rec["tag"], rec["np"], rec["p1"], rec["p2"])] = rec
    return rows


def main():
    data = {}
    for k in (1, 2, 3):
        d = load(k)
        if d is not None:
            data[k] = d
    if not data:
        sys.exit("нет results/study_v{1,2,3}.csv -- сначала: bash run_all_variants.sh")

    # размеры и flops берем из первого найденного файла
    first = data[min(data)]
    r0 = first[("np", 1, 1, 1)] if ("np", 1, 1, 1) in first else next(iter(first.values()))
    n1, n2, n3, flops = r0["n1"], r0["n2"], r0["n3"], r0["flops"]

    print("Размеры: A %dx%d, B %dx%d, C %dx%d, flops=%.3e" %
          (n1, n2, n2, n3, n1, n3, flops))
    print()
    hdr = "%-34s %10s %12s %8s %8s %12s" % (
        "вариант", "t(1 ядр),с", "t(16 яр),с", "S(16)", "E(16)", "GFLOPS(16 яр)")
    print(hdr)
    print("-" * len(hdr))
    res = {}
    for k in (1, 2, 3):
        if k not in data:
            continue
        d = data[k]
        t1 = d[("np", 1, 1, 1)]["time"]
        t16 = d[("np", 16, 4, 4)]["time"]
        s16 = t1 / t16
        e16 = s16 / 16.0
        gf = flops / (t16 * 16.0) / 1e9
        res[k] = (t1, t16)
        print("%-34s %10.3f %12.3f %8.2f %8.3f %12.2f" %
              (NAMES[k], t1, t16, s16, e16, gf))
    print()
    if 1 in res and 2 in res:
        print("Выигрыш V2/V1 (блочность для L2):     x%.2f быстрее на 1 ядре" %
              (res[1][0] / res[2][0]))
    if 2 in res and 3 in res:
        print("Выигрыш V3/V2 (AVX2-регистры):        x%.2f быстрее на 1 ядре" %
              (res[2][0] / res[3][0]))
    if 1 in res and 3 in res:
        print("Итого V3/V1:                          x%.2f быстрее на 1 ядре" %
              (res[1][0] / res[3][0]))


if __name__ == "__main__":
    main()
