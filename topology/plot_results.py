#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Автографики для lab3 (умножение матриц, MPI 2D-решетка).

Читает results/study.csv (заполняется run_study.sh / `make study`) и
строит классические графики для лабораторного отчета:

  plots/time_vs_np.png       -- время работы от числа ядер (+ идеальная прямая);
  plots/speedup_vs_np.png    -- ускорение от числа ядер (+ идеальное ускорение);
  plots/efficiency_vs_np.png -- эффективность распараллеливания от числа ядер;
  plots/time_vs_grid.png     -- время от формы решетки p1 x p2 при фикс. np=16.

На экран дополнительно печатается сводная таблица (np, время, ускорение,
эффективность) -- ее можно перенести в отчет.

Запуск:  make plots
         или python3 plot_results.py [файл.csv] [каталог_выхода] [тег]
         (по умолчанию: results/study.csv, plots/, без тега;
          тег добавляется в заголовки графиков -- например "V1: нативный")
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# "классика": белый фон, сетка, читаемые подписи
plt.rcParams.update({
    "font.size": 12,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "axes.unicode_minus": False,
})

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "study.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "plots")
TAG = sys.argv[3] if len(sys.argv) > 3 else ""


def title(t):
    """Если задан тег варианта -- добавляем его в заголовок графика."""
    return (TAG + "\n" + t) if TAG else t

HEADER = ["tag", "n1", "n2", "n3", "p1", "p2", "np", "flops", "time", "check"]


def load():
    if not os.path.exists(CSV):
        sys.exit("нет %s -- сначала запустите: make study" % CSV)
    rows = []
    with open(CSV) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("tag,"):
                continue
            vals = line.split(",")
            rec = {}
            for i, key in enumerate(HEADER):
                v = vals[i]
                # значение может быть записано как "key=value" -- отбрасываем ключ
                rec[key] = v.split("=", 1)[1] if "=" in v else v
            rec["np"] = int(rec["np"])
            rec["p1"] = int(rec["p1"])
            rec["p2"] = int(rec["p2"])
            rec["n1"] = int(rec["n1"])
            rec["n2"] = int(rec["n2"])
            rec["n3"] = int(rec["n3"])
            rec["time"] = float(rec["time"])
            rows.append(rec)
    return rows


def main():
    rows = load()
    np_rows = sorted([r for r in rows if r["tag"] == "np"], key=lambda r: r["np"])
    grid_rows = [r for r in rows if r["tag"] == "grid"]
    if not np_rows:
        sys.exit("в study.csv нет точек с tag=np")
    if len(np_rows) < 2:
        sys.exit("мало точек np (нужно >= 2), перезапустите make study")

    n1, n2, n3 = np_rows[0]["n1"], np_rows[0]["n2"], np_rows[0]["n3"]
    flops = 2.0 * n1 * n2 * n3
    base = [r for r in np_rows if r["np"] == 1]
    t1 = base[0]["time"] if base else np_rows[0]["time"]

    npv = [r["np"] for r in np_rows]
    tv = [r["time"] for r in np_rows]
    speedup = [t1 / t for t in tv]
    eff = [s / n for s, n in zip(speedup, npv)]

    os.makedirs(OUT, exist_ok=True)
    size_s = "n1=%d, n2=%d, n3=%d" % (n1, n2, n3)

    # --- таблица в stdout (для отчета) -------------------------------------
    print("Умножение матриц A(%dx%d) x B(%dx%d), C %dx%d, flops=%.3e" %
          (n1, n2, n2, n3, n1, n3, flops))
    print("время на 1 ядре: %.3f s" % t1)
    print()
    print("%-6s %-8s %-10s %-10s" % ("np", "time, s", "speedup", "efficiency"))
    for r, s, e in zip(np_rows, speedup, eff):
        print("%-6d %-8.3f %-10.2f %-10.3f" % (r["np"], r["time"], s, e))
    print()

    # --- график 1: время от числа ядер --------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(npv, tv, "o-", color="tab:blue", label="фактическое")
    ax.plot(npv, [t1 / n for n in npv], "k--", alpha=0.6, label="идеальное (T1/n)")
    ax.set_xlabel("Число ядер (процессов)")
    ax.set_ylabel("Время, с")
    ax.set_title(title("Время умножения матриц от числа ядер\n(%s)" % size_s))
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "time_vs_np.png"))
    plt.close(fig)

    # --- график 2: ускорение -------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(npv, speedup, "s-", color="tab:blue", label="фактическое")
    ax.plot(npv, npv, "k--", alpha=0.6, label="идеальное (S = n)")
    ax.set_xlabel("Число ядер (процессов)")
    ax.set_ylabel("Ускорение S")
    ax.set_title(title("Ускорение от числа ядер\n(%s)" % size_s))
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "speedup_vs_np.png"))
    plt.close(fig)

    # --- график 3: эффективность ---------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(npv, eff, "d-", color="tab:green", label="фактическая")
    ax.axhline(1.0, color="k", ls="--", alpha=0.6, label="идеальная (E = 1)")
    ax.set_ylim(0, max(1.1, 1.05 * max(eff)))
    ax.set_xlabel("Число ядер (процессов)")
    ax.set_ylabel("Эффективность E")
    ax.set_title(title("Эффективность распараллеливания от числа ядер\n(%s)" % size_s))
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "efficiency_vs_np.png"))
    plt.close(fig)

    # --- график 4: форма решетки при фиксированном np -------------------------
    if grid_rows:
        order = {(r["p1"], r["p2"]): i for i, r in enumerate(grid_rows)}
        grid_rows.sort(key=lambda r: order[(r["p1"], r["p2"])])
        np16 = grid_rows[0]["np"]
        labels = ["%dx%d" % (r["p1"], r["p2"]) for r in grid_rows]
        gt = [r["time"] for r in grid_rows]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(labels, gt, color="tab:orange")
        for i, t in enumerate(gt):
            ax.text(i, t, "%.2f" % t, ha="center", va="bottom", fontsize=10)
        ax.set_xlabel("Форма решетки p1 x p2 (x -- полосы A, y -- полосы B)")
        ax.set_ylabel("Время, с")
        ax.set_title(title("Время от формы решетки при np=%d\n(%s)" % (np16, size_s)))
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "time_vs_grid.png"))
        plt.close(fig)
        print("форма решетки, np=%d:" % np16)
        for r, t in zip(grid_rows, gt):
            print("  %3dx%-3d  %8.3f s" % (r["p1"], r["p2"], t))
        print()

    print("графики сохранены в %s:" % OUT)
    for name in ("time_vs_np.png", "speedup_vs_np.png",
                 "efficiency_vs_np.png", "time_vs_grid.png"):
        p = os.path.join(OUT, name)
        if os.path.exists(p):
            print("  " + p)


if __name__ == "__main__":
    main()
