#!/usr/bin/env python3
# Построение графиков: время, ускорение, эффективность от числа процессов.
import sys
import os
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'results/times.csv'
rows = list(csv.DictReader(open(path)))
P = [int(r['P']) for r in rows]
t = [float(r['time']) for r in rows]
speed = [t[0] / x for x in t]
eff = [s / p for s, p in zip(speed, P)]

outdir = os.path.dirname(path) or '.'
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))

ax[0].plot(P, t, 'o-', color='#2b7bba')
ax[0].set_xlabel('число процессов')
ax[0].set_ylabel('время, с')
ax[0].set_title('Время работы')
ax[0].grid(alpha=0.3)

ax[1].plot(P, speed, 's-', color='#2a9d3f')
ax[1].plot(P, P, 'k--', alpha=0.4, label='идеальное')
ax[1].set_xlabel('число процессов')
ax[1].set_ylabel('ускорение, раз')
ax[1].set_title('Ускорение')
ax[1].legend()
ax[1].grid(alpha=0.3)

ax[2].plot(P, eff, '^-', color='#c0392b')
ax[2].axhline(1.0, color='k', ls='--', alpha=0.4)
ax[2].set_xlabel('число процессов')
ax[2].set_ylabel('эффективность')
ax[2].set_title('Эффективность распараллеливания')
ax[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(outdir, 'scaling.png')
plt.savefig(out, dpi=130)
print('График сохранён:', out)
print(f"{'P':>3}  {'Px x Py':>8}  {'время, с':>10}  {'ускорение':>10}  {'эфф., %':>8}")
for i in range(len(P)):
    print(f"{P[i]:>3}  {'':>8}  {t[i]:>10.3f}  {speed[i]:>10.3f}  {eff[i]*100:>8.1f}")
