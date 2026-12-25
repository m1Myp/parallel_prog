#!/bin/bash
# Полный прогон всех трех вариантов оптимизации lab3:
#   для каждого V1, V2, V3:
#     - исследование (np 1..16 + формы решетки при np=16) -> results/study_vK.csv,
#       графики -> plots_vK/;
#     - актуальная программа под MPE2 на 16 ядрах -> prof/lab3_vK.clog2;
#     - валидирующий НЕРАНДОМНЫЙ тесткейс 4x4 (./lab3 -t) -> results/demo_vK.txt.
# Запуск максимум на 16 ядрах. Итоговая таблица сравнения: compare_variants.py.
set -e
cd "$(dirname "$0")"
mkdir -p results

echo "СТАРТ: $(date)"
for K in 1 2 3; do
    bash variant_run.sh "$K"
    echo
done
echo "КОНЕЦ: $(date)"
echo
echo "=========================== СРАВНЕНИЕ ВАРИАНТОВ ==========================="
python3 compare_variants.py
