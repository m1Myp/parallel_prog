#!/bin/bash
# Исследование производительности lab3 (умножение матриц, MPI 2D-решетка).
#
#   1) время работы при числе ядер 1, 2, 4, 8, 16, 32
#      (решетка подбирается максимально квадратной: 1x1, 2x1, 2x2, 4x2, 4x4, 8x4);
#   2) форма решетки при фиксированном np=16: 16x1, 8x2, 4x4, 2x8, 1x16
#      (временно выключено: GRIDS=1 -- включить обратно).
#
# Каждая точка прогоняется REPEATS раз, в таблицу уходит лучшее время.
# Результат: results/study.csv (одна строка на точку).
# Графики (время/ускорение/эффективность + форма решетки): make plots.
#
# Переопределяются через окружение:
#   N1, N2, N3   -- размеры матриц (по умолчанию 20000 500 20000);
#   NP_MAX       -- максимальное число ядер в исследовании 1 (16 или 32);
#   REPEATS      -- повторов на точку (по умолчанию 2);
#   BIN          -- бинарь для запуска (по умолчанию ./lab3);
#   CSV          -- файл результатов (по умолчанию results/study.csv);
#   BUILD        -- 1 = собрать перед прогоном (make -s), 0 = не собирать
#                   (по умолчанию 1; собирает с текущим KERNEL);
#   GRIDS        -- 1 = делать исследование формы решетки при np=16,
#                   0 = пропустить (по умолчанию 0, временно выключено);
#   MPIRUN_FLAGS -- доп. флаги mpirun.
set -e
cd "$(dirname "$0")"

N1=${N1:-20000}
N2=${N2:-500}
N3=${N3:-20000}
NP_MAX=${NP_MAX:-32}
REPEATS=${REPEATS:-2}
BIN=${BIN:-./lab3}
CSV=${CSV:-results/study.csv}
BUILD=${BUILD:-1}
GRIDS=${GRIDS:-0}
MPIRUN_FLAGS=${MPIRUN_FLAGS:---oversubscribe}

mkdir -p "$(dirname "$CSV")"
echo "tag,n1,n2,n3,p1,p2,np,flops,time,check" > "$CSV"

if [ "$BUILD" != "0" ]; then
    make -s ${KERNEL:+KERNEL=$KERNEL}
fi

run_point() {
    local tag=$1 np=$2 p1=$3 p2=$4
    local best="" t out
    echo "== $tag: np=$np сетка=${p1}x${p2} (n1=$N1 n2=$N2 n3=$N3) =="
    for ((r = 1; r <= REPEATS; r++)); do
        out=$(mpirun $MPIRUN_FLAGS -np "$np" "$BIN" "$N1" "$N2" "$N3" "$p1" "$p2" 2>&1 \
                | grep '^RESULT ' | tail -1)
        if [ -z "$out" ]; then
            echo "!! нет строки RESULT для $tag np=$np (проверьте mpirun/размеры)" >&2
            return 1
        fi
        t=$(echo "$out" | sed -n 's/.*time=\([0-9.]*\).*/\1/p')
        if [ -z "$best" ] || awk -v a="$t" -v b="$best" 'BEGIN { exit !(a < b) }'; then
            best=$t
        fi
        echo "   запуск $r: time=$t s"
    done
    { printf '%s,' "$tag"; echo "$out" | sed 's/^RESULT //' | tr ' ' ','; } >> "$CSV"
    echo "   лучшее: $best s -> $CSV"
}

echo "-----------------------------------"
echo "исследование 1: число ядер 1..$NP_MAX"
echo "-----------------------------------"
run_point np 1  1 1
run_point np 2  2 1
run_point np 4  2 2
run_point np 8  4 2
if [ "$NP_MAX" -ge 16 ]; then
    run_point np 16 4 4
fi
if [ "$NP_MAX" -ge 32 ]; then
    run_point np 32 8 4
fi

if [ "$GRIDS" = "1" ]; then
    echo "-----------------------------------"
    echo "исследование 2: форма решетки, np=16"
    echo "-----------------------------------"
    run_point grid 16 16 1
    run_point grid 16 8 2
    run_point grid 16 4 4
    run_point grid 16 2 8
    run_point grid 16 1 16
else
    echo "исследование 2 (форма решетки) пропущено (GRIDS=0)"
fi

echo
echo "Готово: $CSV"
echo "Автографики: python3 plot_results.py $CSV <каталог>"
