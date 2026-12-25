#!/bin/bash
# Замеры времени, ускорения и эффективности распараллеливания:
# P = 1, 2, 4, 8, 16 процессов (2D-декомпозиция, авто-решетка).
#
# Использование: ./run_scaling.sh [N] [iters]
#   N     - размер области (по умолчанию 4096)
#   iters - число поколений (по умолчанию 1000)
set -e
N=${1:-4096}
ITERS=${2:-1000}
RES=results
mkdir -p $RES
echo "P,Px,Py,time,compute,wait,cps" > $RES/times.csv

for p in 1 2 4 8 16; do
  echo "=== P=$p (N=$N, iters=$ITERS) ==="
  if [ "$p" = "1" ]; then
    OUT=$(./life_mpi -n $N -iters $ITERS 2>/dev/null)
  else
    OUT=$(mpirun -np $p ./life_mpi -n $N -iters $ITERS 2>/dev/null)
  fi
  echo "$OUT" | grep -E "время|профиль|доля" | sed 's/^/  /'
  LINE=$(echo "$OUT" | grep '^RESULT' | tail -1)
  PX=$(echo "$LINE" | awk '{for(i=1;i<=NF;i++) if($i~/^Px=/) print substr($i,4)}')
  PY=$(echo "$LINE" | awk '{for(i=1;i<=NF;i++) if($i~/^Py=/) print substr($i,4)}')
  T=$(echo "$LINE"    | awk '{for(i=1;i<=NF;i++) if($i~/^time=/)    print substr($i,6)}')
  C=$(echo "$LINE"    | awk '{for(i=1;i<=NF;i++) if($i~/^compute=/) print substr($i,9)}')
  WT=$(echo "$LINE"   | awk '{for(i=1;i<=NF;i++) if($i~/^wait=/)    print substr($i,6)}')
  CPS=$(echo "$LINE"  | awk '{for(i=1;i<=NF;i++) if($i~/^cps=/)     print substr($i,5)}')
  echo "$p,$PX,$PY,$T,$C,$WT,$CPS" >> $RES/times.csv
done

/usr/bin/python3 plot_scaling.py $RES/times.csv
echo "Готово. Таблица: $RES/times.csv, график: $RES/scaling.png"
