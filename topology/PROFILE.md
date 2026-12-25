# Профилирование lab3 (MPE2 → .clog2 → Jumpshot)

Postmortem-профилирование MPI-программы `lab3` (умножение матриц на 2D-решете):
пишется один файл `prof/lab3.clog2`, который открывается в Jumpshot. Обычная
сборка (`make`) работает без изменения поведения.

## 1. Что сделано в коде

| Файл | Назначение |
|---|---|
| `profiler.h` | Обёртки над API MPE (`mpe.h`). Без `-DPROFILE` — no-op. |
| `lab3.c` | Точки инструментации `prof_init/begin/end` + категории состояний. |
| `makefile` | Цели `profile`, `profile-run`, `profile-view`, `unprofile`. |

Пользовательские состояния (категории из `profiler.h`):

| Состояние | Цвет | Где |
|---|---|---|
| `Setup / grid` | navy | `MPI_Cart_create`, `MPI_Comm_split`, malloc |
| `Generate A, B` | tomato | генерация A и B (только ранг 0) |
| `Distribute A` | orange | `MPI_Scatter` A по `(x,0)` + `MPI_Bcast` вдоль y |
| `Distribute B` | green | `MPI_Scatter` B по `(0,y)` + `MPI_Bcast` вдоль x |
| `Compute C_block` | goldenrod | основной счет (блочный GEMM) |
| `Gather C` | purple | два `MPI_Gatherv` + локальная сборка строк |
| `Check / report` | gray | проверка блока C и вывод (ранг 0) |

При сборке с `-mpilog` MPE дополнительно сам логирует все вызовы
`MPI_Scatter`/`MPI_Bcast`/`MPI_Gatherv` — они появляются отдельными полосами,
а сообщения — стрелками между строками рангов.

## 2. Строки в Jumpshot

lab3 однопоточный (один поток на процесс), поэтому в Jumpshot
**Process View** — по одной строке на ранг (всего `size` строк, например 16
для решетки 4×4). `prof_init(rank)` вызывается один раз в main после
`MPI_Init`: он делает `MPE_Init_log` и описывает пользовательские состояния.

## 3. Сборка и запуск

MPE2 установлен в `~/mpe2` (тот же, что использовался для lab2).

```bash
cd /mnt/sda1/timur/lab3
make profile-run                 # = mpecc -mpicc=mpicc -mpilog + -DPROFILE,
                                  #   mpirun -np 16 ./lab3 20000 500 20000 4 4
# другие параметры:
make profile-run NP=16 ARGS="20000 500 20000 4 4" PROF_LOG=lab3_big
# профили по вариантам оптимизации (16 ядер, 4x4):
make profile-run KERNEL=1 NP=16 PROF_LOG=lab3_v1 ARGS="5000 500 5000 4 4"
make profile-run KERNEL=2 NP=16 PROF_LOG=lab3_v2 ARGS="5000 500 5000 4 4"
make profile-run KERNEL=3 NP=16 PROF_LOG=lab3_v3 ARGS="5000 500 5000 4 4"
```

Результат — один файл `prof/lab3.clog2` (в `MPI_Finalize` MPE сам сливает
локальные логи всех рангов; имя задаётся `MPE_LOGFILE_PREFIX`, дефолт —
`lab3`). Переопределяются: `NP`, `ARGS`, `PROF_LOG`, `MPE_HOME`, `KERNEL`.
Каталог `prof/` при повторных прогонах **не очищается**, поэтому логи
разных вариантов (`lab3.clog2`, `lab3_v1..v3.clog2`) хранятся рядом —
их можно открыть в Jumpshot и сравнить (у V1 полоса `Compute C_block`
самая длинная, у V3 — в ~4.9 раза короче).

Открыть:

```bash
make profile-view
# либо
java -jar /tmp/mpe2-2.4.9b/src/slog2sdk/lib/jumpshot_launcher.jar
```

Быстрая проверка содержимого без GUI:

```bash
java -jar /tmp/mpe2-2.4.9b/src/slog2sdk/lib/clog2print.jar prof/lab3.clog2
```

## 4. Чего ждать на таймлайнe (np=16, сетка 4x4)

- В начале: `Setup / grid` (navy) у всех, затем `Generate A, B` (tomato)
  — только у ранга 0.
- `Distribute A` (orange): стрелки `MPI_Scatter` от ранга 0 вниз по первой
  колонке сетки, затем `MPI_Bcast` — веер вправо вдоль каждой строки.
- `Distribute B` (green): зеркально — `MPI_Scatter` от ранга 0 вправо по
  первой строке, затем `MPI_Bcast` вниз вдоль каждой колонки.
- `Compute C_block` (goldenrod) — самая длинная полоса; у всех рангов
  примерно одинаковая длина (нагрузка сбалансирована), заканчиваются
  почти одновременно.
- `Gather C` (purple): стрелки `MPI_Gatherv` — сначала влево к первой
  колонке (строки), затем вверх к рангу 0.
- В конце: `Check / report` (gray) — только у ранга 0.

Именно сопоставление полос и стрелок показывает топологию 2D-сетки: данные
расходятся сначала по одному измерению (Scatter), затем по второму (Bcast),
а результат собирается обратным порядком — это и есть «декартова
топология» в действии.

## 5. Ограничения и заметки

- Обычный `make` и `make profile` нельзя чередовать без `make clean`
  (в makefile это учтено штампом `.mode-*`: `unprofile`/`profile`
  сами чистят).
- `MPI_Finalize` должен наступить, чтобы MPE слил логи; если прогон
  завис — в `.clog2` будет неполная картина, по стрелкам видно, кто не дошёл.
- Профилирующий прогон идет в тех же размерах, что и исследование:
  20000x500x20000 на 16 ядрах (4x4) — ~5 с; профили вариантов
  `lab3_v1..v3` — в размерах 5000x500x5000 (на 16 ядрах ~1.4/0.7/0.3 с).
