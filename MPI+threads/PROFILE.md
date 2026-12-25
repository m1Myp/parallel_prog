# Профилирование lab2 (MPE2 → .clog2 → Jumpshot)

Postmortem-профилирование MPI + POSIX-threads программы: пишется один
файл `prof/lab2.clog2`, который открывается в Jumpshot. Обычная
сборка (`make`) работает без изменения поведения.

## 1. Что сделано в коде

| Файл | Назначение |
|---|---|
| `profiler.h` | Обёртки над API MPE (`mpe.h`). Без `-DPROFILE` — no-op. |
| `lab2.c` | Точки инструментации `prof_init/begin/end` + категории состояний. |
| `makefile` | Цели `profile`, `profile-run`, `profile-view`, `unprofile`. |

Пользовательские состояния (категории из `profiler.h`):

| Состояние | Цвет | Где |
|---|---|---|
| `Setup / init` | navy | инициализация, запуск потоков (main) |
| `Task generate` | tomato | `fillList` — генерация заданий итерации |
| `Compute` | goldenrod | выполнение задания, цикл sqrt (worker) |
| `Request work` | orange | round-robin запросы работы у соседей (worker) |
| `Reply to request` | purple | обработка чужого запроса (listener) |
| `Iteration barrier` | turquoise | обмен DONE/START (worker + listener) |
| `Final reduce` | gray | финальный `MPI_Allreduce` и вывод (main) |

При сборке с `-mpilog` MPE дополнительно сам логирует все вызовы
`MPI_Send`/`MPI_Recv`/`MPI_Iprobe`/... — они появляются отдельными
полосами, а сообщения — стрелками между строками.

## 2. Потоки: каждый поток — отдельная строка

MPE2 2.4.9b знает про потоки: каждый поток при первом логировании
получает свой локальный thread-ID (TLS), а при `MPI_Finalize`
`MPE_Finish_log` делает `MPE_Log_thread_sync` — в итоговом `.clog2`
поле `max_thread_count=3` (main, listener, worker). В Jumpshot
режим **Process-Thread View** рисует по 3 строки на каждый ранг
(всего `size * 3`): видно, как worker считает/запрашивает работу,
пока listener параллельно отвечает на запросы соседей, — то, ради
чего потоки и заведены.

Поэтому `prof_init(rank)` вызывается в самом начале **каждого**
потока: так пользовательские состояния описываются для строки
конкретного потока (MPE привязывает определения состояний к
thread-ID). `MPE_Init_log()` срабатывает только при первом вызове
— в главном потоке, после `MPI_Init_thread`, до создания потоков.

Потокобезопасность: все функции записи MPE2 этой версии
внутренне сериализованы (`MPE_Thread_mutex`), дополнительно
блокировать не нужно. (Собственные MPI-вызовы lab2 дополнительно
идут через общий `mpiLock` — это требование корректности при
`MPI_THREAD_SERIALIZED`, см. комментарий в `lab2.c`.)

## 3. Сборка и запуск

MPE2 установлен в `~/mpe2` (построен и запатчен под OpenMPI 4.0.3;
установка — в `~/2026/profiling/FASmultigrid_profile/PROFILE.md`).

```bash
cd /mnt/sda1/timur
make profile                 # = mpecc -mpicc=mpicc -mpilog + -DPROFILE
make profile-run NP=4        # сборка + mpirun -np 4 в каталоге prof/
```

Результат — один файл `prof/lab2.clog2` (в `MPI_Finalize` MPE сам
сливает локальные логи всех рангов; имя задаётся
`MPE_LOGFILE_PREFIX`, дефолт — `lab2`). Переопределяются:
`NP`, `PROF_LOG`, `MPE_HOME`.

Открыть:
```bash
make profile-view
# либо
java -jar /tmp/mpe2-2.4.9b/src/slog2sdk/lib/jumpshot_launcher.jar
```

Быстрая проверка содержимого без GUI:
```bash
java -jar /tmp/mpe2-2.4.9b/src/slog2sdk/lib/clog2print.jar prof/lab2.clog2
```

## 4. Чего ждать на таймлайне (np=4, 10 итераций)

- Строки `<rank> / thread 0` (main): почти пустые — `Setup / init`
  в начале, `Final reduce` в конце; MPI-полосы `MPI_Allreduce`.
- Строки `<rank> / thread 1` (listener): штриховка `MPI_Iprobe`
  (опрос входящих), вспышки `Reply to request` и
  `Iteration barrier`, стрелки `MPI_Recv`/`MPI_Send`.
- Строки `<rank> / thread 2` (worker): длинные `Compute`
  (золотые) с перерывами на `Request work` (оранжевые) и
  `Iteration barrier` (бирюзовые); `Task generate` между
  барьерами.

Именно сопоставление этих трёх строк одного ранга и стрелок между
рангами показывает работу динамического распределения: "волна"
нагрузки (правило `abs(rank - (iter % size))`) смещается от ранга
к рангу, свободный ранг запрашивает работу у занятых, а
listener отвечает на запросы не прерывая счёт.

## 5. Ограничения и заметки

- Обычный `make` и `make profile` нельзя чередовать без `make clean`
  (в makefile это учтено штампом `.mode-*`: `unprofile`/`profile`
  сами чистят).
- Ограничители времени/итераций из примера FASmultigrid
  (`PROF_SECONDS`, `PROF_ITERS`) сюда не переносятся: ранг не может
  выйти из протокола DONE/START в одиночку — остальные зависнут в
  `MPI_Iprobe`/ожидании. Прогон короткий (фиксированные
  `ITER_COUNT` итераций), лимиты не нужны.
- Если `MPI_Finalize` не наступает — прогон завис: пришлите вывод
  целиком, по стрелкам/полосам видно, кто не дошёл.
