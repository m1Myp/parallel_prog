# lab3: умножение матриц в MPI, 2D-решетка (декартова топология).
#
#   make              -- обычная сборка (mpicc)
#   make KERNEL=1|2|3 -- вариант вычислительного ядра
#                        (1 = нативный, 2 = +L2-блочность, 3 = +L2+AVX2)
#   make profile      -- профилирующая сборка (MPE2: mpecc -mpilog -DPROFILE)
#   make profile-run  -- собрать профилируемый бинарь и запустить:
#                        [NP=16] [ARGS="n1 n2 n3 p1 p2"] [PROF_LOG=lab3]
#                        результат: prof/lab3.clog2
#   make profile-view -- открыть Jumpshot
#   make unprofile    -- вернуться к обычной сборке
#   make study        -- исследование производительности -> results/study.csv
#   make plots        -- автографики из results/study.csv -> plots/*.png
#   make clean
#
# Внимание: обычную и профилирующую сборку нельзя чередовать
# без make clean (за это отвечает промежуточный штамп .mode-*).

.DEFAULT_GOAL := all

TARGET = lab3
CC     = mpicc
# -march=native: включает AVX2+FMA (векторные скалярные произведения dot_n)
# KERNEL -- вариант вычислительного ядра (make KERNEL=1|2|3, по умолчанию 3):
#   1 -- нативный базовый (без блочности, скаляр);
#   2 -- L2-кеш (плитка под L2, скаляр, разворот);
#   3 -- L2-кеш + AVX2 (блочность + FMA-регистры).
KERNEL ?= 3
CFLAGS = -Wall -Wextra -O2 -march=native -DLAB3_KERNEL=$(KERNEL)

SRCS = lab3.c
OBJS = $(SRCS:.c=.o)
DEPS = $(SRCS:.c=.d)

# Режим сборки: normal | profile. Штамп заставляет пересобрать .o
# при переключении между обычной и профилирующей сборкой.
BUILD_MODE = normal
MODE_OK = .mode-$(BUILD_MODE)

$(MODE_OK):
	rm -f .mode-normal .mode-profile
	touch $@

$(OBJS): $(MODE_OK)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) $^ -o $@ -lm

%.o: %.c
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

-include $(DEPS)

clean:
	rm -f $(OBJS) $(DEPS) $(TARGET) .mode-normal .mode-profile

# ---------------------------------------------------------------------------
# Профилирующая сборка: MPE2 -> prof/lab3.clog2 -> Jumpshot
# ---------------------------------------------------------------------------
# MPE_CC - компилятор MPE. MPE2 ставит mpecc; для C переключаем его на mpicc:
#   mpecc -mpicc=mpicc -mpilog  (MPI-вызовы + пользовательские состояния)
# MPE_HOME - куда установлен MPE2 (по умолчанию $HOME/mpe2), можно переопределить:
#   make profile MPE_HOME=/opt/mpe2
MPE_HOME  ?= $(HOME)/mpe2
MPE_CC    ?= $(MPE_HOME)/bin/mpecc -mpicc=mpicc -mpilog
PROF_DEFS ?= -DPROFILE

# Профилирующий прогон: по умолчанию -- 16 ядер (4x4), 20000x500x20000
# (на 16 ядрах ~5 c -- таймлайн хорошо читается);
# другой размер: make profile-run NP=16 ARGS="n1 n2 n3 p1 p2"
NP       ?= 16
ARGS     ?= 20000 500 20000 4 4
PROF_LOG ?= lab3
SLOG2SDK ?= /tmp/mpe2-2.4.9b/src/slog2sdk

profile:
	$(MAKE) clean
	$(MAKE) all CC="$(MPE_CC)" CFLAGS="$(CFLAGS) $(PROF_DEFS)" BUILD_MODE=profile

# prof/ НЕ чистим целиком: clog2 разных вариантов (lab3_v1/v2/v3)
# должны храниться рядом; имя лога задается PROF_LOG.
profile-run: profile
	mkdir -p prof
	cd prof && MPE_LOGFILE_PREFIX=$(PROF_LOG) mpirun -np $(NP) ../$(TARGET) $(ARGS)
	@echo "--- файлы в каталоге prof:"
	@ls -la prof/

profile-view:
	java -jar $(SLOG2SDK)/lib/jumpshot_launcher.jar

# Вернуть обычную сборку
unprofile:
	$(MAKE) clean
	$(MAKE) all

# ---------------------------------------------------------------------------
# Исследование производительности + автографики
# ---------------------------------------------------------------------------
# Переопределяются, например:
#   make study KERNEL=1 CSV=results/study_v1.csv NP_MAX=16
#   make plots PLOT_CSV=results/study_v1.csv PLOT_OUT=plots_v1 PLOT_TAG="V1: ..."
BIN      ?= ./lab3
CSV      ?= results/study.csv
NP_MAX   ?= 32
REPEATS  ?= 2
GRIDS    ?= 0
PLOT_CSV ?= results/study.csv
PLOT_OUT ?= plots
PLOT_TAG ?=
export KERNEL BIN CSV NP_MAX REPEATS GRIDS

study:
	bash run_study.sh

plots:
	python3 plot_results.py $(PLOT_CSV) $(PLOT_OUT) $(PLOT_TAG)

.PHONY: all clean profile profile-run profile-view unprofile study plots
