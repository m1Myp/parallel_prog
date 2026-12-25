# lab2: MPI + POSIX threads, динамическое распределение заданий.
#
#   make             -- обычная сборка (mpicc)
#   make profile     -- профилирующая сборка (MPE2: mpecc -mpilog -DPROFILE)
#   make profile-run [NP=4] [PROF_LOG=lab2]
#                    -- собрать профилируемый бинарь и запустить mpirun -np NP
#                       в каталоге prof/, в результате prof/<PROF_LOG>.clog2
#   make profile-view-- открыть Jumpshot
#   make unprofile   -- вернуться к обычной сборке
#   make clean
#
# Внимание: обычную и профилирующую сборку нельзя чередовать
# без make clean (за это отвечает промежуточный штамп .mode-*).

.DEFAULT_GOAL := all

TARGET = lab2
CC     = mpicc
CFLAGS = -Wall -Wextra -O2

SRCS = lab2.c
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
	$(CC) $(CFLAGS) $^ -o $@ -lm -lpthread

%.o: %.c
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

-include $(DEPS)

clean:
	rm -f $(OBJS) $(DEPS) $(TARGET) .mode-normal .mode-profile

# ---------------------------------------------------------------------------
# Профилирующая сборка: MPE2 -> prof/lab2.clog2 -> Jumpshot
# ---------------------------------------------------------------------------
# MPE_CC - компилятор MPE. MPE2 ставит mpecc; для C переключаем его на mpicc:
#   mpecc -mpicc=mpicc -mpilog  (MPI-вызовы + пользовательские состояния)
# MPE_HOME - куда установлен MPE2 (по умолчанию $HOME/mpe2), можно переопределить:
#   make profile MPE_HOME=/opt/mpe2
MPE_HOME  ?= $(HOME)/mpe2
MPE_CC    ?= $(MPE_HOME)/bin/mpecc -mpicc=mpicc -mpilog
PROF_DEFS ?= -DPROFILE

NP       ?= 4      # число процессов
PROF_LOG ?= lab2   # MPE_LOGFILE_PREFIX, без расширения -> prof/lab2.clog2
SLOG2SDK ?= /tmp/mpe2-2.4.9b/src/slog2sdk

profile:
	$(MAKE) clean
	$(MAKE) all CC="$(MPE_CC)" CFLAGS="$(CFLAGS) $(PROF_DEFS)" BUILD_MODE=profile

profile-run: profile
	rm -rf prof && mkdir -p prof
	cd prof && MPE_LOGFILE_PREFIX=$(PROF_LOG) mpirun -np $(NP) ../$(TARGET)
	@echo "--- файлы в каталоге prof:"
	@ls -la prof

profile-view:
	java -jar $(SLOG2SDK)/lib/jumpshot_launcher.jar

# Вернуть обычную сборку
unprofile:
	$(MAKE) clean
	$(MAKE) all

.PHONY: all clean profile profile-run profile-view unprofile
