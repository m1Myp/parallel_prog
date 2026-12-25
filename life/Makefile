# Лабораторная работа №4. Игра «Жизнь» на MPI.
# Декомпозиция 2D-области на «линейке» + асинхронный обмен halo-строк.
# Визуализация декомпозиции: Mongoose (mongoose.c/h из проекта FASmultigrid).

CC      = mpicc
CFLAGS  = -O2 -Wall
LDLIBS  = -lm -pthread

TARGET  = life_mpi

SRCS    = life_mpi.c viz.c mongoose.c

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CC) $(CFLAGS) $(SRCS) -o $(TARGET) $(LDLIBS)

clean:
	rm -f $(TARGET) *.o

.PHONY: all clean
