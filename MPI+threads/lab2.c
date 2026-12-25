/*
 * Лабораторная работа: многопоточные приложения, POSIX Threads + MPI.
 *
 * Параллельная обработка списков независимых заданий с динамическим
 * перераспределением работы между процессами ("компьютерами").
 *
 * Каждый процесс имеет два потока:
 *   worker   -- забирает задания из локального списка и выполняет их;
 *               когда локальный список пуст, а глобальная итерация еще
 *               не закончилась, запрашивает работу у соседей
 *               (round-robin) и ожидает ответ;
 *   listener -- ожидает запросы работы от других процессов
 *               (MPI_ANY_SOURCE) и отвечает либо порцией заданий,
 *               либо сообщением "работы нет"; он же обслуживает
 *               барьер между итерациями.
 *
 * Протокол сообщений (во всех сообщениях -- номер итерации):
 *   TAG_REQ   : запрос работы            ReqMsg   {iter}
 *   TAG_WORK  : порция заданий           WorkMsg  {iter, n, done, task[n]}
 *   TAG_NONE  : "работы нет"             NoneMsg  {iter, done}
 *   TAG_DONE  : конец итерации (-> 0)    DoneMsg  {iter, done}
 *   TAG_START : разрешение новой итер.   StartMsg {iter}
 *
 * Поле done = число заданий, ВЫПОЛНЕННЫХ отправителем в текущей
 * итерации (переданные другому процессу задания считаются
 * выполненными получателем). Каждый процесс накапливает максимумы
 * известных ему значений done всех рангов (known[]). Сумма known[]
 * не превышает числа выполненных заданий глобально и равна общему
 * числу заданий итерации ровно тогда, когда все задания выполнены.
 *
 * Барьер между итерациями: процесс, закончивший итерацию, посылает
 * DONE процессу 0; процесс 0, собрав DONE от всех, рассылает START.
 * Никто не начинает новую итерацию, пока не обработаны все задания
 * предыдущей. (Барьер сделан сообщениями, а не MPI_Allreduce, чтобы
 * поток-слушатель мог отвечать на запросы работы в любой момент --
 * это важно, если MPI предоставил только MPI_THREAD_SERIALIZED.)
 *
 * Все MPI-вызовы сериализуются общим мьютексом mpiLock, при этом
 * ни один поток не удерживает его во время длительного ожидания
 * (ожидание ответа -- MPI_Iprobe в цикле), поэтому программа
 * корректна и при MPI_THREAD_SERIALIZED, и при MPI_THREAD_MULTIPLE.
 *
 * Сборка:  make            (обычная)
 *          make profile    (профилирующая: MPE2 -> prof/lab2.clog2 -> Jumpshot)
 * Запуск:  mpirun -np 4 ./lab2        (динамическое распределение)
 *          mpirun -np 4 ./lab2 -s     (статическое, для сравнения)
 *
 * Профилирование: см. profiler.h и PROFILE.md. Каждый поток
 * (main/worker/listener) каждой строки процессов рисуется в Jumpshot
 * отдельной дорожкой; MPI-вызовы логируются автоматически (-mpilog).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <pthread.h>
#include <mpi.h>

#include "profiler.h"

#define PER_RANK     300      /* заданий на процессор в итерацию   */
#define ITER_COUNT   10       /* число глобальных итераций         */
#define BASE_REPEAT  100000    /* базовый вес задания (повторений)  */
#define BATCH        8        /* заданий в одной порции            */

#define TAG_REQ   101
#define TAG_WORK  102
#define TAG_NONE  103
#define TAG_DONE  104
#define TAG_START 105

typedef struct { int repeatNum; int taskId; } Task;
typedef struct { int iter; } ReqMsg;
typedef struct { int iter; int n; int done; Task task[BATCH]; } WorkMsg;
typedef struct { int iter; int done; } NoneMsg;
typedef struct { int iter; int done; } DoneMsg;
typedef struct { int iter; } StartMsg;
union Reply { WorkMsg work; NoneMsg none; };

static int  rank, size;
static double globalRes = 0.0;       /* наша часть глобальной суммы */
static int  iterNum = 0;             /* текущая глобальная итерация */
static int  totalTasks;              /* всего заданий в итерации    */
static int  redist = 1;              /* 1 -- динамическое, 0 -- стат. */

static Task            *list;        /* локальный список заданий    */
static int              listCount = 0;
static pthread_mutex_t  lock;        /* list, listCount, done, known, ... */
static int              done = 0;    /* выполнено нами в итерации   */
static double           execTime = 0.0; /* чистое время счета (worker) */
static int              lastDone = 0;/* done по окончании пред. итерации */
static int              known[64];   /* макс. известные done по рангам */
static volatile int     running = 1;

/* барьер итераций */
static pthread_cond_t   condStart;
static int              started = 0;      /* получено START           */
static int              barrierCount = 0; /* только ранг 0: собрано DONE */
static long             barrierSum = 0;   /* только ранг 0: сумма done   */

static pthread_mutex_t  mpiLock;     /* сериализация MPI-вызовов    */
static int              mpiProvided;

static void mlock(void)   { pthread_mutex_lock(&mpiLock); }
static void munlock(void) { pthread_mutex_unlock(&mpiLock); }

static void sendMsg(int to, int tag, const void *buf, int bytes)
{
    mlock();
    MPI_Send(buf, bytes, MPI_BYTE, to, tag, MPI_COMM_WORLD);
    munlock();
}

static void recvMsg(int from, int tag, void *buf, int bytes, int *tagOut)
{
    MPI_Status st;
    mlock();
    MPI_Recv(buf, bytes, MPI_BYTE, from, tag, MPI_COMM_WORLD, &st);
    munlock();
    if (tagOut) *tagOut = st.MPI_TAG;
}

/*
 * Генерация заданий процесса rank для итерации iter.
 * Правило "волны": вес ~ abs(rank - (iter % size)) (+1, чтобы
 * не было нулевых), плюс небольшой разброс весов внутри списка.
 */
static void fillList(int iter)
{
    prof_begin(PROF_GENERATE);
    int w = abs(rank - (iter % size)) + 1;
    for (int j = 0; j < PER_RANK; j++) {
        int v = (j * 7 + iter * 13) % 5;
        list[listCount + j].repeatNum = (int)(BASE_REPEAT * w * (1.0 + 0.25 * v));
        list[listCount + j].taskId = rank * PER_RANK + j;
    }
    listCount += PER_RANK;
    prof_end(PROF_GENERATE);
}

/* Вызывать с захваченным lock. Сумма known[] = число выполненных
 * заданий, которое мы "узнали" (для себя -- фактически). */
static long sumKnown(void)
{
    long s = 0;
    known[rank] = done;
    for (int i = 0; i < size; i++) s += known[i];
    return s;
}

/*
 * Конец итерации: сообщить мастеру (ранг 0), дождаться START,
 * затем перейти к следующей итерации. Вызывается только worker'ом.
 */
static void finishIteration(void)
{
    prof_begin(PROF_BARRIER);
    DoneMsg dm;
    dm.iter = iterNum;
    dm.done = done;
    sendMsg(0, TAG_DONE, &dm, sizeof dm);

    pthread_mutex_lock(&lock);
    while (!started)
        pthread_cond_wait(&condStart, &lock);   /* мьютекс отпускается */
    started = 0;
    pthread_mutex_unlock(&lock);
    prof_end(PROF_BARRIER);

    /* разрешение получено -- начинаем новую итерацию
     * (fillList внутри помечен PROF_GENERATE) */
    pthread_mutex_lock(&lock);
    lastDone = done;
    done = 0;
    for (int i = 0; i < size; i++) known[i] = 0;
    listCount = 0;
    if (iterNum + 1 >= ITER_COUNT)
        running = 0;
    else {
        iterNum++;
        fillList(iterNum);
    }
    pthread_mutex_unlock(&lock);
}

/* Ожидание ответа от конкретного процесса без удержания mpiLock */
static int waitReply(int peer, union Reply *rep)
{
    int flag = 0;
    MPI_Status st;
    while (!flag) {
        mlock();
        /* ждём только ответ (WORK/NONE), не трогая чужие REQ/DONE/START */
        MPI_Iprobe(peer, TAG_WORK, MPI_COMM_WORLD, &flag, &st);
        if (!flag)
            MPI_Iprobe(peer, TAG_NONE, MPI_COMM_WORLD, &flag, &st);
        munlock();
        if (!flag) usleep(100);
    }
    mlock();
    MPI_Recv(rep, sizeof *rep, MPI_BYTE, peer, st.MPI_TAG,
             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    munlock();
    return st.MPI_TAG;
}

static double endIteration(double t0)
{
    double t1 = MPI_Wtime();
    printf("iter %2d: rank %2d: iter %8.3f s, compute %7.3f s, own tasks %4d\n",
           iterNum, rank, t1 - t0, execTime, done);
    fflush(stdout);
    execTime = 0.0;
    finishIteration();
    return t1;
}

/* Поток-исполнитель */
static void *worker(void *arg)
{
    (void)arg;
    prof_init(rank);
    double tIter = MPI_Wtime();
    for (;;) {
        if (!running) break;

        /* 1) взять задание из локального списка */
        pthread_mutex_lock(&lock);
        if (listCount > 0) {
            Task t = list[--listCount];
            pthread_mutex_unlock(&lock);

            /* 2) выполнить задание */
            prof_begin(PROF_COMPUTE);
            double te = MPI_Wtime();
            for (int i = 0; i < t.repeatNum; i++)
                globalRes += sqrt((double)i);
            execTime += MPI_Wtime() - te;
            prof_end(PROF_COMPUTE);

            pthread_mutex_lock(&lock);
            done++;
            pthread_mutex_unlock(&lock);
            continue;
        }

        /* локальный список пуст -- не закончилась ли итерация? */
        long sk = sumKnown();
        int endIter = (sk >= totalTasks);
        pthread_mutex_unlock(&lock);
        if (endIter) {
            tIter = endIteration(tIter);
            continue;
        }

        /* 3) попросить работу у соседей (round-robin) */
        prof_begin(PROF_REQUEST);
        int got = 0;
        for (int a = 0; a < size - 1 && !got; a++) {
            int peer = (rank + 1 + a) % size;
            ReqMsg req; req.iter = iterNum;
            sendMsg(peer, TAG_REQ, &req, sizeof req);

            union Reply rep;
            int tag = waitReply(peer, &rep);

            pthread_mutex_lock(&lock);
            if (tag == TAG_WORK && rep.work.iter == iterNum && rep.work.n > 0) {
                memcpy(list + listCount, rep.work.task,
                       (size_t)rep.work.n * sizeof(Task));
                listCount += rep.work.n;
                got = 1;
            }
            if (rep.work.iter == iterNum) {   /* у WorkMsg и NoneMsg iter в начале */
                int d = (tag == TAG_WORK) ? rep.work.done : rep.none.done;
                if (d > known[peer]) known[peer] = d;
            }
            sk = sumKnown();
            endIter = (sk >= totalTasks);
            pthread_mutex_unlock(&lock);
            if (endIter) break;
        }
        prof_end(PROF_REQUEST);
        if (endIter) {
            tIter = endIteration(tIter);
            continue;
        }
        if (!got && running)
            usleep(2000);   /* все соседи "считают" -- чуть подождем */
    }
    return NULL;
}

/* Поток-слушатель: ответы на запросы работы и барьер итераций */
static void *listener(void *arg)
{
    (void)arg;
    prof_init(rank);
    while (running) {
        int flag;
        MPI_Status st;
        mlock();
        /* слушаем только "свои" теги: REQ, DONE, START */
        MPI_Iprobe(MPI_ANY_SOURCE, TAG_REQ, MPI_COMM_WORLD, &flag, &st);
        if (!flag)
            MPI_Iprobe(MPI_ANY_SOURCE, TAG_DONE, MPI_COMM_WORLD, &flag, &st);
        if (!flag)
            MPI_Iprobe(MPI_ANY_SOURCE, TAG_START, MPI_COMM_WORLD, &flag, &st);
        munlock();
        if (!flag) { usleep(200); continue; }

        int src = st.MPI_SOURCE, tag = st.MPI_TAG;

        if (tag == TAG_REQ) {
            prof_begin(PROF_REPLY);
            ReqMsg req;
            recvMsg(src, TAG_REQ, &req, sizeof req, NULL);

            WorkMsg wm; NoneMsg nm;
            int sendTag, sendBytes;
            void *sendBuf;
            pthread_mutex_lock(&lock);
            if (req.iter < iterNum) {
                /* поздний запрос прошлой итерации */
                nm.iter = req.iter;
                nm.done = lastDone;
                sendTag = TAG_NONE; sendBuf = &nm; sendBytes = sizeof nm;
            } else if (req.iter > iterNum) {
                /* запрашивающий уже начал следующую итерацию,
                 * а мы еще нет: не отдаем ему старые данные */
                nm.iter = req.iter;
                nm.done = 0;
                sendTag = TAG_NONE; sendBuf = &nm; sendBytes = sizeof nm;
            } else if (redist && listCount > 0) {
                int n = listCount < BATCH ? listCount : BATCH;
                memcpy(wm.task, list, (size_t)n * sizeof(Task));
                memmove(list, list + n, (size_t)(listCount - n) * sizeof(Task));
                listCount -= n;
                wm.iter = req.iter;
                wm.n = n;
                wm.done = done;
                sendTag = TAG_WORK; sendBuf = &wm; sendBytes = sizeof wm;
            } else {
                nm.iter = req.iter;
                nm.done = done;
                sendTag = TAG_NONE; sendBuf = &nm; sendBytes = sizeof nm;
            }
            pthread_mutex_unlock(&lock);
            sendMsg(src, sendTag, sendBuf, sendBytes);
            prof_end(PROF_REPLY);
        }
        else if (tag == TAG_DONE) {
            prof_begin(PROF_BARRIER);
            DoneMsg dm;
            recvMsg(src, TAG_DONE, &dm, sizeof dm, NULL);
            if (rank == 0) {
                int sendStart = 0;
                pthread_mutex_lock(&lock);
                barrierCount++;
                barrierSum += dm.done;
                if (barrierCount == size) {
                    if (barrierSum != totalTasks)
                        fprintf(stderr, "rank 0: рассинхронизация: sum %ld != %d\n",
                                barrierSum, totalTasks);
                    barrierCount = 0;
                    barrierSum = 0;
                    started = 1;                     /* для своего worker'а */
                    pthread_cond_signal(&condStart);
                    sendStart = 1;
                }
                pthread_mutex_unlock(&lock);
                if (sendStart) {
                    StartMsg sm; sm.iter = iterNum + 1;
                    for (int r = 1; r < size; r++)
                        sendMsg(r, TAG_START, &sm, sizeof sm);
                }
            }
            prof_end(PROF_BARRIER);
        }
        else if (tag == TAG_START) {
            prof_begin(PROF_BARRIER);
            StartMsg sm;
            recvMsg(src, TAG_START, &sm, sizeof sm, NULL);
            pthread_mutex_lock(&lock);
            started = 1;
            pthread_cond_signal(&condStart);
            pthread_mutex_unlock(&lock);
            prof_end(PROF_BARRIER);
        }
    }
    return NULL;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "-s") == 0)
        redist = 0;

    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &mpiProvided);
    if (mpiProvided < MPI_THREAD_SERIALIZED) {
        fprintf(stderr, "MPI не поддерживает многопоточные программы "
                        "(provided=%d)\n", mpiProvided);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size > 64) { fprintf(stderr, "слишком много процессов\n"); MPI_Abort(MPI_COMM_WORLD, 1); }

    prof_init(rank);               /* MPE_Init_log + состояния главной строки */
    prof_begin(PROF_SETUP);

    totalTasks = PER_RANK * size;
    list = malloc((size_t)totalTasks * sizeof(Task));
    if (!list) exit(1);
    pthread_mutex_init(&lock, NULL);
    pthread_mutex_init(&mpiLock, NULL);
    pthread_cond_init(&condStart, NULL);
    for (int i = 0; i < size; i++) known[i] = 0;
    fillList(0);

    if (rank == 0)
        printf("processors=%d, tasks/rank=%d, total/iter=%d, iters=%d, redist=%d, MPI thread level=%d\n\n",
               size, PER_RANK, totalTasks, ITER_COUNT, redist, mpiProvided);
    fflush(stdout);

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_JOINABLE);
    pthread_t thWorker, thListener;
    if (pthread_create(&thListener, &attr, listener, NULL) != 0 ||
        pthread_create(&thWorker,  &attr, worker,   NULL) != 0) {
        perror("pthread_create");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    pthread_attr_destroy(&attr);
    prof_end(PROF_SETUP);

    /* все потоки присоединяемые: MPI_Finalize вызывается главным
     * потоком после того, как потоки завершили MPI-операции
     * (MPE_Finish_log внутри MPI_Finalize тоже требует этого) */
    pthread_join(thWorker, NULL);
    pthread_join(thListener, NULL);

    prof_begin(PROF_FINAL);
    double rsum = 0;
    MPI_Allreduce(&globalRes, &rsum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0)
        printf("\nglobalRes = %.4f\n", rsum);
    prof_end(PROF_FINAL);

    free(list);
    pthread_cond_destroy(&condStart);
    pthread_mutex_destroy(&lock);
    pthread_mutex_destroy(&mpiLock);
    MPI_Finalize();
    return 0;
}
