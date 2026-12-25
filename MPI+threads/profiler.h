/*
 * profiler.h -- тонкие обёртки над MPE2 (mpe.h) для postmortem-профилирования
 * программы lab2 (MPI + POSIX threads) в Jumpshot.
 *
 * Обычная сборка (make)          : все функции -- no-op, поведение не меняется.
 * Профилирующая (make profile)   : компилируется с -DPROFILE и MPE-библиотекой
 *                                  (mpecc -mpilog), пишется .clog2.
 *
 * Потоки: MPE2 сам присваивает каждому потоку свой thread-ID в момент
 * первого логирования (TLS), поэтому в Merged clog2 каждый поток
 * (main/worker/listener) каждого процесса занимает отдельную строку
 * в Jumpshot. Сделано это автоматически: MPE_Finish_log() (вызывается
 * самим MPI_Finalize) делает MPE_Log_thread_sync() по числу потоков.
 *
 * Важно:
 *  - prof_init(rank) вызывать в САМОМ НАЧАЛЕ каждого потока
 *    (main, worker, listener): от этого потока описываются
 *    пользовательские состояния для его строки лога;
 *  - MPE_Init_log() срабатывает только при первом вызове
 *    (главный поток, после MPI_Init_thread);
 *  - все функции MPE2 в этой версии потокобезопасны (внутренний
 *    MPE_Thread_mutex), дополнительно сериализовать не нужно;
 *  - MPI-вызовы логируются автоматически (сборка -mpilog), включая
 *    MPI_Send/Recv из worker, listener и main.
 */

#ifndef PROFILER_H
#define PROFILER_H

/* Категории пользовательских состояний (одни и те же в обеих сборках) */
enum {
    PROF_SETUP    = 0,  /* инициализация, генерация первого списка, запуск потоков */
    PROF_GENERATE,      /* генерация заданий новой итерации (fillList)            */
    PROF_COMPUTE,       /* выполнение задания -- цикл sqrt (worker)                */
    PROF_REQUEST,       /* worker запрашивает работу у соседей (круг REQ/ответов)  */
    PROF_REPLY,         /* listener отвечает на чужой запрос работы                */
    PROF_BARRIER,       /* барьер итераций: DONE/START                             */
    PROF_FINAL,         /* финальный Allreduce и вывод                             */
    PROF_NCAT
};

#ifndef PROFILE

static inline void prof_init(int rank) { (void)rank; }
static inline void prof_begin(int cat) { (void)cat; }
static inline void prof_end(int cat)   { (void)cat; }

#else /* ------------------------------ PROFILE ------------------------------ */

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <mpe.h>

static int  prof_inited   = 0;   /* MPE_Init_log выполнен (главный поток) */
static int  prof_beg[PROF_NCAT];
static int  prof_end_[PROF_NCAT];

static pthread_key_t   prof_key;
static pthread_once_t  prof_key_once = PTHREAD_ONCE_INIT;

static void prof_key_create(void)
{
    pthread_key_create(&prof_key, NULL);
}

static const char *prof_label(int c)
{
    switch (c) {
    case PROF_SETUP:    return "Setup / init";
    case PROF_GENERATE: return "Task generate";
    case PROF_COMPUTE:  return "Compute";
    case PROF_REQUEST:  return "Request work";
    case PROF_REPLY:    return "Reply to request";
    case PROF_BARRIER:  return "Iteration barrier";
    case PROF_FINAL:    return "Final reduce";
    default:            return "unknown";
    }
}

static const char *prof_color(int c)
{
    switch (c) {
    case PROF_SETUP:    return "navy";
    case PROF_GENERATE: return "tomato";
    case PROF_COMPUTE:  return "goldenrod";
    case PROF_REQUEST:  return "orange";
    case PROF_REPLY:    return "purple";
    case PROF_BARRIER:  return "turquoise";
    case PROF_FINAL:    return "gray";
    default:            return "black";
    }
}

/*
 * Вызывается в самом начале каждого потока (main, worker, listener).
 * Первый вызов (main, до создания worker/listener) делает MPE_Init_log
 * и выделяет номера событий; остальные вызовы описывают состояния
 * для "своей" строки лога (thread-ID потока).
 */
static inline void prof_init(int rank)
{
    (void)rank;
    if (!prof_inited) {
        MPE_Init_log();
        for (int i = 0; i < PROF_NCAT; i++) {
            prof_beg[i] = MPE_Log_get_event_number();
            prof_end_[i] = MPE_Log_get_event_number();
        }
        prof_inited = 1;
    }
    if (pthread_once(&prof_key_once, prof_key_create) != 0)
        abort();
    if (pthread_getspecific(prof_key) == NULL) {
        for (int i = 0; i < PROF_NCAT; i++)
            MPE_Describe_state(prof_beg[i], prof_end_[i],
                               prof_label(i), prof_color(i));
        pthread_setspecific(prof_key, (void *)1);
    }
}

static inline void prof_begin(int cat)
{
    if (prof_inited)
        MPE_Log_event(prof_beg[cat], 0, (char *)0);
}

static inline void prof_end(int cat)
{
    if (prof_inited)
        MPE_Log_event(prof_end_[cat], 0, (char *)0);
}

#endif /* PROFILE */

#endif /* PROFILER_H */
