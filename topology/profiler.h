/*
 * profiler.h -- тонкие обёртки над MPE2 (mpe.h) для postmortem-профилирования
 * программы lab3 (MPI, 2D-решетка, один поток на процесс) в Jumpshot.
 *
 * Обычная сборка (make)      : все функции -- no-op, поведение не меняется.
 * Профилирующая (make profile): компилируется с -DPROFILE и MPE-библиотекой
 *                               (mpecc -mpilog), пишется prof/lab3.clog2.
 *
 * lab3 однопоточный: prof_init(rank) вызывается один раз в main,
 * после MPI_Init. MPI-вызовы логируются автоматически (сборка -mpilog):
 * MPI_Scatter/Bcast/Gatherv/Cart_create появятся отдельными полосами,
 * а сообщения -- стрелками между строками рангов в Jumpshot.
 *
 * Все функции записи MPE2 этой версии потокобезопасны (внутренний
 * MPE_Thread_mutex); программа однопоточная, дополнительно
 * сериализовать не нужно.
 */

#ifndef PROFILER_H
#define PROFILER_H

/* Категории пользовательских состояний (одни и те же в обеих сборках) */
enum {
    PROF_SETUP    = 0, /* MPI_Cart_create, split_dimension, malloc */
    PROF_GENERATE,     /* генерация A и B (ранг 0)                 */
    PROF_DIST_A,       /* распределение полос A: scatter + bcast   */
    PROF_DIST_B,       /* распределение полос B: scatter + bcast   */
    PROF_COMPUTE,      /* локальное умножение полос (основной счет)*/
    PROF_GATHER,       /* сборка C: gatherv по строкам + к рангу 0 */
    PROF_FINAL,        /* проверка блока C и отчет                 */
    PROF_NCAT
};

#ifndef PROFILE

static inline void prof_init(int rank) { (void)rank; }
static inline void prof_begin(int cat) { (void)cat; }
static inline void prof_end(int cat)   { (void)cat; }

#else /* ------------------------------ PROFILE ------------------------------ */

#include <stdio.h>
#include <stdlib.h>
#include <mpe.h>

static int  prof_inited   = 0;
static int  prof_beg[PROF_NCAT];
static int  prof_end_[PROF_NCAT];

static const char *prof_label(int c)
{
    switch (c) {
    case PROF_SETUP:    return "Setup / grid";
    case PROF_GENERATE: return "Generate A, B";
    case PROF_DIST_A:   return "Distribute A";
    case PROF_DIST_B:   return "Distribute B";
    case PROF_COMPUTE:  return "Compute C_block";
    case PROF_GATHER:   return "Gather C";
    case PROF_FINAL:    return "Check / report";
    default:            return "unknown";
    }
}

static const char *prof_color(int c)
{
    switch (c) {
    case PROF_SETUP:    return "navy";
    case PROF_GENERATE: return "tomato";
    case PROF_DIST_A:   return "orange";
    case PROF_DIST_B:   return "green";
    case PROF_COMPUTE:  return "goldenrod";
    case PROF_GATHER:   return "purple";
    case PROF_FINAL:    return "gray";
    default:            return "black";
    }
}

/* Вызывается один раз в main, после MPI_Init. */
static inline void prof_init(int rank)
{
    (void)rank;
    if (!prof_inited) {
        MPE_Init_log();
        for (int i = 0; i < PROF_NCAT; i++) {
            prof_beg[i]  = MPE_Log_get_event_number();
            prof_end_[i] = MPE_Log_get_event_number();
            MPE_Describe_state(prof_beg[i], prof_end_[i],
                               prof_label(i), prof_color(i));
        }
        prof_inited = 1;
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
