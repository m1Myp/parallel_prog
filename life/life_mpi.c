/*
 * Лабораторная работа №4. Параллельная реализация игры «Жизнь» (Конвея)
 * методом геометрической декомпозиции области на MPI.
 *
 * Топология процессов: ДВУМЕРНАЯ РЕШЕТКА Px x Py. Квадратная область N x N
 * разбивается на прямоугольные подобласти (блоки), каждому процессу
 * (px, py) соответствует блок строк [y0, y1) и столбцов [x0, x1).
 * Для вычисления правила B3/S23 (окрестность 3x3) каждый процесс хранит
 * halo-окраску глубиной 1: верхнюю/нижнюю строки, левый/правый столбцы
 * и 4 угловые клетки — дублирующие граничные клетки соседних блоков.
 *
 * Обмен halo выполняется АСИНХРОННО на фоне вычислений:
 *   1) вычисляются клетки, прилегающие к границе подобласти (по текущим halo);
 *   2) запускаются MPI_Isend/MPI_Irecv для всех 4 сторон и 4 углов;
 *   3) выполняются вычисления внутренних клеток подобласти (тяжёлый счёт);
 *   4) ожидание завершения обмена, подстановка полученных halo.
 *
 * Режим визуализации (--viz): последний MPI-процесс не участвует в счёте,
 * а запускает веб-сервер Mongoose (та же «развёртка», что и в FASmultigrid)
 * и показывает схему 2D-декомпозиции и переход halo с процесса на процесс.
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Параметры (установлены из командной строки) ---------------- */
static int     g_N       = 4096;  /* размер области N x N                     */
static int     g_iters   = 1000;  /* число поколений                          */
static int     g_viz     = 0;     /* режим визуализации                       */
static int     g_vizrate = 5;     /* снапшот на сервер каждые K поколений     */
static int     g_seed    = 42;    /* seed начального заполнения               */
static double  g_density = 0.22;  /* доля живых клеток в начале               */
static double  g_eps     = 0.0;   /* «порог сходимости»: изменений за поколение */
static int     g_Px = 0, g_Py = 0;/* размеры решетки процессов (0 = авто)     */
static char    g_port[64]  = "http://0.0.0.0:8080";
static char    g_dump[256] = "";  /* файл дампа полного поля (ранг 0)         */
static int     g_dbg    = 0;      /* >0: дамп каждые g_dbg поколений в /tmp   */
static int     g_trace  = 0;      /* трассировка обмена (stderr)              */

/* ---------------- MPI-контекст ---------------- */
static int      RANK, NP;  /* номер процесса, всего процессов                 */
static int      P;         /* число вычислительных процессов                  */
static int      R;         /* ранг рендерера (-1 если без визуализации)       */
static MPI_Comm ccomm;     /* коммьюникатор только вычислительных рангов      */

/* ---------------- Декомпозиция области (2D-решетка) ---------------- */
#define MAXP 64
static int Px, Py;                  /* размеры решетки процессов               */
static int px, py;                  /* позиция ранга в решетке                 */
static int x0, y0, nx, ny;          /* мой блок: столбцы [x0, x0+nx), строки   */
static int W;                       /* ширина строки локального массива: nx+2   */
static unsigned char *cur, *nxt;    /* локальные массивы (ny+2) x (nx+2)       */
static unsigned char *stLs, *stLr, *stRs, *stRr; /* staging: L/R, send/recv   */
static int nb_T, nb_B, nb_L, nb_R;  /* ранги соседей (или MPI_PROC_NULL)       */
static int dTL, dTR, dBL, dBR;      /* ранги диагональных соседей              */
static long live_local;

static int all_x0[MAXP], all_y0[MAXP], all_nx[MAXP], all_ny[MAXP];

/* ---------------- Профилирование счёт/обмен ---------------- */
static double t_compute, t_wait;

/* ---------------- Интерфейс визуализатора (viz.c) ---------------- */
extern void viz_server_run(int N, int Px, int Py, const int *x0_, const int *y0_,
                           const int *x1_, const int *y1_,
                           const char *port, int iters);

#define TAG_HALO 1   /* обмен halo между соседями        */
#define TAG_SNAP 42  /* снапшоты на рендерер             */
#define TAG_DONE 43  /* вычислительные ранги завершили   */
#define TAG_DUMP 44  /* сборка дампа на ранг 0           */

/* ---------------- Вспомогательные ---------------- */
static void usage(const char *prog)
{
    printf("Использование: mpirun -np <P> %s [параметры]\n", prog);
    printf("  -n <N>       размер области N x N (по умолчанию %d)\n", 4096);
    printf("  -iters <K>   число поколений (по умолчанию %d)\n", 1000);
    printf("  -px <A> -py <B>  размеры решетки процессов (A*B = P; по умолчанию авто ~sqrt)\n");
    printf("  -seed <s>    seed начального заполнения (по умолчанию %d)\n", 42);
    printf("  -density <d> доля живых клеток (по умолчанию %.2f)\n", 0.22);
    printf("  -eps <e>     стоп, если изменений за поколение <= e (по умолчанию 0)\n");
    printf("  -viz         режим визуализации (последний ранг = веб-сервер Mongoose)\n");
    printf("  -vizrate <K> снапшоты в визуализатор каждые K поколений (по умолчанию %d)\n", 5);
    printf("  -port <url>  адрес веб-сервера (по умолчанию %s)\n", "http://0.0.0.0:8080");
    printf("  -dump <f>    ранг 0 записывает итоговое поле в бинарный файл N*N байт\n");
}

/* принимаем аргументы и в виде -opt, и в виде --opt */
static int opt_eq(const char *s, const char *o)
{
    if (!strcmp(s, o)) return 1;
    if (s[0] == '-' && s[1] == '-' && !strcmp(s + 1, o)) return 1;
    return 0;
}

static void die(const char *m)
{
    fprintf(stderr, "Ошибка: %s\n", m);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

/* Детерминированный «случайный» бит по координатам клетки: начальное поле
 * НЕ зависит от способа декомпозиции (важно для проверки корректности). */
static int cell_bit(int gy, int gx)
{
    unsigned int h = (unsigned int)(gy * 73856093u ^ gx * 19349663u ^ (unsigned int)g_seed);
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    return (h % 10000u) < (unsigned int)(g_density * 10000.0);
}

/* ---------------- Правило Конвея ---------------- */
/* Считает строки i0..i1 локального массива a -> b (столбцы 1..nx).
 * Строка 0 / ny+1 и столбец 0 / nx+1 — halo. */
static void step_rows(const unsigned char *a, unsigned char *b, int i0, int i1)
{
    int i, j;
    for (i = i0; i <= i1; i++) {
        const unsigned char *up = a + (size_t)(i - 1) * W;
        const unsigned char *mi = a + (size_t)i * W;
        const unsigned char *dn = a + (size_t)(i + 1) * W;
        unsigned char *o        = b + (size_t)i * W;
        for (j = 1; j <= nx; j++) {
            int nb = up[j - 1] + up[j] + up[j + 1]
                   + mi[j - 1]            + mi[j + 1]
                   + dn[j - 1] + dn[j] + dn[j + 1];
            int c  = mi[j];
            o[j]   = c ? (nb == 2 || nb == 3) : (nb == 3);
        }
    }
}

/* Кольцо: левый и правый столбцы внутренних строк (строки 1 и ny считаются
 * отдельно в step_rows). */
static void step_ring_cols(const unsigned char *a, unsigned char *b)
{
    int i, j;
    for (i = 2; i <= ny - 1; i++) {
        const unsigned char *up = a + (size_t)(i - 1) * W;
        const unsigned char *mi = a + (size_t)i * W;
        const unsigned char *dn = a + (size_t)(i + 1) * W;
        unsigned char *o        = b + (size_t)i * W;
        for (j = 1; j <= nx; j += (nx > 2 ? nx - 1 : 1)) {
            int nb = up[j - 1] + up[j] + up[j + 1]
                   + mi[j - 1]            + mi[j + 1]
                   + dn[j - 1] + dn[j] + dn[j + 1];
            int c  = mi[j];
            o[j]   = c ? (nb == 2 || nb == 3) : (nb == 3);
        }
    }
}

/* Внутренность: строки 2..ny-1, столбцы 2..nx-1. */
static void step_core(const unsigned char *a, unsigned char *b)
{
    int i, j;
    for (i = 2; i <= ny - 1; i++) {
        const unsigned char *up = a + (size_t)(i - 1) * W;
        const unsigned char *mi = a + (size_t)i * W;
        const unsigned char *dn = a + (size_t)(i + 1) * W;
        unsigned char *o        = b + (size_t)i * W;
        for (j = 2; j <= nx - 1; j++) {
            int nb = up[j - 1] + up[j] + up[j + 1]
                   + mi[j - 1]            + mi[j + 1]
                   + dn[j - 1] + dn[j] + dn[j + 1];
            int c  = mi[j];
            o[j]   = c ? (nb == 2 || nb == 3) : (nb == 3);
        }
    }
}

/* Дамп всего поля в файл (все вычислительные ранги должны войти). */
static void dump_full(const char *fname, int verbose)
{
    if (RANK == 0) {
        unsigned char *full = (unsigned char *)calloc((size_t)g_N * g_N, 1);
        unsigned char *blk;
        int p, i;
        if (!full) die("нет памяти под дамп");
        blk = (unsigned char *)malloc((size_t)g_N * g_N);
        for (p = 0; p < P; p++) {
            int cnt = all_nx[p] * all_ny[p];
            if (p == 0) {
                /* сам ранг 0: копируем из своего же массива (без MPI) */
                for (i = 0; i < all_ny[0]; i++)
                    memcpy(full + (size_t)(all_y0[0] + i) * g_N + all_x0[0],
                           cur + (size_t)(i + 1) * W + 1, all_nx[0]);
                continue;
            }
            MPI_Recv(blk, cnt, MPI_UNSIGNED_CHAR, p, TAG_DUMP, ccomm, MPI_STATUS_IGNORE);
            for (i = 0; i < all_ny[p]; i++)
                memcpy(full + (size_t)(all_y0[p] + i) * g_N + all_x0[p],
                       blk + (size_t)i * all_nx[p], all_nx[p]);
        }
        free(blk);
        {
            FILE *f = fopen(fname, "wb");
            if (!f) die("не удалось открыть файл дампа");
            fwrite(full, 1, (size_t)g_N * g_N, f);
            fclose(f);
            if (verbose)
                printf("  дамп итогового поля записан: %s (%d x %d байт)\n", fname, g_N, g_N);
        }
        free(full);
    }
    else {
        unsigned char *dense = (unsigned char *)malloc((size_t)nx * ny);
        int i;
        for (i = 0; i < ny; i++)
            memcpy(dense + (size_t)i * nx, cur + (size_t)(i + 1) * W + 1, nx);
        MPI_Send(dense, nx * ny, MPI_UNSIGNED_CHAR, 0, TAG_DUMP, ccomm);
        free(dense);
    }
    MPI_Barrier(ccomm);
}

int main(int argc, char **argv)
{
    int i, it = 0, gens = 0;
    double t0, t1, t_wall = 0.0;
    long long total_cells_iter = 0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &RANK);
    MPI_Comm_size(MPI_COMM_WORLD, &NP);

    /* ---------------- Разбор параметров ---------------- */
    for (i = 1; i < argc; i++) {
        if (opt_eq(argv[i], "-n")       && i + 1 < argc) g_N       = atoi(argv[++i]);
        else if (opt_eq(argv[i], "-iters") && i + 1 < argc) g_iters = atoi(argv[++i]);
        else if (opt_eq(argv[i], "-px")    && i + 1 < argc) g_Px    = atoi(argv[++i]);
        else if (opt_eq(argv[i], "-py")    && i + 1 < argc) g_Py    = atoi(argv[++i]);
        else if (opt_eq(argv[i], "-seed")    && i + 1 < argc) g_seed  = atoi(argv[++i]);
        else if (opt_eq(argv[i], "-density") && i + 1 < argc) g_density = atof(argv[++i]);
        else if (opt_eq(argv[i], "-eps")     && i + 1 < argc) g_eps     = atof(argv[++i]);
        else if (opt_eq(argv[i], "-viz"))            g_viz     = 1;
        else if (opt_eq(argv[i], "-vizrate") && i + 1 < argc) g_vizrate = atoi(argv[++i]);
        else if (opt_eq(argv[i], "-port")    && i + 1 < argc) { strncpy(g_port, argv[++i], 63); g_port[63] = 0; }
        else if (opt_eq(argv[i], "-dump")    && i + 1 < argc) { strncpy(g_dump, argv[++i], 255); g_dump[255] = 0; }
        else if (opt_eq(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            if (RANK == 0) usage(argv[0]);
            MPI_Finalize();
            return 0;
        }
        else {
            if (RANK == 0) usage(argv[0]);
            die("неизвестный аргумент");
        }
    }
    {
        const char *e = getenv("LIFE_DBG");
        if (e && atoi(e) > 0) g_dbg = atoi(e);
        if (getenv("LIFE_TRACE")) g_trace = 1;
    }
    if (g_N < 8 || g_iters < 1) die("слишком маленькие N или iters");
    if (g_viz && NP < 2) die("--viz требует минимум 2 процесса (счёт + рендерер)");

    /* ---------------- Решетка процессов ---------------- */
    P = g_viz ? NP - 1 : NP;
    R = g_viz ? NP - 1 : -1;
    if (g_Px > 0 && g_Py > 0) {
        Px = g_Px; Py = g_Py;
        if (Px * Py != P || P > MAXP) die("Px*Py должно равняться числу процессов");
    }
    else {
        int best = 1;
        for (i = 1; (long)i * i <= P; i++)
            if (P % i == 0) best = i;
        Px = best;
        Py = P / best;
    }
    px = RANK % Px;
    py = RANK / Px;

    /* ---------------- Декомпозиция области ---------------- */
    {
        int bx = g_N / Px, rx = g_N % Px, by = g_N / Py, ry = g_N % Py, a, b;
        int ax, ay = 0;
        for (b = 0; b < Py; b++) {
            int ch = by + (b < ry ? 1 : 0);
            ax = 0;
            for (a = 0; a < Px; a++) {
                int cw = bx + (a < rx ? 1 : 0);
                int r = b * Px + a;
                all_x0[r] = ax;
                all_y0[r] = ay;
                all_nx[r] = cw;
                all_ny[r] = ch;
                ax += cw;
            }
            ay += ch;
        }
    }
    x0 = all_x0[RANK]; y0 = all_y0[RANK];
    nx = all_nx[RANK]; ny = all_ny[RANK];
    W = nx + 2;

    nb_T = (py > 0)        ? RANK - Px : MPI_PROC_NULL;
    nb_B = (py < Py - 1)   ? RANK + Px : MPI_PROC_NULL;
    nb_L = (px > 0)        ? RANK - 1  : MPI_PROC_NULL;
    nb_R = (px < Px - 1)   ? RANK + 1  : MPI_PROC_NULL;
    dTL = (py > 0 && px > 0)        ? RANK - Px - 1 : MPI_PROC_NULL;
    dTR = (py > 0 && px < Px - 1)   ? RANK - Px + 1 : MPI_PROC_NULL;
    dBL = (py < Py - 1 && px > 0)   ? RANK + Px - 1 : MPI_PROC_NULL;
    dBR = (py < Py - 1 && px < Px - 1) ? RANK + Px + 1 : MPI_PROC_NULL;

    cur = (unsigned char *)calloc((size_t)(ny + 2) * W, 1);
    nxt = (unsigned char *)calloc((size_t)(ny + 2) * W, 1);
    if (!cur || !nxt) die("нет памяти под локальные массивы");
    {
        int m = (nx > ny) ? nx : ny;
        stLs = (unsigned char *)malloc(m);
        stLr = (unsigned char *)malloc(m);
        stRs = (unsigned char *)malloc(m);
        stRr = (unsigned char *)malloc(m);
    }

    /* Коммьюникатор вычислительных рангов: коллективные вызовы делают только они,
     * рендерер в них не участвует. Точечные сообщения (снапшоты, DONE) идут
     * по MPI_COMM_WORLD. */
    MPI_Comm_split(MPI_COMM_WORLD, (RANK < P) ? 0 : 1, RANK, &ccomm);

    if (RANK == 0) {
        printf("Игра «Жизнь» (Конвей), MPI, 2D-декомпозиция (решетка %d x %d)\n", Px, Py);
        printf("  N = %d, поколений = %d, процессов = %d, seed = %d, density = %.2f\n",
               g_N, g_iters, P, g_seed, g_density);
        if (g_viz)
            printf("  визуализация: %s (рендерер = ранг %d)\n", g_port, R);
        for (i = 0; i < P; i++)
            printf("  ранг %2d (%d,%d): столбцы [%d;%d) строки [%d;%d)\n",
                   i, i % Px, i / Px, all_x0[i], all_x0[i] + all_nx[i],
                   all_y0[i], all_y0[i] + all_ny[i]);
    }

    /* ---------------- Начальное приближение ---------------- */
    /* Детерминированное «случайное» заполнение собственного блока; внешние
     * halo-клетки крайних процессов остаются нулевыми (стена области). */
    for (i = 1; i <= ny; i++) {
        int j;
        for (j = 1; j <= nx; j++)
            cur[(size_t)i * W + j] = (unsigned char)cell_bit(y0 + i - 1, x0 + j - 1);
    }

    if (RANK < P) {
        /* ---------------- Первичный обмен halo (блокирующий, один раз) ----------------
         * С каждой парой соседей симметричный Sendrecv:
         *  - вертикаль: отправляю свою граничную строку, получаю строку соседа;
         *  - горизонталь: то же для столбцов (через буферы стL/stR);
         *  - диагонали: по 1 байту (угловые клетки).                          */
        MPI_Status st;
        int j;
        if (py > 0)
            MPI_Sendrecv(cur + (size_t)1 * W + 1, nx, MPI_UNSIGNED_CHAR, nb_T, TAG_HALO,
                         cur + (size_t)0 * W + 1, nx, MPI_UNSIGNED_CHAR, nb_T, TAG_HALO,
                         ccomm, &st);
        if (py < Py - 1)
            MPI_Sendrecv(cur + (size_t)ny * W + 1, nx, MPI_UNSIGNED_CHAR, nb_B, TAG_HALO,
                         cur + (size_t)(ny + 1) * W + 1, nx, MPI_UNSIGNED_CHAR, nb_B, TAG_HALO,
                         ccomm, &st);
        if (px > 0) {
            for (j = 1; j <= ny; j++) stLs[j - 1] = cur[(size_t)j * W + 1];
            MPI_Sendrecv(stLs, ny, MPI_UNSIGNED_CHAR, nb_L, TAG_HALO,
                         stLr, ny, MPI_UNSIGNED_CHAR, nb_L, TAG_HALO,
                         ccomm, &st);
            for (j = 1; j <= ny; j++) cur[(size_t)j * W + 0] = stLr[j - 1];
        }
        if (px < Px - 1) {
            for (j = 1; j <= ny; j++) stRs[j - 1] = cur[(size_t)j * W + nx];
            MPI_Sendrecv(stRs, ny, MPI_UNSIGNED_CHAR, nb_R, TAG_HALO,
                         stRr, ny, MPI_UNSIGNED_CHAR, nb_R, TAG_HALO,
                         ccomm, &st);
            for (j = 1; j <= ny; j++) cur[(size_t)j * W + nx + 1] = stRr[j - 1];
        }
        /* Углы: отправляю свой угловой внутренний байт, принимаю свой halo-угол */
        if (py > 0 && px > 0)
            MPI_Sendrecv(cur + (size_t)1 * W + 1, 1, MPI_UNSIGNED_CHAR, dTL, TAG_HALO,
                         cur + (size_t)0 * W + 0, 1, MPI_UNSIGNED_CHAR, dTL, TAG_HALO,
                         ccomm, &st);
        if (py > 0 && px < Px - 1)
            MPI_Sendrecv(cur + (size_t)1 * W + nx, 1, MPI_UNSIGNED_CHAR, dTR, TAG_HALO,
                         cur + (size_t)0 * W + nx + 1, 1, MPI_UNSIGNED_CHAR, dTR, TAG_HALO,
                         ccomm, &st);
        if (py < Py - 1 && px > 0)
            MPI_Sendrecv(cur + (size_t)ny * W + 1, 1, MPI_UNSIGNED_CHAR, dBL, TAG_HALO,
                         cur + (size_t)(ny + 1) * W + 0, 1, MPI_UNSIGNED_CHAR, dBL, TAG_HALO,
                         ccomm, &st);
        if (py < Py - 1 && px < Px - 1)
            MPI_Sendrecv(cur + (size_t)ny * W + nx, 1, MPI_UNSIGNED_CHAR, dBR, TAG_HALO,
                         cur + (size_t)(ny + 1) * W + nx + 1, 1, MPI_UNSIGNED_CHAR, dBR, TAG_HALO,
                         ccomm, &st);

        /* ---------------- Цикл поколений ---------------- */
        MPI_Request reqs[16];
        live_local = 0;
        t0 = MPI_Wtime();
        for (it = 1; it <= g_iters; it++) {
            double tc0, tc1, tw0, tw1;
            int nreq = 0;
            long diff_local = 0;
            int converged = 0;

            /* --- 1) кольцо: клетки, прилегающие к границе (по текущим halo) --- */
            tc0 = MPI_Wtime();
            step_rows(cur, nxt, 1, 1);
            if (ny > 1) step_rows(cur, nxt, ny, ny);
            step_ring_cols(cur, nxt);

            /* --- 2) асинхронный обмен halo (4 стороны + 4 угла) ---
             * Получаем ЧУЖОЕ в halo массива nxt — после свапа он станет cur.
             * Отправляем свои новые граничные значения из nxt.               */
            if (py > 0) {
                MPI_Irecv(nxt + (size_t)0 * W + 1, nx, MPI_UNSIGNED_CHAR, nb_T, TAG_HALO,
                          ccomm, &reqs[nreq++]);
                MPI_Isend(nxt + (size_t)1 * W + 1, nx, MPI_UNSIGNED_CHAR, nb_T, TAG_HALO,
                          ccomm, &reqs[nreq++]);
            }
            if (py < Py - 1) {
                MPI_Irecv(nxt + (size_t)(ny + 1) * W + 1, nx, MPI_UNSIGNED_CHAR, nb_B, TAG_HALO,
                          ccomm, &reqs[nreq++]);
                MPI_Isend(nxt + (size_t)ny * W + 1, nx, MPI_UNSIGNED_CHAR, nb_B, TAG_HALO,
                          ccomm, &reqs[nreq++]);
            }
            if (px > 0) {
                int jj;
                for (jj = 1; jj <= ny; jj++) stLs[jj - 1] = nxt[(size_t)jj * W + 1];
                MPI_Isend(stLs, ny, MPI_UNSIGNED_CHAR, nb_L, TAG_HALO, ccomm, &reqs[nreq++]);
                MPI_Irecv(stLr, ny, MPI_UNSIGNED_CHAR, nb_L, TAG_HALO, ccomm, &reqs[nreq++]);
            }
            if (px < Px - 1) {
                int jj;
                for (jj = 1; jj <= ny; jj++) stRs[jj - 1] = nxt[(size_t)jj * W + nx];
                MPI_Isend(stRs, ny, MPI_UNSIGNED_CHAR, nb_R, TAG_HALO, ccomm, &reqs[nreq++]);
                MPI_Irecv(stRr, ny, MPI_UNSIGNED_CHAR, nb_R, TAG_HALO, ccomm, &reqs[nreq++]);
            }
            if (py > 0 && px > 0) {
                MPI_Isend(nxt + (size_t)1 * W + 1, 1, MPI_UNSIGNED_CHAR, dTL, TAG_HALO,
                          ccomm, &reqs[nreq++]);
                MPI_Irecv(nxt + (size_t)0 * W + 0, 1, MPI_UNSIGNED_CHAR, dTL, TAG_HALO,
                          ccomm, &reqs[nreq++]);
            }
            if (py > 0 && px < Px - 1) {
                MPI_Isend(nxt + (size_t)1 * W + nx, 1, MPI_UNSIGNED_CHAR, dTR, TAG_HALO,
                          ccomm, &reqs[nreq++]);
                MPI_Irecv(nxt + (size_t)0 * W + nx + 1, 1, MPI_UNSIGNED_CHAR, dTR, TAG_HALO,
                          ccomm, &reqs[nreq++]);
            }
            if (py < Py - 1 && px > 0) {
                MPI_Isend(nxt + (size_t)ny * W + 1, 1, MPI_UNSIGNED_CHAR, dBL, TAG_HALO,
                          ccomm, &reqs[nreq++]);
                MPI_Irecv(nxt + (size_t)(ny + 1) * W + 0, 1, MPI_UNSIGNED_CHAR, dBL, TAG_HALO,
                          ccomm, &reqs[nreq++]);
            }
            if (py < Py - 1 && px < Px - 1) {
                MPI_Isend(nxt + (size_t)ny * W + nx, 1, MPI_UNSIGNED_CHAR, dBR, TAG_HALO,
                          ccomm, &reqs[nreq++]);
                MPI_Irecv(nxt + (size_t)(ny + 1) * W + nx + 1, 1, MPI_UNSIGNED_CHAR, dBR, TAG_HALO,
                          ccomm, &reqs[nreq++]);
            }
            tc1 = MPI_Wtime();

            /* --- 3) внутренность (тяжёлый счёт на фоне обмена) --- */
            step_core(cur, nxt);

            /* --- 4) ожидание завершения обмена --- */
            tw0 = MPI_Wtime();
            if (nreq)
                MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
            tw1 = MPI_Wtime();
            if (px > 0) {
                int jj;
                for (jj = 1; jj <= ny; jj++) nxt[(size_t)jj * W + 0] = stLr[jj - 1];
            }
            if (px < Px - 1) {
                int jj;
                for (jj = 1; jj <= ny; jj++) nxt[(size_t)jj * W + nx + 1] = stRr[jj - 1];
            }

            t_compute += (tc1 - tc0) + (tw0 - tc1);
            t_wait    += tw1 - tw0;

            if (g_trace && it <= 2) {
                long sT = 0, sB = 0, sLl = 0, sRr = 0;
                int jj;
                for (jj = 1; jj <= nx; jj++) {
                    sT += nxt[(size_t)0 * W + jj];
                    sB += nxt[(size_t)(ny + 1) * W + jj];
                }
                for (jj = 1; jj <= ny; jj++) {
                    sLl += nxt[(size_t)jj * W + 0];
                    sRr += nxt[(size_t)jj * W + nx + 1];
                }
                fprintf(stderr, "trace rank=%d it=%d halo T=%ld B=%ld L=%ld R=%ld\n",
                        RANK, it, sT, sB, sLl, sRr);
            }

            /* Подсчёт живых клеток и числа изменений (cur - старое, nxt - новое) */
            {
                const unsigned char *pa = cur, *pb = nxt;
                int r, c;
                diff_local = 0;
                live_local = 0;
                for (r = 1; r <= ny; r++, pa += W, pb += W) {
                    for (c = 1; c <= nx; c++) {
                        live_local += pb[c];
                        diff_local += (pb[c] != pa[c]);
                    }
                }
            }

            /* Смена буферов (двойное буферование) */
            {
                unsigned char *tmp = cur;
                cur = nxt;
                nxt = tmp;
            }

            /* Отладка: LIFE_DBG=K - дамп полного поля каждые K поколений */
            if (g_dbg && it % g_dbg == 0) {
                char dfn[64];
                snprintf(dfn, sizeof(dfn), "/tmp/life_dbg_%04d.bin", it);
                dump_full(dfn, 0);
            }

            {
                long diff_total = 0, live_total = 0;
                MPI_Reduce(&diff_local, &diff_total, 1, MPI_LONG, MPI_SUM, 0, ccomm);
                MPI_Reduce(&live_local, &live_total, 1, MPI_LONG, MPI_SUM, 0, ccomm);
                if (RANK == 0 && (it % 100 == 0 || it == g_iters || (double)diff_total <= g_eps))
                    printf("  gen=%5d  живых=%8ld  изменений/покол=%8ld\n",
                           it, live_total, diff_total);
                converged = ((double)diff_total <= g_eps);
                MPI_Bcast(&converged, 1, MPI_INT, 0, ccomm);
            }

            /* Снапшот для визуализатора (весь локальный массив с halo) */
            if (g_viz && it % g_vizrate == 0) {
                int hdr[8] = { it, x0, y0, x0 + nx, y0 + ny, nx + 2, ny + 2, (int)live_local };
                MPI_Request sreq[2];
                MPI_Isend(hdr, 8, MPI_INT, R, TAG_SNAP, MPI_COMM_WORLD, &sreq[0]);
                MPI_Isend(cur, (size_t)(ny + 2) * W, MPI_UNSIGNED_CHAR, R, TAG_SNAP,
                          MPI_COMM_WORLD, &sreq[1]);
                MPI_Waitall(2, sreq, MPI_STATUSES_IGNORE);
            }

            if (converged)
                break;
        }
        t1 = MPI_Wtime();
        t_wall = t1 - t0;
        gens = (it < g_iters) ? it : g_iters;
        total_cells_iter = (long long)g_N * (long long)g_N * gens;
    }
    else {
        /* ---------------- Рендерер: веб-сервер Mongoose + приём снапшотов ---------------- */
        int a, b;
        int *bx = (int *)malloc(sizeof(int) * P);
        int *by = (int *)malloc(sizeof(int) * P);
        int *bx1 = (int *)malloc(sizeof(int) * P);
        int *by1 = (int *)malloc(sizeof(int) * P);
        for (b = 0; b < Py; b++)
            for (a = 0; a < Px; a++) {
                int r = b * Px + a;
                bx[r] = all_x0[r];
                by[r] = all_y0[r];
                bx1[r] = all_x0[r] + all_nx[r];
                by1[r] = all_y0[r] + all_ny[r];
            }
        t0 = MPI_Wtime();
        viz_server_run(g_N, Px, Py, bx, by, bx1, by1, g_port, g_iters);
        free(bx); free(by); free(bx1); free(by1);
        t1 = MPI_Wtime();
        t_wall = t1 - t0;
    }

    /* ---------------- Дамп полного поля (ранг 0) для проверки ---------------- */
    if (g_dump[0] && RANK < P)
        dump_full(g_dump, 1);

    /* ---------------- Вывод результатов ---------------- */
    if (RANK < P) {
        double wc = 0.0, ww = 0.0;
        MPI_Allreduce(&t_compute, &wc, 1, MPI_DOUBLE, MPI_MAX, ccomm);
        MPI_Allreduce(&t_wait, &ww, 1, MPI_DOUBLE, MPI_MAX, ccomm);
        if (RANK == 0) {
            double cps = (double)total_cells_iter / t_wall;
            printf("  время: %.3f c   (%.2f млрд клеточных шагов/с)\n", t_wall, cps / 1e9);
            printf("  профиль (max по рангам): счёт = %.3f c, ожидание обмена = %.3f c\n",
                   wc, ww);
            if (t_wall > 0.0)
                printf("  доля времени, проведённого в ожидании обмена: %.2f%%\n",
                       100.0 * ww / t_wall);
            printf("RESULT P=%d Px=%d Py=%d N=%d iters=%d time=%.3f cps=%.0f compute=%.3f wait=%.3f\n",
                   P, Px, Py, g_N, gens, t_wall, cps, wc, ww);
        }
        /* Сообщаем рендереру о завершении, чтобы он вышел из цикла и все
         * процессы совместно вызвали MPI_Finalize. */
        if (g_viz)
            MPI_Send(NULL, 0, MPI_BYTE, R, TAG_DONE, MPI_COMM_WORLD);
    }
    else if (RANK == R) {
        printf("  [рендерер] сеанс завершён за %.1f c\n", t_wall);
    }

    free(cur);
    free(nxt);
    free(stLs); free(stLr); free(stRs); free(stRr);
    MPI_Finalize();
    return 0;
}
