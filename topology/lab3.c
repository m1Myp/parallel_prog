/*
 * Лабораторная работа №3: умножение матрицы на матрицу в MPI,
 * декартова 2D-решетка процессов (p1 x p2).
 *
 * C = A x B, где A: n1 x n2, B: n2 x n3, C: n1 x n3; тип элемента -- double.
 * Исходные A и B лежат на нулевом процессе, готовая C возвращается
 * на нулевой процесс. Считаем, что n1 делится на p1, а n3 -- на p2
 * без остатка (размеры результирующей матрицы делятся на размеры
 * соответствующих направлений решетки).
 *
 * Топология: MPI_Cart, 2 измерения (без периодических границ):
 *   x = 0..p1-1 -- номер горизонтальной полосы A (размер ar x n2, ar = n1/p1);
 *   y = 0..p2-1 -- номер вертикальной полосы B (размер n2 x bc, bc = n3/p2).
 * Процесс (x,y) вычисляет подматрицу C(x,y) = A_x x B_y (размер ar x bc).
 *
 * Стадии (рис. 2 методички); пересылок "во время счета" нет -- к началу
 * счета во всех процессах уже есть нужная полоса A и полоса B:
 *   1) полосы A_x рассыпаются от ранга 0 по линии (x,0)      (MPI_Scatter);
 *   2) полосы B_y рассыпаются от ранга 0 по линии (0,y)      (MPI_Scatter);
 *   3) полосы A_x распространяются вдоль y во все (x, y)     (MPI_Bcast);
 *   4) полосы B_y распространяются вдоль x во все (x, y)     (MPI_Bcast);
 *      (B хранится транспонированной: вертикальная полоса B -- это
 *       горизонтальная полоса B^T, а значит, непрерывный блок в памяти);
 *   5) каждый процесс вычисляет свою подматрицу C(x,y)
 *      (C[i][j] = скалярное произведение i-й строки A и j-й строки B^T);
 *   6) C собирается: MPI_Gatherv по строкам к (x,0), затем по
 *      линии y=0 к рангу 0.
 *
 * Проверка: ранг 0 последовательно пересчитывает небольшой блок C
 * по полным A и B и сравнивает (макс. относительная ошибка).
 *
 * Запуск:  ./lab3 [n1 n2 n3 [p1 p2]]
 *          mpirun -np 16 ./lab3 n1 n2 n3      (решетка подбирается сама,
 *                                              как можно ближе к квадрату)
 *          ./lab3 -t [p1 p2] -- небольшой НЕРАНДОМНЫЙ валидирующий
 *                               тесткейс: матрицы 4x4 с известными
 *                               целыми числами; печатает A, B, C, разбор
 *                               C[0][0] и сравнение параллельного результата
 *                               с последовательным пересчетом по всем элементам.
 * Варианты вычислительного ядра (флаг сборки make KERNEL=1|2|3, по умолч. 3):
 *   V1 (KERNEL=1) -- нативный базовый: без блочности, скалярный цикл;
 *   V2 (KERNEL=2) -- L2-кеш: 2-уровневая блочность (плитка под L2) + скаляр;
 *   V3 (KERNEL=3) -- L2-кеш + AVX2: блочность + FMA-регистры (dot_n).
 * Сборка:  make             (обычная)
 *          make profile     (MPE2: mpecc -mpilog -> prof/lab3.clog2)
 *          make study       (исследование: результаты -> results/study.csv)
 *          make plots       (автографики -> plots/)
 * Профилирование: см. profiler.h и PROFILE.md.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#include "profiler.h"

/*
 * Вариант вычислительного ядра (выбирается при сборке: -DLAB3_KERNEL=N):
 *   1 -- нативный базовый (без блочности, скалярное произведение);
 *   2 -- L2-кеш: 2-уровневая блочность (плитка под L2) + скаляр
 *   3 -- L2-кеш + AVX2: блочность + FMA-регистры (dot_n); по умолчанию.
 */
#ifndef LAB3_KERNEL
#define LAB3_KERNEL 3
#endif

#if LAB3_KERNEL == 1
static const char *KERNEL_NAME =
    "V1: нативный базовый (без блочности, скаляр)";
#elif LAB3_KERNEL == 2
static const char *KERNEL_NAME =
    "V2: + L2-кеш (плитка под L2, скаляр, двойной разворот)";
#else
static const char *KERNEL_NAME =
    "V3: + L2-кеш + AVX2 (блочность, FMA-регистры)";
#endif

/* размеры по умолчанию: на одном ядре работа занимает ~60 с
 * (требование: не менее 30 с) */
#define DEF_N1 20000
#define DEF_N2 500
#define DEF_N3 20000

/* Печать матрицы, хранящейся row-major: M[i*cols+j] = M[i][j]. */
static void print_mat(const char *title, const double *M, int rows, int cols)
{
    printf("%s (%dx%d):\n", title, rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++)
            printf("%7.0f", M[(size_t)i * cols + j]);
        printf("\n");
    }
}

/* Печать логической матрицы из транспонированного хранения:
 * Mt[j*rows+i] = M[i][j] (для Bfull). */
static void print_matT(const char *title, const double *Mt, int rows, int cols)
{
    printf("%s (%dx%d):\n", title, rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++)
            printf("%7.0f", Mt[(size_t)j * rows + i]);
        printf("\n");
    }
}

#if LAB3_KERNEL == 3
/*
 * Скалярное произведение двух строк длины n.
 * При сборке с -march=native (машина с AVX2+FMA) -- векторная версия
 * (256-битные FMA, два независимых аккумуляторa); иначе -- скалярная.
 */
static double dot_n(const double *a, const double *b, int n)
{
    int k = 0;
#if defined(__AVX2__) && defined(__FMA__)
    /* __m256d = 4 double: два регистра покрывают 8 элементов за шаг */
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    for (; k + 8 <= n; k += 8) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k),
                             _mm256_loadu_pd(b + k), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k + 4),
                             _mm256_loadu_pd(b + k + 4), s1);
    }
    if (k + 4 <= n) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k),
                             _mm256_loadu_pd(b + k), s0);
        k += 4;
    }
    /* горизонтальная сумма 4 компонент s0 и s1 */
    __m128d lo = _mm_add_pd(_mm256_castpd256_pd128(s0),
                            _mm256_extractf128_pd(s0, 1));
    __m128d hi = _mm_add_pd(_mm256_castpd256_pd128(s1),
                            _mm256_extractf128_pd(s1, 1));
    lo = _mm_add_pd(lo, hi);
    double s = _mm_cvtsd_f64(lo) + _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo));
    for (; k < n; k++)
        s += a[k] * b[k];
    return s;
#else
    double s = 0.0;
    for (; k < n; k++)
        s += a[k] * b[k];
    return s;
#endif
}
#endif /* LAB3_KERNEL == 3 */

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* аргументы: n1 n2 n3 [p1 p2]   или   -t [p1 p2] (демо-тесткейс 4x4) */
    int n1 = DEF_N1, n2 = DEF_N2, n3 = DEF_N3, p1 = 0, p2 = 0;
    int demo = (argc >= 2 && strcmp(argv[1], "-t") == 0);
    if (demo) {
        n1 = n2 = n3 = 4;
        if (argc >= 4) { p1 = atoi(argv[2]); p2 = atoi(argv[3]); }
        if (argc != 2 && argc != 4) {
            if (rank == 0)
                fprintf(stderr, "usage: lab3 -t [p1 p2]\n");
            MPI_Finalize();
            return 2;
        }
    } else {
        if (argc >= 4) { n1 = atoi(argv[1]); n2 = atoi(argv[2]); n3 = atoi(argv[3]); }
        if (argc >= 6) { p1 = atoi(argv[4]); p2 = atoi(argv[5]); }
        if (argc != 1 && (argc < 4 || argc > 6)) {
            if (rank == 0)
                fprintf(stderr, "usage: lab3 [n1 n2 n3 [p1 p2]]\n");
            MPI_Finalize();
            return 2;
        }
    }
    /* если решетку не задали -- берем делители size, самые близкие к sqrt */
    if (p1 <= 0 || p2 <= 0) {
        int d = (int)sqrt((double)size);
        while (d > 1 && size % d != 0) d--;
        p2 = d;
        p1 = size / d;
    }
    if (n1 <= 0 || n2 <= 0 || n3 <= 0 || p1 * p2 != size ||
        n1 % p1 != 0 || n3 % p2 != 0) {
        if (rank == 0)
            fprintf(stderr,
                    "неподходящие размеры: n1=%d n2=%d n3=%d, сетка %dx%d, "
                    "np=%d (нужно p1*p2=np, n1%%p1==0, n3%%p2==0)\n",
                    n1, n2, n3, p1, p2, size);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    prof_init(rank);
    double t0 = MPI_Wtime();

    /* --- декартова сетка и коммуникационные группы ---------------------- */
    prof_begin(PROF_SETUP);
    int dims[2] = { p1, p2 }, periods[2] = { 0, 0 }, coord[2];
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Cart_coords(cart, rank, 2, coord);
    int x = coord[0], y = coord[1];

    /* lineA = {(x, y): все y} (фикс. x) -- группа "полосы A";
     * lineB = {(x, y): все x} (фикс. y) -- группа "полосы B".
     * (через MPI_Comm_split: эта сборка OpenMPI не знает
     *  MPI_Comm_split_dimension; key=rank сохраняет порядок рангов) */
    MPI_Comm lineA, lineB;
    MPI_Comm_split(cart, x, rank, &lineA);
    MPI_Comm_split(cart, y, rank, &lineB);

    int ar = n1 / p1;   /* строк полосы A у процесса */
    int bc = n3 / p2;   /* столбцов полосы B у процесса */

    double *As = malloc((size_t)ar * n2 * sizeof *As);
    double *Bs = malloc((size_t)n2 * bc * sizeof *Bs);
    double *Cs = malloc((size_t)ar * bc * sizeof *Cs);
    double *Afull = NULL, *Bfull = NULL, *Cfull = NULL;
    if (rank == 0) {
        Afull = malloc((size_t)n1 * n2 * sizeof *Afull);
        Bfull = malloc((size_t)n2 * n3 * sizeof *Bfull);
        Cfull = malloc((size_t)n1 * n3 * sizeof *Cfull);
    }
    if (!As || !Bs || !Cs ||
        (rank == 0 && (!Afull || !Bfull || !Cfull))) {
        if (rank == 0)
            fprintf(stderr, "не хватает памяти\n");
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
    prof_end(PROF_SETUP);

    if (rank == 0) {
        printf("lab3: ядро: %s\n", KERNEL_NAME);
        printf("lab3: A %dx%d, B %dx%d, C %dx%d; сетка %dx%d, np=%d; "
               "полоса A %dx%d, полоса B %dx%d\n",
               n1, n2, n2, n3, n1, n3, p1, p2, size, ar, n2, n2, bc);
    }
    fflush(stdout);

    /* --- генерация A и B (только ранг 0) -------------------------------- */
    prof_begin(PROF_GENERATE);
    if (rank == 0) {
        if (demo) {
            /* НЕРАНДОМНЫЙ тесткейс: целые значения, известные заранее,
             * чтобы C можно было пересчитать "вручную". B храним
             * транспонированной: Bfull[j*n2+k] = B[k][j]. */
            static const double DA[4][4] = {
                { 1,  2,  3,  4}, { 5,  6,  7,  8},
                { 9, 10, 11, 12}, {13, 14, 15, 16}};
            static const double DB[4][4] = {
                {16, 15, 14, 13}, {12, 11, 10,  9},
                { 8,  7,  6,  5}, { 4,  3,  2,  1}};
            for (int i = 0; i < n1; i++)
                for (int k = 0; k < n2; k++)
                    Afull[(size_t)i * n2 + k] = DA[i][k];
            for (int j = 0; j < n3; j++)
                for (int k = 0; k < n2; k++)
                    Bfull[(size_t)j * n2 + k] = DB[k][j];
        } else {
            /* детерминированный LCG, значения в [-1, 1) */
            unsigned long long s = 0x9E3779B97F4A7C15ULL;
            for (long i = 0; i < (long)n1 * n2; i++) {
                s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                Afull[i] = ((double)(s >> 40) / 16777216.0) * 2.0 - 1.0;
            }
            /* B храним транспонированной: Bfull[j*n2+k] = B[k][j].
             * Тогда вертикальная полоса y (столбцы y*bc..(y+1)*bc) --
             * непрерывный блок строк [y*bc, (y+1)*bc) транспонированной
             * матрицы (столбцы B в row-major не являются непрерывными). */
            for (int j = 0; j < n3; j++)
                for (int k = 0; k < n2; k++) {
                    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                    Bfull[(size_t)j * n2 + k] =
                        ((double)(s >> 40) / 16777216.0) * 2.0 - 1.0;
                }
        }
    }
    prof_end(PROF_GENERATE);

    /* --- распределение полос (стадии 1-4) -------------------------------- */
    prof_begin(PROF_DIST_A);
    if (y == 0)  /* (1) A_x: ранг 0 -> (x, 0) по линии y=0 */
        MPI_Scatter(Afull, ar * n2, MPI_DOUBLE, As, ar * n2,
                    MPI_DOUBLE, 0, lineB);
    MPI_Bcast(As, ar * n2, MPI_DOUBLE, 0, lineA);  /* (3) (x,0) -> (x, y) */
    prof_end(PROF_DIST_A);

    prof_begin(PROF_DIST_B);
    if (x == 0)  /* (2) B_y: ранг 0 -> (0, y) по линии x=0
                     (полоса y -- непрерывный блок транспонированной B) */
        MPI_Scatter(Bfull, n2 * bc, MPI_DOUBLE, Bs, n2 * bc,
                    MPI_DOUBLE, 0, lineA);
    MPI_Bcast(Bs, n2 * bc, MPI_DOUBLE, 0, lineB);  /* (4) (0,y) -> (x, y) */
    prof_end(PROF_DIST_B);

    /* --- умножение локальных полос (стадия 5) ----------------------------
     * Bs у процесса (x, y) -- полоса [y*bc, (y+1)*bc) транспонированной B,
     * т.е. Bs[j*n2+k] = B[k][y*bc+j]. Поэтому C[i][j] = скалярное
     * произведение i-й строки As и j-й строки Bs (всего n2 слагаемых).
     */
#if LAB3_KERNEL == 1
    /* V1 -- нативный самый базовый вариант: тройной цикл без блочности.
     * Для каждого i,j заново читаются строка A и строка B^T: рабочий
     * набор (ar x n2 + n2 x bc double) не удерживается в L2, циклы по k
     * бьются по кэшу и основной памяти. */
    prof_begin(PROF_COMPUTE);
    for (int i = 0; i < ar; i++) {
        const double *a = As + (size_t)i * n2;
        double *c = Cs + (size_t)i * bc;
        for (int j = 0; j < bc; j++) {
            const double *b = Bs + (size_t)j * n2;
            double s = 0.0;
            for (int k = 0; k < n2; k++)
                s += a[k] * b[k];
            c[j] = s;
        }
    }
    prof_end(PROF_COMPUTE);
#elif LAB3_KERNEL == 2
    /* V2 -- L2-кеш: 2-уровневый блочный GEMM (плитка BI x BJ) +
     * скалярное произведение с двойным разворотом (две независимые
     * FMA-цепочки вместо одной). Размер плитки подбирается под кеш
     * L2 (256 КБ на ядро): (BI+BJ) строк по n2 double должны
     * удерживаться в L2, тогда цикл по k читает из кэша, а не из RAM. */
    int budget = (200 * 1024) / (8 * n2);  /* строк A-плитки + B-плитки */
    if (budget < 2) budget = 2;
    const int BI = budget / 2, BJ = budget - budget / 2;
    prof_begin(PROF_COMPUTE);
    for (int i0 = 0; i0 < ar; i0 += BI) {
        int ir = ar - i0 < BI ? ar - i0 : BI;
        for (int j0 = 0; j0 < bc; j0 += BJ) {
            int jr = bc - j0 < BJ ? bc - j0 : BJ;
            for (int i = 0; i < ir; i++) {
                const double *a = As + (size_t)(i0 + i) * n2;
                double *c = Cs + (size_t)(i0 + i) * bc + j0;
                for (int j = 0; j < jr; j++) {
                    const double *b = Bs + (size_t)(j0 + j) * n2;
                    double s0 = 0.0, s1 = 0.0;
                    int k = 0;
                    for (; k + 2 <= n2; k += 2) {
                        s0 += a[k] * b[k];
                        s1 += a[k + 1] * b[k + 1];
                    }
                    if (k < n2)
                        s0 += a[k] * b[k];
                    c[j] = s0 + s1;
                }
            }
        }
    }
    prof_end(PROF_COMPUTE);
#else
    /* V3 -- L2-кеш + AVX2: та же 2-уровневая блочность, но каждое
     * скалярное произведение -- dot_n (256-битные FMA-регистры,
     * 8 double за итерацию при -march=native). */
    const int BI = 32, BJ = 64;
    prof_begin(PROF_COMPUTE);
    for (int i0 = 0; i0 < ar; i0 += BI) {
        int ir = ar - i0 < BI ? ar - i0 : BI;
        for (int j0 = 0; j0 < bc; j0 += BJ) {
            int jr = bc - j0 < BJ ? bc - j0 : BJ;
            for (int i = 0; i < ir; i++) {
                const double *a = As + (size_t)(i0 + i) * n2;
                double *c = Cs + (size_t)(i0 + i) * bc + j0;
                for (int j = 0; j < jr; j++)
                    c[j] = dot_n(a, Bs + (size_t)(j0 + j) * n2, n2);
            }
        }
    }
    prof_end(PROF_COMPUTE);
#endif
    double tSolve = MPI_Wtime();

    /* --- сборка C на ранге 0 (стадия 6) ----------------------------------
     * (6a) в каждой строке x: подматрицы (x, y) собираются к (x, 0).
     *      Gatherv кладет их в "плиточном" порядке [C(x,0)|C(x,1)|...];
     *      далее процесс (x, 0) локально собирает строку x в обычном
     *      row-major виде (ar x n3).
     * (6b) строки x (row-major) собираются по линии y=0 к рангу 0.
     */
    prof_begin(PROF_GATHER);
    if (y == 0) {
        double *staged = malloc((size_t)ar * n3 * sizeof *staged);
        double *row    = malloc((size_t)ar * n3 * sizeof *row);
        int *rc  = malloc(p2 * sizeof *rc), *dp  = malloc(p2 * sizeof *dp);
        for (int j = 0; j < p2; j++) { rc[j] = ar * bc; dp[j] = j * ar * bc; }
        MPI_Gatherv(Cs, ar * bc, MPI_DOUBLE, staged, rc, dp,
                    MPI_DOUBLE, 0, lineA);
        for (int i = 0; i < ar; i++)
            for (int j = 0; j < p2; j++)
                memcpy(row + (size_t)i * n3 + (size_t)j * bc,
                       staged + (size_t)j * ar * bc + (size_t)i * bc,
                       (size_t)bc * sizeof *row);
        int *rc1 = malloc(p1 * sizeof *rc1), *dp1 = malloc(p1 * sizeof *dp1);
        for (int i = 0; i < p1; i++) { rc1[i] = ar * n3; dp1[i] = i * ar * n3; }
        if (rank == 0)
            MPI_Gatherv(row, ar * n3, MPI_DOUBLE, Cfull, rc1, dp1,
                        MPI_DOUBLE, 0, lineB);
        else
            MPI_Gatherv(row, ar * n3, MPI_DOUBLE, NULL, NULL, NULL,
                        MPI_DOUBLE, 0, lineB);
        free(rc1); free(dp1); free(rc); free(dp); free(staged); free(row);
    } else {
        MPI_Gatherv(Cs, ar * bc, MPI_DOUBLE, NULL, NULL, NULL,
                    MPI_DOUBLE, 0, lineA);
    }
    prof_end(PROF_GATHER);

    /* --- проверка и отчет -------------------------------------------------- */
    prof_begin(PROF_FINAL);
    int ok = 1;
    if (rank == 0) {
        /* последовательно пересчитываем блок bs x bs в углу C
         * (Bfull транспонирована: B[k][j] = Bfull[j*n2+k]) */
        int bs = 64;
        if (bs > n1) bs = n1;
        if (bs > n3) bs = n3;
        double maxRel = 0.0;
        double refTab[16];  /* для демо (-t): bs <= 4, пересчитан весь C */
        for (int i = 0; i < bs; i++)
            for (int j = 0; j < bs; j++) {
                double ref = 0.0;
                for (int k = 0; k < n2; k++)
                    ref += Afull[(size_t)i * n2 + k] * Bfull[(size_t)j * n2 + k];
                double got = Cfull[(size_t)i * n3 + j];
                double rel = fabs(got - ref) / (fabs(ref) + 1.0);
                if (rel > maxRel) maxRel = rel;
                if (demo) refTab[(size_t)i * n3 + j] = ref;
            }
        double flops = 2.0 * (double)n1 * (double)n2 * (double)n3;
        double solve = tSolve - t0;
        ok = (maxRel < 1e-9);
        printf("lab3: время=%.3f s (от старта до сборки C), "
               "check maxRel=%.3e %s, GFLOPS(на np ядер)=%.1f\n",
               solve, maxRel, ok ? "OK" : "FAIL", flops / solve / 1e9);
        /* машинно-читаемая строка для run_study.sh / plot_results.py */
        printf("RESULT n1=%d n2=%d n3=%d p1=%d p2=%d np=%d flops=%.0f "
               "time=%.3f check=%.3e\n",
               n1, n2, n3, p1, p2, size, flops, solve, maxRel);

        /* --- валидирующий тесткейс: печатаем A, B, C и сравнения -------- */
        if (demo) {
            printf("\n=== Валидирующий тесткейс 4x4 (нерандомный), ядро: %s ===\n",
                   KERNEL_NAME);
            printf("Сетка %dx%d, np=%d: каждый процесс считает свою подматрицу C.\n",
                   p1, p2, size);
            print_mat("A", Afull, n1, n2);
            printf("\n");
            print_matT("B", Bfull, n2, n3);
            printf("\n");
            print_mat("C = A x B (итог, собран на ранге 0)", Cfull, n1, n3);
            printf("\nРазбор C[0][0] (скалярное произведение 0-й строки A "
                   "на 0-й столбец B):\n");
            printf("  C[0][0] =");
            for (int k = 0; k < n2; k++)
                printf("%s A[0][%d]*B[%d][0]", k ? " + " : " ", k, k);
            printf("\n          =");
            for (int k = 0; k < n2; k++)
                printf("%s %g*%g", k ? " + " : " ", Afull[k], Bfull[k]);
            printf("\n          =");
            double sum = 0.0;
            for (int k = 0; k < n2; k++) {
                double p = Afull[k] * Bfull[k];
                sum += p;
                printf("%s %g", k ? " + " : " ", p);
            }
            printf("\n          = %g\n", sum);
            printf("\nСравнение параллельного результата с последовательным "
                   "пересчетом (все %d элемента C):\n", bs * bs);
            printf("      i  j    C_par   C_ser  совпало\n");
            int allmatch = 1;
            for (int i = 0; i < bs; i++)
                for (int j = 0; j < bs; j++) {
                    double got = Cfull[(size_t)i * n3 + j];
                    double ref = refTab[(size_t)i * n3 + j];
                    int m = (fabs(got - ref) < 1e-12);
                    if (!m) allmatch = 0;
                    printf("      %d  %d   %5.0f   %5.0f    %s\n",
                           i, j, got, ref, m ? "да" : "НЕТ");
                }
            printf("  Все элементы C совпали: %s\n\n", allmatch ? "да" : "НЕТ");
        }
        fflush(stdout);
    }
    prof_end(PROF_FINAL);

    free(As); free(Bs); free(Cs);
    free(Afull); free(Bfull); free(Cfull);
    MPI_Comm_free(&lineA);
    MPI_Comm_free(&lineB);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return ok ? 0 : 1;
}
