/*
 * scrm_native.c — C 原生后端（Python 只做调用接口）
 *
 * 不改变任何算法：
 *   E 步与 estimators/scrm_r/fit.py::_softmax_logp_obs 完全同序同式
 *     （eta 截断到 ±75 → 减该节点最大值 → exp → 归一 → 逐人 log(eu) − log(denom)）；
 *   M 步与 estimators/scrm_r/mstep.py::mstep_one 同一目标同一梯度
 *     （密集 X、Nku 聚合、∂(−Q)/∂β = Σ_k W_k E[X] − obs），
 *     内层仍是 L-BFGS 型拟牛顿，同样的 maxiter / ftol=1e-10 / gtol=1e-5；
 *     目标在自由参数上严格凸，故收敛到与 scipy L-BFGS-B 同一最优点。
 *
 * 并行：持久线程池。E 步按节点行切分（各线程只写自己那几行 → 累加顺序与串行相同）；
 *       M 步按题目切分（题目之间互不依赖）。结果与串行一致（差 ≤ 几个 ulp）。
 *
 * 编译：
 *   clang -O3 -fPIC -shared -pthread -o libscrm_native.dylib scrm_native.c
 */
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAXT 64
#define LBFGS_M 10
#define FTILE 32

/* ================================================================== */
/* 持久线程池                                                          */
/* ================================================================== */
typedef void (*task_fn)(void *arg, int tid, int total);

typedef struct {
    pthread_t th[MAXT];
    pthread_mutex_t mtx;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    int nthreads, generation, nfinished, stop, total;
    task_fn fn;
    void *arg;
} pool_t;

static pool_t g_pool;
static int g_pool_ready = 0;

static void *pool_worker(void *vp) {
    int tid = (int)(intptr_t)vp;
    int mygen = 0;
    for (;;) {
        pthread_mutex_lock(&g_pool.mtx);
        while (g_pool.generation == mygen && !g_pool.stop)
            pthread_cond_wait(&g_pool.cv_work, &g_pool.mtx);
        if (g_pool.stop) {
            pthread_mutex_unlock(&g_pool.mtx);
            return NULL;
        }
        mygen = g_pool.generation;
        task_fn fn = g_pool.fn;
        void *arg = g_pool.arg;
        int total = g_pool.total;
        pthread_mutex_unlock(&g_pool.mtx);
        if (fn) fn(arg, tid, total);
        pthread_mutex_lock(&g_pool.mtx);
        g_pool.nfinished++;
        if (g_pool.nfinished >= g_pool.nthreads - 1)
            pthread_cond_broadcast(&g_pool.cv_done);
        pthread_mutex_unlock(&g_pool.mtx);
    }
}

int nativePoolInit(int nthreads) {
    if (g_pool_ready) return g_pool.nthreads;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > MAXT) nthreads = MAXT;
    pthread_mutex_init(&g_pool.mtx, NULL);
    pthread_cond_init(&g_pool.cv_work, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);
    g_pool.generation = 0;
    g_pool.nfinished = 0;
    g_pool.stop = 0;
    g_pool.fn = NULL;
    g_pool.arg = NULL;
    g_pool.total = 0;
    g_pool.nthreads = nthreads;
    for (int i = 0; i < nthreads - 1; ++i) {
        pthread_create(&g_pool.th[i], NULL, pool_worker, (void *)(intptr_t)(i + 1));
        pthread_detach(g_pool.th[i]);
    }
    g_pool_ready = 1;
    return g_pool.nthreads;
}

int nativeThreads(void) { return g_pool_ready ? g_pool.nthreads : 0; }

static void pool_run(task_fn fn, void *arg, int total) {
    if (!g_pool_ready) nativePoolInit(1);
    if (g_pool.nthreads <= 1 || total <= 1) {
        fn(arg, 0, 1);
        return;
    }
    pthread_mutex_lock(&g_pool.mtx);
    g_pool.fn = fn;
    g_pool.arg = arg;
    g_pool.total = total;
    g_pool.nfinished = 0;
    g_pool.generation++;
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mtx);
    fn(arg, 0, g_pool.nthreads);
    pthread_mutex_lock(&g_pool.mtx);
    while (g_pool.nfinished < g_pool.nthreads - 1)
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mtx);
    pthread_mutex_unlock(&g_pool.mtx);
}

/* ================================================================== */
/* E 步                                                                */
/* ================================================================== */
typedef struct {
    int N, K, maxS, P;
    const int *Sarr, *Rarr;
    double **X, **off, **beta;
    int64_t **resp;
    double *out;
    double *buf;
} e_arg_t;

static void e_task(void *vp, int tid, int total) {
    e_arg_t *a = (e_arg_t *)vp;
    const int P = a->P;
    double *etabuf = a->buf + (size_t)tid * 2 * a->maxS;
    double *pbuf = etabuf + a->maxS;
    for (int i = 0; i < a->N; ++i) {
        const int S = a->Sarr[i], R = a->Rarr[i];
        const double *X = a->X[i];
        const double *off = a->off[i];
        const double *beta = a->beta[i];
        const int64_t *resp = a->resp[i];
        for (int k = tid; k < a->K; k += total) {
            double vmax = -1e300;
            for (int s = 0; s < S; ++s) {
                double acc = off[k * S + s];
                const double *xr = X + (size_t)(k * S + s) * R;
                for (int r = 0; r < R; ++r) acc += xr[r] * beta[r];
                if (acc > 75.0) acc = 75.0;
                else if (acc < -75.0) acc = -75.0;
                etabuf[s] = acc;
                if (acc > vmax) vmax = acc;
            }
            double denom = 0.0;
            for (int s = 0; s < S; ++s) {
                double e = exp(etabuf[s] - vmax);
                pbuf[s] = e;
                denom += e;
            }
            if (denom < 1e-300) denom = 1e-300;
            const double lden = log(denom);
            double *orow = a->out + (size_t)k * P;
            for (int j = 0; j < P; ++j) {
                double eu = pbuf[resp[j]];
                if (eu < 1e-300) eu = 1e-300;
                orow[j] += log(eu) - lden;
            }
        }
    }
}

int nativeEStep(int N, int K, int maxS, int P, const int *Sarr, const int *Rarr, double **X,
                double **off, double **beta, int64_t **resp, double *out, int nthreads) {
    nativePoolInit(nthreads);
    e_arg_t a;
    a.N = N; a.K = K; a.maxS = maxS; a.P = P;
    a.Sarr = Sarr; a.Rarr = Rarr;
    a.X = X; a.off = off; a.beta = beta; a.resp = resp; a.out = out;
    a.buf = (double *)calloc((size_t)g_pool.nthreads * 2 * (maxS > 0 ? maxS : 1), sizeof(double));
    if (!a.buf) return -1;
    pool_run(e_task, &a, g_pool.nthreads);
    free(a.buf);
    return 0;
}

/* ---------------- numpy 一致的 pairwise 求和 ---------------- */
#define PW_BLOCKSIZE 128

static double pw_base(const double *a, long n, long stride) {
    if (n < 8) {
        double r = -0.0;
        for (long i = 0; i < n; ++i) r += a[i * stride];
        return r;
    }
    double r[8], res;
    long i;
    for (int j = 0; j < 8; ++j) r[j] = a[j * stride];
    for (i = 8; i < n - (n % 8); i += 8)
        for (int j = 0; j < 8; ++j) r[j] += a[(i + j) * stride];
    res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i * stride];
    return res;
}

static double pw_sum(const double *a, long n, long stride) {
    if (n <= PW_BLOCKSIZE) return pw_base(a, n, stride);
    long half = n / 2;
    half -= half % 8;
    if (half < 8) half = 8;
    return pw_sum(a, half, stride) + pw_sum(a + half * stride, n - half, stride);
}

static double pw_base_idx(const double *a, const int *idx, long n) {
    if (n < 8) {
        double r = -0.0;
        for (long i = 0; i < n; ++i) r += a[idx[i]];
        return r;
    }
    double r[8], res;
    long i;
    for (int j = 0; j < 8; ++j) r[j] = a[idx[j]];
    for (i = 8; i < n - (n % 8); i += 8)
        for (int j = 0; j < 8; ++j) r[j] += a[idx[i + j]];
    res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[idx[i]];
    return res;
}

static double pw_sum_idx(const double *a, const int *idx, long n) {
    if (n <= PW_BLOCKSIZE) return pw_base_idx(a, idx, n);
    long half = n / 2;
    half -= half % 8;
    if (half < 8) half = 8;
    return pw_sum_idx(a, idx, half) + pw_sum_idx(a, idx + half, n - half);
}

/* ================================================================== */
/* finalize：itemsum += logw → logsumexp → w, LL                       */
/* ================================================================== */
typedef struct {
    int K, P;
    double *itemsum;
    const double *logw;
    double *lse;
    double *w;
} fin_arg_t;

static void fin_task(void *vp, int tid, int total) {
    fin_arg_t *f = (fin_arg_t *)vp;
    const int K = f->K, P = f->P;
    for (int j0 = tid * FTILE; j0 < P; j0 += total * FTILE) {
        int j1 = j0 + FTILE;
        if (j1 > P) j1 = P;
        const int wd = j1 - j0;
        double mx[FTILE], acc[FTILE];
        for (int t = 0; t < wd; ++t) mx[t] = -1e300;
        for (int k = 0; k < K; ++k) {
            double *row = f->itemsum + (size_t)k * P + j0;
            const double lw = f->logw[k];
            for (int t = 0; t < wd; ++t) {
                double v = row[t] + lw;
                row[t] = v;
                if (v > mx[t]) mx[t] = v;
            }
        }
        for (int t = 0; t < wd; ++t) acc[t] = 0.0;
        for (int k = 0; k < K; ++k) {
            const double *row = f->itemsum + (size_t)k * P + j0;
            for (int t = 0; t < wd; ++t) acc[t] += exp(row[t] - mx[t]);
        }
        for (int t = 0; t < wd; ++t) {
            double s = acc[t];
            if (s < 1e-300) s = 1e-300;
            f->lse[j0 + t] = mx[t] + log(s);
        }
    }
}

static void wexp_task(void *vp, int tid, int total) {
    fin_arg_t *f = (fin_arg_t *)vp;
    const int K = f->K, P = f->P;
    for (int j0 = tid * FTILE; j0 < P; j0 += total * FTILE) {
        int j1 = j0 + FTILE;
        if (j1 > P) j1 = P;
        const int wd = j1 - j0;
        double l0[FTILE];
        for (int t = 0; t < wd; ++t) l0[t] = f->lse[j0 + t];
        for (int k = 0; k < K; ++k) {
            const double *row = f->itemsum + (size_t)k * P + j0;
            double *wrow = f->w + (size_t)k * P + j0;
            for (int t = 0; t < wd; ++t) wrow[t] = exp(row[t] - l0[t]);
        }
    }
}

double nativeFinalize(int K, int P, double *itemsum, const double *logw, double *w, double *lse,
                      int nthreads) {
    nativePoolInit(nthreads);
    const int ntiles = (P + FTILE - 1) / FTILE;
    const int nt = ntiles < g_pool.nthreads ? ntiles : g_pool.nthreads;
    fin_arg_t f;
    f.K = K; f.P = P; f.itemsum = itemsum; f.logw = logw; f.lse = lse; f.w = w;
    pool_run(fin_task, &f, nt);
    pool_run(wexp_task, &f, nt);
    return pw_sum(lse, P, 1); /* 与 np.sum(lse) 的 pairwise 一致 */
}

/* ================================================================== */
/* M 步数值核（scipy 的 L-BFGS-B 轨迹原样保留，只把核搬到 C）           */
/* ================================================================== */

/* Nku[k,u] = Σ_{j: resp_j=u} w[k,j]；W[k] = Σ_u Nku[k,u]；obs[r] = Σ_{k,u} Nku X */
int nativeMStepPrep(int K, int S, int R, int P, const double *X, const double *w,
                    const int *perm, const int *gstart, double *Nku, double *W, double *obs) {
    /* Nku[k,u] = sum_{j: resp_j=u} w[k,j]
       Python 侧是 w[:, mask].sum(axis=1)，而 w[:, mask] 是**非连续**内存布局，
       numpy 在非连续轴上退化为顺序累加（不走 pairwise）。所以这里也逐 j 顺序相加，
       且保持 j 递增顺序，才能逐位一致。 */
    for (int u = 0; u < S; ++u) {
        const int g0 = gstart[u], g1 = gstart[u + 1];
        const int *idx = perm + g0;
        const long n = g1 - g0;
        for (int k = 0; k < K; ++k) {
            const double *wrow = w + (size_t)k * P;
            double s = 0.0;
            for (long t = 0; t < n; ++t) s += wrow[idx[t]];
            Nku[(size_t)k * S + u] = s;
        }
    }
    /* W[k] = Nku[k,:].sum()：Nku 是连续内存，numpy 走 pairwise */
    for (int k = 0; k < K; ++k) W[k] = pw_sum(Nku + (size_t)k * S, S, 1);
    /* obs = einsum("ku,kur->r")：与 k→s→r 的朴素三重循环逐位一致（已验证） */
    for (int r = 0; r < R; ++r) obs[r] = 0.0;
    for (int k = 0; k < K; ++k) {
        for (int s = 0; s < S; ++s) {
            const double n = Nku[(size_t)k * S + s];
            if (n == 0.0) continue;
            const double *xr = X + ((size_t)k * S + s) * R;
            for (int r = 0; r < R; ++r) obs[r] += n * xr[r];
        }
    }
    return 0;
}

int nativeQgrad(int K, int S, int R, const double *X, const double *offset, const double *Nku,
                const double *W, const double *obs, const double *beta, double *fout,
                double *grad, double *pbuf) {
    double f = 0.0;
    for (int k = 0; k < K; ++k) {
        double vmax = -1e300;
        double *pk = pbuf + (size_t)k * S;
        for (int s = 0; s < S; ++s) {
            const double *xr = X + ((size_t)k * S + s) * R;
            double acc = offset[(size_t)k * S + s];
            for (int r = 0; r < R; ++r) acc += xr[r] * beta[r];
            if (acc > 75.0) acc = 75.0;
            else if (acc < -75.0) acc = -75.0;
            pk[s] = acc;
            if (acc > vmax) vmax = acc;
        }
        double denom = 0.0;
        for (int s = 0; s < S; ++s) {
            double e = exp(pk[s] - vmax);
            pk[s] = e;
            denom += e;
        }
        if (denom < 1e-300) denom = 1e-300;
        const double inv = 1.0 / denom;
        for (int s = 0; s < S; ++s) {
            pk[s] *= inv;
            const double n = Nku[(size_t)k * S + s];
            if (n != 0.0) {
                double p = pk[s];
                if (p < 1e-300) p = 1e-300;
                f -= n * log(p);
            }
        }
    }
    if (grad) {
        for (int r = 0; r < R; ++r) grad[r] = -obs[r];
        for (int k = 0; k < K; ++k) {
            const double *pk = pbuf + (size_t)k * S;
            const double wk = W[k];
            for (int r = 0; r < R; ++r) grad[r] += 0.0;
            for (int s = 0; s < S; ++s) {
                const double wps = wk * pk[s];
                if (wps == 0.0) continue;
                const double *xr = X + ((size_t)k * S + s) * R;
                for (int r = 0; r < R; ++r) grad[r] += wps * xr[r];
            }
        }
    }
    *fout = f;
    return 0;
}


/* 一次调用完成 u → β = c + A u → f, gu = Aᵀ(∇β f − obs)
   work 长度须 ≥ 2R + K*S                                                  */
int nativeQEvalU(int K, int S, int R, int nf, const double *A, const double *c, const double *u,
                 const double *X, const double *offset, const double *Nku, const double *W,
                 const double *obs, double *fout, double *gu, double *work) {
    double *beta = work;
    double *gbeta = beta + R;
    double *pbuf = gbeta + R;
    for (int r = 0; r < R; ++r) {
        double acc = c[r];
        const double *arow = A + (size_t)r * nf;
        for (int j = 0; j < nf; ++j) acc += arow[j] * u[j];
        beta[r] = acc;
    }
    double f = 0.0;
    for (int k = 0; k < K; ++k) {
        double vmax = -1e300;
        double *pk = pbuf + (size_t)k * S;
        for (int s = 0; s < S; ++s) {
            const double *xr = X + ((size_t)k * S + s) * R;
            double acc = offset[(size_t)k * S + s];
            for (int r = 0; r < R; ++r) acc += xr[r] * beta[r];
            if (acc > 75.0) acc = 75.0;
            else if (acc < -75.0) acc = -75.0;
            pk[s] = acc;
            if (acc > vmax) vmax = acc;
        }
        double denom = 0.0;
        for (int s = 0; s < S; ++s) {
            double e = exp(pk[s] - vmax);
            pk[s] = e;
            denom += e;
        }
        if (denom < 1e-300) denom = 1e-300;
        const double inv = 1.0 / denom;
        for (int s = 0; s < S; ++s) {
            pk[s] *= inv;
            const double n = Nku[(size_t)k * S + s];
            if (n != 0.0) {
                double p = pk[s];
                if (p < 1e-300) p = 1e-300;
                f -= n * log(p);
            }
        }
    }
    if (gu) {
        for (int r = 0; r < R; ++r) gbeta[r] = 0.0;
        for (int k = 0; k < K; ++k) {
            const double *pk = pbuf + (size_t)k * S;
            const double wk = W[k];
            for (int r = 0; r < R; ++r) {
                double acc = 0.0;
                for (int s = 0; s < S; ++s) acc += pk[s] * X[((size_t)k * S + s) * R + r];
                gbeta[r] += wk * acc;
            }
        }
        for (int r = 0; r < R; ++r) gbeta[r] -= obs[r];
        for (int j = 0; j < nf; ++j) gu[j] = 0.0;
        for (int r = 0; r < R; ++r) {
            const double gb = gbeta[r];
            const double *arow = A + (size_t)r * nf;
            for (int j = 0; j < nf; ++j) gu[j] += arow[j] * gb;
        }
    }
    *fout = f;
    return 0;
}

/* 相对残差工具：给 Python 端核验用 */
double nativeMaxAbsDiff(const double *a, const double *b, long n) {
    double m = 0.0;
    for (long i = 0; i < n; ++i) {
        double d = fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}
