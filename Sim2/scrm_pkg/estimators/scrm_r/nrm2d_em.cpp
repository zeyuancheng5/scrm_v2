#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>

extern "C" {

static void unpack_free(const double* u, int S, int fix_a2_0,
                        double* b, double* a1, double* a2) {
    int m = S - 1;
    double sb = 0.0, s1 = 0.0, s2 = 0.0;
    for (int k = 0; k < m; ++k) {
        b[k] = u[k];
        a1[k] = u[m + k];
        sb += b[k];
        s1 += a1[k];
    }
    b[m] = -sb;
    a1[m] = -s1;
    if (fix_a2_0 && S >= 2) {
        a2[0] = 0.0;
        for (int k = 1; k < m; ++k) {
            a2[k] = u[2 * m + (k - 1)];
            s2 += a2[k];
        }
        a2[m] = -s2;
    } else {
        for (int k = 0; k < m; ++k) {
            a2[k] = u[2 * m + k];
            s2 += a2[k];
        }
        a2[m] = -s2;
    }
}

static void compute_softmax(const double* b, const double* a1, const double* a2,
                            const double* th0, const double* th1,
                            int Q, int S, double* P_out) {
    for (int q = 0; q < Q; ++q) {
        double t0 = th0[q], t1 = th1[q];
        double* row = P_out + q * S;
        double emax = -1e300;
        for (int s = 0; s < S; ++s) {
            double v = b[s] + a1[s] * t0 + a2[s] * t1;
            row[s] = v;
            if (v > emax) emax = v;
        }
        double rsum = 0.0;
        for (int s = 0; s < S; ++s) {
            double e = std::exp(row[s] - emax);
            row[s] = e;
            rsum += e;
        }
        double inv = 1.0 / rsum;
        for (int s = 0; s < S; ++s) {
            row[s] *= inv;
        }
    }
}

static double item_nll(const double* b, const double* a1, const double* a2,
                       const double* th0, const double* th1,
                       const double* r_qk, int Q, int S, double* P_buf) {
    compute_softmax(b, a1, a2, th0, th1, Q, S, P_buf);
    double nll = 0.0;
    for (int q = 0; q < Q; ++q) {
        const double* prow = P_buf + q * S;
        const double* rrow = r_qk + q * S;
        for (int s = 0; s < S; ++s) {
            double c = rrow[s];
            if (c > 0.0) {
                double p = prow[s];
                nll -= c * std::log(p > 1e-300 ? p : 1e-300);
            }
        }
    }
    return nll;
}

static int solve_sym_posdef(int n, std::vector<double>& A, std::vector<double>& b_vec,
                            std::vector<double>& x_out) {
    // Cholesky factorization L L^T = A (in-place lower triangle)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * n + j];
            for (int k = 0; k < j; ++k) {
                sum -= A[i * n + k] * A[j * n + k];
            }
            if (i == j) {
                if (sum <= 1e-12) return 0;
                A[i * n + j] = std::sqrt(sum);
            } else {
                A[i * n + j] = sum / A[j * n + j];
            }
        }
    }
    // Forward solve L y = b
    std::vector<double> y(n);
    for (int i = 0; i < n; ++i) {
        double sum = b_vec[i];
        for (int k = 0; k < i; ++k) sum -= A[i * n + k] * y[k];
        y[i] = sum / A[i * n + i];
    }
    // Backward solve L^T x = y
    for (int i = n - 1; i >= 0; --i) {
        double sum = y[i];
        for (int k = i + 1; k < n; ++k) sum -= A[k * n + i] * x_out[k];
        x_out[i] = sum / A[i * n + i];
    }
    return 1;
}

static void newton_mstep_item(double* u, int S, int fix_a2_0,
                              const double* th0, const double* th1,
                              const double* r_qk, int Q, int max_newton) {
    int m = S - 1;
    int a2_off = (fix_a2_0 && S >= 2) ? 1 : 0;
    int n_a2 = m - a2_off;
    int n_free = 2 * m + n_a2;

    std::vector<double> b(S), a1(S), a2(S);
    std::vector<double> P_buf(Q * S);
    std::vector<double> g(n_free), H(n_free * n_free), step(n_free), u_try(n_free);

    unpack_free(u, S, fix_a2_0, b.data(), a1.data(), a2.data());
    double cur_nll = item_nll(b.data(), a1.data(), a2.data(), th0, th1, r_qk, Q, S, P_buf.data());

    for (int iter = 0; iter < max_newton; ++iter) {
        std::fill(g.begin(), g.end(), 0.0);
        std::fill(H.begin(), H.end(), 0.0);

        for (int q = 0; q < Q; ++q) {
            const double* rrow = r_qk + q * S;
            const double* prow = P_buf.data() + q * S;
            double Nq = 0.0;
            for (int s = 0; s < S; ++s) Nq += rrow[s];
            if (Nq <= 0.0) continue;

            double t0 = th0[q], t1 = th1[q];
            double p_last = prow[m];
            double dm_last = rrow[m] - p_last * Nq;

            for (int j = 0; j < m; ++j) {
                double dm_j = (rrow[j] - prow[j] * Nq) - dm_last;
                g[j] -= dm_j;
                g[m + j] -= dm_j * t0;
                if (j >= a2_off) {
                    g[2 * m + (j - a2_off)] -= dm_j * t1;
                }
            }

            for (int j = 0; j < m; ++j) {
                double pj = prow[j];
                double Mj = pj - p_last;
                for (int k = j; k < m; ++k) {
                    double pk = prow[k];
                    double Mk = pk - p_last;
                    double w = ((j == k ? pj : 0.0) + p_last - Mj * Mk) * Nq;

                    H[j * n_free + k] += w;
                    H[(m + j) * n_free + (m + k)] += w * t0 * t0;
                    H[j * n_free + (m + k)] += w * t0;
                    if (j != k) {
                        H[k * n_free + j] += w;
                        H[(m + k) * n_free + (m + j)] += w * t0 * t0;
                        H[k * n_free + (m + j)] += w * t0;
                    }
                    if (j >= a2_off && k >= a2_off) {
                        int jj = 2 * m + (j - a2_off);
                        int kk = 2 * m + (k - a2_off);
                        H[jj * n_free + kk] += w * t1 * t1;
                        if (j != k) H[kk * n_free + jj] += w * t1 * t1;
                    }
                    if (k >= a2_off) {
                        int kk = 2 * m + (k - a2_off);
                        H[j * n_free + kk] += w * t1;
                        H[(m + j) * n_free + kk] += w * t0 * t1;
                    }
                    if (j != k && j >= a2_off) {
                        int jj = 2 * m + (j - a2_off);
                        H[k * n_free + jj] += w * t1;
                        H[(m + k) * n_free + jj] += w * t0 * t1;
                    }
                }
            }
        }

        for (int j = 0; j < m; ++j) {
            for (int k = 0; k < m; ++k) {
                H[(m + k) * n_free + j] = H[j * n_free + (m + k)];
                if (k >= a2_off) {
                    int kk = 2 * m + (k - a2_off);
                    H[kk * n_free + j] = H[j * n_free + kk];
                    H[kk * n_free + (m + j)] = H[(m + j) * n_free + kk];
                }
            }
        }
        double max_g = 0.0;
        for (int i = 0; i < n_free; ++i) {
            H[i * n_free + i] += 1e-6;
            if (std::fabs(g[i]) > max_g) max_g = std::fabs(g[i]);
        }
        if (max_g < 1e-5) break;

        if (!solve_sym_posdef(n_free, H, g, step)) break;

        double alpha = 1.0;
        bool accepted = false;
        while (alpha >= 1e-3) {
            for (int i = 0; i < n_free; ++i) {
                double val = u[i] - alpha * step[i];
                if (val < -15.0) val = -15.0;
                if (val > 15.0) val = 15.0;
                u_try[i] = val;
            }
            unpack_free(u_try.data(), S, fix_a2_0, b.data(), a1.data(), a2.data());
            double nll_try = item_nll(b.data(), a1.data(), a2.data(), th0, th1, r_qk, Q, S, P_buf.data());
            if (nll_try <= cur_nll + 1e-10) {
                std::memcpy(u, u_try.data(), n_free * sizeof(double));
                cur_nll = nll_try;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;
        double max_step = 0.0;
        for (int i = 0; i < n_free; ++i) {
            double s = std::fabs(alpha * step[i]);
            if (s > max_step) max_step = s;
        }
        if (max_step < 1e-6) break;
        // Refresh P_buf for next Newton iter
        compute_softmax(b.data(), a1.data(), a2.data(), th0, th1, Q, S, P_buf.data());
    }
}

void run_nrm2d_em_c(
    int P, int N, int Q,
    const int* resp,        // P x N (row-major)
    const int* S_arr,       // N
    const int* fix_arr,     // N
    const int* u_offsets,   // N+1
    const double* th0,      // Q
    const double* th1,      // Q
    const double* log_w,    // Q
    double* u_all,          // total_free
    double tol_change,
    int max_iter,
    int max_newton,
    double* out_ll,
    int* out_iter,
    int* out_conv,
    double* out_theta_s,    // P
    double* out_theta_h     // P
) {
    int max_S = 0;
    for (int i = 0; i < N; ++i) if (S_arr[i] > max_S) max_S = S_arr[i];

    int total_free = u_offsets[N];
    std::vector<double> u_old(total_free);
    std::vector<double> itemsum(Q * P);
    std::vector<double> logP(Q * max_S);
    std::vector<double> P_buf(Q * max_S);
    std::vector<double> b(max_S), a1(max_S), a2(max_S);
    std::vector<double> r_qk(Q * max_S);
    std::vector<double> w_post(Q * P);

    int converged = 0;
    int it_done = 0;
    double mml_LL = 0.0;

    for (int it = 1; it <= max_iter; ++it) {
        it_done = it;
        // E-step: accumulate logP across items
        std::fill(itemsum.begin(), itemsum.end(), 0.0);
        for (int i = 0; i < N; ++i) {
            int S = S_arr[i];
            unpack_free(u_all + u_offsets[i], S, fix_arr[i], b.data(), a1.data(), a2.data());
            compute_softmax(b.data(), a1.data(), a2.data(), th0, th1, Q, S, P_buf.data());
            for (int qs = 0; qs < Q * S; ++qs) {
                double p = P_buf[qs];
                logP[qs] = std::log(p > 1e-300 ? p : 1e-300);
            }
            for (int p = 0; p < P; ++p) {
                int y = resp[p * N + i];
                for (int q = 0; q < Q; ++q) {
                    itemsum[q * P + p] += logP[q * S + y];
                }
            }
        }

        mml_LL = 0.0;
        for (int p = 0; p < P; ++p) {
            double mx = -1e300;
            for (int q = 0; q < Q; ++q) {
                double v = itemsum[q * P + p] + log_w[q];
                itemsum[q * P + p] = v;
                if (v > mx) mx = v;
            }
            double rsum = 0.0;
            for (int q = 0; q < Q; ++q) {
                double e = std::exp(itemsum[q * P + p] - mx);
                w_post[q * P + p] = e;
                rsum += e;
            }
            double lse = mx + std::log(rsum);
            mml_LL += lse;
            double inv = 1.0 / rsum;
            for (int q = 0; q < Q; ++q) {
                w_post[q * P + p] *= inv;
            }
        }

        std::memcpy(u_old.data(), u_all, total_free * sizeof(double));

        // M-step per item
        for (int i = 0; i < N; ++i) {
            int S = S_arr[i];
            std::fill(r_qk.begin(), r_qk.begin() + Q * S, 0.0);
            for (int q = 0; q < Q; ++q) {
                const double* wq = w_post.data() + q * P;
                double* rq = r_qk.data() + q * S;
                for (int p = 0; p < P; ++p) {
                    rq[resp[p * N + i]] += wq[p];
                }
            }
            newton_mstep_item(u_all + u_offsets[i], S, fix_arr[i], th0, th1, r_qk.data(), Q, max_newton);
        }

        double max_chg = 0.0;
        for (int j = 0; j < total_free; ++j) {
            double d = std::fabs(u_all[j] - u_old[j]);
            if (d > max_chg) max_chg = d;
        }
        if (it > 1 && max_chg < tol_change) {
            converged = 1;
            break;
        }
    }

    // Final E-step for LL and EAP
    std::fill(itemsum.begin(), itemsum.end(), 0.0);
    for (int i = 0; i < N; ++i) {
        int S = S_arr[i];
        unpack_free(u_all + u_offsets[i], S, fix_arr[i], b.data(), a1.data(), a2.data());
        compute_softmax(b.data(), a1.data(), a2.data(), th0, th1, Q, S, P_buf.data());
        for (int qs = 0; qs < Q * S; ++qs) {
            double p = P_buf[qs];
            logP[qs] = std::log(p > 1e-300 ? p : 1e-300);
        }
        for (int p = 0; p < P; ++p) {
            int y = resp[p * N + i];
            for (int q = 0; q < Q; ++q) {
                itemsum[q * P + p] += logP[q * S + y];
            }
        }
    }
    mml_LL = 0.0;
    for (int p = 0; p < P; ++p) {
        double mx = -1e300;
        for (int q = 0; q < Q; ++q) {
            double v = itemsum[q * P + p] + log_w[q];
            itemsum[q * P + p] = v;
            if (v > mx) mx = v;
        }
        double rsum = 0.0;
        for (int q = 0; q < Q; ++q) {
            double e = std::exp(itemsum[q * P + p] - mx);
            w_post[q * P + p] = e;
            rsum += e;
        }
        mml_LL += mx + std::log(rsum);
        double inv = 1.0 / rsum;
        double e1 = 0.0, e2 = 0.0;
        for (int q = 0; q < Q; ++q) {
            double wq = w_post[q * P + p] * inv;
            e1 += wq * th0[q];
            e2 += wq * th1[q];
        }
        out_theta_s[p] = e1;
        out_theta_h[p] = e2;
    }

    *out_ll = mml_LL;
    *out_iter = it_done;
    *out_conv = converged;
}

} // extern "C"
