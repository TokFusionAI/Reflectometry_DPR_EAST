#include <math.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define STACK_HIST_CAP 512

static inline void invert_profile_strided(
    double f0,
    double x0,
    double n0,
    int use_n0_for_row0,
    int K,
    const double *freq,
    const double *phase,
    int phase_stride,
    double IT,
    double *x3,
    double *n3,
    int out_stride,
    double *x_hist,
    double *wce_hist,
    double *wpe2_hist,
    double *ne_hist,
    double *dx_hist
) {
    const double c = 3.0e8;
    const double e = 1.602e-19;
    const double eps0 = 8.854e-12;
    const double me = 9.1096e-31;
    const double inv_c_pe = (eps0 * me) / (e * e);
    const double Bt_num = IT * 1.7;
    const double two_pi = 2.0 * M_PI;
    const double four_pi_over_c = (4.0 * M_PI) / c;

    x_hist[0] = x0;
    const double Bt0 = Bt_num / (4086.0 * x0);
    const double wce0 = e * Bt0 / me;
    wce_hist[0] = wce0;
    const double wr0 = two_pi * f0;
    const double wpe2_0 = wr0 * (wr0 - wce0);
    wpe2_hist[0] = wpe2_0;
    ne_hist[0] = inv_c_pe * wpe2_0;

    for (int k = 0; k < K; ++k) {
        const double f_k = freq[k];
        const double w = two_pi * f_k;
        const double inv_w = 1.0 / w;
        const double inv_w2 = inv_w * inv_w;

        double X = wpe2_hist[0] * inv_w2;
        double Y = wce_hist[0] * inv_w;
        double N1 = 1.0 - (X * (1.0 - X)) / (1.0 - X - Y * Y);
        if (N1 < 0.0) {
            N1 = 0.0;
        }
        double N_prev = sqrt(N1);
        double acc = 0.0;

        for (int j = 1; j <= k; ++j) {
            X = wpe2_hist[j] * inv_w2;
            Y = wce_hist[j] * inv_w;
            N1 = 1.0 - (X * (1.0 - X)) / (1.0 - X - Y * Y);
            if (N1 < 0.0) {
                N1 = 0.0;
            }
            const double N_curr = sqrt(N1);
            acc += (N_prev + N_curr) * dx_hist[j - 1];
            N_prev = N_curr;
        }

        const double k0 = four_pi_over_c * f_k;
        const double dphi = phase[k * phase_stride] + 0.5 * k0 * acc;
        const double N_last = (N_prev == 0.0) ? 1e-12 : N_prev;
        const double term = (2.0 * dphi / k0) / N_last;
        const double x_next = x_hist[k] - term;

        x_hist[k + 1] = x_next;
        dx_hist[k] = -term;
        const double Bt_next = Bt_num / (4086.0 * x_next);
        const double wce_next = e * Bt_next / me;
        wce_hist[k + 1] = wce_next;
        const double wpe2_next = w * (w - wce_next);
        wpe2_hist[k + 1] = wpe2_next;
        ne_hist[k + 1] = inv_c_pe * wpe2_next;
    }

    x3[0] = x0;
    n3[0] = use_n0_for_row0 ? fabs(n0) : fabs(ne_hist[0]);
    for (int k = 0; k < K; ++k) {
        const int out_idx = (k + 1) * out_stride;
        x3[out_idx] = 0.5 * (x_hist[k] + x_hist[k + 1]);
        n3[out_idx] = fabs(0.5 * (ne_hist[k] + ne_hist[k + 1]));
    }
}

static int run_with_workspace(
    double f0,
    double x0,
    double n0,
    int use_n0_for_row0,
    int K,
    int M,
    const double *freq,
    const double *phase,
    double IT,
    double *x3,
    double *n3
) {
    if (K < 0 || M <= 0) {
        return 0;
    }
    const int hist_len = K + 1;
    double stack_buf[5 * STACK_HIST_CAP];
    double *heap_buf = NULL;
    double *buf = stack_buf;

    if (hist_len > STACK_HIST_CAP) {
        heap_buf = (double *)malloc((size_t)(5 * hist_len) * sizeof(double));
        if (!heap_buf) {
            return -1;
        }
        buf = heap_buf;
    }

    double *x_hist = buf;
    double *wce_hist = buf + hist_len;
    double *wpe2_hist = buf + 2 * hist_len;
    double *ne_hist = buf + 3 * hist_len;
    double *dx_hist = buf + 4 * hist_len;

    for (int m = 0; m < M; ++m) {
        invert_profile_strided(
            f0,
            x0,
            n0,
            use_n0_for_row0,
            K,
            freq,
            phase + m,
            M,
            IT,
            x3 + m,
            n3 + m,
            M,
            x_hist,
            wce_hist,
            wpe2_hist,
            ne_hist,
            dx_hist
        );
    }

    free(heap_buf);
    return 0;
}

int refl_inversion_2_c(
    double f0,
    double x0,
    double n0,
    int K,
    const double *freq,
    const double *phase,
    double IT,
    double *x3,
    double *n3
) {
    return run_with_workspace(f0, x0, n0, 1, K, 1, freq, phase, IT, x3, n3);
}

int refl_inversion_batch_c(
    double f0,
    double x0,
    double n0,
    int K,
    int M,
    const double *freq,
    const double *phase,
    double IT,
    double *x3,
    double *n3
) {
    return run_with_workspace(f0, x0, n0, 0, K, M, freq, phase, IT, x3, n3);
}
