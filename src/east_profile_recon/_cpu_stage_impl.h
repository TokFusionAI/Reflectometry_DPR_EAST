#ifndef EAST_CPU_STAGE_IMPL_H
#define EAST_CPU_STAGE_IMPL_H

#include <math.h>
#include <stdint.h>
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

static inline int cmp_double_nan_last(const void *pa, const void *pb) {
    const double a = *(const double *)pa;
    const double b = *(const double *)pb;
    const int na = isnan(a);
    const int nb = isnan(b);
    if (na && nb) return 0;
    if (na) return 1;
    if (nb) return -1;
    return (a > b) - (a < b);
}

static inline void sort_doubles_nan_last(double *arr, int n) {
    if (n <= 1) return;
    if (n <= 64) {
        for (int i = 1; i < n; ++i) {
            const double key = arr[i];
            const int key_nan = isnan(key);
            int j = i - 1;
            while (j >= 0) {
                const int aj_nan = isnan(arr[j]);
                if (key_nan) {
                    break;
                }
                if (!aj_nan && arr[j] <= key) {
                    break;
                }
                arr[j + 1] = arr[j];
                --j;
            }
            arr[j + 1] = key;
        }
    } else {
        qsort(arr, (size_t)n, sizeof(double), cmp_double_nan_last);
    }
}

static inline double median_nan_prop(const double *src, int n, double *scratch) {
    if (n <= 0) return NAN;
    for (int i = 0; i < n; ++i) {
        const double v = src[i];
        if (isnan(v)) return NAN;
        scratch[i] = v;
    }
    sort_doubles_nan_last(scratch, n);
    if (n & 1) {
        return scratch[n / 2];
    }
    return 0.5 * (scratch[n / 2 - 1] + scratch[n / 2]);
}

static inline int auto_select1_c(
    const double *fb_err,
    int n_total,
    double cusum_k,
    double cusum_h,
    double *scratch,
    double *dev_buf
) {
    const double floor_val = 0.1;
    int n_anchor = (int)(0.15 * n_total);
    if (n_anchor < 5) n_anchor = 5;
    if (n_anchor > n_total) n_anchor = n_total;

    const int n_win = n_total - n_anchor + 1;
    int best_start = 0;
    double best_score = 0.0;
    double best_center = 0.0;
    double best_sigma = floor_val;
    int has_best = 0;

    for (int i = 0; i < n_win; ++i) {
        const double center = median_nan_prop(fb_err + i, n_anchor, scratch);
        for (int m = 0; m < n_anchor; ++m) {
            dev_buf[m] = fabs(fb_err[i + m] - center);
        }
        const double mad = median_nan_prop(dev_buf, n_anchor, scratch);
        double sigma = 1.4826 * mad;
        if (sigma < floor_val) sigma = floor_val;
        const double score = center + sigma;
        if (!isnan(score) && (!has_best || score < best_score)) {
            has_best = 1;
            best_score = score;
            best_start = i;
            best_center = center;
            best_sigma = sigma;
        }
    }

    const int scan_len = n_total - best_start;
    double S = 0.0;
    int alarm_local = -1;
    for (int i = 0; i < scan_len; ++i) {
        const double zv = (fb_err[best_start + i] - best_center) / best_sigma;
        double inc = zv - cusum_k;
        if (inc > 3.0) inc = 3.0;
        S += inc;
        if (S < 0.0) S = 0.0;
        if (S >= cusum_h) {
            alarm_local = i;
            break;
        }
    }

    if (alarm_local < 0) {
        return n_total - 1;
    }
    int end_local = alarm_local;
    for (int i = alarm_local; i >= 0; --i) {
        const double zv = (fb_err[best_start + i] - best_center) / best_sigma;
        if (zv <= cusum_k) {
            end_local = i;
            break;
        }
    }
    return best_start + end_local;
}

static inline int auto_select2_from_peak_c(
    const double *peak,
    const double *peak_max,
    int W,
    double noise_scalar,
    double snr_threshold,
    int consecutive_below,
    double *snr_out,
    double *scores_buf,
    double *scratch,
    double *dev_buf
) {
    for (int i = 0; i < W; ++i) {
        snr_out[i] = (peak_max[i] > 0.0) ? (peak[i] / noise_scalar) : 0.0;
    }
    if (W <= 1) {
        return (W - 1 > 0) ? (W - 1) : 0;
    }

    int win = (int)(W * 0.1);
    if (win < 5) win = 5;
    if (win > W) win = W;
    const int n_scores = W - win + 1;

    double min_score = 0.0;
    int has_min = 0;
    for (int i = 0; i < n_scores; ++i) {
        const double center = median_nan_prop(snr_out + i, win, scratch);
        for (int m = 0; m < win; ++m) {
            dev_buf[m] = fabs(snr_out[i + m] - center);
        }
        const double mads = 1.4826 * median_nan_prop(dev_buf, win, scratch);
        const double sc = center + mads;
        scores_buf[i] = sc;
        if (!isnan(sc) && (!has_min || sc < min_score)) {
            has_min = 1;
            min_score = sc;
        }
    }

    int best_start = 0;
    if (has_min) {
        const double tol = 1e-8 + 1e-5 * fabs(min_score);
        int n_cand = 0;
        for (int i = 0; i < n_scores; ++i) {
            if (!isnan(scores_buf[i]) && fabs(scores_buf[i] - min_score) <= tol) {
                scratch[n_cand++] = (double)i;
            }
        }
        if (n_cand > 0) {
            best_start = (int)scratch[n_cand / 2];
        }
    }

    int max_start = W - consecutive_below;
    if (best_start < max_start) max_start = best_start;

    int crossing_start = -1;
    if (max_start >= 1) {
        for (int start = 1; start <= max_start; ++start) {
            int all_below = 1;
            for (int k = 0; k < consecutive_below; ++k) {
                if (!(snr_out[start + k] < snr_threshold)) {
                    all_below = 0;
                    break;
                }
            }
            if (all_below) {
                crossing_start = start;
                break;
            }
        }
    }

    if (crossing_start >= 0) {
        return crossing_start - 1;
    }
    for (int i = best_start; i >= 0; --i) {
        if (snr_out[i] >= snr_threshold) {
            return i;
        }
    }
    return (best_start - 1 > 0) ? (best_start - 1) : 0;
}

static inline double pchip_deriv(int k, int n_delta, const double *h, const double *delta) {
    if (k > 0 && k < n_delta) {
        const double d1 = delta[k - 1];
        const double d2 = delta[k];
        if (d1 * d2 <= 0.0) return 0.0;
        const double w1 = 2.0 * h[k] + h[k - 1];
        const double w2 = h[k] + 2.0 * h[k - 1];
        return (w1 + w2) / (w1 / d1 + w2 / d2);
    } else if (k == 0) {
        const double d = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1]);
        if (d * delta[0] < 0.0) return 0.0;
        return d;
    } else {
        const int n = n_delta - 1;
        const double d = ((2.0 * h[n] + h[n - 1]) * delta[n] - h[n] * delta[n - 1]) / (h[n] + h[n - 1]);
        if (d * delta[n] < 0.0) return 0.0;
        return d;
    }
}

static inline double pchip_interpolate_c(const double *x_orig, const double *y_orig, int N, double xi) {
    if (N < 2) {
        return (N == 1) ? y_orig[0] : NAN;
    }
    int lo = 0, hi = N;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (x_orig[mid] <= xi) lo = mid + 1;
        else hi = mid;
    }
    int idx = lo - 1;
    if (idx < 0) idx = 0;
    if (idx > N - 2) idx = N - 2;

    const int start = (idx - 1 > 0) ? (idx - 1) : 0;
    const int end = (idx + 3 < N) ? (idx + 3) : N;
    const int m = end - start;
    const double *x_sub = x_orig + start;
    const double *y_sub = y_orig + start;
    const int i = idx - start;

    if (m < 3) {
        return y_sub[0] + (y_sub[1] - y_sub[0]) * (xi - x_sub[0]) / (x_sub[1] - x_sub[0]);
    }
    double h[3], delta[3];
    const int n_delta = m - 1;
    for (int k = 0; k < n_delta; ++k) {
        h[k] = x_sub[k + 1] - x_sub[k];
        delta[k] = (y_sub[k + 1] - y_sub[k]) / h[k];
    }
    const double d0 = pchip_deriv(i, n_delta, h, delta);
    const double d1 = pchip_deriv(i + 1, n_delta, h, delta);
    const double x0 = x_sub[i], x1 = x_sub[i + 1];
    const double y0 = y_sub[i], y1 = y_sub[i + 1];
    const double dx = x1 - x0;
    if (dx == 0.0) return y0;
    const double t = (xi - x0) / dx;
    const double t2 = t * t;
    const double t3 = t2 * t;
    const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    const double h10 = t3 - 2.0 * t2 + t;
    const double h01 = -2.0 * t3 + 3.0 * t2;
    const double h11 = t3 - t2;
    return h00 * y0 + h10 * dx * d0 + h01 * y1 + h11 * dx * d1;
}

static inline int find_original_index_c(
    const double *freq,
    int n_freq,
    const double *freq_final,
    int n_freq_final,
    int64_t *out_idx,
    double *freq_keep,
    int *orig_indices
) {
    const int n_ff = n_freq_final - 1;
    if (n_ff <= 0 || n_freq <= 0) return 0;

    int n_keep = 0;
    for (int i = 0; i < n_freq; ++i) {
        if (!isnan(freq[i])) {
            freq_keep[n_keep] = freq[i];
            orig_indices[n_keep] = i;
            ++n_keep;
        }
    }
    if (n_keep == 0) return 0;

    int strictly_inc = 1;
    for (int i = 1; i < n_keep; ++i) {
        if (!(freq_keep[i - 1] < freq_keep[i])) {
            strictly_inc = 0;
            break;
        }
    }

    const double rel_tol = 1e-6;
    const double abs_tol = 1e-8;
    int out_count = 0;
    const double *ff = freq_final + 1;

    for (int j = 0; j < n_ff; ++j) {
        const double target = ff[j];
        if (isnan(target)) continue;

        int closest = 0;
        double min_dist = 0.0;
        if (strictly_inc) {
            int lo = 0, hi = n_keep;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (freq_keep[mid] < target) lo = mid + 1;
                else hi = mid;
            }
            const int left_idx = (lo - 1 > 0) ? (lo - 1) : 0;
            const int right_idx = (lo < n_keep - 1) ? lo : (n_keep - 1);
            const double ld = fabs(freq_keep[left_idx] - target);
            const double rd = fabs(freq_keep[right_idx] - target);
            if (ld <= rd) {
                closest = left_idx;
                min_dist = ld;
            } else {
                closest = right_idx;
                min_dist = rd;
            }
        } else {
            closest = 0;
            min_dist = fabs(freq_keep[0] - target);
            for (int i = 1; i < n_keep; ++i) {
                const double d = fabs(freq_keep[i] - target);
                if (d < min_dist) {
                    min_dist = d;
                    closest = i;
                }
            }
        }
        const double f_abs = fabs(target) * rel_tol;
        const double tol = (f_abs > abs_tol) ? f_abs : abs_tol;
        if (min_dist <= tol) {
            out_idx[out_count++] = (int64_t)orig_indices[closest];
        }
    }
    return out_count;
}

static inline int process_cpu_stage_impl(
    int n_win,
    const double *freq_m,
    const double *fb,
    const double *fb_err,
    const double *P_max,
    const double *bg_noise,
    const double *peak_3bin,
    const double *fb_vac_Q,
    const double *fb_err_vac_Q,
    const double *fb_vac_V,
    const double *fb_err_vac_V,
    const double *fb_vac_W,
    const double *fb_err_vac_W,
    double IT,
    double T_scan,
    double q_f0,
    double q_f1,
    double v_f0,
    double v_f1,
    double w_f0,
    double w_f1,
    double cusum_k,
    double cusum_h,
    double snr_threshold,
    int consecutive_below,
    double *R_108,
    double *N_108,
    double *R_final,
    double *N_final,
    int *n_final_out,
    int64_t *bounds,
    double *tau_final_out,
    double *freq_final_out,
    int *n_tau_out
) {
    if (n_win <= 0) return -1;

    const double R_zerone = 2.37;
    const double R_inwall = 1.354;
    const double c = 3.0e8;
    const double e = 1.602e-19;
    const double me = 9.1096e-31;
    const double Bt_n0 = (IT * 1.7) / (4086.0 * R_zerone);
    const double freq_zero = e * Bt_n0 / (2.0 * M_PI * me) / 1e9;
    const double dfdt_Q = (q_f1 - q_f0) * 4.0 / T_scan;
    const double dfdt_V = (v_f1 - v_f0) * 4.0 / T_scan;
    const double dfdt_W = (w_f1 - w_f0) * 6.0 / T_scan;

    const double *fq_Q = freq_m;
    const double *fq_V = freq_m + n_win;
    const double *fq_W = freq_m + 2 * n_win;
    const double *fb_Q = fb;
    const double *fb_V = fb + n_win;
    const double *fb_W = fb + 2 * n_win;
    const double *fbe_Q = fb_err;
    const double *fbe_V = fb_err + n_win;
    const double *fbe_W = fb_err + 2 * n_win;
    const double *pmax_Q = P_max;
    const double *pmax_V = P_max + n_win;
    const double *pmax_W = P_max + 2 * n_win;
    const double *bgn_Q = bg_noise;
    const double *bgn_V = bg_noise + n_win;
    const double *bgn_W = bg_noise + 2 * n_win;
    const double *pk_Q = peak_3bin;
    const double *pk_V = peak_3bin + n_win;
    const double *pk_W = peak_3bin + 2 * n_win;

    const int max_all = 3 * n_win;
    const int hist_cap = max_all + 2;
    double stack_d[22 * 130];
    int stack_i[12 * 130];
    unsigned char stack_u[3 * 130];
    double *heap_d = NULL;
    int *heap_i = NULL;
    unsigned char *heap_u = NULL;
    double *db = stack_d;
    int *ib = stack_i;
    unsigned char *ub = stack_u;

    if (hist_cap > 130) {
        heap_d = (double *)malloc((size_t)(22 * hist_cap) * sizeof(double));
        heap_i = (int *)malloc((size_t)(12 * hist_cap) * sizeof(int));
        heap_u = (unsigned char *)malloc((size_t)(3 * hist_cap));
        if (!heap_d || !heap_i || !heap_u) {
            free(heap_d);
            free(heap_i);
            free(heap_u);
            return -1;
        }
        db = heap_d;
        ib = heap_i;
        ub = heap_u;
    }

    double *tau_Q = db;
    double *tau_V = db + n_win;
    double *tau_W = db + 2 * n_win;
    double *te_Q = db + 3 * n_win;
    double *te_V = db + 4 * n_win;
    double *te_W = db + 5 * n_win;
    double *cur = db + 6 * n_win;

    double *freq_middle = cur; cur += hist_cap;
    double *fb_err_middle = cur; cur += hist_cap;
    double *tau_middle = cur; cur += hist_cap;
    double *tau_err_middle = cur; cur += hist_cap;
    double *scratch = cur; cur += hist_cap;
    double *dev_buf = cur; cur += hist_cap;
    double *noise_vals = cur; cur += hist_cap;
    double *peak_sel = cur; cur += hist_cap;
    double *pmax_sel = cur; cur += hist_cap;
    double *snr_buf = cur; cur += hist_cap;
    double *scores_buf = cur; cur += hist_cap;
    double *freq_hz = cur; cur += hist_cap;
    double *phase_hz = cur; cur += hist_cap;
    double *R_out = cur; cur += hist_cap;
    double *ne_out = cur; cur += hist_cap;
    double *x_hist = cur; cur += hist_cap;
    double *wce_hist = cur; cur += hist_cap;
    double *wpe2_hist = cur; cur += hist_cap;
    double *ne_hist = cur; cur += hist_cap;
    double *dx_hist = cur;

    int *orig_mid_idx = ib;
    int *all_to_mid = ib + hist_cap;
    int *orig_idx_tmp = ib + 2 * hist_cap;
    int64_t *final_index = (int64_t *)(ib + 3 * hist_cap);
    int64_t *ind_Q = final_index + hist_cap;
    int64_t *ind_V = ind_Q + hist_cap;
    int64_t *ind_W = ind_V + hist_cap;

    unsigned char *mask_Q = ub;
    unsigned char *mask_V = ub + n_win;
    unsigned char *mask_W = ub + 2 * n_win;

    for (int i = 0; i < n_win; ++i) {
        tau_Q[i] = ((fb_Q[i] - fb_vac_Q[i]) * 1e6) / dfdt_Q;
        te_Q[i] = sqrt(fbe_Q[i] * fbe_Q[i] + fb_err_vac_Q[i] * fb_err_vac_Q[i]) * 1e6 / dfdt_Q;
        tau_V[i] = ((fb_V[i] - fb_vac_V[i]) * 1e6) / dfdt_V;
        te_V[i] = sqrt(fbe_V[i] * fbe_V[i] + fb_err_vac_V[i] * fb_err_vac_V[i]) * 1e6 / dfdt_V;
        tau_W[i] = ((fb_W[i] - fb_vac_W[i]) * 1e6) / dfdt_W;
        te_W[i] = sqrt(fbe_W[i] * fbe_W[i] + fb_err_vac_W[i] * fb_err_vac_W[i]) * 1e6 / dfdt_W;
    }

    const double f1 = fq_V[0];
    const double f2 = fq_V[n_win - 1];
    int w_indices[10];
    int n_w_idx = 0;
    for (int i = 0; i < n_win; ++i) {
        mask_Q[i] = (fq_Q[i] < f1) ? 1 : 0;
        mask_V[i] = (i >= 1 && i < n_win - 1) ? 1 : 0;
        const unsigned char mw = (fq_W[i] > f2) ? 1 : 0;
        mask_W[i] = mw;
        if (mw && n_w_idx < 10) {
            w_indices[n_w_idx++] = i;
        }
    }

    double v_tail_fb[3], v_tail_fbe[3];
    int n_v_tail = 0;
    const int v_tail_start = (n_win - 4 > 1) ? (n_win - 4) : 1;
    for (int i = v_tail_start; i < n_win - 1 && n_v_tail < 3; ++i) {
        v_tail_fb[n_v_tail] = fb_V[i];
        v_tail_fbe[n_v_tail] = fbe_V[i];
        ++n_v_tail;
    }
    const double fb_ref = median_nan_prop(v_tail_fb, n_v_tail, scratch);
    const double fb_ref_err = median_nan_prop(v_tail_fbe, n_v_tail, scratch);

    unsigned char valid_w_starts[10];
    for (int j = 0; j < n_w_idx; ++j) {
        const int wi = w_indices[j];
        const double rad = 3.0 * sqrt(fbe_W[wi] * fbe_W[wi] + fb_ref_err * fb_ref_err);
        const double lim = isnan(rad) ? NAN : ((rad < 1.0) ? rad : 1.0);
        valid_w_starts[j] = (fbe_W[wi] <= 2.0 && fabs(fb_W[wi] - fb_ref) <= lim) ? 1 : 0;
    }

    int w_start = -1;
    for (int j = 0; j < n_w_idx - 1; ++j) {
        if (valid_w_starts[j] && valid_w_starts[j + 1] && (w_indices[j + 1] - w_indices[j] == 1)) {
            w_start = w_indices[j];
            break;
        }
    }
    if (w_start < 0) {
        for (int j = 0; j < n_w_idx; ++j) {
            if (fbe_W[w_indices[j]] <= 2.0) {
                w_start = w_indices[j];
                break;
            }
        }
    }
    if (w_start < 0) {
        free(heap_d);
        free(heap_i);
        free(heap_u);
        return -2;
    }

    if (n_w_idx > 0) {
        const int max_idx_pos = (6 < n_w_idx - 1) ? 6 : (n_w_idx - 1);
        const int max_start = w_indices[max_idx_pos];
        if (w_start > max_start) w_start = max_start;
    }
    for (int i = 0; i < w_start && i < n_win; ++i) {
        mask_W[i] = 0;
    }

    int n_all = 0;
    int n_mid = 0;
    int q_count = 0, v_count = 0;
    int q_end = -1, v_end = -1;

    for (int i = 0; i < n_win; ++i) {
        if (!mask_Q[i]) continue;
        ++q_count;
        if (fq_Q[i] > freq_zero) {
            freq_middle[n_mid] = fq_Q[i];
            fb_err_middle[n_mid] = fbe_Q[i];
            tau_middle[n_mid] = tau_Q[i];
            tau_err_middle[n_mid] = te_Q[i];
            orig_mid_idx[n_mid] = n_all;
            all_to_mid[n_all] = n_mid;
            q_end = n_mid;
            ++n_mid;
        } else {
            all_to_mid[n_all] = -1;
        }
        ++n_all;
    }
    for (int i = 0; i < n_win; ++i) {
        if (!mask_V[i]) continue;
        ++v_count;
        if (fq_V[i] > freq_zero) {
            freq_middle[n_mid] = fq_V[i];
            fb_err_middle[n_mid] = fbe_V[i];
            tau_middle[n_mid] = tau_V[i];
            tau_err_middle[n_mid] = te_V[i];
            orig_mid_idx[n_mid] = n_all;
            all_to_mid[n_all] = n_mid;
            v_end = n_mid;
            ++n_mid;
        } else {
            all_to_mid[n_all] = -1;
        }
        ++n_all;
    }
    for (int i = 0; i < n_win; ++i) {
        if (!mask_W[i]) continue;
        if (fq_W[i] > freq_zero) {
            freq_middle[n_mid] = fq_W[i];
            fb_err_middle[n_mid] = fbe_W[i];
            tau_middle[n_mid] = tau_W[i];
            tau_err_middle[n_mid] = te_W[i];
            orig_mid_idx[n_mid] = n_all;
            all_to_mid[n_all] = n_mid;
            ++n_mid;
        } else {
            all_to_mid[n_all] = -1;
        }
        ++n_all;
    }

    if (n_mid <= 0) {
        free(heap_d);
        free(heap_i);
        free(heap_u);
        return -1;
    }

    const int ind1 = auto_select1_c(fb_err_middle, n_mid, cusum_k, cusum_h, scratch, dev_buf);

    int n_noise = 0;
    for (int i = 0; i < n_win; ++i) {
        if (mask_Q[i] && fq_Q[i] > freq_zero) noise_vals[n_noise++] = bgn_Q[i];
    }
    for (int i = 0; i < n_win; ++i) {
        if (mask_V[i] && fq_V[i] > freq_zero) noise_vals[n_noise++] = bgn_V[i];
    }
    for (int i = 0; i < n_win; ++i) {
        if (mask_W[i] && fq_W[i] > freq_zero) noise_vals[n_noise++] = bgn_W[i];
    }
    sort_doubles_nan_last(noise_vals, n_noise);
    const int trim = (int)floor(n_noise * 0.10 + 0.5);
    const int lo_n = trim;
    const int hi_n = trim ? (n_noise - trim) : n_noise;
    double noise_sum = 0.0;
    for (int i = lo_n; i < hi_n; ++i) {
        noise_sum += noise_vals[i];
    }
    const double plasma_global_noise = noise_sum / (double)(hi_n - lo_n);

    int band_idx = -1;
    int band_offset = 0;
    int band_count = 0;
    if (q_end >= 0 && ind1 <= q_end) {
        band_idx = 0;
        band_offset = 0;
        for (int i = 0; i < n_win; ++i) {
            if (mask_Q[i]) {
                peak_sel[band_count] = pk_Q[i];
                pmax_sel[band_count] = pmax_Q[i];
                ++band_count;
            }
        }
    } else if (v_end >= 0 && ind1 <= v_end && (q_end < 0 || ind1 > q_end)) {
        band_idx = 1;
        band_offset = q_count;
        for (int i = 0; i < n_win; ++i) {
            if (mask_V[i]) {
                peak_sel[band_count] = pk_V[i];
                pmax_sel[band_count] = pmax_V[i];
                ++band_count;
            }
        }
    } else if (v_end >= 0 && ind1 > v_end) {
        band_idx = 2;
        band_offset = q_count + v_count;
        for (int i = 0; i < n_win; ++i) {
            if (mask_W[i]) {
                peak_sel[band_count] = pk_W[i];
                pmax_sel[band_count] = pmax_W[i];
                ++band_count;
            }
        }
    }

    int ind2 = ind1;
    int has_selected_snr = 0;
    double selected_ind2_snr = 0.0;
    if (band_idx >= 0) {
        const int ind2_middle = auto_select2_from_peak_c(
            peak_sel,
            pmax_sel,
            band_count,
            plasma_global_noise,
            snr_threshold,
            consecutive_below,
            snr_buf,
            scores_buf,
            scratch,
            dev_buf
        );
        if (ind2_middle >= 0 && ind2_middle < band_count) {
            const int mapped = all_to_mid[band_offset + ind2_middle];
            if (mapped >= 0) {
                ind2 = mapped;
                has_selected_snr = 1;
                selected_ind2_snr = snr_buf[ind2_middle];
            }
        }
    }

    int final_ind = (ind1 < ind2) ? ind1 : ind2;
    if (has_selected_snr && ind1 < ind2 && (ind2 - ind1) > 2 && selected_ind2_snr > snr_threshold) {
        final_ind = ind2;
    }

    const int n_valid = final_ind + 1;
    const double tau_zero = pchip_interpolate_c(freq_middle, tau_middle, n_valid, freq_zero);
    const int n_tau = n_valid + 1;
    tau_final_out[0] = tau_zero;
    freq_final_out[0] = freq_zero;
    for (int i = 0; i < n_valid; ++i) {
        tau_final_out[i + 1] = tau_middle[i];
        freq_final_out[i + 1] = freq_middle[i];
    }
    *n_tau_out = n_tau;

    const double tau_vac_ns = (2.0 * (R_zerone - R_inwall) / c) * 1e9;
    const double two_pi_1e9 = 2.0 * M_PI * 1e9;
    double ph_acc = 0.0;
    double x_prev = two_pi_1e9 * freq_final_out[0];
    double y_prev = (tau_vac_ns + tau_final_out[0]) / 1e9;
    const int K = n_tau - 1;
    for (int i = 0; i < K; ++i) {
        const double x_cur = two_pi_1e9 * freq_final_out[i + 1];
        const double y_cur = (tau_vac_ns + tau_final_out[i + 1]) / 1e9;
        ph_acc += 0.5 * (x_cur - x_prev) * (y_cur + y_prev);
        phase_hz[i] = ph_acc;
        freq_hz[i] = freq_final_out[i + 1] * 1e9;
        x_prev = x_cur;
        y_prev = y_cur;
    }

    invert_profile_strided(
        freq_zero * 1e9,
        R_zerone,
        0.0,
        1,
        K,
        freq_hz,
        phase_hz,
        1,
        IT,
        R_out,
        ne_out,
        1,
        x_hist,
        wce_hist,
        wpe2_hist,
        ne_hist,
        dx_hist
    );
    for (int i = 0; i < n_tau; ++i) {
        ne_out[i] /= 1e19;
    }

    const int n_final_idx = find_original_index_c(
        freq_middle, n_mid, freq_final_out, n_tau, final_index, scratch, orig_idx_tmp
    );
    const int ind_Q_len = find_original_index_c(
        fq_Q, n_win, freq_final_out, n_tau, ind_Q, scratch, orig_idx_tmp
    );
    const int ind_V_len = find_original_index_c(
        fq_V, n_win, freq_final_out, n_tau, ind_V, scratch, orig_idx_tmp
    );
    find_original_index_c(
        fq_W, n_win, freq_final_out, n_tau, ind_W, scratch, orig_idx_tmp
    );

    const int Q_LEN = 32, V_LEN = 38, W_LEN = 38;
    const int TOTAL_LEN = Q_LEN + V_LEN + W_LEN;
    const int QV_LEN = Q_LEN + V_LEN;
    const int ind_QV_len = ind_Q_len + ind_V_len;

    int a_len = 0, b_len = 0, c_len = 0;
    int64_t a_first = 0, a_last = 0, b_first = 0, b_last = 0, c_first = 0, c_last = 0;
    for (int i = 0; i < TOTAL_LEN; ++i) {
        R_108[i] = 0.0;
        N_108[i] = 0.0;
    }

    int point = 1;
    for (int i = 0; i < n_final_idx; ++i) {
        const int64_t fi = final_index[i];
        if (fi >= 0 && fi < ind_Q_len) {
            const int64_t pt = ind_Q[fi];
            if (pt >= 0 && pt < TOTAL_LEN) {
                if (a_len == 0) a_first = pt;
                a_last = pt;
                ++a_len;
                R_108[pt] = R_out[point];
                N_108[pt] = ne_out[point];
                ++point;
            }
        }
    }
    for (int i = 0; i < n_final_idx; ++i) {
        const int64_t fi = final_index[i];
        if (fi >= ind_Q_len && fi < ind_QV_len) {
            const int64_t pt = ind_V[fi - ind_Q_len] + Q_LEN;
            if (pt >= 0 && pt < TOTAL_LEN) {
                if (b_len == 0) b_first = pt;
                b_last = pt;
                ++b_len;
                R_108[pt] = R_out[point];
                N_108[pt] = ne_out[point];
                ++point;
            }
        }
    }
    for (int i = 0; i < n_final_idx; ++i) {
        const int64_t fi = final_index[i];
        if (fi >= ind_QV_len) {
            const int64_t pt = ind_W[fi - ind_QV_len] + QV_LEN;
            if (pt >= 0 && pt < TOTAL_LEN) {
                if (c_len == 0) c_first = pt;
                c_last = pt;
                ++c_len;
                R_108[pt] = R_out[point];
                N_108[pt] = ne_out[point];
                ++point;
            }
        }
    }

    int64_t idx0 = -1;
    if (a_len > 0) idx0 = a_first;
    else if (b_len > 0) idx0 = b_first;
    else if (c_len > 0) idx0 = c_first;
    if (idx0 > 0) {
        R_108[idx0 - 1] = 2.3700;
        N_108[idx0 - 1] = 0.0;
    }

    int nf = 0;
    for (int i = 0; i < TOTAL_LEN; ++i) {
        if (R_108[i] < 1.95) {
            R_108[i] = 0.0;
            N_108[i] = 0.0;
        } else if (R_108[i] > 0.0) {
            R_final[nf] = R_108[i];
            N_final[nf] = N_108[i];
            ++nf;
        }
    }
    *n_final_out = nf;

    for (int i = 0; i < 6; ++i) bounds[i] = 0;
    if (a_len > 0) {
        bounds[0] = a_first;
        bounds[1] = a_last;
    }
    if (b_len > 0) {
        bounds[2] = b_first;
        bounds[3] = b_last;
    }
    if (c_len > 0) {
        bounds[4] = c_first;
        bounds[5] = c_last;
    }

    free(heap_d);
    free(heap_i);
    free(heap_u);
    return 0;
}

static inline int process_cpu_stage_packed_impl(
    int n_win,
    const double *packed_6x3xN,
    const double *vac_6xN,
    double IT,
    double T_scan,
    double q_f0,
    double q_f1,
    double v_f0,
    double v_f1,
    double w_f0,
    double w_f1,
    double cusum_k,
    double cusum_h,
    double snr_threshold,
    int consecutive_below,
    double *R_108,
    double *N_108,
    double *R_final,
    double *N_final,
    int *n_final_out,
    int64_t *bounds,
    double *tau_final_out,
    double *freq_final_out,
    int *n_tau_out
) {
    const int plane = 3 * n_win;
    return process_cpu_stage_impl(
        n_win,
        packed_6x3xN,
        packed_6x3xN + plane,
        packed_6x3xN + 2 * plane,
        packed_6x3xN + 3 * plane,
        packed_6x3xN + 4 * plane,
        packed_6x3xN + 5 * plane,
        vac_6xN,
        vac_6xN + n_win,
        vac_6xN + 2 * n_win,
        vac_6xN + 3 * n_win,
        vac_6xN + 4 * n_win,
        vac_6xN + 5 * n_win,
        IT,
        T_scan,
        q_f0,
        q_f1,
        v_f0,
        v_f1,
        w_f0,
        w_f1,
        cusum_k,
        cusum_h,
        snr_threshold,
        consecutive_below,
        R_108,
        N_108,
        R_final,
        N_final,
        n_final_out,
        bounds,
        tau_final_out,
        freq_final_out,
        n_tau_out
    );
}

#endif /* EAST_CPU_STAGE_IMPL_H */
