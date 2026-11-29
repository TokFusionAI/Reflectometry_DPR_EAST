#include "_cpu_stage_impl.h"

#ifdef _OPENMP
#include <omp.h>
#endif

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

int process_cpu_stage_c(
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
    return process_cpu_stage_impl(
        n_win,
        freq_m,
        fb,
        fb_err,
        P_max,
        bg_noise,
        peak_3bin,
        fb_vac_Q,
        fb_err_vac_Q,
        fb_vac_V,
        fb_err_vac_V,
        fb_vac_W,
        fb_err_vac_W,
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

int process_cpu_stage_packed_c(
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
    return process_cpu_stage_packed_impl(
        n_win,
        packed_6x3xN,
        vac_6xN,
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

/* ---------- Track 3: OpenMP Radix-4 256-pt FP64 Welch Spectral Stage ---------- */

static double g_hamming_256[256];
static double g_tw1r[85], g_tw1i[85];
static double g_tw2r[85], g_tw2i[85];
static double g_tw3r[85], g_tw3i[85];
static int g_fft_tables_ready = 0;

static void ensure_fft256_tables(void) {
    if (g_fft_tables_ready) return;
    const double two_pi_over_256 = 2.0 * M_PI / 256.0;
    for (int k = 0; k < 256; ++k) {
        g_hamming_256[k] = 0.54 - 0.46 * cos(two_pi_over_256 * (double)k);
    }
    /* Stage offsets: m=4 -> base 0 (4), m=16 -> base 4 (16), m=64 -> base 20 (64) */
    int off = 0;
    for (int m = 4; m <= 64; m <<= 2) {
        const double angle_step = -2.0 * M_PI / (double)(m << 2);
        for (int r = 0; r < m; ++r) {
            const double a1 = angle_step * (double)r;
            g_tw1r[off] = cos(a1);       g_tw1i[off] = sin(a1);
            g_tw2r[off] = cos(2.0 * a1); g_tw2i[off] = sin(2.0 * a1);
            g_tw3r[off] = cos(3.0 * a1); g_tw3i[off] = sin(3.0 * a1);
            ++off;
        }
    }
    g_fft_tables_ready = 1;
}

static inline void fft256_radix4_f64(double *re, double *im) {
    /* Base-4 digit reversal in-place */
    for (int i = 0; i < 256; ++i) {
        const int rev =
            ((i & 0x03) << 6) |
            ((i & 0x0C) << 2) |
            ((i & 0x30) >> 2) |
            ((i & 0xC0) >> 6);
        if (i < rev) {
            const double tr = re[i], ti = im[i];
            re[i] = re[rev];
            im[i] = im[rev];
            re[rev] = tr;
            im[rev] = ti;
        }
    }

    /* Stage 0: m = 1, stride = 4 (all twiddles = 1) */
    for (int j = 0; j < 256; j += 4) {
        const double t0r = re[j], t0i = im[j];
        const double t1r = re[j + 1], t1i = im[j + 1];
        const double t2r = re[j + 2], t2i = im[j + 2];
        const double t3r = re[j + 3], t3i = im[j + 3];

        const double u0r = t0r + t2r, u0i = t0i + t2i;
        const double u1r = t0r - t2r, u1i = t0i - t2i;
        const double u2r = t1r + t3r, u2i = t1i + t3i;
        const double u3r = t1r - t3r, u3i = t1i - t3i;

        re[j] = u0r + u2r;
        im[j] = u0i + u2i;
        re[j + 1] = u1r + u3i;
        im[j + 1] = u1i - u3r;
        re[j + 2] = u0r - u2r;
        im[j + 2] = u0i - u2i;
        re[j + 3] = u1r - u3i;
        im[j + 3] = u1i + u3r;
    }

    /* Stages 1..3: m = 4, 16, 64 (using precomputed twiddles) */
    int tw_off = 0;
    for (int m = 4; m <= 64; m <<= 2) {
        const int step = m << 2;
        for (int r = 0; r < m; ++r) {
            const double w1r = g_tw1r[tw_off], w1i = g_tw1i[tw_off];
            const double w2r = g_tw2r[tw_off], w2i = g_tw2i[tw_off];
            const double w3r = g_tw3r[tw_off], w3i = g_tw3i[tw_off];
            ++tw_off;
            for (int j = r; j < 256; j += step) {
                const int i1 = j + m;
                const int i2 = j + 2 * m;
                const int i3 = j + 3 * m;

                const double t0r = re[j], t0i = im[j];
                const double x1r = re[i1], x1i = im[i1];
                const double x2r = re[i2], x2i = im[i2];
                const double x3r = re[i3], x3i = im[i3];

                const double t1r = w1r * x1r - w1i * x1i;
                const double t1i = w1r * x1i + w1i * x1r;
                const double t2r = w2r * x2r - w2i * x2i;
                const double t2i = w2r * x2i + w2i * x2r;
                const double t3r = w3r * x3r - w3i * x3i;
                const double t3i = w3r * x3i + w3i * x3r;

                const double u0r = t0r + t2r, u0i = t0i + t2i;
                const double u1r = t0r - t2r, u1i = t0i - t2i;
                const double u2r = t1r + t3r, u2i = t1i + t3i;
                const double u3r = t1r - t3r, u3i = t1i - t3i;

                re[j] = u0r + u2r;
                im[j] = u0i + u2i;
                re[i1] = u1r + u3i;
                im[i1] = u1i - u3r;
                re[i2] = u0r - u2r;
                im[i2] = u0i - u2i;
                re[i3] = u1r - u3i;
                im[i3] = u1i + u3r;
            }
        }
    }
}

int spectral_stage_cpu_c(
    const float *q_c64,
    const float *v_c64,
    const float *w_c64,
    int period,
    int scan_len,
    int window_size,
    double fs,
    const double *band_f_start_3,
    const double *band_f_end_3,
    const double *filters_6,
    double *packed_out_6x3xN
) {
    const int step_size = window_size / 2;
    const int n_segments = (scan_len - window_size) / step_size + 1;
    const int flattened_len = period * window_size;
    if (n_segments <= 0 || flattened_len < 256) {
        return -1;
    }
    const int n_frames = (flattened_len - 256) / 128 + 1;

    ensure_fft256_tables();
    const double *win = g_hamming_256;
    double win_sq = 0.0;
    for (int k = 0; k < 256; ++k) {
        win_sq += win[k] * win[k];
    }
    const double scale = 1.0 / ((double)n_frames * win_sq * fs);

    double f_mhz[256];
    const double df_mhz = (fs / 256.0) / 1e6;
    for (int k = 0; k < 256; ++k) {
        f_mhz[k] = (-127.0 + (double)k) * df_mhz;
    }

    const float *bands[3] = {q_c64, v_c64, w_c64};
    const int plane = 3 * n_segments;
    const double inv_e = exp(-1.0);
    const double g95 = exp(-0.5 * 1.96 * 1.96);
    const int total_tasks = 3 * n_segments;

    int task;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_tasks >= 16)
#endif
    for (task = 0; task < total_tasks; ++task) {
        const int b = task / n_segments;
        const int s = task % n_segments;
        const float *sig = bands[b];
        const int col0 = s * step_size;

        /* 1. Compute complex64 window mean in float32 (exact PyTorch parity) */
        float sum_re_f = 0.0f, sum_im_f = 0.0f;
        for (int p = 0; p < period; ++p) {
            const float *row = sig + (size_t)2 * ((size_t)p * (size_t)scan_len + (size_t)col0);
            for (int j = 0; j < window_size; ++j) {
                sum_re_f += row[2 * j];
                sum_im_f += row[2 * j + 1];
            }
        }
        const float mean_re_f = sum_re_f / (float)flattened_len;
        const float mean_im_f = sum_im_f / (float)flattened_len;

        /* Materialize centered complex128 window on stack if small enough */
        double stack_w_re[1024], stack_w_im[1024];
        double *w_re = stack_w_re;
        double *w_im = stack_w_im;
        double *heap_w = NULL;
        if (flattened_len > 1024) {
            heap_w = (double *)malloc((size_t)(2 * flattened_len) * sizeof(double));
            w_re = heap_w;
            w_im = heap_w + flattened_len;
        }
        int idx_w = 0;
        for (int p = 0; p < period; ++p) {
            const float *row = sig + (size_t)2 * ((size_t)p * (size_t)scan_len + (size_t)col0);
            for (int j = 0; j < window_size; ++j) {
                w_re[idx_w] = (double)(row[2 * j] - mean_re_f);
                w_im[idx_w] = (double)(row[2 * j + 1] - mean_im_f);
                ++idx_w;
            }
        }

        double P_shifted[256];
        for (int k = 0; k < 256; ++k) P_shifted[k] = 0.0;

        for (int fr = 0; fr < n_frames; ++fr) {
            const int base = fr * 128;
            double fm_re = 0.0, fm_im = 0.0;
            for (int k = 0; k < 256; ++k) {
                fm_re += w_re[base + k];
                fm_im += w_im[base + k];
            }
            fm_re /= 256.0;
            fm_im /= 256.0;

            double fft_re[256], fft_im[256];
            for (int k = 0; k < 256; ++k) {
                fft_re[k] = (w_re[base + k] - fm_re) * win[k];
                fft_im[k] = (w_im[base + k] - fm_im) * win[k];
            }
            fft256_radix4_f64(fft_re, fft_im);
            for (int k = 0; k < 256; ++k) {
                P_shifted[k ^ 128] += fft_re[k] * fft_re[k] + fft_im[k] * fft_im[k];
            }
        }
        free(heap_w);

        for (int k = 0; k < 256; ++k) {
            P_shifted[k] *= scale;
        }

        const double lo_f = filters_6[2 * b];
        const double hi_f = filters_6[2 * b + 1];
        unsigned char mask[256];
        double P1_max = 0.0;
        int peak_idx = -1;
        for (int k = 0; k < 256; ++k) {
            const unsigned char mk = (f_mhz[k] > lo_f && f_mhz[k] < hi_f) ? 1 : 0;
            mask[k] = mk;
            if (mk) {
                const double pv = P_shifted[k];
                if (peak_idx < 0 || pv > P1_max) {
                    P1_max = pv;
                    peak_idx = k;
                }
            }
        }

        const double thresh = P1_max * inv_e;
        const double bg_thresh = P1_max * g95;
        double sum_P = 0.0;
        double num_fb = 0.0;
        double bg_sum = 0.0;
        int bg_cnt = 0;

        for (int k = 0; k < 256; ++k) {
            if (!mask[k]) continue;
            const double pv = P_shifted[k];
            if (pv >= thresh) {
                sum_P += pv;
                num_fb += f_mhz[k] * pv;
            }
            if (pv < bg_thresh) {
                bg_sum += pv;
                ++bg_cnt;
            }
        }

        const double sum_P_safe = sum_P + 1e-12;
        const double fb_val = num_fb / sum_P_safe;
        double var_num = 0.0;
        for (int k = 0; k < 256; ++k) {
            if (!mask[k]) continue;
            const double pv = P_shifted[k];
            if (pv >= thresh) {
                const double d = f_mhz[k] - fb_val;
                var_num += d * d * pv;
            }
        }
        const double fbe_val = sqrt(var_num / sum_P_safe);
        const double bg_val = (bg_cnt > 0) ? (bg_sum / (double)bg_cnt) : NAN;

        double pk_sum = 0.0;
        int pk_cnt = 0;
        if (peak_idx >= 0) {
            for (int d = -1; d <= 1; ++d) {
                const int nk = peak_idx + d;
                if (nk >= 0 && nk < 256 && mask[nk]) {
                    pk_sum += P_shifted[nk];
                    ++pk_cnt;
                }
            }
        }
        const double pk_val = (pk_cnt > 0) ? (pk_sum / (double)pk_cnt) : 0.0;

        const double f0_b = band_f_start_3[b];
        const double f1_b = band_f_end_3[b];
        const double mid_pos = (double)col0 + 0.5 * (double)(window_size - 1);
        const double freq_m_val = f0_b + (f1_b - f0_b) * (mid_pos / (double)(scan_len - 1));

        const int out_pos = b * n_segments + s;
        packed_out_6x3xN[0 * plane + out_pos] = freq_m_val;
        packed_out_6x3xN[1 * plane + out_pos] = fb_val;
        packed_out_6x3xN[2 * plane + out_pos] = fbe_val;
        packed_out_6x3xN[3 * plane + out_pos] = P1_max;
        packed_out_6x3xN[4 * plane + out_pos] = bg_val;
        packed_out_6x3xN[5 * plane + out_pos] = pk_val;
    }

    return 0;
}

int reconstruct_single_cpu_c(
    const float *q_c64,
    const float *v_c64,
    const float *w_c64,
    int period,
    int scan_len,
    int window_size,
    double fs,
    const double *band_f_start_3,
    const double *band_f_end_3,
    const double *filters_6,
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
    const int step_size = window_size / 2;
    const int n_win = (scan_len - window_size) / step_size + 1;
    if (n_win <= 0) return -1;

    double stack_packed[6 * 3 * 128];
    double *heap_packed = NULL;
    double *packed = stack_packed;
    if (n_win > 128) {
        heap_packed = (double *)malloc((size_t)(18 * n_win) * sizeof(double));
        if (!heap_packed) return -1;
        packed = heap_packed;
    }

    int rc = spectral_stage_cpu_c(
        q_c64,
        v_c64,
        w_c64,
        period,
        scan_len,
        window_size,
        fs,
        band_f_start_3,
        band_f_end_3,
        filters_6,
        packed
    );
    if (rc == 0) {
        rc = process_cpu_stage_packed_impl(
            n_win,
            packed,
            vac_6xN,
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

    free(heap_packed);
    return rc;
}

/* ---------- Track 4: Fast 8-channel int16 I/Q Extraction ---------- */

void extract_qvw_from_int16_c(
    const int16_t *raw_8ch,
    int L,
    int period,
    int scan_len,
    int period_len,
    int delay_samples,
    double time_point,
    double ts_iq,
    double *t_out,
    float *q_out,
    float *v_out,
    float *w_out
) {
    if (L <= 0 || period <= 0 || scan_len <= 0) return;

    int best_idx = 0;
    int16_t best_val = raw_8ch[6];
    for (int i = 1; i < L; ++i) {
        const int16_t val = raw_8ch[(size_t)i * 8 + 6];
        if (val > best_val) {
            best_val = val;
            best_idx = i;
        }
    }

    const int l_batch = best_idx / period_len;
    const int ind_batch = (best_idx - l_batch * period_len) + delay_samples;
    const int base_start = ind_batch + (period_len - scan_len);
    const int max_idx = L - 1;

    for (int p = 0; p < period; ++p) {
        const int p_off = base_start + p * period_len;
        const int out_row = p * scan_len;
        for (int j = 0; j < scan_len; ++j) {
            int idx = p_off + j;
            if (idx < 0) idx = 0;
            else if (idx > max_idx) idx = max_idx;

            const size_t raw_off = (size_t)idx * 8;
            const int out_i = out_row + j;
            t_out[out_i] = (time_point + (double)idx * ts_iq) * 1000.0;
            q_out[2 * out_i] = (float)raw_8ch[raw_off + 0];
            q_out[2 * out_i + 1] = (float)raw_8ch[raw_off + 1];
            v_out[2 * out_i] = (float)raw_8ch[raw_off + 2];
            v_out[2 * out_i + 1] = (float)raw_8ch[raw_off + 3];
            w_out[2 * out_i] = (float)raw_8ch[raw_off + 4];
            w_out[2 * out_i + 1] = (float)raw_8ch[raw_off + 5];
        }
    }
}
