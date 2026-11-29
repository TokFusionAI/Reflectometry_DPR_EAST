#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
#include "_cpu_stage_impl.h"
}

__device__ __forceinline__ int rev4_256(int i) {
    return ((i & 0x03) << 6) |
           ((i & 0x0C) << 2) |
           ((i & 0x30) >> 2) |
           ((i & 0xC0) >> 6);
}

__global__ void spectral_fused_kernel(
    const float * __restrict__ qvw_c64_dev,
    int period,
    int scan_len,
    int window_size,
    double fs,
    double f_start_0,
    double f_start_1,
    double f_start_2,
    double f_end_0,
    double f_end_1,
    double f_end_2,
    double flt_lo_0,
    double flt_hi_0,
    double flt_lo_1,
    double flt_hi_1,
    double flt_lo_2,
    double flt_hi_2,
    double * __restrict__ packed_out_dev
) {
    const int step_size = window_size >> 1;
    const int n_segments = (scan_len - window_size) / step_size + 1;
    const int flattened_len = period * window_size;
    const int n_frames = (flattened_len - 256) / 128 + 1;

    const int blk = blockIdx.x;
    const int b = blk / n_segments;
    const int s = blk % n_segments;
    const int tid = threadIdx.x;  // 0..255
    const int col0 = s * step_size;

    const float *sig = qvw_c64_dev + (size_t)b * (size_t)period * (size_t)scan_len * 2;

    /* Shared buffers reused across phases to stay comfortably under 48 KB:
       s_re[4][256] (8 KB) + s_im[4][256] (8 KB) + P_acc[256] (2 KB) + w_re/im[1024] (16 KB) = 34 KB */
    __shared__ double s_re[4][256];
    __shared__ double s_im[4][256];
    __shared__ double P_acc[256];
    __shared__ double w_re[1024];
    __shared__ double w_im[1024];
    __shared__ float s_mean_re;
    __shared__ float s_mean_im;
    __shared__ double frame_mean_re[4][2];
    __shared__ double frame_mean_im[4][2];
    __shared__ double s_fb_val;

    /* 1. Cooperative complex64 mean over flattened_len elements (reuses s_re[0..1] as float) */
    float *s_f_re = (float *)s_re[0];
    float *s_f_im = (float *)s_re[1];

    float sum_re_f = 0.0f;
    float sum_im_f = 0.0f;
    for (int idx = tid; idx < flattened_len; idx += 256) {
        const int p = idx / window_size;
        const int j = idx - p * window_size;
        const size_t off = ((size_t)p * (size_t)scan_len + (size_t)(col0 + j)) * 2;
        sum_re_f += sig[off];
        sum_im_f += sig[off + 1];
    }
    s_f_re[tid] = sum_re_f;
    s_f_im[tid] = sum_im_f;
    __syncthreads();

    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_f_re[tid] += s_f_re[tid + offset];
            s_f_im[tid] += s_f_im[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_mean_re = s_f_re[0] / (float)flattened_len;
        s_mean_im = s_f_im[0] / (float)flattened_len;
    }
    __syncthreads();

    const float mean_re_f = s_mean_re;
    const float mean_im_f = s_mean_im;

    /* 2. Cache centered complex128 window in shared memory (when <= 1024) */
    if (flattened_len <= 1024) {
        for (int idx = tid; idx < flattened_len; idx += 256) {
            const int p = idx / window_size;
            const int j = idx - p * window_size;
            const size_t off = ((size_t)p * (size_t)scan_len + (size_t)(col0 + j)) * 2;
            w_re[idx] = (double)(sig[off] - mean_re_f);
            w_im[idx] = (double)(sig[off + 1] - mean_im_f);
        }
    }

    /* 3. Periodic Hamming window normalization & Welch PSD via 4 concurrent radix-4 FFTs */
    const double two_pi_over_256 = 2.0 * M_PI / 256.0;
    const double win_k = 0.54 - 0.46 * cos(two_pi_over_256 * (double)tid);
    P_acc[tid] = 0.0;
    s_re[0][tid] = win_k * win_k;
    __syncthreads();
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_re[0][tid] += s_re[0][tid + offset];
        }
        __syncthreads();
    }
    const double scale = 1.0 / ((double)n_frames * s_re[0][0] * fs);
    __syncthreads();

    const int fl = tid >> 6;     // 0..3 (frame within batch of 4)
    const int ltid = tid & 63;   // 0..63 (64 threads = 2 warps per frame)
    const int warp_in_frame = ltid >> 5;  // 0 or 1
    const int lane = tid & 31;

    for (int fr_base = 0; fr_base < n_frames; fr_base += 4) {
        const int fr = fr_base + fl;
        const int active = (fr < n_frames);
        double loc_re[4], loc_im[4];
        double fsum_re = 0.0, fsum_im = 0.0;
        if (active) {
            const int base = fr * 128;
            for (int q = 0; q < 4; ++q) {
                const int k = ltid + q * 64;
                const int idx = base + k;
                double vr, vi;
                if (flattened_len <= 1024) {
                    vr = w_re[idx];
                    vi = w_im[idx];
                } else {
                    const int p = idx / window_size;
                    const int j = idx - p * window_size;
                    const size_t off = ((size_t)p * (size_t)scan_len + (size_t)(col0 + j)) * 2;
                    vr = (double)(sig[off] - mean_re_f);
                    vi = (double)(sig[off + 1] - mean_im_f);
                }
                loc_re[q] = vr;
                loc_im[q] = vi;
                fsum_re += vr;
                fsum_im += vi;
            }
        }
        /* Warp-reduce 32 -> 1, then combine the 2 warps of each frame */
        for (int off = 16; off > 0; off >>= 1) {
            fsum_re += __shfl_down_sync(0xFFFFFFFFu, fsum_re, off);
            fsum_im += __shfl_down_sync(0xFFFFFFFFu, fsum_im, off);
        }
        if (lane == 0) {
            frame_mean_re[fl][warp_in_frame] = fsum_re;
            frame_mean_im[fl][warp_in_frame] = fsum_im;
        }
        __syncthreads();

        if (active) {
            const double fm_re = (frame_mean_re[fl][0] + frame_mean_re[fl][1]) / 256.0;
            const double fm_im = (frame_mean_im[fl][0] + frame_mean_im[fl][1]) / 256.0;
            for (int q = 0; q < 4; ++q) {
                const int k = ltid + q * 64;
                const double wk = 0.54 - 0.46 * cos(two_pi_over_256 * (double)k);
                const int rk = rev4_256(k);
                s_re[fl][rk] = (loc_re[q] - fm_re) * wk;
                s_im[fl][rk] = (loc_im[q] - fm_im) * wk;
            }
        }
        __syncthreads();

        /* 4 radix-4 FFT stages (m = 1, 4, 16, 64) */
        for (int m = 1; m <= 64; m <<= 2) {
            if (active) {
                const int r = ltid & (m - 1);
                const int j = ((ltid - r) << 2) + r;
                const int i1 = j + m;
                const int i2 = j + 2 * m;
                const int i3 = j + 3 * m;

                const double t0r = s_re[fl][j], t0i = s_im[fl][j];
                double t1r = s_re[fl][i1], t1i = s_im[fl][i1];
                double t2r = s_re[fl][i2], t2i = s_im[fl][i2];
                double t3r = s_re[fl][i3], t3i = s_im[fl][i3];

                if (m > 1 && r > 0) {
                    const double a1 = (-2.0 * M_PI / (double)(m << 2)) * (double)r;
                    double w1r, w1i, w2r, w2i, w3r, w3i;
                    sincos(a1, &w1i, &w1r);
                    sincos(2.0 * a1, &w2i, &w2r);
                    sincos(3.0 * a1, &w3i, &w3r);

                    const double n1r = w1r * t1r - w1i * t1i;
                    const double n1i = w1r * t1i + w1i * t1r;
                    const double n2r = w2r * t2r - w2i * t2i;
                    const double n2i = w2r * t2i + w2i * t2r;
                    const double n3r = w3r * t3r - w3i * t3i;
                    const double n3i = w3r * t3i + w3i * t3r;
                    t1r = n1r; t1i = n1i;
                    t2r = n2r; t2i = n2i;
                    t3r = n3r; t3i = n3i;
                }

                const double u0r = t0r + t2r, u0i = t0i + t2i;
                const double u1r = t0r - t2r, u1i = t0i - t2i;
                const double u2r = t1r + t3r, u2i = t1i + t3i;
                const double u3r = t1r - t3r, u3i = t1i - t3i;

                s_re[fl][j]  = u0r + u2r;
                s_im[fl][j]  = u0i + u2i;
                s_re[fl][i1] = u1r + u3i;
                s_im[fl][i1] = u1i - u3r;
                s_re[fl][i2] = u0r - u2r;
                s_im[fl][i2] = u0i - u2i;
                s_re[fl][i3] = u1r - u3i;
                s_im[fl][i3] = u1i + u3r;
            }
            __syncthreads();
        }

        const int rem = n_frames - fr_base;
        const int nf_cur = (rem < 4) ? rem : 4;
        double psum = 0.0;
        for (int f_i = 0; f_i < nf_cur; ++f_i) {
            const double xr = s_re[f_i][tid];
            const double xi = s_im[f_i][tid];
            psum += xr * xr + xi * xi;
        }
        P_acc[tid ^ 128] += psum;
        __syncthreads();
    }

    /* 4. Beat frequency, width, background noise, and 3-bin peak reductions (reuse s_re/s_im) */
    const double lo_f = (b == 0) ? flt_lo_0 : ((b == 1) ? flt_lo_1 : flt_lo_2);
    const double hi_f = (b == 0) ? flt_hi_0 : ((b == 1) ? flt_hi_1 : flt_hi_2);
    const double f_val = (-127.0 + (double)tid) * ((fs / 256.0) / 1e6);
    const double P_shifted = P_acc[tid] * scale;
    const unsigned char in_mask = (f_val > lo_f && f_val < hi_f) ? 1 : 0;
    const double p_band = in_mask ? P_shifted : 0.0;

    double *s_Pband = s_re[0];
    double *s_max_val = s_re[1];
    double *s_sumP = s_re[2];
    double *s_numFb = s_re[3];
    double *s_bgSum = s_im[0];
    int *s_max_idx = (int *)s_im[1];
    int *s_bgCnt = (int *)s_im[2];
    unsigned char *s_mask = (unsigned char *)s_im[3];

    s_Pband[tid] = p_band;
    s_mask[tid] = in_mask;
    s_max_val[tid] = in_mask ? p_band : -1.0;
    s_max_idx[tid] = in_mask ? tid : 256;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            const double rv = s_max_val[tid + off];
            const int ri = s_max_idx[tid + off];
            const double lv = s_max_val[tid];
            const int li = s_max_idx[tid];
            if (rv > lv || (rv == lv && ri < li)) {
                s_max_val[tid] = rv;
                s_max_idx[tid] = ri;
            }
        }
        __syncthreads();
    }

    const double P1_max = (s_max_idx[0] < 256) ? s_max_val[0] : 0.0;
    const int peak_idx = s_max_idx[0];
    const double inv_e = exp(-1.0);
    const double g95 = exp(-0.5 * 1.96 * 1.96);

    const int sig_keep = (in_mask && p_band >= P1_max * inv_e);
    const int bg_keep = (in_mask && p_band < P1_max * g95);

    s_sumP[tid] = sig_keep ? p_band : 0.0;
    s_numFb[tid] = sig_keep ? (f_val * p_band) : 0.0;
    s_bgSum[tid] = bg_keep ? p_band : 0.0;
    s_bgCnt[tid] = bg_keep ? 1 : 0;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_sumP[tid] += s_sumP[tid + off];
            s_numFb[tid] += s_numFb[tid + off];
            s_bgSum[tid] += s_bgSum[tid + off];
            s_bgCnt[tid] += s_bgCnt[tid + off];
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_fb_val = s_numFb[0] / (s_sumP[0] + 1e-12);
    }
    __syncthreads();

    const double fb_val = s_fb_val;
    const double diff_f = f_val - fb_val;
    s_numFb[tid] = sig_keep ? (diff_f * diff_f * p_band) : 0.0;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_numFb[tid] += s_numFb[tid + off];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const double sum_P_safe = s_sumP[0] + 1e-12;
        const double fbe_val = sqrt(s_numFb[0] / sum_P_safe);
        const double bg_val = (s_bgCnt[0] > 0) ? (s_bgSum[0] / (double)s_bgCnt[0]) : NAN;

        double pk_sum = 0.0;
        int pk_cnt = 0;
        if (peak_idx < 256) {
            for (int d = -1; d <= 1; ++d) {
                const int nk = peak_idx + d;
                if (nk >= 0 && nk < 256 && s_mask[nk]) {
                    pk_sum += s_Pband[nk];
                    ++pk_cnt;
                }
            }
        }
        const double pk_val = (pk_cnt > 0) ? (pk_sum / (double)pk_cnt) : 0.0;

        const double f0_b = (b == 0) ? f_start_0 : ((b == 1) ? f_start_1 : f_start_2);
        const double f1_b = (b == 0) ? f_end_0 : ((b == 1) ? f_end_1 : f_end_2);
        const double mid_pos = (double)col0 + 0.5 * (double)(window_size - 1);
        const double freq_m_val = f0_b + (f1_b - f0_b) * (mid_pos / (double)(scan_len - 1));

        const int plane = 3 * n_segments;
        const int out_pos = b * n_segments + s;
        packed_out_dev[0 * plane + out_pos] = freq_m_val;
        packed_out_dev[1 * plane + out_pos] = fb_val;
        packed_out_dev[2 * plane + out_pos] = fbe_val;
        packed_out_dev[3 * plane + out_pos] = P1_max;
        packed_out_dev[4 * plane + out_pos] = bg_val;
        packed_out_dev[5 * plane + out_pos] = pk_val;
    }
}

struct CudaReconWorkspace {
    int period;
    int scan_len;
    int n_segments;
    float *h_qvw;
    float *d_qvw;
    double *h_packed;
    double *d_packed;
    cudaStream_t stream;
    int initialized;
};

static CudaReconWorkspace g_ws = {0, 0, 0, NULL, NULL, NULL, NULL, NULL, 0};

static int ensure_workspace(int period, int scan_len, int n_segments) {
    if (g_ws.initialized && g_ws.period == period && g_ws.scan_len == scan_len && g_ws.n_segments == n_segments) {
        return 0;
    }
    if (g_ws.h_qvw) cudaFreeHost(g_ws.h_qvw);
    if (g_ws.d_qvw) cudaFree(g_ws.d_qvw);
    if (g_ws.h_packed) cudaFreeHost(g_ws.h_packed);
    if (g_ws.d_packed) cudaFree(g_ws.d_packed);
    g_ws.h_qvw = NULL;
    g_ws.d_qvw = NULL;
    g_ws.h_packed = NULL;
    g_ws.d_packed = NULL;

    if (!g_ws.initialized) {
        if (cudaStreamCreateWithFlags(&g_ws.stream, cudaStreamNonBlocking) != cudaSuccess) {
            return -1;
        }
        g_ws.initialized = 1;
    }

    const size_t qvw_bytes = (size_t)3 * (size_t)period * (size_t)scan_len * 2 * sizeof(float);
    const size_t packed_bytes = (size_t)6 * (size_t)3 * (size_t)n_segments * sizeof(double);

    if (cudaMallocHost((void **)&g_ws.h_qvw, qvw_bytes) != cudaSuccess) return -1;
    if (cudaMalloc((void **)&g_ws.d_qvw, qvw_bytes) != cudaSuccess) return -1;
    if (cudaMallocHost((void **)&g_ws.h_packed, packed_bytes) != cudaSuccess) return -1;
    if (cudaMalloc((void **)&g_ws.d_packed, packed_bytes) != cudaSuccess) return -1;

    g_ws.period = period;
    g_ws.scan_len = scan_len;
    g_ws.n_segments = n_segments;
    return 0;
}

extern "C" int spectral_stage_cuda_c(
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
    if (n_segments <= 0 || flattened_len < 256) return -1;
    if (ensure_workspace(period, scan_len, n_segments) != 0) return -1;

    const size_t band_floats = (size_t)period * (size_t)scan_len * 2;
    const size_t band_bytes = band_floats * sizeof(float);
    memcpy(g_ws.h_qvw, q_c64, band_bytes);
    memcpy(g_ws.h_qvw + band_floats, v_c64, band_bytes);
    memcpy(g_ws.h_qvw + 2 * band_floats, w_c64, band_bytes);

    const size_t qvw_bytes = 3 * band_bytes;
    const size_t packed_bytes = (size_t)18 * (size_t)n_segments * sizeof(double);

    if (cudaMemcpyAsync(g_ws.d_qvw, g_ws.h_qvw, qvw_bytes, cudaMemcpyHostToDevice, g_ws.stream) != cudaSuccess) {
        return -1;
    }

    spectral_fused_kernel<<<3 * n_segments, 256, 0, g_ws.stream>>>(
        g_ws.d_qvw,
        period,
        scan_len,
        window_size,
        fs,
        band_f_start_3[0],
        band_f_start_3[1],
        band_f_start_3[2],
        band_f_end_3[0],
        band_f_end_3[1],
        band_f_end_3[2],
        filters_6[0],
        filters_6[1],
        filters_6[2],
        filters_6[3],
        filters_6[4],
        filters_6[5],
        g_ws.d_packed
    );
    if (cudaGetLastError() != cudaSuccess) return -1;

    if (cudaMemcpyAsync(g_ws.h_packed, g_ws.d_packed, packed_bytes, cudaMemcpyDeviceToHost, g_ws.stream) != cudaSuccess) {
        return -1;
    }
    if (cudaStreamSynchronize(g_ws.stream) != cudaSuccess) return -1;

    if (packed_out_6x3xN != NULL) {
        memcpy(packed_out_6x3xN, g_ws.h_packed, packed_bytes);
    }
    return 0;
}

extern "C" int reconstruct_single_cuda_c(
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
    if (spectral_stage_cuda_c(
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
            NULL
        ) != 0) {
        return -1;
    }
    return process_cpu_stage_packed_impl(
        n_win,
        g_ws.h_packed,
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
