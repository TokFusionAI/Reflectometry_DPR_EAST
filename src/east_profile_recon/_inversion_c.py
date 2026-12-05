import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

_PKG_DIR = Path(__file__).resolve().parent
_LIB_EXT = ".dll" if os.name == "nt" else ".so"
_LIB_PATH = _PKG_DIR / f"_inversion{_LIB_EXT}"
_SRC_PATH = _PKG_DIR / "_inversion.c"

_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_C_FLOAT_P = ctypes.POINTER(ctypes.c_float)
_C_INT_P = ctypes.POINTER(ctypes.c_int)
_C_INT16_P = ctypes.POINTER(ctypes.c_int16)
_C_INT64_P = ctypes.POINTER(ctypes.c_int64)

_lib = None
_fn_single = None
_fn_batch = None
_fn_cpu_stage = None
_fn_cpu_stage_packed = None
_fn_spectral_cpu = None
_fn_recon_cpu = None
_fn_extract_qvw = None

HAS_C_INVERSION = False
HAS_C_CPU_STAGE = False
HAS_C_CPU_FULL = False
HAS_C_IQ_LOADER = False


def _load_c_library():
    global _lib, _fn_single, _fn_batch, _fn_cpu_stage, _fn_cpu_stage_packed
    global _fn_spectral_cpu, _fn_recon_cpu, _fn_extract_qvw
    global HAS_C_INVERSION, HAS_C_CPU_STAGE, HAS_C_CPU_FULL, HAS_C_IQ_LOADER
    if not _LIB_PATH.is_file():
        HAS_C_INVERSION = False
        HAS_C_CPU_STAGE = False
        HAS_C_CPU_FULL = False
        HAS_C_IQ_LOADER = False
        return False
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
        fn_single = lib.refl_inversion_2_c
        fn_single.argtypes = [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            _C_DOUBLE_P,
            _C_DOUBLE_P,
            ctypes.c_double,
            _C_DOUBLE_P,
            _C_DOUBLE_P,
        ]
        fn_single.restype = ctypes.c_int

        fn_batch = lib.refl_inversion_batch_c
        fn_batch.argtypes = [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            _C_DOUBLE_P,
            _C_DOUBLE_P,
            ctypes.c_double,
            _C_DOUBLE_P,
            _C_DOUBLE_P,
        ]
        fn_batch.restype = ctypes.c_int

        fn_cpu = getattr(lib, "process_cpu_stage_c", None)
        if fn_cpu is not None:
            fn_cpu.argtypes = [
                ctypes.c_int,
                _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P,
                _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P,
                _C_INT_P, _C_INT64_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_INT_P,
            ]
            fn_cpu.restype = ctypes.c_int
            _fn_cpu_stage = fn_cpu
            HAS_C_CPU_STAGE = True
        else:
            _fn_cpu_stage = None
            HAS_C_CPU_STAGE = False

        fn_packed = getattr(lib, "process_cpu_stage_packed_c", None)
        if fn_packed is not None:
            fn_packed.argtypes = [
                ctypes.c_int,
                _C_DOUBLE_P,
                _C_DOUBLE_P,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P,
                _C_INT_P, _C_INT64_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_INT_P,
            ]
            fn_packed.restype = ctypes.c_int
        _fn_cpu_stage_packed = fn_packed

        fn_spec = getattr(lib, "spectral_stage_cpu_c", None)
        if fn_spec is not None:
            fn_spec.argtypes = [
                _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P,
            ]
            fn_spec.restype = ctypes.c_int
        _fn_spectral_cpu = fn_spec

        fn_recon = getattr(lib, "reconstruct_single_cpu_c", None)
        if fn_recon is not None:
            fn_recon.argtypes = [
                _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P,
                _C_INT_P, _C_INT64_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_INT_P,
            ]
            fn_recon.restype = ctypes.c_int
        _fn_recon_cpu = fn_recon
        HAS_C_CPU_FULL = (fn_spec is not None) and (fn_recon is not None)

        fn_iq = getattr(lib, "extract_qvw_from_int16_c", None)
        if fn_iq is not None:
            fn_iq.argtypes = [
                _C_INT16_P,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_double, ctypes.c_double,
                _C_DOUBLE_P, _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P,
            ]
            fn_iq.restype = None
            _fn_extract_qvw = fn_iq
            HAS_C_IQ_LOADER = True
        else:
            _fn_extract_qvw = None
            HAS_C_IQ_LOADER = False

        _lib = lib
        _fn_single = fn_single
        _fn_batch = fn_batch
        HAS_C_INVERSION = True
        return True
    except OSError:
        _lib = None
        _fn_single = None
        _fn_batch = None
        _fn_cpu_stage = None
        _fn_cpu_stage_packed = None
        _fn_spectral_cpu = None
        _fn_recon_cpu = None
        _fn_extract_qvw = None
        HAS_C_INVERSION = False
        HAS_C_CPU_STAGE = False
        HAS_C_CPU_FULL = False
        HAS_C_IQ_LOADER = False
        return False


def build_c_library():
    """Compile `_inversion.c` (with OpenMP if available) and load it."""
    if not _SRC_PATH.is_file():
        raise FileNotFoundError(f"C source not found: {_SRC_PATH}")
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        raise RuntimeError("No C compiler (gcc/cc) found on PATH")
    base_cmd = [compiler, "-O3", "-std=c99", "-shared", "-fPIC", str(_SRC_PATH), "-lm", "-o", str(_LIB_PATH)]
    try:
        subprocess.run(base_cmd[:4] + ["-fopenmp"] + base_cmd[4:], check=True)
    except subprocess.CalledProcessError:
        subprocess.run(base_cmd, check=True)
    if not _load_c_library():
        raise RuntimeError(f"Compiled {_LIB_PATH}, but failed to load it via ctypes")
    return _LIB_PATH


def refl_inversion_2_c(f0, x0, n0, freq, phase, IT):
    """Run the compiled C single-profile refractive-index inversion."""
    if not HAS_C_INVERSION or _fn_single is None:
        raise RuntimeError("Compiled C inversion library is not available")
    freq_arr = np.ascontiguousarray(freq, dtype=np.float64)
    phase_arr = np.ascontiguousarray(phase, dtype=np.float64)
    K = int(freq_arr.shape[0])
    x3 = np.empty(K + 1, dtype=np.float64)
    n3 = np.empty(K + 1, dtype=np.float64)
    freq_ptr = freq_arr.ctypes.data_as(_C_DOUBLE_P) if K > 0 else ctypes.cast(0, _C_DOUBLE_P)
    phase_ptr = phase_arr.ctypes.data_as(_C_DOUBLE_P) if K > 0 else ctypes.cast(0, _C_DOUBLE_P)
    rc = _fn_single(
        float(f0),
        float(x0),
        float(n0),
        K,
        freq_ptr,
        phase_ptr,
        float(IT),
        x3.ctypes.data_as(_C_DOUBLE_P),
        n3.ctypes.data_as(_C_DOUBLE_P),
    )
    if rc != 0:
        raise MemoryError("Failed to allocate workspace in refl_inversion_2_c")
    return x3, n3


def refl_inversion_batch_c(f0, x0, n0, freq, phase, IT):
    """Run the compiled C batched refractive-index inversion."""
    if not HAS_C_INVERSION or _fn_batch is None:
        raise RuntimeError("Compiled C inversion library is not available")
    freq_arr = np.ascontiguousarray(freq, dtype=np.float64)
    phase_arr = np.ascontiguousarray(phase, dtype=np.float64)
    K, M = phase_arr.shape
    x3 = np.empty((K + 1, M), dtype=np.float64)
    n3 = np.empty((K + 1, M), dtype=np.float64)
    if M == 0:
        return x3, n3
    freq_ptr = freq_arr.ctypes.data_as(_C_DOUBLE_P) if K > 0 else ctypes.cast(0, _C_DOUBLE_P)
    phase_ptr = phase_arr.ctypes.data_as(_C_DOUBLE_P) if K > 0 else ctypes.cast(0, _C_DOUBLE_P)
    rc = _fn_batch(
        float(f0),
        float(x0),
        float(n0),
        int(K),
        int(M),
        freq_ptr,
        phase_ptr,
        float(IT),
        x3.ctypes.data_as(_C_DOUBLE_P),
        n3.ctypes.data_as(_C_DOUBLE_P),
    )
    if rc != 0:
        raise MemoryError("Failed to allocate workspace in refl_inversion_batch_c")
    return x3, n3


def process_cpu_stage_c(
    freq_m,
    fb,
    fb_err,
    P_max,
    bg_noise,
    peak_3bin,
    vacuum_data,
    IT,
    T_scan,
    Q_f,
    V_f,
    W_f,
    cusum_k,
    cusum_h,
    snr_threshold,
    consecutive_below,
):
    """Run the full CPU post-processing stage in compiled C."""
    if not HAS_C_CPU_STAGE or _fn_cpu_stage is None:
        raise RuntimeError("Compiled C process_cpu_stage_c is not available")

    freq_m_a = np.ascontiguousarray(freq_m, dtype=np.float64)
    fb_a = np.ascontiguousarray(fb, dtype=np.float64)
    fb_err_a = np.ascontiguousarray(fb_err, dtype=np.float64)
    pmax_a = np.ascontiguousarray(P_max, dtype=np.float64)
    bgn_a = np.ascontiguousarray(bg_noise, dtype=np.float64)
    pk_a = np.ascontiguousarray(peak_3bin, dtype=np.float64)

    n_win = int(freq_m_a.shape[1])
    v0, v1, v2, v3, v4, v5 = (np.ascontiguousarray(v, dtype=np.float64) for v in vacuum_data)

    R_108 = np.empty(108, dtype=np.float64)
    N_108 = np.empty(108, dtype=np.float64)
    R_final_buf = np.empty(108, dtype=np.float64)
    N_final_buf = np.empty(108, dtype=np.float64)
    n_final_c = ctypes.c_int(0)
    bounds = np.empty(6, dtype=np.int64)
    tau_buf = np.empty(3 * n_win + 1, dtype=np.float64)
    freq_buf = np.empty(3 * n_win + 1, dtype=np.float64)
    n_tau_c = ctypes.c_int(0)

    rc = _fn_cpu_stage(
        n_win,
        freq_m_a.ctypes.data_as(_C_DOUBLE_P),
        fb_a.ctypes.data_as(_C_DOUBLE_P),
        fb_err_a.ctypes.data_as(_C_DOUBLE_P),
        pmax_a.ctypes.data_as(_C_DOUBLE_P),
        bgn_a.ctypes.data_as(_C_DOUBLE_P),
        pk_a.ctypes.data_as(_C_DOUBLE_P),
        v0.ctypes.data_as(_C_DOUBLE_P),
        v1.ctypes.data_as(_C_DOUBLE_P),
        v2.ctypes.data_as(_C_DOUBLE_P),
        v3.ctypes.data_as(_C_DOUBLE_P),
        v4.ctypes.data_as(_C_DOUBLE_P),
        v5.ctypes.data_as(_C_DOUBLE_P),
        float(IT),
        float(T_scan),
        float(Q_f[0]),
        float(Q_f[1]),
        float(V_f[0]),
        float(V_f[1]),
        float(W_f[0]),
        float(W_f[1]),
        float(cusum_k),
        float(cusum_h),
        float(snr_threshold),
        int(consecutive_below),
        R_108.ctypes.data_as(_C_DOUBLE_P),
        N_108.ctypes.data_as(_C_DOUBLE_P),
        R_final_buf.ctypes.data_as(_C_DOUBLE_P),
        N_final_buf.ctypes.data_as(_C_DOUBLE_P),
        ctypes.byref(n_final_c),
        bounds.ctypes.data_as(_C_INT64_P),
        tau_buf.ctypes.data_as(_C_DOUBLE_P),
        freq_buf.ctypes.data_as(_C_DOUBLE_P),
        ctypes.byref(n_tau_c),
    )
    if rc == -2:
        raise ValueError("No valid W-band starting point was found")
    if rc != 0:
        raise RuntimeError(f"process_cpu_stage_c failed with code {rc}")

    nf = int(n_final_c.value)
    nt = int(n_tau_c.value)
    return (
        R_final_buf[:nf].copy(),
        N_final_buf[:nf].copy(),
        bounds,
        R_108,
        N_108,
        tau_buf[:nt].copy(),
        freq_buf[:nt].copy(),
    )


def spectral_stage_cpu_c(
    q_c64,
    v_c64,
    w_c64,
    window_size,
    fs,
    band_f_start_3,
    band_f_end_3,
    filters_6,
):
    """Run the OpenMP radix-4 256-pt FP64 Welch spectral stage in C."""
    if not HAS_C_CPU_FULL or _fn_spectral_cpu is None:
        raise RuntimeError("Compiled C spectral_stage_cpu_c is not available")
    q_a = np.ascontiguousarray(q_c64, dtype=np.complex64)
    v_a = np.ascontiguousarray(v_c64, dtype=np.complex64)
    w_a = np.ascontiguousarray(w_c64, dtype=np.complex64)
    period, scan_len = q_a.shape
    step = window_size // 2
    n_win = (scan_len - window_size) // step + 1
    packed = np.empty((6, 3, n_win), dtype=np.float64)
    f_start_a = np.ascontiguousarray(band_f_start_3, dtype=np.float64)
    f_end_a = np.ascontiguousarray(band_f_end_3, dtype=np.float64)
    flt_a = np.ascontiguousarray(filters_6, dtype=np.float64)

    rc = _fn_spectral_cpu(
        q_a.ctypes.data_as(_C_FLOAT_P),
        v_a.ctypes.data_as(_C_FLOAT_P),
        w_a.ctypes.data_as(_C_FLOAT_P),
        int(period),
        int(scan_len),
        int(window_size),
        float(fs),
        f_start_a.ctypes.data_as(_C_DOUBLE_P),
        f_end_a.ctypes.data_as(_C_DOUBLE_P),
        flt_a.ctypes.data_as(_C_DOUBLE_P),
        packed.ctypes.data_as(_C_DOUBLE_P),
    )
    if rc != 0:
        raise RuntimeError(f"spectral_stage_cpu_c failed with code {rc}")
    return packed


def reconstruct_single_cpu_c(
    q_c64,
    v_c64,
    w_c64,
    window_size,
    fs,
    band_f_start_3,
    band_f_end_3,
    filters_6,
    vac_6xN,
    IT,
    T_scan,
    Q_f,
    V_f,
    W_f,
    cusum_k,
    cusum_h,
    snr_threshold,
    consecutive_below,
):
    """Run the entire single-profile spectral + inversion pipeline in one C call."""
    if not HAS_C_CPU_FULL or _fn_recon_cpu is None:
        raise RuntimeError("Compiled C reconstruct_single_cpu_c is not available")
    q_a = np.ascontiguousarray(q_c64, dtype=np.complex64)
    v_a = np.ascontiguousarray(v_c64, dtype=np.complex64)
    w_a = np.ascontiguousarray(w_c64, dtype=np.complex64)
    period, scan_len = q_a.shape
    step = window_size // 2
    n_win = (scan_len - window_size) // step + 1

    f_start_a = np.ascontiguousarray(band_f_start_3, dtype=np.float64)
    f_end_a = np.ascontiguousarray(band_f_end_3, dtype=np.float64)
    flt_a = np.ascontiguousarray(filters_6, dtype=np.float64)
    vac_a = np.ascontiguousarray(vac_6xN, dtype=np.float64)

    R_108 = np.empty(108, dtype=np.float64)
    N_108 = np.empty(108, dtype=np.float64)
    R_final_buf = np.empty(108, dtype=np.float64)
    N_final_buf = np.empty(108, dtype=np.float64)
    n_final_c = ctypes.c_int(0)
    bounds = np.empty(6, dtype=np.int64)
    tau_buf = np.empty(3 * n_win + 1, dtype=np.float64)
    freq_buf = np.empty(3 * n_win + 1, dtype=np.float64)
    n_tau_c = ctypes.c_int(0)

    rc = _fn_recon_cpu(
        q_a.ctypes.data_as(_C_FLOAT_P),
        v_a.ctypes.data_as(_C_FLOAT_P),
        w_a.ctypes.data_as(_C_FLOAT_P),
        int(period),
        int(scan_len),
        int(window_size),
        float(fs),
        f_start_a.ctypes.data_as(_C_DOUBLE_P),
        f_end_a.ctypes.data_as(_C_DOUBLE_P),
        flt_a.ctypes.data_as(_C_DOUBLE_P),
        vac_a.ctypes.data_as(_C_DOUBLE_P),
        float(IT),
        float(T_scan),
        float(Q_f[0]),
        float(Q_f[1]),
        float(V_f[0]),
        float(V_f[1]),
        float(W_f[0]),
        float(W_f[1]),
        float(cusum_k),
        float(cusum_h),
        float(snr_threshold),
        int(consecutive_below),
        R_108.ctypes.data_as(_C_DOUBLE_P),
        N_108.ctypes.data_as(_C_DOUBLE_P),
        R_final_buf.ctypes.data_as(_C_DOUBLE_P),
        N_final_buf.ctypes.data_as(_C_DOUBLE_P),
        ctypes.byref(n_final_c),
        bounds.ctypes.data_as(_C_INT64_P),
        tau_buf.ctypes.data_as(_C_DOUBLE_P),
        freq_buf.ctypes.data_as(_C_DOUBLE_P),
        ctypes.byref(n_tau_c),
    )
    if rc == -2:
        raise ValueError("No valid W-band starting point was found")
    if rc != 0:
        raise RuntimeError(f"reconstruct_single_cpu_c failed with code {rc}")

    nf = int(n_final_c.value)
    nt = int(n_tau_c.value)
    return (
        R_final_buf[:nf].copy(),
        N_final_buf[:nf].copy(),
        bounds,
        R_108,
        N_108,
        tau_buf[:nt].copy(),
        freq_buf[:nt].copy(),
    )


def extract_qvw_from_int16_c(
    raw_int16,
    L,
    period,
    scan_len,
    period_len,
    delay_samples,
    time_point,
    ts_iq,
):
    """Extract trigger-aligned Q/V/W complex64 arrays from interleaved 8-ch int16."""
    if not HAS_C_IQ_LOADER or _fn_extract_qvw is None:
        raise RuntimeError("Compiled C extract_qvw_from_int16_c is not available")
    raw_a = np.ascontiguousarray(raw_int16, dtype=np.int16)
    t_out = np.empty((period, scan_len), dtype=np.float64)
    q_out = np.empty((period, scan_len), dtype=np.complex64)
    v_out = np.empty((period, scan_len), dtype=np.complex64)
    w_out = np.empty((period, scan_len), dtype=np.complex64)
    _fn_extract_qvw(
        raw_a.ctypes.data_as(_C_INT16_P),
        int(L),
        int(period),
        int(scan_len),
        int(period_len),
        int(delay_samples),
        float(time_point),
        float(ts_iq),
        t_out.ctypes.data_as(_C_DOUBLE_P),
        q_out.ctypes.data_as(_C_FLOAT_P),
        v_out.ctypes.data_as(_C_FLOAT_P),
        w_out.ctypes.data_as(_C_FLOAT_P),
    )
    return t_out, q_out, v_out, w_out


_load_c_library()
