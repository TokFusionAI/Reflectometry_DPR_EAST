import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

_PKG_DIR = Path(__file__).resolve().parent
_LIB_EXT = ".dll" if os.name == "nt" else ".so"
_LIB_PATH = _PKG_DIR / f"_spectral_cuda_lib{_LIB_EXT}"
_SRC_PATH = _PKG_DIR / "_spectral_cuda.cu"

_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_C_FLOAT_P = ctypes.POINTER(ctypes.c_float)
_C_INT_P = ctypes.POINTER(ctypes.c_int)
_C_INT64_P = ctypes.POINTER(ctypes.c_int64)

_lib = None
_fn_spectral_cuda = None
_fn_recon_cuda = None
HAS_CUDA_KERNEL = False


def _load_cuda_library():
    global _lib, _fn_spectral_cuda, _fn_recon_cuda, HAS_CUDA_KERNEL
    if not _LIB_PATH.is_file():
        HAS_CUDA_KERNEL = False
        return False
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
        fn_spec = getattr(lib, "spectral_stage_cuda_c", None)
        fn_recon = getattr(lib, "reconstruct_single_cuda_c", None)
        if fn_spec is None or fn_recon is None:
            HAS_CUDA_KERNEL = False
            return False

        fn_spec.argtypes = [
            _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P,
        ]
        fn_spec.restype = ctypes.c_int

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

        _lib = lib
        _fn_spectral_cuda = fn_spec
        _fn_recon_cuda = fn_recon
        HAS_CUDA_KERNEL = True
        return True
    except OSError:
        _lib = None
        _fn_spectral_cuda = None
        _fn_recon_cuda = None
        HAS_CUDA_KERNEL = False
        return False


def build_cuda_library():
    """Compile `_spectral_cuda.cu` into the package directory and load it."""
    if not _SRC_PATH.is_file():
        raise FileNotFoundError(f"CUDA source not found: {_SRC_PATH}")
    nvcc = shutil.which("nvcc")
    if nvcc is None and Path("/usr/local/cuda/bin/nvcc").is_file():
        nvcc = "/usr/local/cuda/bin/nvcc"
    if nvcc is None:
        raise RuntimeError("nvcc not found on PATH or /usr/local/cuda/bin/nvcc")
    cmd = [
        nvcc,
        "-O3",
        "-arch=native",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        str(_SRC_PATH),
        "-lm",
        "-o",
        str(_LIB_PATH),
    ]
    subprocess.run(cmd, check=True)
    if not _load_cuda_library():
        raise RuntimeError(f"Compiled {_LIB_PATH}, but failed to load it via ctypes")
    return _LIB_PATH


def spectral_stage_cuda_c(
    q_c64,
    v_c64,
    w_c64,
    window_size,
    fs,
    band_f_start_3,
    band_f_end_3,
    filters_6,
):
    """Run the fused CUDA 256-pt Welch spectral stage."""
    if not HAS_CUDA_KERNEL or _fn_spectral_cuda is None:
        raise RuntimeError("Compiled CUDA spectral library is not available")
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

    rc = _fn_spectral_cuda(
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
        raise RuntimeError(f"spectral_stage_cuda_c failed with code {rc}")
    return packed


def reconstruct_single_cuda_c(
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
    """Run the fused CUDA spectral + C CPU stage in one native call."""
    if not HAS_CUDA_KERNEL or _fn_recon_cuda is None:
        raise RuntimeError("Compiled CUDA spectral library is not available")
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

    rc = _fn_recon_cuda(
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
        raise RuntimeError(f"reconstruct_single_cuda_c failed with code {rc}")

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


_load_cuda_library()
