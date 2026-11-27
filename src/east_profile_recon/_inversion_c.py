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

_lib = None
_fn_single = None
_fn_batch = None
HAS_C_INVERSION = False


def _load_c_library():
    global _lib, _fn_single, _fn_batch, HAS_C_INVERSION
    if not _LIB_PATH.is_file():
        HAS_C_INVERSION = False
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

        _lib = lib
        _fn_single = fn_single
        _fn_batch = fn_batch
        HAS_C_INVERSION = True
        return True
    except OSError:
        _lib = None
        _fn_single = None
        _fn_batch = None
        HAS_C_INVERSION = False
        return False


def build_c_library():
    """Compile `_inversion.c` into the package directory and load it."""
    if not _SRC_PATH.is_file():
        raise FileNotFoundError(f"C source not found: {_SRC_PATH}")
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        raise RuntimeError("No C compiler (gcc/cc) found on PATH")
    cmd = [compiler, "-O3", "-std=c99", "-shared", "-fPIC", str(_SRC_PATH), "-lm", "-o", str(_LIB_PATH)]
    subprocess.run(cmd, check=True)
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


_load_c_library()
