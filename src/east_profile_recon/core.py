import argparse
import ctypes
import math
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

from . import _inversion_c, _spectral_cuda
from .config import (
    DEFAULT_FILTERS,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_QVW_DATA_PATH,
    DEFAULT_VACUUM_DATA_PATH,
    ENDPOINT_CONSECUTIVE_BELOW,
    ENDPOINT_CUSUM_H,
    ENDPOINT_CUSUM_K,
    ENDPOINT_SNR_THRESHOLD,
    FFTPOINT,
    FREQ_OFFSET,
    FS,
    Q_F_BASE,
    T_SCAN as DEFAULT_T_SCAN,
    TIME_DELAY,
    V_F_BASE,
    WINDOW_SIZE,
    W_F_BASE,
)
from .data.h5_loader import get_IT, load_QVWdata, load_vacuum_data
from .data.iq_loader import read_QVWdata

_EXAMPLE_SHOT = 151858
_EXAMPLE_TIME_POINT = 5.0
_DEFAULT_PLOT = False

_PLOTTING_EXPORTS = {
    "plot_iq_data",
    "plot_spectrogram",
    "plot_strategy_comparison",
    "plot_all_bands",
    "plot_density_profile",
}

_C_LIGHT = 3.0e8
_E_CHARGE = 1.602e-19
_EPS0 = 8.854e-12
_ME_MASS = 9.1096e-31
_INV_E = math.exp(-1.0)
_GAUSSIAN_95_RATIO = math.exp(-0.5 * 1.96 ** 2)

_VACUUM_CACHE = {}
_WELCH_CACHE = {}
_FREQ_GRID_CACHE = {}
_FILTER_CACHE = {}
_NBR_OFFSETS_CACHE = {}
_CUDA_GRAPH_CACHE = {}
_RUNNER_CACHE = {}


def clear_cuda_graph_cache(device=None):
    if device is None:
        keys = list(_CUDA_GRAPH_CACHE)
    else:
        resolved_device = torch.device(device)
        if resolved_device.type == "cuda" and resolved_device.index is None:
            resolved_device = torch.device("cuda", torch.cuda.current_device())
        device_name = str(resolved_device)
        keys = [key for key in _CUDA_GRAPH_CACHE if key[0] == device_name]
    for key in keys:
        del _CUDA_GRAPH_CACHE[key]
    return len(keys)


def __getattr__(name):
    if name in _PLOTTING_EXPORTS:
        from . import plotting

        value = getattr(plotting, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _load_vacuum_cached(vacuum_path):
    path = Path(vacuum_path).expanduser()
    if not path.is_file():
        return load_vacuum_data(vacuum_path)
    resolved = path.resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    cached = _VACUUM_CACHE.get(key)
    if cached is None:
        cached = load_vacuum_data(resolved)
        _VACUUM_CACHE[key] = cached
    return cached


def _get_welch_cache(device, nperseg, dtype, fs, is_complex):
    key = (str(device), int(nperseg), dtype, float(fs), bool(is_complex))
    cached = _WELCH_CACHE.get(key)
    if cached is None:
        window = torch.hamming_window(
            nperseg, periodic=True, device=device, dtype=dtype
        )
        u_fs = float((window ** 2).sum().item()) * float(fs)
        if is_complex:
            df = float(fs) / nperseg
            freqs = torch.linspace(
                -(nperseg // 2 - 1) * df,
                (nperseg // 2) * df,
                nperseg,
                device=device,
                dtype=torch.float64,
            )
        else:
            freqs = torch.fft.rfftfreq(
                nperseg, d=1.0 / float(fs), device=device, dtype=torch.float64
            )
        cached = (window, u_fs, freqs)
        _WELCH_CACHE[key] = cached
    return cached


def _get_freq_grid_cache(device, scan_len, Q_f, V_f, W_f):
    key = (
        str(device),
        int(scan_len),
        float(Q_f[0]),
        float(Q_f[1]),
        float(V_f[0]),
        float(V_f[1]),
        float(W_f[0]),
        float(W_f[1]),
    )
    cached = _FREQ_GRID_CACHE.get(key)
    if cached is None:
        fq_Q = (
            torch.linspace(
                float(Q_f[0]), float(Q_f[1]), scan_len, dtype=torch.float64, device=device
            )
            * 4.0
        )
        fq_V = (
            torch.linspace(
                float(V_f[0]), float(V_f[1]), scan_len, dtype=torch.float64, device=device
            )
            * 4.0
        )
        fq_W = (
            torch.linspace(
                float(W_f[0]), float(W_f[1]), scan_len, dtype=torch.float64, device=device
            )
            * 6.0
        )
        fq_batch = torch.stack([fq_Q, fq_V, fq_W], dim=0)
        cached = (fq_Q, fq_V, fq_W, fq_batch)
        _FREQ_GRID_CACHE[key] = cached
    return cached


def _get_filter_cache(device, filters_spec):
    filters_tuple = tuple((float(lo), float(hi)) for lo, hi in filters_spec)
    key = (str(device), filters_tuple)
    cached = _FILTER_CACHE.get(key)
    if cached is None:
        cached = torch.tensor(filters_tuple, dtype=torch.float64, device=device)
        _FILTER_CACHE[key] = cached
    return cached


def _get_nbr_offsets(device):
    key = str(device)
    cached = _NBR_OFFSETS_CACHE.get(key)
    if cached is None:
        cached = torch.tensor([-1, 0, 1], dtype=torch.long, device=device)
        _NBR_OFFSETS_CACHE[key] = cached
    return cached


def _mask_to_slice(mask):
    """Return a slice when a 1D boolean mask is a single contiguous True run."""
    mask_arr = np.asarray(mask)
    if mask_arr.dtype == bool and mask_arr.ndim == 1:
        idx = np.flatnonzero(mask_arr)
        if idx.size > 0 and (idx[-1] - idx[0] + 1) == idx.size:
            return slice(int(idx[0]), int(idx[-1]) + 1)
    return mask_arr


def _fast_median_axis1(arr):
    """Compute row-wise median matching ``np.median(arr, axis=1)`` NaN semantics."""
    sorted_arr = np.sort(arr, axis=1)
    n = sorted_arr.shape[1]
    if n % 2 == 1:
        med = sorted_arr[:, n // 2]
    else:
        med = 0.5 * (sorted_arr[:, n // 2 - 1] + sorted_arr[:, n // 2])
    if np.isnan(sorted_arr[:, -1]).any():
        med = np.where(np.isnan(sorted_arr[:, -1]), np.nan, med)
    return med


def _build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Reconstruct one EAST electron-density profile from raw or "
            "preprocessed Q/V/W reflectometry I/Q data."
        )
    )
    parser.add_argument("--shot", type=int, default=_EXAMPLE_SHOT, help="EAST shot number")
    parser.add_argument(
        "--it",
        dest="IT",
        type=int,
        default=10735,
        help="Current-related inversion parameter",
    )
    parser.add_argument(
        "--time",
        dest="time_point",
        type=float,
        default=_EXAMPLE_TIME_POINT,
        help="Reconstruction time in seconds",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Use raw I/Q data from <root>/<shot>/Q_V_W.bin",
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--iq-file",
        type=Path,
        default=None,
        help="Direct path to Q_V_W.bin; overrides --data-root",
    )
    input_group.add_argument(
        "--qvw-file",
        type=Path,
        default=None,
        help="Preprocessed Q/V/W HDF5 file (uses the bundled example if no input is specified)",
    )
    parser.add_argument(
        "--vacuum-file",
        type=Path,
        default=Path(DEFAULT_VACUUM_DATA_PATH),
        help="Vacuum-reference HDF5 file",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(DEFAULT_OUTPUT_ROOT),
        help="Root directory for reconstructed MAT files",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Computation device (default: auto)",
    )
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULT_PLOT,
        help="Save four diagnostic plots as PNG files (off by default)",
    )
    return parser


def _resolve_device(device):
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but torch.cuda.is_available() is false. "
            "Use --device cpu or install a CUDA-enabled PyTorch build."
        )
    return device


def _resolve_iq_file(shot, data_root, iq_file):
    if iq_file is None:
        path = Path(data_root).expanduser() / str(shot) / "Q_V_W.bin"
    else:
        path = Path(iq_file).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Raw Q/V/W I/Q file not found: {path}")
    return path


def main(argv=None):
    args = _build_parser().parse_args(argv)
    return run_single_timepoint(
        shot=args.shot,
        IT=args.IT,
        time_point=args.time_point,
        data_root=args.data_root,
        iq_file=args.iq_file,
        qvw_path=args.qvw_file,
        vacuum_path=args.vacuum_file,
        output_root=args.output_root,
        device=args.device,
        plot=args.plot,
    )


def run_single_timepoint(
    shot=_EXAMPLE_SHOT,
    IT=10735,
    time_point=_EXAMPLE_TIME_POINT,
    data_root=None,
    iq_file=None,
    qvw_path=None,
    vacuum_path=DEFAULT_VACUUM_DATA_PATH,
    output_root=DEFAULT_OUTPUT_ROOT,
    device=None,
    *,
    plot=_DEFAULT_PLOT,
):
    device = _resolve_device(device)
    shot_str = str(shot)
    savepath = Path(output_root).expanduser() / shot_str
    start_time = time.perf_counter()
    shot_result = main_worker(
        shot,
        IT,
        time_point,
        data_root=data_root,
        iq_file=iq_file,
        qvw_path=qvw_path,
        vacuum_path=vacuum_path,
        device=device,
        plot_dir=savepath if plot else None,
    )
    result = shot_result[shot_str]['result']
    elapsed = time.perf_counter() - start_time
    print(f"Total processing time: {elapsed:.6f}s")
    R = result['final']['R']
    Ne = result['final']['ne']
    mat_data = {
        'shot': np.array(shot, dtype=np.int64),
        'IT': np.array(IT, dtype=np.int64),
        'time': np.array([time_point], dtype=np.float64),
        'R': R,
        'Ne': Ne,
    }
    savepath.mkdir(parents=True, exist_ok=True)
    mat_filename = savepath / f"{shot}_{time_point:.3f}s.mat"
    sio.savemat(mat_filename, mat_data)
    print(f"Saved shot {shot} at {time_point:.3f}s to {mat_filename}")
    return str(mat_filename)


def _save_reconstruction_plot(figure, plot_dir, shot, time_point, name):
    from matplotlib import pyplot as plt

    path = Path(plot_dir).expanduser() / f"{shot}_{time_point:.3f}s_{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(figure)


def main_worker(
    shot,
    IT,
    time_point,
    data_root=None,
    iq_file=None,
    qvw_path=None,
    vacuum_path=DEFAULT_VACUUM_DATA_PATH,
    device=None,
    *,
    plot_dir=None,
):
    device = _resolve_device(device)
    shot_results = {}
    shot_str = str(shot)
    print(f"=====================Processing shot {shot_str} time {time_point}s=====================")
    if iq_file is not None and qvw_path is not None:
        raise ValueError("Pass either iq_file or qvw_path, not both")
    if qvw_path is None and iq_file is None and data_root is None:
        if (shot, time_point) != (_EXAMPLE_SHOT, _EXAMPLE_TIME_POINT):
            raise ValueError(
                f"The default HDF5 input is for shot {_EXAMPLE_SHOT} at "
                f"{_EXAMPLE_TIME_POINT:g} s; specify an input file or raw data root "
                "for a different shot or time."
            )
        qvw_path = DEFAULT_QVW_DATA_PATH

    vac_data = _load_vacuum_cached(vacuum_path)
    if qvw_path is not None:
        t_point_np, Q_point_np, V_point_np, W_point_np = load_QVWdata(qvw_path)
    else:
        filename_IQ = _resolve_iq_file(shot, data_root, iq_file)
        time_delay = TIME_DELAY
        t_point_np, Q_point_np, V_point_np, W_point_np = read_QVWdata(
            time_point - time_delay,
            str(filename_IQ),
        )
    timepoint_result = reconstruct_single_profile(
        Q_point_np,
        V_point_np,
        W_point_np,
        vac_data,
        IT,
        time_point,
        shot_str=shot_str,
        device=device,
        plot_dir=plot_dir,
    )
    if plot_dir is not None:
        from .plotting import plot_density_profile, plot_iq_data

        iq_figure, _ = plot_iq_data(t_point_np, Q_point_np, V_point_np, W_point_np, show=False)
        _save_reconstruction_plot(iq_figure, plot_dir, shot_str, time_point, "iq")
        profile = timepoint_result["final"]
        density_figure, _ = plot_density_profile(
            profile["R"], profile["ne"], shot_str, time_point, show=False
        )
        _save_reconstruction_plot(density_figure, plot_dir, shot_str, time_point, "density_profile")

    result = {
        'shot': shot_str,
        'time_point': time_point,
        'result': timepoint_result,
        'data_pla': {'Q': Q_point_np, 'V': V_point_np, 'W': W_point_np}
    }
    shot_results[shot_str] = result
    return shot_results


def _get_or_capture_cuda_graph(
    device,
    data_shape,
    data_dtype,
    window_size,
    fftpoint,
    fs,
    filters,
    f_band,
):
    key = (
        str(device),
        tuple(int(d) for d in data_shape),
        data_dtype,
        int(window_size),
        int(fftpoint),
        float(fs),
        tuple(int(d) for d in filters.shape),
        tuple(int(d) for d in f_band.shape),
    )
    if key in _CUDA_GRAPH_CACHE:
        return _CUDA_GRAPH_CACHE[key]

    try:
        static_data = torch.empty(data_shape, dtype=data_dtype, device=device)
        static_filters = filters.clone()
        static_f_band = f_band.clone()
        step_size = window_size // 2

        def _spectral_graph_body(d_in, flt_in, fb_in):
            freq_m, f_out, P_out, _ = sliding_window_batch(
                d_in, window_size, step_size, fftpoint, fs, fb_in
            )
            fb_b, fbe_b, pmax_b, bgn_b, pk3_b = find_fb_batch(
                f_out, P_out, flt_in, return_stats=True
            )
            packed = torch.stack([freq_m, fb_b, fbe_b, pmax_b, bgn_b, pk3_b], dim=0)
            return packed, P_out, f_out

        # Warm up cuFFT plans and caching allocator on a side stream before capture
        side_stream = torch.cuda.Stream(device=device)
        cur_stream = torch.cuda.current_stream(device=device)
        side_stream.wait_stream(cur_stream)
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                _spectral_graph_body(static_data, static_filters, static_f_band)
        cur_stream.wait_stream(side_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_packed, static_P, static_f = _spectral_graph_body(
                static_data, static_filters, static_f_band
            )

        pinned_in = torch.empty(data_shape, dtype=data_dtype, pin_memory=True)
        pinned_out = torch.empty(
            static_packed.shape, dtype=torch.float64, pin_memory=True
        )
        entry = {
            "graph": graph,
            "static_data": static_data,
            "static_filters": static_filters,
            "static_f_band": static_f_band,
            "captured_filters": filters,
            "captured_f_band": f_band,
            "static_packed": static_packed,
            "static_P": static_P,
            "static_f": static_f,
            "pinned_in": pinned_in,
            "pinned_in_np": pinned_in.numpy(),
            "pinned_out": pinned_out,
            "pinned_out_np": pinned_out.numpy(),
        }
    except RuntimeError:
        entry = None
    _CUDA_GRAPH_CACHE[key] = entry
    return entry


def _ensure_c64_contiguous(arr):
    if isinstance(arr, np.ndarray) and arr.dtype == np.complex64 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=np.complex64)


class SingleProfileRunner:
    """Reusable low-overhead runner for single-profile (B=1) reconstruction."""

    def __init__(
        self,
        vacuum_data,
        T_scan=DEFAULT_T_SCAN,
        Q_f=None,
        V_f=None,
        W_f=None,
        device=None,
    ):
        self.device = _resolve_device(device)
        self.vacuum_data = tuple(vacuum_data)
        self.T_scan = float(T_scan)
        self.Q_f = (
            np.array(Q_F_BASE, dtype=np.float64) + FREQ_OFFSET
            if Q_f is None
            else np.asarray(Q_f, dtype=np.float64)
        )
        self.V_f = (
            np.array(V_F_BASE, dtype=np.float64) + FREQ_OFFSET
            if V_f is None
            else np.asarray(V_f, dtype=np.float64)
        )
        self.W_f = (
            np.array(W_F_BASE, dtype=np.float64) + FREQ_OFFSET
            if W_f is None
            else np.asarray(W_f, dtype=np.float64)
        )
        self.vac_6xN = np.ascontiguousarray(
            np.stack(self.vacuum_data, axis=0), dtype=np.float64
        )
        self.n_vac = int(self.vac_6xN.shape[1])
        self.band_f_start_3 = np.array(
            [self.Q_f[0] * 4.0, self.V_f[0] * 4.0, self.W_f[0] * 6.0], dtype=np.float64
        )
        self.band_f_end_3 = np.array(
            [self.Q_f[1] * 4.0, self.V_f[1] * 4.0, self.W_f[1] * 6.0], dtype=np.float64
        )
        self.filters_6 = np.ascontiguousarray(DEFAULT_FILTERS, dtype=np.float64).ravel()

        self._R_108 = np.empty(108, dtype=np.float64)
        self._N_108 = np.empty(108, dtype=np.float64)
        self._R_final_buf = np.empty(108, dtype=np.float64)
        self._N_final_buf = np.empty(108, dtype=np.float64)
        self._bounds = np.empty(6, dtype=np.int64)
        self._n_final_c = ctypes.c_int(0)
        self._n_tau_c = ctypes.c_int(0)
        self._n_win_cap = 0
        self._tau_buf = None
        self._freq_buf = None
        self._ensure_tau_cap(max(128, self.n_vac))

        self._f_start_p = self.band_f_start_3.ctypes.data_as(_inversion_c._C_DOUBLE_P)
        self._f_end_p = self.band_f_end_3.ctypes.data_as(_inversion_c._C_DOUBLE_P)
        self._flt_p = self.filters_6.ctypes.data_as(_inversion_c._C_DOUBLE_P)
        self._vac_p = self.vac_6xN.ctypes.data_as(_inversion_c._C_DOUBLE_P)
        self._R108_p = self._R_108.ctypes.data_as(_inversion_c._C_DOUBLE_P)
        self._N108_p = self._N_108.ctypes.data_as(_inversion_c._C_DOUBLE_P)
        self._Rf_p = self._R_final_buf.ctypes.data_as(_inversion_c._C_DOUBLE_P)
        self._Nf_p = self._N_final_buf.ctypes.data_as(_inversion_c._C_DOUBLE_P)
        self._bnds_p = self._bounds.ctypes.data_as(_inversion_c._C_INT64_P)
        self._nf_ref = ctypes.byref(self._n_final_c)
        self._nt_ref = ctypes.byref(self._n_tau_c)

    def _ensure_tau_cap(self, n_win):
        if n_win > self._n_win_cap:
            self._n_win_cap = n_win
            self._tau_buf = np.empty(3 * n_win + 1, dtype=np.float64)
            self._freq_buf = np.empty(3 * n_win + 1, dtype=np.float64)
            self._tau_p = self._tau_buf.ctypes.data_as(_inversion_c._C_DOUBLE_P)
            self._freq_p = self._freq_buf.ctypes.data_as(_inversion_c._C_DOUBLE_P)

    def _pack_result(self, IT, time_point):
        nf = int(self._n_final_c.value)
        nt = int(self._n_tau_c.value)
        return {
            "final": {
                "R": self._R_final_buf[:nf].copy(),
                "ne": self._N_final_buf[:nf].copy(),
                "tau": self._tau_buf[:nt].copy(),
                "freq": self._freq_buf[:nt].copy(),
                "IT": IT,
            },
            "processed_data": {
                "R": self._R_108.copy(),
                "ne": self._N_108.copy(),
                "indx": self._bounds.copy(),
            },
            "time_point": time_point,
        }

    def run(self, Q_point_np, V_point_np, W_point_np, IT, time_point, shot_str="", *, plot_dir=None):
        q_arr = np.asarray(Q_point_np)
        v_arr = np.asarray(V_point_np)
        w_arr = np.asarray(W_point_np)
        period, scan_len = int(q_arr.shape[0]), int(q_arr.shape[1])
        step_size = WINDOW_SIZE // 2
        n_win = (scan_len - WINDOW_SIZE) // step_size + 1
        native_shape_ok = (
            FFTPOINT == 256
            and q_arr.ndim == 2
            and v_arr.shape == q_arr.shape
            and w_arr.shape == q_arr.shape
            and period * WINDOW_SIZE >= 256
            and n_win == self.n_vac
            and q_arr.dtype == np.complex64
            and v_arr.dtype == np.complex64
            and w_arr.dtype == np.complex64
        )
        is_cuda = str(self.device).startswith("cuda")
        # Plots need the full spectra and screening indices, not just the final profile.
        use_fast_path = plot_dir is None

        # Fast Track 2: single fused CUDA kernel + C CPU stage (1 native call)
        if (
            use_fast_path and is_cuda and native_shape_ok
            and _spectral_cuda.HAS_CUDA_KERNEL and _spectral_cuda._fn_recon_cuda is not None
        ):
            q_c = _ensure_c64_contiguous(q_arr)
            v_c = _ensure_c64_contiguous(v_arr)
            w_c = _ensure_c64_contiguous(w_arr)
            self._ensure_tau_cap(n_win)
            rc = _spectral_cuda._fn_recon_cuda(
                q_c.ctypes.data_as(_spectral_cuda._C_FLOAT_P),
                v_c.ctypes.data_as(_spectral_cuda._C_FLOAT_P),
                w_c.ctypes.data_as(_spectral_cuda._C_FLOAT_P),
                period,
                scan_len,
                WINDOW_SIZE,
                float(FS),
                self._f_start_p,
                self._f_end_p,
                self._flt_p,
                self._vac_p,
                float(IT),
                self.T_scan,
                float(self.Q_f[0]),
                float(self.Q_f[1]),
                float(self.V_f[0]),
                float(self.V_f[1]),
                float(self.W_f[0]),
                float(self.W_f[1]),
                float(ENDPOINT_CUSUM_K),
                float(ENDPOINT_CUSUM_H),
                float(ENDPOINT_SNR_THRESHOLD),
                int(ENDPOINT_CONSECUTIVE_BELOW),
                self._R108_p,
                self._N108_p,
                self._Rf_p,
                self._Nf_p,
                self._nf_ref,
                self._bnds_p,
                self._tau_p,
                self._freq_p,
                self._nt_ref,
            )
            if rc == -2:
                raise ValueError("No valid W-band starting point was found")
            if rc != 0:
                raise RuntimeError(f"reconstruct_single_cuda_c failed with code {rc}")
            return self._pack_result(IT, time_point)

        # Fast Track 3: fused OpenMP C CPU-only spectral + CPU stage (1 native call)
        if (
            use_fast_path and not is_cuda and native_shape_ok
            and _inversion_c.HAS_C_CPU_FULL and _inversion_c._fn_recon_cpu is not None
        ):
            q_c = _ensure_c64_contiguous(q_arr)
            v_c = _ensure_c64_contiguous(v_arr)
            w_c = _ensure_c64_contiguous(w_arr)
            self._ensure_tau_cap(n_win)
            rc = _inversion_c._fn_recon_cpu(
                q_c.ctypes.data_as(_inversion_c._C_FLOAT_P),
                v_c.ctypes.data_as(_inversion_c._C_FLOAT_P),
                w_c.ctypes.data_as(_inversion_c._C_FLOAT_P),
                period,
                scan_len,
                WINDOW_SIZE,
                float(FS),
                self._f_start_p,
                self._f_end_p,
                self._flt_p,
                self._vac_p,
                float(IT),
                self.T_scan,
                float(self.Q_f[0]),
                float(self.Q_f[1]),
                float(self.V_f[0]),
                float(self.V_f[1]),
                float(self.W_f[0]),
                float(self.W_f[1]),
                float(ENDPOINT_CUSUM_K),
                float(ENDPOINT_CUSUM_H),
                float(ENDPOINT_SNR_THRESHOLD),
                int(ENDPOINT_CONSECUTIVE_BELOW),
                self._R108_p,
                self._N108_p,
                self._Rf_p,
                self._Nf_p,
                self._nf_ref,
                self._bnds_p,
                self._tau_p,
                self._freq_p,
                self._nt_ref,
            )
            if rc == -2:
                raise ValueError("No valid W-band starting point was found")
            if rc != 0:
                raise RuntimeError(f"reconstruct_single_cpu_c failed with code {rc}")
            return self._pack_result(IT, time_point)

        # Fallback: PyTorch CUDA Graph (if CUDA) or eager PyTorch + packed/Python CPU stage
        fq_Q, fq_V, fq_W, fq_batch = _get_freq_grid_cache(
            self.device, scan_len, self.Q_f, self.V_f, self.W_f
        )
        if use_fast_path and is_cuda:
            filters = _get_filter_cache(self.device, DEFAULT_FILTERS)
            dtype_t = torch.from_numpy(q_arr).dtype
            data_shape = (3, period, scan_len)
            entry = _get_or_capture_cuda_graph(
                self.device,
                data_shape,
                dtype_t,
                WINDOW_SIZE,
                FFTPOINT,
                FS,
                filters,
                fq_batch,
            )
            if entry is not None:
                pinned_in_np = entry["pinned_in_np"]
                pinned_in_np[0] = q_arr
                pinned_in_np[1] = v_arr
                pinned_in_np[2] = w_arr
                entry["static_data"].copy_(entry["pinned_in"], non_blocking=True)
                if filters is not entry["captured_filters"]:
                    entry["static_filters"].copy_(filters)
                    entry["captured_filters"] = filters
                if fq_batch is not entry["captured_f_band"]:
                    entry["static_f_band"].copy_(fq_batch)
                    entry["captured_f_band"] = fq_batch
                entry["graph"].replay()
                entry["pinned_out"].copy_(entry["static_packed"], non_blocking=True)
                torch.cuda.synchronize(self.device)
                p_out = entry["pinned_out_np"]
                if _inversion_c.HAS_C_CPU_STAGE and _inversion_c._fn_cpu_stage_packed is not None:
                    self._ensure_tau_cap(n_win)
                    rc = _inversion_c._fn_cpu_stage_packed(
                        n_win,
                        p_out.ctypes.data_as(_inversion_c._C_DOUBLE_P),
                        self._vac_p,
                        float(IT),
                        self.T_scan,
                        float(self.Q_f[0]),
                        float(self.Q_f[1]),
                        float(self.V_f[0]),
                        float(self.V_f[1]),
                        float(self.W_f[0]),
                        float(self.W_f[1]),
                        float(ENDPOINT_CUSUM_K),
                        float(ENDPOINT_CUSUM_H),
                        float(ENDPOINT_SNR_THRESHOLD),
                        int(ENDPOINT_CONSECUTIVE_BELOW),
                        self._R108_p,
                        self._N108_p,
                        self._Rf_p,
                        self._Nf_p,
                        self._nf_ref,
                        self._bnds_p,
                        self._tau_p,
                        self._freq_p,
                        self._nt_ref,
                    )
                    if rc == -2:
                        raise ValueError("No valid W-band starting point was found")
                    if rc != 0:
                        raise RuntimeError(f"process_cpu_stage_packed_c failed with code {rc}")
                    return self._pack_result(IT, time_point)
                pla_results = {
                    "freq_m": p_out[0],
                    "fb": p_out[1],
                    "fb_err": p_out[2],
                    "P": entry["static_P"],
                    "P_max": p_out[3],
                    "bg_noise": p_out[4],
                    "peak_3bin": p_out[5],
                    "f": entry["static_f"],
                }
                return process_cpu_stage(
                    pla_results,
                    self.vacuum_data,
                    IT,
                    time_point,
                    self.T_scan,
                    self.Q_f,
                    self.V_f,
                    self.W_f,
                    shot_str,
                )

        Q_point = torch.as_tensor(q_arr, device=self.device)
        V_point = torch.as_tensor(v_arr, device=self.device)
        W_point = torch.as_tensor(w_arr, device=self.device)
        pla_results = process_three_bands(
            Q_point, V_point, W_point, fq_Q, fq_V, fq_W, self.device, fq_batch=fq_batch
        )
        return process_cpu_stage(
            pla_results,
            self.vacuum_data,
            IT,
            time_point,
            self.T_scan,
            self.Q_f,
            self.V_f,
            self.W_f,
            shot_str,
            plot_dir=plot_dir,
        )


def _get_cached_runner(vacuum_data, T_scan, Q_f, V_f, W_f, device):
    device = _resolve_device(device)
    q0, q1 = (Q_F_BASE[0] + FREQ_OFFSET, Q_F_BASE[1] + FREQ_OFFSET) if Q_f is None else (float(Q_f[0]), float(Q_f[1]))
    v0, v1 = (V_F_BASE[0] + FREQ_OFFSET, V_F_BASE[1] + FREQ_OFFSET) if V_f is None else (float(V_f[0]), float(V_f[1]))
    w0, w1 = (W_F_BASE[0] + FREQ_OFFSET, W_F_BASE[1] + FREQ_OFFSET) if W_f is None else (float(W_f[0]), float(W_f[1]))
    key = (str(device), float(T_scan), q0, q1, v0, v1, w0, w1)
    runner = _RUNNER_CACHE.get(key)
    if runner is not None and len(runner.vacuum_data) == len(vacuum_data) and all(
        a is b for a, b in zip(runner.vacuum_data, vacuum_data)
    ):
        return runner
    runner = SingleProfileRunner(
        vacuum_data, T_scan=T_scan, Q_f=(q0, q1), V_f=(v0, v1), W_f=(w0, w1), device=device
    )
    _RUNNER_CACHE[key] = runner
    return runner


def reconstruct_single_profile(
    Q_point_np,
    V_point_np,
    W_point_np,
    vacuum_data,
    IT,
    time_point,
    T_scan=DEFAULT_T_SCAN,
    Q_f=None,
    V_f=None,
    W_f=None,
    shot_str="",
    device=None,
    *,
    plot_dir=None,
):
    """Reconstruct one aligned Q/V/W profile."""
    runner = _get_cached_runner(vacuum_data, T_scan, Q_f, V_f, W_f, device)
    return runner.run(
        Q_point_np, V_point_np, W_point_np, IT, time_point, shot_str=shot_str, plot_dir=plot_dir
    )


def process_three_bands(
    Q_point, V_point, W_point, fq_Q, fq_V, fq_W, device, fq_batch=None
):
    """Process the Q, V, and W bands as one batch."""
    data_batch = torch.stack([Q_point, V_point, W_point], dim=0)
    if fq_batch is None:
        fq_batch = torch.stack([fq_Q, fq_V, fq_W], dim=0)
    filters = _get_filter_cache(device, DEFAULT_FILTERS)
    batch_results = refl_fb_analysis_batch(
        data_batch,
        WINDOW_SIZE,
        FFTPOINT,
        FS,
        filters,
        fq_batch,
    )
    return batch_results


def process_timepoints_batch(
    Q_batch,
    V_batch,
    W_batch,
    vacuum_data,
    IT,
    time_points,
    T_scan=DEFAULT_T_SCAN,
    Q_f=None,
    V_f=None,
    W_f=None,
    shot_str="",
    device=None,
):
    """Reconstruct a batch of ``B`` aligned Q/V/W time points in one spectral pass."""
    B = len(time_points)
    if B == 0:
        return []
    device = _resolve_device(device)
    Q_f_arr = np.array(Q_F_BASE, dtype=np.float64) + FREQ_OFFSET if Q_f is None else np.asarray(Q_f, dtype=np.float64)
    V_f_arr = np.array(V_F_BASE, dtype=np.float64) + FREQ_OFFSET if V_f is None else np.asarray(V_f, dtype=np.float64)
    W_f_arr = np.array(W_F_BASE, dtype=np.float64) + FREQ_OFFSET if W_f is None else np.asarray(W_f, dtype=np.float64)

    Q_t = torch.as_tensor(Q_batch, device=device)
    V_t = torch.as_tensor(V_batch, device=device)
    W_t = torch.as_tensor(W_batch, device=device)
    _, period, scan_len = Q_t.shape

    data_all = torch.stack([Q_t, V_t, W_t], dim=1).reshape(B * 3, period, scan_len)
    _, _, _, fq_3 = _get_freq_grid_cache(device, scan_len, Q_f_arr, V_f_arr, W_f_arr)
    fq_all = fq_3.unsqueeze(0).expand(B, 3, scan_len).reshape(B * 3, scan_len)
    filters_3 = _get_filter_cache(device, DEFAULT_FILTERS)
    filters_all = filters_3.unsqueeze(0).expand(B, 3, 2).reshape(B * 3, 2)

    batch_out = refl_fb_analysis_batch(
        data_all,
        WINDOW_SIZE,
        FFTPOINT,
        FS,
        filters_all,
        fq_all,
    )
    n_segments = batch_out["fb"].shape[1]
    packed = (
        torch.stack(
            [
                batch_out["freq_m"],
                batch_out["fb"],
                batch_out["fb_err"],
                batch_out["P_max"],
                batch_out["bg_noise"],
                batch_out["peak_3bin"],
            ],
            dim=0,
        )
        .reshape(6, B, 3, n_segments)
        .cpu()
        .numpy()
    )
    freq_m_cpu, fb_cpu, fb_err_cpu, P_max_cpu, bg_noise_cpu, peak_3bin_cpu = packed

    it_is_scalar = np.ndim(IT) == 0
    results = []
    for b in range(B):
        it_b = IT if it_is_scalar else IT[b]
        pla_b = {
            "freq_m": freq_m_cpu[b],
            "fb": fb_cpu[b],
            "fb_err": fb_err_cpu[b],
            "P_max": P_max_cpu[b],
            "bg_noise": bg_noise_cpu[b],
            "peak_3bin": peak_3bin_cpu[b],
        }
        results.append(
            process_cpu_stage(
                pla_b,
                vacuum_data,
                it_b,
                float(time_points[b]),
                T_scan,
                Q_f_arr,
                V_f_arr,
                W_f_arr,
                shot_str,
            )
        )
    return results


def refl_fb_analysis_batch(data, window_size, fftpoint, fs, filters, f_band):
    """Analyze beat frequencies for a multi-band batch.

    ``data`` has shape ``[batch, period, scan_length]``.
    """
    if data.is_cuda and not torch.cuda.is_current_stream_capturing():
        entry = _get_or_capture_cuda_graph(
            data.device,
            data.shape,
            data.dtype,
            window_size,
            fftpoint,
            fs,
            filters,
            f_band,
        )
        if entry is not None:
            entry["static_data"].copy_(data)
            if filters is not entry["captured_filters"]:
                entry["static_filters"].copy_(filters)
                entry["captured_filters"] = filters
            if f_band is not entry["captured_f_band"]:
                entry["static_f_band"].copy_(f_band)
                entry["captured_f_band"] = f_band
            entry["graph"].replay()
            packed = entry["static_packed"].clone()
            P_out = entry["static_P"].clone()
            return {
                "freq_m": packed[0],
                "fb": packed[1],
                "fb_err": packed[2],
                "P": P_out,
                "P_max": packed[3],
                "bg_noise": packed[4],
                "peak_3bin": packed[5],
                "f": entry["static_f"],
                "filters": filters,
                "f_band": f_band,
                "data": data,
            }

    step_size = window_size // 2
    freq_m, f, P, n_segments = sliding_window_batch(
        data, window_size, step_size, fftpoint, fs, f_band
    )
    fb, fb_err, P_max, bg_noise, peak_3bin = find_fb_batch(
        f, P, filters, return_stats=True
    )
    result = {
        "freq_m": freq_m,          # [batch, n_segments]
        "fb": fb,                  # [batch, n_segments]
        "fb_err": fb_err,          # [batch, n_segments]
        "P": P,                    # [batch, n_segments, fftpoint]
        "P_max": P_max,            # [batch, n_segments]
        "bg_noise": bg_noise,      # [batch, n_segments]
        "peak_3bin": peak_3bin,    # [batch, n_segments]
        "f": f,                    # [fftpoint]
        "filters": filters,        # [batch, 2]
        "f_band": f_band,          # [batch, scan_length]
        "data": data,              # [batch, period, scan_length]
    }
    return result


def sliding_window_batch(data, window_size, step_size, fftpoint, fs, f_band):
    """Apply batched sliding-window spectral processing.

    ``data`` has shape ``[batch, period, scan_length]`` and ``f_band`` has
    shape ``[batch, scan_length]``.
    """
    batch_size, period, scan_length = data.shape
    n_segments = int((scan_length - window_size) / step_size) + 1
    f_band_windows = f_band.unfold(dimension=1, size=window_size, step=step_size)
    all_freq_m = f_band_windows.mean(dim=2).to(torch.float64)
    windows = data.unfold(dimension=2, size=window_size, step=step_size)
    windows = windows.permute(0, 2, 1, 3)
    flattened_len = period * window_size
    all_windows_flat = windows.reshape(batch_size * n_segments, flattened_len)
    window_means = all_windows_flat.mean(dim=1, keepdim=True)
    all_windows_centered = (all_windows_flat - window_means).to(torch.complex128)
    f, P = torch_welch(all_windows_centered, fs=fs, nperseg=fftpoint)
    f_final = f / 1e6
    P_shifted = torch.fft.fftshift(P, dim=1)
    P_reshaped = P_shifted.reshape(batch_size, n_segments, fftpoint)
    return all_freq_m, f_final, P_reshaped, n_segments


def _compute_spectral_stats_batch(P_band, P1_max, mask_sub):
    """Compute per-window background noise mean and 3-bin peak average on device."""
    bg_mask = mask_sub & (P_band < (P1_max * _GAUSSIAN_95_RATIO).unsqueeze(2))
    bg_count = bg_mask.sum(dim=2)
    bg_sum = torch.where(bg_mask, P_band, 0.0).sum(dim=2)
    bg_noise = torch.where(
        bg_count > 0, bg_sum / bg_count.clamp(min=1), float("nan")
    )

    n_segments = P_band.shape[1]
    width = P_band.shape[2]
    P_for_argmax = torch.where(mask_sub, P_band, float("-inf"))
    peak_idx = P_for_argmax.argmax(dim=2)
    offsets = _get_nbr_offsets(P_band.device)
    nbr_idx = peak_idx.unsqueeze(2) + offsets
    in_bounds = (nbr_idx >= 0) & (nbr_idx < width)
    nbr_clamped = nbr_idx.clamp(0, width - 1)
    mask_exp = mask_sub.expand(-1, n_segments, -1)
    nbr_valid = in_bounds & mask_exp.gather(2, nbr_clamped)
    nbr_power = P_band.gather(2, nbr_clamped)
    peak_3bin = torch.where(nbr_valid, nbr_power, 0.0).sum(dim=2) / nbr_valid.sum(
        dim=2
    ).clamp(min=1)
    return bg_noise, peak_3bin


def find_fb_batch(f, P, filters, return_stats=False):
    """Estimate beat frequency and uncertainty for all bands.

    ``f`` has shape ``[fftpoint]``, ``P`` has shape
    ``[batch, n_segments, fftpoint]``, and ``filters`` has shape ``[batch, 2]``.
    """
    lower = filters[:, 0].unsqueeze(1)
    upper = filters[:, 1].unsqueeze(1)
    f_g = f.unsqueeze(0)
    mask_freq = (f_g > lower) & (f_g < upper)
    if P.is_cuda or f.is_cuda or filters.is_cuda:
        # Avoid blocking GPU->CPU synchronization (.nonzero().item()) on CUDA.
        mask_sub = mask_freq.unsqueeze(1)
        f_sub = f.view(1, 1, -1)
        P_band = P * mask_sub
    else:
        active = mask_freq.any(dim=0).nonzero(as_tuple=False)
        if active.numel() == 0:
            zeros = torch.zeros(
                (P.shape[0], P.shape[1]), dtype=P.dtype, device=P.device
            )
            if return_stats:
                nans = torch.full(
                    (P.shape[0], P.shape[1]),
                    float("nan"),
                    dtype=P.dtype,
                    device=P.device,
                )
                return zeros, zeros.clone(), zeros.clone(), nans, zeros.clone()
            return zeros, zeros.clone(), zeros.clone()
        c0 = int(active[0].item())
        c1 = int(active[-1].item()) + 1
        mask_sub = mask_freq[:, c0:c1].unsqueeze(1)
        f_sub = f[c0:c1].view(1, 1, -1)
        P_band = P[:, :, c0:c1] * mask_sub
    P1_max = P_band.max(dim=2).values
    threshold = (P1_max * _INV_E).unsqueeze(2)
    P_final = torch.where(P_band >= threshold, P_band, 0.0)
    sum_P_safe = P_final.sum(dim=2) + 1e-12
    fb = (f_sub * P_final).sum(dim=2) / sum_P_safe
    diff = f_sub - fb.unsqueeze(2)
    fb_err = torch.sqrt((diff.square() * P_final).sum(dim=2) / sum_P_safe)
    if return_stats:
        bg_noise, peak_3bin = _compute_spectral_stats_batch(P_band, P1_max, mask_sub)
        return fb, fb_err, P1_max, bg_noise, peak_3bin
    return fb, fb_err, P1_max


def torch_welch(signals, fs, nperseg, noverlap=None):
    """Estimate Welch power spectral density with PyTorch."""
    if noverlap is None:
        noverlap = nperseg // 2
    hop = nperseg - noverlap
    _, L = signals.shape
    is_complex = torch.is_complex(signals)
    if L < nperseg:
        pad = nperseg - L
        signals = torch.nn.functional.pad(signals, (0, pad))
    frames = signals.unfold(dimension=1, size=nperseg, step=hop)
    window, u_fs, freqs = _get_welch_cache(
        signals.device, nperseg, signals.real.dtype, fs, is_complex
    )
    frames_win = (frames - frames.mean(dim=-1, keepdim=True)) * window
    if is_complex:
        S = torch.fft.fft(frames_win, dim=-1)
    else:
        S = torch.fft.rfft(frames_win, dim=-1)
    scale = 1.0 / (frames.shape[1] * u_fs)
    P_avg = (S.real.square() + S.imag.square()).sum(dim=1) * scale
    if not is_complex:
        if nperseg % 2 == 0:
            P_avg[..., 1:-1] *= 2.0
        else:
            P_avg[..., 1:] *= 2.0
    return freqs, P_avg


def process_cpu_stage(
    pla_results, vacuum_data, IT, time_point, T_scan, Q_f, V_f, W_f, shot_str, *, plot_dir=None
):
    """Run the CPU-side inversion and profile post-processing stage."""
    rand_number = 20
    rand_number_check = 0
    R_zerone = 2.37
    Bt_n0 = (IT * 1.7) / (4086 * R_zerone)
    freq_zero = _E_CHARGE * Bt_n0 / (2 * np.pi * _ME_MASS) / 1e9
    dfdt_Q = (Q_f[1] - Q_f[0]) * 4 / T_scan
    dfdt_V = (V_f[1] - V_f[0]) * 4 / T_scan
    dfdt_W = (W_f[1] - W_f[0]) * 6 / T_scan
    (
        fb_vac_Q,
        fb_err_vac_Q,
        fb_vac_V,
        fb_err_vac_V,
        fb_vac_W,
        fb_err_vac_W,
    ) = vacuum_data
    has_precomputed = ("bg_noise" in pla_results) and ("peak_3bin" in pla_results)
    if has_precomputed and torch.is_tensor(pla_results["fb"]) and pla_results["fb"].is_cuda:
        packed = (
            torch.stack(
                [
                    pla_results["freq_m"],
                    pla_results["fb"],
                    pla_results["fb_err"],
                    pla_results["P_max"],
                    pla_results["bg_noise"],
                    pla_results["peak_3bin"],
                ],
                dim=0,
            )
            .cpu()
            .numpy()
        )
        freq_m, fb, fb_err, P_max, bg_noise, peak_3bin = packed
    else:
        fb = _asnumpy(pla_results["fb"])
        fb_err = _asnumpy(pla_results["fb_err"])
        freq_m = _asnumpy(pla_results["freq_m"])
        P_max = _asnumpy(pla_results["P_max"])
        if has_precomputed:
            bg_noise = _asnumpy(pla_results["bg_noise"])
            peak_3bin = _asnumpy(pla_results["peak_3bin"])
        else:
            P = _asnumpy(pla_results["P"])
            f = _asnumpy(pla_results["f"])
            spectral_filters = _asnumpy(pla_results["filters"])
            P_Q, P_V, P_W = P
    if plot_dir is None and has_precomputed and rand_number_check == 0 and _inversion_c.HAS_C_CPU_STAGE:
        R_final, N_final, bounds, R_108, N_108, tau_final, freq_final = (
            _inversion_c.process_cpu_stage_c(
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
                ENDPOINT_CUSUM_K,
                ENDPOINT_CUSUM_H,
                ENDPOINT_SNR_THRESHOLD,
                ENDPOINT_CONSECUTIVE_BELOW,
            )
        )
        return {
            "final": {
                "R": R_final,
                "ne": N_final,
                "tau": tau_final,
                "freq": freq_final,
                "IT": IT,
            },
            "processed_data": {
                "R": R_108,
                "ne": N_108,
                "indx": bounds,
            },
            "time_point": time_point,
        }
    fb_pla_Q, fb_pla_V, fb_pla_W = fb
    fb_err_Q, fb_err_V, fb_err_W = fb_err
    fq_Q, fq_V, fq_W = freq_m
    P_max_Q, P_max_V, P_max_W = P_max
    if has_precomputed:
        bg_noise_Q, bg_noise_V, bg_noise_W = bg_noise
        peak_3bin_Q, peak_3bin_V, peak_3bin_W = peak_3bin
    tau_Q = ((fb_pla_Q - fb_vac_Q) * 1e6) / dfdt_Q
    tau_err_Q = np.sqrt(fb_err_Q**2 + fb_err_vac_Q**2) * 1e6 / dfdt_Q
    tau_V = ((fb_pla_V - fb_vac_V) * 1e6) / dfdt_V
    tau_err_V = np.sqrt(fb_err_V**2 + fb_err_vac_V**2) * 1e6 / dfdt_V
    tau_W = ((fb_pla_W - fb_vac_W) * 1e6) / dfdt_W
    tau_err_W = np.sqrt(fb_err_W**2 + fb_err_vac_W**2) * 1e6 / dfdt_W
    n_windows = int(fb_pla_Q.shape[0])
    mask_V_part = np.arange(1, n_windows - 1)
    f1 = float(fq_V[0])
    f2 = float(fq_V[-1])
    mask_Q_part = fq_Q < f1
    mask_W_part = fq_W > f2
    w_indices = np.flatnonzero(mask_W_part)[:10]
    v_tail_indices = mask_V_part[-3:]
    fb_ref = np.median(fb_pla_V[v_tail_indices])
    fb_ref_err = np.median(fb_err_V[v_tail_indices])
    fb_continuity_limit = np.minimum(
        3 * np.sqrt(fb_err_W[w_indices] ** 2 + fb_ref_err**2),
        1.0,
    )
    valid_w_starts = (
        (fb_err_W[w_indices] <= 2)
        & (np.abs(fb_pla_W[w_indices] - fb_ref) <= fb_continuity_limit)
    )
    consecutive_starts = np.flatnonzero(
        valid_w_starts[:-1]
        & valid_w_starts[1:]
        & (np.diff(w_indices) == 1)
    )
    if consecutive_starts.size:
        w_start = int(w_indices[consecutive_starts[0]])
    else:
        valid_starts = w_indices[fb_err_W[w_indices] <= 2]
        if valid_starts.size == 0:
            raise ValueError("No valid W-band starting point was found")
        w_start = int(valid_starts[0])

    max_w_skip = 6
    max_start = int(w_indices[min(max_w_skip, w_indices.size - 1)])
    w_start = min(w_start, max_start)
    mask_W_part[:w_start] = False
    mask_V_bool = np.zeros(fq_V.size, dtype=bool)
    mask_V_bool[mask_V_part] = True
    freq_all = np.concatenate([fq_Q[mask_Q_part], fq_V[mask_V_part], fq_W[mask_W_part]]).astype(np.float64, copy=False)
    fb_err_all = np.concatenate([fb_err_Q[mask_Q_part], fb_err_V[mask_V_part], fb_err_W[mask_W_part]]).astype(np.float64, copy=False)
    tau_all = np.concatenate([tau_Q[mask_Q_part], tau_V[mask_V_part], tau_W[mask_W_part]]).astype(np.float64, copy=False)
    tau_err_all = np.concatenate([tau_err_Q[mask_Q_part], tau_err_V[mask_V_part], tau_err_W[mask_W_part]]).astype(np.float64, copy=False)
    mask_middle = freq_all > freq_zero
    freq_middle = freq_all[mask_middle]
    fb_err_middle = fb_err_all[mask_middle]
    tau_middle = tau_all[mask_middle]
    tau_err_middle = tau_err_all[mask_middle]
    orig_mid_idx = np.nonzero(mask_middle)[0]
    all_to_mid = np.full(freq_all.size, -1, dtype=np.int64)
    all_to_mid[orig_mid_idx] = np.arange(orig_mid_idx.size, dtype=np.int64)
    q_count = int(np.count_nonzero(mask_Q_part))
    v_count = int(np.count_nonzero(mask_V_part))
    q_mid_pos = np.nonzero(orig_mid_idx < q_count)[0]
    v_mid_pos = np.nonzero((orig_mid_idx >= q_count) & (orig_mid_idx < q_count + v_count))[0]
    q_end = int(q_mid_pos[-1]) if q_mid_pos.size else None
    v_end = int(v_mid_pos[-1]) if v_mid_pos.size else None
    ind1 = auto_select1(fb_err_middle)
    ind2 = ind1
    selected_ind2_snr = None
    if (q_end is not None) and (ind1 <= q_end):
        band_idx, band_mask, band_offset, band_count = 0, mask_Q_part, 0, q_count
    elif (v_end is not None) and (ind1 <= v_end) and (q_end is None or ind1 > q_end):
        band_idx, band_mask, band_offset, band_count = 1, mask_V_part, q_count, v_count
    elif (v_end is not None) and (ind1 > v_end):
        band_idx = 2
        band_mask = mask_W_part
        band_offset = q_count + v_count
        band_count = int(np.count_nonzero(mask_W_part))
    else:
        band_idx = None

    if has_precomputed:
        plasma_global_noise = _global_noise_from_window_means(
            (
                bg_noise_Q[mask_Q_part & (fq_Q > freq_zero)],
                bg_noise_V[mask_V_bool & (fq_V > freq_zero)],
                bg_noise_W[mask_W_part & (fq_W > freq_zero)],
            )
        )
        if band_idx is not None:
            ind2_middle, snr = _auto_select2_from_peak(
                peak_3bin[band_idx, band_mask],
                P_max[band_idx, band_mask],
                noise_scalar=plasma_global_noise,
                recover_shallow_dips=True,
            )
    else:
        spectral_masks = (
            (f[None, :] > spectral_filters[:, 0, None])
            & (f[None, :] < spectral_filters[:, 1, None])
        )
        plasma_global_noise = calculate_global_noise(
            (
                (P_Q, P_max_Q, fq_Q, mask_Q_part, spectral_masks[0]),
                (P_V, P_max_V, fq_V, mask_V_bool, spectral_masks[1]),
                (P_W, P_max_W, fq_W, mask_W_part, spectral_masks[2]),
            ),
            freq_zero,
        )
        if band_idx is not None:
            ind2_middle, snr = auto_select2(
                P[band_idx, band_mask, :],
                spectrum_mask=spectral_masks[band_idx],
                noise_scalar=plasma_global_noise,
                recover_shallow_dips=True,
            )

    if band_idx is not None and 0 <= ind2_middle < band_count:
        mapped_ind2 = int(all_to_mid[band_offset + int(ind2_middle)])
        if mapped_ind2 >= 0:
            ind2 = mapped_ind2
            selected_ind2_snr = float(snr[int(ind2_middle)])
    ind1 = int(ind1)
    ind2 = int(ind2)
    final_ind = min(ind1, ind2)

    if (
        selected_ind2_snr is not None
        and ind1 < ind2
        and ind2 - ind1 > 2
        and selected_ind2_snr > ENDPOINT_SNR_THRESHOLD
    ):
        final_ind = ind2
    if plot_dir is not None:
        from .plotting import plot_spectrogram, plot_strategy_comparison

        spectrum_f = _asnumpy(pla_results["f"])
        power = _asnumpy(pla_results["P"])
        spectrum_figure, _ = plot_spectrogram(spectrum_f, power, show=False)
        _save_reconstruction_plot(spectrum_figure, plot_dir, shot_str, time_point, "spectrogram")

        strategy1_w, strategy2_w, final_w = (
            find_w_indices(np.arange(end + 1), mask_middle, mask_Q_part, mask_V_bool, mask_W_part)
            for end in (ind1, ind2, final_ind)
        )
        strategy_figure, _ = plot_strategy_comparison(
            spectrum_f, strategy1_w, strategy2_w, final_w,
            fq_Q, power[0], fb_pla_Q, fb_err_Q,
            fq_V, power[1], fb_pla_V, fb_err_V,
            fq_W, power[2], fb_pla_W, fb_err_W,
            show=False,
        )
        _save_reconstruction_plot(strategy_figure, plot_dir, shot_str, time_point, "strategy_comparison")

    tau_valid = tau_middle[:final_ind + 1]
    tau_err_valid = tau_err_middle[:final_ind + 1]
    freq_valid = freq_middle[:final_ind + 1]
    # Interpolate using the screened arrays; freq_valid corresponds to tau_valid.
    tau_zero = pchip_interpolate(freq_valid, tau_valid, freq_zero)
    tau_final = np.concatenate([np.array([tau_zero]), tau_valid])
    tau_err_final = np.concatenate([np.array([0]), tau_err_valid])
    freq_final = np.concatenate([np.array([freq_zero]), freq_valid])
    R1, N1 = refl_density(
        IT=IT,
        rand_number=rand_number,
        fq=freq_final,
        tau=tau_final,
        tau_err=tau_err_final,
        rand_number_check=rand_number_check,
        R_zero=R_zerone,
    )
    final_index = find_original_index(freq_middle, freq_final, remove_missing=True)
    ind_Q = find_original_index(fq_Q, freq_final, remove_missing=True)
    ind_V = find_original_index(fq_V, freq_final, remove_missing=True)
    ind_W = find_original_index(fq_W, freq_final, remove_missing=True)
    R_final, N_final, indx, R_108, N_108 = process_data(
        R1=R1,
        N1=N1,
        final_index=final_index,
        ind_Q=ind_Q,
        ind_V=ind_V,
        ind_W=ind_W,
    )
    res_dict = {
        "final": {
            "R": R_final,
            "ne": N_final,
            "tau": tau_final,
            "freq": freq_final,
            "IT": IT,
        },
        "processed_data": {
            "R": R_108,
            "ne": N_108,
            "indx": indx,
        },
        "time_point": time_point,
    }

    return res_dict


def auto_select1(
    fb_err,
    cusum_k=ENDPOINT_CUSUM_K,
    cusum_h=ENDPOINT_CUSUM_H,
    global_anchor_ratio=0.15,
    anchor_min_window=5,
):
    floor = 0.1
    W_total = fb_err.size
    n_anchor = max(int(global_anchor_ratio * W_total), anchor_min_window)
    n_anchor = min(n_anchor, W_total)
    windows = np.lib.stride_tricks.sliding_window_view(fb_err, n_anchor)
    centers = _fast_median_axis1(windows)
    mads = _fast_median_axis1(np.abs(windows - centers[:, None]))
    sigmas = np.maximum(1.4826 * mads, floor)
    score_trace = centers + sigmas
    best_start = int(np.nanargmin(score_trace))
    best_center = centers[best_start]
    best_sigma_rob = sigmas[best_start]
    z_scan = (fb_err[best_start:] - best_center) / best_sigma_rob

    S = 0.0
    alarm_local = None
    z_list = z_scan.tolist()
    k_val = float(cusum_k)
    h_val = float(cusum_h)
    for i, zv in enumerate(z_list):
        inc = zv - k_val
        if inc > 3.0:
            inc = 3.0
        S += inc
        if S < 0.0:
            S = 0.0
        if S >= h_val:
            alarm_local = i
            break

    if alarm_local is None:
        end = W_total - 1
    else:
        end_local = alarm_local
        for i in range(alarm_local, -1, -1):
            if z_list[i] <= k_val:
                end_local = i
                break
        end = best_start + end_local
    return np.int64(end)


def _auto_select2_from_peak(
    peak,
    peak_max,
    noise_scalar,
    snr_threshold=ENDPOINT_SNR_THRESHOLD,
    consecutive_below=ENDPOINT_CONSECUTIVE_BELOW,
    local_anchor_ratio=0.1,
    anchor_min_window=5,
    recover_shallow_dips=False,
):
    W = peak.shape[0]
    snr = np.divide(
        peak,
        noise_scalar,
        out=np.zeros(W, dtype=float),
        where=peak_max > 0,
    )
    if W <= 1:
        return np.int64(max(W - 1, 0)), snr
    win = min(max(int(W * local_anchor_ratio), anchor_min_window), W)
    windows = np.lib.stride_tricks.sliding_window_view(snr, win)
    centers = _fast_median_axis1(windows)
    mads = 1.4826 * _fast_median_axis1(np.abs(windows - centers[:, None]))
    scores = centers + mads
    min_score = np.nanmin(scores)
    best_candidates = np.nonzero(np.isclose(scores, min_score))[0]
    best_start = int(best_candidates[best_candidates.size // 2])
    threshold = float(snr_threshold)
    below = snr < threshold
    crossing_start = None
    max_start = min(best_start, W - consecutive_below)
    if max_start >= 1:
        if consecutive_below == 1:
            is_run = below[1 : max_start + 1]
        elif consecutive_below == 2:
            is_run = below[1 : max_start + 1] & below[2 : max_start + 2]
        else:
            is_run = np.all(
                np.lib.stride_tricks.sliding_window_view(
                    below[1 : max_start + consecutive_below], consecutive_below
                ),
                axis=1,
            )

        if recover_shallow_dips:
            cursor = 1
            while cursor <= max_start:
                hits = np.flatnonzero(is_run[cursor - 1 :])
                if hits.size == 0:
                    break
                crossing = cursor + int(hits[0])
                low_stop = crossing + consecutive_below
                shallow_dip = bool(np.all(snr[crossing:low_stop] >= 7.5))
                window_start = low_stop
                window_stop = min(window_start + 5, W)
                recovery_start = None
                if shallow_dip and window_stop - window_start >= 3:
                    for start in range(window_start, window_stop - 3 + 1):
                        if np.all(snr[start : start + 3] >= threshold):
                            recovery_start = start
                            break
                if recovery_start is None:
                    crossing_start = crossing
                    break
                cursor = recovery_start + 3
        else:
            hits = np.flatnonzero(is_run)
            if hits.size:
                crossing_start = int(hits[0]) + 1

    if crossing_start is not None:
        upper_idx = crossing_start - 1
    else:
        above = np.nonzero(snr[: best_start + 1] >= threshold)[0]
        upper_idx = int(above[-1]) if above.size else max(best_start - 1, 0)
    return np.int64(upper_idx), snr


def auto_select2(
    P,
    spectrum_mask,
    noise_scalar,
    snr_threshold=ENDPOINT_SNR_THRESHOLD,
    consecutive_below=ENDPOINT_CONSECUTIVE_BELOW,
    local_anchor_ratio=0.1,
    anchor_min_window=5,
    recover_shallow_dips=False,
):
    """Use a fixed linear SNR threshold to determine the valid upper bound."""
    W = P.shape[0]
    spec_sel = _mask_to_slice(spectrum_mask)
    masked_spectra = P[:, spec_sel]
    n_cols = masked_spectra.shape[1]
    rows = np.arange(W)
    local_peak_idx = np.argmax(masked_spectra, axis=1)
    peak_max = masked_spectra[rows, local_peak_idx]
    neighbor_idx = local_peak_idx[:, None] + np.array([-1, 0, 1])
    valid_neighbor = (neighbor_idx >= 0) & (neighbor_idx < n_cols)
    neighbor_idx = np.clip(neighbor_idx, 0, n_cols - 1)
    neighbor_power = masked_spectra[rows[:, None], neighbor_idx]
    peak = neighbor_power.sum(axis=1, where=valid_neighbor) / np.count_nonzero(
        valid_neighbor, axis=1
    )
    return _auto_select2_from_peak(
        peak,
        peak_max,
        noise_scalar,
        snr_threshold=snr_threshold,
        consecutive_below=consecutive_below,
        local_anchor_ratio=local_anchor_ratio,
        anchor_min_window=anchor_min_window,
        recover_shallow_dips=recover_shallow_dips,
    )


def _global_noise_from_window_means(window_noise):
    sorted_noise = np.sort(np.concatenate(window_noise))
    trim_each_tail = int(np.floor(sorted_noise.size * 0.10 + 0.5))
    retained_noise = sorted_noise[
        trim_each_tail : sorted_noise.size - trim_each_tail
        if trim_each_tail
        else sorted_noise.size
    ]
    return np.mean(retained_noise)


def calculate_global_noise(band_data, freq_zero):
    window_noise = []
    gaussian_95_ratio = _GAUSSIAN_95_RATIO
    for power, peak_max, frequency, window_mask, spectrum_mask in band_data:
        retained_mask = window_mask & (frequency > freq_zero)
        spec_sel = _mask_to_slice(spectrum_mask)
        masked_power = power[:, spec_sel][retained_mask]
        background_mask = (
            masked_power < peak_max[retained_mask, None] * gaussian_95_ratio
        )
        background_count = np.count_nonzero(background_mask, axis=1)
        background_sum = masked_power.sum(axis=1, where=background_mask)
        window_noise.append(
            np.divide(
                background_sum,
                background_count,
                out=np.full(background_sum.shape, np.nan),
                where=background_count > 0,
            )
        )
    return _global_noise_from_window_means(window_noise)


def pchip_interpolate(x_original, y_original, x_interp):
    """
    Optimized PCHIP interpolation for a single point (Pure CPU/NumPy version).
    """
    xi = float(x_interp)
    N = len(x_original)
    if N < 2:
        if N == 1:
            return float(y_original[0])
        else:
            return np.nan
    idx = np.searchsorted(x_original, xi, side="right") - 1
    idx = max(0, min(idx, N - 2))
    start = max(0, idx - 1)
    end = min(N, idx + 3)
    x_sub = x_original[start:end]
    y_sub = y_original[start:end]
    i = idx - start
    if len(x_sub) < 3:
        return y_sub[0] + (y_sub[1] - y_sub[0]) * (xi - x_sub[0]) / (
            x_sub[1] - x_sub[0]
        )
    h = x_sub[1:] - x_sub[:-1]
    delta = (y_sub[1:] - y_sub[:-1]) / h

    def get_deriv(k):
        if 0 < k < len(delta):
            d1, d2 = delta[k - 1], delta[k]
            if d1 * d2 <= 0:
                return 0.0
            w1 = 2 * h[k] + h[k - 1]
            w2 = h[k] + 2 * h[k - 1]
            return (w1 + w2) / (w1 / d1 + w2 / d2)
        elif k == 0:
            d = ((2 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
            if d * delta[0] < 0:
                return 0.0
            return d
        else:
            n = len(delta) - 1
            d = ((2 * h[n] + h[n - 1]) * delta[n] - h[n] * delta[n - 1]) / (
                h[n] + h[n - 1]
            )
            if d * delta[n] < 0:
                return 0.0
            return d

    d0 = get_deriv(i)
    d1 = get_deriv(i + 1)
    x0, x1 = x_sub[i], x_sub[i + 1]
    y0, y1 = y_sub[i], y_sub[i + 1]
    dx = x1 - x0
    if dx == 0:
        return y0
    t = (xi - x0) / dx
    t2 = t * t
    t3 = t2 * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    return float(h00 * y0 + h10 * dx * d0 + h01 * y1 + h11 * dx * d1)


def refl_density(IT, rand_number, fq, tau, tau_err, rand_number_check, R_zero):
    """Reconstruct one electron-density profile on the CPU."""
    R_inwall = 1.354
    Bt_n0 = (IT * 1.7) / (4086 * R_zero)
    fq_zero = _E_CHARGE * Bt_n0 / (2 * np.pi * _ME_MASS) / 1e9  # GHz
    fq_final = fq
    tau_final = tau
    tau_err_final = tau_err
    tau_vac = 2 * (R_zero - R_inwall) / _C_LIGHT
    tau1 = tau_vac * 1e9 + tau_final
    tau1_err = tau_err_final
    fq0 = fq_zero
    R_n0_val = R_zero
    if rand_number_check == 0:
        phase = cumulative_trapezoid_complete(
            y=tau1 / 1e9,
            x=2 * np.pi * fq_final * 1e9,
            initial=0,
        )
        R_out, ne_out = refl_inversion_2(
            f0=fq0 * 1e9,
            x0=R_n0_val,
            n0=0,
            freq=fq_final[1:] * 1e9,
            phase=phase[1:],
            IT=IT,
        )
        R1 = R_out
        N1 = ne_out / 1e19
    elif rand_number_check == 1:
        fq_input = fq_final[1:] * 1e9
        err_coef = np.random.rand(tau1_err.shape[0], rand_number) * 2 - 1
        tau_temp = tau1[:, None] + 1 * err_coef * tau1_err[:, None]
        x_ph = 2 * np.pi * fq_final * 1e9
        y_ph = tau_temp / 1e9
        dx = x_ph[1:] - x_ph[:-1]
        sy = y_ph[1:, :] + y_ph[:-1, :]
        integrals = (dx[:, None] * sy) / 2
        phase = np.empty_like(y_ph)
        phase[0, :] = 0
        phase[1:, :] = np.cumsum(integrals, axis=0)
        R1_temp, N1_temp = refl_inversion_batch(
            f0=fq0 * 1e9,
            x0=R_n0_val,
            n0=0,
            freq=fq_input,
            phase=phase[1:, :],
            IT=IT,
        )
        N1_temp = N1_temp / 1e19
        R1 = np.mean(R1_temp, axis=1)
        N1 = np.mean(N1_temp, axis=1)
    else:
        R1 = np.array([])
        N1 = np.array([])
    return R1, N1


def cumulative_trapezoid_complete(y, x, initial=0):
    """NumPy version."""
    N = y.shape[0]
    integrals = (x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2
    result = np.empty(N, dtype=y.dtype)
    result[0] = initial
    result[1:] = np.cumsum(integrals) + initial
    return result


def _refl_inversion_2_py(f0, x0, n0, freq, phase, IT):
    freq_arr = np.asarray(freq, dtype=np.float64)
    phase_arr = np.asarray(phase, dtype=np.float64)
    K = int(freq_arr.shape[0])
    inv_c_pe = (_EPS0 * _ME_MASS) / (_E_CHARGE * _E_CHARGE)
    Bt_num = IT * 1.7
    two_pi = 2.0 * math.pi
    four_pi_over_c = (4.0 * math.pi) / _C_LIGHT
    sqrt = math.sqrt

    x_hist = [0.0] * (K + 1)
    wce_hist = [0.0] * (K + 1)
    wpe2_hist = [0.0] * (K + 1)
    ne_hist = [0.0] * (K + 1)
    dx_hist = [0.0] * K

    x0_f = float(x0)
    x_hist[0] = x0_f
    wce0 = _E_CHARGE * (Bt_num / (4086.0 * x0_f)) / _ME_MASS
    wce_hist[0] = wce0
    wr0 = two_pi * float(f0)
    wpe2_0 = wr0 * (wr0 - wce0)
    wpe2_hist[0] = wpe2_0
    ne_hist[0] = inv_c_pe * wpe2_0

    freq_list = freq_arr.tolist()
    phase_list = phase_arr.tolist()

    for k in range(K):
        f_k = freq_list[k]
        w = two_pi * f_k
        inv_w = 1.0 / w
        inv_w2 = inv_w * inv_w

        X = wpe2_hist[0] * inv_w2
        Y = wce_hist[0] * inv_w
        N1 = 1.0 - (X * (1.0 - X)) / (1.0 - X - Y * Y)
        if N1 < 0.0:
            N1 = 0.0
        N_prev = sqrt(N1)
        acc = 0.0
        for j in range(1, k + 1):
            X = wpe2_hist[j] * inv_w2
            Y = wce_hist[j] * inv_w
            N1 = 1.0 - (X * (1.0 - X)) / (1.0 - X - Y * Y)
            if N1 < 0.0:
                N1 = 0.0
            N_curr = sqrt(N1)
            acc += (N_prev + N_curr) * dx_hist[j - 1]
            N_prev = N_curr

        k0 = four_pi_over_c * f_k
        dphi = phase_list[k] + 0.5 * k0 * acc
        N_last = 1e-12 if N_prev == 0.0 else N_prev
        term = (2.0 * dphi / k0) / N_last
        x_next = x_hist[k] - term
        x_hist[k + 1] = x_next
        dx_hist[k] = -term
        wce_next = _E_CHARGE * (Bt_num / (4086.0 * x_next)) / _ME_MASS
        wce_hist[k + 1] = wce_next
        wpe2_next = w * (w - wce_next)
        wpe2_hist[k + 1] = wpe2_next
        ne_hist[k + 1] = inv_c_pe * wpe2_next

    x3 = np.empty(K + 1, dtype=np.float64)
    n3 = np.empty(K + 1, dtype=np.float64)
    x3[0] = x0_f
    n3[0] = abs(float(n0))
    for k in range(K):
        x3[k + 1] = 0.5 * (x_hist[k] + x_hist[k + 1])
        n3[k + 1] = abs(0.5 * (ne_hist[k] + ne_hist[k + 1]))
    return x3, n3


def refl_inversion_2(f0, x0, n0, freq, phase, IT):
    """Run single-profile refractive-index inversion on the CPU."""
    if _inversion_c.HAS_C_INVERSION:
        return _inversion_c.refl_inversion_2_c(f0, x0, n0, freq, phase, IT)
    return _refl_inversion_2_py(f0, x0, n0, freq, phase, IT)


def _refl_inversion_batch_py(f0, x0, n0, freq, phase, IT):
    freq_arr = np.asarray(freq, dtype=np.float64)
    phase_arr = np.asarray(phase, dtype=np.float64)
    K, M = phase_arr.shape
    inv_c_pe = (_EPS0 * _ME_MASS) / (_E_CHARGE * _E_CHARGE)
    Bt_num = IT * 1.7
    two_pi = 2.0 * np.pi
    four_pi_over_c = (4.0 * np.pi) / _C_LIGHT

    x_hist = np.empty((K + 1, M), dtype=np.float64)
    wce_hist = np.empty((K + 1, M), dtype=np.float64)
    wpe2_hist = np.empty((K + 1, M), dtype=np.float64)
    ne_hist = np.empty((K + 1, M), dtype=np.float64)
    dx_hist = np.empty((K, M), dtype=np.float64)

    x_hist[0, :] = x0
    wce0 = _E_CHARGE * (Bt_num / (4086.0 * x0)) / _ME_MASS
    wce_hist[0, :] = wce0
    wr0 = two_pi * f0
    wpe2_0 = wr0 * (wr0 - wce0)
    wpe2_hist[0, :] = wpe2_0
    ne_hist[0, :] = inv_c_pe * wpe2_0

    for k in range(K):
        f_k = freq_arr[k]
        w = two_pi * f_k
        inv_w = 1.0 / w
        inv_w2 = inv_w * inv_w

        X = wpe2_hist[: k + 1, :] * inv_w2
        Y = wce_hist[: k + 1, :] * inv_w
        N1 = 1.0 - (X * (1.0 - X)) / (1.0 - X - Y * Y)
        N1[N1 < 0.0] = 0.0
        N_temp = np.sqrt(N1, out=N1)

        k0 = four_pi_over_c * f_k
        if k > 0:
            phi_temp = -0.5 * k0 * np.sum((N_temp[:-1, :] + N_temp[1:, :]) * dx_hist[:k, :], axis=0)
        else:
            phi_temp = 0.0
        dphi = phase_arr[k, :] - phi_temp
        N_last = N_temp[-1, :]
        N_last = np.where(N_last == 0.0, 1e-12, N_last)
        term = (2.0 * dphi / k0) / N_last
        x_next = x_hist[k, :] - term
        x_hist[k + 1, :] = x_next
        dx_hist[k, :] = -term
        wce_next = _E_CHARGE * (Bt_num / (4086.0 * x_next)) / _ME_MASS
        wce_hist[k + 1, :] = wce_next
        wpe2_next = w * (w - wce_next)
        wpe2_hist[k + 1, :] = wpe2_next
        ne_hist[k + 1, :] = inv_c_pe * wpe2_next

    x3 = np.empty((K + 1, M), dtype=np.float64)
    n3 = np.empty((K + 1, M), dtype=np.float64)
    x3[0, :] = x_hist[0, :]
    n3[0, :] = np.abs(ne_hist[0, :])
    if K > 0:
        x3[1:, :] = 0.5 * (x_hist[:-1, :] + x_hist[1:, :])
        n3[1:, :] = np.abs(0.5 * (ne_hist[:-1, :] + ne_hist[1:, :]))
    return x3, n3


def refl_inversion_batch(f0, x0, n0, freq, phase, IT):
    """Run a batched, parallel version of ``refl_inversion_2``.

    ``phase`` has shape ``(K, M)``.
    """
    if _inversion_c.HAS_C_INVERSION:
        return _inversion_c.refl_inversion_batch_c(f0, x0, n0, freq, phase, IT)
    return _refl_inversion_batch_py(f0, x0, n0, freq, phase, IT)


def find_ne(f, Bt):
    """Calculate electron density from frequency and magnetic field."""
    Wce = _E_CHARGE * Bt / _ME_MASS
    WR = 2 * np.pi * f
    X = WR * (WR - Wce)
    return _EPS0 * _ME_MASS * X / (_E_CHARGE ** 2)


def X_refraction_index(f, Bt, ne):
    """Calculate the X-mode refractive index."""
    w2 = (2 * np.pi * f) ** 2
    Y = (_E_CHARGE * Bt / _ME_MASS) / (2 * np.pi * f)
    if np.iscomplexobj(ne):
        ne_c = np.asarray(ne, dtype=complex)
        Wpe = np.sqrt(_E_CHARGE ** 2 * ne_c / (_EPS0 * _ME_MASS))
        X = (np.real(Wpe) ** 2 - np.imag(Wpe) ** 2) / w2
        N1 = 1 - (X * (1 - X)) / (1 - X - Y ** 2)
        N1[np.real(N1) < 0] = 0
        return np.sqrt(N1)
    ne_r = np.asarray(ne, dtype=np.float64)
    X = (_E_CHARGE ** 2 * ne_r / (_EPS0 * _ME_MASS)) / w2
    N1 = 1.0 - (X * (1.0 - X)) / (1.0 - X - Y ** 2)
    N1[N1 < 0.0] = 0.0
    return np.sqrt(N1)


def find_original_index(freq, freq_final, remove_missing: bool = False):
    """Map final frequencies back to their original NumPy indices."""
    ff = freq_final[1:]
    idx_min = np.full(ff.shape, -1, dtype=np.int64)
    if ff.size == 0 or freq.size == 0:
        return idx_min
    mask_final = ~np.isnan(ff)
    mask_freq = ~np.isnan(freq)
    if not np.any(mask_final) or not np.any(mask_freq):
        return idx_min
    freq_keep = freq[mask_freq]
    rel_tol = 1e-6
    abs_tol = 1e-8

    is_strictly_increasing = freq_keep.size <= 1 or bool(
        np.all(freq_keep[:-1] < freq_keep[1:])
    )
    if is_strictly_increasing:
        ff_valid = ff[mask_final]
        n_keep = freq_keep.size
        pos = np.searchsorted(freq_keep, ff_valid, side="left")
        left_idx = np.clip(pos - 1, 0, n_keep - 1)
        right_idx = np.clip(pos, 0, n_keep - 1)
        left_dist = np.abs(freq_keep[left_idx] - ff_valid)
        right_dist = np.abs(freq_keep[right_idx] - ff_valid)
        choose_left = left_dist <= right_dist
        closest_valid = np.where(choose_left, left_idx, right_idx)
        min_dists = np.where(choose_left, left_dist, right_dist)
        tol = np.maximum(np.abs(ff_valid) * rel_tol, abs_tol)
        valid_sub = min_dists <= tol
        if np.any(valid_sub):
            orig_indices = np.nonzero(mask_freq)[0]
            valid_full = np.nonzero(mask_final)[0][valid_sub]
            idx_min[valid_full] = orig_indices[closest_valid[valid_sub]]
    else:
        diff = np.abs(freq_keep[:, None] - ff[None, :])
        closest_in_keep = np.argmin(diff, axis=0)
        min_dists = diff[closest_in_keep, np.arange(diff.shape[1])]
        tol = np.maximum(np.abs(ff) * rel_tol, abs_tol)
        valid = (min_dists <= tol) & mask_final
        if np.any(valid):
            orig_indices = np.nonzero(mask_freq)[0]
            idx_min[valid] = orig_indices[closest_in_keep[valid]]

    if remove_missing:
        if np.any(idx_min >= 0):
            return idx_min[idx_min >= 0]
        else:
            return np.array([], dtype=np.int64)
    return idx_min


def process_data(R1, N1, final_index, ind_Q, ind_V, ind_W):
    """Map the reconstructed profile to the fixed 108-position grid."""
    Q_LEN = 32
    V_LEN = 38
    W_LEN = 38
    TOTAL_LEN = Q_LEN + V_LEN + W_LEN
    QV_LEN = Q_LEN + V_LEN
    final_index = final_index[final_index >= 0]
    ind_Q_len = ind_Q.size
    ind_QV_len = ind_Q_len + ind_V.size
    mask_a = final_index < ind_Q_len
    mask_b = (final_index >= ind_Q_len) & (final_index < ind_QV_len)
    mask_c = final_index >= ind_QV_len
    a_inds = final_index[mask_a]
    b_inds = final_index[mask_b]
    c_inds = final_index[mask_c]
    a_points = np.array([], dtype=np.int64)
    b_points = np.array([], dtype=np.int64)
    c_points = np.array([], dtype=np.int64)
    if a_inds.size > 0:
        a_points = ind_Q[a_inds]  # Q: 0~31
    if b_inds.size > 0:
        b_points = ind_V[b_inds - ind_Q_len] + Q_LEN  # V: 32~69
    if c_inds.size > 0:
        c_points = ind_W[c_inds - ind_QV_len] + QV_LEN  # W: 70~107
    valid_a = (a_points >= 0) & (a_points < TOTAL_LEN)
    a_points = a_points[valid_a]
    a_len = a_points.size
    valid_b = (b_points >= 0) & (b_points < TOTAL_LEN)
    b_points = b_points[valid_b]
    b_len = b_points.size
    valid_c = (c_points >= 0) & (c_points < TOTAL_LEN)
    c_points = c_points[valid_c]
    c_len = c_points.size
    R_108 = np.zeros(TOTAL_LEN, dtype=np.float64)
    N_108 = np.zeros(TOTAL_LEN, dtype=np.float64)
    point = 1  # Start from index 1 of R1/N1
    if a_len > 0:
        R_108[a_points] = R1[point : point + a_len]
        N_108[a_points] = N1[point : point + a_len]
        point += a_len
    if b_len > 0:
        R_108[b_points] = R1[point : point + b_len]
        N_108[b_points] = N1[point : point + b_len]
        point += b_len
    if c_len > 0:
        R_108[c_points] = R1[point : point + c_len]
        N_108[c_points] = N1[point : point + c_len]
        point += c_len
    idx0 = -1
    if a_len > 0:
        idx0 = a_points[0]
    elif b_len > 0:
        idx0 = b_points[0]
    elif c_len > 0:
        idx0 = c_points[0]
    if idx0 > 0:
        R_108[idx0 - 1] = 2.3700
        N_108[idx0 - 1] = 0.0
    mask_small = R_108 < 1.95
    R_108[mask_small] = 0.0
    N_108[mask_small] = 0.0
    mask_nonzero = R_108 > 0
    R_final = R_108[mask_nonzero]
    N_final = N_108[mask_nonzero]
    bounds = np.zeros(6, dtype=np.int64)
    if a_len > 0:
        bounds[0] = a_points[0]
        bounds[1] = a_points[-1]
    if b_len > 0:
        bounds[2] = b_points[0]
        bounds[3] = b_points[-1]
    if c_len > 0:
        bounds[4] = c_points[0]
        bounds[5] = c_points[-1]
    return R_final, N_final, bounds, R_108, N_108


def find_w_indices(ind, mask_middle, mask_Q_part, mask_V_part, mask_W_part):
    """Map indices from ``freq_middle`` back to the original W-band indices."""
    orig_mid_idx = np.nonzero(mask_middle)[0]
    ind_arr = np.asarray(ind)
    ind_arr = ind_arr[(ind_arr >= 0) & (ind_arr < orig_mid_idx.size)]
    pos_in_all = orig_mid_idx[ind_arr]
    q_len = np.count_nonzero(mask_Q_part)
    v_len = np.count_nonzero(mask_V_part)
    w_start = q_len + v_len
    w_orig_idx = np.nonzero(mask_W_part)[0]
    w_mask = pos_in_all >= w_start
    w_pos = pos_in_all[w_mask]
    rel = (w_pos - w_start).astype(int)
    rel = rel[(rel >= 0) & (rel < w_orig_idx.size)]
    inds_w = w_orig_idx[rel]
    return np.asarray(inds_w, dtype=np.int64)


def _asnumpy(value):
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "get"):
        return value.get()
    return np.asarray(value)
