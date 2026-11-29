# Lossless Performance Optimization Guide

- **Branch:** `wan-dev`
- **Baseline commit:** `b73019d` (`main`)
- **Optimized commit:** `b104391` (`wan-dev`)
- **Reference sample:** `examples/data/data_151858_5s.h5` + `examples/data/vacuum_data.h5` (EAST #151858, `t = 5.0 s`, `IT = 10735`)
- **Verified platforms:** Local cluster login node (CPU-only, PyTorch `2.9.1`, NumPy `1.26.4`) and `ManToH100` (`Daode`, NVIDIA H800 PCIe + AMD EPYC 9634, PyTorch `2.5.1+cu121`, CUDA `13.2`, NumPy `2.4.4`)

---

## Performance Summary

### Single-Profile Latency (`B = 1`) on `ManToH100` (NVIDIA H800 PCIe + AMD EPYC 9634)

Median ± IQR across repeated runs (`OMP_NUM_THREADS=16` for OpenMP CPU-only; `n = 50` for baseline, `n = 100–200` for optimized paths):

| Path | Latency (ms) | Speedup vs `main` CUDA e2e | Notes |
|---|---:|---:|---|
| `main` CUDA end-to-end (`H2D + GPU + D2H + CPU`) | 5.724 ± 0.057 | 1.00× | Baseline (`process_three_bands` + `process_cpu_stage`) |
| CUDA Graph + packed C CPU stage | 0.330 ± 0.009 | 17.37× | PyTorch CUDA Graph fallback (no `nvcc` required) |
| Fused CUDA spectral only (`H2D + kernel + D2H`) | 0.124 ± 0.003 | — | Single kernel launch in `_spectral_cuda.cu` |
| **Fused CUDA + C CPU (`SingleProfileRunner`)** | **0.163 ± 0.005** | **35.20×** | Pre-bound buffers + single native CUDA+C call |
| **Fused CUDA + C CPU (`reconstruct_single_profile`)** | **0.171 ± 0.003** | **33.43×** | Cached runner wrapper |
| **Fused OpenMP C CPU-only (`SingleProfileRunner`, `OMP=16`)** | **0.193 ± 0.003** | **29.60×** | Pure CPU (`device="cpu"`), no GPU used |
| `reconstruct_single_profile` (`device="cpu"`, `OMP=16`) | 0.197 ± 0.004 | 29.09× | Cached runner wrapper on CPU |
| `read_QVWdata` (NumPy → C `extract_qvw_from_int16_c`) | 0.552 → 0.234 | 2.36× | Synthetic 8-channel `int16` binary read + extract |

### Local CPU Single-Profile Breakdown & Thread Scaling

Measured on the local login node (`torch-cpu`, NumPy `1.26.4`):

| Stage / Configuration | Baseline | Optimized | Speedup |
|---|---:|---:|---:|
| Cold `import east_profile_recon.core` | 1869.4 ms | 1548.4 ms | 1.21× (lazy Matplotlib) |
| `refl_inversion_2` (`OMP=4`) | 1.871 ms | 0.0202 ms (C) / 0.332 ms (Py) | 92.6× (C) / 5.6× (Py) |
| `process_cpu_stage` (`OMP=4`) | 3.199 ms | 0.096 ms (C) / 1.050 ms (Py) | 33.18× (C) / 3.05× (Py) |
| PyTorch `process_three_bands` + `process_cpu_stage` (`OMP=4`) | 4.518 ms | 1.283 ms (C) / 2.237 ms (Py) | 3.52× (C) / 2.02× (Py) |
| `SingleProfileRunner(device="cpu")` (`OMP=1`) | — | 1.391 ms | — |
| `SingleProfileRunner(device="cpu")` (`OMP=4`) | — | 0.385 ms | — |
| `SingleProfileRunner(device="cpu")` (`OMP=8`) | — | 0.221 ms | — |
| **`SingleProfileRunner(device="cpu")` (`OMP=16`)** | — | **0.138 ms** | — |
| `read_QVWdata` (NumPy → C, synthetic binary) | 601.5 µs | 254.9 µs | 2.36× |

### Multi-Timepoint CUDA Batch Throughput (`process_timepoints_batch`, H800 PCIe)

Measured with `process_timepoints_batch` (C CPU-stage backend, before adding the fused `B = 1` CUDA C++ kernel):

| Batch size `B` | Total (ms) | Per-profile (ms) | Speedup vs `main` CUDA e2e |
|---:|---:|---:|---:|
| 1 | 0.707 ± 0.022 | 0.707 | 8.04× |
| 16 | 3.279 ± 0.048 | 0.205 | 27.75× |
| 64 | 11.218 ± 0.099 | 0.175 | 32.44× |
| 256 | 43.678 ± 0.386 | **0.171** | **33.33×** |

Offloading `bg_noise` and `peak_3bin` reductions to the GPU cut the `B = 256` device-to-host transfer from **61.109 ms** down to **0.175 ms** (a 349× reduction in PCIe transfer time).

---

## Execution & Fallback Architecture

Every optimized path preserves automatic runtime fallbacks so the package still works even if neither `_spectral_cuda_lib.so` nor `_inversion.so` is compiled:

```text
reconstruct_single_profile(...) / SingleProfileRunner.run(...)
  │
  ├─ device == "cuda"
  │    ├─ _spectral_cuda_lib.so loaded?
  │    │    └─ YES ─► reconstruct_single_cuda_c (pinned H2D → 1 fused CUDA kernel → pinned D2H → C CPU stage)
  │    └─ NO (fallback)
  │         └─ CUDA Graph replay + pinned H2D/D2H ─► process_cpu_stage_packed_c (or Python fallback)
  │
  └─ device == "cpu"
       ├─ _inversion.so loaded (HAS_C_CPU_FULL)?
       │    └─ YES ─► reconstruct_single_cpu_c (OpenMP radix-4 Welch FFT + C CPU stage, zero PyTorch)
       └─ NO (fallback)
            └─ PyTorch process_three_bands ─► process_cpu_stage (C or Python fallback)
```

---

## Optimization Methods

### 1. Pure Python / NumPy / PyTorch Improvements (`src/east_profile_recon/core.py`)

- **Algebraic elimination of complex casts in X-mode inversion:** In `X_refraction_index`, `refl_inversion_2`, and `refl_inversion_batch`, the original code cast real `ne` to `complex128`, took `np.sqrt(e^2 * ne / (eps0 * me))`, and computed `Re(Wpe)^2 - Im(Wpe)^2`, which equals `e^2 * ne / (eps0 * me)` directly in real `float64`. Removing the complex cast and incrementally caching `wce_hist`, `wpe2_hist`, and `dx_hist` avoided `O(K^2)` recomputation and `np.trapz` / `np.diff` dispatch overhead. It also removed reliance on `np.trapz`, making the code compatible with NumPy 2.x without shims.
- **Avoid `S.abs() ** 2` in `torch_welch`:** Replaced `S.abs() ** 2` (which computes overflow-safe `hypot` / `sqrt` only to square it back) with `(S.real.square() + S.imag.square()).sum(dim=1) * scale`, scaling once after summing frames.
- **Static tensor & vacuum I/O caching:** Cached the Hamming window, normalization factor, frequency vector (`_get_welch_cache`), band frequency grids (`_get_freq_grid_cache`), filter tensors (`_get_filter_cache`), neighbor offsets (`_get_nbr_offsets`), and vacuum HDF5 reads keyed by `(path, mtime_ns, size)` (`_load_vacuum_cached`).
- **Dead work removal & vectorized screening:** Removed unused `(108, 256)` copies (`P_all`, `P_middle`, `P_max_*`, `fb_*`) in `process_cpu_stage`; replaced `np.median` wrappers with NaN-preserving `_fast_median_axis1`; used zero-copy contiguous column slices (`_mask_to_slice`) and `sum(where=...)`; replaced the `cumsum` + `minimum.accumulate` scan in `auto_select1` with an early-exit scalar CUSUM loop; vectorized `consecutive_below` in `auto_select2`; and used `np.searchsorted` in `find_original_index` for strictly increasing frequencies.
- **Lazy Matplotlib import:** Moved `.plotting` imports behind module-level `__getattr__` in `core.py` so importing `core` no longer loads Matplotlib and `TkAgg` unless a plotting function is accessed.

### 2. Portable C99 & OpenMP Kernels (`_cpu_stage_impl.h`, `_inversion.c`, `_inversion_c.py`, `data/iq_loader.py`)

- **Shared C99 post-processing (`_cpu_stage_impl.h`):** Implemented `invert_profile_strided` and `process_cpu_stage_packed_impl` covering group delay, W-band start continuity screening, `auto_select1`, trimmed global noise, `auto_select2`, PCHIP interpolation, cumulative phase trapezoid integration, X-mode inversion, `find_original_index`, and 108-grid mapping in a header shared by both `_inversion.c` and `_spectral_cuda.cu`.
- **OpenMP CPU-only Welch + inversion (`_inversion.c`):** Implemented a 256-point FP64 radix-4 FFT (`fft256_radix4_f64`) with precomputed Hamming window and twiddle tables, parallelized via `#pragma omp parallel for schedule(static)` across all `3 * n_segments` windows (`spectral_stage_cpu_c` + `reconstruct_single_cpu_c`).
- **Fast binary I/Q extraction (`data/iq_loader.py`):** Added `extract_qvw_from_int16_c` to perform single-pass trigger-channel `argmax` and 6-channel `int16 → complex64` de-interleaving directly into output arrays.

### 3. GPU-Specific Acceleration (`core.py`, `_spectral_cuda.cu`, `_spectral_cuda.py`)

- **Removed blocking CUDA sync in `find_fb_batch`:** Skipped `.nonzero().item()` passband slicing when inputs are on CUDA (saving ~0.14 ms/profile of GPU–CPU sync overhead while keeping `[c0:c1]` slicing on CPU).
- **On-GPU `bg_noise` and `peak_3bin` reductions:** Added `_compute_spectral_stats_batch` on GPU so `process_cpu_stage` and `process_timepoints_batch` transfer only `[6, B, 3, n_segments]` (`~5.5 KB` for `B = 1`) in one D2H call instead of transferring the full `[B, 3, n_segments, 256]` spectrogram `P`.
- **CUDA Graph capture + pinned zero-alloc path:** `_get_or_capture_cuda_graph` warms up and captures the eager PyTorch spectral pipeline into `torch.cuda.CUDAGraph` with pre-allocated pinned host buffers (`pinned_in`, `pinned_out`), cutting `B = 1` PyTorch GPU+transfer+C latency to **0.330 ms**.
- **Single fused CUDA C++ kernel (`_spectral_cuda.cu`):** `spectral_fused_kernel` maps 1 frequency window per threadblock (`3 * n_segments` blocks × 256 threads) and executes `complex64` mean subtraction, 4 concurrent 256-point radix-4 FP64 FFTs in `~34 KB` of shared memory, `fftshift`, passband masking, and all centroid/width/noise/peak reductions in one kernel launch. `reconstruct_single_cuda_c` chains pinned H2D, the kernel, pinned D2H, and `process_cpu_stage_packed_impl` in one native call (**0.163 ms** end-to-end on H800).

### 4. Reusable `SingleProfileRunner` (`core.py`)

- `SingleProfileRunner` pre-packs `vacuum_data`, frequency bounds, filters, scratch buffers, and `ctypes` pointers once at initialization, eliminating per-call `np.ascontiguousarray`, `np.empty`, and dict-packing overhead (`reconstruct_single_profile` caches runners automatically).

---

## Accuracy Verification

All optimized paths were verified against untouched `main` (`b73019d`) on the bundled `#151858` sample plus synthetic edge cases (`K ∈ {0, 1, 600}`, negative `N1`, `N_last == 0`, `rand_number_check=1`, `recover_shallow_dips`, non-contiguous masks, `NaN` handling, `B = 16` batching, back-to-back distinct inputs for CUDA Graph aliasing checks, and CLI `.mat` output):

| Path vs `main` | `R` max abs diff (m) | `ne` max abs diff (`10^19 m^-3`) | Notes |
|---|---:|---:|---|
| PyTorch `process_three_bands` + Python fallback | `1.332e-15` | `4.441e-15` | `fb` diff `3.553e-15`, `P` diff `5.684e-14` |
| CUDA Graph + C CPU stage (H800) | `1.776e-15` | `4.441e-15` | Exact `indx` match |
| Fused CUDA + C CPU stage (H800) | `2.314e-11` | `8.734e-11` | See precision note below |
| Fused OpenMP C CPU-only | `2.314e-11` | `8.734e-11` | See precision note below |
| `read_QVWdata` C vs NumPy | `0.0` | — | Bit-for-bit identical `t`, `Q`, `V`, `W` |

**Precision note on the `2.314e-11` difference:** The raw I/Q input arrays are `complex64` with magnitudes up to `~2.6 × 10^4`. Summing `640` `float32` samples in sequential/warp order vs PyTorch's SIMD reduction order differs by `~0.0005` (~1 ULP of `640 × 2.6 × 10^4` in `float32`), shifting `P_max` by `8.669e-7` (`1.45e-8` relative), `fb` by `6.945e-9`, and reconstructed `R` by `2.314e-11` m (`~1e-11` relative).

---

## Building Optional Native Libraries & Usage

### Compile Native Libraries (Optional)

The package ships pre-ready pure-Python/PyTorch fallbacks and compiles the native shared libraries in-place when a compiler is available:

```bash
# Build C99 + OpenMP CPU library (_inversion.so / _inversion.dll)
python -c "from east_profile_recon._inversion_c import build_c_library; print(build_c_library())"

# Build fused CUDA C++ library (_spectral_cuda_lib.so / _spectral_cuda_lib.dll)
python -c "from east_profile_recon._spectral_cuda import build_cuda_library; print(build_cuda_library())"
```

### Python API Examples

#### 1. Lowest-Latency `B = 1` Online Loop (`SingleProfileRunner`)

```python
from east_profile_recon import SingleProfileRunner, load_vacuum_data, read_QVWdata

vac_data = load_vacuum_data("examples/data/vacuum_data.h5")

# Use device="cuda" for H800/CUDA, or device="cpu" for OpenMP CPU-only execution
runner = SingleProfileRunner(vac_data, device="cuda")

t_iq, q_np, v_np, w_np = read_QVWdata(5.0 - 17.4e-3, "/path/to/Q_V_W.bin")
result = runner.run(q_np, v_np, w_np, IT=10735, time_point=5.0, shot_str="151858")
R = result["final"]["R"]
ne = result["final"]["ne"]
```

#### 2. Stateless Single-Profile Helper

```python
from east_profile_recon import reconstruct_single_profile

result = reconstruct_single_profile(
    q_np, v_np, w_np, vac_data, IT=10735, time_point=5.0, shot_str="151858", device="auto"
)
```

#### 3. Multi-Timepoint Batch Processing (`process_timepoints_batch`)

```python
from east_profile_recon import process_timepoints_batch

# Q_batch, V_batch, W_batch have shape [B, 5, 2500]
results = process_timepoints_batch(
    Q_batch, V_batch, W_batch, vac_data, IT=10735, time_points=times, shot_str="151858", device="cuda"
)
```

For CPU-only deployments with `OMP_NUM_THREADS` tuning, set `OMP_NUM_THREADS=8` or `16` in the environment (within the node's physical core allocation) before launching Python.
