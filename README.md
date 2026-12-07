# EAST Reflectometry Density-Profile Reconstruction

Physics-based reconstruction of an EAST electron-density profile from raw Q/V/W-band microwave-reflectometry I/Q signals, with PyTorch-accelerated spectral processing and CPU-side X-mode density inversion.

This repository contains the **single-time-point reference implementation** associated with the manuscript:

> **Millisecond-scale physics-based reconstruction of plasma density profiles with CPU–GPU heterogeneous acceleration on EAST**
> Yaling Zhang, Jia Huang, Chenguang Wan, *et al.*

> [!IMPORTANT]
> This is research code rather than a turnkey EAST data product.
>
> This repository does **not** include the original binary files (`Q_V_W.bin`) acquired by the EAST reflectometer. The bundled plasma HDF5 file contains only five preprocessed and aligned Q/V/W sweeps for one example time point. An associated vacuum-reference example is also included under `examples/data/`.
>
> Complete raw discharges, paper evaluation data, and the online acquisition/control-system integration are not distributed here. Confirm authorization for redistribution of the EAST-derived sample before public release.

## What this repository implements

For one EAST discharge and one requested time point, the package:

1. reads either an eight-channel binary acquisition segment or a preprocessed Q/V/W HDF5 sample;
2. aligns raw frequency sweeps using the trigger channel, or accepts five already aligned sweeps;
3. constructs or loads complex Q-, V-, and W-band I/Q signals;
4. performs batched sliding-window spectral estimation on the selected CPU or CUDA device;
5. extracts beat frequency and spectral-width uncertainty using a weighted centroid;
6. subtracts vacuum references and converts beat frequency to group delay;
7. automatically selects a valid frequency interval using error-CUSUM and SNR criteria;
8. applies the physics-based X-mode inversion on the CPU; and
9. saves the reconstructed radial density profile as a MATLAB file.

The implementation supports CPU execution and automatically selects CUDA in `run_single_timepoint` when a compatible PyTorch/CUDA installation is available.

## Scope relative to the paper

The manuscript describes a complete CPU–GPU heterogeneous workflow, including batch processing and deployment in the EAST reflectometer system. This public package currently focuses on the **core, single-profile reconstruction path**.

Included here:

- raw Q/V/W I/Q loading for a selected time point;
- five-sweep spectral processing;
- GPU-capable beat-frequency extraction;
- automatic valid-interval screening;
- CPU-side density inversion and profile post-processing;
- MATLAB output and diagnostic plotting utilities;
- reusable MATLAB-vs-candidate profile evaluation, summary export, and accuracy plots; and
- a small EAST #151858 five-sweep HDF5 sample with its vacuum-reference data.

Not included here:

- EAST data acquisition and network transport;
- the online pipeline scheduler and control-system communication;
- the paper's large-scale batch benchmark scripts;
- the experimentally inverted reference profiles or AI comparison profiles;
- a full-discharge raw I/Q dataset or expected-output regression fixture;
- an automated end-to-end reproduction test; or
- the full online deployment configuration used during the 2026 EAST campaign.

## Method overview

```text
Raw eight-channel I/Q                 Preprocessed Q/V/W HDF5
        │                                      │
        ▼                                      │
Trigger alignment and five-sweep extraction   │
        │                                      │
        └──────────────────┬───────────────────┘
                           ▼
Spectral processing on CPU or CUDA
  ├─ 128-sample frequency windows
  ├─ 64-sample step (50% overlap)
  ├─ five sweeps arranged as a 5 × 128 sample window
  ├─ Welch PSD with 256-sample frames and a Hamming window
  └─ weighted-centroid beat frequency above Pmax / e
        │
        ▼
CPU processing
  ├─ vacuum-reference subtraction and group-delay calculation
  ├─ Q/V/W frequency-region merging with V-edge trimming
  ├─ W-band start screening against V-tail fb/fb_err continuity
  ├─ IT-dependent zero-density boundary with PCHIP group-delay extrapolation
  ├─ robust one-sided error-CUSUM endpoint e1
  ├─ fixed-threshold sub-band SNR endpoint e2 (shallow-dip recovery in Python screening)
  ├─ conservative min(e1, e2), with a guarded SNR-supported extension to e2
  └─ recursive physics-based X-mode inversion
        │
        ▼
Radial electron-density profile R–ne
```

### Current optimized reconstruction parameters

| Parameter                   |                                            Value | Meaning                                                                                                                                                                           |
| --------------------------- | -----------------------------------------------: | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reflectometer bands         |                                          Q, V, W | Combined probing range of approximately 33–110 GHz                                                                                                                               |
| Sampling rate               |                                         62.5 MHz | Raw I/Q digitization rate                                                                                                                                                         |
| Sweep period                |                                           50 μs | VCO sweep repetition period                                                                                                                                                       |
| Effective sweep             |                                           40 μs | Samples used from each sweep                                                                                                                                                      |
| Sweeps per profile          |                                                5 | Multi-period spectral estimate                                                                                                                                                    |
| Frequency-window length     |                                      128 samples | Sliding window along each sweep                                                                                                                                                   |
| Window step                 |                                       64 samples | 50% overlap                                                                                                                                                                       |
| Welch frame / FFT length    |                                      256 samples | Spectral estimation frame                                                                                                                                                         |
| Spectral filters            | Q `(-2, 15)`, V `(0, 15)`, W `(0, 35)` MHz | Beat-frequency passbands                                                                                                                                                          |
| Spectral threshold          |                                     `Pmax / e` | Bins retained for the weighted centroid                                                                                                                                           |
| W-band start continuity     |  `3σ`, capped at 1.0 MHz; `fb_err ≤ 2 MHz` | Requires two consecutive valid windows among the first 10; falls back to the first error-valid window and skips at most 6 leading windows                                         |
| CUSUM parameters            |                           `k = 14`, `h = 12` | One-sided error-CUSUM with a robust sliding median/MAD anchor                                                                                                                     |
| SNR noise estimate          |                       10% two-sided trimmed mean | Cross-band background below the Gaussian 95% peak-power boundary                                                                                                                  |
| SNR threshold               |                                         `10.0` | Fixed linear threshold for endpoint e2                                                                                                                                            |
| Consecutive low-SNR windows |                                                2 | Persistent-degradation criterion                                                                                                                                                  |
| Shallow-dip recovery        |                            Python screening only | A low-SNR run is skipped if all its windows have SNR ≥ 7.5 and at least 3 consecutive windows reach SNR ≥ 10 within the next 5; native C screening does not apply this recovery |
| Final endpoint              |                       `min(e1, e2)` by default | Extends to e2 only when `e2 - e1 > 2` and SNR at e2 exceeds 10                                                                                                                  |
| Zero-density radius         |                                           2.37 m | IT-dependent cyclotron-frequency boundary and inversion initialization                                                                                                            |

The path and numerical defaults are defined in [`src/east_profile_recon/config.py`](src/east_profile_recon/config.py).

### Execution backends

| Device   | Preferred path when compatible                                             | Fallback                                                                                                                       |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `cpu`  | Optional compiled C backend for spectral processing and inversion          | PyTorch spectral processing on the CPU, followed by CPU screening and inversion                                                |
| `cuda` | Optional compiled CUDA spectral backend with C CPU screening and inversion | PyTorch CUDA Graph when available, otherwise regular PyTorch CUDA spectral processing, followed by CPU screening and inversion |

The PyTorch paths can use the C CPU stage if its library is loaded. Native sources are included, but native libraries are not compiled during normal installation and a compiler is not required for PyTorch execution. Record the actual backend when comparing results or timing: the Python and native C screening paths differ in shallow-dip handling.

## Paper-reported results

The values below are reported by the manuscript and are **not automatically reproduced by the current repository without the corresponding EAST data and calibration files**.

### Reconstruction accuracy

The evaluation targets are density profiles produced by the established offline EAST DPR reconstruction workflow. Numerical X-mode inversion is followed by interpolation onto a common radial grid; these experimentally inverted profiles are used as references.

Metrics are reported as mean ± standard deviation (μ ± σ).

| EAST discharge | Profiles | Mean-density accuracy | Profile accuracy | Profile-wise R² | RMSE (`10^19 m^-3`) |
| -------------- | -------: | --------------------: | ---------------: | ---------------: | --------------------: |
| #155039        |    2,000 |      0.9922 ± 0.0139 | 0.9889 ± 0.0144 | 0.9977 ± 0.0223 |      0.0702 ± 0.0779 |
| #156666        |    2,000 |      0.9925 ± 0.0059 | 0.9908 ± 0.0055 | 0.9991 ± 0.0012 |      0.0240 ± 0.0153 |
| #158837        |    2,000 |      0.9923 ± 0.0065 | 0.9908 ± 0.0061 | 0.9995 ± 0.0010 |      0.0119 ± 0.0087 |

For the independent endpoint-screening test, the conservative `min(e1, e2)` rule agreed with manual annotations within two frequency windows for **95.83%** of 120 samples from 40 previously unseen discharges.

For the Type-I ELM interval of EAST #155039 (`5.56–5.96 s`, 800 valid profiles), the paper reports:

- 98.62% average pedestal-height agreement;
- 99.26% average mean-density accuracy; and
- average profile-wise `R² = 0.9984`.

The AI comparison for EAST #155039 uses the original authors' R–`ne` predictions.

### Single-profile reconstruction latency

The manuscript compares four reconstruction paths for one profile (`B = 1`) using prepared Q/V/W I/Q data from EAST #156666 at 3.0 s. The offline benchmark ran on Linux with an NVIDIA GeForce RTX 5090 D v2 and PyTorch 2.8.0 with CUDA 12.8. Each path was measured 50 times after five warm-up runs; the OpenMP path used 16 threads.

| Execution path                       | Median latency (ms) | IQR (ms) |  Speedup |
| ------------------------------------ | ------------------: | -------: | -------: |
| PyTorch eager baseline               |               2.498 |    0.028 |  1.000× |
| CUDA Graph with packed C CPU stage   |               0.234 |    0.003 | 10.687× |
| Fused CUDA with C CPU stage          |               0.144 |    0.004 | 17.334× |
| Fused OpenMP C CPU-only (16 threads) |               0.154 |    0.002 | 16.183× |

Speedups are relative to the PyTorch eager baseline, which uses CUDA spectral processing and Python CPU screening and inversion. The comparison measures reconstruction from prepared I/Q data to the density profile, including transfers required by each path. It excludes raw I/Q loading and extraction, runner construction for the fused paths, file output, plotting, and acquisition or control-system latency. Fused CUDA had the lowest median for this single-profile workload; the CPU-only OpenMP path was close behind.

## Repository layout

```text
.
├── .gitignore
├── LICENSE                         Research and Academic Use License v1.0
├── README.md
├── pyproject.toml                  Build metadata and console entry points
├── requirements.txt               Minimum runtime dependencies
├── examples/
│   ├── data/
│   │   ├── README.md               Example-data schema and usage notes
│   │   ├── data_151858_5s.h5       Five preprocessed plasma sweeps
│   │   └── vacuum_data.h5          Vacuum beat-frequency references
│   ├── load_preprocessed_data.py   Read the bundled HDF5 example pair
│   └── run_single_timepoint.py     Bundled #151858 reconstruction example
└── src/
    └── east_profile_recon/
        ├── __init__.py             Explicit, lazy package-level exports
        ├── config.py               Paths and numerical defaults
        ├── core.py                 Spectral processing, screening, inversion
        ├── _inversion_c.py         Optional C backend loader
        ├── _spectral_cuda.py       Optional CUDA backend loader
        ├── _inversion.c            Native CPU implementation
        ├── _spectral_cuda.cu       Native CUDA spectral implementation
        ├── _cpu_stage_impl.h       Shared native CPU screening and inversion
        ├── evaluation.py           Profile metrics, exports, plots, and CLI
        ├── plotting.py             Reconstruction diagnostic plots
        ├── profile_recon.py        Module entry-point wrapper
        └── data/
            ├── __init__.py
            ├── h5_loader.py        MAT/HDF5 calibration-data loaders
            └── iq_loader.py        Raw eight-channel binary I/Q loader
```

## Requirements

- Python 3.10 or newer
- NumPy 1.24 or newer
- SciPy 1.10 or newer
- h5py 3.8 or newer
- PyTorch 2.2 or newer
- Matplotlib 3.7 or newer

The repository currently specifies minimum versions rather than a lock file. For scientific reproduction, record the exact Python, PyTorch, CUDA, NumPy, SciPy, h5py, GPU driver, and hardware versions used in your environment.

CUDA is optional. Install the correct CPU or CUDA PyTorch build for your platform before installing this package.

## Installation

From the repository root:

```bash
python -m pip install -e .
```

If a platform-specific PyTorch build and the remaining dependencies are already installed:

```bash
python -m pip install -e . --no-deps
```

Basic import:

```python
import east_profile_recon
```

In a source checkout or editable install, the paths in [`src/east_profile_recon/config.py`](src/east_profile_recon/config.py) resolve relative to the repository, not the working directory:

| Setting                      | Default path                        | Purpose                                                                            |
| ---------------------------- | ----------------------------------- | ---------------------------------------------------------------------------------- |
| `DEFAULT_QVW_DATA_PATH`    | `examples/data/data_151858_5s.h5` | Plasma input when no input source is specified                                     |
| `DEFAULT_VACUUM_DATA_PATH` | `examples/data/vacuum_data.h5`    | Vacuum beat-frequency reference                                                    |
| `DEFAULT_OUTPUT_ROOT`      | `examples/outputs`                | MATLAB output and optional diagnostic PNGs                                         |
| `DEFAULT_IT_PATH`          | `examples/data/IT.mat`            | Optional lookup for `get_IT`; this file is not bundled or needed for the example |

Pass explicit paths through the Python API or CLI to use other data. `qvw_path`/`--qvw-file` bypasses raw extraction and is mutually exclusive with `iq_file`/`--iq-file`. Raw input is used only when explicitly requested with `data_root`/`--data-root` or `iq_file`/`--iq-file`. A wheel installation does not include the example HDF5 files; use a source checkout for the defaults or provide explicit input and output paths.

## Input data

### 1. Raw Q/V/W binary

Expected path:

```text
{data_root}/{shot}/Q_V_W.bin
```

The current loader interprets the file as interleaved eight-channel `int16` samples:

```text
Q = channel 0 + j × channel 1
V = channel 2 + j × channel 3
W = channel 4 + j × channel 5
trigger = channel 6
```

Channel 7 is not used by the reconstruction. The current implementation uses NumPy's native `int16` byte order; the acquisition file must match the executing platform's interpretation.

The loader reads ten sweep periods around the requested time, finds the trigger maximum, and extracts five effective sweeps. Input files should therefore contain sufficient data after the selected trigger position.

### 2. Vacuum-reference HDF5

The file at `DEFAULT_VACUUM_DATA_PATH` must contain:

```text
fb_Q
fb_err_Q
fb_V
fb_err_V
fb_W
fb_err_W
```

Each vacuum array must align one-to-one with the sliding frequency windows produced for its band. Under the current 2,500-sample effective sweep, 128-sample window, and 64-sample step, the implementation produces 38 windows per band. The bundled [`examples/data/vacuum_data.h5`](examples/data/vacuum_data.h5) contains these six 38-value references plus intermediate diagnostic spectra.

### 3. Optional shot-to-IT MAT file

`get_IT` expects a variable named `data`:

```text
data[0, :]  EAST shot numbers
data[1, :]  corresponding IT values
```

The default reconstruction does not call `get_IT`; `IT` is supplied directly to `run_single_timepoint`.

### 4. Preprocessed plasma HDF5

`load_QVWdata` directly reads aligned plasma sweep data from an HDF5 file containing:

| Dataset        | Required form                            |
| -------------- | ---------------------------------------- |
| `t_point_np` | Two-dimensional sample-time array        |
| `Q_point_np` | Complex Q-band array with the same shape |
| `V_point_np` | Complex V-band array with the same shape |
| `W_point_np` | Complex W-band array with the same shape |

The loader verifies that all four datasets exist, are two-dimensional, and have identical shapes. The three signal arrays must be complex-valued.

The bundled [`examples/data/data_151858_5s.h5`](examples/data/data_151858_5s.h5) contains five 2,500-sample sweeps from EAST #151858 at approximately 5.0 s. Its `t_point_np` values are in milliseconds and its Q/V/W arrays are `complex64`:

```python
from east_profile_recon.data import load_QVWdata

time_ms, q_data, v_data, w_data = load_QVWdata(
    "examples/data/data_151858_5s.h5"
)
```

The default reconstruction reads this file and bypasses raw-binary extraction and trigger alignment. To use a different preprocessed file, pass it through `qvw_path` in the Python API or `--qvw-file` on the CLI.

## Quick start

### Python API

From an editable install, run the bundled HDF5 example using the same defaults as the CLI:

```python
from east_profile_recon.core import run_single_timepoint

output_file = run_single_timepoint()
print(output_file)
```

Use `qvw_path` for another preprocessed HDF5 file, or supply `data_root` or a direct `iq_file` for raw data. Set `plot=True` to save the diagnostic figures.

### Bundled examples

Inspect the HDF5 arrays without running reconstruction:

```bash
python examples/load_preprocessed_data.py
```

Run the downstream spectral processing and density inversion using the bundled EAST #151858 sample, `IT = 10735`, and `t = 5.0 s`:

```bash
python examples/run_single_timepoint.py
```

Both examples resolve their data paths relative to the `examples/` directory and therefore do not require environment variables. See [`examples/data/README.md`](examples/data/README.md) for the complete schema and checksums.

## Command-line interface

After installation, inspect all options with:

```bash
east-profile-recon --help
```

With an editable install from the repository, run the bundled HDF5 example without input arguments:

```bash
east-profile-recon
```

The defaults are EAST #151858, `IT = 10735`, and `t = 5.0 s`. The command reads `examples/data/data_151858_5s.h5` and `examples/data/vacuum_data.h5` and saves the result under `examples/outputs`. For another shot or time, specify the corresponding input with `--qvw-file`, `--data-root`, or `--iq-file`.

By default, the command saves only the MAT file and can use the optimized reconstruction backends. Add `--plot` to save four diagnostic PNGs beside the MAT file: I/Q traces, the spectrogram, the W-band endpoint strategy comparison, and the electron-density profile. Plotting runs PyTorch spectral analysis on the selected device and Python screening on the CPU to retain the intermediate data. No plot windows are opened.

For complete raw data, use the conventional `{data-root}/{shot}/Q_V_W.bin` layout:

```bash
east-profile-recon \
  --shot 151858 \
  --it 10735 \
  --time 5.0 \
  --data-root "/path/to/IQ_data" \
  --vacuum-file "/path/to/vacuum.h5" \
  --output-root "outputs" \
  --device auto
```

Or provide the raw binary directly with `--iq-file`. `--iq-file` and `--qvw-file` are mutually exclusive.

The equivalent module entry point is:

```bash
python -m east_profile_recon.profile_recon --help
```

Available device values are `auto`, `cpu`, and `cuda`. `auto` selects CUDA when `torch.cuda.is_available()` is true and otherwise uses the CPU. Requesting `cuda` when CUDA is unavailable raises an explicit error.

To check the full HDF5-to-MAT flow without a GPU, run `east-profile-recon --device cpu --no-plot`. The bundled sample was verified with PyTorch on CPU and CUDA: each run produced a MAT file with 60 finite `R`/`Ne` pairs and no PNGs. This check does not validate the optional compiled backends or reproduce the manuscript results.

## Output

The MATLAB file is written to:

```text
{output_root}/{shot}/{shot}_{time_point:.3f}s.mat
```

| MAT key  | Description                                                |
| -------- | ---------------------------------------------------------- |
| `shot` | EAST discharge number                                      |
| `IT`   | Current-related inversion parameter supplied by the caller |
| `time` | Requested reconstruction time in seconds                   |
| `R`    | Reconstructed major-radius coordinates in metres           |
| `Ne`   | Electron density in units of `10^19 m^-3`                |

`run_single_timepoint` returns the MAT file path. With `--plot` (or `plot=True` in Python), the same directory also contains files with the MAT file stem followed by `_iq.png`, `_spectrogram.png`, `_strategy_comparison.png`, and `_density_profile.png`.

For in-memory inspection, `main_worker` returns a nested dictionary containing the final profile, processed 108-position arrays, and extracted Q/V/W I/Q data. It accepts the same `data_root`, `iq_file`, `qvw_path`, `vacuum_path`, and `device` controls as `run_single_timepoint`; its automatic device selection also falls back to the CPU when CUDA is unavailable.

## Accuracy evaluation

[`src/east_profile_recon/evaluation.py`](src/east_profile_recon/evaluation.py) provides reusable profile-series evaluation independently of the reconstruction command. It replaces the former path-specific analysis script with a library API and the `east-profile-evaluate` command.

### Evaluation input format

Both inputs must be MATLAB files readable by `scipy.io.loadmat`. Each selected variable must be a one-dimensional MATLAB structure array whose records contain:

| Structure field | Description                                                                                         |
| --------------- | --------------------------------------------------------------------------------------------------- |
| `nwidth`      | Frame-validity flag; a record is eligible when this value is finite and non-negative in both inputs |
| `R_fit`       | One-dimensional radial grid                                                                         |
| `ne_fit`      | Electron density on `R_fit`, normally in `10^19 m^-3`                                           |

For example, the expected MATLAB-side organization is equivalent to:

```matlab
profiles(k).nwidth
profiles(k).R_fit
profiles(k).ne_fit
```

Reference and candidate records are paired by array index. The evaluator uses the shorter series when the files contain different numbers of records and, by default, evaluates at most the first 2,000 eligible frames. If a variable name is not supplied, the first public variable in the MAT file is selected; specifying both names is recommended for reproducibility.

The evaluator deliberately does **not** interpolate. After removal of non-finite and non-positive density points, the two profiles must:

- have the same number of radial and density samples;
- contain at least 10 common valid points by default;
- use the same radial grid within an absolute tolerance of `1e-8`; and
- have a strictly monotonic radius coordinate.

Frames that fail these checks are skipped and counted by reason in the JSON summary. This fixed-grid requirement matches the manuscript evaluation, where profiles were interpolated onto a common radial grid before metric calculation. The per-profile reconstruction MAT file described in [Output](#output) contains `R` and `Ne`; convert a series of those outputs to the structure format above, or call the array-level API directly, before using this MAT-file evaluator.

### Metrics

For reference density `n_i`, candidate density `n̂_i`, and valid radial samples `R_i`, the evaluator reports:

| Metric                  | Definition                                                                                                 |
| ----------------------- | ---------------------------------------------------------------------------------------------------------- |
| Mean-density accuracy ($A_{\mathrm{mean}}$) | $1 - \frac{\lvert \operatorname{mean}(\hat{n}) - \operatorname{mean}(n) \rvert}{\operatorname{mean}(n)}$ |
| Profile accuracy ($A_{\mathrm{profile}}$) | $1 - \mathrm{NIAE}$, using trapezoidal integration over the valid radial samples |
| Profile-wise R²        | $1 - \frac{\sum_i (\hat{n}_i - n_i)^2}{\sum_i (n_i - \operatorname{mean}(n))^2}$                         |
| RMSE                    | $\sqrt{\frac{1}{N}\sum_i (\hat{n}_i - n_i)^2}$, in the same density unit as `ne_fit`                   |
| Mean relative error     | $\frac{1}{N}\sum_i \frac{\lvert \hat{n}_i - n_i \rvert}{n_i}$                                            |
| NIAE                    | $\frac{\int \lvert \hat{n}(R) - n(R) \rvert\,dR}{\int n(R)\,dR}$                                         |
| Maximum relative error  | $\max_i \frac{\lvert \hat{n}_i - n_i \rvert}{n_i}$                                                       |
| Mean pointwise accuracy | $\frac{1}{N}\sum_i \left(1 - \frac{\lvert \hat{n}_i - n_i \rvert}{n_i}\right)$                           |

Profile accuracy normalizes the integrated absolute error by the integrated reference density; it is not the average of the individual point accuracies. Accuracy values are not clipped to `[0, 1]`; a strongly inaccurate candidate can therefore produce a negative accuracy. R² is recorded as `NaN` when the reference profile is effectively constant.

### Evaluation CLI

Inspect all options with:

```bash
east-profile-evaluate --help
```

Example comparison of an offline MATLAB reference series and a Python candidate series:

```bash
east-profile-evaluate \
  "/path/to/reference_profiles.mat" \
  "/path/to/candidate_profiles.mat" \
  --reference-variable profiles \
  --candidate-variable profiles \
  --max-profiles 2000 \
  --time-start 5.0 \
  --time-interval 0.0005 \
  --event-time 5.713 \
  --event-time 5.723 \
  --event-time 5.745 \
  --reference-label "Offline reference" \
  --candidate-label "Python reconstruction" \
  --output-dir evaluation_outputs
```

`--time-start` and `--time-interval` map record indices to plot times. Repeat `--event-time` to add event markers. Use `--no-plots` for data-only output or `--show` to display the generated figures after saving them.

Each run prints the mean and sample standard deviation of $A_{\mathrm{mean}}$, $A_{\mathrm{profile}}$, R², and RMSE. The JSON summary and NPZ arrays both include `profile_accuracy`. The output files are:

| File                           | Contents                                                                         |
| ------------------------------ | -------------------------------------------------------------------------------- |
| `evaluation_summary.json`    | Input metadata, frame counts, skipped-frame reasons, and summary statistics      |
| `evaluation_metrics.npz`     | Time, selected indices, per-frame metric arrays, and pooled valid density points |
| `accuracy_time_series.png`   | Profile-wise R² and mean-relative-error time series in separate panels          |
| `accuracy_distributions.png` | Metric histograms with density estimates when the data support them              |
| `accuracy_cdf.png`           | Mean-relative-error cumulative distribution with the 90th percentile             |
| `accuracy_scatter.png`       | Pooled reference-versus-candidate density scatter and 1:1 line                   |

Generated evaluation data and figures default to `evaluation_outputs/`, which is excluded by `.gitignore`.

### Evaluation Python API

```python
from east_profile_recon.evaluation import (
    evaluate_mat_files,
    save_evaluation_data,
    save_evaluation_plots,
)

result, metadata = evaluate_mat_files(
    "reference_profiles.mat",
    "candidate_profiles.mat",
    reference_variable="profiles",
    candidate_variable="profiles",
    max_profiles=2000,
    time_start=5.0,
    time_interval=0.0005,
)

output_dir = save_evaluation_data(result, "evaluation_outputs", metadata)
save_evaluation_plots(
    result,
    output_dir,
    reference_label="Offline reference",
    candidate_label="Python reconstruction",
    event_times=(5.713, 5.723, 5.745),
)

print(result.summary())
```

Use `evaluate_profile_series` directly when the two structure arrays are already loaded in memory.

## API guide

### Primary reconstruction interface

| Function                 | Module                      | Purpose                                            |
| ------------------------ | --------------------------- | -------------------------------------------------- |
| `run_single_timepoint` | `east_profile_recon.core` | Reconstruct and save one profile                   |
| `main_worker`          | `east_profile_recon.core` | Run one reconstruction without saving the MAT file |

### Evaluation interface

| Function                    | Module                            | Purpose                                                  |
| --------------------------- | --------------------------------- | -------------------------------------------------------- |
| `evaluate_profile_series` | `east_profile_recon.evaluation` | Evaluate two in-memory profile structure arrays          |
| `evaluate_mat_files`      | `east_profile_recon.evaluation` | Load and evaluate reference and candidate MAT files      |
| `save_evaluation_data`    | `east_profile_recon.evaluation` | Save compressed per-frame arrays and a JSON summary      |
| `save_evaluation_plots`   | `east_profile_recon.evaluation` | Save time-series, distribution, CDF, and scatter figures |

### Data utilities

| Function             | Module                                | Purpose                                        |
| -------------------- | ------------------------------------- | ---------------------------------------------- |
| `read_QVWdata`     | `east_profile_recon.data.iq_loader` | Read and align raw eight-channel I/Q data      |
| `load_vacuum_data` | `east_profile_recon.data.h5_loader` | Load configured vacuum references              |
| `get_IT`           | `east_profile_recon.data.h5_loader` | Look up IT from the configured MAT file        |
| `load_QVWdata`     | `east_profile_recon.data.h5_loader` | Load preprocessed plasma time and Q/V/W arrays |

### Reconstruction plotting utilities

- `plot_iq_data`
- `plot_spectrogram`
- `plot_strategy_comparison`
- `plot_all_bands`
- `plot_density_profile`

The four functions used by the CLI plots accept `show=False` for noninteractive use and return the Matplotlib figure and axes. Direct calls display figures by default. `plot_all_bands` is a separate interactive helper, not part of `--plot`.

## Reproducibility checklist

To make a result traceable, record at least:

- repository version or archive checksum;
- EAST discharge number, time point, and IT value;
- raw I/Q or preprocessed plasma HDF5 identity and checksum;
- vacuum-reference file identity, calibration date, and checksum;
- all values in `config.py`;
- Python and dependency versions;
- CPU, GPU, CUDA runtime, and driver versions;
- whether CPU or CUDA was selected;
- warm-up count, repeat count, synchronization method, and timing boundary;
- output MAT checksum and the reference-profile provenance;
- evaluation reference/candidate MAT checksums and selected variable names; and
- evaluation frame limit, validity thresholds, radial tolerance, and time mapping.

The EAST data used in the manuscript belong to the EAST team and may be requested from the corresponding authors subject to the applicable data-access conditions.

## Known limitations

- Only one five-sweep plasma sample and one vacuum-reference file are included; full raw discharges, paper evaluation datasets, and expected-output fixtures are not distributed.
- The default HDF5 input and vacuum reference are the bundled example, not calibrations for arbitrary discharges; use matching explicit paths for other data.
- The reconstruction CLI covers one time point per invocation and does not yet support batch manifests or external configuration files.
- Evaluation operates on completed profile series; it does not run or schedule batch reconstruction.
- The MAT-file evaluator expects `nwidth`/`R_fit`/`ne_fit` structure arrays readable by `scipy.io.loadmat`; MATLAB v7.3 HDF5 files and arbitrary schemas require conversion or a custom loader.
- There is no automated test suite, continuous integration, or locked reproduction environment.
- HDF5 dataset presence and basic shape consistency are validated, but raw binary size, trigger position, finite values, calibration provenance, and frequency monotonicity are not comprehensively checked before numerical processing.
- Native C and CUDA acceleration requires compatible compiled libraries. The bundled-example check described above covers the PyTorch paths only.
- The endpoint and frequency-mask parameters were calibrated for the EAST DPR configuration and require validation or recalibration for other hardware, sweep ranges, or noise conditions.
- The reported single-profile timings cover reconstruction from prepared I/Q data, not complete closed-loop latency; they depend on the hardware and benchmark protocol.
- Severe turbulence or spectral degradation can cause premature endpoint selection; the current public output does not include a calibrated confidence/validity flag.

Before using this code for quantitative scientific conclusions, validate the numerical pipeline with known synthetic signals and representative benchmark profiles from the target diagnostic configuration.

## Citation

If this repository contributes to published work, cite the associated manuscript. Until final bibliographic information is available, use the manuscript title and authors shown at the top of this README and update the entry after publication.

Suggested temporary BibTeX:

```bibtex
@unpublished{zhang2026millisecond,
  title  = {Millisecond-scale physics-based reconstruction of plasma density profiles with CPU--GPU heterogeneous acceleration on EAST},
  author = {Zhang, Yaling and Huang, Jia and Wan, Chenguang and others},
  year   = {2026},
  note   = {Manuscript}
}
```

## License

This project is licensed under the Research and Academic Use License v1.0 (personal, educational, and non-commercial academic research use only). See [LICENSE](LICENSE) for full terms.

Commercial use of the software, derivative works, or outputs requires prior written permission under a separate commercial license, and external contributions require a Contributor License Agreement (CLA). Contact: `chenguang.wan at ipp.ac.cn`.
