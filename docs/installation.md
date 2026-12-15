[← Back to the README](../README.md)

# Installation

1. [Requirements](#requirements)
2. [Clone the repository](#1-clone-the-repository)
3. [Check CUDA and Visual Studio](#2-check-cuda-and-visual-studio)
4. [Create the conda environment](#3-create-the-conda-environment)
5. [Compile the Gaussian Splatting submodules](#4-compile-the-gaussian-splatting-submodules)
6. [Download the Video-Depth-Anything metric weights](#5-download-the-video-depth-anything-metric-weights)
7. [Optional: compile the 360° rasterizer](#6-optional-compile-the-360-rasterizer)

All the commands below are for the *Anaconda Prompt* (a `cmd` prompt, not PowerShell). If something fails, see [Troubleshooting](troubleshooting.md).

## Requirements

The code was developed and tested on **Windows 11** with an **NVIDIA RTX 5090**. Linux is not tested.

| What | Version | Why |
|---|---|---|
| NVIDIA GPU | with CUDA support | training and rendering |
| [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit-archive) | **12.8**, installed system-wide | compiles the CUDA submodules (12.8 is the first version that supports RTX 50xx GPUs) |
| [Visual Studio 2019 Build Tools](https://visualstudio.microsoft.com/vs/older-downloads/) | *Desktop development with C++*, **MSVC v142** | compiles the CUDA submodules |
| [COLMAP](https://colmap.github.io/) | with CUDA, in the `PATH` | camera poses and sparse point cloud |
| [Miniconda](https://docs.conda.io/en/latest/miniconda.html) (or Anaconda) | any recent | Python environment |

Notes:
- With older CUDA versions, Visual Studio 2022 fails (`unsupported Microsoft Visual Studio version`). With CUDA 12.8 the build also worked when both 2019 and 2022 (17.14) were installed and the 2022 compiler was picked.
- Instead of adding COLMAP to the `PATH`, you can pass its path to the pipeline with `--colmap_executable`.
- Training both passes takes about 40–50 minutes on an RTX 5090.

## 1. Clone the repository

```bat
git clone https://github.com/DebbyX3/EnvMap-GS.git
cd EnvMap-GS
```

The CUDA submodules are already included in `code/submodules`: no `git submodule` command is needed.

## 2. Check CUDA and Visual Studio

The Gaussian Splatting setup follows [this guide for Windows, RTX 50xx and CUDA 12.8](https://github.com/graphdeco-inria/gaussian-splatting/issues/1215).

### 2a. Check that CUDA 12.8 is the active version

```bat
nvcc --version
```

**Expected:** the last lines say `release 12.8`.

**If another version answers**, make 12.8 the default:

1. Open *Start → Edit the system environment variables → Environment Variables*.
2. Under *System variables*, set both `CUDA_PATH` and `CUDA_PATH_V12_8` to:

   ```
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
   ```

3. Still under *System variables*, edit `Path` and move these two entries to the top:

   ```
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\libnvvp
   ```

4. Open a **new** terminal and run `nvcc --version` again.

### 2b. Check the Visual Studio 2019 Build Tools

1. Open the *Visual Studio Installer* (install the [Build Tools 2019](https://visualstudio.microsoft.com/vs/older-downloads/) if it is not there).
2. Click *Modify* on *Visual Studio Build Tools 2019*.
3. Check the workload **Desktop development with C++**.
4. In the right panel, check that **MSVC v142** is selected.

### 2c. Check COLMAP

```bat
colmap -h
```

**Expected:** the COLMAP help. If the command is not found, add the COLMAP folder to the `PATH`, or remember to pass `--colmap_executable "C:/path/to/colmap.exe"` to the pipeline.

## 3. Create the conda environment

A single environment, `envmapgs` (Python 3.10, PyTorch 2.8), runs the whole pipeline: the scripts, Video-Depth-Anything and both Gaussian Splatting passes.

Open a new *Anaconda Prompt* and, from the repository root:

```bat
conda env create -f envs/envmapgs.yml
```

**Expected:** it ends with `conda activate envmapgs` among the suggested commands.

## 4. Compile the Gaussian Splatting submodules

In the same *Anaconda Prompt*, from the repository root:

```bat
conda activate envmapgs
conda install -c anaconda vs2019_win-64
set DISTUTILS_USE_SDK=1
pip install code/submodules/diff-gaussian-rasterization --no-build-isolation
pip install code/submodules/simple-knn --no-build-isolation
pip install code/submodules/fused-ssim --no-build-isolation
```

| Command | What it does |
|---|---|
| `conda install -c anaconda vs2019_win-64` | makes the environment load the Visual Studio compiler when it is activated |
| `set DISTUTILS_USE_SDK=1` | tells the build to use that compiler (this is why the prompt must be `cmd`, not PowerShell) |
| `pip install ... --no-build-isolation` | compiles and installs one CUDA submodule |

Then check that everything imports and that the GPU is visible:

```bat
python -c "import torch, diff_gaussian_rasterization, simple_knn, fused_ssim; print(torch.cuda.is_available())"
```

**Expected:** `True`.

Notes:
- With `envs/envmapgs.yml`, `vs2019_win-64` is usually already installed as a dependency of `cuda-toolkit`: then the `conda install` command changes nothing.
- The submodules are compiled with the system `nvcc` 12.8 (PyTorch finds it through `CUDA_PATH`), not with the `nvcc` 12.4 that `cuda-toolkit` installs in the environment.
- `--no-build-isolation` is needed: without it the build fails with `No module named 'torch'`.
- Keep PyTorch at **2.8** (the version in `envs/envmapgs.yml`): with PyTorch 2.9 and newer the submodules do not compile on Windows (`error C2872: 'std': ambiguous symbol`).
- The `#include <float.h>` fix for `simple-knn` is already applied in `code/submodules`.
- Both passes use the same rasterizer, so this single installation serves both.

## 5. Download the Video-Depth-Anything metric weights

Download [`metric_video_depth_anything_vitl.pth`](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Large/resolve/main/metric_video_depth_anything_vitl.pth) (1.5 GB) and put it here:

```
Video-Depth-Anything/metric_depth/checkpoints/metric_video_depth_anything_vitl.pth
```

Note: `Video-Depth-Anything/get_weights.sh` downloads the *relative*-depth models, which are not the ones used here.

## 6. Optional: compile the 360° rasterizer

Only needed to render a full 360° image of a model with `render_spherical.py` (see [Baking the environment map](environment_map.md#360-rendering)). The pipeline and the environment map of the paper do not use it.

In the same prompt as step 4 (environment active, `DISTUTILS_USE_SDK=1` set):

```bat
pip install code/submodules/diff-gaussian-rasterization-360 --no-build-isolation
```

Check:

```bat
python -c "import diff_gaussian_rasterization, diff_gaussian_rasterization_360; print('ok')"
```

**Expected:** `ok`.

It is a modified copy of [360-diff-gaussian-rasterization](https://github.com/inuex35/360-diff-gaussian-rasterization), with its own package name, so it is installed next to the standard rasterizer without replacing it. The changes are listed in `code/submodules/diff-gaussian-rasterization-360/ENVMAPGS_CHANGES.md`.

---

Next: [run the pipeline on a scene](pipeline.md).
