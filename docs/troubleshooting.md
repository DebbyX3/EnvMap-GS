[← Back to the README](../README.md)

# Troubleshooting

The pipeline stops at the first failing step and prints which one. Look for the error message in the tables below.

## Installation

| Problem | Solution |
|---|---|
| `nvcc --version` does not say `release 12.8` | make CUDA 12.8 the default, see [Installation, step 2a](installation.md#2a-check-that-cuda-128-is-the-active-version) |
| `unsupported Microsoft Visual Studio version` while compiling the submodules | install the Visual Studio 2019 Build Tools with MSVC v142, see [Installation, step 2b](installation.md#2b-check-the-visual-studio-2019-build-tools) |
| `No module named 'torch'` while compiling the submodules | add `--no-build-isolation` to `pip install` |
| `error C2872: 'std': ambiguous symbol` while compiling the submodules | PyTorch is 2.9 or newer: keep the 2.8 of `envs/envmapgs.yml` |
| `Unknown CUDA arch (10.3) or GPU not supported` while compiling the submodules | run this before `pip install` (RTX 50xx):<br>`set TORCH_CUDA_ARCH_LIST=12.0` |
| `no kernel image is available for execution on the device` | the submodules were compiled with a CUDA version that does not support your GPU: recompile them with CUDA 12.8 |

## Running the pipeline

| Problem | Solution |
|---|---|
| `'conda' not found` | run the pipeline from a shell where conda is initialized (e.g. *Anaconda Prompt*) |
| `Cannot run the pipeline from this prompt`, or `The input line is too long` followed by `conda run ... failed` | `envmapgs` is active in the prompt, or was activated earlier in it (`conda deactivate` does not remove the Visual Studio variables it adds). Open a new *Anaconda Prompt*, do not activate any environment, and run the same command. See [Running the pipeline](pipeline.md#running-the-pipeline) |
| `No images found in '.../all_imgs'` | put the images in the `all_imgs` subfolder of the scene folder, see [Preparing a scene](pipeline.md#preparing-a-scene) |
| COLMAP fails or is not found | check `colmap -h`, or pass `--colmap_executable "C:/path/to/colmap.exe"` |
| COLMAP registers only a few images | use more images, with more overlap between consecutive ones (the scenes of the paper have 240–600 images) |
| `FileNotFoundError: ./checkpoints/metric_video_depth_anything_vitl.pth` | download the metric weights, see [Installation, step 5](installation.md#5-download-the-video-depth-anything-metric-weights) |
| `ModuleNotFoundError: No module named 'triton'` during the depth estimation | harmless xformers warning (Triton is not available on Windows): the depth maps are computed anyway |
| `already contains images` during the split | a split already exists: delete `<scene>/train/input` and `<scene>/test` to make a new one, or skip phase 1 with `--skip_prepare_dataset` |
| `OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll already initialized` | run this before training:<br>`set KMP_DUPLICATE_LIB_OK=TRUE`<br>or, to make it permanent:<br>`conda env config vars set KMP_DUPLICATE_LIB_OK=TRUE -n envmapgs` |
| `First pass checkpoint not found` in the second pass | pass `--first_pass_checkpoint <first pass output>/gaussians_params_first_pass.pt` |
| Many `Error: image '...' not found. Not blocking, but this image will be skipped` while rendering the test images | normal: the evaluation model contains the training and the test cameras, but only the test images are rendered. There is one message per training image, and the metrics are not affected |
| `Cannot find the shell parameters` when resuming | run phase 2 again, or pass the values by hand (see [Resuming a run](pipeline.md#resuming-a-run)) |
| `ModuleNotFoundError: No module named 'diff_gaussian_rasterization_360'` in `render_spherical.py` or `bake_environment_map.py --spherical` | compile the optional 360° rasterizer, see [Installation, step 6](installation.md#6-optional-compile-the-360-rasterizer) |
