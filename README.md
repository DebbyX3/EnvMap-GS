# EnvMap-GS: Two-Stage Outdoor Gaussian Reconstruction with Background-to-Environment Map Baking

Official code for the paper:

> **EnvMap-GS: two-stage outdoor Gaussian reconstruction with background-to-environment map baking**
> Deborah Pintani, Ariel Caputo, Noah Lewis, Marc Stamminger, Fabio Pellacini, Andrea Giachetti
> *The Visual Computer*, 42, 416 (2026) - [DOI: 10.1007/s00371-026-04593-w](https://doi.org/10.1007/s00371-026-04593-w) (open access)

> [!NOTE]
> ⭐ Presented at Computer Graphics International 2026 (CGI2026) - Best Presentation Award

EnvMap-GS reconstructs **"inside-out" outdoor captures**: the camera moves inside a small area (the *navigation area*) but looks out at a much larger environment (sky, mountains, distant buildings). Standard 3D Gaussian Splatting fills these scenes with floaters. EnvMap-GS splits the scene by the distance from the center of the navigation area:

- the **background** (farther than `Ri`) is initialized on a geodesic sphere and optimized first, constrained inside a spherical shell between `Ri` and `Ro`
- the **foreground** (closer than `Ri`) is initialized from the COLMAP points and optimized on top of the frozen background.

The background Gaussians can then be **baked into an equirectangular environment map**, which is much cheaper to render (e.g. for VR).

---

## Quick start

You can create a reconstruction starting from your own scene. Each step links to the detailed instructions.

(Full installation guide: [Installation](docs/installation.md))

### 1. Install the requirements

Tested on Windows 11 with an RTX 5090. 

Install:

- [CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-toolkit-archive)
- [Visual Studio 2019 Build Tools](https://visualstudio.microsoft.com/vs/older-downloads/), with *Desktop development with C++* and **MSVC v142**
- [COLMAP](https://colmap.github.io/), added to the `PATH`
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda

How to check each of them: [Installation, step 2](docs/installation.md#2-check-cuda-and-visual-studio)

### 2. Install EnvMap-GS

Open an *Anaconda Prompt* (not PowerShell) and run:

```bat
git clone https://github.com/DebbyX3/EnvMap-GS.git
cd EnvMap-GS

conda env create -f envs/envmapgs.yml
conda activate envmapgs
conda install -c anaconda vs2019_win-64
set DISTUTILS_USE_SDK=1
pip install code/submodules/diff-gaussian-rasterization --no-build-isolation
pip install code/submodules/simple-knn --no-build-isolation
pip install code/submodules/fused-ssim --no-build-isolation
```

Check that it worked:

```bat
python -c "import torch, diff_gaussian_rasterization, simple_knn, fused_ssim; print(torch.cuda.is_available())"
```

**Expected:** `True`. What each command does, and what to do if it fails: [Installation](docs/installation.md).

### 3. Download the depth model

Download [`metric_video_depth_anything_vitl.pth`](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Large/resolve/main/metric_video_depth_anything_vitl.pth) (1.5 GB) and put it here:

```
Video-Depth-Anything/metric_depth/checkpoints/metric_video_depth_anything_vitl.pth
```

### 4. Prepare your images

Create a folder for the scene, with the images in an `all_imgs` subfolder:

```
C:/data/my_scene/
└── all_imgs/
    ├── frame_00001.jpg
    ├── frame_00002.jpg
    └── ...
```

- **What to capture:** walk inside a limited area while looking **outwards**, with a lot of distant background (sky, far buildings, trees).
- **How many images:** the scenes of the paper have 240–600 images. With a few dozen, COLMAP may fail to register most of them.
- **Format:** JPG and PNG are both fine.
- **From a video:** extract 2 frames per second with

  ```bat
  ffmpeg -i video.mp4 -vf fps=2 C:/data/my_scene/all_imgs/frame_%05d.png
  ```
  (assuming you have ffmpeg installed)

More details: [Preparing a scene](docs/pipeline.md#preparing-a-scene).

**Synthetic scene (e.g. Blender) with known camera poses and train/test split?** Skip this step and see [Synthetic scenes with known poses](docs/pipeline.md#synthetic-scenes-with-known-poses): the pipeline uses your poses instead of COLMAP and of the random split.

### 5. Run the pipeline

Open a **new** *Anaconda Prompt* and, from the repository root, **without activating `envmapgs`** (the pipeline activates it by itself for each step; if it was activated in the same prompt, even with a later `conda deactivate`, Windows stops with `The input line is too long`):

```bat
python scripts/automatic_pipeline.py --dataset_base_folder "C:/data/my_scene" --scale_imgs
```

- `--dataset_base_folder` is the scene folder of step 4.
- `--scale_imgs` rescales the images to 1600 px on the longest side. Omit it to keep the original size.
- It runs everything: COLMAP, depth estimation, the two Gaussian Splatting passes and the evaluation. The training alone takes about 40–50 minutes on an RTX 5090.
- **Foreground/Background threshold**
  - The foreground/background threshold `Ri` is chosen automatically. To set it yourself, add `--distance_threshold 40` (a value in meters) or `--distance_threshold interactive` (pick it by clicking on the distance maps): see [Choosing `Ri` and `Ro`](docs/pipeline.md#choosing-ri-and-ro).
- All pipeline options: see [Running the pipeline](docs/pipeline.md)
- Each phase can be skipped to re-run only the later ones: see [Resuming a run](docs/pipeline.md#resuming-a-run).

### 6. Look at the result

The final model, with foreground and background, is:

```
code/GS-secondPass/output/my_scene-shell_from_<Ri>_to_200.0-2ndPass/point_cloud/iteration_30000/point_cloud.ply
```

- It opens in any 3DGS viewer (e.g. the official 3DGS local viewer, or [SuperSplat](https://superspl.at/editor) in the browser (drag and drop the file)).
- The test metrics (SSIM, PSNR, LPIPS) are in `results.json`, in the `...-2ndPass` folder.
- To bake the background into an environment map: [Baking the environment map](docs/environment_map.md).

### 7. Issues?

The pipeline stops at the first failing step and prints which one: see [Troubleshooting](docs/troubleshooting.md).

---

## How it works

`scripts/automatic_pipeline.py` runs four phases:

| Phase | What it does |
|---|---|
| 1. prepare | PNG conversion (when needed), optional rescaling, train/test split (random 80/20, or from two lists), COLMAP, metric depth maps, Distance-from-Center maps |
| 2. thresholds | choice of `Ri`, masked background images, background point cloud on the spherical shell, foreground point cloud |
| 3. gs | first pass (background), then second pass (foreground) |
| 4. eval | registration of the test images, rendering, metrics (SSIM, PSNR, LPIPS) |

For synthetic scenes with known poses, the split, COLMAP and the registration of the test images are replaced by the known poses: see [Synthetic scenes with known poses](docs/pipeline.md#synthetic-scenes-with-known-poses).

Distances are measured in meters from the center of the training cameras. `Ri` separates foreground and background, and is chosen by the heuristic of the paper unless you give it. `Ro` (200 m by default) is the distance beyond which a point is considered at infinity (sky). Each phase can be skipped to re-run only the later ones: see [Resuming a run](docs/pipeline.md#resuming-a-run).

## Documentation

| Page | Read it to |
|---|---|
| [Installation](docs/installation.md) | install step by step, with a check after each step |
| [Running the pipeline](docs/pipeline.md) | prepare a scene, all the pipeline options, run on a synthetic scene with known poses, choose `Ri` and `Ro`, find the outputs, resume a run |
| [Running the steps manually](docs/manual_steps.md) | run or debug a single step, with the exact commands of the pipeline |
| [Baking the environment map](docs/environment_map.md) | turn the background into an equirectangular map, in one command. 360° image, cubemap. extra utilities (Unity export, foreground-only PLY) |
| [Troubleshooting](docs/troubleshooting.md) | fix the known errors |

## Datasets

The paper uses four scenes:

| Scene | Source | `Ri` (m) used in the paper |
|---|---|---|
| *Person* | [Nerfstudio](https://docs.nerf.studio/) | 30 |
| *Plane* | [Nerfstudio](https://docs.nerf.studio/) | 40 |
| *Francis* | [Tanks and Temples](https://www.tanksandtemples.org/) | 20 |
| *Fields* | ours, [Zenodo](https://doi.org/10.5281/zenodo.25067093) | 80 |

`Ro` = 200 m for all of them.

### Fields

*Fields* is the outdoor scene we captured for the paper: [doi.org/10.5281/zenodo.25067093](https://doi.org/10.5281/zenodo.25067093). It contains 602 frames (extracted at 2 FPS) and two text files with the train/test split used in the paper (80/20).

1. Unzip the frames into `C:/data/fields/all_imgs/`.
2. Run the pipeline with the two split files, to reproduce the split of the paper (without them, the pipeline makes a new random split):

   ```bat
   python scripts/automatic_pipeline.py --dataset_base_folder "C:/data/fields" --train_list "<train split file>.txt" --test_list "<test split file>.txt" --scale_imgs --distance_threshold 80
   ```

## License and citation

The Gaussian Splatting code in `code/` derives from the [3DGS code of Inria and MPII](https://github.com/graphdeco-inria/gaussian-splatting) and is released under its license (non-commercial use, see `code/*/LICENSE.md`). Video-Depth-Anything is released under Apache-2.0, but the metric *Large* model weights are under CC-BY-NC-4.0 (see `Video-Depth-Anything/README.md`).

The 360° rasterizer in `code/submodules/diff-gaussian-rasterization-360`, used only by `render_spherical.py`, is a modified copy of [360-diff-gaussian-rasterization](https://github.com/inuex35/360-diff-gaussian-rasterization) by inuex35 (from the [360-gaussian-splatting](https://github.com/inuex35/360-gaussian-splatting) project), under the same Inria license. The changes are listed in its `ENVMAPGS_CHANGES.md`.

The *Fields* dataset is distributed under the license stated on its [Zenodo page](https://doi.org/10.5281/zenodo.25067093).

If you use this code or the *Fields* dataset, please cite:

```bibtex
@article{pintani2026envmapgs,
  title   = {EnvMap-GS: two-stage outdoor Gaussian reconstruction with background-to-environment map baking},
  author  = {Pintani, Deborah and Caputo, Ariel and Lewis, Noah and Stamminger, Marc and Pellacini, Fabio and Giachetti, Andrea},
  journal = {The Visual Computer},
  volume  = {42},
  number  = {416},
  year    = {2026},
  doi     = {10.1007/s00371-026-04593-w}
}
```
