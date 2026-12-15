[← Back to the README](../README.md)

# Baking the environment map

The background Gaussians of the **first pass** are baked into an equirectangular environment map (paper, Sec. 3.4).

1. [In one command](#1-in-one-command)
2. [Step by step](#2-step-by-step)
3. [Outputs](#3-outputs)
4. [Other renders: 360° image and cubemap](#4-other-renders-360-image-and-cubemap)
5. [Extra utilities](#extra-utilities)

Run the commands from the repository root, in the activated environment:

```bat
conda activate envmapgs
```

`<first pass output>` is the output folder of the first pass, e.g. `code/GS-firstPass/output/my_scene-shell_from_<Ri>_to_<Ro>-1stPass` (see [Outputs](pipeline.md#outputs)).

## 1. In one command

```bat
python scripts/bake_environment_map.py -m "<first pass output>"
```

It aligns the model with the world axes, renders the cylindrical slit-scan map and converts it to equirectangular: steps 2a, 2b and 2c below. The result is `<first pass output>/envmap/equirect_fov-120_sh-0.png` (8192 × 4096).

| Option | Meaning |
|---|---|
| `-s "<first pass data>"` | the first pass data folder, which contains the cameras (`sparse/0`). Not needed: it is read from `<first pass output>/cfg_args` |
| `--resolution 4096` | map height; the width is twice this value |
| `--fov_y 120` | vertical field of view of the slit-scan camera, in degrees |
| `--sh_degree 0` | spherical harmonics degree used for baking (0 = no view-dependent effects) |
| `--scene_center X Y Z` | position of the camera; default: the average of the camera centers |
| `--spherical` | also render a full 360° image (see [below](#360-rendering)) |
| `--cubemap` | also render a cubemap (see [below](#cubemap)) |
| `--realign` | align again, even if `aligned_to_world_axis/` already exists |

## 2. Step by step

The same steps, one script each, e.g. to change the options of a single step.

### 2a. Align the scene with the world axes

The slit-scan renderer uses `+Y` as the vertical axis, but a COLMAP reconstruction has an arbitrary orientation: without this step the horizon comes out tilted or wavy. This script estimates the vertical direction from the cameras and rotates both the Gaussians and the cameras accordingly.

```bat
python scripts/align_gs_and_cameras_with_world_axis.py --sparse_folder "<first pass data>/sparse/0" --ply_path_to_align "<first pass output>/point_cloud/iteration_30000/point_cloud.ply"
```

- `--sparse_folder`: the COLMAP cameras used to train the first pass.
- `--ply_path_to_align`: the trained model.
- Everything is written to `<first pass output>/aligned_to_world_axis/` (see [Outputs](#3-outputs)). `--output_folder` writes it somewhere else.

Note: the rotation does not rotate the spherical harmonics, which is one more reason to bake with degree 0 (the default).

### 2b. Cylindrical slit-scan rendering

```bat
python code/GS-firstPass/create_cylMap_v5.py -m "<first pass output>"
```

- It reads the aligned model in `aligned_to_world_axis/`.
- A camera at the scene center renders one column per horizontal angle, with a vertical field of view of 120° (`--fov_y`).
- Spherical harmonics are reduced to degree 0 (`--sh_degree`), so that no view-dependent effect is baked in.
- The map is `2 × resolution` by `resolution` pixels, 8192 × 4096 by default (`--resolution`).
- The camera is placed at the average of the camera centers; use `--scene_center X Y Z` to move it.
- It writes `<first pass output>/envmap/cylindrical_fov-120_sh-0.png`.

### 2c. Conversion to equirectangular

```bat
python code/GS-firstPass/convert_cylindrical_to_equirect.py --input_map "<first pass output>/envmap/cylindrical_fov-120_sh-0.png" --fov_y 120
```

- `--fov_y` must match the field of view used in step 2b.
- It writes `<first pass output>/envmap/equirect_fov-120_sh-0.png`, next to the input map. `--output_map` writes it somewhere else.

### Notes

- The poles, outside the 120° field of view, stay black. In the paper they were filled with generative inpainting (Stable Diffusion through the [Krita AI Diffusion](https://github.com/Acly/krita-ai-diffusion) plugin, prompt "realistic sky"), a manual and optional step.
- The scripts of steps 2b, 2c and 4 also work on a model that is not in the standard layout: `--ply` and `--cameras_json` (or `--scene_center`) replace `-m`, and `--output_folder` sets where the results go. See `--help`.

## 3. Outputs

```
<first pass output>/
├── point_cloud/iteration_30000/point_cloud.ply   # the trained first pass model (unchanged)
├── aligned_to_world_axis/                       # step 2a
│   ├── point_cloud.ply                          # the Gaussians, rotated so that +Y is up
│   ├── cameras.json                             # the cameras, rotated (3DGS format)
│   ├── sparse/0/images.bin, cameras.bin         # the cameras, rotated (COLMAP format)
│   ├── unity/point_cloud.ply, cameras.json      # the same, for Unity (see Extra utilities)
│   └── align_log_<date>.txt                     # log of the alignment
└── envmap/
    ├── cylindrical_fov-120_sh-0.png             # step 2b
    ├── equirect_fov-120_sh-0.png                # step 2c: the environment map
    ├── spherical_sh-0.png                       # optional, 360° rendering
    └── cubemap/                                 # optional, cubemap faces and cubemap_cross.png
```

## 4. Other renders: 360° image and cubemap

These are not the method of the paper, but they use the same aligned model and write to the same `envmap/` folder. Both are also run by `bake_environment_map.py` with `--spherical` and `--cubemap`.

### 360° rendering

`render_spherical.py` renders a full equirectangular image of the model in a single pass. Unlike the slit-scan map it covers the poles too. It needs the 360° rasterizer, an optional part of the installation: [Installation, step 6](installation.md#6-optional-compile-the-360-rasterizer).

```bat
python code/GS-firstPass/render_spherical.py -m "<first pass output>"
```

- It writes `<first pass output>/envmap/spherical_sh-0.png`, 8192 × 4096 (`--width`).
- Same orientation as `equirect_fov-120_sh-0.png`: the two images can be compared pixel by pixel.
- `--sh_degree` (default 0), `--scene_center`, `--scale_modifier` (scales every Gaussian) and `--white_background` work as in the other scripts.

### Cubemap

```bat
python code/GS-firstPass/create_cubemap.py -m "<first pass output>"
```

- It writes the six faces (`px`, `nx`, `py`, `ny`, `pz`, `nz`) and their cross layout `cubemap_cross.png` to `<first pass output>/envmap/cubemap/`.
- Each face is 2048 × 2048 (`-r`); spherical harmonics degree 0 by default (`--sh_degree`).

## Extra utilities

These scripts are not used by `automatic_pipeline.py`.

### Keep only the foreground Gaussians

`scripts/remove_env_gs_from_2nd_pass.py` writes a PLY with only the foreground Gaussians of the second pass, to combine with an environment map:

```bat
python scripts/remove_env_gs_from_2nd_pass.py --second_pass_ply "<second pass output>/point_cloud/iteration_30000/point_cloud.ply" --first_pass_ply "<first pass output>/point_cloud/iteration_30000/point_cloud.ply"
```

It writes `point_cloud_foreground_only.ply` next to the second pass PLY (`--output_ply` writes it somewhere else).

### Export for Unity

`scripts/align_gs_and_cameras_with_world_axis.py` (step 2a) also exports the aligned model and cameras for the [Unity Gaussian Splatting plugin](https://github.com/aras-p/UnityGaussianSplatting), used for the VR demo of the paper, in `aligned_to_world_axis/unity/`. It works on any model, e.g. the second pass one: with `--ply_path_to_align "<second pass output>/point_cloud/iteration_30000/point_cloud.ply"` it writes to `<second pass output>/aligned_to_world_axis/`.

### Background initialization at the measured depth

`scripts/generate_geodesic_points_faster_depth.py` is a variant of the background initialization that places the points at their measured depth instead of a random radius in the shell. It did not improve convergence (paper, Sec. 3.2.1) and is kept for reference.
