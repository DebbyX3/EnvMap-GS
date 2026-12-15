[← Back to the README](../README.md)

# Baking the environment map

The background Gaussians of the **first pass** are baked into an environment map (paper, Sec. 3.4).

1. [Align the scene with the world axes](#1-align-the-scene-with-the-world-axes)
2. [Bake the map](#2-bake-the-map)
3. [Extra utilities](#extra-utilities)

Run the commands in the activated environment (`conda activate envmapgs`). `<first pass data>` and `<first pass output>` are the folders of the first pass, e.g. `code/GS-firstPass/data/<run>-1stPass` and `code/GS-firstPass/output/<run>-1stPass` (see [Outputs](pipeline.md#outputs)).

## 1. Align the scene with the world axes

The slit-scan renderer uses `+Y` as the vertical axis, but a COLMAP reconstruction has an arbitrary orientation: without this step the horizon comes out tilted or wavy. This script estimates the up direction from the cameras and rotates both the Gaussians and the cameras so that `+Y` is up.

From the repository root:

```bat
python scripts/align_gs_and_cameras_with_world_axis.py --sparse_folder "<first pass data>/sparse/0" --dataset_base_folder "<first pass data>" --ply_path_to_align "<first pass output>/point_cloud/iteration_30000/point_cloud.ply"
```

It writes:
- `<first pass output>/point_cloud/iteration_30000/point_cloud_aligned_to_world_axis.ply`, the rotated Gaussians;
- `<first pass data>/sparse_aligned_world/0/` (`images.bin`, `cameras.bin`), the rotated cameras;
- the rotated `cameras.json` and the Unity versions, next to the PLY (not needed here).

The baking scripts load a model and a dataset with the standard 3DGS layout. Put the aligned files in two new folders:

```
<aligned data>/
├── images/                      # copy of <first pass data>/images
└── sparse/0/
    ├── cameras.bin              # from <first pass data>/sparse_aligned_world/0
    ├── images.bin               # from <first pass data>/sparse_aligned_world/0
    └── points3D.ply             # copy of <first pass data>/sparse/0/points3D.ply (only needed to load the scene)

<aligned model>/
└── point_cloud/iteration_30000/
    └── point_cloud.ply          # point_cloud_aligned_to_world_axis.ply, renamed
```

Note: the rotation does not rotate the spherical harmonics, which is one more reason to bake with degree 0 (the default below).

## 2. Bake the map

Run both steps from `code/GS-firstPass`:

```bat
cd code/GS-firstPass
```

### 2a. Cylindrical slit-scan rendering

```bat
python create_cylMap_v5.py -m "<aligned model>" -s "<aligned data>" --iteration 30000 --resolution 4096
```

- A camera at the scene center renders one column per horizontal angle, with a vertical field of view of 120°.
- Spherical harmonics are reduced to degree 0, so that no view-dependent effect is baked in.
- The map (`2 × resolution` by `resolution` pixels, 8192 × 4096 by default) is written to `<aligned model>/output_cylindrical/`.
- The camera is placed at the average of the camera centers; use `--scene_center X Y Z` to move it.

### 2b. Conversion to equirectangular

```bat
python convert_cylindrical_to_equirect.py --input_map "<aligned model>/output_cylindrical/env_map_slitscan_fov-120.0_sh-0.png" --output_map "envmap_equirect.png" --fov_y 120
```

`--fov_y` must match the field of view used in step 2a.

### Notes

- The poles, outside the 120° field of view, stay black. In the paper they were filled with generative inpainting (Stable Diffusion through the [Krita AI Diffusion](https://github.com/Acly/krita-ai-diffusion) plugin, prompt "realistic sky"), a manual and optional step.
- `code/GS-firstPass/create_cubemap.py` renders a cubemap instead (`-m`, `-s`, `-r`, `-c`, see `--help`).

## Extra utilities

These scripts are not used by `automatic_pipeline.py`. Run them from the repository root.

### Keep only the foreground Gaussians

`scripts/remove_env_gs_from_2nd_pass.py` writes a PLY with only the foreground Gaussians of the second pass, to combine with an environment map:

```bat
python scripts/remove_env_gs_from_2nd_pass.py --second_pass_ply "<second pass output>/point_cloud/iteration_30000/point_cloud.ply" --first_pass_ply "<first pass output>/point_cloud/iteration_30000/point_cloud.ply" --output_ply "foreground_only.ply"
```

### Export for Unity

`scripts/align_gs_and_cameras_with_world_axis.py`: besides the alignment needed for the environment map (see [above](#1-align-the-scene-with-the-world-axes)), it exports the aligned model and cameras for the [Unity Gaussian Splatting plugin](https://github.com/aras-p/UnityGaussianSplatting), used for the VR demo of the paper. It works on any model, e.g. the second pass one. See `--help`.

### 360° rendering

`scripts/360-gs-scripts/render_spherical_ply.py` renders an equirectangular image directly from a PLY. It imports `render_spherical` from an external 360° Gaussian Splatting codebase, which is not included here, so it only runs from inside that codebase.

### Background initialization at the measured depth

`scripts/generate_geodesic_points_faster_depth.py` is a variant of the background initialization that places the points at their measured depth instead of a random radius in the shell. It did not improve convergence (paper, Sec. 3.2.1) and is kept for reference.
