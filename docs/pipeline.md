[← Back to the README](../README.md)

# Running the pipeline

1. [Preparing a scene](#preparing-a-scene)
2. [Running the pipeline](#running-the-pipeline)
3. [Synthetic scenes with known poses](#synthetic-scenes-with-known-poses)
4. [Choosing `Ri` and `Ro`](#choosing-ri-and-ro)
5. [Outputs](#outputs)
6. [Resuming a run](#resuming-a-run)
7. [Repository structure](#repository-structure)

To run each step by hand instead, see [Running the steps manually](manual_steps.md).

## Preparing a scene

Create a folder for the scene, with the input images in an `all_imgs` subfolder:

```
my_scene/
└── all_imgs/
    ├── frame_00001.jpg
    ├── frame_00002.jpg
    └── ...
```

Everything else is created inside `my_scene/` by the pipeline.

- **What to capture.** An **inside-out capture**: the camera moves inside a limited area and looks outwards, with a large part of distant background (sky, far buildings, trees).
- **How many images.** The scenes of the paper have 240–600 images. With a few dozen, COLMAP may register only some of them.
- **Format.** JPG, PNG and the other common formats are fine: the pipeline converts them to PNG when needed (the masked images of the first pass need an alpha channel).
- **From a video.** Extract the frames with e.g. `ffmpeg`, 2 frames per second:

  ```bat
  ffmpeg -i video.mp4 -vf fps=2 my_scene/all_imgs/frame_%05d.png
  ```

- To try the method on the scenes of the paper, see [Datasets](../README.md#datasets).
- For a synthetic scene whose camera poses are already known (e.g. rendered in Blender), see [Synthetic scenes with known poses](#synthetic-scenes-with-known-poses) instead: no `all_imgs/` is needed.

## Running the pipeline

`scripts/automatic_pipeline.py` runs everything, in four phases:

| Phase | What it does |
|---|---|
| 1. prepare | PNG conversion (when needed), optional rescaling, train/test split (random 80/20, or from two lists), COLMAP, metric depth maps, Distance-from-Center maps |
| 2. thresholds | choice of `Ri`, masked background images, background point cloud on the spherical shell, foreground point cloud |
| 3. gs | first pass (background), then second pass (foreground) |
| 4. eval | registration of the test images, rendering, metrics (SSIM, PSNR, LPIPS) |

The split can be skipped when it is already done ([Images already split](#images-already-split)). For a synthetic scene with known poses, the split, COLMAP and the registration of the test images are all replaced by the known poses ([Synthetic scenes with known poses](#synthetic-scenes-with-known-poses)).

Run it from the repository root. The script itself only needs Python ≥ 3.8, plus `conda` and `colmap` in the `PATH`: the pipeline activates the `envmapgs` environment by itself and runs each step in it.

**Use a new prompt where `envmapgs` was never activated** (e.g. a new *Anaconda Prompt*, which starts in `base`). Activating `envmapgs` runs the Visual Studio scripts, which make `PATH`, `INCLUDE` and `LIB` much longer, and `conda deactivate` does not shorten them again. Since the pipeline activates the environment once more, Windows would then go over its command line limit and stop with `The input line is too long`. The pipeline checks this at start and stops at once with an explanation.

### Run everything

```bat
python scripts/automatic_pipeline.py --dataset_base_folder "C:/data/my_scene" --scale_imgs
```

`Ri` is chosen with the heuristic of the paper, `Ro` is 200 m.

### Check `Ri` before training

1. Prepare the dataset only:

   ```bat
   python scripts/automatic_pipeline.py --dataset_base_folder "C:/data/my_scene" --scale_imgs --skip_change_thresholds --skip_gs --skip_eval
   ```

   It prints the `Ri` suggested by the heuristic, and saves the histogram it comes from in `<scene>/train/dfc_histogram_heuristic.png`.

2. Run the rest. Pick **one** of these commands:

   ```bat
   python scripts/automatic_pipeline.py --dataset_base_folder "C:/data/my_scene" --skip_prepare_dataset
   ```

   keeps the `Ri` of the heuristic;

   ```bat
   python scripts/automatic_pipeline.py --dataset_base_folder "C:/data/my_scene" --skip_prepare_dataset --distance_threshold 40
   ```

   uses your value (here 40 m);

   ```bat
   python scripts/automatic_pipeline.py --dataset_base_folder "C:/data/my_scene" --skip_prepare_dataset --distance_threshold interactive
   ```

   opens a window where you pick `Ri` by clicking on the distance maps (see [Choosing `Ri` and `Ro`](#choosing-ri-and-ro)).

### Arguments

The main ones (run with `--help` for all of them):

| Argument | Meaning |
|---|---|
| `--dataset_base_folder` | scene folder, containing `all_imgs/` |
| `--scale_imgs` | rescale to 1600 px on the longest side (`all_imgs_scaled/`); omit to keep the original size |
| `--convert_in_png` | convert the images to PNG (`all_imgs_png/`). Done anyway when `all_imgs/` contains images that are not PNG |
| `--distance_threshold` | `Ri`, foreground/background threshold: a value in meters, `auto` (default, heuristic of the paper) or `interactive` (pick it by clicking on the distance maps) |
| `--infinity_threshold` | `Ro`, distance in meters beyond which points go on the outer sphere (default 200, as for all the scenes of the paper) |
| `--iterations` | iterations of each Gaussian Splatting pass (default 30000) |
| `--seed` | seed of the random train/test split, for reproducibility |
| `--train_list`, `--test_list` | text files with the names of the train and test images (one per line), to use a given split instead of the random one. Names are matched without extension, so the lists still work after the conversion to PNG |
| `--colmap_executable` | path to COLMAP, if it is not in the `PATH` |
| `--skip_split` | the images are already split in `train/input` and `test`: skips the PNG conversion and the split, see [Images already split](#images-already-split) |
| `--colmap_train_folder` | existing COLMAP dataset for training (e.g. a synthetic scene): skips the split and COLMAP, see [Synthetic scenes with known poses](#synthetic-scenes-with-known-poses) |
| `--test_folder` | test images with known poses, used instead of registering the test images with COLMAP, see [Synthetic scenes with known poses](#synthetic-scenes-with-known-poses) |
| `--conda_env` | name of the conda environment, if different from `envmapgs` (`--conda_3DGS_VR`, `--conda_video_depth_anything`, `--conda_gs` run a part in a different environment) |

The code folders default to the ones in this repository; they can be changed with `--scripts_folder`, `--video_depth_anything_metric_folder`, `--gs_first_pass_folder`, `--gs_second_pass_folder`.

### Images already split

If the train/test split is already done, put the training images in `<scene>/train/input` and the test images in `<scene>/test`, as PNG, and add `--skip_split`. The PNG conversion and the split are skipped; COLMAP still runs on the training images, and the test images are registered with COLMAP in phase 4, as usual.

For a synthetic scene whose camera poses are already known, see [Synthetic scenes with known poses](#synthetic-scenes-with-known-poses).

The pipeline never waits for keyboard input (only `--distance_threshold interactive` opens a window, see below) and stops at the first failing step, printing which one: see [Troubleshooting](troubleshooting.md).

## Synthetic scenes with known poses

In a synthetic scene (e.g. rendered in Blender) the poses of all the cameras are known exactly, and the train/test split is decided when rendering, e.g. one camera path for training and another one for testing. The pipeline can then skip the split, COLMAP and the registration of the test images, and use the known poses instead.

### What to prepare

Two folders, one for training and one for testing:

```
train_colmap/          # training set: --colmap_train_folder
├── images/            # training images
└── sparse/0/          # COLMAP model WITH 3D points: cameras, images, points3D (.bin or .txt)

test_capture/          # test set: --test_folder
├── images/            # test images
├── cameras.txt        # COLMAP model of the test cameras (.txt or .bin),
└── images.txt         # here or in sparse/0/; no 3D points needed
```

Both must satisfy these requirements:

- **Same reference frame.** Train and test poses must be in the same coordinates, e.g. both exported from the same Blender scene. Do not rescale or realign one of the two.
- **Undistorted cameras.** `PINHOLE` or `SIMPLE_PINHOLE` (Blender renders have no distortion).
- **PNG images.** The masked background images need an alpha channel.
- **3D points in the training model.** They are used by the `Ri` heuristic and as the foreground point cloud. The test model needs none.

Test images may have the same names as the training ones: they are kept in separate folders.

### Getting the 3D points of the training set

If the training model has the poses but no 3D points (e.g. an empty `points3D.txt` written by the Blender export), triangulate them with COLMAP, keeping the known poses fixed. Start from a folder with `images/`, `cameras.txt`, `images.txt` and `points3D.txt` (it can be empty), and run, inside it:

```bat
mkdir sparse\0
colmap feature_extractor --database_path database.db --image_path images --ImageReader.single_camera 1 --ImageReader.camera_model PINHOLE --ImageReader.camera_params "<fx>,<fy>,<cx>,<cy>"
colmap exhaustive_matcher --database_path database.db
colmap point_triangulator --database_path database.db --image_path images --input_path . --output_path sparse/0
```

`<fx>,<fy>,<cx>,<cy>` are the intrinsics in `cameras.txt`. `point_triangulator` only adds the 3D points: the poses in `sparse/0` are the ones of `images.txt`. The folder, with `images/` and `sparse/0/`, can then be passed as `--colmap_train_folder`.

### Running the pipeline

```bat
python scripts/automatic_pipeline.py --dataset_base_folder "C:/data/synthetic_run" --colmap_train_folder "C:/data/synthetic_scene/train_colmap" --test_folder "C:/data/synthetic_scene/test_capture"
```

- `--dataset_base_folder` is a new folder, where the pipeline writes everything: no `all_imgs/` is needed, and the two input folders are not modified.
- `Ri`, `Ro`, `--iterations` and the other options work as usual.
- `--seed`, `--train_list`, `--test_list`, `--scale_imgs`, `--convert_in_png` and `--skip_split` refer to the split, so the pipeline refuses them with `--colmap_train_folder`.

Compared to a normal run, only phases 1 and 4 change:

| Phase | What happens |
|---|---|
| 1. prepare | `train_colmap` is copied to `<scene>/train` (`images/` and `sparse/0/`; a text model is converted to binary). No split, no COLMAP. Depth maps and Distance-from-Center maps as usual |
| 2. thresholds | unchanged |
| 3. gs | unchanged |
| 4. eval | no COLMAP registration: `scripts/add_test_images_with_known_poses.py` writes the test images and their known poses to `<scene>/register_test_in_train`. Rendering and metrics as usual |

Pass both options together. With `--colmap_train_folder` alone, phase 4 would register `<scene>/test` with COLMAP, which needs a test folder and the files of a COLMAP run that does not exist here: in that case add `--skip_eval`.

### Resuming a synthetic run

Phase 1 copies the training set again every time, and recomputes the depth maps. To re-run only the later phases, drop `--colmap_train_folder` and add `--skip_prepare_dataset`. Keep `--test_folder` for the evaluation.

Another `Ri` on the same prepared dataset:

```bat
python scripts/automatic_pipeline.py --dataset_base_folder "C:/data/synthetic_run" --skip_prepare_dataset --distance_threshold 60 --test_folder "C:/data/synthetic_scene/test_capture"
```

Only the evaluation of a model already trained with `Ri` = 50 m (e.g. on another test set):

```bat
python scripts/automatic_pipeline.py --dataset_base_folder "C:/data/synthetic_run" --skip_prepare_dataset --skip_change_thresholds --skip_gs --distance_threshold 50 --test_folder "C:/data/synthetic_scene/test_capture"
```

## Choosing `Ri` and `Ro`

Distances are measured from the **scene center** `O`, the barycenter of the training cameras, using the metric depth maps: `Ri` and `Ro` are in **meters**.

### `Ri` (`--distance_threshold`)

`Ri` separates the foreground (closer than `Ri`) from the background. It should enclose the navigation area and the nearby objects that need parallax. Beyond about 20 m the choice has little effect on the metrics (paper, Fig. 9), but everything closer than `Ri` is reconstructed as foreground.

There are three ways to set it:

| Value | What happens |
|---|---|
| `auto` (default) | the heuristic of the paper (Sec. 3.1.2), see below |
| a number, e.g. `40` | that value in meters, instead of the heuristic |
| `interactive` | a window where you pick `Ri` on the distance maps, see below |

The pipeline prints the `Ri` it used. Pass that value with `--distance_threshold` when resuming the same run later, so that the heuristic is not computed again.

**The heuristic.** Every COLMAP point is projected in every training image and the Distance-from-Center map is read at the projected pixel. These distances go in a histogram with 10 m bins, and `Ri` is the start of the first bin holding less than 2.5% of them. The histogram is saved in `<scene>/train/dfc_histogram_heuristic.png`.

It gives back the values of the paper for *Person* (30), *Fields* (80) and *Francis* (20). For *Plane* it gives 20; the paper used 40, which gives slightly better metrics (supplementary material, Table 2). Like any heuristic it can fail: check the histogram, or use the interactive mode, when the scene is unusual.

**The interactive window.** It shows a training image and its Distance-from-Center map, starting from the value of the heuristic. The foreground (closer than `Ri`) is shown in red.

| Action | Effect |
|---|---|
| move the mouse on the map | shows the distance under the cursor |
| click on a pixel (image or map) | uses its distance as `Ri` |
| type a value in the box, then Enter | uses that value as `Ri` |
| left/right arrow keys | previous/next image |
| close the window, or press *Use this Ri* | confirms `Ri` and goes on |

The same script can also be run alone, outside the pipeline, after phase 1:

```bat
conda activate envmapgs
python scripts/choose_threshold.py --sparse_folder "C:/data/my_scene/train/sparse/0" --distances_folder "C:/data/my_scene/train/video-depth-anything-metric/original_from_img_seq/fromSceneCenter/distances" --images_folder "C:/data/my_scene/train/images" --mode interactive
```

Add `--initial_threshold 40` to open the window at once from that value, without computing the heuristic.

### `Ro` (`--infinity_threshold`)

`Ro` is the distance beyond which a point is considered "at infinity" (sky, mountains): those points are placed exactly on the outer sphere. The default is **200 m**, the value used for all the scenes of the paper.

### From meters to COLMAP units

The shell lives in COLMAP units, which are not metric. Its outer radius is 10 times the distance of the farthest camera from `O` (`--radius_mult` in `generate_geodesic_points_faster_on_shell.py`), and `Ri` is mapped to the inner radius `outer radius × Ri / Ro` (the *scaled inner radius*).

## Outputs

```
my_scene/
├── all_imgs/  all_imgs_png/  all_imgs_scaled/     # input and converted images
├── test/                                          # 20% test images
├── train/
│   ├── input/                                     # 80% training images (COLMAP input)
│   ├── images/  sparse/0/  distorted/             # undistorted images and COLMAP model
│   ├── video-depth-anything-metric/original_from_img_seq/
│   │   ├── images_depths_npz/                     # metric depth maps
│   │   └── fromSceneCenter/
│   │       ├── distances/                         # Distance-from-Center maps
│   │       └── distances_threshold_<Ri>/          # masked background images (first pass input)
│   ├── dfc_histogram_heuristic.png                # histogram of the Ri heuristic
│   ├── points3D_7subd-<R>radius-donut_between_<Ri>_and_<Ro>.ply   # background point cloud
│   ├── points3d_in_threshold_<Ri>.ply             # foreground point cloud
│   ├── dataset_info_donut_random_from_<Ri>_to_<Ro>.txt            # log of the shell generation
│   └── envmapgs_values_from_<Ri>_to_<Ro>.json     # scene center and radii, used to resume
└── register_test_in_train/                        # test images registered in the training model (or with their known poses, --test_folder)

code/GS-firstPass/data/my_scene-shell_from_<Ri>_to_<Ro>-1stPass/    # first pass dataset
code/GS-firstPass/output/my_scene-shell_from_<Ri>_to_<Ro>-1stPass/  # first pass model + gaussians_params_first_pass.pt
code/GS-secondPass/data/my_scene-shell_from_<Ri>_to_<Ro>-2ndPass/   # second pass dataset
code/GS-secondPass/output/my_scene-shell_from_<Ri>_to_<Ro>-2ndPass/ # final model, renders and results.json
```

The **final model** is:

```
code/GS-secondPass/output/<run>-2ndPass/point_cloud/iteration_<N>/point_cloud.ply
```

It contains both foreground and background Gaussians and opens in any standard 3DGS viewer. The metrics of the test set are in `results.json` and `per_view.json` in the same `<run>-2ndPass` folder. The rendered test images, with the matching photos, are in `<run>-2ndPass/train/ours_<N>/renders` and `gt`, named as the original photos (e.g. `00003.png`), like the keys of `per_view.json`. They are in `train/` because the test images are first registered in the training COLMAP model, and `render.py` loads them as a training set: the `test/` folder stays empty. Only the test images are rendered and evaluated.

To bake the background into an environment map, see [Baking the environment map](environment_map.md). The results go to two new subfolders of the first pass output: `aligned_to_world_axis/` and `envmap/`.

## Resuming a run

Each phase can be skipped, to re-run only the later ones:

| Flag | Skips |
|---|---|
| `--skip_prepare_dataset` | phase 1 |
| `--skip_change_thresholds` | phase 2 |
| `--skip_gs` | phase 3 |
| `--skip_eval` | phase 4 |
| `--skip_registration_in_train` | only the registration of the test images in phase 4 (`--registration_folder` to use another folder) |

For a synthetic scene run with `--colmap_train_folder` and `--test_folder`, see [Resuming a synthetic run](#resuming-a-synthetic-run).

### Try another `Ri` on an already prepared dataset

```bat
python scripts/automatic_pipeline.py --dataset_base_folder "C:/data/my_scene" --skip_prepare_dataset --distance_threshold 60
```

### Only evaluate an already trained model

```bat
python scripts/automatic_pipeline.py --dataset_base_folder "C:/data/my_scene" --skip_prepare_dataset --skip_change_thresholds --skip_gs --distance_threshold 40
```

### How the values are found again

Phase 2 saves the shell parameters in `train/envmapgs_values_from_<Ri>_to_<Ro>.json`, and phase 3 reads them from there. Pass the same `--distance_threshold` and `--infinity_threshold` to pick the right file (with the default `auto`, the heuristic is computed again and gives the same `Ri`).

- Runs made before this file existed are also resumed, by reading the same values from the `dataset_info_donut_random_from_<Ri>_to_<Ro>.txt` log.
- Every value can also be given by hand with `--geodetic_points_filename`, `--center_of_scene`, `--sphere_radius`, `--scaled_inner_radius`.

## Repository structure

```
.
├── scripts/                                    # pre/post-processing
│   ├── automatic_pipeline.py                   # runs the whole pipeline
│   ├── bake_environment_map.py                 # environment map of a first pass model, in one command
│   ├── convert_imgs_to_png.py                  # images -> PNG (done when the inputs are not PNG)
│   ├── scale_imgs_to_1600.py                   # optional: longest side -> 1600 px
│   ├── split_train_test.py                     # train/test split: random 80/20, or from two lists of file names
│   ├── convertDeborah.py                       # COLMAP reconstruction (from the 3DGS converter, with outlier filtering)
│   ├── camera_depth_to_scene_center_distance.py# Distance-from-Center (DFC) maps
│   ├── choose_threshold.py                     # Ri: heuristic of the paper, or picked by clicking on the DFC maps
│   ├── create_masked_background_images.py      # masked background images (DFC >= Ri)
│   ├── generate_geodesic_points_faster_on_shell.py # background point cloud on the spherical shell
│   ├── generate_geodesic_points_faster_depth.py    # variant placing points at their depth (not used, see paper Sec. 3.2.1)
│   ├── keep_only_3Dpoints_using_depth_threshold.py # foreground point cloud (DFC < Ri)
│   ├── register_new_images_colmap.py           # registers the test images in the training COLMAP model
│   ├── add_test_images_with_known_poses.py     # evaluation folder from test images with known poses (e.g. Blender)
│   ├── align_gs_and_cameras_with_world_axis.py # aligns a model and its cameras to the world axes (and exports for Unity)
│   ├── remove_env_gs_from_2nd_pass.py          # keeps only the foreground Gaussians of a second pass model
│   └── utils/read_write_model.py               # COLMAP I/O
├── code/
│   ├── GS-firstPass/                           # 3DGS fork for the background pass (+ rendering, metrics, env map scripts)
│   ├── GS-secondPass/                          # 3DGS fork for the foreground pass
│   └── submodules/                             # CUDA rasterizer, simple-knn, fused-ssim (shared by both passes), optional 360° rasterizer
├── Video-Depth-Anything/                       # metric depth estimation (third-party, with run_on_img_sequence.py added)
├── docs/                                       # this documentation
└── envs/envmapgs.yml                           # conda environment
```

Both `code/GS-*` folders are forks of the [official 3DGS code](https://github.com/graphdeco-inria/gaussian-splatting). They add the arguments `--scene_center`, `--background_radius`, `--scaled_inner_radius` (first pass) and `--first_pass_checkpoint` (second pass), the shell and planarity losses and the custom pruning described in the paper.

The extra utilities are described in [Baking the environment map](environment_map.md#extra-utilities).
