[← Back to the README](../README.md)

# Running the steps manually

These are the commands that [`automatic_pipeline.py`](pipeline.md) runs, in order. Use them to run or debug a single step.

Placeholders:

| Placeholder | Meaning |
|---|---|
| `<scene>` | the scene folder |
| `<Ri>`, `<Ro>` | the thresholds, **written as the pipeline writes them** (e.g. `40.0`, `200.0`) |
| `<depth>` | `<scene>/train/video-depth-anything-metric/original_from_img_seq` |

Run them in the activated environment, from the repository root unless noted:

```bat
conda activate envmapgs
```

1. [Phase 1 — prepare](#phase-1--prepare)
2. [Phase 2 — thresholds](#phase-2--thresholds)
3. [Phase 3 — Gaussian Splatting](#phase-3--gaussian-splatting)
4. [Phase 4 — evaluation](#phase-4--evaluation)

## Phase 1 — prepare

**Images to PNG** (needed when the images are not PNG), and **rescaling** to 1600 px (optional):

```bat
python scripts/convert_imgs_to_png.py --input_folder "<scene>/all_imgs" --output_folder "<scene>/all_imgs_png"
python scripts/scale_imgs_to_1600.py --input_folder "<scene>/all_imgs_png" --output_folder "<scene>/all_imgs_scaled"
```

**80/20 split**: creates `<scene>/train/input` and `<scene>/test` (add `--train_list <file> --test_list <file>` to use a given split):

```bat
python scripts/split_train_test.py --input_folder "<scene>/all_imgs_scaled"
```

**COLMAP**: creates `<scene>/train/images`, `sparse/0`, `distorted/`:

```bat
python scripts/convertDeborah.py -s "<scene>/train"
```

**Metric depth maps**, from the Video-Depth-Anything folder (it loads `./checkpoints`):

```bat
cd Video-Depth-Anything/metric_depth
python run_on_img_sequence.py --input_images_dir "<scene>/train/images" --output_dir "<depth>" --save_npz --max_res -1 --save_npz_fps -1
cd ../..
```

**Distance-from-Center maps**:

```bat
python scripts/camera_depth_to_scene_center_distance.py --cameras_bin_path "<scene>/train/sparse/0/cameras.bin" --images_bin_path "<scene>/train/sparse/0/images.bin" --images_folder "<scene>/train/images" --depth_maps_folder "<depth>/images_depths_npz" --save_folder "<depth>/fromSceneCenter/distances"
```

## Phase 2 — thresholds

**`Ri`**: prints `__THRESHOLD__:<Ri>` (heuristic of the paper; add `--mode interactive` to pick it on the maps):

```bat
python scripts/choose_threshold.py --sparse_folder "<scene>/train/sparse/0" --distances_folder "<depth>/fromSceneCenter/distances" --images_folder "<scene>/train/images" --plot_file "<scene>/train/dfc_histogram_heuristic.png"
```

**Masked background images** → `<depth>/fromSceneCenter/distances_threshold_<Ri>`:

```bat
python scripts/create_masked_background_images.py --distance_maps_folder "<depth>/fromSceneCenter/distances" --images_folder "<scene>/train/images" --save_folder "<depth>/fromSceneCenter/distances_threshold" --threshold <Ri>
```

**Background point cloud on the shell** → `<scene>/train/points3D_*.ply`:

```bat
python scripts/generate_geodesic_points_faster_on_shell.py --sparse_folder "<scene>/train/sparse/0" --images_folder "<scene>/train/images" --images_bg_folder "<depth>/fromSceneCenter/distances_threshold_<Ri>" --dataset_base_folder "<scene>/train" --dataset_distances_folder "<depth>/fromSceneCenter/distances" --object_threshold <Ri> --infinity_threshold <Ro>
```

At the end it prints the values needed by phase 3, for example:

```
__GEOD_FILENAME__:points3D_7subd-51.8608radius-donut_between_40.0_and_200.0.ply
__SCENE_CENTER__:[0.10261347 0.02218881 0.07566786]
__SPHERE_RADIUS__:51.86081144824172
__SCALED_INNER_RADIUS__:10.372162289648344
```

**Foreground point cloud** → `<scene>/train/points3d_in_threshold_<Ri>.ply`:

```bat
python scripts/keep_only_3Dpoints_using_depth_threshold.py --points3D_bin_path "<scene>/train/sparse/0/points3D.bin" --images_bin_path "<scene>/train/sparse/0/images.bin" --distances_dir "<depth>/fromSceneCenter/distances" --depth_threshold <Ri> --dataset_root_dir "<scene>/train"
```

## Phase 3 — Gaussian Splatting

### First pass (background)

Build the first pass dataset (any folder works, the pipeline uses `code/GS-firstPass/data/<run>-1stPass`):

```
<first pass data>/
├── images/          # content of <depth>/fromSceneCenter/distances_threshold_<Ri>
└── sparse/0/
    ├── cameras.bin  # from <scene>/train/sparse/0
    ├── images.bin   # from <scene>/train/sparse/0
    └── points3D.ply # the __GEOD_FILENAME__ file, renamed
```

Then train, with the values printed in phase 2:

```bat
cd code/GS-firstPass
python train.py -s "<first pass data>" -m "<first pass output>" --iterations 30000 --scene_center "<__SCENE_CENTER__>" --background_radius <__SPHERE_RADIUS__> --scaled_inner_radius <__SCALED_INNER_RADIUS__> -r 1
```

### Second pass (foreground)

Build the second pass dataset:

```
<second pass data>/
├── images/          # content of <scene>/train/images (full images)
└── sparse/0/
    ├── cameras.bin  # from <scene>/train/sparse/0
    ├── images.bin   # from <scene>/train/sparse/0
    └── points3D.ply # <scene>/train/points3d_in_threshold_<Ri>.ply, renamed
```

Then train:

```bat
cd code/GS-secondPass
python train.py -s "<second pass data>" -m "<second pass output>" --iterations 30000 --scene_center "<__SCENE_CENTER__>" --background_radius <__SCALED_INNER_RADIUS__> --first_pass_checkpoint "<first pass output>/gaussians_params_first_pass.pt" -r 1
```

In the second pass `--background_radius` is the scaled inner radius: foreground Gaussians that move beyond it are pruned (paper, Sec. 3.3.2). The background Gaussians of the first pass are rendered but stay frozen.

## Phase 4 — evaluation

**Register the test images** in the training model. First copy:
- `<scene>/test` into `<scene>/register_test_in_train/input_test`;
- `<scene>/train/distorted` into `<scene>/register_test_in_train/distorted`.

Then:

```bat
python scripts/register_new_images_colmap.py --existing_source_path "<scene>/register_test_in_train"
```

If the test poses are already known (e.g. a Blender scene, see [Synthetic scenes with known poses](pipeline.md#synthetic-scenes-with-known-poses)), use them instead of registering the images:

```bat
python scripts/add_test_images_with_known_poses.py --test_folder "<test capture>" --output_folder "<scene>/register_test_in_train"
```

**Render and compute the metrics** (with the first pass code):

```bat
cd code/GS-firstPass
python render.py -m "<second pass output>" -s "<scene>/register_test_in_train"
python metricsDeborah.py -m "<second pass output>"
```
