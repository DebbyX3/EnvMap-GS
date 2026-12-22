"""
EnvMap-GS end-to-end pipeline: from a folder of images to the two Gaussian
Splatting passes and the test-set metrics.

Phases (each one can be skipped, see --help):
  1. prepare    : (PNG conversion, rescaling), train/test split, COLMAP, metric depth
                  maps (Video-Depth-Anything), Distance-from-Center maps. The split
                  (--skip_split), or both the split and COLMAP (--colmap_train_folder),
                  can be skipped when they are already done
  2. thresholds : choice of Ri (heuristic of the paper, a value given by hand, or a
                  window where Ri is picked on the distance maps), masked background
                  images, geodesic background point cloud, filtered foreground point cloud
  3. gs         : first pass (background) and second pass (foreground)
  4. eval       : registration of the test images (or their known poses, --test_folder),
                  rendering, metrics

Every step runs in the 'envmapgs' conda environment (envs/envmapgs.yml), activated by
this script, which only needs a plain Python 3 to be launched. Each part
can also run in its own environment, see the --conda_* options.

The values computed in phase 2 (scene center, sphere radius, ...) are saved in
'<dataset>/train/envmapgs_values_from_<Ri>_to_<Ro>.json', so that phases 3 and
4 can be re-run later without passing them again.
"""

import codecs
import json
import os
import shutil
import subprocess
import sys
from argparse import SUPPRESS, ArgumentParser, RawDescriptionHelpFormatter

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPTS_DIR)

# Lines printed by the helper scripts as '__KEY__:value'
MARKERS = ("THRESHOLD", "GEOD_FILENAME", "SCENE_CENTER", "SPHERE_RADIUS", "SCALED_INNER_RADIUS", "INFINITY_THRESHOLD")
# Values needed by the Gaussian Splatting passes
GS_VALUES = ("GEOD_FILENAME", "SCENE_CENTER", "SPHERE_RADIUS", "SCALED_INNER_RADIUS")
# Input images accepted in 'all_imgs' (same list as convert_imgs_to_png.py)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".tif", ".webp"}


class PipelineError(Exception):
    pass


# ----------------------------------------------------------------------------- helpers

def log_step(title):
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}", flush=True)


def conda_executable():
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if conda is None:
        raise PipelineError("'conda' not found. Run this script from a shell where conda is initialized.")
    return conda


def check_shell(args):
    """Stop at once when 'conda run' would fail with 'The input line is too long' (Windows).

    Activating the environment runs the Visual Studio scripts (vcvarsall), which make PATH,
    INCLUDE and LIB much longer. The pipeline activates the environment with 'conda run':
    from a prompt where it is already active, or was active ('conda deactivate' does not
    remove the Visual Studio variables), cmd.exe goes over its 8191 characters limit.
    """
    if os.name != "nt":
        return
    envs = {args.conda_3DGS_VR, args.conda_video_depth_anything, args.conda_gs, args.conda_gs_second_pass} - {None}
    active = os.environ.get("CONDA_DEFAULT_ENV", "")
    if active in envs or os.path.basename(active) in envs:
        reason = f"the conda environment '{active}' is active in this prompt"
    elif os.environ.get("VSCMD_VER"):
        reason = ("this prompt still has the Visual Studio variables of an earlier activation "
                  "('conda deactivate' does not remove them)")
    else:
        return
    raise PipelineError(
        f"Cannot run the pipeline from this prompt: {reason}. The pipeline activates the environment again "
        "with 'conda run', and Windows would stop with 'The input line is too long'. Open a new Anaconda "
        "Prompt, do not activate any environment in it, and run the same command from there.")


_activated = {}  # conda environment name -> (its Python, its variables)


def activate(env):
    """Python executable and variables of an activated conda environment.

    The environment is activated once, with 'conda run', and reused by all the steps. On
    Windows the activation also runs the Visual Studio scripts, which print hundreds of
    lines: they are shown only if the activation fails.
    """
    if env not in _activated:
        print(f"Activating the conda environment '{env}'...", flush=True)
        marker = "__ACTIVATED__"
        code = f"import json,os,sys;print('{marker}'+json.dumps([sys.executable,dict(os.environ)]))"
        result = subprocess.run([conda_executable(), "run", "--no-capture-output", "-n", env, "python", "-c", code],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        output = result.stdout.decode("utf-8", errors="replace")
        found = [line for line in output.splitlines() if line.startswith(marker)]
        if result.returncode != 0 or not found:
            print(output, flush=True)
            raise PipelineError(f"Cannot activate the conda environment '{env}' (see the output above).")
        _activated[env] = json.loads(found[-1][len(marker):])
    return _activated[env]


def run(env, script, args, cwd=None):
    """Run 'python <script> <args>' in a conda environment, streaming its output.

    Returns the '__KEY__:value' markers printed by the script, as a dict.
    """
    python, env_variables = activate(env)
    cmd = [python, "-u", script, *[str(a) for a in args]]
    print(f"({env}) $ " + subprocess.list2cmdline(["python", *cmd[1:]]), flush=True)

    child_env = dict(env_variables, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    markers = {}
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""  # text after the last newline, kept to parse the markers line by line

    with subprocess.Popen(cmd, cwd=cwd, env=child_env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        # Read whatever is available instead of whole lines, so that progress bars
        # (which redraw with '\r') are shown while they advance.
        while chunk := proc.stdout.read1(4096):
            text = decoder.decode(chunk)
            sys.stdout.write(text)
            sys.stdout.flush()

            *lines, pending = (pending + text).split("\n")
            for line in lines:
                if line.startswith("__") and ":" in line:
                    key, value = line.split(":", 1)
                    if key.strip("_") in MARKERS:
                        markers[key.strip("_")] = value.strip()

    if proc.returncode != 0:
        raise PipelineError(f"'{os.path.basename(script)}' failed with exit code {proc.returncode}.")
    return markers


def copy_folder_content(src, dst):
    os.makedirs(dst, exist_ok=True)
    for item in os.listdir(src):
        s, d = os.path.join(src, item), os.path.join(dst, item)
        if os.path.isdir(s):
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)


def require_folder(path, hint):
    if not os.path.isdir(path):
        raise PipelineError(f"Folder not found: '{path}'. {hint}")


# ----------------------------------------------------------------------------- paths

class Paths:
    """All the folders used by the pipeline, derived from the command line arguments."""

    def __init__(self, args):
        self.base = os.path.abspath(args.dataset_base_folder)
        self.name = os.path.basename(os.path.normpath(self.base))

        self.all_imgs = os.path.join(self.base, "all_imgs")
        self.all_imgs_png = os.path.join(self.base, "all_imgs_png")
        self.all_imgs_scaled = os.path.join(self.base, "all_imgs_scaled")
        self.test = os.path.join(self.base, "test")

        self.train = os.path.join(self.base, "train")
        self.train_images = os.path.join(self.train, "images")
        self.sparse = os.path.join(self.train, "sparse", "0")
        self.cameras_bin = os.path.join(self.sparse, "cameras.bin")
        self.images_bin = os.path.join(self.sparse, "images.bin")
        self.points3D_bin = os.path.join(self.sparse, "points3D.bin")

        self.depth = os.path.join(self.train, "video-depth-anything-metric", "original_from_img_seq")
        self.depth_npz = os.path.join(self.depth, "images_depths_npz")
        self.distances = os.path.join(self.depth, "fromSceneCenter", "distances")
        self.bg_images_prefix = os.path.join(self.depth, "fromSceneCenter", "distances_threshold")
        self.dfc_histogram = os.path.join(self.train, "dfc_histogram_heuristic.png")

        self.register_test = os.path.join(self.base, "register_test_in_train")

        # Optional inputs: an existing COLMAP dataset for training, test images with known poses
        self.colmap_train = os.path.abspath(args.colmap_train_folder) if args.colmap_train_folder else None
        self.test_known_poses = os.path.abspath(args.test_folder) if args.test_folder else None

        self.gs_first_pass = os.path.abspath(args.gs_first_pass_folder)
        self.gs_second_pass = os.path.abspath(args.gs_second_pass_folder)
        self.video_depth_anything = os.path.abspath(args.video_depth_anything_metric_folder)
        self.scripts = os.path.abspath(args.scripts_folder)

    def script(self, name):
        return os.path.join(self.scripts, name)

    # Folders that depend on the thresholds
    def bg_images(self, ri):
        return f"{self.bg_images_prefix}_{ri}"

    def fg_points(self, ri):
        return os.path.join(self.train, f"points3d_in_threshold_{ri}.ply")

    def values_file(self, ri, ro):
        return os.path.join(self.train, f"envmapgs_values_from_{ri}_to_{ro}.json")

    def geodesic_log(self, ri, ro):
        return os.path.join(self.train, f"dataset_info_donut_random_from_{ri}_to_{ro}.txt")

    def run_name(self, ri, ro, gs_pass):
        return f"{self.name}-shell_from_{ri}_to_{ro}-{gs_pass}"

    def gs_data(self, ri, ro, gs_pass):
        root = self.gs_first_pass if gs_pass == "1stPass" else self.gs_second_pass
        return os.path.join(root, "data", self.run_name(ri, ro, gs_pass))

    def gs_output(self, ri, ro, gs_pass):
        root = self.gs_first_pass if gs_pass == "1stPass" else self.gs_second_pass
        return os.path.join(root, "output", self.run_name(ri, ro, gs_pass))


# ----------------------------------------------------------------------------- phases

def list_image_files(folder):
    return sorted(f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS)


def require_png(folder, images):
    # The masked background images need an alpha channel, so every image must be PNG
    not_png = [f for f in images if os.path.splitext(f)[1].lower() != ".png"]
    if not_png:
        raise PipelineError(f"{len(not_png)} images in '{folder}' are not PNG, e.g. {not_png[:3]}. "
                            "The masked background images need an alpha channel: convert them to PNG first.")


def split_dataset(args, paths):
    """PNG conversion, rescaling and train/test split of the images in 'all_imgs'."""
    require_folder(paths.all_imgs, "Put the input images (or video frames) in an 'all_imgs' subfolder of --dataset_base_folder.")
    images = paths.all_imgs
    extensions = {os.path.splitext(f)[1].lower() for f in os.listdir(images)} & IMAGE_EXTENSIONS
    if not extensions:
        raise PipelineError(f"No images found in '{images}'.")

    # The masked background images need an alpha channel, so every image must be PNG
    if args.convert_in_png or extensions != {".png"}:
        log_step("Converting the images to PNG (the masked background images need an alpha channel)")
        run(args.conda_3DGS_VR, paths.script("convert_imgs_to_png.py"),
            ["--input_folder", images, "--output_folder", paths.all_imgs_png])
        images = paths.all_imgs_png

    if args.scale_imgs:
        log_step("Rescaling images to 1600 px on the longest side")
        run(args.conda_3DGS_VR, paths.script("scale_imgs_to_1600.py"),
            ["--input_folder", images, "--output_folder", paths.all_imgs_scaled])
        images = paths.all_imgs_scaled

    split_args = ["--input_folder", images]
    if args.train_list:
        log_step("Splitting the images in train and test with the split files")
        split_args += ["--train_list", os.path.abspath(args.train_list), "--test_list", os.path.abspath(args.test_list)]
    else:
        log_step("Splitting the images in train (80%) and test (20%)")
        if args.seed is not None:
            split_args += ["--seed", args.seed]
    run(args.conda_3DGS_VR, paths.script("split_train_test.py"), split_args)


def check_existing_split(paths):
    """--skip_split: the images are already in 'train/input' (and the test images in 'test')."""
    train_input = os.path.join(paths.train, "input")
    require_folder(train_input, "With --skip_split the training images must be in '<dataset>/train/input' "
                                "(and the test images in '<dataset>/test').")
    images = list_image_files(train_input)
    if not images:
        raise PipelineError(f"No images found in '{train_input}'.")
    require_png(train_input, images)
    log_step(f"Using the existing split: {len(images)} training images in '{train_input}'")


def copy_colmap_train(args, paths):
    """--colmap_train_folder: copy an existing COLMAP dataset (images/ + sparse/0/) to 'train'."""
    src_images = os.path.join(paths.colmap_train, "images")
    src_sparse = os.path.join(paths.colmap_train, "sparse", "0")
    hint = "--colmap_train_folder must contain 'images' and 'sparse/0' (undistorted images and COLMAP model)."
    require_folder(src_images, hint)
    require_folder(src_sparse, hint)
    images = list_image_files(src_images)
    if not images:
        raise PipelineError(f"No images found in '{src_images}'.")
    require_png(src_images, images)

    # Never mix two datasets in the same 'train' folder
    if os.path.isdir(paths.train_images) and list_image_files(paths.train_images) != images:
        raise PipelineError(f"'{paths.train_images}' already contains other images. "
                            "Use another --dataset_base_folder, or delete its 'train' folder.")

    log_step(f"Copying the existing COLMAP dataset '{paths.colmap_train}' (no train/test split, no COLMAP)")
    copy_folder_content(src_images, paths.train_images)
    copy_folder_content(src_sparse, paths.sparse)

    # The next steps read the binary model
    if not all(os.path.isfile(f) for f in (paths.cameras_bin, paths.images_bin, paths.points3D_bin)):
        print("No binary COLMAP model found: converting the text model to binary")
        colmap = args.colmap_executable or "colmap"
        cmd = [colmap, "model_converter", "--input_path", paths.sparse, "--output_path", paths.sparse, "--output_type", "BIN"]
        print("$ " + subprocess.list2cmdline(cmd), flush=True)
        if subprocess.run(cmd).returncode != 0:
            raise PipelineError(f"COLMAP could not convert the model in '{paths.sparse}' to binary.")
    print(f"Copied {len(images)} images and the COLMAP model to '{paths.train}'")


def prepare_dataset(args, paths):
    if paths.colmap_train:
        copy_colmap_train(args, paths)
    else:
        if args.skip_split:
            check_existing_split(paths)
        else:
            split_dataset(args, paths)

        log_step("Running COLMAP on the training images")
        colmap_args = ["-s", paths.train]
        if args.colmap_executable:
            colmap_args += ["--colmap_executable", args.colmap_executable]
        run(args.conda_3DGS_VR, paths.script("convertDeborah.py"), colmap_args)

    log_step("Estimating metric depth maps (Video-Depth-Anything)")
    # run_on_img_sequence.py loads './checkpoints/...', so it must run from its own folder
    run(args.conda_video_depth_anything, os.path.join(paths.video_depth_anything, "run_on_img_sequence.py"),
        ["--input_images_dir", paths.train_images, "--output_dir", paths.depth,
         "--save_npz", "--max_res", -1, "--save_npz_fps", -1],
        cwd=paths.video_depth_anything)

    log_step("Computing the Distance-from-Center maps")
    run(args.conda_3DGS_VR, paths.script("camera_depth_to_scene_center_distance.py"),
        ["--cameras_bin_path", paths.cameras_bin, "--images_bin_path", paths.images_bin,
         "--images_folder", paths.train_images, "--depth_maps_folder", paths.depth_npz,
         "--save_folder", paths.distances, "--silent"])


def choose_ri(args, paths):
    """Ri given by hand, or chosen with choose_threshold.py ('auto' or 'interactive')."""
    if args.distance_threshold not in ("auto", "interactive"):
        return float(args.distance_threshold)

    require_folder(paths.distances, "Run the 'prepare' phase first (do not pass --skip_prepare_dataset).")
    if args.distance_threshold == "auto":
        log_step("Choosing Ri with the heuristic of the paper (Sec. 3.1.2)")
    else:
        log_step("Choosing Ri in the window: click on the distance maps, then close the window")
    markers = run(args.conda_3DGS_VR, paths.script("choose_threshold.py"),
                  ["--mode", args.distance_threshold, "--sparse_folder", paths.sparse,
                   "--distances_folder", paths.distances, "--images_folder", paths.train_images,
                   "--plot_file", paths.dfc_histogram])
    if "THRESHOLD" not in markers:
        raise PipelineError("choose_threshold.py did not print the threshold.")
    ri = float(markers["THRESHOLD"])
    print(f"Ri = {ri:g} m. To use another value, or to resume this run later, pass --distance_threshold <Ri>.")
    return ri


def compute_thresholds(args, paths, ri, ro):
    require_folder(paths.distances, "Run the 'prepare' phase first (do not pass --skip_prepare_dataset).")

    log_step(f"Masking the foreground of the training images (Ri = {ri} m)")
    run(args.conda_3DGS_VR, paths.script("create_masked_background_images.py"),
        ["--distance_maps_folder", paths.distances, "--images_folder", paths.train_images,
         "--save_folder", paths.bg_images_prefix, "--threshold", ri])

    log_step(f"Generating the background point cloud on the spherical shell (Ri = {ri} m, Ro = {ro} m)")
    values = run(args.conda_3DGS_VR, paths.script("generate_geodesic_points_faster_on_shell.py"),
                 ["--sparse_folder", paths.sparse, "--images_folder", paths.train_images,
                  "--images_bg_folder", paths.bg_images(ri), "--dataset_base_folder", paths.train,
                  "--dataset_distances_folder", paths.distances,
                  "--object_threshold", ri, "--infinity_threshold", ro])
    missing = [k for k in GS_VALUES if k not in values]
    if missing:
        raise PipelineError(f"generate_geodesic_points_faster_on_shell.py did not print {missing}.")

    log_step(f"Keeping only the COLMAP points closer than Ri = {ri} m (foreground)")
    run(args.conda_3DGS_VR, paths.script("keep_only_3Dpoints_using_depth_threshold.py"),
        ["--points3D_bin_path", paths.points3D_bin, "--images_bin_path", paths.images_bin,
         "--distances_dir", paths.distances, "--depth_threshold", ri, "--dataset_root_dir", paths.train])

    with open(paths.values_file(ri, ro), "w") as f:
        json.dump({k: values[k] for k in GS_VALUES}, f, indent=2)
    print(f"Saved the shell parameters to {paths.values_file(ri, ro)}")


def load_values(args, paths, ri, ro):
    """Shell parameters for the GS passes: command line > JSON file > log of the geodesic script."""
    values = {}

    log_file = paths.geodesic_log(ri, ro)
    if os.path.isfile(log_file):
        with open(log_file, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("__") and ":" in line:
                    key, value = line.split(":", 1)
                    values[key.strip("_")] = value.strip()

    if os.path.isfile(paths.values_file(ri, ro)):
        with open(paths.values_file(ri, ro)) as f:
            values.update(json.load(f))

    overrides = {"GEOD_FILENAME": args.geodetic_points_filename, "SCENE_CENTER": args.center_of_scene,
                 "SPHERE_RADIUS": args.sphere_radius, "SCALED_INNER_RADIUS": args.scaled_inner_radius}
    values.update({k: str(v) for k, v in overrides.items() if v is not None})

    missing = [k for k in GS_VALUES if k not in values]
    if missing:
        raise PipelineError(
            f"Cannot find the shell parameters {missing} for Ri = {ri}, Ro = {ro}: run the 'thresholds' "
            "phase (do not pass --skip_change_thresholds) or pass them with --geodetic_points_filename, "
            "--center_of_scene, --sphere_radius and --scaled_inner_radius.")
    return values


def train_first_pass(args, paths, ri, ro, values):
    log_step("Gaussian Splatting - first pass (background)")
    data = paths.gs_data(ri, ro, "1stPass")

    copy_folder_content(paths.bg_images(ri), os.path.join(data, "images"))
    sparse = os.path.join(data, "sparse", "0")
    os.makedirs(sparse, exist_ok=True)
    shutil.copy2(paths.images_bin, os.path.join(sparse, "images.bin"))
    shutil.copy2(paths.cameras_bin, os.path.join(sparse, "cameras.bin"))
    shutil.copy2(os.path.join(paths.train, values["GEOD_FILENAME"]), os.path.join(sparse, "points3D.ply"))

    run(args.conda_gs, os.path.join(paths.gs_first_pass, "train.py"),
        ["-s", data, "-m", paths.gs_output(ri, ro, "1stPass"), "--iterations", args.iterations,
         "--scene_center", values["SCENE_CENTER"], "--background_radius", values["SPHERE_RADIUS"],
         "--scaled_inner_radius", values["SCALED_INNER_RADIUS"], "-r", 1],
        cwd=paths.gs_first_pass)


def train_second_pass(args, paths, ri, ro, values):
    log_step("Gaussian Splatting - second pass (foreground)")
    data = paths.gs_data(ri, ro, "2ndPass")
    checkpoint = os.path.join(paths.gs_output(ri, ro, "1stPass"), "gaussians_params_first_pass.pt")
    if not os.path.isfile(checkpoint):
        raise PipelineError(f"First pass checkpoint not found: '{checkpoint}'. Run the first pass first.")

    copy_folder_content(paths.train_images, os.path.join(data, "images"))
    sparse = os.path.join(data, "sparse", "0")
    os.makedirs(sparse, exist_ok=True)
    shutil.copy2(paths.images_bin, os.path.join(sparse, "images.bin"))
    shutil.copy2(paths.cameras_bin, os.path.join(sparse, "cameras.bin"))
    shutil.copy2(paths.fg_points(ri), os.path.join(sparse, "points3D.ply"))

    # --background_radius is the scaled inner radius: foreground Gaussians that go beyond it are pruned
    run(args.conda_gs_second_pass or args.conda_gs, os.path.join(paths.gs_second_pass, "train.py"),
        ["-s", data, "-m", paths.gs_output(ri, ro, "2ndPass"), "--iterations", args.iterations,
         "--scene_center", values["SCENE_CENTER"], "--background_radius", values["SCALED_INNER_RADIUS"],
         "--first_pass_checkpoint", checkpoint, "-r", 1],
        cwd=paths.gs_second_pass)


def register_test_images(args, paths):
    log_step("Registering the test images in the training COLMAP model")
    require_folder(paths.test, "The test split is created by the 'prepare' phase.")

    copy_folder_content(paths.test, os.path.join(paths.register_test, "input_test"))
    copy_folder_content(os.path.join(paths.train, "distorted"), os.path.join(paths.register_test, "distorted"))

    colmap_args = ["--existing_source_path", paths.register_test]
    if args.colmap_executable:
        colmap_args += ["--colmap_executable", args.colmap_executable]
    run(args.conda_3DGS_VR, paths.script("register_new_images_colmap.py"), colmap_args)
    return paths.register_test


def add_test_images_with_known_poses(args, paths):
    """--test_folder: use the known poses of the test images instead of registering them with COLMAP."""
    log_step("Adding the test images with their known poses (no COLMAP registration)")
    require_folder(paths.test_known_poses, "--test_folder must contain 'images' and the COLMAP model of the test cameras.")
    run(args.conda_3DGS_VR, paths.script("add_test_images_with_known_poses.py"),
        ["--test_folder", paths.test_known_poses, "--output_folder", paths.register_test])
    return paths.register_test


def evaluate(args, paths, ri, ro, registration_folder):
    model = paths.gs_output(ri, ro, "2ndPass")
    require_folder(model, "Train the two Gaussian Splatting passes first.")

    log_step("Rendering the test images")
    run(args.conda_gs, os.path.join(paths.gs_first_pass, "render.py"),
        ["-m", model, "-s", registration_folder], cwd=paths.gs_first_pass)

    log_step("Computing the metrics")
    run(args.conda_gs, os.path.join(paths.gs_first_pass, "metricsDeborah.py"),
        ["-m", model], cwd=paths.gs_first_pass)


# ----------------------------------------------------------------------------- main

def parse_args():
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)

    data = parser.add_argument_group("dataset")
    data.add_argument("--dataset_base_folder", required=True, help="Scene folder; the input images must be in its 'all_imgs' subfolder.")
    data.add_argument("--convert_in_png", action="store_true",
                      help="Convert the input images to PNG. Done anyway when 'all_imgs' contains non-PNG images.")
    data.add_argument("--scale_imgs", action="store_true", help="Rescale the input images to 1600 px on the longest side.")
    data.add_argument("--seed", type=int, default=None, help="Random seed for the 80/20 train/test split.")
    data.add_argument("--train_list", default=None, help="Text file with the names of the training images (one per line), instead of the random split.")
    data.add_argument("--test_list", default=None, help="Text file with the names of the test images; required with --train_list.")
    data.add_argument("--colmap_executable", default="", help="Path to COLMAP, if it is not in the PATH.")
    data.add_argument("--skip_split", action="store_true",
                      help="The images are already split: training images in '<dataset>/train/input', test images in "
                           "'<dataset>/test'. COLMAP still runs on the training images.")
    data.add_argument("--colmap_train_folder", default=None,
                      help="Existing COLMAP dataset used for training, with 'images' and 'sparse/0' (e.g. a synthetic "
                           "Blender scene already triangulated): it is copied to '<dataset>/train', and the train/test "
                           "split and COLMAP are skipped.")
    data.add_argument("--test_folder", default=None,
                      help="Test images with known poses, with 'images' and the COLMAP model of the test cameras "
                           "(cameras/images .txt or .bin, in the folder itself or in 'sparse/0'). They are used for the "
                           "evaluation instead of registering the '<dataset>/test' images with COLMAP. The poses must be "
                           "in the same reference frame as the training model (e.g. both from the same Blender scene).")

    shell = parser.add_argument_group("spherical shell")
    shell.add_argument("--distance_threshold", default="auto",
                       help="Foreground/background threshold Ri (paper, Sec. 3.1.2): a value in meters, 'auto' (default: "
                            "heuristic of the paper) or 'interactive' (pick it by clicking on the distance maps).")
    shell.add_argument("--infinity_threshold", type=float, default=200.0,
                       help="Distance Ro, in meters, beyond which points are placed on the outer sphere (e.g. sky). Default: 200, as in the paper.")

    gs = parser.add_argument_group("gaussian splatting")
    gs.add_argument("--iterations", type=int, default=30000, help="Iterations of each Gaussian Splatting pass.")

    envs = parser.add_argument_group("conda environments")
    envs.add_argument("--conda_env", default="envmapgs", help="Environment used for every step, unless overridden below.")
    envs.add_argument("--conda_3DGS_VR", default=None, help="Environment for the scripts in 'scripts/' (default: --conda_env).")
    envs.add_argument("--conda_video_depth_anything", default=None, help="Environment for Video-Depth-Anything (default: --conda_env).")
    envs.add_argument("--conda_gs", default=None, help="Environment for Gaussian Splatting: first pass, rendering, metrics (default: --conda_env).")
    envs.add_argument("--conda_gs_second_pass", default=None, help="Environment for the second pass (default: --conda_gs).")

    folders = parser.add_argument_group("code folders (defaults: this repository)")
    folders.add_argument("--scripts_folder", default=SCRIPTS_DIR)
    folders.add_argument("--video_depth_anything_metric_folder", default=os.path.join(REPO_DIR, "Video-Depth-Anything", "metric_depth"))
    folders.add_argument("--gs_first_pass_folder", default=os.path.join(REPO_DIR, "code", "GS-firstPass"))
    folders.add_argument("--gs_second_pass_folder", default=os.path.join(REPO_DIR, "code", "GS-secondPass"))

    skip = parser.add_argument_group("resume a previous run")
    skip.add_argument("--skip_prepare_dataset", action="store_true", help="Skip phase 1 (split, COLMAP, depth and distance maps).")
    skip.add_argument("--skip_change_thresholds", action="store_true", help="Skip phase 2 (masked images and point clouds for this Ri/Ro).")
    skip.add_argument("--skip_gs", action="store_true", help="Skip phase 3 (both Gaussian Splatting passes).")
    skip.add_argument("--skip_registration_in_train", action="store_true", help="Do not register the test images again (use --registration_folder).")
    skip.add_argument("--skip_eval", action="store_true", help="Skip phase 4 (registration, rendering and metrics).")
    skip.add_argument("--registration_folder", default=None, help="Folder with the registered test images (default: <dataset>/register_test_in_train).")
    skip.add_argument("--geodetic_points_filename", default=None, help="Override: geodesic point cloud file name, inside <dataset>/train.")
    skip.add_argument("--center_of_scene", default=None, help="Override: scene center, e.g. \"[0.42 0.02 0.16]\".")
    skip.add_argument("--sphere_radius", type=float, default=None, help="Override: outer sphere radius (COLMAP units).")
    skip.add_argument("--scaled_inner_radius", type=float, default=None, help="Override: inner sphere radius (COLMAP units).")
    # Old arguments, accepted but unused
    skip.add_argument("--sphere_radii", help=SUPPRESS)
    skip.add_argument("--distance_folder", help=SUPPRESS)

    args = parser.parse_args()
    for name in ("conda_3DGS_VR", "conda_video_depth_anything", "conda_gs"):
        if getattr(args, name) is None:
            setattr(args, name, args.conda_env)
    if (args.train_list is None) != (args.test_list is None):
        parser.error("--train_list and --test_list must be given together.")
    if args.train_list and args.seed is not None:
        parser.error("--seed only applies to the random split, not to --train_list/--test_list.")
    for list_file in (args.train_list, args.test_list):
        if list_file and not os.path.isfile(list_file):
            parser.error(f"Split file not found: {list_file}")
    # Options of the train/test split that would be silently ignored
    split_options = {"--train_list": args.train_list, "--seed": args.seed is not None,
                     "--scale_imgs": args.scale_imgs, "--convert_in_png": args.convert_in_png}
    split_skipped_by = "--colmap_train_folder" if args.colmap_train_folder else "--skip_split" if args.skip_split else None
    unused = [name for name, given in split_options.items() if given]
    if split_skipped_by and unused:
        parser.error(f"{split_skipped_by} skips the train/test split: {', '.join(unused)} cannot be used with it.")
    if args.colmap_train_folder and args.skip_split:
        parser.error("--colmap_train_folder already skips the split: do not pass --skip_split.")
    if args.colmap_train_folder and args.skip_prepare_dataset:
        parser.error("--colmap_train_folder is used by the 'prepare' phase: do not pass --skip_prepare_dataset.")
    for option, folder in (("--colmap_train_folder", args.colmap_train_folder), ("--test_folder", args.test_folder)):
        if folder and not os.path.isdir(folder):
            parser.error(f"{option}: folder not found: {folder}")
    if args.test_folder and args.skip_registration_in_train:
        parser.error("--test_folder creates the registration folder: do not pass --skip_registration_in_train.")
    if args.distance_threshold not in ("auto", "interactive"):
        try:
            if float(args.distance_threshold) <= 0:
                raise ValueError
        except ValueError:
            parser.error("--distance_threshold must be a positive number of meters, 'auto' or 'interactive'.")
    return args


def main():
    # The steps print progress bars and non-ASCII text: never crash on a console that cannot show them
    sys.stdout.reconfigure(errors="replace")
    args = parse_args()
    check_shell(args)
    paths = Paths(args)
    if not args.skip_prepare_dataset:
        prepare_dataset(args, paths)

    # Same formatting as the helper scripts, which use str(float) in the file names
    ri, ro = choose_ri(args, paths), float(args.infinity_threshold)

    if args.skip_change_thresholds and args.skip_gs and args.skip_eval:  # only the 'prepare' phase was requested
        log_step("Done")
        print(f"Dataset ready. Run again with --skip_prepare_dataset to go on with Ri = {ri:g} m, "
              "or pass --distance_threshold <Ri> to use another value.")
        return

    if not args.skip_change_thresholds:
        compute_thresholds(args, paths, ri, ro)

    if not args.skip_gs:
        values = load_values(args, paths, ri, ro)
        train_first_pass(args, paths, ri, ro, values)
        train_second_pass(args, paths, ri, ro, values)

    if not args.skip_eval:
        if args.skip_registration_in_train:
            registration_folder = os.path.abspath(args.registration_folder or paths.register_test)
            require_folder(registration_folder, "Pass --registration_folder, or do not pass --skip_registration_in_train.")
        elif paths.test_known_poses:
            registration_folder = add_test_images_with_known_poses(args, paths)
        else:
            registration_folder = register_test_images(args, paths)
        evaluate(args, paths, ri, ro, registration_folder)

    log_step("Done")
    print(f"First pass model : {paths.gs_output(ri, ro, '1stPass')}")
    print(f"Second pass model: {paths.gs_output(ri, ro, '2ndPass')}")


if __name__ == "__main__":
    try:
        main()
    except PipelineError as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
