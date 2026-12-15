"""Bake the environment map of a first pass model in one command (paper, Sec. 3.4).

It runs, in order:
  1. scripts/align_gs_and_cameras_with_world_axis.py   -> <model>/aligned_to_world_axis/
  2. code/GS-firstPass/create_cylMap_v5.py             -> <model>/envmap/cylindrical_fov-120_sh-0.png
  3. code/GS-firstPass/convert_cylindrical_to_equirect.py -> <model>/envmap/equirect_fov-120_sh-0.png
  4. optionally render_spherical.py (--spherical) and create_cubemap.py (--cubemap), also in <model>/envmap/

Run it in the activated environment (conda activate envmapgs), e.g.:

    python scripts/bake_environment_map.py -m code/GS-firstPass/output/<run>-1stPass
"""

import argparse
import os
import re
import subprocess
import sys

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_DIR, "scripts")
GS_FIRST_PASS_DIR = os.path.join(REPO_DIR, "code", "GS-firstPass")


def fail(message):
    print(f"[ERROR] {message}", file=sys.stderr)
    sys.exit(1)


def run(script, args):
    cmd = [sys.executable, "-u", script, *[str(a) for a in args]]
    print("\n$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
    if subprocess.run(cmd).returncode != 0:
        fail(f"'{os.path.basename(script)}' failed, see the messages above.")


def source_path_from_cfg_args(model_path):
    """The dataset folder used to train the model, as saved by train.py in <model>/cfg_args."""
    cfg_args = os.path.join(model_path, "cfg_args")
    if not os.path.isfile(cfg_args):
        return None
    match = re.search(r"source_path='([^']*)'", open(cfg_args).read())
    if match is None:
        return None
    source = match.group(1).replace("\\\\", "\\")
    # A relative path is relative to the folder train.py was run from (code/GS-firstPass)
    return source if os.path.isabs(source) else os.path.join(GS_FIRST_PASS_DIR, source)


def main():
    parser = argparse.ArgumentParser(description="Bake the environment map of a first pass model: alignment with the "
                                                 "world axes, cylindrical slit-scan map, equirectangular map.")
    parser.add_argument("-m", "--model_path", required=True, help="First pass output folder (contains point_cloud/).")
    parser.add_argument("-s", "--source_path", default=None,
                        help="First pass data folder (contains sparse/0); default: read from <model_path>/cfg_args.")
    parser.add_argument("--iteration", type=int, default=30000, help="Iteration of the model to use.")
    parser.add_argument("--realign", action="store_true",
                        help="Align again even if <model_path>/aligned_to_world_axis/ already exists.")
    parser.add_argument("--resolution", type=int, default=4096, help="Map height; the width is twice this value (default 8192x4096).")
    parser.add_argument("--fov_y", type=float, default=120.0, help="Vertical field of view of the slit-scan camera, in degrees.")
    parser.add_argument("--sh_degree", type=int, default=0, help="Spherical harmonics degree used for baking (0 = view independent colors).")
    parser.add_argument("--scene_center", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Camera position in the aligned model; default: average of the camera centers.")
    parser.add_argument("--spherical", action="store_true", help="Also render a full 360 degree image with render_spherical.py.")
    parser.add_argument("--cubemap", action="store_true", help="Also render a cubemap with create_cubemap.py.")
    args = parser.parse_args()

    model = os.path.abspath(args.model_path)
    ply = os.path.join(model, "point_cloud", f"iteration_{args.iteration}", "point_cloud.ply")
    if not os.path.isfile(ply):
        fail(f"'{ply}' not found. Check -m and --iteration.")

    # 1. Alignment with the world axes
    aligned_ply = os.path.join(model, "aligned_to_world_axis", "point_cloud.ply")
    if os.path.isfile(aligned_ply) and not args.realign:
        print(f"Using the aligned model in '{os.path.dirname(aligned_ply)}' (--realign to align again).")
    else:
        source = args.source_path or source_path_from_cfg_args(model)
        if source is None:
            fail("Cannot find the first pass data folder in <model_path>/cfg_args: give it with -s.")
        sparse = os.path.join(source, "sparse", "0")
        if not os.path.isfile(os.path.join(sparse, "images.bin")):
            fail(f"'{sparse}' does not contain a COLMAP model (images.bin). Give the first pass data folder with -s.")
        run(os.path.join(SCRIPTS_DIR, "align_gs_and_cameras_with_world_axis.py"),
            ["--sparse_folder", sparse, "--ply_path_to_align", ply])

    common = ["-m", model, "--sh_degree", args.sh_degree]
    if args.scene_center is not None:
        common += ["--scene_center", *args.scene_center]

    # 2. Cylindrical slit-scan map
    run(os.path.join(GS_FIRST_PASS_DIR, "create_cylMap_v5.py"),
        common + ["--resolution", args.resolution, "--fov_y", args.fov_y])

    # 3. Equirectangular map
    cylindrical = os.path.join(model, "envmap", f"cylindrical_fov-{args.fov_y:g}_sh-{args.sh_degree}.png")
    run(os.path.join(GS_FIRST_PASS_DIR, "convert_cylindrical_to_equirect.py"),
        ["--input_map", cylindrical, "--fov_y", args.fov_y])

    # 4. Optional extra renders
    if args.spherical:
        run(os.path.join(GS_FIRST_PASS_DIR, "render_spherical.py"), common + ["--width", 2 * args.resolution])
    if args.cubemap:
        run(os.path.join(GS_FIRST_PASS_DIR, "create_cubemap.py"), common)

    print(f"\nDone. The environment map is in '{os.path.join(model, 'envmap')}'.")


if __name__ == "__main__":
    main()
