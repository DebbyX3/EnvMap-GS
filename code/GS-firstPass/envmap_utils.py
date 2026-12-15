"""Helpers shared by the environment map scripts.

Folder layout, inside the output folder of the first pass (``-m``):

    <model>/aligned_to_world_axis/     written by scripts/align_gs_and_cameras_with_world_axis.py
        point_cloud.ply                the Gaussians, rotated so that +Y is up
        cameras.json                   the cameras, rotated the same way
    <model>/envmap/                    written by the scripts in this folder
        cylindrical_fov-120_sh-0.png   create_cylMap_v5.py
        equirect_fov-120_sh-0.png      convert_cylindrical_to_equirect.py
        spherical_sh-0.png             render_spherical.py
        cubemap/                       create_cubemap.py

The scripts read the aligned files and write to ``envmap/`` by default. ``--ply``, ``--cameras_json``
and ``--output_folder`` override each path, e.g. to use a model that is not aligned.
"""

import json
import os
import sys

import numpy as np
import torch
from plyfile import PlyData

from scene.gaussian_model import GaussianModel

ALIGNED_FOLDER = "aligned_to_world_axis"
ENVMAP_FOLDER = "envmap"
ALIGNED_PLY = "point_cloud.ply"
ALIGNED_CAMERAS = "cameras.json"


def add_input_arguments(parser):
    """Add the arguments that select the model, the cameras and the output folder."""
    parser.add_argument("-m", "--model_path", default=None,
                        help="First pass output folder. Its aligned_to_world_axis/ subfolder is read "
                             "and the results are written to its envmap/ subfolder.")
    parser.add_argument("--ply", default=None,
                        help="PLY to use instead of <model_path>/aligned_to_world_axis/point_cloud.ply.")
    parser.add_argument("--cameras_json", default=None,
                        help="cameras.json used to compute the scene center, instead of "
                             "<model_path>/aligned_to_world_axis/cameras.json.")
    parser.add_argument("--scene_center", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Position of the camera; default: average of the camera centers.")
    parser.add_argument("--output_folder", default=None,
                        help="Output folder; default: <model_path>/envmap, or the folder of --ply.")


def fail(message):
    print(f"[ERROR] {message}", file=sys.stderr)
    sys.exit(1)


def resolve_inputs(args):
    """Return (ply, cameras_json or None, output_folder) from the arguments of add_input_arguments."""
    if args.model_path is None and args.ply is None:
        fail("Give the first pass output folder with -m, or a PLY with --ply.")

    aligned = os.path.join(args.model_path, ALIGNED_FOLDER) if args.model_path else None

    ply = args.ply or os.path.join(aligned, ALIGNED_PLY)
    if not os.path.isfile(ply):
        if args.ply is None:
            fail(f"'{ply}' not found. Align the model first with scripts/align_gs_and_cameras_with_world_axis.py "
                 "(or run scripts/bake_environment_map.py, which does it for you), or give a PLY with --ply.")
        fail(f"'{ply}' not found.")

    cameras_json = args.cameras_json
    if cameras_json is None and aligned is not None:
        cameras_json = os.path.join(aligned, ALIGNED_CAMERAS)
    if args.scene_center is None:
        if cameras_json is None:
            fail("Give --cameras_json or --scene_center, to place the camera at the scene center.")
        if not os.path.isfile(cameras_json):
            fail(f"'{cameras_json}' not found. Give --cameras_json or --scene_center.")

    if args.output_folder:
        output_folder = args.output_folder
    elif args.model_path:
        output_folder = os.path.join(args.model_path, ENVMAP_FOLDER)
    else:
        output_folder = os.path.dirname(os.path.abspath(ply))
    os.makedirs(output_folder, exist_ok=True)
    return ply, cameras_json, output_folder


def scene_center(cameras_json, center=None):
    """The given center, or the average of the camera positions in cameras_json."""
    if center is not None:
        result = np.array(center, dtype=np.float32)
    else:
        with open(cameras_json) as f:
            cameras = json.load(f)
        result = np.mean([camera["position"] for camera in cameras], axis=0).astype(np.float32)
    print(f"Scene center: {result}")
    return result


def load_gaussians(ply, sh_degree):
    """Load a PLY and use only the spherical harmonics up to sh_degree (0 = view independent colors)."""
    properties = [p.name for p in PlyData.read(ply)["vertex"].properties]
    max_sh_degree = int(round(np.sqrt(sum(p.startswith("f_rest_") for p in properties) // 3 + 1))) - 1
    gaussians = GaussianModel(max_sh_degree)
    gaussians.load_ply(ply)
    # The rasterizer evaluates the spherical harmonics up to the active degree only.
    gaussians.active_sh_degree = min(sh_degree, max_sh_degree)
    print(f"Loaded {gaussians.get_xyz.shape[0]} Gaussians from '{ply}' "
          f"(SH degree {max_sh_degree}, using {gaussians.active_sh_degree}).")
    return gaussians


def background_color(white):
    return torch.tensor([1, 1, 1] if white else [0, 0, 0], dtype=torch.float32, device="cuda")
