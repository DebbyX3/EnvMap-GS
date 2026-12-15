"""Bake the background Gaussians into a cylindrical environment map with slit-scan rendering (paper, Sec. 3.4.1).

A camera at the scene center renders one column of the map per horizontal angle. Convert the result to
equirectangular with convert_cylindrical_to_equirect.py.

Example, from code/GS-firstPass, after aligning the model (see docs/environment_map.md):

    python create_cylMap_v5.py -m <first pass output>

writes <first pass output>/envmap/cylindrical_fov-120_sh-0.png.
"""

import os
import gc
import math
import types
import numpy as np
import torch
import torchvision
from argparse import ArgumentParser
from tqdm import tqdm
from PIL import Image as PILImage

from scene.cameras import Camera
from gaussian_renderer import render
from envmap_utils import add_input_arguments, background_color, load_gaussians, resolve_inputs, scene_center


# ==========================================
# 1. VIEW MATRIX
# ==========================================
def create_look_at_view_matrix(camera_center, target, up):
    forward = target - camera_center
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, [0, 0, 1])
    right = right / np.linalg.norm(right)
    new_up = np.cross(right, forward)
    R = np.stack([right, new_up, -forward], axis=0)
    C2W = np.identity(4)
    C2W[:3, :3] = R.T
    C2W[:3, 3] = camera_center
    W2C = np.linalg.inv(C2W)
    return torch.tensor(W2C, dtype=torch.float32).cuda()


def cylindrical_map_name(fov_y, sh_degree):
    return f"cylindrical_fov-{fov_y:g}_sh-{sh_degree}.png"


# ==========================================
# 2. TRUE SLIT-SCAN RENDERING
# ==========================================
def create_true_slitscan_safe(gaussians, center_np, output_folder, resolution=4096, fov_y=120.0,
                              white_background=False):
    FOV_Y = fov_y
    pipeline_args = types.SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False,
                                          debug=False, antialiasing=False)
    background = background_color(white_background)

    # --- OUTPUT SIZE ---
    out_width = resolution * 2
    out_height = resolution

    # Each column is taken from the center of a 16 pixel wide strip:
    # the rasterizer works on 16x16 tiles, so it is stable at this width.
    RENDER_WIDTH = 16
    CENTER_COL = RENDER_WIDTH // 2

    # Vertical field of view (a cylindrical projection is usable up to ~140-150 degrees)
    fov_y_rad = math.radians(FOV_Y)

    # Horizontal field of view of the 16 pixel strip
    strip_aspect = RENDER_WIDTH / out_height
    fov_x_rad = 2 * math.atan(strip_aspect * math.tan(fov_y_rad / 2.0))

    # UP VECTOR: [0, 1, 0], the vertical axis of the model aligned with the world axes
    GLOBAL_UP = np.array([0, 1, 0], dtype=np.float32)

    # Final map on the CPU, to save GPU memory
    final_map = torch.zeros((3, out_height, out_width), dtype=torch.float32)

    print(f"Rendering {out_width} columns individually...")

    for col_idx in tqdm(range(out_width), desc="Scanning Columns"):

        # Horizontal angle of this column
        theta = (col_idx / out_width) * 2 * math.pi
        theta += math.pi

        # Target
        x = math.sin(theta)
        z = math.cos(theta)
        target_vec = np.array([x, 0, z], dtype=np.float32)

        # W2C
        w2c_gpu = create_look_at_view_matrix(center_np, center_np + target_vec, GLOBAL_UP)
        R_cpu = w2c_gpu[:3, :3].T.cpu().numpy()
        T_cpu = w2c_gpu[:3, 3].cpu().numpy()

        dummy_pil = PILImage.new('RGB', (RENDER_WIDTH, out_height), (0, 0, 0))

        # Camera
        cam = Camera(
            colmap_id=col_idx, R=R_cpu, T=T_cpu, FoVx=fov_x_rad, FoVy=fov_y_rad,
            image=dummy_pil, image_name=f"p_{col_idx}", uid=col_idx,
            data_device="cuda", resolution=(RENDER_WIDTH, out_height),
            depth_params=None, invdepthmap=None
        )
        cam.image_width = RENDER_WIDTH
        cam.image_height = out_height

        with torch.no_grad():
            render_result = render(cam, gaussians, pipeline_args, background)["render"]
            # Keep only the central column, and move it to the CPU right away
            final_map[:, :, col_idx] = render_result[:, :, CENTER_COL].cpu()

        # --- MEMORY CLEANUP ---
        del render_result
        del cam
        del w2c_gpu
        if col_idx % 20 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    output_file = os.path.join(output_folder, cylindrical_map_name(FOV_Y, gaussians.active_sh_degree))
    torchvision.utils.save_image(final_map, output_file)
    print(f"\nSaved: {output_file}")
    return output_file


def main():
    parser = ArgumentParser(description="Bake the background Gaussians into a cylindrical environment map "
                                        "with slit-scan rendering (paper, Sec. 3.4.1). Convert it to "
                                        "equirectangular with convert_cylindrical_to_equirect.py.")
    add_input_arguments(parser)
    parser.add_argument("--resolution", type=int, default=4096, help="Map height; the width is twice this value (default 8192x4096).")
    parser.add_argument("--fov_y", type=float, default=120.0, help="Vertical field of view in degrees. Pass the same value to convert_cylindrical_to_equirect.py.")
    parser.add_argument("--sh_degree", type=int, default=0, help="Spherical harmonics degree used for baking (0 = view independent colors).")
    parser.add_argument("--white_background", action="store_true", help="White instead of black background.")
    args = parser.parse_args()

    ply, cameras_json, output_folder = resolve_inputs(args)
    gaussians = load_gaussians(ply, args.sh_degree)
    center = scene_center(cameras_json, args.scene_center)
    create_true_slitscan_safe(gaussians, center, output_folder, resolution=args.resolution,
                              fov_y=args.fov_y, white_background=args.white_background)


if __name__ == "__main__":
    main()
