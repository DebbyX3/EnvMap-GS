"""Render a cubemap of a Gaussian Splatting model from the scene center.

Example, from code/GS-firstPass, after aligning the model (see docs/environment_map.md):

    python create_cubemap.py -m <first pass output>

writes the six faces and their cross layout (cubemap_cross.png) to <first pass output>/envmap/cubemap/.
"""

import os
import math
import types
import argparse
import numpy as np
import torch
import torchvision
from tqdm import tqdm
from PIL import Image as PILImage

from scene.cameras import Camera
from gaussian_renderer import render
from envmap_utils import add_input_arguments, background_color, load_gaussians, resolve_inputs, scene_center


def create_look_at_view_matrix(camera_center, target, up):
    """World-to-view matrix of a camera at camera_center looking at target (lookAt style)."""
    forward = target - camera_center
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        if abs(forward[1]) < 0.99:
            right = np.cross(forward, [0, 1, 0])
        else:
            right = np.cross(forward, [1, 0, 0])
    right = right / np.linalg.norm(right)
    new_up = np.cross(right, forward)
    R = np.stack([right, new_up, -forward], axis=0)
    C2W = np.identity(4)
    C2W[:3, :3] = R.T
    C2W[:3, 3] = camera_center
    W2C = np.linalg.inv(C2W)
    return torch.tensor(W2C, dtype=torch.float32).cuda()


# The 6 faces of the cubemap (target, up)
CUBEMAP_FACES = {
    'px': {'target': [1, 0, 0], 'up': [0, 1, 0]},   # Right
    'nx': {'target': [-1, 0, 0], 'up': [0, 1, 0]},  # Left
    'py': {'target': [0, 1, 0], 'up': [0, 0, -1]},  # Up (forward is -Z)
    'ny': {'target': [0, -1, 0], 'up': [0, 0, 1]},  # Down (forward is +Z)
    'pz': {'target': [0, 0, 1], 'up': [0, 1, 0]},   # Back
    'nz': {'target': [0, 0, -1], 'up': [0, 1, 0]}   # Front
}


def create_cubemap(gaussians, center_np, output_folder, resolution=2048, white_background=False):
    pipeline = types.SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False,
                                     debug=False, antialiasing=False)
    background = background_color(white_background)
    os.makedirs(output_folder, exist_ok=True)

    with torch.no_grad():
        for name, face_params in tqdm(CUBEMAP_FACES.items(), desc="Rendering the cubemap faces"):
            target_vec = np.array(face_params['target'])
            up_vec = np.array(face_params['up'])
            world_view_transform_gpu = create_look_at_view_matrix(center_np, center_np + target_vec, up_vec)

            # The Camera constructor uses NumPy, so R and T go to the CPU
            R_cpu = world_view_transform_gpu[:3, :3].T.cpu().numpy()
            T_cpu = world_view_transform_gpu[:3, 3].cpu().numpy()
            FoV = math.pi / 2.0
            dummy_pil_image = PILImage.new('RGB', (resolution, resolution), (0, 0, 0))

            synthetic_camera = Camera(
                colmap_id=0, R=R_cpu, T=T_cpu, FoVx=FoV, FoVy=FoV, image=dummy_pil_image,
                image_name=name, uid=0, data_device="cuda", resolution=(resolution, resolution),
                depth_params=None, invdepthmap=None
            )
            synthetic_camera.image_width = resolution
            synthetic_camera.image_height = resolution

            rendering = render(synthetic_camera, gaussians, pipeline, background)["render"]
            torchvision.utils.save_image(rendering, os.path.join(output_folder, f"{name}.png"))

    stitch_cubemap(output_folder, resolution)
    print(f"Saved the faces and cubemap_cross.png to: {output_folder}")


def stitch_cubemap(path, res):
    faces = {name: PILImage.open(os.path.join(path, f"{name}.png")) for name in ['px', 'nx', 'py', 'ny', 'pz', 'nz']}
    cross_layout = PILImage.new('RGB', (res * 4, res * 3))
    cross_layout.paste(faces['nx'], (0, res))
    cross_layout.paste(faces['pz'], (res, res))
    cross_layout.paste(faces['px'], (res * 2, res))
    cross_layout.paste(faces['nz'], (res * 3, res))
    cross_layout.paste(faces['py'], (res, 0))
    cross_layout.paste(faces['ny'], (res, res * 2))
    cross_layout.save(os.path.join(path, "cubemap_cross.png"))


def main():
    parser = argparse.ArgumentParser(description="Render a cubemap of a Gaussian Splatting model from the scene center. "
                                                 "The faces are written to the cubemap/ subfolder of the output folder.")
    add_input_arguments(parser)
    parser.add_argument("-r", "--resolution", type=int, default=2048, help="Resolution of each square face.")
    parser.add_argument("--sh_degree", type=int, default=0, help="Spherical harmonics degree (default 0 = view independent colors).")
    parser.add_argument("--white_background", action="store_true", help="White instead of black background.")
    args = parser.parse_args()

    ply, cameras_json, output_folder = resolve_inputs(args)
    gaussians = load_gaussians(ply, args.sh_degree)
    center = scene_center(cameras_json, args.scene_center)
    create_cubemap(gaussians, center, os.path.join(output_folder, "cubemap"), args.resolution, args.white_background)


if __name__ == "__main__":
    main()
