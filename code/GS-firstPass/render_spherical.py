"""Render an equirectangular (360 degree) image of a Gaussian Splatting model in a single pass.

It uses the spherical camera of the 360 degree rasterizer in code/submodules/diff-gaussian-rasterization-360
(see ENVMAPGS_CHANGES.md there). Unlike the slit-scan map of create_cylMap_v5.py, it covers the whole
sphere, poles included, but it is not the method of the paper.

Example, from code/GS-firstPass, after aligning the model (see docs/environment_map.md):

    python render_spherical.py -m <first pass output>

writes <first pass output>/envmap/spherical_sh-0.png.
"""

import argparse
import math
import os

import torch
import torchvision
from diff_gaussian_rasterization_360 import GaussianRasterizationSettings, GaussianRasterizer

from envmap_utils import add_input_arguments, background_color, load_gaussians, resolve_inputs, scene_center


def render_equirectangular(gaussians, center, width, height, background, scale_modifier=1.0):
    center = torch.tensor(center, dtype=torch.float32, device="cuda")
    # World to camera: p -> R (p - center), with R a rotation of 180 degrees around the Y axis, so that the
    # columns of the image have the same longitudes as the slit-scan maps of create_cylMap_v5.py.
    # The rasterizer reads the matrix transposed, as in 3DGS.
    rotation = torch.diag(torch.tensor([-1.0, 1.0, -1.0], device="cuda"))
    viewmatrix = torch.eye(4, dtype=torch.float32, device="cuda")
    viewmatrix[:3, :3] = rotation.T
    viewmatrix[3, :3] = -(rotation @ center)
    # With tan = pi / 4 the rasterizer uses width / (2 pi) and height / pi pixels per radian,
    # i.e. the scale of an equirectangular image.
    tan = math.pi / 4
    settings = GaussianRasterizationSettings(
        image_height=height, image_width=width, tanfovx=tan, tanfovy=tan, bg=background,
        scale_modifier=scale_modifier, viewmatrix=viewmatrix, projmatrix=viewmatrix,
        sh_degree=gaussians.active_sh_degree, campos=center, prefiltered=False, spherical=True, debug=False)
    rasterizer = GaussianRasterizer(raster_settings=settings)
    xyz = gaussians.get_xyz
    color, _ = rasterizer(means3D=xyz, means2D=torch.zeros_like(xyz), opacities=gaussians.get_opacity,
                          shs=gaussians.get_features, scales=gaussians.get_scaling,
                          rotations=gaussians.get_rotation)
    return color.clamp(0, 1)


def main():
    parser = argparse.ArgumentParser(description="Render an equirectangular (360 degree) image of a Gaussian "
                                                 "Splatting model, from the scene center.")
    add_input_arguments(parser)
    parser.add_argument("--width", type=int, default=8192, help="Image width; the height is half of it (default 8192x4096).")
    parser.add_argument("--sh_degree", type=int, default=0,
                        help="Spherical harmonics degree (default 0 = view independent colors, as the baked maps).")
    parser.add_argument("--scale_modifier", type=float, default=1.0, help="Scale factor applied to every Gaussian.")
    parser.add_argument("--white_background", action="store_true", help="White instead of black background.")
    parser.add_argument("--output_name", default=None, help="Output file name (default: spherical_sh-<degree>.png).")
    args = parser.parse_args()

    ply, cameras_json, output_folder = resolve_inputs(args)
    gaussians = load_gaussians(ply, args.sh_degree)
    center = scene_center(cameras_json, args.scene_center)

    with torch.no_grad():
        image = render_equirectangular(gaussians, center, args.width, args.width // 2,
                                       background_color(args.white_background), args.scale_modifier)

    output_file = os.path.join(output_folder, args.output_name or f"spherical_sh-{gaussians.active_sh_degree}.png")
    torchvision.utils.save_image(image, output_file)
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    main()
