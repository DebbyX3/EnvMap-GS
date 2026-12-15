"""
Remove the background Gaussians from a second pass PLY.

The second pass model contains both the (frozen) background Gaussians of the
first pass and the new foreground Gaussians. This script writes a PLY with only
the foreground, by dropping every Gaussian that also appears, identical, in the
first pass PLY. Useful to combine the foreground with a baked environment map.
"""

import argparse
import os

import numpy as np
from plyfile import PlyData, PlyElement


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--second_pass_ply", required=True, help="point_cloud.ply of the second pass (foreground + background).")
    parser.add_argument("--first_pass_ply", required=True, help="point_cloud.ply of the first pass (background).")
    parser.add_argument("--output_ply", default=None, help="Output PLY with the foreground Gaussians only; default: "
                        "point_cloud_foreground_only.ply next to --second_pass_ply.")
    args = parser.parse_args()
    if args.output_ply is None:
        args.output_ply = os.path.join(os.path.dirname(os.path.abspath(args.second_pass_ply)), "point_cloud_foreground_only.ply")

    print(f"Loading second pass PLY: {args.second_pass_ply}")
    ply_second = PlyData.read(args.second_pass_ply)
    print(f"Loading first pass PLY: {args.first_pass_ply}")
    ply_first = PlyData.read(args.first_pass_ply)

    gauss_second = ply_second.elements[0].data
    background = set(ply_first.elements[0].data.tolist())
    print(f"Gaussians in the second pass: {len(gauss_second)}")
    print(f"Gaussians in the first pass: {len(background)}")

    keep = np.array([g not in background for g in gauss_second.tolist()], dtype=bool)
    foreground = gauss_second[keep]
    print(f"Foreground Gaussians kept: {len(foreground)}")

    print(f"Writing {args.output_ply}")
    element = PlyElement.describe(foreground, ply_second.elements[0].name)
    PlyData([element], text=False).write(args.output_ply)


if __name__ == "__main__":
    main()
