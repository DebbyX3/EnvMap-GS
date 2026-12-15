"""
Write the Masked Background Images used by the first Gaussian Splatting pass
(paper, Sec. 3.1.2).

For every training image, all pixels whose Distance-from-Center (DFC) is below
the foreground/background threshold Ri are made transparent (alpha = 0). The
output folder is '<save_folder>_<Ri>'.

Ri is given with --threshold. To choose it, use choose_threshold.py: the heuristic
of the paper, or a window where Ri is picked by clicking on the DFC maps.

The value used is printed as '__THRESHOLD__:<Ri>' so that other scripts can parse it.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image


def distance_map_path(distance_maps_folder, image_name):
    return os.path.join(distance_maps_folder, Path(image_name).stem + "_distance.npz")


def load_distance_map(path):
    return np.load(path)["distance"]


def write_background_images(images, distance_maps_folder, threshold, save_folder):
    os.makedirs(save_folder, exist_ok=True)

    for subdir, file in images:
        path = distance_map_path(distance_maps_folder, file)
        if not os.path.exists(path):
            print(f"Distance map not found for image {file}, skipping.")
            continue

        distance_map = load_distance_map(path)
        # Background = pixels at a distance >= Ri from the scene center.
        alpha = np.where(distance_map >= threshold, 255, 0).astype(np.uint8)

        rgb = np.array(Image.open(os.path.join(subdir, file)).convert("RGB"))
        Image.fromarray(np.dstack((rgb, alpha))).save(os.path.join(save_folder, file))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distance_maps_folder", type=str, required=True, help="Folder with the '<image>_distance.npz' DFC maps.")
    parser.add_argument("--images_folder", type=str, required=True, help="Folder with the (undistorted) training images.")
    parser.add_argument("--save_folder", type=str, required=True, help="Output folder prefix; '_<Ri>' is appended.")
    parser.add_argument("--threshold", type=float, required=True,
                        help="Foreground/background threshold Ri, in meters (see choose_threshold.py).")
    args = parser.parse_args()

    images = sorted(
        (subdir, file)
        for subdir, _, files in os.walk(args.images_folder)
        for file in files
    )

    print(f"__THRESHOLD__:{args.threshold}", flush=True)
    write_background_images(images, args.distance_maps_folder, args.threshold, f"{args.save_folder}_{args.threshold}")


if __name__ == "__main__":
    main()
