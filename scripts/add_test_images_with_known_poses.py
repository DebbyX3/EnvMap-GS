"""
Create the evaluation folder of the pipeline from test images whose poses are already
known (e.g. a synthetic Blender capture), instead of registering them with COLMAP
(register_new_images_colmap.py).

The test folder must contain:
  - images/                       the test images
  - the COLMAP model of the test cameras (cameras and images, .txt or .bin), in the
    folder itself or in sparse/0. Its 3D points are not needed.

The poses must be in the same reference frame as the training COLMAP model, which is
the case when both come from the same Blender scene and the training model was
triangulated with the Blender poses kept fixed.

The output folder gets images/ and sparse/0/ (cameras.bin, images.bin and an empty
points3D.bin) with the test cameras only, as render.py expects.
"""

import argparse
import os
import shutil
import sys

import numpy as np

from utils.read_write_model import (
    read_cameras_binary,
    read_cameras_text,
    read_images_binary,
    read_images_text,
    write_cameras_binary,
    write_images_binary,
    write_points3D_binary,
)

# Camera models render.py can use: undistorted images only
SUPPORTED_CAMERA_MODELS = ("PINHOLE", "SIMPLE_PINHOLE")


def find_file(folder, name):
    """Path of 'name' in 'folder', ignoring the case (e.g. points3d.txt / points3D.txt)."""
    if not os.path.isdir(folder):
        return None
    for f in os.listdir(folder):
        if f.lower() == name.lower():
            return os.path.join(folder, f)
    return None


def read_test_model(test_folder):
    """Cameras and images of the test model, from the folder itself or from sparse/0."""
    for folder in (test_folder, os.path.join(test_folder, "sparse", "0")):
        for ext, read_cameras, read_images in ((".bin", read_cameras_binary, read_images_binary),
                                               (".txt", read_cameras_text, read_images_text)):
            cameras_file = find_file(folder, "cameras" + ext)
            images_file = find_file(folder, "images" + ext)
            if cameras_file and images_file:
                print(f"Reading the test cameras from {cameras_file} and {images_file}")
                return read_cameras(cameras_file), read_images(images_file)
    sys.exit(f"No COLMAP model (cameras and images, .txt or .bin) found in '{test_folder}' or in its 'sparse/0' folder.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test_folder", required=True, help="Folder with 'images' and the COLMAP model of the test cameras.")
    parser.add_argument("--output_folder", required=True, help="Evaluation folder to create (e.g. <dataset>/register_test_in_train).")
    args = parser.parse_args()

    test_images_folder = os.path.join(args.test_folder, "images")
    if not os.path.isdir(test_images_folder):
        sys.exit(f"Folder not found: '{test_images_folder}'.")

    cameras, images = read_test_model(args.test_folder)

    unsupported = sorted({cam.model for cam in cameras.values() if cam.model not in SUPPORTED_CAMERA_MODELS})
    if unsupported:
        sys.exit(f"Camera models {unsupported} are not supported: the test images must be undistorted "
                 f"({' or '.join(SUPPORTED_CAMERA_MODELS)} cameras).")

    # Keep only the cameras whose image is in images/
    available = set(os.listdir(test_images_folder))
    missing = sorted(img.name for img in images.values() if os.path.basename(img.name) not in available)
    if missing:
        print(f"[WARNING] {len(missing)} test cameras have no image in '{test_images_folder}' and are skipped, e.g. {missing[:5]}")
    kept = sorted((img for img in images.values() if os.path.basename(img.name) in available), key=lambda img: img.name)
    if not kept:
        sys.exit("No test camera has its image: nothing to evaluate.")

    # Start from an empty folder: images left by an earlier run would be evaluated too
    output_images = os.path.join(args.output_folder, "images")
    output_sparse = os.path.join(args.output_folder, "sparse", "0")
    for folder in (output_images, os.path.join(args.output_folder, "sparse")):
        shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(output_images)
    os.makedirs(output_sparse)

    # Sequential image ids, no 2D points (the model has no 3D points)
    output_images_model = {}
    for new_id, img in enumerate(kept, start=1):
        name = os.path.basename(img.name)
        shutil.copy2(os.path.join(test_images_folder, name), os.path.join(output_images, name))
        output_images_model[new_id] = img._replace(id=new_id, name=name, xys=np.zeros((0, 2)),
                                                   point3D_ids=np.zeros(0, dtype=int))
    used_cameras = {img.camera_id for img in kept}
    output_cameras = {cam_id: cam for cam_id, cam in cameras.items() if cam_id in used_cameras}

    write_cameras_binary(output_cameras, os.path.join(output_sparse, "cameras.bin"))
    write_images_binary(output_images_model, os.path.join(output_sparse, "images.bin"))
    write_points3D_binary({}, os.path.join(output_sparse, "points3D.bin"))

    print(f"Saved {len(output_images_model)} test images with their known poses to '{args.output_folder}'")


if __name__ == "__main__":
    main()
