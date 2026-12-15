"""
Convert all the images of a folder to PNG.

The pipeline needs PNG images: the masked background images of the first pass
have an alpha channel, which JPG cannot store. JPG (and any other format below)
is converted to RGB PNG; images that are already PNG are copied unchanged.
"""

import argparse
import os
import shutil
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".tif", ".webp"}


def convert_to_png(input_folder, output_folder):
    images = sorted(f for f in Path(input_folder).iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise SystemExit(f"No images found in '{input_folder}'.")

    stems = [f.stem for f in images]
    duplicates = sorted({s for s in stems if stems.count(s) > 1})
    if duplicates:
        raise SystemExit(f"Several images share the same name with different extensions: {duplicates[:5]}")

    os.makedirs(output_folder, exist_ok=True)
    for src in images:
        dst = Path(output_folder) / (src.stem + ".png")
        if src.suffix.lower() == ".png":
            shutil.copy2(src, dst)
        else:
            Image.open(src).convert("RGB").save(dst)
            print(f"Converted {src.name} -> {dst.name}")
    print(f"{len(images)} images written to '{output_folder}'.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_folder", type=str, required=True, help="Folder with the input images.")
    parser.add_argument("--output_folder", type=str, required=True, help="Folder for the PNG images.")
    args = parser.parse_args()
    convert_to_png(args.input_folder, args.output_folder)


if __name__ == "__main__":
    main()
