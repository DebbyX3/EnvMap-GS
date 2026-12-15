"""
Split a folder of images into a training set and a test set.

By default the split is random: 80% train, 20% test. With --train_list and
--test_list the split is read from two text files instead (one file name per
line), e.g. to reproduce the split of a published dataset.

Images are copied to '<parent>/train/input' and '<parent>/test', where <parent>
is the parent folder of --input_folder. The script refuses to run if these
folders already contain images, so that two different splits are never mixed
(which would put test images in the training set).
"""

import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}


def list_images(folder):
    return sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)


def read_list(list_file):
    """Image names in a split file: one per line; empty lines and lines starting with '#' are ignored."""
    lines = Path(list_file).read_text(encoding="utf-8-sig").splitlines()
    return [Path(line.strip()).name for line in lines if line.strip() and not line.strip().startswith("#")]


def split_from_lists(images, train_list, test_list):
    """
    Assign the images to train and test following the two split files.

    Names are matched without extension, so the lists still work after the
    JPG -> PNG conversion of the pipeline.
    """
    by_stem = {}
    for img in images:
        by_stem.setdefault(img.stem, []).append(img)
    ambiguous = sorted(stem for stem, files in by_stem.items() if len(files) > 1)
    if ambiguous:
        raise SystemExit(f"Several images share the same name with different extensions: {ambiguous[:5]}")

    train_stems = [Path(name).stem for name in read_list(train_list)]
    test_stems = [Path(name).stem for name in read_list(test_list)]

    in_both = sorted(set(train_stems) & set(test_stems))
    if in_both:
        raise SystemExit(f"{len(in_both)} images are in both split files, e.g. {in_both[:5]}")
    missing = sorted(stem for stem in set(train_stems) | set(test_stems) if stem not in by_stem)
    if missing:
        raise SystemExit(f"{len(missing)} images of the split files are not in the input folder, e.g. {missing[:5]}")

    unlisted = sorted(set(by_stem) - set(train_stems) - set(test_stems))
    if unlisted:
        print(f"[WARNING] {len(unlisted)} images are in neither split file and are not used, e.g. {unlisted[:5]}")

    train_images = [by_stem[stem][0] for stem in sorted(set(train_stems))]
    test_images = [by_stem[stem][0] for stem in sorted(set(test_stems))]
    return train_images, test_images


def random_split(images, test_fraction, seed):
    shuffled = list(images)
    random.Random(seed).shuffle(shuffled)
    split_index = int(test_fraction * len(shuffled))
    return shuffled[split_index:], shuffled[:split_index]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_folder", type=str, required=True, help="Input folder containing images.")
    parser.add_argument("--test_fraction", type=float, default=0.2, help="Fraction of images used for testing (random split).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed, to get a reproducible random split.")
    parser.add_argument("--train_list", type=str, default=None, help="Text file with the names of the training images.")
    parser.add_argument("--test_list", type=str, default=None, help="Text file with the names of the test images.")
    args = parser.parse_args()

    if (args.train_list is None) != (args.test_list is None):
        parser.error("--train_list and --test_list must be given together.")
    use_lists = args.train_list is not None
    if use_lists and args.seed is not None:
        parser.error("--seed only applies to the random split, not to --train_list/--test_list.")

    source_dir = Path(args.input_folder)
    test_dir = source_dir.parent / "test"
    train_dir = source_dir.parent / "train" / "input"

    for folder in (test_dir, train_dir):
        if folder.is_dir() and list_images(folder):
            raise SystemExit(
                f"'{folder}' already contains images. Delete '{test_dir}' and '{train_dir}' "
                "to create a new split, or skip this step."
            )

    all_images = list_images(source_dir)
    if use_lists:
        train_images, test_images = split_from_lists(all_images, args.train_list, args.test_list)
    else:
        train_images, test_images = random_split(all_images, args.test_fraction, args.seed)

    test_dir.mkdir(exist_ok=True, parents=True)
    train_dir.mkdir(exist_ok=True, parents=True)
    for img in test_images:
        shutil.copy(img, test_dir / img.name)
    for img in train_images:
        shutil.copy(img, train_dir / img.name)

    print(f"Total images: {len(all_images)} ({'split files' if use_lists else 'random split'})")
    print(f"Copied {len(test_images)} images to: {test_dir}")
    print(f"Copied {len(train_images)} images to: {train_dir}")


if __name__ == "__main__":
    main()
