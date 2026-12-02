import argparse
import re
from pathlib import Path

from PIL import Image, ImageOps


SPLITS = {
    "vaihingen": {
        "train": {1, 3, 5, 7, 11, 13, 15, 17, 21, 23, 26, 28, 30, 32, 34, 37},
        "test": {2, 4, 6, 8, 10, 12, 14, 16, 20, 22, 24, 27, 29, 31, 33, 35, 38},
    },
    "potsdam": {
        "train": {
            "2_10", "2_11", "2_12", "3_10", "3_11", "3_12",
            "4_10", "4_11", "4_12", "5_10", "5_11", "5_12",
            "6_10", "6_11", "6_12", "6_7", "6_8", "6_9",
            "7_10", "7_11", "7_12", "7_7", "7_8", "7_9",
        },
        "test": {
            "2_13", "2_14", "3_13", "3_14", "4_13", "4_14", "4_15",
            "5_13", "5_14", "5_15", "6_13", "6_14", "6_15", "7_13",
        },
    },
}


def index_images(directory, dataset):
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    result = {}
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in {".tif", ".tiff"}:
            continue
        pattern = r"\d+(?!.*\d)" if dataset == "vaihingen" else r"\d+_\d+"
        match = re.search(pattern, path.stem)
        if not match:
            continue
        key = int(match.group()) if dataset == "vaihingen" else match.group()
        if key in result:
            raise ValueError(f"Duplicate source ID {key} in {directory}")
        result[key] = path
    return result


def process_image(image_path, mask_paths, output_root, mode, dataset):
    with Image.open(image_path) as image_file:
        image = image_file.convert("RGB")
    masks = {}
    for name, mask_path in mask_paths.items():
        with Image.open(mask_path) as mask_file:
            masks[name] = mask_file.convert("RGB")
        if masks[name].size != image.size:
            raise ValueError(f"Image and mask dimensions differ: {image_path} and {mask_path}")
    width, height = image.size
    size = 1024
    if width < size or height < size:
        raise ValueError(f"Image is smaller than {size} pixels: {image_path}")
    stride = 512 if mode == "train" else 1024
    transforms = [lambda im: im]
    if dataset == "vaihingen" and mode == "train":
        transforms.extend([ImageOps.flip, ImageOps.mirror])
    counter = 0
    for transform in transforms:
        transformed_image = transform(image)
        transformed_masks = {name: transform(mask) for name, mask in masks.items()}
        for y in range(0, height, stride):
            for x in range(0, width, stride):
                left, top = min(x, width - size), min(y, height - size)
                box = (left, top, left + size, top + size)
                stem = f"{image_path.stem}_{counter}"
                image_path_out = output_root / mode / "images_1024" / f"{stem}.tif"
                image_path_out.parent.mkdir(parents=True, exist_ok=True)
                transformed_image.crop(box).save(image_path_out)
                for name, mask in transformed_masks.items():
                    mask_path_out = output_root / mode / name / f"{stem}.png"
                    mask_path_out.parent.mkdir(parents=True, exist_ok=True)
                    mask.crop(box).save(mask_path_out)
                counter += 1
    return counter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(SPLITS))
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--mask-dir", required=True, type=Path)
    parser.add_argument("--eroded-mask-dir", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()

    images = index_images(args.image_dir, args.dataset)
    full_masks = index_images(args.mask_dir, args.dataset)
    eroded_masks = index_images(args.eroded_mask_dir, args.dataset)
    for mode, expected in SPLITS[args.dataset].items():
        selected = sorted(expected & images.keys())
        if not selected:
            raise ValueError(f"No {mode} source images found")
        missing = expected - images.keys()
        if missing:
            print(f"{mode}: missing source IDs {sorted(missing)}")
        needed = full_masks.keys() if mode == "train" else full_masks.keys() & eroded_masks.keys()
        absent_masks = set(selected) - needed
        if absent_masks:
            raise FileNotFoundError(f"Missing {mode} masks for source IDs {sorted(absent_masks)}")
        output = args.output_root / mode
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {output}")

    for mode, expected in SPLITS[args.dataset].items():
        for key in sorted(expected & images.keys()):
            mask_paths = {"masks_1024": full_masks[key]}
            if mode == "test":
                mask_paths = {"masks_1024": eroded_masks[key], "masks_1024_RGB": full_masks[key]}
            count = process_image(images[key], mask_paths, args.output_root, mode, args.dataset)
            print(f"{mode} {key}: {count} patches")


if __name__ == "__main__":
    main()
