from pathlib import Path


def _index_files(directory, extensions):
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing data directory: {directory}")
    indexed = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in extensions:
            if path.stem in indexed:
                raise ValueError(f"Duplicate sample name in {directory}: {path.stem}")
            indexed[path.stem] = path
    return indexed


def _pairs(image_dir, mask_dir, extensions):
    images = _index_files(image_dir, extensions)
    masks = _index_files(mask_dir, extensions)
    missing = images.keys() - masks.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} masks in {mask_dir}, including {min(missing)}")
    return [(images[key], masks[key]) for key in sorted(images)]


def _discover(cfg, train):
    root = Path(cfg["data_root"])
    if cfg["dataset_format"].lower() == "loveda":
        location = root / ("Train" if train else "Val")
        pairs = []
        for region in ("Rural", "Urban"):
            base = location / region
            if base.is_dir():
                pairs.extend(_pairs(base / "images_png", base / "masks_png", {".png"}))
    else:
        location = root / ("train" if train else "test")
        images = location / "images_1024"
        masks = location / "masks_1024"
        if not images.is_dir():
            images = location / "images"
        if not masks.is_dir():
            masks = location / "masks"
        if not train and cfg.get("test_mask_dir"):
            masks = Path(cfg["test_mask_dir"])
        pairs = _pairs(images, masks, {".tif", ".tiff", ".png"})
    if not pairs:
        raise FileNotFoundError(f"No image/mask pairs in {location}")
    return pairs


def list_pairs(cfg, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split}")
    pairs = _discover(cfg, train=split == "train")
    return [str(image) for image, _ in pairs], [str(mask) for _, mask in pairs]


def list_loveda_test_images(cfg):
    root = Path(cfg["data_root"]) / "Test"
    images = []
    for region in ("Urban", "Rural"):
        directory = root / region / "images_png"
        if directory.is_dir():
            images.extend((str(path), region) for path in sorted(directory.glob("*.png")))
    if not images:
        raise FileNotFoundError(f"No LoveDA test images found in {root}")
    return images
