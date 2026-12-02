import tempfile
import unittest
from pathlib import Path

from PIL import Image

from fcmnet.config import CONFIG, apply_dataset_preset
from fcmnet.data import build_dataloader
from fcmnet.data.datasets import LoveDATestDataset
from fcmnet.data.splits import list_loveda_test_images
from fcmnet.data.splits import list_pairs


class DataSplitTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def pair(self, parent, name, loveda=False):
        images = parent / ("images_png" if loveda else "images")
        masks = parent / ("masks_png" if loveda else "masks")
        images.mkdir(parents=True, exist_ok=True)
        masks.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 40), "white").save(images / name)
        Image.new("L", (40, 40), 1).save(masks / name)

    def config(self, dataset):
        cfg = apply_dataset_preset(CONFIG, dataset)
        cfg.update(data_root=str(self.root), num_workers=0, crop_size=32, train_batch_size=2)
        return cfg

    def test_isprs_original_directories(self):
        for dataset in ("vaihingen", "potsdam"):
            with self.subTest(dataset=dataset):
                cfg = self.config(dataset)
                self.pair(self.root / "train", "train1.png")
                self.pair(self.root / "train", "train2.png")
                self.pair(self.root / "test", "test1.png")
                train = build_dataloader(cfg, "train")
                validation = build_dataloader(cfg, "val")
                self.assertEqual(len(train.dataset), 2)
                self.assertEqual(tuple(next(iter(train))[0].shape), (2, 3, 32, 32))
                self.assertEqual(validation.dataset.images, list_pairs(cfg, "test")[0])
                self.assertEqual(Path(validation.dataset.images[0]).name, "test1.png")
                self.assertEqual(tuple(validation.dataset[0][0].shape), (3, 40, 40))

    def test_loveda_original_directories(self):
        cfg = self.config("loveda")
        for region in ("Urban", "Rural"):
            self.pair(self.root / "Train" / region, "train.png", loveda=True)
            self.pair(self.root / "Val" / region, "test.png", loveda=True)
        train = build_dataloader(cfg, "train")
        validation = build_dataloader(cfg, "val")
        self.assertEqual(len(train.dataset), 2)
        self.assertEqual(tuple(next(iter(train))[0].shape), (2, 3, 32, 32))
        self.assertEqual(validation.dataset.images, list_pairs(cfg, "test")[0])
        self.assertEqual({validation.dataset[i][2] for i in range(2)}, {"Urban_test", "Rural_test"})

    def test_missing_data(self):
        with self.assertRaises(FileNotFoundError):
            list_pairs(self.config("vaihingen"), "train")

    def test_loveda_unlabeled_test(self):
        cfg = self.config("loveda")
        for region in ("Urban", "Rural"):
            directory = self.root / "Test" / region / "images_png"
            directory.mkdir(parents=True)
            Image.new("RGB", (40, 40), "white").save(directory / "same.png")
        dataset = LoveDATestDataset(list_loveda_test_images(cfg))
        self.assertEqual(len(dataset), 2)
        self.assertEqual({(dataset[i][1], dataset[i][2]) for i in range(2)},
                         {("Urban", "same"), ("Rural", "same")})
        self.assertEqual(tuple(dataset[0][0].shape), (3, 40, 40))
