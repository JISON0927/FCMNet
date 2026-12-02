from torch.utils.data import DataLoader

from .datasets import LoveDATestDataset, RSCopyPasteDataset, RSTrainDataset, RSValDataset
from .labels import is_loveda
from .splits import list_loveda_test_images, list_pairs


def build_dataloader(cfg, mode="train"):
    if mode == "online_test":
        if not is_loveda(cfg):
            raise ValueError("Online test is available for LoveDA only")
        dataset = LoveDATestDataset(list_loveda_test_images(cfg))
        workers = max(1, cfg["num_workers"] // 2)
        return DataLoader(dataset, batch_size=1, num_workers=workers, pin_memory=True,
                          shuffle=False, persistent_workers=workers > 0)
    images, masks = list_pairs(cfg, mode)
    training = mode == "train"
    workers = cfg["num_workers"]
    batch_size = cfg["train_batch_size"] if training else 1
    if not training:
        dataset = RSValDataset(images, masks, cfg)
        workers = max(1, workers // 2)
    elif cfg["use_msaug"] and not is_loveda(cfg):
        dataset = RSCopyPasteDataset(images, masks, cfg, p_paste=cfg["msaug_p_paste"])
    else:
        dataset = RSTrainDataset(images, masks, cfg)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=True,
        shuffle=training,
        drop_last=training,
        persistent_workers=workers > 0,
    )
