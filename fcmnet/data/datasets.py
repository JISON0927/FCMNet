import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from .labels import (
    PAD_MASK_RGB,
    is_loveda,
    label_to_flow,
    load_label,
    load_loveda_label,
    open_mask_as_rgb,
    rgb_to_label,
)


def normalize_img_tensor(img):
    return TF.normalize(TF.to_tensor(img), mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


class RSTrainDataset(Dataset):
    def __init__(self, img_paths, mask_paths, cfg):
        self.images, self.masks = list(img_paths), list(mask_paths)
        self.cfg = cfg
        self.crop_size = cfg['crop_size']
        self.ignore_index = cfg['ignore_index']
        self.loveda = is_loveda(cfg)
        self.num_class = int(cfg['num_class'])

    def __len__(self):
        return len(self.images)

    def _open_mask(self, path):
        if self.loveda:
            return Image.fromarray(load_loveda_label(path, self.ignore_index).astype(np.uint8))
        return open_mask_as_rgb(path)

    def _mask_to_label(self, mask):
        if self.loveda:
            return np.array(mask).astype(np.int64)
        return rgb_to_label(np.array(mask), self.ignore_index)

    def _random_crop(self, img, mask, size):
        w, h = img.size
        if h < size or w < size:
            pw, ph = max(size - w, 0), max(size - h, 0)
            img = TF.pad(img, [0, 0, pw, ph], fill=0)
            mask = TF.pad(mask, [0, 0, pw, ph], fill=(int(self.ignore_index) if self.loveda else PAD_MASK_RGB))
            w, h = img.size
        top, left = random.randint(0, h - size), random.randint(0, w - size)
        return TF.crop(img, top, left, size, size), TF.crop(mask, top, left, size, size)

    def _scale_jitter_crop(self, img, mask, cs):
        lo, hi = self.cfg['scale_jitter_range']
        s = random.uniform(lo, hi)
        w, h = img.size
        nw, nh = max(int(w * s), cs), max(int(h * s), cs)
        return self._random_crop(img.resize((nw, nh), Image.BILINEAR), mask.resize((nw, nh), Image.NEAREST), cs)

    def _random_aug(self, img, mask):
        if random.random() < 0.5:
            img, mask = TF.hflip(img), TF.hflip(mask)
        if random.random() < 0.5:
            img, mask = TF.vflip(img), TF.vflip(mask)
        k = random.randint(0, 3)
        if k > 0:
            img, mask = TF.rotate(img, 90 * k), TF.rotate(mask, 90 * k)
        if random.random() < 0.4:
            img = TF.adjust_brightness(img, 1.0 + random.uniform(-0.25, 0.25))
            img = TF.adjust_contrast(img, 1.0 + random.uniform(-0.25, 0.25))
            img = TF.adjust_saturation(img, 1.0 + random.uniform(-0.20, 0.20))
            img = TF.adjust_hue(img, random.uniform(-0.1, 0.1))
        if random.random() < 0.25:
            img = TF.gaussian_blur(img, kernel_size=3)
        if random.random() < 0.2:
            img = TF.adjust_gamma(img, gamma=1.0 + random.uniform(-0.3, 0.3))
        return img, mask

    def _random_erasing(self, t):
        if random.random() >= self.cfg['random_erasing_prob']:
            return t
        sl, sh, r1 = self.cfg['random_erasing_sl'], self.cfg['random_erasing_sh'], self.cfg['random_erasing_r1']
        _, H, W = t.shape
        for _ in range(10):
            area = random.uniform(sl, sh) * H * W
            ratio = random.uniform(r1, 1.0 / r1)
            eh, ew = int(round((area * ratio) ** 0.5)), int(round((area / ratio) ** 0.5))
            if eh < H and ew < W:
                y0, x0 = random.randint(0, H - eh), random.randint(0, W - ew)
                t[:, y0:y0 + eh, x0:x0 + ew] = 0.0
                break
        return t

    def _load_pair(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        mask = self._open_mask(self.masks[idx])
        cs = self.crop_size
        if self.cfg['use_scale_jitter'] and random.random() < 0.5:
            img, mask = self._scale_jitter_crop(img, mask, cs)
        else:
            img, mask = self._random_crop(img, mask, cs)
        return self._random_aug(img, mask)

    def _pack(self, img, label):
        t = normalize_img_tensor(img)
        if self.cfg['use_random_erasing']:
            t = self._random_erasing(t)
        return (t, torch.from_numpy(label).long(),
                torch.from_numpy(label_to_flow(label, self.num_class)))

    def __getitem__(self, idx):
        img, mask = self._load_pair(idx)
        return self._pack(img, self._mask_to_label(mask))


class RSCopyPasteDataset(RSTrainDataset):
    CAR_CLASS = 4
    PASTE_ON = {0, 5}
    MIN_AREA, MAX_AREA = 60, 6000

    def __init__(self, img_paths, mask_paths, cfg, p_paste=0.5):
        super().__init__(img_paths, mask_paths, cfg)
        self.p_paste = p_paste
        self.bank_size = int(cfg['msaug_bank_size'])
        self._bank = []
        self._empty_src = set()

    def _harvest(self, src_idx, max_take=4):
        if src_idx in self._empty_src:
            return
        label = rgb_to_label(np.array(open_mask_as_rgb(self.masks[src_idx])), self.ignore_index)
        car = (label == self.CAR_CLASS).astype(np.uint8)
        if car.sum() < self.MIN_AREA:
            self._empty_src.add(src_idx)
            return
        n, cc, stats, _ = cv2.connectedComponentsWithStats(car, connectivity=8)
        cands = [i for i in range(1, n) if self.MIN_AREA <= stats[i, cv2.CC_STAT_AREA] <= self.MAX_AREA]
        if not cands:
            self._empty_src.add(src_idx)
            return
        img_np = np.array(Image.open(self.images[src_idx]).convert('RGB'))
        random.shuffle(cands)
        for i in cands[:max_take]:
            x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
            w0, h0 = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            m = cc[y0:y0 + h0, x0:x0 + w0] == i
            self._bank.append((img_np[y0:y0 + h0, x0:x0 + w0].copy(), m.copy()))
        self._bank = self._bank[-self.bank_size:]

    def _get_instance(self):
        if len(self._bank) < 8 and len(self.images) > 1:
            self._harvest(random.randrange(len(self.images)))
        if not self._bank:
            return None, None
        return self._bank[random.randrange(len(self._bank))]

    def _paste_car(self, tgt_img, tgt_label, src_patch, car_mask):
        H, W = tgt_label.shape
        paste_ok = np.isin(tgt_label, list(self.PASTE_ON))
        if paste_ok.sum() < 200:
            return tgt_img, tgt_label
        scale = random.uniform(0.7, 1.4)
        sh, sw = src_patch.shape[:2]
        nh, nw = max(4, int(sh * scale)), max(4, int(sw * scale))
        if nh >= H or nw >= W:
            return tgt_img, tgt_label
        src_r = cv2.resize(src_patch, (nw, nh), interpolation=cv2.INTER_LINEAR)
        msk_r = cv2.resize(car_mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
        if msk_r.sum() < 10:
            return tgt_img, tgt_label
        ys, xs = np.where(paste_ok)
        tgt_img, tgt_label = tgt_img.copy(), tgt_label.copy()
        for _ in range(10):
            j = random.randrange(len(ys))
            y0 = int(np.clip(int(ys[j]) - nh // 2, 0, H - nh))
            x0 = int(np.clip(int(xs[j]) - nw // 2, 0, W - nw))
            if float((paste_ok[y0:y0 + nh, x0:x0 + nw] & msk_r).sum()) < 0.7 * float(msk_r.sum()):
                continue
            tgt_img[y0:y0 + nh, x0:x0 + nw][msk_r] = src_r[msk_r]
            tgt_label[y0:y0 + nh, x0:x0 + nw][msk_r] = self.CAR_CLASS
            break
        return tgt_img, tgt_label

    def __getitem__(self, idx):
        img, mask = self._load_pair(idx)
        img_np, label = np.array(img), self._mask_to_label(mask)
        if random.random() < self.p_paste and len(self.images) > 1:
            patch, cmask = self._get_instance()
            if patch is not None:
                img_np, label = self._paste_car(img_np, label, patch, cmask)
        return self._pack(Image.fromarray(img_np), label)


class RSValDataset(Dataset):
    def __init__(self, img_paths, mask_paths, cfg):
        self.images, self.masks = list(img_paths), list(mask_paths)
        self.cfg = cfg
        self.names = [Path(path).stem for path in self.images]
        if is_loveda(cfg) and len(set(self.names)) < len(self.names):
            self.names = [
                f"{Path(path).parents[1].name}_{name}"
                for path, name in zip(self.images, self.names)
            ]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        label = load_label(self.masks[idx], self.cfg)
        return normalize_img_tensor(img), torch.from_numpy(label).long(), self.names[idx]


class LoveDATestDataset(Dataset):
    def __init__(self, images):
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        path, region = self.images[idx]
        img = Image.open(path).convert("RGB")
        return normalize_img_tensor(img), region, Path(path).stem
