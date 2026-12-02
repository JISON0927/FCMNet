import cv2
import numpy as np
from PIL import Image


ISPRS_COLORMAP = {
    (255, 255, 255): 0, (0, 0, 255): 1, (0, 255, 255): 2,
    (0, 255, 0): 3, (255, 255, 0): 4, (255, 0, 0): 5,
}
LABEL_TO_RGB = {v: k for k, v in ISPRS_COLORMAP.items()}
PAD_MASK_RGB = (128, 128, 128)
LOVEDA_LABEL_TO_RGB = {
    0: (255, 255, 255), 1: (255, 0, 0), 2: (255, 255, 0), 3: (0, 0, 255),
    4: (159, 129, 183), 5: (0, 255, 0), 6: (255, 195, 128),
}
FLOW_DMAX = 64.0


def is_loveda(cfg):
    return str(cfg.get('dataset_format', 'isprs')).lower() == 'loveda'


def load_loveda_label(path, ignore_index=7):
    m = np.array(Image.open(path).convert('L')).astype(np.int32)
    m[m == 0] = ignore_index + 1
    m -= 1
    return m.astype(np.int64)


def open_mask_as_rgb(path):
    m = Image.open(path)
    if m.mode == 'RGB':
        return m
    if m.mode == 'RGBA':
        return m.convert('RGB')
    if m.mode == 'P':
        rgb = np.array(m.convert('RGB'))
        known = np.zeros(rgb.shape[:2], dtype=bool)
        for c in ISPRS_COLORMAP:
            known |= np.all(rgb == np.array(c, dtype=np.uint8), axis=-1)
        if known.mean() > 0.5:
            return Image.fromarray(rgb)
    arr = np.array(m)
    if arr.ndim == 2:
        idx = arr.astype(np.int64)
        rgb = np.full(idx.shape + (3,), PAD_MASK_RGB, dtype=np.uint8)
        for k, c in LABEL_TO_RGB.items():
            rgb[idx == k] = np.array(c, dtype=np.uint8)
        return Image.fromarray(rgb)
    return m.convert('RGB')


def rgb_to_label(mask_rgb, ignore_index=-1):
    label = np.full(mask_rgb.shape[:2], ignore_index, dtype=np.int64)
    for rgb, idx in ISPRS_COLORMAP.items():
        label[np.all(mask_rgb == np.array(rgb, dtype=np.uint8), axis=-1)] = idx
    return label


def load_label(path, cfg):
    if is_loveda(cfg):
        return load_loveda_label(path, cfg['ignore_index'])
    return rgb_to_label(np.array(open_mask_as_rgb(path)), cfg['ignore_index'])


def label2rgb(mask, table):
    rgb = np.zeros(mask.shape + (3,), dtype=np.uint8)
    for cls_id, val in table.items():
        rgb[mask == cls_id] = np.array(val, dtype=np.uint8)
    return rgb


def label_to_flow(label, num_class):
    H, W = label.shape
    valid = (label >= 0) & (label < int(num_class))
    out = np.zeros((3, H, W), dtype=np.float32)
    for c in np.unique(label[valid]):
        m = label == c
        if m.all():
            out[0][m] = FLOW_DMAX
            continue
        dist, lab = cv2.distanceTransformWithLabels(m.astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
        zero = ~m
        lut = np.zeros(int(lab.max()) + 1, dtype=np.int64)
        lut[lab[zero]] = np.flatnonzero(zero)
        ys, xs = np.nonzero(m)
        idx = lut[lab[ys, xs]]
        d = dist[ys, xs]
        vy = (ys - idx // W).astype(np.float32)
        vx = (xs - idx % W).astype(np.float32)
        nrm = np.sqrt(vy * vy + vx * vx) + 1e-6
        near = d < FLOW_DMAX
        out[0, ys, xs] = np.minimum(d, FLOW_DMAX)
        out[1, ys, xs] = np.where(near, vy / nrm, 0.0)
        out[2, ys, xs] = np.where(near, vx / nrm, 0.0)
    return out
