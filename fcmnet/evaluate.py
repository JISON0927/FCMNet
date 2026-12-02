import cv2
import json
import numpy as np
import os
import time
import torch
from tqdm import tqdm

from fcmnet.checkpoint import load_eval_network
from fcmnet.config import ISPRS_DATASETS
from fcmnet.data import LABEL_TO_RGB, LOVEDA_LABEL_TO_RGB, build_dataloader, label2rgb
from fcmnet.inference import infer_one
from fcmnet.metrics import BoundaryIoU, ConfusionMatrix, metric_table


def save_mask(mask, dataset, out_dir, name):
    table = LABEL_TO_RGB if dataset in ISPRS_DATASETS else LOVEDA_LABEL_TO_RGB
    path = os.path.join(out_dir, f'{name}.png')
    if not cv2.imwrite(path, cv2.cvtColor(label2rgb(mask, table), cv2.COLOR_RGB2BGR)):
        raise OSError(f'Could not write prediction to {path}')


def online_test_model(cfg, ckpt_path, tta='d4', out_dir=None, which='auto'):
    net, src, device = load_eval_network(cfg, ckpt_path, which)
    out_dir = out_dir or os.path.join(cfg['exp_name'], 'online_figs')
    loader = build_dataloader(cfg, 'online_test')
    with torch.no_grad():
        for image, regions, names in tqdm(loader, desc=f'Online testing [{tta}]'):
            pred = infer_one(net, image.to(device), tta, cfg).argmax(dim=1)
            for mask, region, name in zip(pred, regions, names):
                region_dir = os.path.join(out_dir, region)
                os.makedirs(region_dir, exist_ok=True)
                path = os.path.join(region_dir, f'{name}.png')
                if not cv2.imwrite(path, mask.cpu().numpy().astype(np.uint8)):
                    raise OSError(f'Could not write prediction to {path}')
    print(f'Predictions saved: {out_dir} (weights={src})')


def test_model(cfg, ckpt_path, tta='d4', out_dir=None, which='auto', save_preds=True, metrics_json=None):
    net, src, device = load_eval_network(cfg, ckpt_path, which)
    print(f'[Test] dataset={cfg["dataset"]} tta={tta} weights={src}')

    save_preds = save_preds and bool(cfg['save_preds'])
    out_dir = out_dir or os.path.join(cfg['exp_name'], f'figs_{tta}_{src}')
    cm = ConfusionMatrix(cfg['num_class'])
    bi = BoundaryIoU(cfg['num_class'], cfg['biou_dilation_ratio'])
    if save_preds:
        os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    loader = build_dataloader(cfg, 'test')
    with torch.no_grad():
        for image, mask, names in tqdm(loader, desc=f'Testing [{tta}]'):
            image, mask = image.to(device), mask.to(device)
            pred = infer_one(net, image, tta, cfg).argmax(dim=1)
            cm.update(pred, mask)
            bi.update(pred, mask)
            if save_preds:
                for mask_pred, name in zip(pred, names):
                    save_mask(mask_pred.cpu().numpy().astype(np.uint8), cfg['dataset'], out_dir, name)
    dt = time.time() - t0

    L, R = cfg['eval_label_id_left'], cfg['eval_label_id_right']
    m = cm.compute(L, R)
    b = bi.compute(L, R)
    tbl = metric_table(m, cfg)
    line = (f"OA={m['oa']:.4f} mIoU={m['miou']:.4f} mF1={m['mf1']:.4f} Kappa={m['kappa']:.4f} "
            f"FWIoU={m['fwiou']:.4f} mBIoU(d={bi.width}px)={b['mbiou']:.4f}")
    print(tbl)
    print(line)
    print(f'Inference time: {dt:.1f}s | average {dt / max(len(loader), 1):.3f}s/img')
    os.makedirs(cfg['exp_name'], exist_ok=True)
    with open(os.path.join(cfg['exp_name'], 'eval_metric.txt'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} tta={tta} weights={src} ckpt={ckpt_path}\n{line}\n{tbl}\n')

    if save_preds:
        print(f'Predictions saved: {out_dir}')

    if metrics_json:
        out = {k: m[k] for k in ('oa', 'miou', 'mf1', 'kappa', 'fwiou')}
        out.update(mbiou=b['mbiou'], tta=tta, weights=src, ckpt=ckpt_path)
        for i, cls in enumerate(cfg['class_name']):
            out[f'iou_{cls}'] = float(m['iou'][i])
            out[f'f1_{cls}'] = float(m['f1'][i])
            out[f'biou_{cls}'] = float(b['biou'][i])
        os.makedirs(os.path.dirname(os.path.abspath(metrics_json)), exist_ok=True)
        with open(metrics_json, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    return m
