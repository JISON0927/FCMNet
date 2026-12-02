import cv2
import json
import numpy as np
import os
import prettytable
import torch
from tqdm import tqdm

from fcmnet.checkpoint import load_eval_network
from fcmnet.data import build_dataloader, label_to_flow
from fcmnet.inference import _logits
from fcmnet.metrics import BoundaryIoU, ConfusionMatrix


FTH_BANDS = ((0, 2), (2, 4), (4, 8), (8, 16), (16, 1e9))


@torch.no_grad()
def diagnose_fth(cfg, ckpt_path, which='auto', out_json=None):
    net, src, device = load_eval_network(cfg, ckpt_path, which)
    if net.flow_pred is None:
        print('[diag_fth] FTH is disabled in this configuration (use_flow=False).')
        return None

    n = int(cfg['num_class'])
    L, R = cfg['eval_label_id_left'], cfg['eval_label_id_right']
    cm_b, cm_f = ConfusionMatrix(n), ConfusionMatrix(n)
    bi_b, bi_f = BoundaryIoU(n, cfg['biou_dilation_ratio']), BoundaryIoU(n, cfg['biou_dilation_ratio'])
    keys = ('valid', 'base_ok', 'final_ok', 'changed', 'w2r', 'r2w')
    band = {b: dict.fromkeys(keys, 0) for b in FTH_BANDS}
    ign_px = tot_px = ign_thin = 0
    gate_sum = gate_n = 0.0

    for image, mask, _ in tqdm(build_dataloader(cfg, 'test'), desc='diag_fth'):
        image, mask = image.to(device), mask.to(device)
        final = _logits(net, image)
        base = torch.nan_to_num(net.base_logits.float(), nan=0.0, posinf=10.0, neginf=-10.0)
        if 'gate_mean' in net.fth_stats:
            gate_sum += float(net.fth_stats['gate_mean'])
            gate_n += 1
        pb, pf = base.argmax(dim=1), final.argmax(dim=1)
        cm_b.update(pb, mask)
        cm_f.update(pf, mask)
        bi_b.update(pb, mask)
        bi_f.update(pf, mask)
        for i in range(mask.shape[0]):
            lab = mask[i].cpu().numpy()
            valid = (lab >= 0) & (lab < n)
            tot_px += lab.size
            ign = ~valid
            ign_px += int(ign.sum())
            if ign.any() and valid.any():
                d2v = cv2.distanceTransform(ign.astype(np.uint8), cv2.DIST_L2, 3)
                ign_thin += int((d2v[ign] <= 3.0).sum())
            D = label_to_flow(lab, n)[0]
            b_ok = (pb[i].cpu().numpy() == lab) & valid
            f_ok = (pf[i].cpu().numpy() == lab) & valid
            chg = (pb[i] != pf[i]).cpu().numpy() & valid
            for lo, hi in FTH_BANDS:
                sel = valid & (D >= lo) & (D < hi)
                st = band[(lo, hi)]
                st['valid'] += int(sel.sum())
                st['base_ok'] += int((b_ok & sel).sum())
                st['final_ok'] += int((f_ok & sel).sum())
                st['changed'] += int((chg & sel).sum())
                st['w2r'] += int((chg & sel & ~b_ok & f_ok).sum())
                st['r2w'] += int((chg & sel & b_ok & ~f_ok).sum())

    mb, mf = cm_b.compute(L, R), cm_f.compute(L, R)
    bb, bf = bi_b.compute(L, R), bi_f.compute(L, R)
    print(f'\n[diag_fth] dataset={cfg["dataset"]} weights={src} tta=none ckpt={ckpt_path}')
    print(f'  Before transport: mIoU={mb["miou"] * 100:.2f} mBIoU={bb["mbiou"] * 100:.2f} OA={mb["oa"] * 100:.2f}')
    print(f'  After transport: mIoU={mf["miou"] * 100:.2f} mBIoU={bf["mbiou"] * 100:.2f} OA={mf["oa"] * 100:.2f}')
    print(f'  FTH inference contribution: mIoU {100 * (mf["miou"] - mb["miou"]):+.2f}  '
          f'mBIoU {100 * (bf["mbiou"] - bb["mbiou"]):+.2f}')
    tb = prettytable.PrettyTable(['Class', 'IoU Before transport', 'IoU After transport', 'Δ'])
    for c in range(L, R):
        tb.add_row([cfg['class_name'][c], f'{100 * mb["iou"][c]:.2f}', f'{100 * mf["iou"][c]:.2f}',
                    f'{100 * (mf["iou"][c] - mb["iou"][c]):+.2f}'])
    print(tb)
    tb = prettytable.PrettyTable(['Boundary distance (px)', 'Pixels %', 'Before accuracy %', 'After accuracy %', 'Changed %', 'Wrong to correct', 'Correct to wrong', 'Net corrections'])
    nv = max(1, sum(v['valid'] for v in band.values()))
    rows = []
    for (lo, hi), st in band.items():
        v = max(1, st['valid'])
        name = f'[{lo:g},{hi:g})' if hi < 1e8 else f'≥{lo:g}'
        row = dict(band=name, frac=100 * st['valid'] / nv, base_acc=100 * st['base_ok'] / v,
                   final_acc=100 * st['final_ok'] / v, changed=100 * st['changed'] / v,
                   w2r=st['w2r'], r2w=st['r2w'], net=st['w2r'] - st['r2w'])
        rows.append(row)
        tb.add_row([name, f'{row["frac"]:.2f}', f'{row["base_acc"]:.2f}', f'{row["final_acc"]:.2f}',
                    f'{row["changed"]:.3f}', row['w2r'], row['r2w'], row['net']])
    print(tb)
    ign_ratio = ign_px / max(1, tot_px)
    thin_ratio = ign_thin / max(1, ign_px)
    print(f'  Ignored test pixels: {100 * ign_ratio:.2f}%, within 3px of valid pixels: {100 * thin_ratio:.1f}%')
    if ign_ratio > 0.02 and thin_ratio > 0.8:
        print('  Test labels may be eroded, excluding boundary pixels from evaluation. '
              'Use test_mask_dir to evaluate against complete labels.')
    if gate_n:
        print(f'  Mean gate activation {gate_sum / gate_n:.3f}')
    out = dict(weights=src, ckpt=ckpt_path, miou_base=mb['miou'], miou_final=mf['miou'],
               mbiou_base=bb['mbiou'], mbiou_final=bf['mbiou'], bands=rows,
               iou_base={cfg['class_name'][c]: float(mb['iou'][c]) for c in range(n)},
               iou_final={cfg['class_name'][c]: float(mf['iou'][c]) for c in range(n)},
               ignore_ratio=ign_ratio, ignore_thin_ratio=thin_ratio,
               gate_mean=(gate_sum / gate_n) if gate_n else None)
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    return out
