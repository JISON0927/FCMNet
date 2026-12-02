import math
import numpy as np
import prettytable
import torch
import torch.nn.functional as F


class ConfusionMatrix:
    def __init__(self, num_classes):
        self.n = int(num_classes)
        self.reset()

    def reset(self):
        self._cm = None

    @property
    def cm(self):
        return np.zeros((self.n, self.n), np.int64) if self._cm is None else self._cm.cpu().numpy()

    @torch.no_grad()
    def update(self, pred, target):
        p = pred.reshape(-1).long()
        t = target.reshape(-1).to(p.device).long()
        m = (t >= 0) & (t < self.n)
        idx = torch.where(m, t * self.n + p.clamp(0, self.n - 1), torch.full_like(t, self.n * self.n))
        binc = torch.bincount(idx, minlength=self.n * self.n + 1)[:self.n * self.n].reshape(self.n, self.n)
        self._cm = binc if self._cm is None else self._cm + binc.to(self._cm.device)

    def compute(self, left=0, right=None):
        right = self.n if right is None else right
        cm = self.cm.astype(np.float64)
        eps = 1e-9
        tp = np.diag(cm)
        fp, fn, sup = cm.sum(0) - tp, cm.sum(1) - tp, cm.sum(1)
        iou = tp / np.maximum(tp + fp + fn, eps)
        prec = tp / np.maximum(tp + fp, eps)
        rec = tp / np.maximum(tp + fn, eps)
        f1 = 2 * prec * rec / np.maximum(prec + rec, eps)
        total = max(cm.sum(), eps)
        oa = float(tp.sum() / total)
        pe = float((cm.sum(0) * cm.sum(1)).sum() / total ** 2)
        slc = slice(left, right)
        present = sup[slc] > 0
        mean = lambda v: float(np.mean(v[slc][present])) if present.any() else 0.0
        freq = sup / max(sup.sum(), eps)
        return {'iou': iou, 'precision': prec, 'recall': rec, 'f1': f1, 'oa': oa,
                'kappa': float((oa - pe) / max(1.0 - pe, eps)), 'miou': mean(iou), 'mf1': mean(f1),
                'mprec': mean(prec), 'mrec': mean(rec), 'fwiou': float(np.sum(freq[slc] * iou[slc]))}


def inner_boundary(m, d):
    k = 2 * d + 1
    bg = F.pad(1.0 - m, (d, d, d, d), value=1.0)
    bg = F.max_pool2d(bg, kernel_size=(1, k), stride=1)
    bg = F.max_pool2d(bg, kernel_size=(k, 1), stride=1)
    return (m > 0.5) & (bg > 0.5)


class BoundaryIoU:
    def __init__(self, num_classes, dilation_ratio=0.02):
        self.n = int(num_classes)
        self.ratio = float(dilation_ratio)
        self.width = None
        self.reset()

    def reset(self):
        self.inter = self.union = None

    @torch.no_grad()
    def update(self, pred, target):
        target = target.to(pred.device)
        h, w = pred.shape[-2:]
        d = max(1, int(round(self.ratio * math.sqrt(h * h + w * w))))
        self.width = d
        valid = ((target >= 0) & (target < self.n)).unsqueeze(1)
        cls = torch.arange(self.n, device=pred.device).view(1, -1, 1, 1)
        g = (target.unsqueeze(1) == cls).float()
        pc = ((pred.unsqueeze(1) == cls) & valid).float()
        gb = inner_boundary(g, d) & valid
        pb = inner_boundary(pc, d) & valid
        i = (gb & pb).sum(dim=(0, 2, 3)).double()
        u = (gb | pb).sum(dim=(0, 2, 3)).double()
        self.inter = i if self.inter is None else self.inter + i
        self.union = u if self.union is None else self.union + u

    def compute(self, left=0, right=None):
        right = self.n if right is None else right
        inter, union = self.inter.cpu().numpy(), self.union.cpu().numpy()
        biou = np.where(union > 0, inter / np.maximum(union, 1e-9), np.nan)
        sl = biou[left:right]
        sl = sl[~np.isnan(sl)]
        return {'biou': np.nan_to_num(biou), 'mbiou': float(sl.mean()) if sl.size else 0.0}


def metric_table(m, cfg):
    tbl = prettytable.PrettyTable()
    tbl.field_names = ['Class', 'OA', 'Precision', 'Recall', 'F1_Score', 'IOU']
    for i, cls in enumerate(cfg['class_name']):
        tbl.add_row([cls, '--', round(float(m['precision'][i]), 4), round(float(m['recall'][i]), 4),
                     round(float(m['f1'][i]), 4), round(float(m['iou'][i]), 4)])
    tbl.add_row(['total', round(m['oa'], 4), round(m['mprec'], 4), round(m['mrec'], 4),
                 round(m['mf1'], 4), round(m['miou'], 4)])
    return tbl
