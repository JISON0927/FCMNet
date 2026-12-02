import torch
import torch.nn as nn
import torch.nn.functional as F


def class_width_map(label, class_width, default_width, ignore_index):
    nc = class_width.numel()
    ok = (label >= 0) & (label < nc) & (label != ignore_index)
    w = class_width.to(label.device).float()[label.clamp(0, nc - 1)]
    return torch.where(ok, w, torch.full_like(w, float(default_width))).unsqueeze(1)


def flow_loss(preds, flow_gt, width_map=None):
    D = flow_gt[:, :1].float()
    u = flow_gt[:, 1:3].float()
    valid = (D > 0).float()
    terms = []
    for pred, width in preds:
        h, w = pred.shape[-2:]
        wd = width_map.float() if width is None else float(width)
        near = (D < wd).float() * valid
        v = F.adaptive_avg_pool2d(valid, (h, w))
        den = v.clamp_min(1e-6)
        e_t = F.adaptive_avg_pool2d((D / wd).clamp(0.0, 1.0) * valid, (h, w)) / den
        nr = F.adaptive_avg_pool2d(near, (h, w)) / den
        u_t = F.adaptive_avg_pool2d(u * near, (h, w)) / den
        m = (v > 0.5).float()
        p = pred.float()
        le = (F.binary_cross_entropy_with_logits(p[:, :1], e_t, reduction='none') * m).sum() / m.sum().clamp_min(1.0)
        wv = m * (0.1 + nr)
        lv = (((p[:, 1:3] - u_t) ** 2).sum(dim=1, keepdim=True) * wv).sum() / wv.sum().clamp_min(1e-6)
        terms.append(le + lv)
    return torch.stack(terms).mean()


def lovasz_softmax(logits, target, ignore_index=-1):
    C = logits.shape[1]
    prob = logits.float().softmax(dim=1).permute(1, 0, 2, 3).reshape(C, -1)
    t = target.reshape(-1)
    valid = ((t >= 0) & (t < C) & (t != ignore_index)).float()
    fg = (t.unsqueeze(0) == torch.arange(C, device=t.device).unsqueeze(1)).float() * valid
    err = (fg - prob).abs() * valid
    err_s, order = torch.sort(err, dim=1, descending=True)
    fg_s = torch.gather(fg, 1, order)
    gts = fg_s.sum(dim=1, keepdim=True)
    jac = 1.0 - (gts - fg_s.cumsum(dim=1)) / (gts + (1.0 - fg_s).cumsum(dim=1)).clamp_min(1e-12)
    grad = torch.cat([jac[:, :1], jac[:, 1:] - jac[:, :-1]], dim=1)
    loss_c = (err_s * grad).sum(dim=1)
    present = (gts.squeeze(1) > 0).float()
    return (loss_c * present).sum() / present.sum().clamp_min(1.0)


class SegLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n = int(cfg['num_class'])
        self.ignore_index = int(cfg['ignore_index'])
        self.gamma = float(cfg['focal_gamma'])
        self.label_smoothing = float(cfg['label_smoothing'])
        self.dice_weight = float(cfg['dice_weight'])
        self.lovasz_weight = float(cfg['lovasz_weight'])
        self.register_buffer('class_weights', torch.tensor(cfg['class_weights'], dtype=torch.float32))

    def focal(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.class_weights.to(logits.device),
                             ignore_index=self.ignore_index, label_smoothing=self.label_smoothing, reduction='none')
        valid = target != self.ignore_index
        if not bool(valid.any()):
            return logits.sum() * 0.0
        pt = torch.exp(-ce.clamp(max=30.0))
        return (((1.0 - pt) ** self.gamma) * ce)[valid].mean()

    def dice(self, logits, target):
        valid = target != self.ignore_index
        if not bool(valid.any()):
            return logits.sum() * 0.0
        oh = F.one_hot(torch.where(valid, target, torch.zeros_like(target)), self.n).permute(0, 3, 1, 2).float()
        vm = valid.unsqueeze(1).float()
        prob = F.softmax(logits.float(), dim=1) * vm
        oh = oh * vm
        inter = (prob * oh).sum(dim=(0, 2, 3))
        union = prob.sum(dim=(0, 2, 3)) + oh.sum(dim=(0, 2, 3))
        dice = (2 * inter + 1.0) / (union + 1.0)
        present = oh.sum(dim=(0, 2, 3)) > 0
        return 1.0 - dice[present].mean()

    def forward(self, logits, target):
        l_f, l_d = self.focal(logits, target), self.dice(logits, target)
        total = l_f + self.dice_weight * l_d
        out = {'focal_loss': l_f.detach(), 'dice_loss': l_d.detach()}
        if self.lovasz_weight > 0:
            l_l = lovasz_softmax(logits, target, self.ignore_index)
            total = total + self.lovasz_weight * l_l
            out['lovasz_loss'] = l_l.detach()
        out['total_loss'] = total
        return out
