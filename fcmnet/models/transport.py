import torch
import torch.nn.functional as F


def _base_grid(h, w, device):
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h * 2.0 - 1.0
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w * 2.0 - 1.0
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    return torch.stack([gx, gy], dim=-1)


def _width(width, ref):
    if torch.is_tensor(width):
        w = width.float()
        if w.dim() == 4 and w.shape[-2:] != ref.shape[-2:]:
            w = F.interpolate(w, size=ref.shape[-2:], mode='bilinear', align_corners=False)
        return w
    return float(width)


def flow_offsets(fl, width, interior_cut=0.0):
    f = fl.float()
    e = torch.sigmoid(f[:, :1])
    v = f[:, 1:3]
    v = v / v.norm(dim=1, keepdim=True).clamp_min(1.0)
    if interior_cut and 0.0 < float(interior_cut) < 1.0:
        c = float(interior_cut)
        strength = (c - e).clamp_min(0.0) / c
    else:
        strength = 1.0 - e
    return e, strength * _width(width, f) * v


def flow_sample(src, off, size):
    h, w = int(size[0]), int(size[1])
    o = off.float()
    grid = _base_grid(h, w, src.device).unsqueeze(0) + torch.stack(
        [o[:, 1] * (2.0 / w), o[:, 0] * (2.0 / h)], dim=-1)
    return F.grid_sample(src.float(), grid, mode='bilinear', padding_mode='border', align_corners=False)


def flow_transport(logits, fl, width, steps=2, return_off=False, interior_cut=0.0):
    B, _, H, W = logits.shape
    f = F.interpolate(fl.float(), size=(H, W), mode='bilinear', align_corners=False)
    _, off = flow_offsets(f, width, interior_cut=interior_cut)
    scale = torch.tensor([2.0 / W, 2.0 / H], device=logits.device, dtype=torch.float32)
    pos = _base_grid(H, W, logits.device).unsqueeze(0).expand(B, -1, -1, -1)
    steps = max(1, int(steps))
    for k in range(steps):
        o = off if k == 0 else F.grid_sample(off, pos, mode='bilinear', padding_mode='border', align_corners=False)
        pos = pos + torch.stack([o[:, 1], o[:, 0]], dim=-1) * scale / steps
    out = F.grid_sample(logits.float(), pos, mode='bilinear', padding_mode='border', align_corners=False).to(logits.dtype)
    return (out, off) if return_off else out
