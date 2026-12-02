import torch
import torch.nn.functional as F


@torch.no_grad()
def _logits(net, x, transport=True):
    return torch.nan_to_num(net(x, transport=transport).float(), nan=0.0, posinf=10.0, neginf=-10.0)


@torch.no_grad()
def _tta(net, x, scales, transforms):
    H, W = x.shape[-2:]
    acc, n = None, 0
    has_fth = getattr(net, 'flow_pred', None) is not None and getattr(net, 'use_flow', False)
    fl_1x = gate_1x = None
    for s in scales:
        xs = x if s == 1.0 else F.interpolate(x, scale_factor=s, mode='bilinear', align_corners=False)
        for flip, rot in transforms:
            xi = torch.flip(xs, flip) if flip else xs
            if rot:
                xi = torch.rot90(xi, k=rot, dims=[2, 3])
            lo = _logits(net, xi, transport=not has_fth)
            if has_fth and s == 1.0 and not flip and not rot:
                fl_1x = getattr(net, 'last_fth_fl', None)
                gate_1x = getattr(net, 'last_fth_gate_raw', None)
            if rot:
                lo = torch.rot90(lo, k=-rot, dims=[2, 3])
            if flip:
                lo = torch.flip(lo, flip)
            if lo.shape[-2:] != (H, W):
                lo = F.interpolate(lo, size=(H, W), mode='bilinear', align_corners=False)
            p = F.softmax(lo, dim=1)
            acc = p if acc is None else acc + p
            n += 1
    prob = acc / n
    if has_fth and fl_1x is not None:
        ens_logits = prob.clamp_min(1e-6).log()
        pad_img, H0, W0 = net._pad(x)
        ph, pw = pad_img.shape[-2] - H0, pad_img.shape[-1] - W0
        if ph or pw:
            ens_logits = F.pad(ens_logits, (0, pw, 0, ph), mode='replicate')
        ens_moved = net.apply_fth_on_logits(ens_logits, fl_1x, gate_1x)[..., :H0, :W0]
        prob = F.softmax(ens_moved, dim=1)
    return prob


D4 = [(None, 0), ([3], 0), ([2], 0), ([2, 3], 0), (None, 1), ([3], 1), ([2], 1), ([2, 3], 1)]


FLIPS = [(None, 0), ([3], 0), ([2], 0), ([2, 3], 0)]


@torch.no_grad()
def infer_sliding(net, x, cfg):
    cs, stride = cfg['eval_crop_size'], cfg['eval_stride']
    _, _, oh, ow = x.shape
    ph, pw = max(cs - oh, 0), max(cs - ow, 0)
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='reflect' if oh > ph and ow > pw else 'replicate')
    _, _, H, W = x.shape
    sigma = cs * cfg['gaussian_sigma_ratio']
    yy, xx = torch.meshgrid(torch.arange(cs, device=x.device, dtype=torch.float32),
                            torch.arange(cs, device=x.device, dtype=torch.float32), indexing='ij')
    kernel = torch.exp(-((xx - cs // 2) ** 2 + (yy - cs // 2) ** 2) / (2 * sigma ** 2))[None, None]
    ys = sorted(set(list(range(0, H - cs + 1, stride)) + [H - cs]))
    xs = sorted(set(list(range(0, W - cs + 1, stride)) + [W - cs]))
    prob, weight = None, torch.zeros((1, 1, H, W), device=x.device)
    flips = FLIPS if cfg['tta_use_flip'] else [(None, 0)]
    for y in ys:
        for x0 in xs:
            p = _tta(net, x[:, :, y:y + cs, x0:x0 + cs], cfg['tta_scales'], flips)
            if prob is None:
                prob = torch.zeros((1, p.shape[1], H, W), device=x.device)
            prob[:, :, y:y + cs, x0:x0 + cs] += p * kernel
            weight[:, :, y:y + cs, x0:x0 + cs] += kernel
    return (prob / weight.clamp_min(1e-6))[:, :, :oh, :ow]


@torch.no_grad()
def infer_one(net, x, mode, cfg):
    if mode == 'none':
        return F.softmax(_logits(net, x), dim=1)
    if mode == 'd4':
        return _tta(net, x, cfg['ttach_d4_scales'], D4)
    if mode == 'ms_tta':
        return _tta(net, x, cfg['tta_scales'], FLIPS if cfg['tta_use_flip'] else [(None, 0)])
    if mode == 'sliding':
        return infer_sliding(net, x, cfg)
    raise ValueError(f'Unknown inference mode: {mode}')
