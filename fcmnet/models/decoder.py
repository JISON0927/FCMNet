import torch
import torch.nn as nn
import torch.nn.functional as F

from fcmnet.models.frequency import FrequencySplit, Rot4Scan
from fcmnet.models.layers import LayerNorm2d, group_norm
from fcmnet.models.transport import flow_offsets, flow_sample


def _rel(delta, base):
    with torch.no_grad():
        return delta.detach().float().norm() / base.detach().float().norm().clamp_min(1e-6)


class ResidualRefine(nn.Module):
    def __init__(self, channels, expand=2):
        super().__init__()
        hid = int(channels * expand)
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.norm = group_norm(channels)
        self.pw1 = nn.Conv2d(channels, hid, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(hid, channels, 1)
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)
        self.rel = None

    def forward(self, x):
        d = self.pw2(self.act(self.pw1(self.norm(self.dw(x))))).to(x.dtype)
        self.rel = _rel(d, x)
        return x + d


class CascodeEnhancement(nn.Module):
    def __init__(self, in_ch, out_ch, deep_ch, dim=256, d_state=16, cutoff=0.25, learn_cutoff=True, mlp_ratio=2.0,
                 scan_mode='rot4', hf_bypass=True):
        super().__init__()
        self.norm_raw = group_norm(in_ch)
        self.norm_deep = group_norm(deep_ch)
        self.proj_in = nn.Conv2d(in_ch + deep_ch, dim, 1, bias=False)
        self.norm1 = LayerNorm2d(dim)
        self.freq = FrequencySplit(dim, cutoff, learn_cutoff)
        self.hf_gain = nn.Parameter(torch.zeros(dim)) if hf_bypass else None
        self.inp = nn.Conv2d(dim, dim, 1)
        self.scan = Rot4Scan(dim, d_state=d_state, scan_mode=scan_mode)
        self.out = nn.Conv2d(dim, dim, 1)
        self.norm2 = LayerNorm2d(dim)
        hid = int(round(dim * float(mlp_ratio)))
        self.mlp = nn.Sequential(nn.Conv2d(dim, hid, 1), nn.GELU(), nn.Conv2d(hid, dim, 1))
        self.proj_out = nn.Conv2d(dim, out_ch, 1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, f_raw, deep_up):
        x0 = self.proj_in(torch.cat([self.norm_raw(f_raw), self.norm_deep(deep_up.to(f_raw.dtype))], dim=1))
        xn = self.norm1(x0)
        lo = self.freq.lowpass(xn)
        src = lo if self.hf_gain is None else lo + self.hf_gain.view(1, -1, 1, 1).to(lo.dtype) * (xn - lo)
        z = self.out(self.scan(self.inp(src)))
        x1 = x0 + z.to(x0.dtype)
        x2 = x1 + self.mlp(self.norm2(x1)).to(x1.dtype)
        return self.proj_out(x2 - x0)


class CascodeCompensation(nn.Module):
    def __init__(self, skip_in_ch, channels, dim=128, cutoff=0.25, learn_cutoff=True, flow_width=2.0, stride=4):
        super().__init__()
        C = channels
        self.flow_width = float(flow_width)
        self.flow_width_px = float(flow_width) * float(stride)
        self.hf_in = nn.Sequential(nn.Conv2d(skip_in_ch, dim, 1, bias=False), group_norm(dim))
        self.freq = FrequencySplit(dim, cutoff, learn_cutoff)
        hid = max(dim // 2, 16)
        self.flow_pred = nn.Sequential(
            nn.Conv2d(dim + C, hid, 3, padding=1, bias=False), group_norm(hid), nn.GELU(),
            nn.Conv2d(hid, 3, 1))
        nn.init.zeros_(self.flow_pred[-1].weight)
        nn.init.zeros_(self.flow_pred[-1].bias)
        self.hf_proj = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False), group_norm(dim), nn.GELU(),
            nn.Conv2d(dim, C, 1))
        nn.init.zeros_(self.hf_proj[-1].weight)
        nn.init.zeros_(self.hf_proj[-1].bias)
        ghid = max(C // 2, 8)
        self.hf_gate = nn.Sequential(
            nn.Conv2d(C + dim + 1, ghid, 1, bias=False), group_norm(ghid), nn.GELU(),
            nn.Conv2d(ghid, C, 3, padding=1))
        self.last_flow = None
        self.last_hi = None
        self.rel = None
        self.rel_flow = None

    def forward(self, skip_aligned, skip_raw, deep):
        size = skip_aligned.shape[-2:]
        up0 = F.interpolate(deep, size=size, mode='bilinear', align_corners=False)
        _, hi = self.freq(self.hf_in(skip_raw))
        self.last_hi = hi
        fl = self.flow_pred(torch.cat([hi, up0.detach().to(hi.dtype)], dim=1))
        self.last_flow = fl
        e, off = flow_offsets(fl, self.flow_width)
        up = flow_sample(deep, off, size).to(up0.dtype)
        self.rel_flow = _rel(up - up0, up0)
        b = (1.0 - e).to(up.dtype)
        out = skip_aligned + up
        g = torch.sigmoid(self.hf_gate(torch.cat([up, hi.abs().to(up.dtype), b], dim=1)))
        comp = (g * self.hf_proj(hi)).to(out.dtype)
        self.rel = _rel(comp, out)
        return out + comp


class CascodeDecoder(nn.Module):
    STAGES = ('stage4', 'stage3', 'stage2', 'stage1')

    def __init__(self, cfg, raw_channels, channels, num_classes):
        super().__init__()
        C = channels
        lc = bool(cfg['learn_cutoff'])
        self.cem = nn.ModuleDict({'stage3': CascodeEnhancement(
            raw_channels[2], C, deep_ch=C, dim=int(cfg['cem_dim']), d_state=int(cfg['mamba_d_state']),
            cutoff=float(cfg['cem_cutoff']), learn_cutoff=lc, mlp_ratio=float(cfg['cem_mlp_ratio']),
            scan_mode=str(cfg['scan_mode']), hf_bypass=bool(cfg['cem_hf_bypass']))} if cfg['use_cem'] else {})
        self.ccm = nn.ModuleDict({
            n: CascodeCompensation(raw_channels[i], C, dim=int(cfg['ccm_dim']), cutoff=float(cfg['ccm_cutoff']),
                                   learn_cutoff=lc, flow_width=float(cfg['ccm_flow_width']), stride=s)
            for n, i, s in (('stage2', 1, 8), ('stage1', 0, 4))} if cfg['use_ccm'] else {})
        self.refine = nn.ModuleDict(
            {n: ResidualRefine(C, float(cfg['refine_expand'])) for n in self.STAGES} if cfg['stage_refine'] else {})
        self.aux_weight = float(cfg['aux_weight'])
        aux = [n for n in self.STAGES if n in tuple(cfg['aux_stages'])] if self.aux_weight > 0 else []
        self.aux_heads = nn.ModuleDict({n: nn.Conv2d(C, num_classes, 1) for n in aux})
        self.fuse = nn.Sequential(nn.Conv2d(4 * C, C, 3, padding=1, bias=False), group_norm(C), nn.GELU(),
                                  nn.Conv2d(C, C, 1))
        self.aux_logits = []
        self.flow_preds = []
        self.cem_rel = None
        self.fuse_rel = None

    @staticmethod
    def _up(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode='bilinear', align_corners=False)

    def _post(self, name, x):
        if name in self.refine:
            x = self.refine[name](x)
        if self.training and name in self.aux_heads:
            self.aux_logits.append(self.aux_heads[name](x))
        return x

    def _ccm(self, name, aligned, raw, deep):
        if name not in self.ccm:
            return aligned + self._up(deep, aligned)
        m = self.ccm[name]
        out = m(aligned, raw, deep)
        if self.training:
            self.flow_preds.append((m.last_flow, m.flow_width_px))
        return out

    def forward(self, raw, aligned):
        r1, r2, r3, _ = raw
        a1, a2, a3, a4 = aligned
        self.aux_logits, self.flow_preds = [], []
        d4 = self._post('stage4', a4)
        deep_up = self._up(d4, a3)
        x3 = a3 + deep_up
        if 'stage3' in self.cem:
            dlt = self.cem['stage3'](r3, deep_up).to(x3.dtype)
            self.cem_rel = _rel(dlt, x3)
            x3 = x3 + dlt
        d3 = self._post('stage3', x3)
        d2 = self._post('stage2', self._ccm('stage2', a2, r2, d3))
        d1 = self._post('stage1', self._ccm('stage1', a1, r1, d2))
        ups = [d1] + [self._up(d, d1) for d in (d2, d3, d4)]
        f = self.fuse(torch.cat(ups, dim=1)).to(d1.dtype)
        self.fuse_rel = _rel(f, d1)
        return d1 + f
