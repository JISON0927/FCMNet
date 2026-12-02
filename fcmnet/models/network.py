import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from fcmnet.models.decoder import CascodeDecoder, _rel
from fcmnet.models.encoder import ChannelAligner, TimmEncoder
from fcmnet.models.layers import ConvNormAct, group_norm
from fcmnet.models.transport import flow_transport


class SegHead(nn.Module):
    def __init__(self, channels, num_classes, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity()
        self.classifier = nn.Conv2d(channels, num_classes, 1)

    def forward(self, x):
        return self.classifier(self.dropout(x))


class FCMNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.size_divisor = int(cfg['size_divisor'])
        C = int(cfg['embed_dim'])
        nc = int(cfg['num_class'])
        self.encoder = TimmEncoder(cfg['backbone_name'], str(cfg.get('backbone_pretrained') or ''),
                                   drop_path_rate=float(cfg['backbone_drop_path_rate']),
                                   timm_pretrained=bool(cfg['backbone_timm_pretrained']),
                                   freeze_bn=bool(cfg['freeze_bn']))
        self.aligner = ChannelAligner(self.encoder.out_channels, C)
        self.decoder = CascodeDecoder(cfg, self.encoder.out_channels, C, nc)

        sc, rc, hc = int(cfg['flow_stem_channels']), int(cfg['flow_refine_channels']), int(cfg['flow_hi_channels'])
        self.stem2 = nn.Sequential(ConvNormAct(3, sc, kernel_size=3, stride=2), ConvNormAct(sc, sc, kernel_size=3))
        self.feat_proj = nn.Sequential(nn.Conv2d(C, rc, 1, bias=False), group_norm(rc))
        self.refine = nn.Sequential(ConvNormAct(C + sc, rc, kernel_size=3), nn.Conv2d(rc, rc, 3, padding=1))

        self.head = SegHead(rc, nc, dropout=float(cfg['head_dropout']))
        self.use_flow = bool(cfg['use_flow'])
        self.num_class = nc
        self.fth_ctx = self.use_flow and bool(cfg.get('fth_ctx', False))
        self.fth_gate = self.use_flow and bool(cfg.get('fth_gate', False))
        self.fth_detach_flow = bool(cfg.get('fth_detach_flow', False))
        self.fth_detach_logits = self.use_flow and bool(cfg.get('fth_detach_logits', False))
        self.fth_detach_feat = self.use_flow and bool(cfg.get('fth_detach_feat', False))
        self.fth_interior_cut = float(cfg.get('fth_interior_cut', 0.0))
        self.fth_entropy_gate = bool(cfg.get('fth_entropy_gate', False))
        self.fth_conf_margin = float(cfg.get('fth_conf_margin', 0.0))
        self.fth_transported = False
        fh = int(cfg.get('fth_hidden', 32))
        use_hi = self.use_flow and 'stage1' in self.decoder.ccm
        self.flow_hi = self.flow_pred = None
        if use_hi:
            self.flow_hi = nn.Sequential(nn.Conv2d(int(cfg['ccm_dim']), hc, 1, bias=False), group_norm(hc))
        if self.use_flow:
            in_ch = rc + (hc if use_hi else 0) + ((sc + nc + 1) if self.fth_ctx else 0)
            out_ch = 3 + (1 if self.fth_gate else 0)
            self.flow_pred = nn.Sequential(
                nn.Conv2d(in_ch, fh, 3, padding=1, bias=False), group_norm(fh), nn.GELU(),
                nn.Conv2d(fh, fh, 3, padding=2, dilation=2, bias=False), group_norm(fh), nn.GELU(),
                nn.Conv2d(fh, fh, 3, padding=1, bias=False), group_norm(fh), nn.GELU(),
                nn.Conv2d(fh, out_ch, 1)) if self.fth_ctx else nn.Sequential(
                nn.Conv2d(in_ch, 32, 3, padding=1, bias=False), group_norm(32), nn.GELU(),
                nn.Conv2d(32, out_ch, 1))
            nn.init.zeros_(self.flow_pred[-1].weight)
            nn.init.zeros_(self.flow_pred[-1].bias)
            if self.fth_gate:
                with torch.no_grad():
                    self.flow_pred[-1].bias[3].fill_(float(cfg.get('fth_gate_init', -2.0)))

        self.flow_width = float(cfg['flow_width'])
        self.flow_steps = int(cfg['flow_transport_steps'])
        self.flow_transport_train = bool(cfg['flow_transport_train'])
        cw = cfg.get('flow_class_width')
        if cw and self.use_flow:
            self.register_buffer('flow_cw', torch.tensor(
                [float(cw.get(n, self.flow_width)) for n in cfg['class_name']]), persistent=False)
        else:
            self.flow_cw = None
        self.flow_preds = []
        self.ccm_flow_preds = []
        self.fth_flow_preds = []
        self.base_logits = None
        self.fth_gate_logit = None
        self.fth_stats = {}
        self.refine_rel = None

    def _pad(self, x):
        d = self.size_divisor
        H, W = x.shape[-2:]
        ph, pw = (-H) % d, (-W) % d
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode='reflect' if H > ph and W > pw else 'replicate')
        return x, H, W

    def _transport(self, logits, fl):
        width = self.flow_width
        if self.flow_cw is not None:
            p = F.softmax(logits.detach().float(), dim=1)
            width = torch.einsum('bchw,c->bhw', p, self.flow_cw.float()).unsqueeze(1)
        return flow_transport(logits, fl, width, self.flow_steps, return_off=True,
                              interior_cut=self.fth_interior_cut)

    def apply_fth_on_logits(self, src_logits, fl, gate_raw=None):

        if not self.use_flow or self.flow_steps <= 0:
            return src_logits
        src = src_logits.float()
        moved, off = self._transport(src, fl.float())
        act_mask = None
        if self.fth_interior_cut and 0.0 < self.fth_interior_cut < 1.0:
            e_up = torch.sigmoid(F.interpolate(fl[:, :1].detach().float(), size=src.shape[-2:],
                                               mode='bilinear', align_corners=False))
            act_mask = ((self.fth_interior_cut - e_up).clamp_min(0.0) / self.fth_interior_cut)
        conf_gain = None
        if self.fth_entropy_gate or self.fth_conf_margin > 0:
            with torch.no_grad():
                ps = F.softmax(src.detach(), dim=1)
                pm = F.softmax(moved.detach(), dim=1)
                es = -(ps * ps.clamp_min(1e-6).log()).sum(dim=1, keepdim=True)
                em = -(pm * pm.clamp_min(1e-6).log()).sum(dim=1, keepdim=True)
                if self.fth_entropy_gate:
                    ent_ok = (em <= es).float()
                    act_mask = ent_ok if act_mask is None else (act_mask * ent_ok)
                if self.fth_conf_margin > 0:
                    cs = ps.max(dim=1, keepdim=True).values
                    cm = pm.max(dim=1, keepdim=True).values
                    conf_gain = ((cm - cs) / float(self.fth_conf_margin)).clamp(0.0, 1.0)
        if self.fth_gate and gate_raw is not None:
            gl = F.interpolate(gate_raw.float(), size=src.shape[-2:], mode='bilinear', align_corners=False)
            g = torch.sigmoid(gl)
            if conf_gain is not None and not self.training:
                g = torch.maximum(g, conf_gain)
            if act_mask is not None:
                g = g * act_mask
            final = src + g * (moved - src)
        else:
            if act_mask is not None:
                final = src + act_mask * (moved - src)
            else:
                final = moved
        return final.to(src_logits.dtype)

    def module_stats(self):
        dec = self.decoder
        st = {'cem_rel/stage3': dec.cem_rel, 'fuse_rel': dec.fuse_rel, 'hires_refine_rel': self.refine_rel}
        if 'stage3' in dec.cem and dec.cem['stage3'].hf_gain is not None:
            st['cem_hf_gain'] = dec.cem['stage3'].hf_gain.detach().abs().mean()
        for n, m in dec.ccm.items():
            st[f'ccm_hfc_rel/{n}'] = m.rel
            st[f'ccm_flow_rel/{n}'] = m.rel_flow
        for n, m in dec.refine.items():
            st[f'refine_rel/{n}'] = m.rel
        for k, v in self.fth_stats.items():
            st[f'fth/{k}'] = v
        return {k: v for k, v in st.items() if v is not None}

    def forward(self, image, transport=True):
        image, H0, W0 = self._pad(image)
        raw = self.encoder(image)
        feat = self.decoder(raw, self.aligner(raw))
        s2 = self.stem2(image)
        f_up = F.interpolate(feat, size=s2.shape[-2:], mode='bilinear', align_corners=False)
        base = self.feat_proj(f_up)
        det = self.refine(torch.cat([f_up, s2.to(f_up.dtype)], dim=1)).to(base.dtype)
        self.refine_rel = _rel(det, base)
        f2 = base + det
        lg2 = self.head(f2)
        logits = F.interpolate(lg2, size=image.shape[-2:], mode='bilinear', align_corners=False)

        self.ccm_flow_preds = list(self.decoder.flow_preds) if self.training else []
        self.fth_flow_preds = []
        self.flow_preds = list(self.ccm_flow_preds)
        self.base_logits, self.fth_gate_logit, self.fth_stats = None, None, {}
        self.fth_transported = False
        if self.flow_pred is None:
            return logits[..., :H0, :W0]

        dt = (lambda t: t.detach()) if self.fth_detach_feat else (lambda t: t)
        fin = [dt(f2)]
        if self.flow_hi is not None:
            hi1 = dt(self.decoder.ccm['stage1'].last_hi)
            h = F.interpolate(self.flow_hi(hi1.to(f2.dtype)), size=f2.shape[-2:], mode='bilinear',
                              align_corners=False)
            fin.append(h.to(f2.dtype))
        if self.fth_ctx:

            with torch.no_grad():
                p = F.softmax(lg2.detach().float(), dim=1)
                ent = -(p * p.clamp_min(1e-6).log()).sum(dim=1, keepdim=True) / math.log(max(self.num_class, 2))
            fin += [dt(s2).to(f2.dtype), p.to(f2.dtype), ent.to(f2.dtype)]
        out = self.flow_pred(torch.cat(fin, dim=1))
        fl = out[:, :3]
        if self.training:
            item = (fl, None if self.flow_cw is not None else self.flow_width)
            self.fth_flow_preds = [item]
            self.flow_preds.append(item)

        self.base_logits = logits[..., :H0, :W0] if self.training else logits[..., :H0, :W0].detach()
        self.last_fth_fl = fl.detach()
        self.last_fth_gate_raw = out[:, 3:4].detach() if self.fth_gate else None
        if not transport or self.flow_steps <= 0 or (self.training and not self.flow_transport_train):
            return logits[..., :H0, :W0]

        src = logits.detach() if self.fth_detach_logits else logits
        moved, off = self._transport(src, fl.detach() if self.fth_detach_flow else fl)

        act_mask = None
        if self.fth_interior_cut and 0.0 < self.fth_interior_cut < 1.0:
            e_up = torch.sigmoid(F.interpolate(fl[:, :1].detach().float(), size=logits.shape[-2:],
                                               mode='bilinear', align_corners=False))
            act_mask = ((self.fth_interior_cut - e_up).clamp_min(0.0) / self.fth_interior_cut)
        conf_gain = None
        if self.fth_entropy_gate or self.fth_conf_margin > 0:
            with torch.no_grad():
                ps = F.softmax(src.detach().float(), dim=1)
                pm = F.softmax(moved.detach().float(), dim=1)
                es = -(ps * ps.clamp_min(1e-6).log()).sum(dim=1, keepdim=True)
                em = -(pm * pm.clamp_min(1e-6).log()).sum(dim=1, keepdim=True)
                if self.fth_entropy_gate:
                    ent_ok = (em <= es).float()
                    act_mask = ent_ok if act_mask is None else (act_mask * ent_ok)
                if self.fth_conf_margin > 0:
                    cs = ps.max(dim=1, keepdim=True).values
                    cm = pm.max(dim=1, keepdim=True).values
                    conf_gain = ((cm - cs) / float(self.fth_conf_margin)).clamp(0.0, 1.0)
        if self.fth_gate:
            gl = F.interpolate(out[:, 3:4].float(), size=logits.shape[-2:], mode='bilinear', align_corners=False)
            g = torch.sigmoid(gl)
            if conf_gain is not None and not self.training:

                g = torch.maximum(g, conf_gain)
            if act_mask is not None:
                g = g * act_mask
            g = g.to(logits.dtype)
            final = src + g * (moved - src)
            self.fth_gate_logit = gl[..., :H0, :W0]
        else:
            if act_mask is not None:
                g = act_mask.to(logits.dtype)
                final = src + g * (moved - src)
            else:
                g, final = None, moved
        self.fth_transported = True
        with torch.no_grad():
            self.fth_stats = {
                'change_ratio': (final.argmax(dim=1) != logits.argmax(dim=1)).float().mean(),
                'offset_px': off.float().norm(dim=1).mean(),
            }
            if g is not None:
                self.fth_stats['gate_mean'] = g.float().mean()
        return final[..., :H0, :W0]
