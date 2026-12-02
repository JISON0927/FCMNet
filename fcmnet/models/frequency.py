import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Rot4Scan(nn.Module):
    MODES = ('rot4', 'rot4_parallel', 'axis')

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, scan_mode='rot4'):
        from mamba_ssm import Mamba

        super().__init__()
        if scan_mode not in self.MODES:
            raise ValueError(f'scan_mode must be one of {self.MODES}, received {scan_mode}')
        self.scan_mode = scan_mode
        self.row = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.col = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

    @staticmethod
    def _snake(x):
        odd = torch.arange(x.size(-2), device=x.device).remainder(2).bool().view(1, 1, -1, 1)
        return torch.where(odd, x.flip((-1,)), x)

    def _rot4(self, x):
        start = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        state = start
        for turn, mixer in enumerate((self.row, self.col, self.row, self.col)):
            src = torch.rot90(start, turn, (-2, -1)) if self.scan_mode == 'rot4_parallel' else state
            seq = self._snake(src.to(x.dtype)).flatten(2).transpose(1, 2).contiguous()
            resp = mixer(seq).transpose(1, 2).reshape_as(src)
            state = torch.rot90(state + 0.25 * self._snake(resp).to(state.dtype), 1, (-2, -1))
        return (state - start).to(x.dtype)

    @staticmethod
    def _bi(m, seq):
        B = seq.shape[0]
        y = m(torch.cat([seq, seq.flip(1)], dim=0).contiguous())
        return y[:B] + y[B:].flip(1)

    def _axis(self, x):
        B, C, H, W = x.shape
        r = x.flatten(2).transpose(1, 2)
        c = x.transpose(2, 3).flatten(2).transpose(1, 2)
        yr = self._bi(self.row, r).transpose(1, 2).reshape(B, C, H, W)
        yc = self._bi(self.col, c).transpose(1, 2).reshape(B, C, W, H).transpose(2, 3)
        return 0.25 * (yr + yc)

    def forward(self, x):
        return self._axis(x) if self.scan_mode == 'axis' else self._rot4(x)


class _NoAutocast:
    def __init__(self, device):
        self.ctx = torch.autocast(device_type=device.type, enabled=False)

    def __enter__(self):
        self.ctx.__enter__()

    def __exit__(self, *a):
        return self.ctx.__exit__(*a)


class FrequencySplit(nn.Module):
    def __init__(self, channels, cutoff=0.25, learn_cutoff=True, sharpness=0.02):
        super().__init__()
        self.tau = float(sharpness)
        c0 = min(max(float(cutoff), 1e-3), 0.5 - 1e-3)
        logit = torch.full((channels,), math.log(c0 / (0.5 - c0)))
        if learn_cutoff:
            self.cut_logit = nn.Parameter(logit)
        else:
            self.register_buffer('cut_logit', logit)

    def cutoff(self):
        return 0.5 * torch.sigmoid(self.cut_logit.float())

    def _mask(self, h, w, device):
        fy = torch.fft.fftfreq(h, device=device).abs().view(1, h, 1)
        fx = torch.fft.rfftfreq(w, device=device).view(1, 1, w // 2 + 1)
        c = self.cutoff().view(-1, 1, 1)
        return torch.sigmoid((c - fy) / self.tau) * torch.sigmoid((c - fx) / self.tau)

    def lowpass(self, x):
        H, W = x.shape[-2:]
        ph = min(H - 1, max(1, H // 2)) if H > 1 else 0
        pw = min(W - 1, max(1, W // 2)) if W > 1 else 0
        with _NoAutocast(x.device):
            xf = x.float()
            if ph or pw:
                xf = F.pad(xf, (pw, pw, ph, ph), mode='reflect')
            h, w = xf.shape[-2:]
            X = torch.fft.rfft2(xf, norm='ortho')
            lo = torch.fft.irfft2(X * self._mask(h, w, x.device).unsqueeze(0), s=(h, w), norm='ortho')
            lo = lo[..., ph:ph + H, pw:pw + W]
        return lo.to(x.dtype)

    def forward(self, x):
        lo = self.lowpass(x)
        return lo, x - lo
