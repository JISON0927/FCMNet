import os
import re
import timm
import torch
import torch.nn as nn
import warnings
from safetensors.torch import load_file

from fcmnet.models.layers import group_norm


class TimmEncoder(nn.Module):
    REDUCTIONS = (4, 8, 16, 32)

    def __init__(self, name, pretrained_path='', drop_path_rate=0.0, timm_pretrained=False, freeze_bn=True):
        super().__init__()
        self.freeze_bn = bool(freeze_bn)
        has_local = bool(pretrained_path) and os.path.isfile(pretrained_path)
        kw = dict(features_only=True, pretrained=bool(timm_pretrained) and not has_local, output_stride=32)
        if drop_path_rate > 0:
            kw['drop_path_rate'] = float(drop_path_rate)
        self.body = timm.create_model(name, **kw)
        red = [int(r) for r in self.body.feature_info.reduction()]
        ch = [int(c) for c in self.body.feature_info.channels()]
        self.feature_indices = [red.index(r) for r in self.REDUCTIONS]
        self.out_channels = tuple(ch[i] for i in self.feature_indices)
        if has_local:
            state = self._match_keys(self._read_state(pretrained_path), self.body.state_dict())
            missing, _ = self.body.load_state_dict(state, strict=False)
            print(f'[Encoder] {name} ← {pretrained_path} (missing={len(missing)})')
        elif pretrained_path:
            warnings.warn(f'[Encoder] Pretrained weights not found: {pretrained_path}')

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn and mode:
            for m in self.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    @staticmethod
    def _read_state(path):
        if path.endswith('.safetensors'):
            return load_file(path)
        state = torch.load(path, map_location='cpu')
        if isinstance(state, dict):
            for k in ('state_dict', 'model', 'module'):
                if k in state and isinstance(state[k], dict):
                    state = state[k]
                    break
        return {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}

    @staticmethod
    def _match_keys(state, model_state):
        out = {}
        for k, v in state.items():
            for c in (k, re.sub(r'^([A-Za-z_]\w*)\.(\d+)\.', r'\1_\2.', k)):
                if c in model_state and tuple(model_state[c].shape) == tuple(v.shape):
                    out[c] = v
                    break
        return out

    def forward(self, x):
        feats = self.body(x)
        return [feats[i] for i in self.feature_indices]


class ChannelAligner(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, out_channels, 1, bias=False), group_norm(out_channels))
            for c in in_channels])

    def forward(self, feats):
        return [m(x) for m, x in zip(self.proj, feats)]
