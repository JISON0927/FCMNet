import numpy as np
import os
import random
import torch
from pytorch_lightning import seed_everything


def resolve_precision(cfg):
    p = cfg['precision']
    if p != 'auto':
        return p
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return 'bf16-mixed'
    return '32-true'


def seed_all(seed, deterministic=False):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not deterministic
    seed_everything(seed, workers=True)
