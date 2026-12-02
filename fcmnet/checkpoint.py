import os
import torch

from fcmnet.models.network import FCMNet


def load_eval_network(cfg, ckpt_path, which):
    if not ckpt_path or not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    weights = checkpoint['state_dict']
    source = checkpoint.get('best_source', 'ema') if which == 'auto' else which
    if which == 'auto' and source == 'ema' and not any(k.startswith('net_ema.') for k in weights):
        source = 'online'
    prefix = {'ema': 'net_ema.', 'online': 'net.'}[source]
    network = FCMNet(dict(cfg, backbone_pretrained='', backbone_timm_pretrained=False))
    network.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return network.to(device).eval(), source, device
