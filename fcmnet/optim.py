import re


def backbone_depth_id(name):
    m = re.search(r'(?:^|\.)layer(\d+)', name)
    if m:
        return min(4, int(m.group(1)))
    m = re.search(r'(?:^|\.)stages[._](\d+)', name)
    if m:
        return min(4, int(m.group(1)) + 1)
    if re.search(r'(?:^|\.)(stem|conv1|bn1)', name):
        return 0
    return 4


def build_param_groups(cfg, net):
    lr = float(cfg['lr'])
    blr = lr * float(cfg['backbone_lr_mult'])
    decay = float(cfg['backbone_layer_decay'])
    wd = float(cfg['weight_decay'])
    buckets = {}
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = p.ndim <= 1 or name.lower().endswith('.bias') or 'norm' in name.lower()
        if name.startswith('encoder.'):
            d = backbone_depth_id(name[len('encoder.'):])
            key = (f'encoder_l{d}', blr * decay ** (4 - d), no_wd)
        else:
            key = ('decoder', lr, no_wd)
        buckets.setdefault(key, []).append(p)
    return [{'params': ps, 'lr': glr, 'weight_decay': 0.0 if nwd else wd,
             'name': f'{nm}_{"nodecay" if nwd else "decay"}'}
            for (nm, glr, nwd), ps in sorted(buckets.items(), key=lambda kv: (kv[0][0], kv[0][2]))]


def make_lr_lambda(cfg, total_steps, warmup_steps):
    poly, floor = float(cfg['poly_exp']), float(cfg['min_lr_ratio'])
    total_steps, warmup_steps = max(1, int(total_steps)), max(0, int(warmup_steps))

    def fn(step):
        if warmup_steps > 0 and step < warmup_steps:
            return 0.05 + 0.95 * float(step + 1) / warmup_steps
        prog = min(max(float(step - warmup_steps) / max(1, total_steps - warmup_steps), 0.0), 1.0)
        return floor + (1.0 - floor) * (1.0 - prog) ** poly
    return fn
