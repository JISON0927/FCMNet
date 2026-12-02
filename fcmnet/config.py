import ast
import copy


CONFIG = {
    'gpus': [0],
    'epoch': 100,
    'monitor': 'val_miou',
    'resume_ckpt_path': None,
    'precision': 'auto',
    'train_batch_size': 4,
    'accumulate_grad_batches': 1,
    'num_workers': 8,
    'warmup_epochs': 3,
    'gradient_clip_val': 1.0,
    'deterministic': False,
    'log_every_n_steps': 50,

    'use_ema': True,
    'ema_halflife_epochs': 3.0,

    'dataset': 'vaihingen',
    'dataset_format': 'isprs',
    'save_preds': False,
    'data_root': 'data/vaihingen',
    'num_class': 6,
    'ignore_index': -1,
    'class_name': ['impervious_surface', 'building', 'low_veg', 'tree', 'car', 'clutter'],
    'eval_label_id_left': 0,
    'eval_label_id_right': 5,

    'crop_size': 512,
    'use_scale_jitter': True,
    'scale_jitter_range': (0.6, 1.8),
    'use_random_erasing': True,
    'random_erasing_prob': 0.25,
    'random_erasing_sl': 0.02,
    'random_erasing_sh': 0.2,
    'random_erasing_r1': 0.3,
    'use_msaug': True,
    'msaug_p_paste': 0.5,
    'msaug_bank_size': 128,

    'backbone_name': 'resnet50',
    'backbone_pretrained': '',
    'backbone_timm_pretrained': True,
    'backbone_drop_path_rate': 0.05,
    'freeze_bn': True,
    'backbone_layer_decay': 0.8,

    'embed_dim': 96,
    'learn_cutoff': True,

    'mamba_d_state': 16,
    'use_cem': True,
    'use_ccm': True,
    'use_flow': True,
    'scan_mode': 'rot4',
    'cem_dim': 256,
    'cem_cutoff': 0.25,
    'cem_mlp_ratio': 2.0,
    'cem_hf_bypass': True,

    'ccm_dim': 128,
    'ccm_cutoff': 0.25,
    'ccm_flow_width': 2.0,

    'stage_refine': False,
    'refine_expand': 2.0,
    'aux_stages': ('stage4', 'stage3', 'stage2'),
    'aux_weight': 0.2,

    'flow_width': 8.0,
    'flow_class_width': {'car': 4.0, 'tree': 8.0, 'low_veg': 8.0,
                         'forest': 10.0, 'agricultural': 10.0, 'barren': 10.0},
    'flow_transport_steps': 2,
    'flow_transport_train': True,
    'flow_loss_weight': 0.5,


    'flow_loss_split': True,
    'fth_flow_weight': 1.0,
    'fth_ctx': True,
    'fth_gate': True,
    'fth_gate_init': -2.0,
    'fth_gate_weight': 0.3,
    'fth_gate_pos_weight': 3.0,
    'fth_gate_band': 6.0,
    'fth_gate_full_sup': True,
    'fth_interior_cut': 0.65,
    'fth_entropy_gate': True,
    'fth_conf_margin': 0.0,
    'fth_detach_flow': True,
    'fth_detach_logits': True,
    'fth_detach_feat': True,
    'fth_split_clip': True,
    'fth_final_weight': 0.5,
    'fth_hidden': 64,
    'fth_base_weight': 0.5,
    'test_mask_dir': '',
    'flow_stem_channels': 24,
    'flow_refine_channels': 64,
    'flow_hi_channels': 32,

    'head_dropout': 0.10,

    'class_weights': (1.0, 1.5, 2.0, 1.7, 2.5, 1.2),
    'focal_gamma': 1.5,
    'label_smoothing': 0.03,
    'dice_weight': 1.0,
    'lovasz_weight': 0.5,

    'lr': 3e-4,
    'backbone_lr_mult': 0.1,
    'weight_decay': 0.01,
    'poly_exp': 0.9,
    'min_lr_ratio': 0.02,

    'exp_name': None,

    'biou_dilation_ratio': 0.02,
    'tta_scales': (0.75, 1.0, 1.25),
    'tta_use_flip': True,
    'ttach_d4_scales': (0.5, 0.75, 1.0, 1.25),
    'eval_crop_size': 512,
    'eval_stride': 256,
    'gaussian_sigma_ratio': 0.45,
    'size_divisor': 32,
}


DATASET_PRESETS = {
    'vaihingen': dict(
        data_root='data/vaihingen', dataset_format='isprs', save_preds=False, epoch=100,
        scale_jitter_range=(0.6, 1.8), class_weights=(1.0, 1.5, 2.0, 1.7, 2.5, 1.2),
        msaug_p_paste=0.5, tta_scales=(0.75, 1.0, 1.25)),
    'potsdam': dict(
        data_root='data/potsdam', dataset_format='isprs', save_preds=False, epoch=100,
        scale_jitter_range=(0.5, 1.5), class_weights=(1.0, 1.4, 1.8, 2.0, 2.2, 1.0),
        msaug_p_paste=0.3, tta_scales=(0.5, 0.75, 1.0, 1.25)),
    'loveda': dict(
        data_root='data/LoveDA', dataset_format='loveda', save_preds=True, epoch=50,
        scale_jitter_range=(0.6, 1.8), num_class=7, ignore_index=7,
        class_name=['background', 'building', 'road', 'water', 'barren', 'forest', 'agricultural'],
        eval_label_id_left=0, eval_label_id_right=7,
        class_weights=(1.2, 1.5, 1.0, 2.5, 1.8, 1.0, 1.0), use_msaug=False, tta_scales=(0.75, 1.0, 1.25)),
}


ISPRS_DATASETS = ('vaihingen', 'potsdam')


def apply_dataset_preset(base_cfg, name):
    name = str(name).lower()
    if name not in DATASET_PRESETS:
        raise ValueError(f'Unknown dataset "{name}", supported datasets: {list(DATASET_PRESETS)}')
    cfg = copy.deepcopy(base_cfg)
    cfg['dataset'] = name
    cfg.update(copy.deepcopy(DATASET_PRESETS[name]))
    return cfg


def apply_overrides(cfg, overrides):
    for item in overrides or []:
        if '=' not in item:
            raise ValueError(f'--override must use KEY=VALUE, received: {item}')
        key, raw = item.split('=', 1)
        key = key.strip()
        if key not in cfg:
            raise KeyError(f'--override unknown configuration key: {key}')
        try:
            val = ast.literal_eval(raw.strip())
        except (ValueError, SyntaxError):
            val = raw.strip()
        if isinstance(cfg[key], tuple) and isinstance(val, list):
            val = tuple(val)
        cfg[key] = val
        print(f'[override] {key} = {val!r}')
    return cfg
