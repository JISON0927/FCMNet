import argparse
import json

from fcmnet.config import CONFIG, DATASET_PRESETS, apply_dataset_preset, apply_overrides


def get_args(default_mode='train'):
    p = argparse.ArgumentParser(description='FCMNet')
    p.add_argument('--mode', default=default_mode, choices=['train', 'test', 'diag_fth', 'online_test'])
    p.add_argument('-c', '--config')
    p.add_argument('--dataset', default=None, choices=list(DATASET_PRESETS))
    p.add_argument('--data_root', default=None)
    p.add_argument('--backbone', default=None)
    p.add_argument('--backbone_pretrained', default=None)
    p.add_argument('--epoch', type=int, default=None)
    p.add_argument('--seed', type=int, default=128)
    p.add_argument('--exp_name', default=None)
    p.add_argument('--resume_ckpt', default=None)
    p.add_argument('--ckpt', default=None)
    p.add_argument('--tta', default='d4', choices=['none', 'd4', 'ms_tta', 'sliding'])
    p.add_argument('--weights', default='auto', choices=['auto', 'online', 'ema'])
    p.add_argument('--masks_output_dir', default=None)
    p.add_argument('--no_save_preds', action='store_true')
    p.add_argument('--metrics_json', default=None)
    p.add_argument('--override', action='append', default=[], metavar='KEY=VALUE')
    return p.parse_args()


def main(default_mode='train'):
    args = get_args(default_mode)
    import torch
    from fcmnet.runtime import seed_all

    torch.set_float32_matmul_precision('high')
    settings = {}
    if args.config:
        with open(args.config, encoding='utf-8') as file:
            settings = json.load(file)
        if not isinstance(settings, dict):
            raise ValueError('Configuration file must contain a JSON object')
    dataset = args.dataset or settings.pop('dataset', 'vaihingen')
    settings.pop('dataset', None)
    cfg = apply_dataset_preset(CONFIG, dataset)
    unknown = settings.keys() - cfg.keys()
    if unknown:
        raise KeyError(f'Unknown configuration keys: {sorted(unknown)}')
    cfg.update(settings)
    if args.data_root:
        cfg['data_root'] = args.data_root
    if args.backbone:
        cfg['backbone_name'] = args.backbone
    if args.backbone_pretrained is not None:
        cfg['backbone_pretrained'] = args.backbone_pretrained
    if args.epoch is not None:
        cfg['epoch'] = int(args.epoch)
    apply_overrides(cfg, args.override)
    cfg['resume_ckpt_path'] = args.resume_ckpt
    cfg['exp_name'] = args.exp_name or f'work_dirs/fcmnet_{cfg["dataset"]}_seed_{args.seed}'
    cfg['seed'] = args.seed
    seed_all(args.seed, cfg['deterministic'])

    if args.mode == 'train':
        from fcmnet.train import train_model

        train_model(cfg)
    elif args.mode == 'diag_fth':
        if args.ckpt is None:
            raise ValueError('diag_fth mode requires --ckpt')
        from fcmnet.diagnostics import diagnose_fth

        diagnose_fth(cfg, args.ckpt, which=args.weights, out_json=args.metrics_json)
    elif args.mode == 'online_test':
        if args.ckpt is None:
            raise ValueError('online_test mode requires --ckpt')
        from fcmnet.evaluate import online_test_model

        online_test_model(cfg, args.ckpt, args.tta, args.masks_output_dir, which=args.weights)
    else:
        if args.ckpt is None:
            raise ValueError('test mode requires --ckpt')
        from fcmnet.evaluate import test_model

        test_model(cfg, args.ckpt, args.tta, args.masks_output_dir, which=args.weights,
                   save_preds=not args.no_save_preds, metrics_json=args.metrics_json)


if __name__ == '__main__':
    main()
