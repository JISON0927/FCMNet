import os
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, TQDMProgressBar
from pytorch_lightning.loggers import TensorBoardLogger

from fcmnet.runtime import resolve_precision, seed_all
from fcmnet.training import FCMNetModule


def train_model(cfg):
    model = FCMNetModule(cfg)
    if 'seed' in cfg and cfg['seed'] is not None:
        seed_all(int(cfg['seed']), cfg['deterministic'])
    n_total = sum(p.numel() for p in model.net.parameters()) / 1e6
    n_bb = sum(p.numel() for p in model.net.encoder.parameters()) / 1e6
    print(f'[FCMNet] dataset={cfg["dataset"]} scan={cfg["scan_mode"]} params: total={n_total:.2f}M, backbone={n_bb:.2f}M, '
          f'decoder+head={n_total - n_bb:.2f}M, exp={cfg["exp_name"]}')
    os.makedirs(cfg['exp_name'], exist_ok=True)
    ckpt_cb = ModelCheckpoint(dirpath=cfg['exp_name'], filename='{epoch:d}-{val_miou:.4f}',
                              monitor=cfg['monitor'], mode='max', save_top_k=1, save_last=False)
    last_kw = dict(dirpath=cfg['exp_name'], filename='last', monitor=None, save_top_k=1, every_n_epochs=1)
    try:
        last_cb = ModelCheckpoint(enable_version_counter=False, **last_kw)
    except TypeError:
        last_cb = ModelCheckpoint(**last_kw)
    clip = float(cfg['gradient_clip_val'] or 0.0)
    use_pl_clip = clip > 0 and not bool(cfg.get('fth_split_clip', True))
    trainer = Trainer(
        max_epochs=cfg['epoch'], accelerator='auto', devices=cfg['gpus'], precision=resolve_precision(cfg),
        callbacks=[ckpt_cb, last_cb, TQDMProgressBar(refresh_rate=1), LearningRateMonitor(logging_interval='step')],
        logger=TensorBoardLogger(save_dir='.', name=cfg['exp_name'], default_hp_metric=False),
        num_sanity_val_steps=2, benchmark=not cfg['deterministic'],
        accumulate_grad_batches=cfg['accumulate_grad_batches'],
        gradient_clip_val=clip if use_pl_clip else None, gradient_clip_algorithm='norm',
        log_every_n_steps=cfg['log_every_n_steps'])
    trainer.fit(model, ckpt_path=cfg.get('resume_ckpt_path'))
    print(f'Training complete: best={ckpt_cb.best_model_path} ({cfg["monitor"]}={ckpt_cb.best_model_score})')
