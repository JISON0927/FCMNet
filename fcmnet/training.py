import copy
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import warnings
from pytorch_lightning import LightningModule

from fcmnet.data import build_dataloader
from fcmnet.losses import SegLoss, class_width_map, flow_loss
from fcmnet.metrics import ConfusionMatrix, metric_table
from fcmnet.models.network import FCMNet
from fcmnet.optim import build_param_groups, make_lr_lambda


class FCMNetModule(LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters(ignore=['cfg'])
        self.cfg = cfg
        self.net = FCMNet(cfg)
        self.loss_fn = SegLoss(cfg)
        self.log_every = max(1, int(cfg['log_every_n_steps']))
        self.ema_enabled = bool(cfg['use_ema'])
        self.ema_decay = 0.999
        self._ema_updates = 0
        self.net_ema = None
        if self.ema_enabled:
            self.net_ema = copy.deepcopy(self.net)
            self.net_ema.requires_grad_(False)
            self.net_ema.eval()
        nc = cfg['num_class']
        self.tracker_train = ConfusionMatrix(nc)
        self.tracker_val = ConfusionMatrix(nc)
        self.tracker_val_ema = ConfusionMatrix(nc)
        self.L, self.R = cfg['eval_label_id_left'], cfg['eval_label_id_right']
        self._best_source = 'online'

    def forward(self, x):
        return self.net(x)

    def train_dataloader(self):
        return build_dataloader(self.cfg, 'train')

    def val_dataloader(self):
        return build_dataloader(self.cfg, 'val')

    def on_train_start(self):
        hl = float(self.cfg['ema_halflife_epochs'])
        if self.ema_enabled and hl > 0:
            spe = max(1, int(self.trainer.num_training_batches) // max(1, int(self.cfg['accumulate_grad_batches'])))
            self.ema_decay = float(0.5 ** (1.0 / (hl * spe)))
            print(f'[EMA] steps/epoch={spe}, decay={self.ema_decay:.5f}')

    def configure_optimizers(self):
        opt = optim.AdamW(build_param_groups(self.cfg, self.net), lr=self.cfg['lr'],
                          weight_decay=self.cfg['weight_decay'], betas=(0.9, 0.999), eps=1e-8)
        total = int(self.trainer.estimated_stepping_batches)
        warm = int(total * float(self.cfg['warmup_epochs']) / max(1, int(self.cfg['epoch'])))
        sched = optim.lr_scheduler.LambdaLR(opt, lr_lambda=make_lr_lambda(self.cfg, total, warm))
        return {'optimizer': opt, 'lr_scheduler': {'scheduler': sched, 'interval': 'step', 'frequency': 1}}

    @torch.no_grad()
    def _update_ema(self):
        self._ema_updates += 1
        d = min(self.ema_decay, (1.0 + self._ema_updates) / (10.0 + self._ema_updates))
        for pe, p in zip(self.net_ema.parameters(), self.net.parameters()):
            pe.mul_(d).add_(p.detach().to(pe.dtype), alpha=1.0 - d)
        for be, b in zip(self.net_ema.buffers(), self.net.buffers()):
            be.copy_(b.detach().to(be.dtype))

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.ema_enabled and (batch_idx + 1) % max(1, int(self.cfg['accumulate_grad_batches'])) == 0:
            self._update_ema()

    def on_before_optimizer_step(self, optimizer):
        params = [p for p in self.net.parameters() if p.grad is not None]
        if not params:
            return
        gn = torch.norm(torch.stack([p.grad.detach().float().norm(2) for p in params]), 2)
        if not torch.isfinite(gn):
            optimizer.zero_grad(set_to_none=True)
            warnings.warn(f'[FCMNet] Non-finite gradients, skipping step={self.global_step}')
            return
        clip = float(self.cfg.get('gradient_clip_val') or 0.0)
        if clip > 0 and bool(self.cfg.get('fth_split_clip', True)):
            fth_ps, main_ps = [], []
            for n, p in self.net.named_parameters():
                if p.grad is None:
                    continue
                if n.startswith('flow_pred.') or n.startswith('flow_hi.'):
                    fth_ps.append(p)
                else:
                    main_ps.append(p)
            if main_ps:
                nn.utils.clip_grad_norm_(main_ps, clip)
            if fth_ps:
                nn.utils.clip_grad_norm_(fth_ps, clip)
        self.log('grad_norm', gn, on_step=True, on_epoch=False)

    def training_step(self, batch, batch_idx):
        image, mask, flow_gt = batch
        logits = self.net(image)
        net = self.net
        decoupled = (net.fth_detach_logits and net.fth_transported and net.base_logits is not None
                     and net.base_logits.requires_grad)
        if decoupled:

            losses = self.loss_fn(net.base_logits, mask)
            total = losses['total_loss']
            fwt = float(self.cfg.get('fth_final_weight', 0.0))
            if fwt > 0:
                l_fin = self.loss_fn.focal(logits, mask) + self.loss_fn.dice_weight * self.loss_fn.dice(logits, mask)
                total = total + fwt * l_fin
                losses['fth_final_loss'] = l_fin.detach()
        else:
            losses = self.loss_fn(logits, mask)
            total = losses['total_loss']

        dec = self.net.decoder
        if dec.aux_logits:
            cw = self.loss_fn.class_weights.to(logits.device)
            l_aux = torch.stack([F.cross_entropy(
                F.interpolate(lo.float(), size=mask.shape[-2:], mode='bilinear', align_corners=False), mask,
                weight=cw, ignore_index=self.cfg['ignore_index'], label_smoothing=self.cfg['label_smoothing'])
                for lo in dec.aux_logits]).mean()
            aw = dec.aux_weight * max(0.0, 1.0 - float(self.global_step) / max(1, int(self.trainer.estimated_stepping_batches)))
            total = total + aw * l_aux
            losses['aux_loss'] = l_aux.detach()

        fw = float(self.cfg['flow_loss_weight'])
        wmap = None
        if net.flow_cw is not None and net.fth_flow_preds:
            wmap = class_width_map(mask, net.flow_cw, net.flow_width, self.cfg['ignore_index'])
        if not bool(self.cfg.get('flow_loss_split', False)):
            if fw > 0 and net.flow_preds:
                l_flow = flow_loss(net.flow_preds, flow_gt, wmap)
                total = total + fw * l_flow
                losses['flow_loss'] = l_flow.detach()
        else:
            if fw > 0 and net.ccm_flow_preds:
                l_ccm = flow_loss(net.ccm_flow_preds, flow_gt, None)
                total = total + fw * l_ccm
                losses['flow_loss_ccm'] = l_ccm.detach()
            ffw = float(self.cfg.get('fth_flow_weight', 0.0))
            if ffw > 0 and net.fth_flow_preds:
                l_fth = flow_loss(net.fth_flow_preds, flow_gt, wmap)
                total = total + ffw * l_fth
                losses['flow_loss_fth'] = l_fth.detach()


        bw = float(self.cfg.get('fth_base_weight', 0.0))
        if not decoupled and bw > 0 and net.base_logits is not None and net.base_logits.requires_grad:
            bl = net.base_logits
            l_base = self.loss_fn.focal(bl, mask) + self.loss_fn.dice_weight * self.loss_fn.dice(bl, mask)
            total = total + bw * l_base
            losses['fth_base_loss'] = l_base.detach()


        gw = float(self.cfg.get('fth_gate_weight', 0.0))
        if gw > 0 and net.fth_gate_logit is not None and net.base_logits is not None:
            ig = self.cfg['ignore_index']
            valid = (mask >= 0) & (mask < int(self.cfg['num_class'])) & (mask != ig)
            band = flow_gt[:, 0] < float(self.cfg.get('fth_gate_band', 6.0))
            if bool(self.cfg.get('fth_gate_full_sup', True)):
                m = valid.float()
                err = ((net.base_logits.detach().argmax(dim=1) != mask) & band).float()
            else:
                m = (valid & band).float()
                err = (net.base_logits.detach().argmax(dim=1) != mask).float()
            pw = torch.tensor(float(self.cfg.get('fth_gate_pos_weight', 1.0)), device=mask.device)
            bce = F.binary_cross_entropy_with_logits(net.fth_gate_logit[:, 0].float(), err,
                                                     pos_weight=pw, reduction='none')
            l_gate = (bce * m).sum() / m.sum().clamp_min(1.0)
            total = total + gw * l_gate
            losses['fth_gate_loss'] = l_gate.detach()
        losses['total_loss'] = total

        if not torch.isfinite(total):
            return torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0).sum() * 0.0

        with torch.no_grad():
            self.tracker_train.update(logits.argmax(dim=1), mask)
        for k, v in losses.items():
            self.log(k, v, on_step=False, on_epoch=True, prog_bar=(k == 'total_loss'))
        if batch_idx % self.log_every == 0:
            for k, v in self.net.module_stats().items():
                self.log(f'module/{k}', v.float(), on_step=True, on_epoch=False)
        return total

    def on_train_epoch_start(self):
        self.tracker_train.reset()

    def on_train_epoch_end(self):
        m = self.tracker_train.compute(self.L, self.R)
        self.log('tr_miou', m['miou'])
        self.log('tr_oa', m['oa'])

    def on_validation_epoch_start(self):
        self.tracker_val.reset()
        self.tracker_val_ema.reset()

    def validation_step(self, batch, batch_idx):
        image, mask = batch[0], batch[1]
        self.tracker_val.update(self.net(image).argmax(dim=1), mask)
        if self.ema_enabled and self._ema_updates > 0:
            self.tracker_val_ema.update(self.net_ema(image).argmax(dim=1), mask)

    def on_validation_epoch_end(self):
        m_on = self.tracker_val.compute(self.L, self.R)
        m_em = self.tracker_val_ema.compute(self.L, self.R) if self.tracker_val_ema.cm.sum() > 0 else None
        best, src = (m_em, 'ema') if m_em is not None and m_em['miou'] >= m_on['miou'] else (m_on, 'online')
        self._best_source = src
        self.log('val_miou_online', m_on['miou'])
        if m_em is not None:
            self.log('val_miou_ema', m_em['miou'])
        self.log('val_miou', best['miou'], prog_bar=True)
        self.log('val_mf1', best['mf1'])
        self.log('val_oa', best['oa'], prog_bar=True)
        if not self.trainer.sanity_checking:
            tbl = metric_table(best, self.cfg)
            print(f'\n[epoch {self.current_epoch}/{self.cfg["epoch"]}] val[{src}]\n{tbl}')
            os.makedirs(self.cfg['exp_name'], exist_ok=True)
            with open(os.path.join(self.cfg['exp_name'], 'train_metric.txt'), 'a') as f:
                f.write(f'epoch:{self.current_epoch} val[{src}]\n{tbl}\n')

    def on_save_checkpoint(self, checkpoint):
        checkpoint['ema_num_updates'] = self._ema_updates
        checkpoint['best_source'] = self._best_source

    def on_load_checkpoint(self, checkpoint):
        self._ema_updates = int(checkpoint.get('ema_num_updates', 0))
        self._best_source = checkpoint.get('best_source', 'online')
