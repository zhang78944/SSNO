import argparse
import os
import contextlib
import yaml
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR, CosineAnnealingLR
import torch.nn.functional as F

import datasets
import models
import utils
from test import eval_psnr
from scheduler import GradualWarmupScheduler
from loss import MixedLoss


def make_data_loader(spec, tag=''):
    if spec is None: return None
    dataset = datasets.make(spec['dataset'])
    dataset = datasets.make(spec['wrapper'], args={'dataset': dataset})

    log(f'[Dataset] {tag} initialized. Total samples: {len(dataset)}')

    loader = DataLoader(dataset, batch_size=spec['batch_size'],
                        shuffle=(tag == 'train'), num_workers=8, pin_memory=True)
    return loader


def prepare_training():
    model = models.make(config['model']).cuda()

    optimizer = utils.make_optimizer(
        model.parameters(),
        config['optimizer']
    )

    total_epochs = config['epoch_max']
    warmup_epochs = config['warmup_step_lr']['total_epoch']

    target_period = int((total_epochs - warmup_epochs) * 1.12)
    cosine = CosineAnnealingLR(optimizer, target_period)

    lr_scheduler = GradualWarmupScheduler(
        optimizer, **config['warmup_step_lr'], after_scheduler=cosine
    )

    return model, optimizer, 1, lr_scheduler


def train(train_loader, model, optimizer, loss_fn):
    model.train()
    train_loss = utils.Averager()

    t_inp = config['data_norm']['inp']
    inp_sub = torch.FloatTensor(t_inp['sub']).view(1, -1, 1, 1).cuda()
    inp_div = torch.FloatTensor(t_inp['inp_div']).view(1, -1, 1, 1).cuda() if 'inp_div' in t_inp else torch.ones(
        1).cuda()

    pbar = tqdm(train_loader, leave=False, desc='Training Phase')
    for batch in pbar:
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.cuda(non_blocking=True)

        inp = (batch['inp'] - inp_sub) / inp_div

        output = model(inp, batch['coord'], batch['cell'], batch.get('coord_uv'))

        loss = loss_fn(output, batch['gt'])

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)

        optimizer.step()
        train_loss.add(loss.item())
        pbar.set_description(f'Loss: {train_loss.item():.4f}')

    return train_loss.item()


def main(config_cfg, save_path):
    global config, log, writer
    config = config_cfg
    log, writer = utils.set_save_path(save_path)

    train_loader, val_loader = make_data_loaders()
    model, optimizer, epoch_start, lr_scheduler = prepare_training()

    loss_fn = MixedLoss(**config['loss']).cuda()

    for epoch in range(epoch_start, config['epoch_max'] + 1):
        avg_loss = train(train_loader, model, optimizer, loss_fn)

        if lr_scheduler is not None:
            lr_scheduler.step(epoch)

        if epoch % config.get('epoch_val', 1) == 0:
            psnr, _ = eval_psnr(val_loader, model, data_norm=config['data_norm'])
            log(f'Epoch {epoch}: Loss={avg_loss:.4f}, PSNR={psnr:.2f}')

            state = {
                'model_state': model.state_dict(),
                'epoch': epoch,
                'optimizer': optimizer.state_dict()
            }
            torch.save(state, os.path.join(save_path, 'checkpoint_latest.pth'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./configs/base_config.yaml')
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    with open(args.config, 'r') as f:
        main(yaml.load(f, Loader=yaml.FullLoader), './experiment_log')