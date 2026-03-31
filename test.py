import argparse
import os
import math
import time
from functools import partial

import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim_metric
import numpy as np
from PIL import Image

import datasets
import models
import utils
import inspect


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def format_number(num):
    if num >= 1e9:
        return f"{num / 1e9:.2f}G"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    else:
        return f"{num:.2f}"


def batched_predict(model, inp, coord, cell, bsize, coord_uv=None):
    with torch.no_grad():
        model.gen_feat(inp)
        n = coord.shape[1]
        ql = 0
        preds = []
        while ql < n:
            qr = min(ql + bsize, n)
            if coord_uv is not None:
                pred = model.query_rgb(coord[:, ql: qr, :], cell, coord_uv[:, ql: qr, :])
            else:
                pred = model.query_rgb(coord[:, ql: qr, :], cell)
            ql = qr
            preds.append(pred)
        pred = torch.cat(preds, dim=2)
    return pred


def rgb2y(img):
    if img.ndim != 4 or img.shape[1] != 3:
        raise ValueError("Input must be an RGB image with shape [B,3,H,W]")
    return 0.299 * img[:, 0, :, :] + 0.587 * img[:, 1, :, :] + 0.114 * img[:, 2, :, :]


def to_uint8(x01):
    return (x01 * 255).clip(0, 255).astype(np.uint8)


def save_chw(img_chw, path):
    img_np = img_chw.detach().cpu().numpy()
    img_np = np.transpose(img_np, (1, 2, 0))
    img_uint8 = to_uint8(img_np)
    Image.fromarray(img_uint8).save(path)


def save_npy_chw(img_chw: torch.Tensor, path_no_ext: str):
    arr = img_chw.detach().cpu().float().numpy()
    np.save(path_no_ext + ".npy", arr.astype(np.float32))


def crop_patch(img_chw, x, y, p):
    return img_chw[:, y:y + p, x:x + p]


def _get_scale_from_batch(batch, default_scale=1.0):
    if 'scale' not in batch:
        return float(default_scale)
    s = batch['scale']
    if torch.is_tensor(s):
        if s.numel() == 1:
            return float(s.item())
        else:
            return float(s[0].item())
    return float(s)


def eval_psnr(loader, model, data_norm=None, eval_type=None, eval_bsize=None,
              scale_max=4, verbose=False, mcell=False, debug=False, vis_cfg=None):
    model.eval()

    if data_norm is None:
        data_norm = {'inp': {'sub': [0], 'div': [1]}, 'gt': {'sub': [0], 'div': [1]}}

    t = data_norm['inp']
    inp_sub = torch.FloatTensor(t['sub']).view(1, -1, 1, 1).cuda()
    inp_div = torch.FloatTensor(t['div']).view(1, -1, 1, 1).cuda()
    t = data_norm['gt']
    gt_sub = torch.FloatTensor(t['sub']).view(1, -1, 1, 1).cuda()
    gt_div = torch.FloatTensor(t['div']).view(1, -1, 1, 1).cuda()

    psnr_averager = utils.Averager()
    ssim_averager = utils.Averager()

    pbar = tqdm(loader, leave=False, desc="Evaluation")

    total_pure_time = 0.0
    total_samples = 0

    with torch.no_grad():
        cnt = 0
        for batch in pbar:
            cnt += 1
            try:
                for k, v in batch.items():
                    if torch.is_tensor(v):
                        batch[k] = v.cuda(non_blocking=True)
            except Exception as e:
                print(f"\n[Error] Skipping batch {cnt}: Data loading failed with error: {e}")
                continue

            inp = (batch['inp'] - inp_sub) / inp_div
            coord = batch['coord']
            cell = batch['cell']
            coord_uv = batch.get('coord_uv')

            if not mcell:
                c = 1.0
            else:
                scale = _get_scale_from_batch(batch, default_scale=scale_max)
                c = max(scale / float(scale_max), 1.0)

            torch.cuda.synchronize()
            start_time = time.time()

            if eval_bsize is None:
                pred = model(inp, coord, cell * c, coord_uv)
            else:
                pred = batched_predict(model, inp, coord, cell * c, eval_bsize, coord_uv)

            torch.cuda.synchronize()
            end_time = time.time()
            total_pure_time += (end_time - start_time)
            total_samples += inp.shape[0]

            pred = pred * gt_div + gt_sub
            pred = pred.clamp(0, 1)

            if batch['gt'].max() > 1.5:
                gt = batch['gt'] / 255.0
            else:
                gt = batch['gt']
            gt = gt.clamp(0, 1)

            do_save_vis = (vis_cfg is not None and vis_cfg.get('save_vis', False))

            if do_save_vis:
                if pred.ndim == 4 and pred.shape[1] == 3:
                    vx, vy, vp = int(vis_cfg['x']), int(vis_cfg['y']), int(vis_cfg['patch'])
                    vis_out = vis_cfg['vis_out']
                    os.makedirs(vis_out, exist_ok=True)

                    sr_img = pred[0]
                    gt_img = gt[0]

                    save_chw(sr_img, os.path.join(vis_out, f'{cnt:03d}_SR_full.png'))
                    save_chw(gt_img, os.path.join(vis_out, f'{cnt:03d}_GT_full.png'))

                    sr_crop = crop_patch(sr_img, vx, vy, vp)
                    save_chw(sr_crop, os.path.join(vis_out, f'{cnt:03d}_SR_crop_p{vp}.png'))

            pred_y = rgb2y(pred)
            gt_y = rgb2y(gt)
            psnr_val = utils.calc_psnr(pred_y, gt_y)

            pred_np = pred_y.detach().cpu().numpy()
            gt_np = gt_y.detach().cpu().numpy()
            batch_ssim = 0
            for i in range(pred_np.shape[0]):
                batch_ssim += ssim_metric(pred_np[i], gt_np[i], data_range=1.0)
            batch_ssim /= pred_np.shape[0]

            psnr_averager.add(psnr_val.item(), inp.shape[0])
            ssim_averager.add(batch_ssim, inp.shape[0])

            if verbose:
                pbar.set_description(f"PSNR: {psnr_averager.item():.4f}, SSIM: {ssim_averager.item():.4f}")

    if total_samples > 0:
        avg_inference_time = total_pure_time / total_samples
        print(f"\n[Inference Stats] Total samples: {total_samples}, Avg time: {avg_inference_time:.4f}s / image")

    return psnr_averager.item(), ssim_averager.item()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./configs/test.yaml')
    parser.add_argument('--model')
    parser.add_argument('--scale_max', default='4')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--mcell', action='store_true')

    parser.add_argument('--save_vis', action='store_true')
    parser.add_argument('--vis_out', type=str, default='vis_out')
    parser.add_argument('--vis_index', type=int, default=0)
    parser.add_argument('--x', type=int, default=40)
    parser.add_argument('--y', type=int, default=20)
    parser.add_argument('--patch', type=int, default=96)
    parser.add_argument('--save_lr', action='store_true')

    parser.add_argument('--save_npy', action='store_true')
    parser.add_argument('--npy_out', type=str, default='npy_out')

    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    spec = config['test_dataset']
    dataset = datasets.make(spec['dataset'])
    dataset = datasets.make(spec['wrapper'], args={'dataset': dataset})
    loader = DataLoader(
        dataset, batch_size=spec['batch_size'],
        num_workers=8, pin_memory=True, shuffle=False
    )

    model_payload = torch.load(args.model)
    model_spec = model_payload['model']
    model = models.make(model_spec, load_sd=True).cuda()
    model.eval()

    t_start = time.time()
    print(">>> Evaluation function loaded from:", inspect.getfile(eval_psnr))

    vis_cfg = None
    if args.save_vis or args.save_npy:
        vis_cfg = {
            'save_vis': args.save_vis,
            'vis_out': args.vis_out,
            'vis_index': args.vis_index,
            'x': args.x,
            'y': args.y,
            'patch': args.patch,
            'save_lr': args.save_lr,
            'save_npy': args.save_npy,
            'npy_out': args.npy_out
        }

    psnr_res, ssim_res = eval_psnr(
        loader, model,
        data_norm=config.get('data_norm'),
        eval_type=config.get('eval_type'),
        eval_bsize=config.get('eval_bsize'),
        scale_max=int(args.scale_max),
        verbose=True,
        mcell=args.mcell,
        debug=True,
        vis_cfg=vis_cfg
    )

    t_end = time.time()
    print(
        f"Final PSNR: {psnr_res:.4f}, SSIM: {ssim_res:.4f}, Total Evaluation Time: {utils.time_text(t_end - t_start)}")