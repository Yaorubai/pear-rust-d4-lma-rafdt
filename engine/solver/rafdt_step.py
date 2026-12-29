"""Opt-in paired training. Optimizer, clipping, EMA and LR stay at outer-step cadence."""
import os
import random
from dataclasses import replace

import torch

from ..deim.d4_group import transform_boxes, transform_image
from ..deim.rafdt_loss import RAFDTConfig, compute_rafdt_loss


def config_from_env():
    mode = os.getenv('RAFDT_MODE', 'off').lower()
    if mode == 'off':
        return None
    return RAFDTConfig(mode=mode, weight=float(os.getenv('RAFDT_WEIGHT', '1')),
                       box_weight=float(os.getenv('RAFDT_BOX_WEIGHT', '0')),
                       symmetric=os.getenv('RAFDT_SYMMETRIC', '0') == '1',
                       teacher=os.getenv('RAFDT_TEACHER', 'quality'),
                       min_iou=float(os.getenv('RAFDT_MIN_IOU', '0')))


def make_views(samples, targets):
    if samples.shape[-1] != samples.shape[-2]:
        raise ValueError('paired D4 training requires square inputs')
    views = [[], []]
    annotations = [[], []]
    groups = []
    for x, t in zip(samples, targets):
        a, g = random.randrange(8), random.randrange(1, 8)
        groups.append(g)
        # Assign after shared filtering, including independent Mosaic copies.
        t = dict(t, instance_ids=torch.arange(len(t['boxes']), device=x.device))
        for i, action in enumerate((a, g)):
            x = transform_image(x, action)
            t = dict(t, boxes=transform_boxes(t['boxes'].float(), action))
            if 'masks' in t:
                t['masks'] = transform_image(t['masks'], action)
            views[i].append(x)
            annotations[i].append(t)
    return [torch.stack(v) for v in views], annotations, groups


def paired_backward(model, criterion, samples, targets, metas, scaler, cfg):
    n = len(samples)
    micro = int(os.getenv('RAFDT_MICROBATCH', '0')) or n
    if micro < 1:
        raise ValueError('RAFDT_MICROBATCH must be nonnegative')
    cfg = replace(cfg, image_size=samples.size(-1))
    warm = float(os.getenv('RAFDT_WARMUP_EPOCHS', '0')) * metas['epoch_step']
    ramp = min(1., (metas['global_step'] + 1) / warm) if warm > 0 else 1.
    matcher = getattr(criterion, 'module', criterion).matcher
    totals, diagnostics = {}, {}
    xs, ts, groups = make_views(samples, targets)
    for start in range(0, n, micro):
        sl = slice(start, start + micro)
        fraction = len(groups[sl]) / n
        outputs, losses = [], {}
        for x, t in zip(xs, ts):
            with torch.autocast(samples.device.type, enabled=scaler is not None):
                out = model(x[sl], targets=t[sl])
            outputs.append(out)
            det = criterion(out, t[sl], **dict(metas, samples=x[sl]))
            for key, value in det.items():
                losses[key] = losses.get(key, 0.) + .5 * value
        ec, stats = compute_rafdt_loss(*outputs, ts[0][sl], ts[1][sl], groups[sl],
                                       matcher, outputs[0]['reg_scale'], cfg)
        losses['loss_rafdt'] = ramp * ec
        loss = fraction * sum(losses.values())
        (scaler.scale(loss) if scaler is not None else loss).backward()
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.) + fraction * value.detach()
        for key, value in stats.items():
            if key == 'rafdt_pair_coverage':
                continue
            if key not in ('rafdt_valid_pairs', 'rafdt_valid_gt'):
                value = value * stats['rafdt_valid_pairs']
            diagnostics[key] = diagnostics.get(key, 0.) + value
        del outputs, out, det, losses, ec, loss
    count = diagnostics['rafdt_valid_pairs']
    for key in ('rafdt_box_ee', 'rafdt_ref_misalign', 'rafdt_fdr_ee', 'rafdt_qualified'):
        diagnostics[key] = diagnostics[key] / count.clamp_min(1)
    diagnostics['rafdt_pair_coverage'] = count / diagnostics['rafdt_valid_gt'].clamp_min(1)
    return totals, diagnostics
