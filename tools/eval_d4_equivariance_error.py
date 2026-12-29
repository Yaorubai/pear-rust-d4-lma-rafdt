"""Frozen D-FINE validation, identity versus each nonidentity D4 action."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torchvision.ops import box_convert



def load_model(cfg, checkpoint, device):
    cfg.yaml_cfg.setdefault('HGNetv2', {})['pretrained'] = False
    model = cfg.model
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state.get('ema') is not None:
        state = state['ema']['module']
    else:
        state = state.get('model', state.get('state_dict', state))
    model.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()}, strict=True)
    return model.to(device).eval().requires_grad_(False)


def forward(model, images, targets):
    # The inner TransformerDecoder returns these tensors even in eval mode.
    captured = {}
    def hook(module, inputs, output):
        captured.update(pred_corners=output[2][-1], ref_points=output[3][-1])
    head = model.decoder
    handle = head.decoder.register_forward_hook(hook)
    try:
        result = model(images, targets=targets)
    finally:
        handle.remove()
    return dict(result, **captured, up=head.up, reg_scale=head.reg_scale)


def normalize(targets, side, ops, device):
    conversion = next((op for op in reversed(ops) if op['type'] == 'ConvertBoxes'), {})
    result = []
    for t in targets:
        t = {k: v.to(device) for k, v in t.items()}
        boxes = t['boxes'].as_subclass(torch.Tensor).float()
        fmt = (conversion.get('fmt') or 'xyxy').lower()
        if fmt != 'cxcywh':
            boxes = box_convert(boxes, fmt, 'cxcywh')
        if not conversion.get('normalize', False):
            boxes = boxes / side
        result.append(dict(t, boxes=boxes, instance_ids=torch.arange(len(boxes), device=device)))
    return result


def summarize(rows, total, baseline):
    if not rows:
        return dict(valid_gt=total, pairs=0, metrics=None)
    keys, values = zip(*rows)
    data = torch.stack(values)
    names = ('box_ee', 'center_ee', 'center_px', 'fdr_ee', 'physical_w1', 'ref_misalign')
    def means(x):
        return dict(count=len(x), **(dict(zip(names, x[:, :6].mean(0).tolist())) if len(x) else {}))
    tp = data[:, 6:].bool()
    both = tp.all(-1)
    ref = data[:, 5] if baseline is None else torch.tensor([baseline[k] for k in keys])
    population = ref if baseline is None else torch.tensor(list(baseline.values()))
    cuts = torch.quantile(population, torch.tensor([.25, .5, .75]))
    groups = torch.bucketize(ref.contiguous(), cuts)
    return dict(valid_gt=total, pairs=len(data), coverage=len(data)/total,
                all_pairs=means(data), common_tp=means(data[both]),
                common_tp_coverage=both.sum().item()/total,
                one_view_miss=int((tp[:, 0] ^ tp[:, 1]).sum()),
                both_miss_matched=int((~tp.any(-1)).sum()),
                ref_quartiles=cuts.tolist(),
                by_ref=[means(data[groups == i]) for i in range(4)])


@torch.inference_mode()
def evaluate(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from engine.core import YAMLConfig, yaml_utils
    from engine.deim.d4_group import transform_image, transform_boxes
    from engine.deim.rafdt_loss import errors, paired_views, overlap

    cfg = YAMLConfig(args.config, **yaml_utils.parse_cli(args.update))
    model = load_model(cfg, args.checkpoint, args.device)
    matcher = cfg.criterion.matcher.to(args.device).eval()
    ops = cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops']
    rows, total = [], 0
    for samples, targets in cfg.val_dataloader:
        side = samples.shape[-1]
        if side != samples.shape[-2]:
            raise ValueError('Use square validation resize for D4')
        samples = samples.to(args.device)
        t = normalize(targets, side, ops, args.device)
        base = forward(model, samples, t)
        image_ids = [int(item['image_id'].item()) for item in t]
        for g in range(1, 8):
            other = [dict(item, boxes=transform_boxes(item['boxes'], g)) for item in t]
            view = forward(model, transform_image(samples, g), other)
            pair, count = paired_views(base, view, t, other, g, matcher, base['reg_scale'])
            total += count
            if pair is None:
                continue
            ee = errors(pair, side)
            v1, v2, gt, labels, ids = pair
            def detected(view):
                score, cls = view[4].sigmoid().max(-1)
                return (cls == labels) & (score >= args.score) & (overlap(view[0], gt)[0] >= .5)
            values = torch.stack([ee[k] for k in ('box_ee','center_ee','center_px','fdr_ee',
                                                   'physical_w1','ref_misalign')]
                                 + [detected(v1), detected(v2)], -1).cpu()
            rows.extend((f'{image_ids[i]}/{j}/{g}', row) for (i, j), row in zip(ids, values))
    baseline = json.loads(args.ref_in.read_text()) if args.ref_in else None
    if args.ref_out:
        with args.ref_out.open('x') as f:
            json.dump({k: row[5].item() for k, row in rows}, f)
    print(json.dumps(summarize(rows, total, baseline), indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('-r', '--checkpoint', required=True)
    parser.add_argument('-d', '--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--score', type=float, default=.3)
    parser.add_argument('--ref-in', type=Path, help='fixed baseline image/GT/action to ref error')
    parser.add_argument('--ref-out', type=Path, help='create new reference JSON, never overwrite')
    parser.add_argument('-u', '--update', nargs='+')
    evaluate(parser.parse_args())
