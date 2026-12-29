"""One paired 12-epoch RA-FDT run. Invoke from the paper2_ours_code root."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import torch
import yaml


def find_config(parent, name):
    matches = [p for p in parent.rglob('*.y*ml')
               if p.suffix in ('.yaml', '.yml') and name in p.stem]
    if not matches:
        matches = [p for p in parent.rglob('*.y*ml') if p.suffix in ('.yaml', '.yml')
                   and name in p.read_text(encoding='utf-8-sig')]
    if len(matches) != 1:
        raise ValueError(f'Specify --config for {name}, candidates: {matches}')
    return matches[0]


def overrides(cfg, split, data):
    optimizer = cfg['optimizer']
    for group in [optimizer, *optimizer.get('params', [])]:
        if 'lr' in group:
            group['lr'] = float(group['lr']) * .1
    values = dict(optimizer=optimizer, epoches=12, lrsheduler='flatcosine',
                  warmup_iter=1, flat_epoch=0, no_aug_epoch=0, lr_gamma=.05,
                  checkpoint_freq=12, use_ema=True, resume=None, last_epoch=-1,
                  eval_spatial_size=[768, 768])
    values.update({
        'train_dataloader.total_batch_size': 8,
        'train_dataloader.collate_fn.base_size': 768,
        'train_dataloader.collate_fn.base_size_repeat': None,
        'train_dataloader.collate_fn.stop_epoch': 12,
        'train_dataloader.collate_fn.mixup_prob': 0.,
        'train_dataloader.dataset.transforms.mosaic_prob': 0.,
        'train_dataloader.dataset.transforms.policy.name': 'default',
        'train_dataloader.dataset.transforms.ops': [
            dict(type='Resize', size=[768, 768]),
            dict(type='SanitizeBoundingBoxes', min_size=1),
            dict(type='ConvertPILImage', dtype='float32', scale=True),
            dict(type='ConvertBoxes', fmt='cxcywh', normalize=True)],
        'DFINETransformer.orchard_flags': '',
    })
    for phase in ('train', 'val'):
        ann = data / 'coco' / split / (phase + '.json')
        if not ann.is_file():
            raise FileNotFoundError(ann)
        values[f'{phase}_dataloader.dataset.img_folder'] = str(data)
        values[f'{phase}_dataloader.dataset.ann_file'] = str(ann)
    return [k + '=' + yaml.safe_dump(v, default_flow_style=True, width=100000).split('\n...')[0].strip()
            for k, v in values.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', choices=['CA-P','CA-E','GS-P','GS-E'])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--data', type=Path, default=Path('../../data/GYMNSA'))
    parser.add_argument('--out', type=Path, default=Path('../runs_rafdt_12ep'))
    parser.add_argument('--micro', type=int, default=4, choices=[1,2,4,8])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if root != Path.cwd().resolve():
        parser.error('Run from ' + str(root))
    sys.path.insert(0, str(root))
    from engine.core import yaml_utils
    code, arm = args.run.lower().split('-')
    split = {'ca': 'cross_altitude', 'gs': 'grouped_std'}[code]
    name = f'D01_d4aug_{code}_s0'
    config = args.config or find_config(root.parent, name)
    checkpoint = args.checkpoint or root.parent / 'runs_90ep' / name / 'best_stg1.pth'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if not state.get('ema', {}).get('module'):
        raise ValueError(f'Missing EMA in {checkpoint}')
    del state
    cfg = yaml_utils.load_config(str(config))
    updates = overrides(cfg, split, args.data.resolve())
    out = args.out / args.run
    env = dict(os.environ, RAFDT_MODE='d01p' if arm == 'p' else 'd03_rafdt_w1',
               RAFDT_MICROBATCH=str(args.micro), RAFDT_WEIGHT='0.25', RAFDT_BOX_WEIGHT='0.5',
               RAFDT_TEACHER='quality', RAFDT_MIN_IOU='0.5', RAFDT_SYMMETRIC='0',
               RAFDT_WARMUP_EPOCHS='1.2')
    cmd = [sys.executable, '-B', 'train.py', '-c', str(config), '-t', str(checkpoint),
           '-d', 'cuda', '--seed', '0', '--use-amp', '--output-dir', str(out),
           '--summary-dir', str(out / 'summary'), '-u', *updates]
    print(args.run, config, checkpoint, out, env['RAFDT_MODE'], flush=True)
    out.mkdir(parents=True, exist_ok=False)
    subprocess.run(cmd, env=env, check=True)


if __name__ == '__main__':
    main()
