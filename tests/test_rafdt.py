"""Run with python -B tests/test_rafdt.py. No COCO extension required."""
import contextlib
import importlib.util
import io
import os
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch

# Import the actual repo files without executing the eager COCO registrations.
root = Path(__file__).resolve().parents[1] / 'engine'
for name in ('', 'core', 'deim', 'solver', 'data', 'misc', 'optim'):
    path = '_rafdt_test' + ('.' + name if name else '')
    sys.modules[path] = ModuleType(path)
    sys.modules[path].__path__ = [str(root / name)]
from _rafdt_test.core.workspace import register
sys.modules['_rafdt_test.core'].register = register
from _rafdt_test.deim import d4_group as d
from _rafdt_test.deim.dfine_utils import distance2bbox, weighting_function
from _rafdt_test.deim.matcher import HungarianMatcher
from _rafdt_test.deim.dfine_decoder import DFINETransformer
sys.modules['_rafdt_test.data'].DataLoader = torch.utils.data.DataLoader
# Type annotations in det_engine only, never instantiated by train_one_epoch.
sys.modules['_rafdt_test.data'].CocoEvaluator = object
sys.modules['_rafdt_test.optim'].ModelEMA = object
sys.modules['_rafdt_test.optim'].Warmup = object
from _rafdt_test.misc.logger import MetricLogger, SmoothedValue
sys.modules['_rafdt_test.misc'].MetricLogger = MetricLogger
sys.modules['_rafdt_test.misc'].SmoothedValue = SmoothedValue
from _rafdt_test.deim.deim_criterion import DEIMCriterion
from _rafdt_test.solver.det_engine import train_one_epoch
spec = importlib.util.spec_from_file_location('_ee', root.parent / 'tools/eval_d4_equivariance_error.py')
ee = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ee)
from _rafdt_test.deim.rafdt_loss import RAFDTConfig, compute_rafdt_loss, support, paired_views
from _rafdt_test.solver.rafdt_step import config_from_env, paired_backward

matcher = HungarianMatcher(dict(cost_class=1, cost_bbox=5, cost_giou=2), use_focal_loss=True)
box = torch.tensor([[.375, .5, .25, .125]])
scale = torch.tensor([-4.])
up = torch.tensor([.5])


def target(b=box, ids=(10,)):
    return [dict(boxes=b, labels=torch.zeros(len(b), dtype=torch.long),
                 instance_ids=torch.tensor(ids, dtype=torch.long))]


def output(b=box, ref=None, peak=4, dtype=torch.float32):
    logits = torch.full((1, len(b), 4, 9), -50., dtype=dtype)
    logits[..., peak] = 50
    return dict(pred_logits=torch.ones((1, len(b), 1), dtype=dtype),
                pred_boxes=b[None].to(dtype).clone().requires_grad_(),
                ref_points=(b if ref is None else ref)[None].to(dtype),
                pred_corners=logits.flatten(2).requires_grad_(), up=up, reg_scale=scale,
                dn_outputs=[{}], aux_outputs=[{}])


def compute(a, b, mode='d03_rafdt_w1', g=0, **options):
    return compute_rafdt_loss(a, b, target(), target(d.transform_boxes(box, g)),
                              g, matcher, scale, RAFDTConfig(mode, **options))


class TestRAFDT(unittest.TestCase):
    def test_screen_cli(self):
        from _rafdt_test.core import yaml_utils
        script = importlib.util.spec_from_file_location('_screen', root.parent / 'tools/run_rafdt_screen.py')
        screen = importlib.util.module_from_spec(script)
        script.loader.exec_module(screen)
        config = root.parent / 'configs/deim_dfine/deim_hgnetv2_s_gymnsa_grouped_v3_halv.yml'
        cfg = yaml_utils.load_config(str(config))
        with patch.object(Path, 'is_file', return_value=True):
            args = screen.overrides(cfg, 'cross_altitude', Path('data'))
        parsed = yaml_utils.parse_cli(args)
        self.assertEqual(parsed['epoches'], 12)
        self.assertAlmostEqual(parsed['optimizer']['lr'], 2e-5)
        self.assertAlmostEqual(parsed['optimizer']['params'][0]['lr'], 5e-6)
        self.assertEqual(parsed['train_dataloader']['collate_fn']['stop_epoch'], 12)
        self.assertIsNone(parsed['train_dataloader']['collate_fn']['base_size_repeat'])
        self.assertEqual(parsed['DFINETransformer']['orchard_flags'], '')
        self.assertNotIn('Mosaic', str(parsed['train_dataloader']['dataset']['transforms']['ops']))

    def test_train_one_epoch(self):
        class Detector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.decoder = DFINETransformer(num_classes=1, hidden_dim=32, num_queries=8,
                    feat_channels=[32], feat_strides=[8], num_levels=1, num_layers=2,
                    nhead=4, dim_feedforward=64, num_denoising=4)
                self.calls = 0

            def forward(self, x, targets):
                self.calls += 1
                # Mimic a spatially asymmetric backbone. Pure pointwise inputs
                # can be exactly D4-equivariant at decoder initialization.
                return self.decoder([x + torch.arange(8, device=x.device)], targets)

        cases = [('off', 'cpu'), ('d01p', 'cpu'), ('d03_rafdt_w1', 'cpu')]
        if torch.cuda.is_available():
            cases.append(('d03_rafdt_w1', 'cuda'))
        for mode, device in cases:
            torch.manual_seed(9)
            model = Detector().to(device)
            scaler = torch.amp.GradScaler('cuda', init_scale=32.) if device == 'cuda' else None
            criterion = DEIMCriterion(matcher, dict(loss_mal=1., loss_bbox=5., loss_giou=2.,
                                      loss_fgl=.15, loss_ddf=1.5), ['mal','boxes','local'], num_classes=1)
            optim = torch.optim.SGD(model.parameters(), lr=.001)
            x = torch.randn(2,32,8,8)
            with patch.dict(os.environ, RAFDT_MODE=mode, RAFDT_MICROBATCH='1',
                            RAFDT_MIN_IOU='0', RAFDT_WEIGHT='1'), patch('random.randrange', side_effect=[0,1,0,4]), \
                    contextlib.redirect_stdout(io.StringIO()):
                result = train_one_epoch(False, None, model, criterion, [(x, target()*2)],
                                         optim, torch.device(device), 0, max_norm=.1, scaler=scaler)
            if scaler is not None:
                self.assertEqual(scaler.get_scale(), 32.)
            self.assertEqual(model.calls, 1 if mode == 'off' else 4)
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
            if mode == 'off':
                self.assertNotIn('loss_rafdt', result)
            else:
                self.assertEqual(result['rafdt_valid_pairs'], 2)
                self.assertEqual(result['loss_rafdt'] > 0, mode != 'd01p', result)

    def test_real_decoder_and_eval_hook(self):
        torch.manual_seed(0)
        head = DFINETransformer(num_classes=1, hidden_dim=32, num_queries=8,
                                feat_channels=[32,32,32], num_layers=2, nhead=4,
                                dim_feedforward=64, num_denoising=4)
        feats = [torch.randn(2,32,n,n) for n in (8,4,2)]
        t = target()*2
        a = head(feats, t)
        b = head([x.flip(-1) for x in feats], t)
        self.assertIn('dn_outputs', a)
        self.assertEqual(a['pred_corners'].shape, (2,8,132))
        loss, stats = compute_rafdt_loss(a, b, t, t, 0, matcher, a['reg_scale'],
                                         RAFDTConfig('d03_rafdt_w1', symmetric=True))
        self.assertEqual(stats['rafdt_valid_pairs'], 2)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        class Model:
            decoder = head.eval()
            def __call__(self, images, targets):
                return self.decoder(images, targets)
        with torch.no_grad():
            before = head(feats)
            out = ee.forward(Model(), feats, t)
            after = head(feats)
            self.assertEqual(set(after), {'pred_boxes', 'pred_logits'})
            for key in before:
                self.assertTrue(torch.equal(before[key], after[key]))
            self.assertEqual(out['ref_points'].shape, (2,8,4))
            self.assertFalse(head.decoder._forward_hooks)

    def test_strata(self):
        rows = [(str(i), torch.tensor([.1,.2,1.,.2,.1,i/4,1.,i%2])) for i in range(4)]
        result = ee.summarize(rows, 5, {str(i): i/4 for i in range(4)})
        self.assertEqual(result['common_tp_coverage'], .4)
        self.assertEqual([r['count'] for r in result['by_ref']], [1]*4)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_fp16(self):
        def gpu(obj):
            return {k: v.detach().cuda().requires_grad_(v.requires_grad)
                    for k, v in obj.items() if torch.is_tensor(v)}
        a = gpu(output(dtype=torch.float16))
        b = gpu(output(dtype=torch.float16))
        b['pred_corners'] = torch.zeros_like(b['pred_corners'], requires_grad=True)
        t = [gpu(target()[0])]
        with torch.autocast('cuda', dtype=torch.float16):
            loss, _ = compute_rafdt_loss(a, b, t, t, 0, matcher, scale,
                                        RAFDTConfig('d03_rafdt_w1', teacher='view1'))
        loss.backward()
        self.assertEqual(loss.dtype, torch.float32)
        self.assertIsNone(a['pred_corners'].grad)
        grad = b['pred_corners'].grad
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        print(torch.cuda.get_device_name(), 'FP32 loss', loss.item())

    def test_d4(self):
        im = torch.zeros(8, 12)
        im[1:5, 2:5] = 1
        rect = torch.tensor([[3.5/12, 3/8, 3/12, 4/8]])
        p = torch.arange(36).reshape(1, 4, 9)
        expected = ('LTRB','RTLB','LBRT','RBLT','TRBL','BLTR','TLBR','BRTL')
        for g in range(8):
            x = d.transform_image(im, g)
            y, z = x.nonzero(as_tuple=True)
            h, w = x.shape
            truth = torch.tensor([[(z.float().mean()+.5)/w, (y.float().mean()+.5)/h,
                                   (z.max()-z.min()+1)/w, (y.max()-y.min()+1)/h]])
            b = d.transform_boxes(rect, g)
            self.assertTrue(torch.equal(d.inverse_image(x, g), im))
            self.assertLess((truth-b).abs().max(), 1e-6)
            self.assertLess((d.inverse_boxes(b, g)-rect).abs().max(), 1e-6)
            q = d.transform_edges(p, g)
            self.assertTrue(torch.equal(q, p[:, ['LTRB'.index(c) for c in expected[g]]]))
            self.assertTrue(torch.equal(d.inverse_edges(q, g), p))

    def test_decoder(self):
        z = weighting_function(8, up, scale)
        pts = support(box, z/4)
        for k in (4, 5, 7, 8):
            cx, cy, w, h = distance2bbox(box, z[k].expand(1, 4), scale)[0]
            torch.testing.assert_close(pts[0, :, k], torch.stack(
                (cx-w/2, cy-h/2, cx+w/2, cy+h/2)))

    def test_physical_counterexample(self):
        # z[7]/4=.5. Half-size reference with peak 7 gives the same boundaries.
        ref = box.clone()
        ref[:, 2:] /= 2
        for g in range(8):
            a = output()
            b = output(d.transform_boxes(box, g), d.transform_boxes(ref, g), 7)
            w, stats = compute(a, b, g=g)
            raw, _ = compute(a, b, 'd05_raw_w1', g)
            js, _ = compute(a, b, 'd04_raw_js', g)
            self.assertLess(w.item(), 1e-6)
            self.assertGreater(stats['rafdt_ref_misalign'], .7)
            self.assertGreater(raw.item(), .49)
            self.assertGreater(js.item(), .6)
        print(f'physical={w.item():.8g} raw={raw.item():.8g} js={js.item():.8g}')
        # Identical bin mass on shifted references must instead incur transport.
        c = output(ref=box + torch.tensor([.0625, 0., 0., 0.]))
        self.assertAlmostEqual(compute(a, c)[0].item(), .125, places=6)
        self.assertEqual(compute(a, c, 'd05_raw_w1')[0].item(), 0.)

    def test_correspondence(self):
        b = torch.cat((box, box + torch.tensor([.3, 0, 0, 0])))
        a = output(b)
        c = output(b.flip(0))
        pair, n = paired_views(a, c, target(b, (7,9)), target(b.flip(0), (9,7)), 0, matcher, scale)
        self.assertEqual(n, 2)
        torch.testing.assert_close(pair[0][0], pair[1][0])
        self.assertEqual(pair[-1], [(0,7),(0,9)])

    def test_skips(self):
        for t in (target(box[:0], ()), target(ids=(9,)), target(ids=(-1,)),
                  target(box*0), target(box.repeat(2,1), (10,10))):
            a, b = output(), output()
            loss, stats = compute_rafdt_loss(a, b, target(), t, 0, matcher, scale,
                                             RAFDTConfig('d03_rafdt_w1'))
            self.assertEqual(loss.item(), 0.)
            self.assertEqual(stats.pop('rafdt_valid_gt').item(), 1)
            self.assertTrue(all(v.item() == 0 and not v.requires_grad for v in stats.values()))
            loss.backward()
            self.assertEqual(a['pred_corners'].grad.abs().sum(), 0)

    def test_amp_stopgrad(self):
        for mode in ('d03_rafdt_w1', 'd04_raw_js', 'd05_raw_w1', 'd02_box'):
            a, b = output(dtype=torch.float16), output(box+.01, dtype=torch.float16)
            b['pred_corners'] = torch.zeros_like(b['pred_corners'], requires_grad=True)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                loss, stats = compute(a, b, mode, teacher='view1')
            self.assertEqual(loss.dtype, torch.float32)
            self.assertTrue(all(torch.isfinite(v) and not v.requires_grad for v in stats.values()))
            loss.backward()
            key = 'pred_boxes' if mode == 'd02_box' else 'pred_corners'
            self.assertIsNone(a[key].grad)
            grad = b[key].grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_quality_and_symmetric(self):
        for sym in (True, False):
            a, b = output(box+.01), output()
            loss, _ = compute(a, b, 'd02_box', symmetric=sym, min_iou=.5)
            loss.backward()
            self.assertGreater(a['pred_boxes'].grad.abs().sum(), 0)
            self.assertEqual(bool(b['pred_boxes'].grad.abs().sum()), sym)
        loss, _ = compute(output(box+.4), output(box+.5), min_iou=.5)
        self.assertEqual(loss.item(), 0.)

    def test_microbatch(self):
        class Criterion:
            def __call__(self, out, targets, **kw):
                return {'det': out['pred_logits'].mean()}
        criterion = Criterion()
        criterion.matcher = matcher
        param = torch.tensor(2., requires_grad=True)
        def model(x, targets):
            o = output()
            o['pred_boxes'] = torch.stack([t['boxes'] for t in targets])
            o['ref_points'] = o['pred_boxes']
            o['pred_logits'] = param.expand(len(x), 1, 1)
            o['pred_corners'] = o['pred_corners'].expand(len(x), -1, -1)
            return o
        with patch.dict(os.environ, RAFDT_MICROBATCH='2'):
            losses, stats = paired_backward(model, criterion, torch.zeros(3,3,8,8), target()*3,
                                             dict(epoch_step=2, global_step=0), None, RAFDTConfig('d01p'))
        self.assertEqual(param.grad.item(), 1.)
        self.assertEqual(losses['loss_rafdt'].item(), 0.)
        self.assertEqual(stats['rafdt_valid_pairs'].item(), 3.)

    def test_off(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(config_from_env())
        a = output()
        state = torch.get_rng_state()
        loss, _ = compute_rafdt_loss(a, a, None, None, None, None, None, RAFDTConfig())
        self.assertEqual(loss.item(), 0.)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertIsNone(a['pred_boxes'].grad)


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(torch.__version__, 'CPU tests, CUDA available:', torch.cuda.is_available())
    unittest.main(verbosity=2)
