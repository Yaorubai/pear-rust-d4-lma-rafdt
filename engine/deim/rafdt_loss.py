"""Final-layer, GT-anchored D4 consistency. All distances in FP32."""
from dataclasses import dataclass

import torch

from .d4_group import inverse_boxes, inverse_edges
from .dfine_utils import weighting_function

MODES = ('off', 'd01p', 'd02_box', 'd03_rafdt_w1', 'd04_raw_js', 'd05_raw_w1')


@dataclass(frozen=True)
class RAFDTConfig:
    mode: str = 'off'
    weight: float = 1.
    box_weight: float = 0.
    symmetric: bool = False
    teacher: str = 'quality'  # or fixed view1 / view2
    min_iou: float = 0.
    image_size: int = 768

    def __post_init__(self):
        if self.mode not in MODES or self.teacher not in ('quality', 'view1', 'view2'):
            raise ValueError((self.mode, self.teacher))
        if not 0 <= self.min_iou <= 1 or self.image_size <= 0:
            raise ValueError("invalid IoU threshold or image size")


def overlap(a, b):
    """Aligned IoU and GIoU without an NxN matrix."""
    def ends(x):
        half = x[:, 2:].clamp_min(0) / 2
        return x[:, :2] - half, x[:, :2] + half

    l, r = ends(a)
    u, v = ends(b)
    inter = (torch.minimum(r, v) - torch.maximum(l, u)).clamp_min(0).prod(-1)
    union = (r-l).prod(-1) + (v-u).prod(-1) - inter
    cover = (torch.maximum(r, v) - torch.minimum(l, u)).prod(-1)
    iou = inter / union.clamp_min(1e-12)
    return iou, iou - (cover - union) / cover.clamp_min(1e-12)


def support(ref, offsets):
    """offsets = weighting_function / abs(reg_scale). Do not clip tails."""
    center, size = ref.detach().chunk(2, -1)
    sign = ref.new_tensor([-1, -1, 1, 1])
    return (center.repeat(1, 2).unsqueeze(-1)
            + (size.repeat(1, 2) * sign).unsqueeze(-1) * (.5 + offsets))


def physical_w1(p, q, x, y):
    """Exact CDF integration over the union. Equal atoms span zero length."""
    t, idx = torch.cat((x, y), -1).sort(-1)
    delta = torch.cat((p, -q), -1).gather(-1, idx).cumsum(-1)
    return (delta[..., :-1].abs() * t.diff(dim=-1)).sum(-1)


def _valid(t, classes):
    b, label = t['boxes'].float(), t['labels']
    ids = t.get('instance_ids', t.get('gt_ids', t.get('gt_id')))
    if ids is None:
        ids = torch.arange(len(b), device=b.device)
    ids = ids.reshape(-1)
    _, inv, counts = ids.unique(return_inverse=True, return_counts=True)
    ok = (ids >= 0) & (counts[inv] == 1) & (label >= 0) & (label < classes)
    ok &= torch.isfinite(b).all(-1) & (b[:, 2:] > 0).all(-1)
    for key in ('iscrowd', 'ignore'):
        # COCO already drops crowd at source. Crop/MixUp may leave a stale
        # all-zero iscrowd vector with the pre-augmentation length.
        if key in t and t[key].numel() == len(b):
            ok &= ~t[key].reshape(-1).bool()
    return dict(boxes=b[ok], labels=label[ok], instance_ids=ids[ok])


@torch.no_grad()
def _match(out, targets, matcher):
    # DFINETransformer has already split off the DN prefix.
    final = {k: out[k].float() for k in ('pred_logits', 'pred_boxes')}
    indices = matcher(final, targets)['indices']
    maps = []
    for (queries, rows), t in zip(indices, targets):
        ids = t['instance_ids'].tolist()
        maps.append({ids[j]: (i, j) for i, j in zip(queries.tolist(), rows.tolist())
                     if 0 <= j < len(ids) and 0 <= i < final['pred_boxes'].size(1)})
    return maps


def _offsets(out, reg_scale):
    device = out['pred_boxes'].device
    bins = out['pred_corners'].flatten(2).size(-1) // 4
    scale = torch.as_tensor(out.get('reg_scale', reg_scale), device=device,
                            dtype=torch.float32).detach().abs().reshape(1)
    up = torch.as_tensor(out.get('up', .5), device=device,
                         dtype=torch.float32).detach().reshape(1)
    return weighting_function(bins-1, up, scale) / scale


def _gather(out, batch, queries, z, g=None):
    def take(key):
        return out[key][batch, queries].float()

    box, ref = take('pred_boxes'), take('ref_points').detach()
    logits = take('pred_corners').reshape(len(box), 4, -1)
    if g is not None:
        box, ref = inverse_boxes(box, g), inverse_boxes(ref, g)
        logits = inverse_edges(logits, g)
    return box, ref, logits.softmax(-1), z, take('pred_logits')


def paired_views(out1, out2, targets1, targets2, g_id, matcher, reg_scale):
    """Return aligned rows and valid GT count. Call under disabled autocast."""
    classes = out1['pred_logits'].size(-1)
    a, b = [[_valid(t, classes) for t in ts] for ts in (targets1, targets2)]
    total = sum(len(t['boxes']) for t in a)
    if not total or not any(len(t['boxes']) for t in b):
        return None, total
    m1, m2 = _match(out1, a, matcher), _match(out2, b, matcher)
    z1, z2 = _offsets(out1, reg_scale), _offsets(out2, reg_scale)
    if torch.is_tensor(g_id):
        g_id = g_id.tolist()
    groups = [g_id] * len(a) if isinstance(g_id, int) else g_id
    if len(groups) != len(a) or len(a) != len(b):
        raise ValueError('expected one relative D4 id and two targets per image')
    left, right, gt, labels, keys = [], [], [], [], []
    for i, (ma, mb) in enumerate(zip(m1, m2)):
        common = sorted(ma.keys() & mb.keys())
        if not common:
            continue
        qa, rows = zip(*(ma[j] for j in common))
        qb = [mb[j][0] for j in common]
        left.append(_gather(out1, i, list(qa), z1))
        right.append(_gather(out2, i, qb, z2, groups[i]))
        gt.append(a[i]['boxes'][list(rows)])
        labels.append(a[i]['labels'][list(rows)])
        keys.extend((i, j) for j in common)
    if not left:
        return None, total

    def combine(parts):
        return tuple(col[0] if k == 3 else torch.cat(col)
                     for k, col in enumerate(zip(*parts)))

    return (combine(left), combine(right), torch.cat(gt), torch.cat(labels), keys), total


def errors(pair, image_size):
    (a, r, p, z, _), (b, s, q, u, _), gt, _, _ = pair
    dist = physical_w1(p, q, support(r, z), support(s, u))
    size = gt[:, 2:]
    floor = 4. / image_size
    shift = (a[:, :2] - b[:, :2]).norm(dim=-1)
    return dict(ref_misalign=1-overlap(r, s)[0], box_ee=1-overlap(a, b)[0],
                center_ee=shift / size.norm(dim=-1).clamp_min(floor),
                center_px=shift * image_size, physical_w1=dist.mean(-1),
                fdr_ee=(dist / size.repeat(1, 2).clamp_min(floor)).mean(-1))


def _directed(x, y, first_teacher, cfg):
    if cfg.symmetric:
        # For symmetric distances, identical forward values and half of each
        # side's gradient equal the mean of the two stop-gradient directions.
        return tuple(t.detach() + .5 * (t - t.detach()) for t in (x, y))
    if cfg.teacher == 'view1':
        return x.detach(), y
    if cfg.teacher == 'view2':
        return x, y.detach()
    mask = first_teacher.reshape(-1, *([1] * (x.ndim-1)))
    return torch.where(mask, x.detach(), x), torch.where(mask, y, y.detach())


def compute_rafdt_loss(out1, out2, targets1, targets2, g_id, matcher, reg_scale, cfg):
    with torch.autocast(device_type=out1['pred_boxes'].device.type, enabled=False):
        return _compute(out1, out2, targets1, targets2, g_id, matcher, reg_scale, cfg)


def _compute(out1, out2, targets1, targets2, g_id, matcher, reg_scale, cfg):
    zero = sum(o[k].reshape(-1)[:0].float().sum() for o in (out1, out2)
               for k in ('pred_boxes', 'pred_corners', 'pred_logits') if k in o)
    if not zero.requires_grad and torch.is_grad_enabled():
        zero.requires_grad_()
    stats = {'rafdt_' + k: zero.detach() for k in
             ('valid_pairs', 'valid_gt', 'pair_coverage', 'ref_misalign', 'box_ee', 'fdr_ee', 'qualified')}
    if cfg.mode == 'off':
        return zero, stats
    pair, total = paired_views(out1, out2, targets1, targets2, g_id, matcher, reg_scale)
    stats['rafdt_valid_gt'] = zero.new_tensor(total)
    if pair is None:
        return zero, stats
    (a, r, p, z, _), (b, s, q, u, _), gt, labels, keys = pair
    with torch.no_grad():
        qa, qb = overlap(a, gt)[0], overlap(b, gt)[0]
        best = torch.maximum(qa, qb)
        w = best * (best >= cfg.min_iou) if cfg.min_iou else torch.ones_like(best)
        stats['rafdt_valid_pairs'] = a.new_tensor(len(a))
        stats['rafdt_pair_coverage'] = a.new_tensor(len(a) / total)
        stats['rafdt_qualified'] = (best >= .5).float().mean()
    if cfg.mode == 'd01p':
        a, b, p, q = (t.detach() for t in (a, b, p, q))
    else:
        a, b = _directed(a, b, qa >= qb, cfg)
        p, q = _directed(p, q, qa >= qb, cfg)
    ee = errors(((a, r, p, z, None), (b, s, q, u, None), gt, labels, keys), cfg.image_size)
    for k in ('box_ee', 'ref_misalign', 'fdr_ee'):
        stats['rafdt_' + k] = ee[k].detach().mean()
    if cfg.mode == 'd01p':
        return zero, stats

    def average(v):
        return (w * v).sum() / w.sum().clamp_min(1e-8)

    if cfg.mode == 'd02_box' or cfg.box_weight:
        box = average((a-b).abs().sum(-1) + 1 - overlap(a, b)[1])
        if cfg.mode == 'd02_box':
            return cfg.weight * box, stats
    if cfg.mode == 'd04_raw_js':
        m = (p+q) / 2
        def kl(t):
            return (t * (t.clamp_min(1e-30).log() - m.clamp_min(1e-30).log())).sum(-1)
        distance = ((kl(p) + kl(q)) / 2).mean(-1)
    elif cfg.mode == 'd05_raw_w1':
        distance = ((p-q).cumsum(-1)[..., :-1].abs() * z.diff()).sum(-1).mean(-1)
    else:
        distance = ee['fdr_ee']
    loss = cfg.weight * average(distance)
    if cfg.box_weight:
        loss = loss + cfg.box_weight * box
    return loss, stats
