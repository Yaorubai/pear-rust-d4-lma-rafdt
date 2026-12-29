"""Auxiliary losses for one-class, normalized cxcywh detection. No GT at inference."""
import torch
from torch import nn
from torch.nn import functional as F

def ring_head(dim):
    net=nn.Sequential(nn.Linear(2*dim,32),nn.SiLU(),nn.Linear(32,1))
    nn.init.constant_(net[-1].bias,-2.)
    return net

def reference(mod, feat, inner, boxes, alpha, memo, xy_override=None):
    # V1.2: 优先复用 HALVModule 经 min_span_px 截断的环带坐标，确保与采样特征 100% 对齐
    if xy_override is not None:
        xy = xy_override.float()
    else:
        xy = boxes[..., :2].unsqueeze(-2) + boxes[..., 2:].unsqueeze(-2) * mod.ring_pts.float()
    valid = ((xy >= 0) & (xy < 1)).all(-1)
    # V1.2: 强制脱离 AMP FP16，并提高 mass 安全阈值至 1e-4，彻底根治 1/mass 梯度溢出
    dev_type = "cuda" if feat.is_cuda else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=(mod.occupancy[0].weight.dtype != torch.float32), dtype=(mod.occupancy[0].weight.dtype if mod.occupancy[0].weight.dtype != torch.float32 else torch.bfloat16)):
        feat_f = feat.float()
        inner_f = inner.float()
        logits = mod.occupancy(torch.cat((feat_f, feat_f - inner_f.unsqueeze(-2)), -1)).squeeze(-1).float()
        weight = alpha.squeeze(-1).float() * valid.float() * (1.0 - logits.sigmoid())
        mass = weight.sum(-1, keepdim=True)
        safe = mass > 1e-4
        norm_w = torch.where(safe, weight / mass.clamp_min(1e-4), torch.zeros_like(weight))
        safe_mass = torch.where(safe, mass, torch.zeros_like(mass))
    if memo is not None:
        memo.update(xy=xy, valid=valid, occ=logits)
    return norm_w.unsqueeze(-1), safe_mass


def iou(p,g):
    p0,p1=p[...,:2]-p[...,2:]/2,p[...,:2]+p[...,2:]/2
    g0,g1=g[...,:2]-g[...,2:]/2,g[...,:2]+g[...,2:]/2
    inter=(torch.minimum(p1,g1)-torch.maximum(p0,g0)).clamp_min(0).prod(-1)
    return inter/(p[...,2:].prod(-1)+g[...,2:].prod(-1)-inter).clamp_min(1e-9)

@torch.no_grad()
def attribution(p,g):
    levels=torch.arange(50,100,5,device=p.device).float()/100
    def value(b):return (iou(b,g)[...,None]>=levels).float().mean(-1)
    v=value(p)
    c=value(torch.cat((g[:,:2],p[:,2:]),1))
    s=value(torch.cat((p[:,:2],g[:,2:]),1))
    gains=torch.stack((1-v+c-s,1-v+s-c),1).clamp_min(0)*.5
    return gains/gains.sum(1,keepdim=True).clamp_min(1e-6)

def repair(p,g):
    weights=attribution(p,g)
    size=g[:,2:].clamp_min(.005)
    diff=torch.cat(((p[:,:2]-g[:,:2])/size,
                    (p[:,2:].clamp_min(.005)/size).log()),1)
    terms=F.smooth_l1_loss(diff,torch.zeros_like(diff),reduction='none',beta=.1)
    return (weights*terms.reshape(-1,2,2).mean(2)).sum()

def occ_loss(xy,valid,score,g,t):
    # Soft occupancy in a narrow band around all other GT edges.
    dist=((xy[:,:,None,:]-g[None,None,:,:2]).abs()/
          (g[None,None,:,2:]*.5).clamp_min(1e-6)).amax(-1)
    near=((1.1-dist)*5).clamp(0,1)
    near=near.masked_fill((torch.arange(len(g),device=g.device)[None,:]==t[:,None])[:,None,:],0.)
    target=near.amax(-1)
    return (F.binary_cross_entropy_with_logits(score,target,reduction='none')*valid).sum()/8

@torch.no_grad()
def choose(boxes,g,q,t,ignore,logits,inner,outer,rgb):
    # Skip possible duplicates, poor positives, tiny/huge decoys and edge contacts.
    delta=(boxes[:,None,:2]-g[None,:,:2]).abs()
    safe=(delta>(boxes[:,None,2:]*.5+g[None,:,2:]*.6)).any(-1).all(-1)
    safe[ignore]=False
    prob=logits.flatten().sigmoid()
    safe &= (prob>.03)&(prob<.60)
    def distance(feat):
        u=F.normalize(feat.float(),dim=-1)
        return (1-u[q]@u.T).clamp_min(0)
    shape=(boxes[:,2:].clamp_min(.001).log())
    dsize=(shape[q,None]-shape[None]).abs().amax(-1)
    dcolor=torch.cdist(rgb[q],rgb,p=1)/rgb.size(-1)
    context=distance(outer)
    cost=dsize+context+distance(inner)+dcolor-prob[None]*.25
    ok=safe[None,:]&(dsize<.6)&(dcolor<.2)&(context<.65)
    ok &= (iou(boxes[q],g[t])>=.5)[:,None]
    vals,neg=cost.masked_fill(~ok,torch.inf).min(1)
    use=vals.isfinite()
    return q[use],neg[use]

def paired(m,b,pos,neg):
    # Both signs see the same reference in each comparison, no pixel editing.
    module,head=m['module'],m['head']
    def score(idx,ref):
        delta=m['inner'][b,idx]-ref
        z=torch.cat((delta,delta.abs(),m['var'][b,idx]),-1)
        correction=module.host_gate(ref).sigmoid()*module.mlp_halv(z)
        return head(m['query'][b,idx].float()+module.gamma_halv*correction).flatten()
    margins=[]
    for src in (pos,neg):
        ref=m['outer'][b,src]
        margins.append(score(pos,ref)-score(neg,ref))
    return F.softplus(.5-torch.minimum(*margins)).sum()

def extra(out,targets,indices,union,samples=None,epoch=0):
    m=out['orchard']
    flags=m['flags']
    boxes=out['pred_boxes'].float()
    zero=boxes.sum()*0.
    sums={k:zero for k in flags}
    if 'R' in flags:sums['R']=m['occ'].sum()*0.
    count=pairs=0
    if 'P' in flags and samples is not None:
        # Matching descriptors are detached, sampled at core and ring points.
        with torch.no_grad():
            grid=boxes[...,:2].unsqueeze(-2)+boxes[...,2:].unsqueeze(-2)*m['module'].all_pts.float()
            colors=F.grid_sample(samples.float(),grid*2-1,padding_mode='border',align_corners=False)
            rgb=torch.cat((colors[...,:5].mean(-1),colors[...,5:].mean(-1),
                           colors[...,5:].std(-1)),1).transpose(1,2)
    for b,(q,t) in enumerate(indices):
        if not len(q):continue
        q,t=q.to(boxes.device),t.to(boxes.device)
        g=targets[b]['boxes'].float()
        count+=len(q)
        if 'L' in flags:sums['L']=sums['L']+repair(boxes[b,q],g[t])
        if 'R' in flags:
            sums['R']=sums['R']+occ_loss(m['xy'][b,q],m['valid'][b,q],m['occ'][b,q],g,t)
        if 'P' in flags and epoch>=4 and samples is not None and not any(k in targets[b] for k in ('is_mosaic','mixup')):
            ignore=torch.cat((q,union[b][0].to(q.device)))
            pos,neg=choose(boxes[b],g,q,t,ignore,out['pred_logits'][b],m['inner'][b],m['outer'][b],rgb[b])
            if len(pos):
                sums['P']=sums['P']+paired(m,b,pos,neg)
                pairs+=len(pos)
    losses={}
    if 'R' in flags:losses['loss_ring']=.25*sums['R']/max(count,1)
    if 'L' in flags:losses['loss_repair']=.5*sums['L']/max(count,1)
    if 'P' in flags:losses['loss_pair']=.1*sums['P']/max(pairs,4)
    return losses