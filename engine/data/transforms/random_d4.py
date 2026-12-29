# -*- coding: utf-8 -*-
"""Exact D4 Dihedral Group Augmentation for Aerial Orchard Imagery (train-only, 0 params, 0ms inference).

Elements g = (k, hflip) with k in {0, 1, 2, 3} (counter-clockwise 90-deg rotations) and hflip in {0, 1}:
First apply horizontal flip (if hflip=1), then rotate CCW by k*90 degrees.
All 8 elements are bijections on square aerial images and preserve axis-aligned bounding boxes exactly.
"""
from __future__ import annotations

import random
import torch
from PIL import Image
from torchvision.transforms.v2 import Transform
import torchvision.transforms.v2.functional as F
from torchvision.tv_tensors import BoundingBoxes, BoundingBoxFormat

from ...core import register


def apply_d4_to_pil(img: Image.Image, k: int, hflip: bool) -> Image.Image:
    out = img.transpose(Image.FLIP_LEFT_RIGHT) if hflip else img
    if k == 1:
        return out.transpose(Image.ROTATE_90)
    if k == 2:
        return out.transpose(Image.ROTATE_180)
    if k == 3:
        return out.transpose(Image.ROTATE_270)
    return out


def apply_d4_to_boxes_xyxy(boxes: torch.Tensor, w: float, h: float, k: int, hflip: bool) -> torch.Tensor:
    """Transform XYXY boxes [N, 4] in pixel coordinates (w, h) under (hflip then CCW k*90 deg)."""
    if boxes.numel() == 0:
        return boxes
    x1, y1, x2, y2 = boxes.unbind(-1)
    if hflip:
        nx1 = w - x2
        nx2 = w - x1
        x1, x2 = nx1, nx2
    if k == 0:
        return torch.stack((x1, y1, x2, y2), dim=-1)
    if k == 1:
        # CCW 90: (x, y) -> (y, w - x) on output canvas (W'=h, H'=w)
        return torch.stack((y1, w - x2, y2, w - x1), dim=-1)
    if k == 2:
        # 180: (x, y) -> (w - x, h - y) on output canvas (W'=w, H'=h)
        return torch.stack((w - x2, h - y2, w - x1, h - y1), dim=-1)
    if k == 3:
        # CCW 270 (CW 90): (x, y) -> (h - y, x) on output canvas (W'=h, H'=w)
        return torch.stack((h - y2, x1, h - y1, x2), dim=-1)
    raise ValueError(f"Invalid k={k}")


def apply_d4_to_tensor(img: torch.Tensor, k: int, hflip: bool) -> torch.Tensor:
    out = torch.flip(img, dims=[-1]) if hflip else img
    if k % 4 != 0:
        out = torch.rot90(out, k=k % 4, dims=(-2, -1))
    return out


def inverse_d4_to_boxes_xyxy_norm(boxes: torch.Tensor, k: int, hflip: bool) -> torch.Tensor:
    """Inverse of (hflip then CCW k*90 deg) on normalized [0,1] XYXY boxes [N, 4]."""
    if boxes.numel() == 0:
        return boxes
    x1, y1, x2, y2 = boxes.unbind(-1)
    # Undo CCW k*90 deg first
    if k == 1:
        # inverse of (y, 1-x) is (1-y', x')
        x1, y1, x2, y2 = 1.0 - y2, x1, 1.0 - y1, x2
    elif k == 2:
        x1, y1, x2, y2 = 1.0 - x2, 1.0 - y2, 1.0 - x1, 1.0 - y1
    elif k == 3:
        # inverse of (1-y, x) is (y', 1-x')
        x1, y1, x2, y2 = y1, 1.0 - x2, y2, 1.0 - x1
    # Undo hflip
    if hflip:
        x1, x2 = 1.0 - x2, 1.0 - x1
    return torch.stack((x1, y1, x2, y2), dim=-1)


def inverse_d4_edge_probs(probs: torch.Tensor, k: int, hflip: bool) -> torch.Tensor:
    """Inverse D4 permutation on D-FINE edge order [L=0, T=1, R=2, B=3] for probs [N, 4, B]."""
    # Forward edge mapping:
    # hflip: new[L,T,R,B] = old[R,T,L,B]
    # CCW 90: new[L,T,R,B] = old[T,R,B,L] (top becomes left, right becomes top, bottom becomes right, left becomes bottom)
    # To pull back from transformed frame to original frame, apply inverse permutation!
    idx = [0, 1, 2, 3]
    if k == 1:
        # undo CCW 90: old[L]=new[B], old[T]=new[L], old[R]=new[T], old[B]=new[R]
        idx = [3, 0, 1, 2]
    elif k == 2:
        idx = [2, 3, 0, 1]
    elif k == 3:
        # undo CCW 270: old[L]=new[T], old[T]=new[R], old[R]=new[B], old[B]=new[L]
        idx = [1, 2, 3, 0]
    p = probs[:, idx, :]
    if hflip:
        p = p[:, [2, 1, 0, 3], :]
    return p


@register()
class RandomD4(Transform):
    """Uniformly sample one element of the D4 dihedral group (or subset via allow_rot90)."""

    def __init__(self, p: float = 1.0, allow_rot90: bool = True):
        super().__init__()
        self.p = float(p)
        self.allow_rot90 = bool(allow_rot90)

    def forward(self, *inputs):
        if len(inputs) == 1 and isinstance(inputs[0], (tuple, list)):
            items = list(inputs[0])
            wrapped = True
        else:
            items = list(inputs)
            wrapped = False

        if random.random() >= self.p:
            return tuple(items) if wrapped else (items[0] if len(items) == 1 else tuple(items))

        hflip = random.random() < 0.5
        if self.allow_rot90:
            k = random.randint(0, 3)
        else:
            k = random.choice([0, 2])

        if k == 0 and not hflip:
            return tuple(items) if wrapped else (items[0] if len(items) == 1 else tuple(items))

        # Find image size (W, H)
        w = h = None
        for obj in items:
            if isinstance(obj, Image.Image):
                w, h = float(obj.size[0]), float(obj.size[1])
                break
            if isinstance(obj, torch.Tensor) and obj.ndim >= 3 and not isinstance(obj, BoundingBoxes):
                h, w = float(obj.shape[-2]), float(obj.shape[-1])
                break

        def _transform_obj(obj):
            if isinstance(obj, Image.Image):
                return apply_d4_to_pil(obj, k, hflip)
            if isinstance(obj, BoundingBoxes):
                bh, bw = obj.canvas_size
                new_canvas = (bw, bh) if (k % 2 == 1) else (bh, bw)
                orig_fmt = obj.format
                if orig_fmt != BoundingBoxFormat.XYXY:
                    xyxy = F.convert_bounding_box_format(obj, new_format=BoundingBoxFormat.XYXY)
                else:
                    xyxy = obj
                tx = apply_d4_to_boxes_xyxy(xyxy.as_subclass(torch.Tensor), float(bw), float(bh), k, hflip)
                res = BoundingBoxes(tx, format=BoundingBoxFormat.XYXY, canvas_size=new_canvas)
                if orig_fmt != BoundingBoxFormat.XYXY:
                    res = F.convert_bounding_box_format(res, new_format=orig_fmt)
                return res
            if isinstance(obj, torch.Tensor) and obj.ndim >= 3:
                return apply_d4_to_tensor(obj, k, hflip)
            if isinstance(obj, dict):
                return {kk: _transform_obj(vv) for kk, vv in obj.items()}
            return obj

        out = [_transform_obj(x) for x in items]
        if wrapped:
            return tuple(out)
        return out[0] if len(out) == 1 else tuple(out)
