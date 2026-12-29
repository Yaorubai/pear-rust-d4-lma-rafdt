"""D4 on image axes (x right, y down). IDs: I,H,V,R180,R90,R270,D,A."""
import torch

_INV = (0, 1, 2, 3, 5, 4, 6, 7)
# First H, then k CCW quarter turns. D=R90 H, A=R270 H.
_ACTION = ((0, False), (0, True), (2, True), (2, False),
           (1, False), (3, False), (1, True), (3, True))
_EDGES = ((0,1,2,3), (2,1,0,3), (0,3,2,1), (2,3,0,1),
          (1,2,3,0), (3,0,1,2), (1,0,3,2), (3,2,1,0))


def inverse_id(g):
    """H,V,D,A,R180 square to I. R90 R270 = R360 = I."""
    if g not in range(8):
        raise ValueError(f"invalid D4 id {g}")
    return _INV[g]


def transform_image(x, g):
    """Pixel centers map by H: (1-x,y), R90: (y,1-x), swapping H,W."""
    inverse_id(g)
    k, flip = _ACTION[g]
    if flip:
        x = torch.flip(x, (-1,))
    return torch.rot90(x, k, (-2, -1)) if k else x


def inverse_image(x, g):
    """Inverse pixel permutation, including the original rectangular shape."""
    return transform_image(x, inverse_id(g))


def transform_boxes(boxes, g):
    """Normalized cxcywh. R90 sends (x,y,w,h) to (y,1-x,h,w)."""
    inverse_id(g)
    x, y, w, h = boxes.unbind(-1)
    k, flip = _ACTION[g]
    if flip:
        x = 1 - x
    for _ in range(k):
        x, y, w, h = y, 1 - x, h, w
    return torch.stack((x, y, w, h), -1)


def inverse_boxes(boxes, g):
    """R90 pullback is (1-y,x,h,w). Two axis swaps restore extents."""
    return transform_boxes(boxes, inverse_id(g))


def transform_edges(p, g):
    """[...,4,K]. R90 new LTRB reads old TRBL. Outward distances keep sign."""
    inverse_id(g)
    return p[..., list(_EDGES[g]), :]


def inverse_edges(p, g):
    """R90 pullback reads BLTR. Inverse permutation fixes every bin k."""
    return transform_edges(p, inverse_id(g))
