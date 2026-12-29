# -*- coding: utf-8 -*-
"""Exact group roundtrip tests for all 8 elements of D4."""
import os, sys, unittest, torch
from PIL import Image
from torchvision.tv_tensors import BoundingBoxes, BoundingBoxFormat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.data.transforms.random_d4 import (
    apply_d4_to_pil,
    apply_d4_to_tensor,
    apply_d4_to_boxes_xyxy,
    inverse_d4_to_boxes_xyxy_norm,
    inverse_d4_edge_probs,
)


class TestRandomD4(unittest.TestCase):
    def test_all_8_box_roundtrip(self):
        # Asymmetric box on square 100x100 canvas
        b = torch.tensor([[10.0, 20.0, 35.0, 60.0], [55.0, 5.0, 90.0, 25.0]])
        b_norm = b / 100.0
        for k in range(4):
            for hf in (False, True):
                tb = apply_d4_to_boxes_xyxy(b, 100.0, 100.0, k, hf)
                # Ensure valid xyxy
                self.assertTrue((tb[:, 2] > tb[:, 0]).all(), f"Invalid width k={k} hf={hf}")
                self.assertTrue((tb[:, 3] > tb[:, 1]).all(), f"Invalid height k={k} hf={hf}")
                rb = inverse_d4_to_boxes_xyxy_norm(tb / 100.0, k, hf)
                torch.testing.assert_close(rb, b_norm, atol=1e-5, rtol=1e-5)

    def test_all_8_pixel_box_alignment(self):
        # Put a bright white rectangle matching box [10, 20, 35, 60] on a 100x100 image
        img = torch.zeros(1, 100, 100)
        img[:, 20:60, 10:35] = 1.0
        b = torch.tensor([[10.0, 20.0, 35.0, 60.0]])
        for k in range(4):
            for hf in (False, True):
                ti = apply_d4_to_tensor(img, k, hf)
                tb = apply_d4_to_boxes_xyxy(b, 100.0, 100.0, k, hf)[0].round().long()
                x1, y1, x2, y2 = tb.tolist()
                inside = ti[:, y1:y2, x1:x2].sum().item()
                total = ti.sum().item()
                self.assertEqual(inside, total, f"Pixel/box mismatch at k={k} hf={hf}: {tb}")

    def test_all_8_edge_perm_roundtrip(self):
        # Distinct values for L, T, R, B
        p = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]])
        # Forward perm helper matching apply_d4_to_boxes_xyxy
        for k in range(4):
            for hf in (False, True):
                pf = p
                if hf:
                    pf = pf[:, [2, 1, 0, 3], :]
                if k == 1:
                    # CCW 90: new[L]=old[T], new[T]=old[R], new[R]=old[B], new[B]=old[L]
                    pf = pf[:, [1, 2, 3, 0], :]
                elif k == 2:
                    pf = pf[:, [2, 3, 0, 1], :]
                elif k == 3:
                    # CCW 270: new[L]=old[B], new[T]=old[L], new[R]=old[T], new[B]=old[R]
                    pf = pf[:, [3, 0, 1, 2], :]
                pr = inverse_d4_edge_probs(pf, k, hf)
                torch.testing.assert_close(pr, p)


if __name__ == '__main__':
    unittest.main()
