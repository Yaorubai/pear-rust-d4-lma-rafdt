"""Pillar 1: Physics-consistent Linear-Domain Manifold Augmentation (train-only, zero inference overhead).

Implements IEC 61966-2-1 piecewise inverse sRGB linearization with shadow floor tau_L,
symmetric log-domain exposure & R/G/B-G channel gain shifts covering real cross-camera shifts
(FC6310S -> ZenmuseP1: R/G +39%, lum -27%), forward IEC sRGB encoding, and Phase-0 calibrated
bidirectional sharpness augmentation (USM unsharp masking + mild Gaussian blur + light readout noise).
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision.transforms.v2 import Transform

from ...core import register
from .._misc import Image as TVImage


def srgb_to_linear(x: np.ndarray, tau_l: float = 1e-3) -> np.ndarray:
    """IEC 61966-2-1 piecewise inverse sRGB transfer with shadow floor."""
    lin = np.where(x <= 0.04045, x / 12.92, np.power((np.maximum(x, 0.0) + 0.055) / 1.055, 2.4))
    return np.maximum(lin, tau_l).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 piecewise forward sRGB transfer clipped to [0, 1]."""
    xc = np.clip(x, 0.0, 1.0)
    srgb = np.where(xc <= 0.0031308, xc * 12.92, 1.055 * np.power(np.maximum(xc, 0.0), 1.0 / 2.4) - 0.055)
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


@register()
class LinearManifoldAug(Transform):
    """Training-only physics-consistent photometric & sharpness augmentation."""

    def __init__(
        self,
        enabled: bool = False,
        p_color: float = 0.85,
        p_sharp: float = 0.50,
        tau_l: float = 1e-3,
        lum_range: tuple[float, float] = (-0.35, 0.35),
        rg_range: tuple[float, float] = (-0.40, 0.40),
        bg_range: tuple[float, float] = (-0.25, 0.25),
        usm_sigma_range: tuple[float, float] = (0.8, 1.5),
        usm_alpha_range: tuple[float, float] = (0.3, 1.2),
        blur_sigma_range: tuple[float, float] = (0.3, 1.0),
        noise_std_range: tuple[float, float] = (0.003, 0.015),
        sharp_probs: tuple[float, float, float] = (0.55, 0.30, 0.15),  # (USM, blur, light noise)
    ) -> None:
        super().__init__()
        self.enabled = bool(enabled)
        self.p_color = float(p_color)
        self.p_sharp = float(p_sharp)
        self.tau_l = float(tau_l)
        self.lum_range = tuple(float(v) for v in lum_range)
        self.rg_range = tuple(float(v) for v in rg_range)
        self.bg_range = tuple(float(v) for v in bg_range)
        self.usm_sigma_range = tuple(float(v) for v in usm_sigma_range)
        self.usm_alpha_range = tuple(float(v) for v in usm_alpha_range)
        self.blur_sigma_range = tuple(float(v) for v in blur_sigma_range)
        self.noise_std_range = tuple(float(v) for v in noise_std_range)
        sp = np.array(sharp_probs, dtype=np.float64)
        self.sharp_probs = (sp / sp.sum()).tolist()

    def forward(self, *inputs):
        sample = inputs[0] if len(inputs) == 1 else inputs
        if not self.enabled or (self.p_color <= 0.0 and self.p_sharp <= 0.0):
            return sample
        if isinstance(sample, (tuple, list)):
            return type(sample)([self._augment(sample[0]), *sample[1:]])
        return self._augment(sample)

    def _augment(self, image):
        is_pil = isinstance(image, Image.Image)
        is_tensor = isinstance(image, torch.Tensor)
        if is_pil:
            if image.mode != "RGB":
                return image
            arr = np.asarray(image, dtype=np.uint8)
            orig_dtype = np.uint8
        elif is_tensor:
            arr = image.detach().cpu().permute(1, 2, 0).numpy()
            orig_dtype = arr.dtype
        elif isinstance(image, np.ndarray):
            arr = image
            orig_dtype = arr.dtype
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        if orig_dtype == np.uint8:
            rgb = arr.astype(np.float32) / 255.0
        elif orig_dtype == np.float32:
            if not np.isfinite(arr).all():
                raise ValueError("LinearManifoldAug received non-finite float32 input")
            rgb = np.clip(arr, 0.0, 1.0)
        else:
            raise TypeError(f"Unsupported dtype: {orig_dtype}")

        # 1. Linear-domain symmetric log exposure & R/G/B-G channel gain shifts
        if self.p_color > 0.0 and float(torch.rand(())) < self.p_color:
            d_lum = float(torch.empty(()).uniform_(*self.lum_range))
            d_rg = float(torch.empty(()).uniform_(*self.rg_range))
            d_bg = float(torch.empty(()).uniform_(*self.bg_range))
            lin = srgb_to_linear(rgb, tau_l=self.tau_l)
            gains = np.array(
                [np.exp(d_lum + d_rg), np.exp(d_lum), np.exp(d_lum + d_bg)],
                dtype=np.float32,
            )
            rgb = linear_to_srgb(lin * gains[None, None, :])

        # 2. Bidirectional sharpness & light sensor noise (Phase-0 calibrated: USM > blur > noise)
        if self.p_sharp > 0.0 and float(torch.rand(())) < self.p_sharp:
            u = float(torch.rand(()))
            if u < self.sharp_probs[0]:
                # USM unsharp masking (simulates ZenmuseP1 higher edge/texture sharpness)
                sigma = float(torch.empty(()).uniform_(*self.usm_sigma_range))
                alpha = float(torch.empty(()).uniform_(*self.usm_alpha_range))
                pil_tmp = Image.fromarray(np.rint(rgb * 255.0).astype(np.uint8), mode="RGB")
                blurred = np.asarray(pil_tmp.filter(ImageFilter.GaussianBlur(radius=sigma)), dtype=np.float32) / 255.0
                rgb = np.clip(rgb + alpha * (rgb - blurred), 0.0, 1.0).astype(np.float32)
            elif u < self.sharp_probs[0] + self.sharp_probs[1]:
                # Mild Gaussian PSF blur
                sigma = float(torch.empty(()).uniform_(*self.blur_sigma_range))
                pil_tmp = Image.fromarray(np.rint(rgb * 255.0).astype(np.uint8), mode="RGB")
                rgb = np.asarray(pil_tmp.filter(ImageFilter.GaussianBlur(radius=sigma)), dtype=np.float32) / 255.0
            else:
                # Light Gaussian readout noise
                std = float(torch.empty(()).uniform_(*self.noise_std_range))
                noise = np.random.normal(0.0, std, size=rgb.shape).astype(np.float32)
                rgb = np.clip(rgb + noise, 0.0, 1.0).astype(np.float32)

        out = np.rint(rgb * 255.0).astype(np.uint8) if orig_dtype == np.uint8 else rgb.astype(np.float32)
        if is_pil:
            return Image.fromarray(out, mode="RGB")
        if is_tensor:
            res = torch.from_numpy(out).permute(2, 0, 1).contiguous().to(image.device)
            return TVImage(res) if isinstance(image, TVImage) else res
        return out
