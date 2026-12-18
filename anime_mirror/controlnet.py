"""Lineart ControlNet: OpenCV line extraction + a UNet wrapper that feeds ControlNet residuals into StreamDiffusion.

No annotator network is used: lines come from a Difference-of-Gaussians filter, which is fast and needs no
extra model (the lllyasviel/Annotators weights state no license).
"""

from __future__ import annotations

import cv2
import numpy as np


def lineart_from_bgr(bgr: np.ndarray, sigma: float = 1.0, gain: float = 10.0, floor: float = 0.08) -> np.ndarray:
    """White lines on black (the format the lineart ControlNet was trained on), uint8 HxWx3."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    fine = cv2.GaussianBlur(gray, (0, 0), sigma)
    coarse = cv2.GaussianBlur(gray, (0, 0), sigma * 1.6)
    lines = np.clip((coarse - fine) * gain, 0.0, 1.0)  # dark edges are darker than their blurred surroundings
    lines[lines < floor] = 0.0                          # drop sensor noise
    out = (lines * 255.0).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


class ControlledUNet:
    """Stands in for `stream.unet`: runs the ControlNet, then the UNet with its residuals.

    StreamDiffusion calls `unet(sample, timestep, encoder_hidden_states=..., return_dict=False)`;
    every other attribute (config, dtype, ...) is forwarded to the real UNet.
    Set `.cond` (tensor [1 or B, 3, H, W] in [0, 1]) before each frame.
    """

    def __init__(self, unet, controlnet, conditioning_scale: float):
        self.__dict__["unet"] = unet
        self.controlnet = controlnet
        self.conditioning_scale = conditioning_scale
        self.cond = None

    def __getattr__(self, name):
        return getattr(self.__dict__["unet"], name)

    def __call__(self, sample, timestep, *args, encoder_hidden_states=None, return_dict=False, **kwargs):
        if encoder_hidden_states is None and args:
            encoder_hidden_states = args[0]
        if self.cond is None:
            raise RuntimeError("ControlledUNet.cond must be set before inference")
        cond = self.cond
        if cond.shape[0] != sample.shape[0]:
            cond = cond.repeat(sample.shape[0], 1, 1, 1)  # same control image for every batched step
        down, mid = self.controlnet(
            sample,
            timestep,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=cond,
            conditioning_scale=self.conditioning_scale,
            return_dict=False,
        )
        return self.unet(
            sample,
            timestep,
            encoder_hidden_states=encoder_hidden_states,
            down_block_additional_residuals=down,
            mid_block_additional_residual=mid,
            return_dict=return_dict,
            **kwargs,
        )


def load_controlnet(model_id: str, cache_dir: str, use_xformers: bool):
    import torch
    from diffusers import ControlNetModel

    kw = dict(torch_dtype=torch.float16, cache_dir=cache_dir)
    try:
        cn = ControlNetModel.from_pretrained(model_id, variant="fp16", **kw)
    except (OSError, ValueError):
        cn = ControlNetModel.from_pretrained(model_id, **kw)
    cn = cn.to("cuda")
    if use_xformers:
        cn.enable_xformers_memory_efficient_attention()
    return cn
