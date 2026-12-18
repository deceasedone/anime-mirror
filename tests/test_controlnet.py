import numpy as np
import pytest

from anime_mirror.controlnet import ControlledUNet, lineart_from_bgr


def test_flat_image_has_no_lines():
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    out = lineart_from_bgr(img)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
    assert out.max() == 0


def test_dark_shape_produces_white_lines_near_its_edge():
    img = np.full((128, 128, 3), 230, dtype=np.uint8)
    img[40:88, 40:88] = 20  # dark square on a light background
    out = lineart_from_bgr(img, sigma=1.0, gain=10.0)[:, :, 0]
    assert out[40:88, 38:42].max() > 100        # around the left edge
    assert out[:20, :20].max() == 0             # far from any edge
    assert out[60:68, 60:68].max() == 0         # flat interior


class _FakeControlNet:
    def __init__(self):
        self.kwargs = None

    def __call__(self, sample, timestep, **kw):
        self.kwargs = kw
        return ("down", "mid")


class _FakeUNet:
    config = "unet-config"

    def __init__(self):
        self.kwargs = None

    def __call__(self, sample, timestep, **kw):
        self.kwargs = kw
        return ("pred",)


def test_controlled_unet_feeds_residuals_and_forwards_attributes():
    unet, cn = _FakeUNet(), _FakeControlNet()
    w = ControlledUNet(unet, cn, conditioning_scale=0.6)
    sample = np.zeros((2, 4, 8, 8))
    w.cond = np.zeros((2, 3, 64, 64))
    out = w(sample, "t", encoder_hidden_states="emb", return_dict=False)
    assert out == ("pred",)
    assert cn.kwargs["controlnet_cond"] is w.cond and cn.kwargs["conditioning_scale"] == 0.6
    assert cn.kwargs["encoder_hidden_states"] == "emb"
    assert unet.kwargs["down_block_additional_residuals"] == "down"
    assert unet.kwargs["mid_block_additional_residual"] == "mid"
    assert w.config == "unet-config"


def test_controlled_unet_requires_cond():
    w = ControlledUNet(_FakeUNet(), _FakeControlNet(), 1.0)
    with pytest.raises(RuntimeError):
        w(np.zeros((1, 4, 8, 8)), "t", encoder_hidden_states="emb")
