import cv2
import numpy as np
import pytest

from anime_mirror.background import MaskSmoother, composite, cover_resize, feather_mask, scene_paths


def test_composite_uses_mask():
    fg = np.full((4, 4, 3), 200, np.uint8)
    bg = np.full((4, 4, 3), 0, np.uint8)
    mask = np.zeros((4, 4), np.float32)
    mask[:, :2] = 1.0
    out = composite(fg, bg, mask)
    assert out[:, :2].min() == 200 and out[:, 2:].max() == 0


def test_cover_resize_fills_without_distortion():
    img = np.zeros((100, 300, 3), np.uint8)
    img[:, 100:200] = 255  # white middle third
    out = cover_resize(img, 64, 64)
    assert out.shape == (64, 64, 3)
    assert out.min() == 255  # the centered square is the white middle


def test_feather_softens_edges():
    m = np.zeros((21, 21), np.float32)
    m[:, 10:] = 1.0
    f = feather_mask(m, 3)
    assert 0.0 < f[10, 10] < 1.0 and f[10, 0] == pytest.approx(0, abs=1e-6)
    assert feather_mask(m, 0) is m


def test_mask_smoother_blends_with_previous():
    s = MaskSmoother(0.5)
    s(np.zeros((2, 2), np.float32))
    assert s(np.ones((2, 2), np.float32)) == pytest.approx(np.full((2, 2), 0.5))


def test_scene_paths(tmp_path):
    assert scene_paths(tmp_path) == {}
    (tmp_path / "generated").mkdir()
    cv2.imwrite(str(tmp_path / "generated" / "sky.png"), np.zeros((8, 8, 3), np.uint8))
    assert list(scene_paths(tmp_path)) == ["sky"]
