import numpy as np
import pytest

from anime_mirror.capture import center_crop_resize
from anime_mirror.framing import BoxSmoother, center_box, clamp_box, face_to_box

W, H = 1280, 720


def test_center_box_is_short_side_square():
    assert center_box(W, H) == (640.0, 360.0, 720.0)


def test_face_fills_requested_fraction_with_headroom():
    cx, cy, side = face_to_box((600, 250, 100, 120), W, H, face_fraction=0.4)
    assert side == pytest.approx(300)              # 120 / 0.4
    assert cx == pytest.approx(650)                # face center x
    assert cy == pytest.approx(310 + 0.12 * 300)   # face center y pushed down: room above the head


def test_box_never_leaves_frame_or_exceeds_it():
    cx, cy, side = face_to_box((0, 0, 60, 80), W, H, face_fraction=0.4)  # face in the top-left corner
    assert side == pytest.approx(200)
    assert cx - side / 2 >= 0 and cy - side / 2 >= 0
    big = face_to_box((300, 0, 600, 700), W, H, face_fraction=0.4)       # face bigger than the frame
    assert big[2] == 720
    assert clamp_box((1270, 700, 400), W, H) == (1080.0, 520.0, 400.0)


def test_smoother_ignores_jitter_and_follows_moves():
    s = BoxSmoother(alpha=0.5, dead_zone=0.02)
    assert s.update((640, 360, 300)) == (640, 360, 300)
    assert s.update((643, 361, 301)) == (640, 360, 300)  # inside dead zone: no movement
    moved = s.update((740, 360, 300))
    assert moved[0] == pytest.approx(690)                  # halfway toward the new position


def test_crop_with_box_takes_that_region():
    img = np.zeros((H, W, 3), np.uint8)
    img[300:420, 600:720] = 255  # white square
    out = center_crop_resize(img, 512, 512, mirror=False, box=(660, 360, 120))
    assert out.shape == (512, 512, 3)
    assert out[256, 256].min() == 255 and out[5, 5].min() == 255  # the white square fills the crop


def test_crop_without_box_unchanged():
    img = np.zeros((H, W, 3), np.uint8)
    assert center_crop_resize(img, 512, 512, mirror=True).shape == (512, 512, 3)
