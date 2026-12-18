import numpy as np

from anime_mirror.capture import center_crop_resize


def _gradient(h, w):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 2] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]  # red increases left -> right
    return img


def test_landscape_to_square_crops_center():
    img = _gradient(720, 1280)
    img[:, :280] = 0       # left band that must be cropped away
    img[:, 1000:] = 0      # right band that must be cropped away
    out = center_crop_resize(img, 512, 512, mirror=False)
    assert out.shape == (512, 512, 3)
    assert out[:, 0, 2].min() > 0 and out[:, -1, 2].min() > 0


def test_mirror_flips_horizontally():
    img = _gradient(512, 512)
    plain = center_crop_resize(img, 512, 512, mirror=False)
    mirrored = center_crop_resize(img, 512, 512, mirror=True)
    assert plain[0, 0, 2] < plain[0, -1, 2]
    assert mirrored[0, 0, 2] > mirrored[0, -1, 2]


def test_portrait_input():
    out = center_crop_resize(_gradient(1280, 720), 448, 448, mirror=False)
    assert out.shape == (448, 448, 3)
