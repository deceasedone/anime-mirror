import numpy as np

from anime_mirror.virtualcam import pad_to_frame


def test_square_is_centered_in_16_9_without_cropping():
    img = np.full((512, 512, 3), 255, np.uint8)
    out = pad_to_frame(img, 1280, 720)
    assert out.shape == (720, 1280, 3)
    # the 720x720 foreground sits in the middle, fully white
    assert out[:, 280:1000].min() == 255
    # side bars are a darkened blur, never brighter than 45% of the source
    assert out[:, :270].max() <= 0.45 * 255 + 1
    assert out[:, 1010:].max() <= 0.45 * 255 + 1


def test_wide_input_letterboxes_top_and_bottom():
    img = np.full((100, 400, 3), 255, np.uint8)
    out = pad_to_frame(img, 640, 480)
    assert out.shape == (480, 640, 3)
    assert out[240, 320].min() == 255          # centre is foreground
    assert out[5, 320].max() <= 0.45 * 255 + 1  # top bar is background
