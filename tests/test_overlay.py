import numpy as np
import pytest

from anime_mirror.overlay import compare_grid, draw_stats


def _img(v, h=512, w=512):
    return np.full((h, w, 3), v, dtype=np.uint8)


def test_grid_four_tiles_is_2x2():
    tiles = [(f"t{i}", _img(i * 60)) for i in range(4)]
    g = compare_grid(tiles, tile_width=256)
    assert g.shape == (512, 512, 3)
    assert g[10, 10, 0] == 0 and g[10, 300, 0] == 60     # row 0: tiles 0, 1
    assert g[300, 10, 0] == 120 and g[300, 300, 0] == 180  # row 1: tiles 2, 3


def test_grid_partial_last_row_is_black():
    g = compare_grid([(str(i), _img(200)) for i in range(3)], tile_width=100)
    assert g.shape == (200, 200, 3)
    assert g[150, 150].max() == 0


def test_grid_keeps_aspect_of_first_tile():
    g = compare_grid([("a", _img(50, h=360, w=640)), ("b", _img(50, h=512, w=512))], tile_width=320, cols=2)
    assert g.shape == (180, 640, 3)


def test_grid_rejects_empty():
    with pytest.raises(ValueError):
        compare_grid([])


def test_draw_stats_darkens_box_and_keeps_shape():
    img = _img(200)
    out = draw_stats(img, ["FPS 10.0"])
    assert out.shape == (512, 512, 3)
    assert out[2, 2, 0] < 200 and out[500, 500, 0] == 200
