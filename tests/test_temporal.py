import numpy as np
import pytest

from anime_mirror.temporal import TemporalBlender


def test_off_passes_through():
    b = TemporalBlender(0.0)
    x = np.ones((2, 2), dtype=np.float32)
    assert b(x) is x


def test_blends_with_previous_output():
    b = TemporalBlender(0.25)
    b(np.zeros((2, 2), dtype=np.float32))
    out = b(np.ones((2, 2), dtype=np.float32))
    assert out == pytest.approx(np.full((2, 2), 0.75))
    out2 = b(np.ones((2, 2), dtype=np.float32))  # converges toward the new value
    assert out2 == pytest.approx(np.full((2, 2), 0.75 * 0.25 + 0.75))


def test_does_not_modify_input():
    b = TemporalBlender(0.5)
    b(np.zeros(3, dtype=np.float32))
    x = np.ones(3, dtype=np.float32)
    b(x)
    assert (x == 1).all()


def test_reset_and_shape_change():
    b = TemporalBlender(0.5)
    b(np.zeros(3, dtype=np.float32))
    b.reset()
    assert b(np.ones(3, dtype=np.float32)) == pytest.approx(np.ones(3))
    assert b(np.ones(4, dtype=np.float32)).shape == (4,)  # resolution change restarts blending


def test_alpha_is_clamped():
    b = TemporalBlender(2.0)
    assert b.alpha == 0.95
    b.set_alpha(-1)
    assert b.alpha == 0.0
