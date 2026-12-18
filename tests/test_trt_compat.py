from types import SimpleNamespace

import numpy as np
import pytest

from anime_mirror.trt_compat import make_allocate_buffers

torch = pytest.importorskip("torch")

INPUT, OUTPUT = "in", "out"
FAKE_TRT = SimpleNamespace(TensorIOMode=SimpleNamespace(INPUT=INPUT), nptype=lambda d: d)


class FakeEngine:
    def __init__(self):
        self.io = [("sample", INPUT, (1, 4, 8, 8)), ("latent", OUTPUT, (1, 4, 8, 8))]
        self.num_io_tensors = len(self.io)

    def get_tensor_name(self, i):
        return self.io[i][0]

    def get_tensor_shape(self, name):
        return dict((n, s) for n, _, s in self.io)[name]

    def get_tensor_dtype(self, name):
        return np.float16

    def get_tensor_mode(self, name):
        return dict((n, m) for n, m, _ in self.io)[name]


class FakeContext:
    def __init__(self):
        self.shapes = {}

    def set_input_shape(self, name, shape):
        self.shapes[name] = shape


def _engine():
    return SimpleNamespace(engine=FakeEngine(), context=FakeContext(), tensors={})


def test_allocates_named_tensors_and_sets_input_shapes():
    alloc = make_allocate_buffers(FAKE_TRT, {np.float16: torch.float16}, torch)
    e = _engine()
    alloc(e, shape_dict={"sample": (2, 4, 8, 8), "latent": (2, 4, 8, 8)}, device="cpu")
    assert e.context.shapes == {"sample": (2, 4, 8, 8)}  # outputs are not set as inputs
    assert tuple(e.tensors["latent"].shape) == (2, 4, 8, 8)
    assert e.tensors["sample"].dtype == torch.float16


def test_reuses_buffers_when_shape_unchanged():
    alloc = make_allocate_buffers(FAKE_TRT, {np.float16: torch.float16}, torch)
    e = _engine()
    alloc(e, device="cpu")
    first = e.tensors["latent"]
    alloc(e, device="cpu")
    assert e.tensors["latent"] is first
    alloc(e, shape_dict={"latent": (3, 4, 8, 8)}, device="cpu")
    assert e.tensors["latent"] is not first
