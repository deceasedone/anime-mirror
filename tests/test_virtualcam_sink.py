"""VirtualCamSink threading with a fake pyvirtualcam (no OBS needed)."""

import sys
import threading
import time
import types

import numpy as np
import pytest

from anime_mirror.config import VirtualCamConfig
from anime_mirror.virtualcam import VirtualCamSink


class FakeCam:
    created_on = None
    sent = []

    def __init__(self, width, height, fps, fmt, backend):
        FakeCam.created_on = threading.current_thread().name
        FakeCam.sent = []
        self.device = "Fake Virtual Camera"
        self._fps = fps

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def send(self, frame):
        FakeCam.sent.append(frame)

    def sleep_until_next_frame(self):
        if not FakeCam.sent:  # like pyvirtualcam: crashes if called before the first send
            raise TypeError("unsupported operand type(s) for +: 'NoneType' and 'float'")
        time.sleep(1 / self._fps)


@pytest.fixture
def fake_pyvirtualcam(monkeypatch):
    mod = types.SimpleNamespace(Camera=FakeCam, PixelFormat=types.SimpleNamespace(BGR="BGR"))
    monkeypatch.setitem(sys.modules, "pyvirtualcam", mod)
    return mod


def test_camera_lives_on_its_own_thread_and_repeats_latest_frame(fake_pyvirtualcam):
    sink = VirtualCamSink(VirtualCamConfig(width=320, height=240, fps=50), mirrored_input=False)
    try:
        assert sink.device == "Fake Virtual Camera"
        assert FakeCam.created_on == "virtualcam"  # never the caller's (webcam) thread
        time.sleep(0.1)  # idle before the first frame must not crash the camera thread
        assert sink.error is None
        img = np.zeros((64, 64, 3), np.uint8)
        img[:, :32] = 255  # left half white
        sink.send(img)
        time.sleep(0.25)
    finally:
        sink.close()
    assert len(FakeCam.sent) >= 5  # steady output, repeating the one frame
    frame = FakeCam.sent[-1]
    assert frame.shape == (240, 320, 3)
    assert frame[120, 100].min() == 255 and frame[120, 220].max() == 0  # left half of the centered square is white


def test_unmirror_flips_horizontally(fake_pyvirtualcam):
    sink = VirtualCamSink(VirtualCamConfig(width=320, height=240, fps=50), mirrored_input=True)
    try:
        img = np.zeros((64, 64, 3), np.uint8)
        img[:, :32] = 255
        sink.send(img)
        time.sleep(0.15)
    finally:
        sink.close()
    frame = FakeCam.sent[-1]
    assert frame[120, 100].max() == 0 and frame[120, 220].min() == 255  # white moved to the right


def test_start_failure_raises_with_obs_help(monkeypatch):
    def boom(**kw):
        raise RuntimeError("'obs' backend: OBS Virtual Camera device not found!")

    monkeypatch.setitem(sys.modules, "pyvirtualcam",
                        types.SimpleNamespace(Camera=boom, PixelFormat=types.SimpleNamespace(BGR="BGR")))
    with pytest.raises(RuntimeError, match="obsproject.com"):
        VirtualCamSink(VirtualCamConfig(), mirrored_input=True)
