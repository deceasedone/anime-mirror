"""Engine command flow with a fake camera and fake pipeline (no GPU needed)."""

import threading
import time

import numpy as np
import pytest

pytest.importorskip("torch")

import anime_mirror.pipeline as pipeline_mod  # noqa: E402
from anime_mirror.capture import Frame  # noqa: E402
from anime_mirror.config import load_config  # noqa: E402
from anime_mirror.engine import MirrorEngine, coalesce, validate_command  # noqa: E402
from anime_mirror.pipeline import FrameResult  # noqa: E402


def test_coalesce_keeps_last_slider_values_in_order():
    cmds = [("set_strength", {"value": 0.1}), ("set_filter", {"on": True}),
            ("set_strength", {"value": 0.2}), ("set_blend", {"value": 0.1}), ("set_blend", {"value": 0.3})]
    assert coalesce(cmds) == [("set_filter", {"on": True}), ("set_strength", {"value": 0.2}),
                              ("set_blend", {"value": 0.3})]


def test_validate_command():
    validate_command("compare", {})
    validate_command("set_strength", {"value": 0.4})
    for cmd, kw in (("nope", {}), ("set_strength", {}), ("compare", {"x": 1})):
        with pytest.raises(ValueError):
            validate_command(cmd, kw)


class FakeCamera:
    def __init__(self):
        self.running = False
        self._id = 0
        self._lock = threading.Lock()

    def start(self):
        self.running = True
        return self

    def stop(self):
        self.running = False

    def latest(self):
        with self._lock:
            self._id += 1
            return Frame(self._id, np.zeros((72, 128, 3), np.uint8), time.perf_counter())

    def wait_newer(self, after_id, timeout=2.0):
        time.sleep(0.005)
        return self.latest() if self.running else None


class FakePipeline:
    def __init__(self, cfg, preset_name=None, controlnet=False, log=print, **_):
        self.cfg = cfg
        self.preset_name = preset_name
        self.preset = cfg.presets[preset_name]
        self.strength = self.preset.strength
        self.steps = self.preset.steps
        self.acceleration = "tensorrt"
        self.controlnet_enabled = controlnet
        self.similarity_filter = False
        self.width = self.height = 64
        self.blender = type("B", (), {"alpha": 0.0})()

    def set_temporal_blend(self, a):
        self.blender.alpha = a
        return a

    def set_similarity_filter(self, on):
        self.similarity_filter = on

    def set_strength(self, s):
        self.strength = s
        return s

    def can_switch_in_place(self, preset):
        return preset.model_id == self.preset.model_id and preset.steps == self.steps

    def switch_preset_in_place(self, name):
        self.preset_name, self.preset = name, self.cfg.presets[name]
        self.strength = self.preset.strength

    def set_controlnet(self, on):
        return False

    def warmup(self, frame, n):
        pass

    def render_still(self, bgr, box=None, background=None):
        return np.full((64, 64, 3), 100, np.uint8)

    def process(self, frame, box=None, background=None):
        self.last_box, self.last_bg = box, background
        img = np.full((64, 64, 3), 50, np.uint8)
        return FrameResult(img, img, frame.timestamp, 1.0)


class FakeVcam:
    instances = []

    def __init__(self, cfg, mirrored_input):
        self.device = "Fake Cam"
        self.frames = 0
        FakeVcam.instances.append(self)

    def send(self, img):
        self.frames += 1

    def close(self):
        pass


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(pipeline_mod, "MirrorPipeline", FakePipeline)
    cfg = load_config()
    cfg.virtualcam.enabled = True
    cfg.framing.enabled = False  # MediaPipe isn't needed for these tests
    cfg.background.enabled = False
    FakeVcam.instances.clear()
    eng = MirrorEngine(cfg, log=lambda m: None, camera=FakeCamera(), virtualcam_factory=FakeVcam).start()
    # The engine asks the main thread to open the webcam; this test's thread plays the main thread.
    assert _wait(lambda: (eng.service_main_thread(), eng.cam.running)[1])
    yield eng
    eng.stop()
    eng.join(5)


def _wait(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_engine_runs_publishes_and_feeds_virtualcam(engine):
    assert _wait(lambda: engine.latest() is not None and engine.latest().seq > 5)
    st = engine.state()
    assert st["preset"] == engine.cfg.active_preset and not st["busy"] and st["running"]
    assert st["virtualcam"]["running"] and st["virtualcam"]["device"] == "Fake Cam"
    assert _wait(lambda: FakeVcam.instances[0].frames > 3)


def test_engine_commands(engine):
    assert _wait(lambda: engine.latest() is not None)
    engine.submit("set_strength", value=0.3)
    engine.submit("set_filter", on=True)
    engine.submit("select_preset", name="anime_soft")  # same model -> in place
    assert _wait(lambda: engine.state()["preset"] == "anime_soft")
    engine.submit("set_strength", value=0.5)
    assert _wait(lambda: engine.state()["strength"] == 0.5 and engine.state()["filter"])
    engine.submit("set_virtualcam", on=False)
    assert _wait(lambda: not engine.state()["virtualcam"]["running"])


def test_engine_compare_and_reload(engine):
    assert _wait(lambda: engine.latest() is not None)
    engine.submit("set_strength", value=0.4)
    engine.submit("compare")
    assert _wait(lambda: engine.state()["compare_seq"] == 1, timeout=10)
    assert engine.compare_image is not None and engine.compare_image.ndim == 3
    st = engine.state()
    assert st["preset"] == engine.cfg.active_preset and st["strength"] == 0.4  # restored


def test_screenshot_views_and_record_start_stop(engine, tmp_path):
    import cv2

    engine.cfg.recording.dir = str(tmp_path)
    assert _wait(lambda: engine.latest() is not None)
    sizes = {}
    for view in ("anime", "side_by_side", "call"):
        engine.submit("set_capture_view", view=view)
        seq = engine.state()["recording"]["captures_seq"]
        engine.submit("screenshot")
        assert _wait(lambda: engine.state()["recording"]["captures_seq"] == seq + 1)
        sizes[view] = cv2.imread(engine.state()["recording"]["last_saved"]).shape[:2]
    assert sizes["anime"] == (64, 64) and sizes["side_by_side"] == (64, 128)
    assert sizes["call"] == (engine.cfg.virtualcam.height, engine.cfg.virtualcam.width)

    engine.submit("set_capture_view", view="anime")
    engine.submit("record")
    assert _wait(lambda: engine.state()["recording"]["active"])
    time.sleep(0.5)
    engine.submit("set_capture_view", view="call")  # refused while recording
    assert _wait(lambda: "stop the recording" in engine.state()["message"])
    engine.submit("record")  # second press stops
    assert _wait(lambda: not engine.state()["recording"]["active"], timeout=6)
    assert _wait(lambda: (engine.state()["recording"]["last_saved"] or "").endswith((".mp4", ".webm")))


def test_discard_moves_capture_to_recycle_bin(engine, tmp_path, monkeypatch):
    import anime_mirror.recorder as recorder_mod

    recycled = []
    monkeypatch.setattr(recorder_mod, "discard", lambda p: (recycled.append(p.name), p.unlink()))
    engine.cfg.recording.dir = str(tmp_path)
    assert _wait(lambda: engine.latest() is not None)
    engine.submit("screenshot")
    assert _wait(lambda: engine.state()["recording"]["captures_seq"] == 1)
    name = engine.state()["recording"]["last_saved"].split("\\")[-1].split("/")[-1]
    gallery_before = engine.state()["recording"]["gallery_seq"]

    engine.submit("discard_capture", name=name)
    assert _wait(lambda: engine.state()["recording"]["gallery_seq"] == gallery_before + 1)
    st = engine.state()["recording"]
    assert recycled == [name] and not (tmp_path / name).exists()
    assert st["last_saved"] is None and st["captures_seq"] == 1  # no "saved" popup for a discard

    engine.submit("discard_capture", name="../../etc/passwd.png")  # never outside recordings/
    assert _wait(lambda: "no capture named" in engine.state()["message"])
    assert recycled == [name]


def test_background_without_generated_scenes_fails_softly(engine, tmp_path):
    engine.cfg.background.dir = str(tmp_path)
    assert _wait(lambda: engine.latest() is not None)
    engine.submit("cycle_background")
    assert _wait(lambda: "no backgrounds generated" in engine.state()["message"])
    assert engine.state()["running"] and engine.state()["background"]["scene"] is None


def test_camera_is_opened_by_the_servicing_thread(monkeypatch):
    monkeypatch.setattr(pipeline_mod, "MirrorPipeline", FakePipeline)
    opened_on = []

    class RecordingCamera(FakeCamera):
        def start(self):
            opened_on.append(threading.current_thread().name)
            return super().start()

    cfg = load_config()
    cfg.virtualcam.enabled = cfg.framing.enabled = cfg.background.enabled = False
    eng = MirrorEngine(cfg, log=lambda m: None, camera=RecordingCamera(), virtualcam_factory=FakeVcam)
    eng.vcam_wanted = False
    eng.start()
    try:
        time.sleep(0.3)
        assert opened_on == []  # the engine never opens it itself
        assert _wait(lambda: (eng.service_main_thread(), bool(opened_on))[1])
        assert opened_on == [threading.current_thread().name]
        assert _wait(lambda: eng.latest() is not None)
    finally:
        eng.stop()
        eng.join(5)


def test_engine_stop_command(engine):
    assert _wait(lambda: engine.latest() is not None)
    engine.submit("stop")
    assert _wait(lambda: not engine.alive)
