import threading
import time

import cv2
import numpy as np

from anime_mirror.recorder import (CLIP_FPS, ClipRecorder, compose_capture, list_captures, safe_capture_path,
                                   save_screenshot, video_thumbnail)


def test_screenshot_is_written(tmp_path):
    img = np.full((32, 32, 3), 123, np.uint8)
    path = save_screenshot(img, tmp_path / "rec")
    assert path.exists() and path.suffix == ".png"
    assert cv2.imread(str(path))[0, 0, 0] == 123


def _record(tmp_path, get_frame, max_seconds, stop_after=None):
    done = threading.Event()
    result = {}

    def on_done(path, err):
        result.update(path=path, err=err)
        done.set()

    rec = ClipRecorder(get_frame, tmp_path, max_seconds=max_seconds, on_done=on_done)
    if stop_after is not None:
        time.sleep(stop_after)
        rec.stop()
    assert done.wait(max_seconds + 5)
    return result


def test_recording_stops_at_max_and_plays_in_real_time(tmp_path):
    frame = np.full((64, 64, 3), 80, np.uint8)
    result = _record(tmp_path, lambda: frame, max_seconds=1)
    assert result["err"] is None and result["path"].exists()
    cap = cv2.VideoCapture(str(result["path"]))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert abs(n - CLIP_FPS) <= 2  # 1 s at the fixed clip rate


def test_recording_can_be_stopped_early(tmp_path):
    frame = np.full((64, 64, 3), 80, np.uint8)
    t0 = time.time()
    result = _record(tmp_path, lambda: frame, max_seconds=30, stop_after=0.5)
    assert time.time() - t0 < 5 and result["err"] is None and result["path"].exists()


def test_recording_without_frames_reports_error(tmp_path):
    result = _record(tmp_path, lambda: None, max_seconds=1)
    assert result["path"] is None and "no frames" in result["err"]


def test_compose_capture_views():
    anime = np.full((8, 8, 3), 200, np.uint8)
    webcam = np.zeros((8, 8, 3), np.uint8)
    assert compose_capture("anime", anime, webcam, None) is anime
    assert compose_capture("side_by_side", anime, webcam, None).shape == (8, 16, 3)
    call = compose_capture("call", anime, webcam, lambda a: np.zeros((9, 16, 3), np.uint8))
    assert call.shape == (9, 16, 3)


def test_list_and_safe_paths(tmp_path):
    save_screenshot(np.zeros((8, 8, 3), np.uint8), tmp_path)
    (tmp_path / "notes.txt").write_text("x")
    items = list_captures(tmp_path)
    assert len(items) == 1 and items[0]["kind"] == "image"
    name = items[0]["name"]
    assert safe_capture_path(tmp_path, name) is not None
    for bad in ("../secret.png", "..\\secret.png", "notes.txt", "", "C:/Windows/x.png", "missing.png"):
        assert safe_capture_path(tmp_path, bad) is None, bad


def test_video_thumbnail(tmp_path):
    frame = np.full((64, 64, 3), 150, np.uint8)
    result = _record(tmp_path, lambda: frame, max_seconds=1)
    thumb = video_thumbnail(result["path"], width=32)
    assert thumb is not None and thumb.shape[1] == 32
