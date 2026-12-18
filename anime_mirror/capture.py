"""Threaded webcam capture that always holds only the newest frame (no queue, no growing lag)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from anime_mirror.config import CameraConfig

_BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}


@dataclass(frozen=True)
class Frame:
    id: int
    image: np.ndarray  # BGR, as delivered by the camera
    timestamp: float   # time.perf_counter() when the frame reached the app


def center_crop_resize(bgr: np.ndarray, width: int, height: int, mirror: bool, box=None) -> np.ndarray:
    """Crop, resize to width x height, optionally mirror.

    Without `box`: the largest centered region with the target aspect ratio.
    With `box` = (center x, center y, side) from face framing: that square (target must be square).
    """
    h, w = bgr.shape[:2]
    if box is not None:
        cx, cy, side = box
        side = int(round(min(side, w, h)))
        x0 = int(round(min(max(cx - side / 2, 0), w - side)))
        y0 = int(round(min(max(cy - side / 2, 0), h - side)))
        cw = ch = side
    else:
        target = width / height
        if w / h > target:
            cw, ch = int(round(h * target)), h
        else:
            cw, ch = w, int(round(w / target))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
    crop = bgr[y0:y0 + ch, x0:x0 + cw]
    interp = cv2.INTER_AREA if cw > width else cv2.INTER_LINEAR
    out = cv2.resize(crop, (width, height), interpolation=interp)
    if mirror:
        out = cv2.flip(out, 1)
    return out


class Camera:
    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._cond = threading.Condition()
        self._latest: Optional[Frame] = None
        self._running = False
        self.error: Optional[str] = None

    def open(self) -> "Camera":
        cap = cv2.VideoCapture(self.cfg.index, _BACKENDS[self.cfg.backend])
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open camera index {self.cfg.index} with backend '{self.cfg.backend}'. "
                "Close other apps using the webcam, or try another index/backend in config.yaml."
            )
        # MJPG lets most USB/laptop webcams deliver 720p at 30 fps over DirectShow.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.capture_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.capture_height)
        cap.set(cv2.CAP_PROP_FPS, self.cfg.capture_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        return self

    @property
    def actual_size(self) -> tuple:
        assert self._cap is not None
        return (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> "Camera":
        if self._running:
            return self
        if self._cap is None:
            self.open()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        frame_id = 0
        failures = 0
        while self._running:
            ok, img = self._cap.read()
            if not ok or img is None:
                failures += 1
                if failures > 50:
                    self.error = "Camera stopped delivering frames."
                    with self._cond:
                        self._cond.notify_all()
                    return
                time.sleep(0.01)
                continue
            failures = 0
            frame_id += 1
            frame = Frame(frame_id, img, time.perf_counter())
            with self._cond:
                self._latest = frame
                self._cond.notify_all()

    def latest(self) -> Optional[Frame]:
        with self._cond:
            return self._latest

    def wait_newer(self, after_id: int, timeout: float = 2.0) -> Optional[Frame]:
        """Block until a frame newer than `after_id` exists; return the newest one."""
        deadline = time.perf_counter() + timeout
        with self._cond:
            while (self._latest is None or self._latest.id <= after_id) and self.error is None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
            if self.error:
                raise RuntimeError(self.error)
            return self._latest

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
