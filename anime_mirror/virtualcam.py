"""Virtual camera output (pyvirtualcam -> OBS Virtual Camera), so Meet / Discord can use Anime Mirror as a webcam.

The virtual camera runs on its own thread. Two reasons:
- Creating it on a thread that has already opened the real webcam through DirectShow makes the OBS
  virtual camera show its "no signal" placeholder to every other app (found by testing on Windows 11
  with OBS 33). A dedicated thread that never touches the webcam avoids that.
- Meet expects a steady frame rate. The thread sends at the configured fps (30), repeating the latest
  anime frame, while generation runs at whatever speed the GPU manages.
"""

from __future__ import annotations

import threading
from typing import Optional

import cv2
import numpy as np

from anime_mirror.config import VirtualCamConfig

OBS_HELP = (
    "Install OBS Studio from https://obsproject.com/download (its virtual camera driver is what Meet sees; "
    "OBS doesn't need to be running). If it is installed, open OBS once, click 'Start Virtual Camera', "
    "then 'Stop', and close OBS. Also make sure OBS's own virtual camera isn't running."
)


def pad_to_frame(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Fit `img` inside out_w x out_h without cropping; fill the bars with a blurred, darkened copy."""
    h, w = img.shape[:2]
    scale = min(out_w / w, out_h / h)
    fw, fh = max(1, round(w * scale)), max(1, round(h * scale))
    fg = cv2.resize(img, (fw, fh), interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA)

    # Background: "cover" crop of the image, blurred cheaply by shrinking hard and scaling back up.
    cover = max(out_w / w, out_h / h)
    cw, ch = round(w * cover), round(h * cover)
    big = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
    x0, y0 = (cw - out_w) // 2, (ch - out_h) // 2
    bg = big[y0:y0 + out_h, x0:x0 + out_w]
    small = cv2.resize(bg, (max(1, out_w // 24), max(1, out_h // 24)), interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.5), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    out = (bg.astype(np.float32) * 0.45).astype(np.uint8)

    ox, oy = (out_w - fw) // 2, (out_h - fh) // 2
    out[oy:oy + fh, ox:ox + fw] = fg
    return out


class VirtualCamSink:
    """Owns the virtual camera on a dedicated thread. `send()` just hands over the newest frame."""

    def __init__(self, cfg: VirtualCamConfig, mirrored_input: bool, start_timeout: float = 15.0):
        self.cfg = cfg
        self.flip = cfg.unmirror and mirrored_input
        self.device: Optional[str] = None
        self.error: Optional[str] = None
        self.frames_sent = 0
        self._lock = threading.Lock()
        self._latest: Optional[np.ndarray] = None
        self._latest_id = 0
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="virtualcam", daemon=True)
        self._thread.start()
        if not self._ready.wait(start_timeout):
            self._stop.set()
            raise RuntimeError("the virtual camera didn't start in time")
        if self.error:
            self._thread.join(timeout=2)
            raise RuntimeError(self.error)

    def _run(self) -> None:
        try:
            import pyvirtualcam

            cam = pyvirtualcam.Camera(
                width=self.cfg.width,
                height=self.cfg.height,
                fps=self.cfg.fps,
                fmt=pyvirtualcam.PixelFormat.BGR,
                backend=None if self.cfg.backend == "auto" else self.cfg.backend,
            )
        except ImportError:
            self.error = "pyvirtualcam is not installed (pip install -r requirements.txt)"
            self._ready.set()
            return
        except Exception as e:
            self.error = f"{e}. {OBS_HELP}"
            self._ready.set()
            return

        self.device = cam.device
        self._ready.set()
        padded, padded_id = None, 0
        try:
            with cam:
                while not self._stop.is_set():
                    with self._lock:
                        latest, latest_id = self._latest, self._latest_id
                    if latest is not None and latest_id != padded_id:
                        img = cv2.flip(latest, 1) if self.flip else latest
                        padded, padded_id = pad_to_frame(img, self.cfg.width, self.cfg.height), latest_id
                    if padded is None:  # nothing to show yet; pyvirtualcam's frame timer needs a first send
                        self._stop.wait(1.0 / self.cfg.fps)
                        continue
                    cam.send(padded)
                    self.frames_sent += 1
                    cam.sleep_until_next_frame()
        except Exception as e:
            self.error = f"virtual camera stopped: {e}"

    def send(self, anime_bgr: np.ndarray) -> None:
        """Hand over the newest anime frame (BGR). Cheap; the camera thread pads and sends it."""
        with self._lock:
            self._latest = anime_bgr
            self._latest_id += 1

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)
