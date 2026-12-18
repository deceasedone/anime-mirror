"""Screenshots (PNG) and recordings (MP4) of the mirror, saved to recordings/, plus what to capture.

Recordings run until stopped (or `max_seconds`). Video is H.264 MP4 via Windows Media Foundation, which
every browser plays (so the panel's gallery can show it); VP8 WebM and MPEG-4 are fallbacks.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

CLIP_FPS = 15  # written at a fixed rate (repeating frames as needed) so recordings play back in real time
CAPTURE_VIEWS = ("anime", "side_by_side", "call")
MEDIA_EXTS = {".png": "image", ".mp4": "video", ".webm": "video"}

# (backend, fourcc, extension) in order of preference
_CODECS: List[Tuple[int, str, str]] = [
    (cv2.CAP_MSMF, "H264", ".mp4"),
    (cv2.CAP_FFMPEG, "VP80", ".webm"),
    (cv2.CAP_FFMPEG, "mp4v", ".mp4"),
]


def timestamped(dir_: Path, prefix: str, ext: str) -> Path:
    dir_.mkdir(parents=True, exist_ok=True)
    return dir_ / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"


def save_screenshot(img: np.ndarray, dir_: Path) -> Path:
    path = timestamped(dir_, "screenshot", ".png")
    if not cv2.imwrite(str(path), img):
        raise RuntimeError(f"couldn't write {path}")
    return path


def compose_capture(view: str, anime: np.ndarray, webcam: np.ndarray, call_frame: Callable[[np.ndarray], np.ndarray]):
    """The picture to capture for `view`: the anime frame, webcam|anime side by side, or the call's 16:9 frame."""
    if view == "side_by_side":
        return np.hstack([webcam, anime])
    if view == "call":
        return call_frame(anime)
    return anime


def open_writer(dir_: Path, size: Tuple[int, int], fps: int = CLIP_FPS):
    """First video writer that works here: returns (writer, path)."""
    w, h = size
    for api, fourcc, ext in _CODECS:
        path = timestamped(dir_, "clip", ext)
        writer = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
        if writer.isOpened():
            return writer, path
        writer.release()
        path.unlink(missing_ok=True)
    raise RuntimeError("no video encoder available")


def list_captures(dir_: Path, limit: int = 24) -> List[dict]:
    """Newest first: [{name, kind, size, modified}]."""
    if not dir_.is_dir():
        return []
    files = [p for p in dir_.iterdir() if p.is_file() and p.suffix.lower() in MEDIA_EXTS]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [
        {"name": p.name, "kind": MEDIA_EXTS[p.suffix.lower()], "size": p.stat().st_size,
         "modified": p.stat().st_mtime}
        for p in files[:limit]
    ]


def safe_capture_path(dir_: Path, name: str) -> Optional[Path]:
    """Resolve `name` inside `dir_` only (no paths, no traversal, media files only)."""
    if not name or Path(name).name != name or Path(name).suffix.lower() not in MEDIA_EXTS:
        return None
    p = (dir_ / name).resolve()
    try:
        p.relative_to(dir_.resolve())
    except ValueError:
        return None
    return p if p.is_file() else None


def discard(path: Path) -> None:
    """Move a capture to the Recycle Bin (recoverable), not a permanent delete."""
    from send2trash import send2trash

    send2trash(str(path))


def video_thumbnail(path: Path, width: int = 320) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    h, w = frame.shape[:2]
    return cv2.resize(frame, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


class ClipRecorder:
    """Records frames from `get_frame()` on its own thread until stop() or `max_seconds`."""

    def __init__(self, get_frame: Callable[[], Optional[np.ndarray]], dir_: Path, max_seconds: int,
                 on_done: Callable[[Optional[Path], Optional[str]], None]):
        self.get_frame = get_frame
        self.dir = dir_
        self.max_seconds = max_seconds
        self.on_done = on_done
        self.started = time.perf_counter()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()

    @property
    def active(self) -> bool:
        return self._thread.is_alive()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: Optional[float] = None) -> None:
        self._thread.join(timeout)

    def _run(self) -> None:
        path, writer, err = None, None, None
        try:
            first = self.get_frame()
            if first is None:
                raise RuntimeError("no frames to record")
            h, w = first.shape[:2]
            writer, path = open_writer(self.dir, (w, h))
            for i in range(self.max_seconds * CLIP_FPS):
                if self._stop.is_set():
                    break
                frame = self.get_frame()
                if frame is not None and frame.shape[:2] == (h, w):
                    writer.write(frame)
                delay = self.started + (i + 1) / CLIP_FPS - time.perf_counter()
                if delay > 0:
                    self._stop.wait(delay)
        except Exception as e:
            err = str(e)
        finally:
            if writer is not None:
                writer.release()
            self.on_done(path if err is None else None, err)
