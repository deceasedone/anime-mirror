"""Face auto-framing: find the face every frame and crop a square around it, so the face (and the mouth,
teeth and eyes) gets far more of the 512x512 generation than a fixed center crop of a 720p frame gives it.

The crop is smoothed so it glides instead of jittering, and eases back to the plain center crop when no
face is found for a while. Detection is MediaPipe's BlazeFace (short range) on a downscaled copy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

Box = Tuple[float, float, float]  # (center x, center y, side) in pixels of the full camera frame


def center_box(frame_w: int, frame_h: int) -> Box:
    side = float(min(frame_w, frame_h))
    return frame_w / 2.0, frame_h / 2.0, side


def face_to_box(face: Tuple[float, float, float, float], frame_w: int, frame_h: int,
                face_fraction: float, headroom: float = 0.12) -> Box:
    """Square crop where the face (x, y, w, h) takes `face_fraction` of the crop height.

    The face sits slightly above center (`headroom` of the side) so the chin and neck stay in view.
    The box never leaves the frame and never gets bigger than the frame's short side.
    """
    x, y, w, h = face
    side = h / max(face_fraction, 1e-3)
    side = float(min(max(side, 96.0), min(frame_w, frame_h)))
    cx = x + w / 2.0
    cy = y + h / 2.0 + headroom * side
    return clamp_box((cx, cy, side), frame_w, frame_h)


def clamp_box(box: Box, frame_w: int, frame_h: int) -> Box:
    cx, cy, side = box
    side = float(min(side, frame_w, frame_h))
    half = side / 2.0
    cx = float(min(max(cx, half), frame_w - half))
    cy = float(min(max(cy, half), frame_h - half))
    return cx, cy, side


class BoxSmoother:
    """Exponential smoothing with a dead zone: small movements are ignored, big ones followed quickly."""

    def __init__(self, alpha: float = 0.25, dead_zone: float = 0.02):
        self.alpha = alpha
        self.dead_zone = dead_zone
        self.box: Optional[Box] = None

    def update(self, target: Box) -> Box:
        if self.box is None:
            self.box = target
            return target
        cx, cy, s = self.box
        tx, ty, ts = target
        if abs(tx - cx) < self.dead_zone * s and abs(ty - cy) < self.dead_zone * s and abs(ts - s) < self.dead_zone * s:
            return self.box
        a = self.alpha
        self.box = (cx + a * (tx - cx), cy + a * (ty - cy), s + a * (ts - s))
        return self.box

    def reset(self) -> None:
        self.box = None


@dataclass
class FramingResult:
    box: Box
    face_found: bool


class FaceFramer:
    def __init__(self, face_fraction: float = 0.45, smoothing: float = 0.25, lost_frames: int = 15,
                 detect_width: int = 320, min_confidence: float = 0.5):
        import mediapipe as mp

        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=min_confidence)
        self.face_fraction = face_fraction
        self.detect_width = detect_width
        self.lost_frames = lost_frames
        self._smoother = BoxSmoother(alpha=smoothing)
        self._missed = 0

    def detect(self, bgr: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
        """Largest face as (x, y, w, h) in full-frame pixels, or None."""
        import cv2

        h, w = bgr.shape[:2]
        scale = self.detect_width / w if w > self.detect_width else 1.0
        small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else bgr
        res = self._detector.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        if not res.detections:
            return None
        best = max(res.detections, key=lambda d: d.location_data.relative_bounding_box.width)
        r = best.location_data.relative_bounding_box
        return r.xmin * w, r.ymin * h, r.width * w, r.height * h

    def update(self, bgr: np.ndarray) -> FramingResult:
        h, w = bgr.shape[:2]
        face = self.detect(bgr)
        if face is not None:
            self._missed = 0
            target = face_to_box(face, w, h, self.face_fraction)
        else:
            self._missed += 1
            if self._smoother.box is not None and self._missed < self.lost_frames:
                return FramingResult(clamp_box(self._smoother.box, w, h), False)  # hold briefly
            target = center_box(w, h)  # face gone: ease back out
        return FramingResult(clamp_box(self._smoother.update(target), w, h), face is not None)

    def reset(self) -> None:
        self._smoother.reset()
        self._missed = 0

    def close(self) -> None:
        self._detector.close()
