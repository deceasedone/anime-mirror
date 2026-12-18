"""Background replacement: MediaPipe selfie segmentation + anime scenes generated on your own GPU.

Per frame: the person mask is computed on the cropped webcam image, the real background is replaced by
the scene *before* generation (so the model draws one coherent anime picture), and the clean scene is
pasted back *after* generation where there is no person (so the background doesn't flicker).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np


def scene_paths(bg_dir: Path) -> Dict[str, Path]:
    """Generated scenes available on disk: {name: path}."""
    gen = bg_dir / "generated"
    if not gen.is_dir():
        return {}
    return {p.stem: p for p in sorted(gen.glob("*.png"))}


def cover_resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scale to cover width x height, center-crop the overflow."""
    h, w = img.shape[:2]
    s = max(width / w, height / h)
    rw, rh = max(width, round(w * s)), max(height, round(h * s))
    big = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    x0, y0 = (rw - width) // 2, (rh - height) // 2
    return big[y0:y0 + height, x0:x0 + width]


def feather_mask(mask: np.ndarray, feather: int) -> np.ndarray:
    if feather <= 0:
        return mask
    k = feather * 2 + 1
    return cv2.GaussianBlur(mask, (k, k), 0)


def composite(fg: np.ndarray, bg: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """fg where mask=1, bg where mask=0 (mask float32 HxW in [0, 1]).

    cv2.blendLinear is ~10x faster than the equivalent NumPy float math at 512x512."""
    m = mask if mask.dtype == np.float32 else mask.astype(np.float32)
    return cv2.blendLinear(fg, bg, m, 1.0 - m)


class MaskSmoother:
    def __init__(self, alpha: float):
        self.alpha = alpha  # weight of the previous mask
        self._prev: Optional[np.ndarray] = None

    def __call__(self, mask: np.ndarray) -> np.ndarray:
        if self._prev is None or self._prev.shape != mask.shape or self.alpha <= 0:
            self._prev = mask
        else:
            self._prev = cv2.addWeighted(self._prev, self.alpha, mask, 1.0 - self.alpha, 0.0)
        return self._prev

    def reset(self) -> None:
        self._prev = None


class BackgroundReplacer:
    def __init__(self, bg_dir: Path, width: int, height: int, feather: int = 7, mask_smoothing: float = 0.5):
        import mediapipe as mp

        self._seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
        self.bg_dir = bg_dir
        self.width, self.height = width, height
        self.feather = feather
        self._smooth = MaskSmoother(mask_smoothing)
        self.scene: Optional[str] = None
        self._scene_img: Optional[np.ndarray] = None

    def available(self) -> Dict[str, Path]:
        return scene_paths(self.bg_dir)

    def set_scene(self, name: str) -> None:
        paths = self.available()
        if name not in paths:
            raise ValueError(f"scene '{name}' hasn't been generated yet (python scripts/make_backgrounds.py)")
        img = cv2.imread(str(paths[name]), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"can't read {paths[name]}")
        self._scene_img = cover_resize(img, self.width, self.height)
        self.scene = name
        self._smooth.reset()

    def mask(self, crop_bgr: np.ndarray) -> np.ndarray:
        res = self._seg.process(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        m = res.segmentation_mask
        if m is None:
            m = np.ones(crop_bgr.shape[:2], np.float32)
        elif m.dtype != np.float32:
            m = m.astype(np.float32)
        return self._smooth(feather_mask(m, self.feather))  # MediaPipe's mask is already in [0, 1]

    def apply(self, img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return composite(img_bgr, self._scene_img, mask)

    def close(self) -> None:
        self._seg.close()
