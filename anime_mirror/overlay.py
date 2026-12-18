"""Draws the stats HUD onto the preview frame."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_stats(img: np.ndarray, lines: List[str], scale: float = 0.45) -> np.ndarray:
    """Draw `lines` top-left on a translucent dark box. Modifies and returns `img`."""
    if not lines:
        return img
    pad, gap = 6, 4
    sizes = [cv2.getTextSize(t, _FONT, scale, 1)[0] for t in lines]
    line_h = max(h for _, h in sizes) + gap
    box_w = max(w for w, _ in sizes) + 2 * pad
    box_h = line_h * len(lines) + pad
    box_w, box_h = min(box_w, img.shape[1]), min(box_h, img.shape[0])
    roi = img[0:box_h, 0:box_w]
    roi[:] = (roi * 0.45).astype(img.dtype)
    for i, text in enumerate(lines):
        y = pad + line_h * (i + 1) - gap
        cv2.putText(img, text, (pad, y), _FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def compare_grid(tiles: List[Tuple[str, np.ndarray]], tile_width: int = 384, cols: Optional[int] = None) -> np.ndarray:
    """Lay out labeled images in a grid (row-major). All tiles are resized to the first tile's aspect."""
    if not tiles:
        raise ValueError("no tiles")
    n = len(tiles)
    cols = cols or math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    h0, w0 = tiles[0][1].shape[:2]
    tw, th = tile_width, int(round(tile_width * h0 / w0))
    grid = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for i, (label, img) in enumerate(tiles):
        t = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, th - 24), (tw, th), (0, 0, 0), -1)
        cv2.putText(t, label, (6, th - 7), _FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        r, c = divmod(i, cols)
        grid[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
    return grid


def stats_lines(fps: float, lat_p50: float, lat_p95: float, vram_used_mb: float, vram_total_mb: float,
                acceleration: str, width: int, height: int, steps: int) -> List[str]:
    lines = [
        f"FPS {fps:5.1f}",
        f"Latency {lat_p50:4.0f} ms (p95 {lat_p95:4.0f})",
    ]
    if vram_total_mb > 0:
        lines.append(f"VRAM {vram_used_mb / 1024:.1f}/{vram_total_mb / 1024:.1f} GB")
    lines.append(f"{acceleration} {width}x{height} {steps} step{'s' if steps != 1 else ''}")
    return lines
