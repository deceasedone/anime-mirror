"""Temporal blending: mix a fraction of the previous output into each new frame to calm flicker.

Works on numpy arrays and torch tensors alike (only uses * and +). Higher alpha = smoother but ghostier.
"""

from __future__ import annotations


class TemporalBlender:
    def __init__(self, alpha: float = 0.0):
        self.alpha = 0.0
        self.set_alpha(alpha)
        self._prev = None

    def set_alpha(self, alpha: float) -> None:
        self.alpha = min(max(float(alpha), 0.0), 0.95)

    def reset(self) -> None:
        self._prev = None

    def __call__(self, frame):
        """`frame` should be float data. Never modifies its input."""
        if self.alpha <= 0.0 or self._prev is None or self._prev.shape != frame.shape:
            self._prev = frame
            return frame
        out = self._prev * self.alpha + frame * (1.0 - self.alpha)
        self._prev = out
        return out
