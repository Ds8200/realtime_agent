"""
Motion Detector.

Detects significant visual changes between consecutive camera frames using
OpenCV frame differencing.  This allows the VisionService to skip calling
the GPT-4o Vision API when the scene has not changed, saving tokens and
reducing latency.

Algorithm:
  1. Convert BGR frame to grayscale and apply Gaussian blur (noise reduction).
  2. Compute absolute pixel-level difference with the previous frame.
  3. Threshold the diff to produce a binary mask.
  4. Calculate the fraction of "changed" pixels.
  5. Compare to a configurable threshold.

Also provides keyword-based "noteworthiness" detection on vision descriptions
to decide whether a proactive agent response should be triggered.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from config.constants import (
    VISION_MOTION_BLUR_KERNEL,
    VISION_MOTION_DIFF_THRESHOLD,
    VISION_NOTEWORTHY_KEYWORDS,
)
from core.enums import LogEvent
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class MotionResult:
    """
    Result of a single motion detection pass.

    Attributes:
        significant:  True if pixel change exceeds the configured threshold.
        change_ratio: Fraction of pixels that changed (0.0–1.0).
        is_first:     True if this was the first frame (no comparison possible).
    """

    significant: bool
    change_ratio: float
    is_first: bool = False


class MotionDetector:
    """
    Stateful per-session motion detector.

    Maintains the previous grayscale frame so each call to update() computes
    the delta from the last captured frame.

    Args:
        threshold: Minimum fraction of changed pixels (0.0–1.0) that
                   constitutes "significant" motion.  Default 0.04 = 4%.
    """

    def __init__(self, threshold: float = 0.04) -> None:
        self._threshold = threshold
        self._prev_gray: Optional[np.ndarray] = None

    # ── Public interface ─────────────────────────────────────────────────────

    def update(self, frame: np.ndarray) -> MotionResult:
        """
        Process a new frame and return a MotionResult.

        Args:
            frame: BGR numpy array from the camera.

        Returns:
            MotionResult with significant flag and change ratio.
        """
        gray = self._preprocess(frame)

        if self._prev_gray is None:
            self._prev_gray = gray
            log.debug("{} | first_frame=True", LogEvent.VISION_MOTION_DETECTED)
            return MotionResult(significant=True, change_ratio=1.0, is_first=True)

        diff = cv2.absdiff(self._prev_gray, gray)
        _, thresh = cv2.threshold(
            diff, VISION_MOTION_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY
        )
        change_ratio = float(np.count_nonzero(thresh)) / thresh.size

        self._prev_gray = gray

        significant = change_ratio >= self._threshold

        if significant:
            log.info(
                "{} | change_ratio={:.3f} | threshold={}",
                LogEvent.VISION_MOTION_DETECTED,
                change_ratio,
                self._threshold,
            )
        else:
            log.debug(
                "{} | change_ratio={:.3f} | threshold={}",
                LogEvent.VISION_MOTION_SKIPPED,
                change_ratio,
                self._threshold,
            )

        return MotionResult(significant=significant, change_ratio=change_ratio)

    def reset(self) -> None:
        """Clear the stored previous frame (e.g. after a camera reconnect)."""
        self._prev_gray = None

    # ── Static helpers ────────────────────────────────────────────────────────

    @staticmethod
    def is_noteworthy(description: str) -> bool:
        """
        Return True if a vision description contains noteworthy keywords
        that should trigger a proactive agent response.

        The check is intentionally conservative — a plain empty room or
        a person just sitting should NOT trigger a proactive response.

        Args:
            description: Text description from GPT-4o Vision.

        Returns:
            True if the description is considered noteworthy.
        """
        if not description or description.strip().lower() in (
            "nothing significant.",
            "nothing significant",
            "nothing to note.",
            "nothing to note",
        ):
            return False

        lower = description.lower()
        return any(kw in lower for kw in VISION_NOTEWORTHY_KEYWORDS)

    # ── Internal ─────────────────────────────────────────────────────────────

    @staticmethod
    def _preprocess(frame: np.ndarray) -> np.ndarray:
        """Convert to grayscale and blur to reduce noise."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(
            gray, (VISION_MOTION_BLUR_KERNEL, VISION_MOTION_BLUR_KERNEL), 0
        )
