"""
Camera capture module.

CameraCapture is responsible for hardware access only:
  • Opening / releasing the webcam device
  • Reading raw BGR frames (numpy arrays)
  • JPEG encoding to base64

Vision API calls (GPT-4o) and motion detection are handled in
vision/vision_service.py so that this module stays lean and testable.

Design decisions:
  • The camera is opened and released on every capture call to avoid holding
    an exclusive handle when the camera is not actively needed.
  • Up to CAMERA_READ_RETRIES attempts are made to read a valid frame.
  • All blocking OpenCV calls run in a thread-pool executor.
  • Failures are logged; callers receive None and decide what to do.
"""

from __future__ import annotations

import asyncio
import base64
import time
from typing import Optional

import cv2
import numpy as np

from config.constants import CAMERA_FRAME_FORMAT, CAMERA_READ_RETRIES
from core.exceptions import CameraError
from core.enums import LogEvent
from utils.logger import get_logger

log = get_logger(__name__)


class CameraCapture:
    """
    Async-friendly webcam frame capture.

    Args:
        device_index:  OpenCV camera index (0 = default webcam).
        jpeg_quality:  JPEG compression quality 0–100.
        open_retries:  How many times to retry VideoCapture.open() if
                       the device is not immediately available.
    """

    def __init__(
        self,
        device_index: int = 0,
        jpeg_quality: int = 80,
        open_retries: int = 3,
    ) -> None:
        self._device_index = device_index
        self._jpeg_quality = jpeg_quality
        self._open_retries = open_retries

    # ── Public async interface ────────────────────────────────────────────────

    async def capture_raw(self) -> Optional[np.ndarray]:
        """
        Capture a single frame and return it as a raw BGR numpy array.

        All blocking work runs in an executor thread.

        Returns:
            BGR numpy array, or None if capture failed.
        """
        loop = asyncio.get_running_loop()
        try:
            frame = await loop.run_in_executor(None, self._capture_raw_sync)
            if frame is not None:
                log.info(
                    "{} | device={} | shape={}",
                    LogEvent.CAMERA_CAPTURE_OK,
                    self._device_index,
                    frame.shape,
                )
            return frame
        except CameraError as exc:
            log.error(
                "{} | device={} | error={}",
                LogEvent.CAMERA_CAPTURE_FAIL,
                self._device_index,
                exc,
            )
            return None

    async def capture_b64(self) -> Optional[str]:
        """
        Capture a single frame and return it as a base64 JPEG string.

        Convenience wrapper around capture_raw() + encode_frame_b64().

        Returns:
            Base64-encoded JPEG string, or None if capture failed.
        """
        frame = await self.capture_raw()
        if frame is None:
            return None
        return self.encode_frame_b64(frame, self._jpeg_quality)

    # ── Static helpers ────────────────────────────────────────────────────────

    def encode_frame_b64(self, frame: np.ndarray, quality: Optional[int] = None) -> str:
        """
        JPEG-encode a BGR numpy frame and return a base64 string.

        Args:
            frame:   BGR numpy array.
            quality: JPEG quality 0–100 (default: instance jpeg_quality).

        Returns:
            Base64-encoded JPEG string.

        Raises:
            CameraError: If encoding fails.
        """
        q = quality if quality is not None else self._jpeg_quality
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, q]
        success, buffer = cv2.imencode(CAMERA_FRAME_FORMAT, frame, encode_params)
        if not success:
            raise CameraError("cv2.imencode failed to encode frame as JPEG")
        return base64.b64encode(buffer.tobytes()).decode("utf-8")

    # ── Internal (blocking, executed in thread pool) ──────────────────────────

    def _capture_raw_sync(self) -> Optional[np.ndarray]:
        """Blocking capture – executed in a thread-pool worker."""
        cap = self._open_camera()
        try:
            return self._read_frame(cap)
        finally:
            cap.release()

    def _open_camera(self) -> cv2.VideoCapture:
        """Open the camera device with retries."""
        for attempt in range(1, self._open_retries + 1):
            cap = cv2.VideoCapture(self._device_index)
            if cap.isOpened():
                # On Windows, DirectShow needs a moment after open() before
                # the first frame is available. Without this, cap.read()
                # returns an empty frame on the initial calls.
                time.sleep(0.2)
                return cap
            cap.release()
            log.warning(
                "Camera open attempt {}/{} failed for device={}",
                attempt,
                self._open_retries,
                self._device_index,
            )

        raise CameraError(
            f"Cannot open camera device {self._device_index} "
            f"after {self._open_retries} attempts"
        )

    def _read_frame(self, cap: cv2.VideoCapture) -> Optional[np.ndarray]:
        """Read one frame with retries."""
        for attempt in range(1, CAMERA_READ_RETRIES + 1):
            ret, frame = cap.read()
            if ret and frame is not None:
                return frame
            log.warning(
                "Frame read attempt {}/{} returned empty frame",
                attempt,
                CAMERA_READ_RETRIES,
            )
            time.sleep(0.1)

        raise CameraError(
            f"Failed to read a valid frame from device {self._device_index} "
            f"after {CAMERA_READ_RETRIES} attempts"
        )
