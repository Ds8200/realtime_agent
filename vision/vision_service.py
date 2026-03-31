"""
Vision Service.

Orchestrates the full vision pipeline:
  1. Capture a raw frame from the camera.
  2. Run motion detection – skip GPT-4o Vision if the scene has not changed.
  3. If motion was detected OR the cached description is stale, call GPT-4o
     Vision (Chat Completions API) to get a text description.
  4. Determine whether the description is "noteworthy" (warrants a proactive
     agent response).
  5. Cache the result so _commit_and_request() can attach it with zero
     additional latency.

The VisionService also supports on-demand refresh: when the user starts
speaking, task_audio_capture triggers refresh_now() so the description
is fresh by the time the user finishes speaking.

Note: gpt-4o-realtime-preview does NOT support image inputs.  This service
produces a TEXT description that is passed as context to the Realtime API.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from openai import AsyncOpenAI

from config.constants import PROMPT_VISION_DESCRIBE
from core.enums import LogEvent
from core.exceptions import CameraError
from utils.file_utils import read_prompt
from utils.logger import get_logger
from vision.camera import CameraCapture
from vision.motion_detector import MotionDetector, MotionResult

log = get_logger(__name__)


@dataclass
class VisionResult:
    """
    Encapsulates the outcome of one vision pipeline cycle.

    Attributes:
        description:   Text description of the current scene, or None.
        is_noteworthy: True if description contains noteworthy content
                       that should trigger a proactive agent response.
        motion:        MotionResult from the frame diff comparison.
        from_cache:    True if the description came from the cache (no API call).
        timestamp:     monotonic clock time when the description was produced.
    """

    description: Optional[str]
    is_noteworthy: bool
    motion: MotionResult
    from_cache: bool
    timestamp: float = field(default_factory=time.monotonic)

    @property
    def age_sec(self) -> float:
        """Seconds since this result was produced."""
        return time.monotonic() - self.timestamp


class VisionService:
    """
    Full vision pipeline: capture → motion → describe → cache.

    Args:
        camera:          CameraCapture instance.
        motion_detector: MotionDetector instance.
        api_key:         OpenAI API key for GPT-4o Vision calls.
        prompts_dir:     Path to the prompts/ directory (for vision_describe_prompt.txt).
        motion_threshold: Already set on the MotionDetector; stored here for logging.
        description_max_age_sec: Force a Vision API refresh after this many seconds
                                 even without detected motion.
    """

    def __init__(
        self,
        camera: CameraCapture,
        motion_detector: MotionDetector,
        api_key: str,
        prompts_dir,
        description_max_age_sec: float = 12.0,
        preview_path: Optional[Path] = None,
    ) -> None:
        self._camera = camera
        self._motion_detector = motion_detector
        self._api_key = api_key
        self._max_age = description_max_age_sec
        self._preview_path = preview_path

        # Load the strict anti-hallucination describe prompt
        self._describe_prompt = read_prompt(prompts_dir, PROMPT_VISION_DESCRIBE)

        # Cache
        self._cached: Optional[VisionResult] = None

        # Prevent concurrent Vision API calls
        self._describe_lock = asyncio.Lock()

        # Lazy-initialized AsyncOpenAI client (created on first API call)
        self._openai_client: Optional[AsyncOpenAI] = None

        if preview_path is not None:
            preview_path.parent.mkdir(parents=True, exist_ok=True)

        log.info(
            "VisionService ready | max_age={}s | describe_prompt_chars={} | preview={}",
            description_max_age_sec,
            len(self._describe_prompt),
            str(preview_path) if preview_path else "disabled",
        )

    # ── Public interface ─────────────────────────────────────────────────────

    @property
    def latest(self) -> Optional[VisionResult]:
        """Return the most recently computed VisionResult (may be cached)."""
        return self._cached

    async def process_frame(self) -> Optional[VisionResult]:
        """
        Run a full vision cycle:
          capture → motion → maybe describe → cache → return result.

        This is called periodically by task_camera.  It is also safe to call
        from task_audio_capture (via refresh_now) for on-demand refreshes.

        Returns:
            VisionResult, or None if camera capture failed.
        """
        frame = await self._camera.capture_raw()
        if frame is None:
            return None

        self._save_preview(frame)

        motion = self._motion_detector.update(frame)

        # Decide whether to call the Vision API
        needs_describe = self._needs_describe(motion)

        if not needs_describe and self._cached is not None:
            log.debug(
                "{} | age={:.1f}s | change_ratio={:.3f}",
                LogEvent.VISION_CACHE_HIT,
                self._cached.age_sec,
                motion.change_ratio,
            )
            # Return cached result with updated motion info; mark as cache hit
            result = VisionResult(
                description=self._cached.description,
                is_noteworthy=False,  # already acted on previously
                motion=motion,
                from_cache=True,
                timestamp=self._cached.timestamp,
            )
            self._cached = result
            return result

        # Need a fresh Vision API call
        b64 = self._camera.encode_frame_b64(frame)
        description = await self._describe_b64(b64)

        noteworthy = (
            not motion.is_first
            and motion.significant
            and MotionDetector.is_noteworthy(description or "")
        )

        result = VisionResult(
            description=description,
            is_noteworthy=noteworthy,
            motion=motion,
            from_cache=False,
        )
        self._cached = result

        log.info(
            "{} | noteworthy={} | motion={:.3f} | chars={}",
            LogEvent.VISION_DESCRIBE_OK,
            noteworthy,
            motion.change_ratio,
            len(description) if description else 0,
        )
        return result

    async def refresh_now(self) -> Optional[VisionResult]:
        """
        Force an immediate vision cycle regardless of cache age or motion.

        Called when the user starts speaking so the description is fresh
        by the time their speech ends.  Uses a lock to avoid concurrent calls.
        """
        if self._describe_lock.locked():
            # Already refreshing — caller can use the latest cached result
            return self._cached

        frame = await self._camera.capture_raw()
        if frame is None:
            return self._cached

        self._save_preview(frame)

        motion = self._motion_detector.update(frame)
        b64 = self._camera.encode_frame_b64(frame)
        description = await self._describe_b64(b64)

        noteworthy = (
            not motion.is_first
            and motion.significant
            and MotionDetector.is_noteworthy(description or "")
        )

        result = VisionResult(
            description=description,
            is_noteworthy=noteworthy,
            motion=motion,
            from_cache=False,
        )
        self._cached = result
        return result

    async def close(self) -> None:
        """Release the AsyncOpenAI client.  Call once on shutdown."""
        if self._openai_client is not None:
            await self._openai_client.close()
            self._openai_client = None

    # ── Internal ─────────────────────────────────────────────────────────────

    def _save_preview(self, frame: np.ndarray) -> None:
        """Write the frame to the preview file so the user can inspect it."""
        if self._preview_path is None:
            return
        try:
            cv2.imwrite(str(self._preview_path), frame)
        except Exception as exc:
            log.debug("Preview save failed: {}", exc)

    def _needs_describe(self, motion: MotionResult) -> bool:
        """
        Return True if the Vision API should be called for the current frame.

        Conditions:
          - No cached description yet
          - Cache is older than max_age_sec
          - Significant motion detected
        """
        if self._cached is None or self._cached.description is None:
            return True
        if self._cached.age_sec >= self._max_age:
            return True
        if motion.significant and not motion.is_first:
            return True
        return False

    async def _describe_b64(self, b64: str) -> Optional[str]:
        """
        Call GPT-4o Vision (Chat Completions) with the base64 JPEG frame.

        Uses an asyncio lock to prevent concurrent API calls.
        Uses the openai SDK for fully async I/O (no thread-pool blocking).

        Returns:
            Text description, or None if the call fails.
        """
        async with self._describe_lock:
            if self._openai_client is None:
                self._openai_client = AsyncOpenAI(api_key=self._api_key)
            try:
                response = await self._openai_client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": self._describe_prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{b64}",
                                        "detail": "low",
                                    },
                                },
                            ],
                        }
                    ],
                    max_tokens=120,
                    temperature=0.1,
                    timeout=15.0,
                )
                description: str = response.choices[0].message.content.strip()
                return description
            except Exception as exc:
                log.warning(
                    "{} | {} | {}",
                    LogEvent.VISION_DESCRIBE_FAIL,
                    type(exc).__name__,
                    exc,
                )
                return None
