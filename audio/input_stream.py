"""
Microphone input stream.

AudioStream opens a sounddevice InputStream in its callback thread and
funnels every chunk into an asyncio.Queue so that the async pipeline can
consume audio at its own pace without blocking.

The queue is bounded (AUDIO_INPUT_QUEUE_SIZE) to apply back-pressure:
if the consumer falls behind, chunks are dropped with a warning rather
than consuming unbounded memory.
"""

from __future__ import annotations

import asyncio
from typing import Optional

import numpy as np
import sounddevice as sd

from config.constants import AUDIO_INPUT_QUEUE_SIZE
from core.exceptions import AudioCaptureError
from core.enums import LogEvent
from utils.logger import get_logger

log = get_logger(__name__)


class AudioStream:
    """
    Asynchronous microphone input stream.

    Args:
        sample_rate: Capture sample rate in Hz.
        chunk_size:  Number of samples per callback frame.
        device:      sounddevice device index (None = system default).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_size: int = 960,
        device: Optional[int] = None,
    ) -> None:
        self._sample_rate = sample_rate
        self._chunk_size = chunk_size
        self._device = device
        self._queue: asyncio.Queue[np.ndarray] = asyncio.Queue(
            maxsize=AUDIO_INPUT_QUEUE_SIZE
        )
        self._stream: Optional[sd.InputStream] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    # ── Public interface ─────────────────────────────────────────────────────

    async def start(self) -> None:
        """Open the microphone stream and begin buffering audio."""
        self._loop = asyncio.get_running_loop()
        try:
            self._stream = sd.InputStream(
                samplerate=self._sample_rate,
                blocksize=self._chunk_size,
                channels=1,
                dtype="float32",
                device=self._device,
                callback=self._callback,
            )
            self._stream.start()
            log.info(
                "{} | sample_rate={} | chunk_size={} | device={}",
                LogEvent.AUDIO_STREAM_START,
                self._sample_rate,
                self._chunk_size,
                self._device,
            )
        except Exception as exc:
            raise AudioCaptureError(
                f"Failed to open audio input stream: {exc}"
            ) from exc

    async def stop(self) -> None:
        """Stop and close the microphone stream."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                log.warning("Error closing audio stream: {}", exc)
            finally:
                self._stream = None
                log.info("{}", LogEvent.AUDIO_STREAM_STOP)

    async def read(self) -> np.ndarray:
        """
        Await the next audio chunk from the internal queue.

        Returns:
            1-D float32 numpy array of length ``chunk_size``.
        """
        return await self._queue.get()

    # ── Internal ─────────────────────────────────────────────────────────────

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        """sounddevice callback – runs in a C thread, must not await."""
        if status:
            log.warning("AudioStream callback status: {}", status)

        chunk = indata[:, 0].copy()   # flatten to 1-D

        if self._loop is None:
            return

        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, chunk)
        except asyncio.QueueFull:
            log.warning(
                "Audio input queue full – dropping chunk (consumer too slow)"
            )
