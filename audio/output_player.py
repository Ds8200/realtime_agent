"""
Non-blocking, gap-free audio playback using a continuous sounddevice OutputStream.

Problem with the naive approach (sd.play per chunk):
  sd.play() stops any currently-playing audio before it starts – causing an
  audible gap or cut between every small delta received from the API.

Solution:
  A single sd.OutputStream runs for the entire session via its low-level
  callback.  Decoded audio chunks are pushed onto a thread-safe queue;
  the callback drains that queue sample-by-sample.  When the queue is
  temporarily empty the callback outputs silence so the stream never
  stops or glitches.

  The async-facing interface (self.queue) accepts base64 delta strings
  exactly as before so the rest of the codebase is unchanged.
"""

from __future__ import annotations

import asyncio
import queue as stdlib_queue
from typing import Optional

import numpy as np
import sounddevice as sd

from config.constants import AUDIO_OUTPUT_QUEUE_SIZE
from core.enums import LogEvent
from utils.audio_utils import decode_audio_b64
from utils.logger import get_logger

log = get_logger(__name__)

# sounddevice callback block size in frames (samples per call).
# Larger = less CPU overhead; smaller = lower latency.  1024 @ 24 kHz ≈ 43 ms.
_BLOCKSIZE = 1024


class AudioPlayer:
    """
    Continuous-stream TTS audio player.

    Incoming base64 PCM16 deltas are decoded and fed into a thread-safe
    ring buffer.  A persistent sd.OutputStream callback drains that buffer
    at hardware interrupt rate, outputting silence when the buffer is empty.

    Args:
        sample_rate: Playback sample rate – must match API output (24 000 Hz).
        device:      sounddevice output device index (None = system default).
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        device: Optional[int] = None,
    ) -> None:
        self._sample_rate = sample_rate
        self._device = device

        # Async-facing queue: receives base64 strings from the GPT receiver task
        self.queue: asyncio.Queue[Optional[str]] = asyncio.Queue(
            maxsize=AUDIO_OUTPUT_QUEUE_SIZE
        )

        # Thread-safe queue consumed by the sounddevice callback thread
        self._pcm_queue: stdlib_queue.Queue[np.ndarray] = stdlib_queue.Queue()

        # Leftover samples that did not fill a complete callback block
        self._leftover: np.ndarray = np.array([], dtype=np.float32)

    # ── Public interface ─────────────────────────────────────────────────────

    def enqueue(self, b64_audio: str) -> None:
        """
        Add a base64-encoded audio delta to the playback queue.

        Called from the GPT receiver task.  If the async queue is full the
        chunk is dropped (prefer low latency over completeness).
        """
        try:
            self.queue.put_nowait(b64_audio)
        except asyncio.QueueFull:
            log.warning("Playback queue full – dropping audio chunk")

    def enqueue_sentinel(self) -> None:
        """Signal the player loop to exit cleanly."""
        try:
            self.queue.put_nowait(None)
        except asyncio.QueueFull:
            pass

    def clear(self) -> None:
        """
        Discard all buffered audio immediately (barge-in / response cancel).

        Drains both the async queue and the internal PCM queue so the
        speaker goes silent as soon as the user starts talking.
        """
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        while not self._pcm_queue.empty():
            try:
                self._pcm_queue.get_nowait()
            except stdlib_queue.Empty:
                break
        self._leftover = np.array([], dtype=np.float32)
        log.debug("AudioPlayer cleared (barge-in)")

    @property
    def is_playing(self) -> bool:
        """True while TTS audio is still draining from the PCM buffer."""
        return not self._pcm_queue.empty() or len(self._leftover) > 0

    async def run(self) -> None:
        """
        Open a persistent OutputStream and loop over the async queue.

        Each base64 item is decoded and pushed into the thread-safe PCM
        queue where the callback can consume it without any gap.

        Runs until a None sentinel is received or the task is cancelled.
        """
        log.info(
            "{} | sample_rate={} | blocksize={}",
            LogEvent.AUDIO_PLAYBACK_START,
            self._sample_rate,
            _BLOCKSIZE,
        )

        with sd.OutputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="float32",
            blocksize=_BLOCKSIZE,
            device=self._device,
            callback=self._stream_callback,
        ):
            while True:
                item = await self.queue.get()

                if item is None:
                    log.debug("AudioPlayer received sentinel – stopping")
                    break

                try:
                    audio = decode_audio_b64(item)
                    self._pcm_queue.put(audio)
                    log.debug(
                        "{} | samples={}",
                        LogEvent.AUDIO_PLAYBACK_CHUNK,
                        len(audio),
                    )
                except Exception as exc:
                    log.error(
                        "Error decoding audio delta: {} | {}", type(exc).__name__, exc
                    )

    # ── sounddevice callback (runs in a C thread) ────────────────────────────

    def _stream_callback(
        self,
        outdata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        """
        Fill the output buffer with PCM samples from the internal queue.

        This method is called by sounddevice at hardware interrupt rate.
        It must never block or call async code.
        """
        if status:
            log.warning("OutputStream callback status: {}", status)

        needed = frames
        offset = 0

        # Drain any leftover from the previous callback invocation first
        if len(self._leftover) > 0:
            n = min(len(self._leftover), needed)
            outdata[offset : offset + n, 0] = self._leftover[:n]
            self._leftover = self._leftover[n:]
            offset += n
            needed -= n

        # Pull chunks from the PCM queue until the output block is full
        while needed > 0:
            try:
                chunk = self._pcm_queue.get_nowait()
                n = min(len(chunk), needed)
                outdata[offset : offset + n, 0] = chunk[:n]
                if n < len(chunk):
                    # Save the remainder for the next callback call
                    self._leftover = np.concatenate(
                        [self._leftover, chunk[n:]]
                    )
                offset += n
                needed -= n
            except stdlib_queue.Empty:
                # No data available – output silence to avoid glitching
                outdata[offset:, 0] = 0.0
                break
