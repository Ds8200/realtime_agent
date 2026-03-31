"""
Voice Activity Detection (VAD) processor wrapping Google's webrtcvad.

webrtcvad requires:
  • Sample rate: 8000, 16000, 32000 or 48000 Hz
  • Frame duration: exactly 10, 20 or 30 ms
  • Audio format: 16-bit signed PCM (int16)

VADProcessor validates the incoming frame size, converts it from float32
to int16, and delegates the speech/silence decision to webrtcvad.
"""

from __future__ import annotations

import numpy as np
import webrtcvad

from config.constants import VAD_VALID_FRAME_MS
from core.exceptions import VADError
from utils.audio_utils import float32_to_int16_bytes, calculate_frame_duration_ms
from utils.logger import get_logger

log = get_logger(__name__)


class VADProcessor:
    """
    Stateless wrapper around webrtcvad.Vad.

    All validation is done per-call so the processor can safely be used
    from any async task without locking.

    Args:
        level:       Aggressiveness 0–3 (3 = most aggressive).
        sample_rate: Audio sample rate in Hz.
    """

    def __init__(self, level: int = 2, sample_rate: int = 16000) -> None:
        if level not in range(4):
            raise VADError(f"VAD level must be 0–3, got {level}")
        if sample_rate not in (8000, 16000, 32000, 48000):
            raise VADError(
                f"VAD sample rate must be 8000/16000/32000/48000 Hz, got {sample_rate}"
            )

        self._vad = webrtcvad.Vad(level)
        self._sample_rate = sample_rate
        self._level = level
        log.debug(
            "VADProcessor created | level={} | sample_rate={}",
            level,
            sample_rate,
        )

    def is_speech(self, audio_chunk: np.ndarray) -> bool:
        """
        Determine whether an audio frame contains speech.

        Args:
            audio_chunk: 1-D float32 numpy array.  Length must correspond to
                         a 10, 20 or 30 ms frame at the configured sample rate.

        Returns:
            True if the frame contains speech, False otherwise.

        Raises:
            VADError: If the frame length does not correspond to a valid VAD
                      frame duration.
        """
        num_samples = len(audio_chunk)
        duration_ms = calculate_frame_duration_ms(num_samples, self._sample_rate)

        if duration_ms not in VAD_VALID_FRAME_MS:
            raise VADError(
                f"Invalid VAD frame: {num_samples} samples = {duration_ms} ms "
                f"(must be one of {VAD_VALID_FRAME_MS} ms at {self._sample_rate} Hz)"
            )

        pcm_bytes = float32_to_int16_bytes(audio_chunk.flatten())

        try:
            result = self._vad.is_speech(pcm_bytes, self._sample_rate)
        except Exception as exc:
            raise VADError(f"webrtcvad raised an error: {exc}") from exc

        return result
