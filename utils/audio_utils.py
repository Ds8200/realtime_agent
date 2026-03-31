"""
Audio conversion helpers.

All audio throughout the pipeline is handled in one of two representations:
  • float32 numpy arrays  – used internally (sounddevice output)
  • int16 raw bytes       – used for WebSocket transfer and playback

Helper functions here are pure (no side-effects) and thoroughly typed so
they can be used anywhere in the codebase without coupling to a specific
audio module.
"""

from __future__ import annotations

import base64

import numpy as np

from config.constants import INT16_MAX


def float32_to_int16_bytes(audio: np.ndarray) -> bytes:
    """
    Convert a float32 audio array (range −1.0 … 1.0) to raw int16 PCM bytes.

    Args:
        audio: 1-D or 2-D numpy array with dtype float32.

    Returns:
        Raw little-endian int16 PCM bytes.
    """
    audio_clipped = np.clip(audio, -1.0, 1.0)
    return (audio_clipped * INT16_MAX).astype(np.int16).tobytes()


def int16_bytes_to_float32(raw: bytes) -> np.ndarray:
    """
    Convert raw int16 PCM bytes back to a float32 numpy array.

    Args:
        raw: Raw little-endian int16 PCM bytes.

    Returns:
        1-D float32 numpy array with values in range −1.0 … 1.0.
    """
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / INT16_MAX


def encode_audio_b64(audio: np.ndarray) -> str:
    """
    Convert a float32 audio array to a base64-encoded string of int16 PCM.

    This is the format expected by the OpenAI Realtime API
    ``input_audio_buffer.append`` event.

    Args:
        audio: float32 numpy array.

    Returns:
        Base64-encoded string.
    """
    return base64.b64encode(float32_to_int16_bytes(audio)).decode("utf-8")


def decode_audio_b64(b64_str: str) -> np.ndarray:
    """
    Decode a base64-encoded int16 PCM string (from the API response) back
    to a float32 numpy array ready for playback.

    Args:
        b64_str: Base64-encoded string as returned by the Realtime API.

    Returns:
        float32 numpy array.
    """
    raw = base64.b64decode(b64_str)
    return int16_bytes_to_float32(raw)


def resample_audio(audio: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """
    Resample a 1-D float32 audio array from one sample rate to another.

    Uses linear interpolation — no external dependencies required.
    Accurate enough for speech; do not use for music.

    Args:
        audio:     1-D float32 numpy array.
        from_rate: Source sample rate in Hz.
        to_rate:   Target sample rate in Hz.

    Returns:
        Resampled 1-D float32 numpy array.
    """
    if from_rate == to_rate:
        return audio
    n_new = int(len(audio) * to_rate / from_rate)
    return np.interp(
        np.linspace(0, len(audio) - 1, n_new),
        np.arange(len(audio)),
        audio,
    ).astype(np.float32)


def calculate_frame_duration_ms(num_samples: int, sample_rate: int) -> int:
    """
    Return the duration in milliseconds for a given frame size.

    Args:
        num_samples: Number of samples in the frame.
        sample_rate: Sample rate in Hz.

    Returns:
        Duration in milliseconds (integer).
    """
    return int(num_samples * 1000 / sample_rate)
