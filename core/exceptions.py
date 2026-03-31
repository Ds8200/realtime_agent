"""
Custom exception hierarchy for the Realtime AI Voice Agent.

All exceptions derive from RealtimeAgentError so callers can catch the
entire family with a single except clause when needed, while still being
able to handle specific failure modes individually.
"""


class RealtimeAgentError(Exception):
    """Base class for all project-specific exceptions."""


# ── WebSocket / GPT ──────────────────────────────────────────────────────────

class WebSocketConnectionError(RealtimeAgentError):
    """Raised when the WebSocket connection to the OpenAI API cannot be
    established or all reconnection retries have been exhausted."""


class WebSocketSendError(RealtimeAgentError):
    """Raised when a message cannot be sent over the WebSocket (e.g.
    connection is closed at the moment of sending)."""


class WebSocketReceiveError(RealtimeAgentError):
    """Raised when receiving a message fails or produces malformed JSON."""


# ── Audio ────────────────────────────────────────────────────────────────────

class AudioCaptureError(RealtimeAgentError):
    """Raised when the microphone input stream cannot be opened or fails
    during capture."""


class AudioPlaybackError(RealtimeAgentError):
    """Raised when audio playback encounters an unrecoverable error."""


class VADError(RealtimeAgentError):
    """Raised when the VAD processor receives an audio frame with an
    invalid length or sample rate."""


# ── Vision ───────────────────────────────────────────────────────────────────

class CameraError(RealtimeAgentError):
    """Raised when the camera device cannot be opened or a frame cannot
    be read after all retries."""


# ── Memory ───────────────────────────────────────────────────────────────────

class MemoryPersistenceError(RealtimeAgentError):
    """Raised when the memory agent fails to read from or write to the
    conversation file on disk."""


# ── Prompts / Files ──────────────────────────────────────────────────────────

class PromptLoadError(RealtimeAgentError):
    """Raised when a prompt file does not exist or cannot be read."""


# ── Config ───────────────────────────────────────────────────────────────────

class ConfigurationError(RealtimeAgentError):
    """Raised when required configuration values are missing or invalid."""
