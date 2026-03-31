"""
Central enum definitions for the Realtime AI Voice Agent.

Using enums instead of plain strings eliminates typo bugs, makes IDE
auto-complete work, and provides a single source of truth for all
state/type names used across modules.
"""

from enum import Enum, auto


class AgentState(str, Enum):
    """High-level state of the voice agent pipeline."""

    IDLE = "idle"
    LISTENING = "listening"       # VAD detected speech, accumulating frames
    PROCESSING = "processing"     # Audio committed, waiting for GPT response
    SPEAKING = "speaking"         # TTS audio being played back


class AudioState(str, Enum):
    """Fine-grained state of the audio subsystem."""

    INACTIVE = "inactive"         # Stream not started
    SILENCE = "silence"           # Stream running, no speech detected
    SPEECH = "speech"             # Speech frames flowing in
    COMMITTED = "committed"       # Buffer sent to API, awaiting response


class MessageType(str, Enum):
    """
    Categories for structured log messages and internal event routing.
    Maps roughly to the OpenAI Realtime API event types but is independent
    so the codebase stays decoupled from API changes.
    """

    # Session lifecycle
    SESSION_CREATED = "session_created"
    SESSION_UPDATED = "session_updated"

    # Audio input lifecycle
    AUDIO_SPEECH_STARTED = "audio_speech_started"
    AUDIO_SPEECH_STOPPED = "audio_speech_stopped"
    AUDIO_BUFFER_COMMITTED = "audio_buffer_committed"

    # Response lifecycle
    RESPONSE_STARTED = "response_started"
    RESPONSE_TEXT_DELTA = "response_text_delta"
    RESPONSE_AUDIO_DELTA = "response_audio_delta"
    RESPONSE_TRANSCRIPT_DELTA = "response_transcript_delta"
    RESPONSE_AUDIO_DONE = "response_audio_done"
    RESPONSE_DONE = "response_done"
    RESPONSE_CANCELLED = "response_cancelled"

    # Errors
    ERROR = "error"
    UNKNOWN = "unknown"


class LogEvent(str, Enum):
    """
    Structured event keys used in log records so log aggregators
    (e.g. Loki, Datadog) can filter without parsing free-text messages.
    """

    AGENT_START = "agent.start"
    AGENT_STOP = "agent.stop"
    AGENT_STATE_CHANGE = "agent.state_change"

    AUDIO_STREAM_START = "audio.stream_start"
    AUDIO_STREAM_STOP = "audio.stream_stop"
    AUDIO_SPEECH_DETECTED = "audio.speech_detected"
    AUDIO_SILENCE_DETECTED = "audio.silence_detected"
    AUDIO_BUFFER_COMMIT = "audio.buffer_commit"
    AUDIO_PLAYBACK_START = "audio.playback_start"
    AUDIO_PLAYBACK_CHUNK = "audio.playback_chunk"

    CAMERA_CAPTURE_OK = "camera.capture_ok"
    CAMERA_CAPTURE_FAIL = "camera.capture_fail"
    CAMERA_SKIPPED = "camera.skipped"

    GPT_CONNECTED = "gpt.connected"
    GPT_DISCONNECTED = "gpt.disconnected"
    GPT_RECONNECTING = "gpt.reconnecting"
    GPT_RECONNECT_FAILED = "gpt.reconnect_failed"
    GPT_SEND_AUDIO = "gpt.send_audio"
    GPT_SEND_COMMIT = "gpt.send_commit"
    GPT_REQUEST_RESPONSE = "gpt.request_response"
    GPT_RECEIVE_MSG = "gpt.receive_msg"
    GPT_RESPONSE_DONE = "gpt.response_done"
    GPT_BARGE_IN = "gpt.barge_in"

    MEMORY_READ = "memory.read"
    MEMORY_WRITE = "memory.write"
    MEMORY_SUMMARIZE = "memory.summarize"

    DECISION_IMAGE_ATTACH = "decision.image_attach"
    DECISION_IMAGE_SKIP = "decision.image_skip"

    VISION_MOTION_DETECTED = "vision.motion_detected"
    VISION_MOTION_SKIPPED = "vision.motion_skipped"
    VISION_DESCRIBE_OK = "vision.describe_ok"
    VISION_DESCRIBE_FAIL = "vision.describe_fail"
    VISION_CACHE_HIT = "vision.cache_hit"
    VISION_PROACTIVE_TRIGGER = "vision.proactive_trigger"
    VISION_PROACTIVE_SKIP = "vision.proactive_skip"
