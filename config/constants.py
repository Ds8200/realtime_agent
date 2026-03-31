"""
Immutable constants used throughout the project.

Keep numeric magic-values and string literals here so they can be found,
reviewed and changed in a single place.  Do NOT place user-configurable
values here – those belong in settings.py / .env.
"""

# ── WebSocket ────────────────────────────────────────────────────────────────
WS_BASE_URL: str = "wss://api.openai.com/v1/realtime"
WS_BETA_HEADER: str = "realtime=v1"

# OpenAI Realtime API event type strings (inbound from server)
EVT_SESSION_CREATED: str = "session.created"
EVT_SESSION_UPDATED: str = "session.updated"
EVT_INPUT_AUDIO_BUFFER_SPEECH_STARTED: str = "input_audio_buffer.speech_started"
EVT_INPUT_AUDIO_BUFFER_SPEECH_STOPPED: str = "input_audio_buffer.speech_stopped"
EVT_INPUT_AUDIO_BUFFER_COMMITTED: str = "input_audio_buffer.committed"
EVT_RESPONSE_CREATED: str = "response.created"
EVT_RESPONSE_OUTPUT_ITEM_ADDED: str = "response.output_item.added"
EVT_RESPONSE_TEXT_DELTA: str = "response.output_item.done"
EVT_RESPONSE_AUDIO_DELTA: str = "response.audio.delta"
EVT_RESPONSE_AUDIO_TRANSCRIPT_DELTA: str = "response.audio_transcript.delta"
EVT_RESPONSE_AUDIO_DONE: str = "response.audio.done"
EVT_RESPONSE_DONE: str = "response.done"
EVT_ERROR: str = "error"

# OpenAI Realtime API event type strings (outbound to server)
CMD_SESSION_UPDATE: str = "session.update"
CMD_INPUT_AUDIO_APPEND: str = "input_audio_buffer.append"
CMD_INPUT_AUDIO_COMMIT: str = "input_audio_buffer.commit"
CMD_INPUT_AUDIO_CLEAR: str = "input_audio_buffer.clear"
CMD_RESPONSE_CREATE: str = "response.create"
CMD_RESPONSE_CANCEL: str = "response.cancel"

# ── Audio ────────────────────────────────────────────────────────────────────
INT16_MAX: int = 32767
AUDIO_DTYPE_FLOAT: str = "float32"
AUDIO_DTYPE_INT: str = "int16"

# Valid VAD frame durations in milliseconds (webrtcvad requirement)
VAD_VALID_FRAME_MS: tuple[int, ...] = (10, 20, 30)

# Queue sizes (number of chunks buffered before back-pressure)
AUDIO_INPUT_QUEUE_SIZE: int = 100
AUDIO_OUTPUT_QUEUE_SIZE: int = 200

# Minimum number of VAD-positive frames required before committing audio.
# At 30 ms per frame: 25 frames = 750 ms of real speech required.
MIN_SPEECH_FRAMES: int = 25

# Minimum RMS energy for a frame to count as real speech.
# Keyboard clicks and ambient noise pass VAD but have low sustained energy.
# Float32 audio is normalized -1.0..1.0; typical speech RMS is 0.04–0.3,
# keyboard clicks are typically below 0.02.
SPEECH_MIN_RMS: float = 0.004

# ── Vision ───────────────────────────────────────────────────────────────────
CAMERA_FRAME_FORMAT: str = ".jpg"
CAMERA_READ_RETRIES: int = 3

# Motion detection
# Gaussian blur kernel for smoothing before diff (must be odd)
VISION_MOTION_BLUR_KERNEL: int = 21
# Per-pixel absolute difference threshold to count a pixel as "changed" (0–255)
VISION_MOTION_DIFF_THRESHOLD: int = 25

# Keywords that make a vision description "noteworthy" for proactive responses.
# Intentionally narrow: only things that are genuinely unusual or urgent.
# Common words like "person", "face", "hand", "screen" are excluded because
# they are always present and would trigger proactive responses constantly.
VISION_NOTEWORTHY_KEYWORDS: tuple[str, ...] = (
    # Safety
    "fire", "smoke", "danger", "emergency",
    # Something intentionally shown to the camera
    "holding", "held up", "displaying", "showing",
    "note", "document", "sign", "paper", "card",
    "reading", "written",
)

# Proactive observation injected into conversation as a user message
CMD_CONVERSATION_ITEM_CREATE: str = "conversation.item.create"
VISION_PROACTIVE_PREFIX: str = "[VISION OBSERVATION]"

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_ROTATION: str = "10 MB"
LOG_RETENTION: str = "14 days"
LOG_FORMAT_CONSOLE: str = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> – "
    "<level>{message}</level>"
)
LOG_FORMAT_FILE: str = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
    "{name}:{function}:{line} – {message}"
)

# ── Prompts ──────────────────────────────────────────────────────────────────
PROMPT_SYSTEM: str = "system_prompt.txt"
PROMPT_USER_PROFILE: str = "user_profile_prompt.txt"
# Strict prompt sent to GPT-4o Vision for describing a camera frame
PROMPT_VISION_DESCRIBE: str = "vision_describe_prompt.txt"
