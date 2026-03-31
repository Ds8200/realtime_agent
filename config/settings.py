from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    All runtime configuration for the Realtime AI Voice Agent.

    Values are read from environment variables or the .env file in the
    project root.  Every field has a sensible default so the system can
    start with only OPENAI_API_KEY provided.
    """

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── OpenAI ──────────────────────────────────────────────────────────────
    openai_api_key: str

    # Model used for the realtime WebSocket session
    realtime_model: str = "gpt-4o-realtime-preview"

    # ── Audio input ─────────────────────────────────────────────────────────
    # Must be 8000, 16000, 32000 or 48000 for webrtcvad
    sample_rate: int = 16000

    # Frame size in samples.  webrtcvad requires exactly 10/20/30 ms frames.
    # At 16 kHz: 480 samples = 30 ms  ✓ valid
    # DO NOT use 960 (= 60 ms) – webrtcvad will reject every frame silently.
    audio_chunk_size: int = 480

    # VAD aggressiveness: 0 (least aggressive) … 3 (most aggressive)
    vad_level: int = 3

    # Seconds of silence before the agent commits the audio buffer
    silence_timeout_sec: float = 1.3

    # ── Audio output ─────────────────────────────────────────────────────────
    # OpenAI Realtime API streams PCM16 at 24 kHz
    playback_sample_rate: int = 24000

    # ── Vision ───────────────────────────────────────────────────────────────
    # How often task_camera runs (seconds between capture+describe cycles)
    frame_send_interval_sec: float = 3.0

    # JPEG quality for camera frames (0–100)
    camera_jpeg_quality: int = 80

    # Camera device index (0 = default system webcam)
    camera_device_index: int = 0

    # How many times to retry opening the camera before giving up
    camera_open_retries: int = 3

    # Fraction of pixels that must change (0.0–1.0) to count as significant
    # motion.  0.04 = 4%.  Lower = more sensitive.
    vision_motion_threshold: float = 0.04

    # Seconds before a cached vision description is force-refreshed even with
    # no detected motion
    vision_description_max_age_sec: float = 15.0

    # Trigger an unsolicited agent response when something noteworthy is seen
    vision_proactive_enabled: bool = True

    # Minimum seconds between proactive vision responses to avoid spamming
    vision_proactive_min_interval_sec: float = 120.0

    # ── WebSocket / reconnect ────────────────────────────────────────────────
    reconnect_max_retries: int = 5
    reconnect_base_delay_sec: float = 1.0

    # ── Memory ───────────────────────────────────────────────────────────────
    # Model used to update the user profile after each turn (cheap + fast)
    memory_model: str = "gpt-4o-mini"

    # ── Logging ──────────────────────────────────────────────────────────────
    log_level: str = "INFO"

    # ── Paths (resolved relative to the project root) ────────────────────────
    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[1]

    @property
    def prompts_dir(self) -> Path:
        return self.project_root / "prompts"

    @property
    def profile_file(self) -> Path:
        return self.project_root / "memory" / "user_profile.txt"

    @property
    def logs_dir(self) -> Path:
        return self.project_root / "logs"

    @property
    def camera_preview_file(self) -> Path:
        return self.project_root / "preview" / "last_frame.jpg"


# Single module-level instance – import this everywhere
settings = Settings()
