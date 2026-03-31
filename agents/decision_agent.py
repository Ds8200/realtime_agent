"""
Decision Agent.

Determines *what* to include in each GPT request beyond the audio buffer:
  • Whether to attach a vision description (and how fresh it must be)
  • What system instructions to prepend (loaded from prompts/)
  • How to build the instruction string for each request type

The DecisionAgent is intentionally stateless between turns regarding vision;
all time-based decisions are delegated to VisionService.  Its role here is
purely about prompt assembly and policy decisions.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, TYPE_CHECKING

from core.enums import LogEvent
from utils.file_utils import read_prompt
from utils.logger import get_logger
from config.constants import PROMPT_SYSTEM

if TYPE_CHECKING:
    from vision.vision_service import VisionResult

log = get_logger(__name__)


class DecisionAgent:
    """
    Controls contextual enrichment of GPT requests.

    Args:
        prompts_dir:              Path to the prompts/ directory.
        vision_description_max_age_sec: Maximum age (seconds) of a VisionResult
                                  description before it is considered too stale
                                  to attach to a request.
    """

    def __init__(
        self,
        prompts_dir: Path,
        vision_description_max_age_sec: float = 12.0,
    ) -> None:
        self._prompts_dir = prompts_dir
        self._vision_max_age = vision_description_max_age_sec

        # Load prompts once at startup; fail loudly if files are missing
        self._system_prompt = read_prompt(prompts_dir, PROMPT_SYSTEM)

        log.info(
            "DecisionAgent loaded | system_prompt_chars={}",
            len(self._system_prompt),
        )

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def system_prompt(self) -> str:
        """The main system prompt injected into every GPT session."""
        return self._system_prompt

    # ── Decision methods ──────────────────────────────────────────────────────

    def should_use_vision(self, vision_result: Optional["VisionResult"]) -> bool:
        """
        Return True if the given VisionResult should be attached to this turn.

        Conditions for attaching:
          • Result is not None
          • Description is not None and not empty
          • Result is not too old

        Args:
            vision_result: Latest VisionResult from VisionService, or None.
        """
        if vision_result is None or not vision_result.description:
            log.debug("{} | reason=no_result", LogEvent.DECISION_IMAGE_SKIP)
            return False

        if vision_result.age_sec > self._vision_max_age:
            log.debug(
                "{} | reason=stale | age={:.1f}s",
                LogEvent.DECISION_IMAGE_SKIP,
                vision_result.age_sec,
            )
            return False

        log.info(
            "{} | age={:.1f}s | desc_chars={}",
            LogEvent.DECISION_IMAGE_ATTACH,
            vision_result.age_sec,
            len(vision_result.description),
        )
        return True

    # ── Instruction builders ──────────────────────────────────────────────────

    def build_instruction(
        self,
        memory_context: str,
        vision_description: Optional[str] = None,
    ) -> str:
        """
        Assemble the full instruction string for a GPT request.

        If vision_description is provided, it is embedded as a clearly
        labelled section so the model can reference what the camera sees
        without confusing it with conversation history.

        Args:
            memory_context:     Formatted output from MemoryAgent.get_context().
            vision_description: Optional text from VisionService (GPT-4o Vision).

        Returns:
            Full instruction string.
        """
        parts = []

        if vision_description:
            parts.append(
                f"--- WHAT THE CAMERA CURRENTLY SEES ---\n{vision_description}"
            )

        parts.append(f"--- CONVERSATION CONTEXT ---\n{memory_context}")

        return "\n\n".join(parts)

    def build_proactive_prompt(self, vision_description: str) -> str:
        """
        Build the user message text for a proactive (unsolicited) response
        triggered by a noteworthy vision observation.

        Args:
            vision_description: Description from VisionService.

        Returns:
            Text to inject as a user conversation item.
        """
        return (
            f"[VISION OBSERVATION] The camera currently shows:\n"
            f"{vision_description}\n\n"
            f"This is something genuinely unusual. Mention it briefly and naturally "
            f"— one sentence, as a calm friend would. Do not ask follow-up questions. "
            f"Do not over-explain. If it is not actually worth mentioning, stay silent."
        )

    def reload_prompts(self) -> None:
        """Reload prompt files from disk without restarting the agent."""
        self._system_prompt = read_prompt(self._prompts_dir, PROMPT_SYSTEM)
        log.info("DecisionAgent prompts reloaded")
