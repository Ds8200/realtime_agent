"""
Memory Agent.

Maintains a single, concise user profile that is refined after every
conversation turn.  Instead of logging raw transcripts, the agent calls
GPT after each turn to update a living document of user facts and
preferences — adding new info, removing stale info, correcting what has
changed.

The profile is persisted to memory/user_profile.txt as plain text and
loaded on startup so it survives across sessions.

Thread-safety: all methods are called from async tasks on the same event
loop thread, so no locking is needed for the in-memory state.  The
async profile update is serialised by a Lock to prevent concurrent
GPT calls when turns complete rapidly.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from openai import AsyncOpenAI

from config.constants import PROMPT_USER_PROFILE
from core.enums import LogEvent
from core.exceptions import MemoryPersistenceError
from utils.file_utils import read_profile, write_profile, read_prompt
from utils.logger import get_logger

log = get_logger(__name__)


class MemoryAgent:
    """
    Profile-based memory for the voice agent.

    After each turn the agent asks GPT to refine a concise user profile:
    adding new facts, removing outdated ones, correcting changed info.
    The profile (not the raw transcript) is injected into every GPT request.

    Args:
        profile_file: Path to ``memory/user_profile.txt``.
        prompts_dir:  Path to the prompts directory.
        api_key:      OpenAI API key for profile-update calls.
        model:        Model used for profile updates (default: gpt-4o-mini).
    """

    def __init__(
        self,
        profile_file: Path,
        prompts_dir: Path,
        api_key: str,
        model: str = "gpt-4o-mini",
    ) -> None:
        self._profile_file = profile_file
        self._api_key = api_key
        self._model = model

        # Load the profile-update instructions once at startup
        self._update_prompt = read_prompt(prompts_dir, PROMPT_USER_PROFILE)

        # Current user profile (loaded from disk, updated in RAM, persisted async)
        self._profile: str = ""

        # Text accumulator for the currently streaming response
        self._current_turn_buffer: list[str] = []

        # Serialise concurrent profile updates (e.g. rapid back-to-back turns)
        self._update_lock = asyncio.Lock()

        # Lazy-initialised AsyncOpenAI client
        self._openai_client: Optional[AsyncOpenAI] = None

    # ── Lifecycle ────────────────────────────────────────────────────────────

    async def load(self) -> None:
        """
        Load the user profile from disk.

        Should be called once at startup before the first GPT request.
        """
        try:
            loop = asyncio.get_running_loop()
            self._profile = await loop.run_in_executor(
                None, read_profile, self._profile_file
            )
            if self._profile:
                log.info(
                    "{} | chars={} | file={}",
                    LogEvent.MEMORY_READ,
                    len(self._profile),
                    self._profile_file,
                )
            else:
                log.info("{} | no profile yet (first run)", LogEvent.MEMORY_READ)
        except MemoryPersistenceError as exc:
            log.warning("Could not load user profile from disk: {}", exc)
            self._profile = ""

    # ── Turn management ──────────────────────────────────────────────────────

    def append_delta(self, delta: str) -> None:
        """Accumulate a text delta from the streaming response."""
        self._current_turn_buffer.append(delta)

    def commit_turn(self) -> str:
        """
        Finalise the current turn: flush the buffer and trigger an async
        profile update (fire-and-forget).

        Returns:
            The full text of the completed turn.
        """
        full_text = "".join(self._current_turn_buffer).strip()
        self._current_turn_buffer.clear()

        if full_text:
            asyncio.ensure_future(self._update_profile_async(full_text))

        return full_text

    # ── Context assembly ─────────────────────────────────────────────────────

    def get_context(self) -> str:
        """
        Return the current user profile to be injected into each GPT request.
        """
        if not self._profile:
            return "No prior context."
        return f"=== USER PROFILE ===\n{self._profile}"

    # ── Internal ─────────────────────────────────────────────────────────────

    async def _update_profile_async(self, turn_text: str) -> None:
        """
        Ask GPT to refine the user profile based on the latest turn.

        Runs fire-and-forget from commit_turn().  Uses a lock so that if
        two turns complete rapidly, the second update waits for the first.
        """
        async with self._update_lock:
            if self._openai_client is None:
                self._openai_client = AsyncOpenAI(api_key=self._api_key)

            user_message = (
                f"CURRENT PROFILE:\n{self._profile or '(empty — no prior info)'}"
                f"\n\nNEW CONVERSATION TURN:\n{turn_text}"
            )

            try:
                response = await self._openai_client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": self._update_prompt},
                        {"role": "user", "content": user_message},
                    ],
                    max_tokens=300,
                    temperature=0.2,
                    timeout=15.0,
                )
                new_profile = response.choices[0].message.content.strip()

                if new_profile:
                    self._profile = new_profile
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(
                        None, write_profile, self._profile_file, self._profile
                    )
                    log.info(
                        "{} | chars={}", LogEvent.MEMORY_SUMMARIZE, len(self._profile)
                    )

            except Exception as exc:
                log.error(
                    "{} | {} | {}",
                    LogEvent.MEMORY_WRITE,
                    type(exc).__name__,
                    exc,
                )
