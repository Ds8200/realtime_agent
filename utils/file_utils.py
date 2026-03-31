"""
File I/O helpers for prompts and conversation memory.

All file operations are intentionally synchronous and thin so they can be
called from both sync and async contexts (wrap with
asyncio.to_thread() if needed inside async code).
"""

from __future__ import annotations

from pathlib import Path

from core.exceptions import MemoryPersistenceError, PromptLoadError


def read_prompt(prompts_dir: Path, filename: str) -> str:
    """
    Load a prompt text file and return its contents as a stripped string.

    Args:
        prompts_dir: Absolute path to the prompts directory.
        filename:    Name of the prompt file (e.g. ``"system_prompt.txt"``).

    Returns:
        Prompt text with leading/trailing whitespace removed.

    Raises:
        PromptLoadError: If the file does not exist or cannot be read.
    """
    path = Path(prompts_dir) / filename
    if not path.exists():
        raise PromptLoadError(f"Prompt file not found: {path}")
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise PromptLoadError(f"Cannot read prompt file {path}: {exc}") from exc


def read_profile(profile_file: Path) -> str:
    """
    Read the user profile from disk.

    Returns an empty string if the file does not exist yet (first run).

    Raises:
        MemoryPersistenceError: If the file exists but cannot be read.
    """
    if not profile_file.exists():
        return ""
    try:
        return profile_file.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise MemoryPersistenceError(
            f"Cannot read profile file {profile_file}: {exc}"
        ) from exc


def write_profile(profile_file: Path, content: str) -> None:
    """
    Overwrite the user profile file with new content.

    Args:
        profile_file: Absolute path to ``memory/user_profile.txt``.
        content:      The full updated profile text.

    Raises:
        MemoryPersistenceError: If the write fails.
    """
    try:
        profile_file.parent.mkdir(parents=True, exist_ok=True)
        profile_file.write_text(content.strip(), encoding="utf-8")
    except OSError as exc:
        raise MemoryPersistenceError(
            f"Cannot write profile file {profile_file}: {exc}"
        ) from exc


