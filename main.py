"""
Realtime AI Voice Agent – entry point.

Orchestrates five concurrent asyncio tasks:
  1. task_audio_capture  – reads mic, applies VAD, feeds audio_queue;
                           on speech-start triggers a parallel vision refresh
  2. task_gpt_sender     – drains audio_queue, detects silence, commits + requests
  3. task_gpt_receiver   – reads WebSocket events, routes audio/text deltas
  4. task_audio_player   – drains playback_queue, plays TTS chunks (continuous stream)
  5. task_camera         – runs the full VisionService pipeline on interval;
                           triggers proactive responses on noteworthy observations

All tasks share AgentContext and communicate via asyncio queues.
Press Ctrl+C for a graceful shutdown.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from config.settings import settings
from config.constants import (
    EVT_RESPONSE_AUDIO_DELTA,
    EVT_RESPONSE_AUDIO_TRANSCRIPT_DELTA,
    EVT_RESPONSE_DONE,
    EVT_ERROR,
    MIN_SPEECH_FRAMES,
    SPEECH_MIN_RMS,
)
from core.enums import AgentState, AudioState, LogEvent
from core.exceptions import (
    RealtimeAgentError,
    WebSocketConnectionError,
    WebSocketReceiveError,
    VADError,
)

from audio.input_stream import AudioStream
from audio.output_player import AudioPlayer
from audio.vad import VADProcessor
from vision.camera import CameraCapture
from vision.motion_detector import MotionDetector
from vision.vision_service import VisionService, VisionResult
from agents.memory_agent import MemoryAgent
from agents.decision_agent import DecisionAgent
from gpt.realtime_client import GPTRealtimeClient
from utils.logger import setup_logger, get_logger

log = get_logger(__name__)


# ── Shared state container ───────────────────────────────────────────────────

@dataclass
class AgentContext:
    """
    Single shared-state object passed to all tasks.

    Using a dataclass keeps the code testable and makes dependencies explicit.
    """
    audio_stream: AudioStream
    audio_player: AudioPlayer
    vad: VADProcessor
    vision_service: VisionService
    memory_agent: MemoryAgent
    decision_agent: DecisionAgent
    gpt: GPTRealtimeClient

    # Inter-task communication
    audio_queue: asyncio.Queue = field(default_factory=asyncio.Queue)

    # Volatile state (mutated by tasks)
    agent_state: AgentState = AgentState.IDLE
    audio_state: AudioState = AudioState.SILENCE
    last_speech_time: float = field(default_factory=time.monotonic)
    is_speaking: bool = False

    # Last vision result produced by task_camera / refresh_now
    latest_vision: Optional[VisionResult] = None

    # In-flight vision refresh task started when speech begins.
    # _commit_and_request awaits this (with timeout) to get the freshest frame.
    vision_refresh_task: Optional[asyncio.Task] = None

    # Counts VAD-confirmed speech frames in the current utterance.
    # Commit is suppressed if this stays below MIN_SPEECH_FRAMES.
    speech_frame_count: int = 0

    # Proactive response throttling
    last_proactive_time: float = 0.0
    last_proactive_hash: int = 0

    # Prevents two tasks from calling _handle_reconnect concurrently
    reconnect_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    # Shutdown flag – set True to stop all tasks
    shutdown: bool = False


# ── Task 1: audio capture + VAD ──────────────────────────────────────────────

async def task_audio_capture(ctx: AgentContext) -> None:
    """
    Continuously read microphone chunks, apply VAD, and push speech frames
    onto ctx.audio_queue.

    On speech-start, triggers a parallel vision refresh so the description
    is ready (or fresher) by the time the user finishes speaking.
    """
    log.info("{}", LogEvent.AUDIO_STREAM_START)

    while not ctx.shutdown:
        try:
            chunk = await ctx.audio_stream.read()
        except Exception as exc:
            log.error("Audio read error: {}", exc)
            await asyncio.sleep(0.05)
            continue

        # Mute mic while TTS is playing — covers both windows:
        # • SPEAKING: server is still sending audio deltas
        # • is_playing: local PCM buffer still draining after response.done
        # Without this, the mic picks up the speaker output and the echo
        # triggers _commit_and_request, causing an infinite question loop.
        if ctx.agent_state == AgentState.SPEAKING or ctx.audio_player.is_playing:
            continue

        try:
            speech = ctx.vad.is_speech(chunk)
        except VADError as exc:
            log.debug("VAD skip: {}", exc)
            continue

        if speech:
            # Secondary energy gate: VAD detects speech-like frequency patterns
            # but keyboard clicks / desk taps also pass VAD level 3.
            # RMS energy filters those out — clicks have a sharp impulse but
            # low sustained energy, while real speech has higher RMS.
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            if rms < SPEECH_MIN_RMS:
                log.debug("VAD=speech but RMS={:.4f} < threshold — treating as noise", rms)
                continue

            if not ctx.is_speaking:
                log.info("{}", LogEvent.AUDIO_SPEECH_DETECTED)
                ctx.is_speaking = True
                ctx.audio_state = AudioState.SPEECH
                ctx.speech_frame_count = 0  # reset counter for new utterance

                # Barge-in only while the agent is generating but not yet
                # speaking (PROCESSING). No echo risk at this point.
                if ctx.agent_state == AgentState.PROCESSING:
                    log.info("{}", LogEvent.GPT_BARGE_IN)
                    ctx.audio_player.clear()
                    try:
                        await ctx.gpt.cancel_response()
                    except RealtimeAgentError:
                        pass

                ctx.agent_state = AgentState.LISTENING
                # Refresh vision in parallel while user speaks.
                # Store the task so _commit_and_request can await it.
                ctx.vision_refresh_task = asyncio.ensure_future(
                    _refresh_vision_async(ctx)
                )
            ctx.last_speech_time = time.monotonic()
            ctx.speech_frame_count += 1
            await ctx.audio_queue.put(chunk)
        else:
            if ctx.is_speaking:
                elapsed = time.monotonic() - ctx.last_speech_time
                if elapsed < settings.silence_timeout_sec:
                    await ctx.audio_queue.put(chunk)


# ── Task 2: GPT sender ────────────────────────────────────────────────────────

async def task_gpt_sender(ctx: AgentContext) -> None:
    """
    Drain the audio queue and send chunks to the API.  When silence is
    detected, commit the buffer and dispatch a response request.
    """
    while not ctx.shutdown:
        try:
            chunk = await asyncio.wait_for(ctx.audio_queue.get(), timeout=0.1)
        except asyncio.TimeoutError:
            if ctx.is_speaking:
                elapsed = time.monotonic() - ctx.last_speech_time
                if elapsed >= settings.silence_timeout_sec:
                    await _commit_and_request(ctx)
            continue
        except Exception as exc:
            log.error("Sender queue error: {}", exc)
            await asyncio.sleep(0.1)
            continue

        try:
            await ctx.gpt.send_audio_chunk(chunk)
        except RealtimeAgentError as exc:
            log.error("Failed to send audio chunk: {}", exc)
            await _handle_reconnect(ctx)


async def _commit_and_request(ctx: AgentContext) -> None:
    """
    Commit the audio buffer and dispatch a response.

    Vision description is taken from ctx.latest_vision which was pre-computed
    by task_camera (or refreshed in parallel when speech started).
    No extra API call is made here — zero additional latency.
    """
    # Discard utterances that are too short — these are VAD false-positives
    # (background noise spikes, not real speech). Committing them causes GPT
    # to generate a response to silence, creating a question-asking loop.
    if ctx.speech_frame_count < MIN_SPEECH_FRAMES:
        log.debug(
            "Utterance too short ({} frames < {}) – discarding",
            ctx.speech_frame_count,
            MIN_SPEECH_FRAMES,
        )
        ctx.is_speaking = False
        ctx.speech_frame_count = 0
        ctx.audio_state = AudioState.SILENCE
        while not ctx.audio_queue.empty():
            try:
                ctx.audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        try:
            await ctx.gpt.clear_audio_buffer()
        except RealtimeAgentError:
            pass
        return

    ctx.speech_frame_count = 0
    ctx.is_speaking = False
    ctx.audio_state = AudioState.COMMITTED

    log.info("{}", LogEvent.AUDIO_SILENCE_DETECTED)

    # Guard: if a previous response is still generating (rapid back-to-back
    # speech before agent started speaking), cancel it to avoid the
    # 'conversation_already_has_active_response' API error.
    # We never reach here during SPEAKING because mic is muted in that state.
    if ctx.agent_state == AgentState.PROCESSING:
        log.info("{} | reason=active_response_on_commit", LogEvent.GPT_BARGE_IN)
        ctx.audio_player.clear()
        try:
            await ctx.gpt.cancel_response()
            await asyncio.sleep(0.05)
        except RealtimeAgentError:
            pass

    ctx.agent_state = AgentState.PROCESSING

    try:
        await ctx.gpt.commit_audio()
    except RealtimeAgentError as exc:
        log.error("Audio commit failed: {}", exc)
        await _handle_reconnect(ctx)
        return

    # Wait for the vision refresh that was kicked off when speech started.
    # Give it up to 2 seconds — if it completes, we get a fresh frame;
    # if it times out, we fall back to the last cached result.
    if ctx.vision_refresh_task is not None and not ctx.vision_refresh_task.done():
        try:
            await asyncio.wait_for(asyncio.shield(ctx.vision_refresh_task), timeout=2.0)
        except asyncio.TimeoutError:
            log.debug("Vision refresh timed out — using cached result")
    ctx.vision_refresh_task = None

    # Use the freshest available vision description
    vision_description: Optional[str] = None
    if ctx.decision_agent.should_use_vision(ctx.latest_vision):
        vision_description = ctx.latest_vision.description  # type: ignore[union-attr]

    instruction = ctx.decision_agent.build_instruction(
        memory_context=ctx.memory_agent.get_context(),
        vision_description=vision_description,
    )

    try:
        await ctx.gpt.request_response(instruction=instruction)
    except RealtimeAgentError as exc:
        log.error("Response request failed: {}", exc)
        await _handle_reconnect(ctx)


# ── Task 3: GPT receiver ──────────────────────────────────────────────────────

async def task_gpt_receiver(ctx: AgentContext) -> None:
    """
    Continuously receive ALL WebSocket events and route them:
      • audio delta  → AudioPlayer queue
      • text delta   → MemoryAgent + stdout
      • response.done → commit turn in MemoryAgent, reset state
    """
    while not ctx.shutdown:
        try:
            event = await ctx.gpt.receive()
        except WebSocketReceiveError as exc:
            log.error("Receive error: {}", exc)
            await _handle_reconnect(ctx)
            continue

        event_type: str = event.get("type", "")

        if event_type == EVT_RESPONSE_AUDIO_DELTA:
            delta = event.get("delta", "")
            if delta:
                ctx.agent_state = AgentState.SPEAKING
                ctx.audio_player.enqueue(delta)

        elif event_type == EVT_RESPONSE_AUDIO_TRANSCRIPT_DELTA:
            delta = event.get("delta", "")
            if delta:
                ctx.memory_agent.append_delta(delta)
                print(delta, end="", flush=True)

        elif event_type == EVT_RESPONSE_DONE:
            print()
            full_text = ctx.memory_agent.commit_turn()
            log.info("{} | chars={}", LogEvent.GPT_RESPONSE_DONE, len(full_text))
            ctx.agent_state = AgentState.IDLE
            ctx.audio_state = AudioState.SILENCE

            # Purge any audio that leaked into the queue while the agent was
            # speaking (echo from mic picking up speaker output).
            ctx.is_speaking = False
            while not ctx.audio_queue.empty():
                try:
                    ctx.audio_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            try:
                await ctx.gpt.clear_audio_buffer()
            except RealtimeAgentError:
                pass

        elif event_type == EVT_ERROR:
            log.error("API error event received: {}", event)


# ── Task 4: audio player ──────────────────────────────────────────────────────

async def task_audio_player(ctx: AgentContext) -> None:
    """Run the continuous AudioPlayer stream."""
    await ctx.audio_player.run()


# ── Task 5: camera + vision pipeline ─────────────────────────────────────────

async def task_camera(ctx: AgentContext) -> None:
    """
    Periodically run the full VisionService pipeline:
      capture → motion detect → maybe describe → cache

    When motion is detected and the description is noteworthy AND the agent
    is idle, trigger an unsolicited proactive response.
    """
    while not ctx.shutdown:
        result = await ctx.vision_service.process_frame()

        if result is not None:
            ctx.latest_vision = result

            # Proactive response: only when agent is idle and not speaking
            if (
                settings.vision_proactive_enabled
                and result.is_noteworthy
                and result.description
                and ctx.agent_state == AgentState.IDLE
                and not ctx.is_speaking
            ):
                await _maybe_send_proactive(ctx, result)

        await asyncio.sleep(settings.frame_send_interval_sec)


# ── Proactive response helpers ────────────────────────────────────────────────

async def _maybe_send_proactive(
    ctx: AgentContext, result: VisionResult
) -> None:
    """
    Send a proactive observation response if throttle conditions are met.

    Throttle rules:
      1. Minimum interval between proactive responses.
      2. Same description hash as the last proactive → skip (avoid repetition).
    """
    now = time.monotonic()
    elapsed = now - ctx.last_proactive_time

    if elapsed < settings.vision_proactive_min_interval_sec:
        log.debug(
            "{} | reason=too_soon | elapsed={:.1f}s",
            LogEvent.VISION_PROACTIVE_SKIP,
            elapsed,
        )
        return

    desc_hash = hash(result.description)
    if desc_hash == ctx.last_proactive_hash:
        log.debug("{} | reason=same_as_last", LogEvent.VISION_PROACTIVE_SKIP)
        return

    ctx.last_proactive_time = now
    ctx.last_proactive_hash = desc_hash
    ctx.agent_state = AgentState.PROCESSING

    observation = ctx.decision_agent.build_proactive_prompt(result.description)  # type: ignore[arg-type]

    log.info("{} | desc_chars={}", LogEvent.VISION_PROACTIVE_TRIGGER, len(result.description or ""))

    try:
        await ctx.gpt.send_proactive_observation(observation)
    except RealtimeAgentError as exc:
        log.error("Proactive observation failed: {}", exc)
        ctx.agent_state = AgentState.IDLE
        await _handle_reconnect(ctx)


async def _refresh_vision_async(ctx: AgentContext) -> None:
    """
    Fire-and-forget vision refresh triggered when speech starts.

    Stores the result in ctx.latest_vision so it is ready when the user
    finishes speaking.  Errors are silently logged.
    """
    try:
        result = await ctx.vision_service.refresh_now()
        if result is not None:
            ctx.latest_vision = result
            log.debug("Vision refreshed on speech start | age=0s")
    except Exception as exc:
        log.warning("Vision refresh on speech start failed: {}", exc)


# ── Reconnection helper ───────────────────────────────────────────────────────

async def _handle_reconnect(ctx: AgentContext) -> None:
    """
    Attempt to reconnect the WebSocket; shut down on exhausted retries.

    Protected by a Lock so that if task_gpt_sender and task_gpt_receiver
    both detect a disconnect simultaneously, only one reconnect is executed;
    the other waits and then returns immediately because the connection is
    already restored.
    """
    if ctx.reconnect_lock.locked():
        # Another task is already reconnecting — just wait for it to finish
        async with ctx.reconnect_lock:
            return
    async with ctx.reconnect_lock:
        try:
            log.info("{}", LogEvent.GPT_RECONNECTING)
            await ctx.gpt.reconnect()
            ctx.agent_state = AgentState.IDLE
            ctx.is_speaking = False
        except WebSocketConnectionError as exc:
            log.error("{} | {}", LogEvent.GPT_RECONNECT_FAILED, exc)
            ctx.shutdown = True


# ── Main entry point ──────────────────────────────────────────────────────────

async def run() -> None:
    """Build the AgentContext and launch all tasks."""

    audio_stream = AudioStream(
        sample_rate=settings.sample_rate,
        chunk_size=settings.audio_chunk_size,
    )
    audio_player = AudioPlayer(sample_rate=settings.playback_sample_rate)
    vad = VADProcessor(level=settings.vad_level, sample_rate=settings.sample_rate)

    camera = CameraCapture(
        device_index=settings.camera_device_index,
        jpeg_quality=settings.camera_jpeg_quality,
        open_retries=settings.camera_open_retries,
    )
    motion_detector = MotionDetector(threshold=settings.vision_motion_threshold)
    vision_service = VisionService(
        camera=camera,
        motion_detector=motion_detector,
        api_key=settings.openai_api_key,
        prompts_dir=settings.prompts_dir,
        description_max_age_sec=settings.vision_description_max_age_sec,
        preview_path=settings.camera_preview_file,
    )

    memory_agent = MemoryAgent(
        profile_file=settings.profile_file,
        prompts_dir=settings.prompts_dir,
        api_key=settings.openai_api_key,
        model=settings.memory_model,
    )
    decision_agent = DecisionAgent(
        prompts_dir=settings.prompts_dir,
        vision_description_max_age_sec=settings.vision_description_max_age_sec,
    )
    gpt = GPTRealtimeClient(
        api_key=settings.openai_api_key,
        model=settings.realtime_model,
        system_prompt=decision_agent.system_prompt,
        input_sample_rate=settings.sample_rate,
        max_retries=settings.reconnect_max_retries,
        base_delay_sec=settings.reconnect_base_delay_sec,
    )

    await memory_agent.load()
    await gpt.connect()
    await audio_stream.start()

    ctx = AgentContext(
        audio_stream=audio_stream,
        audio_player=audio_player,
        vad=vad,
        vision_service=vision_service,
        memory_agent=memory_agent,
        decision_agent=decision_agent,
        gpt=gpt,
        last_speech_time=time.monotonic(),
    )

    log.info("{}", LogEvent.AGENT_START)
    print("Agent is ready. Start speaking...")

    tasks = [
        asyncio.create_task(task_audio_capture(ctx), name="audio_capture"),
        asyncio.create_task(task_gpt_sender(ctx),    name="gpt_sender"),
        asyncio.create_task(task_gpt_receiver(ctx),  name="gpt_receiver"),
        asyncio.create_task(task_audio_player(ctx),  name="audio_player"),
        asyncio.create_task(task_camera(ctx),        name="camera"),
    ]

    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        log.info("Tasks cancelled – shutting down")
    except Exception as exc:
        log.exception("Unhandled exception in task: {}", exc)
    finally:
        ctx.shutdown = True
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await audio_stream.stop()
        await gpt.disconnect()
        await vision_service.close()
        ctx.audio_player.enqueue_sentinel()
        log.info("{}", LogEvent.AGENT_STOP)
        print("\nAgent stopped.")


def main() -> None:
    """Configure logging and run the async agent."""
    setup_logger(
        log_level=settings.log_level,
        logs_dir=settings.logs_dir,
    )

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        loop.run_until_complete(run())
    except KeyboardInterrupt:
        log.info("KeyboardInterrupt received – stopping")
    finally:
        loop.close()


if __name__ == "__main__":
    main()
