"""
OpenAI Realtime API WebSocket client.

GPTRealtimeClient manages the full WebSocket lifecycle:
  • Connects with the correct auth headers and model parameter.
  • Configures the session (voice, audio format, system instructions).
  • Provides typed send methods: audio append, commit, response request.
  • Provides a receive() generator that yields parsed event dicts.
  • On disconnection, retries with exponential back-off (max N retries).
  • Logs every inbound/outbound event at DEBUG level and important events
    at INFO/ERROR.

This module has no direct dependency on the audio or agent modules – it
is a pure communication adapter.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator, Dict, List, Optional

import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

from config.constants import (
    WS_BASE_URL,
    WS_BETA_HEADER,
    CMD_SESSION_UPDATE,
    CMD_INPUT_AUDIO_APPEND,
    CMD_INPUT_AUDIO_COMMIT,
    CMD_INPUT_AUDIO_CLEAR,
    CMD_RESPONSE_CREATE,
    CMD_CONVERSATION_ITEM_CREATE,
    EVT_ERROR,
    EVT_RESPONSE_DONE,
)
from core.exceptions import WebSocketConnectionError, WebSocketSendError, WebSocketReceiveError
from core.enums import LogEvent
from utils.audio_utils import encode_audio_b64, resample_audio
from utils.logger import get_logger
import numpy as np

log = get_logger(__name__)


class GPTRealtimeClient:
    """
    Async client for the OpenAI Realtime WebSocket API.

    Args:
        api_key:          OpenAI API key.
        model:            Realtime model identifier.
        system_prompt:    System instructions sent in session.update.
        max_retries:      Number of reconnection attempts before giving up.
        base_delay_sec:   Initial back-off delay; doubles on each retry.
    """

    # The Realtime API always expects PCM16 at 24 kHz.
    _API_SAMPLE_RATE: int = 24000

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-realtime-preview",
        system_prompt: str = "",
        input_sample_rate: int = 16000,
        max_retries: int = 5,
        base_delay_sec: float = 1.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._system_prompt = system_prompt
        self._input_sample_rate = input_sample_rate
        self._max_retries = max_retries
        self._base_delay = base_delay_sec
        self._ws: Optional[websockets.WebSocketClientProtocol] = None

    # ── Connection management ────────────────────────────────────────────────

    async def connect(self) -> None:
        """
        Open the WebSocket connection with exponential back-off retries.

        Raises:
            WebSocketConnectionError: If all retries are exhausted.
        """
        url = f"{WS_BASE_URL}?model={self._model}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "OpenAI-Beta": WS_BETA_HEADER,
        }

        delay = self._base_delay
        for attempt in range(1, self._max_retries + 1):
            try:
                self._ws = await websockets.connect(url, extra_headers=headers)
                log.info(
                    "{} | model={} | attempt={}",
                    LogEvent.GPT_CONNECTED,
                    self._model,
                    attempt,
                )
                await self._configure_session()
                return
            except (WebSocketException, OSError) as exc:
                log.warning(
                    "{} | attempt={}/{} | delay={:.1f}s | error={}",
                    LogEvent.GPT_RECONNECTING,
                    attempt,
                    self._max_retries,
                    delay,
                    exc,
                )
                if attempt == self._max_retries:
                    break
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30.0)

        raise WebSocketConnectionError(
            f"Could not connect to OpenAI Realtime API after {self._max_retries} attempts"
        )

    async def disconnect(self) -> None:
        """Gracefully close the WebSocket connection."""
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception as exc:
                log.warning("Error during WebSocket close: {}", exc)
            finally:
                self._ws = None
                log.info("{}", LogEvent.GPT_DISCONNECTED)

    async def reconnect(self) -> None:
        """Disconnect and reconnect (used after unexpected disconnection)."""
        log.info("{}", LogEvent.GPT_RECONNECTING)
        await self.disconnect()
        await self.connect()

    # ── Send operations ──────────────────────────────────────────────────────

    async def send_audio_chunk(self, audio: np.ndarray) -> None:
        """
        Encode a float32 audio chunk and append it to the input audio buffer.

        Resamples from the capture sample rate to the API's required 24 kHz
        before encoding.  The Realtime API always interprets PCM16 as 24 kHz
        regardless of the capture rate, so skipping this step causes the model
        to hear the audio at the wrong pitch/speed and produce wrong transcripts.

        Args:
            audio: 1-D float32 numpy array of microphone audio.

        Raises:
            WebSocketSendError: If the send fails.
        """
        if self._input_sample_rate != self._API_SAMPLE_RATE:
            audio = resample_audio(audio, self._input_sample_rate, self._API_SAMPLE_RATE)
        b64 = encode_audio_b64(audio)
        await self._send({
            "type": CMD_INPUT_AUDIO_APPEND,
            "audio": b64,
        })
        log.debug("{} | samples={}", LogEvent.GPT_SEND_AUDIO, len(audio))

    async def commit_audio(self) -> None:
        """
        Signal to the API that the current audio buffer is complete and
        ready for processing.

        Raises:
            WebSocketSendError: If the send fails.
        """
        await self._send({"type": CMD_INPUT_AUDIO_COMMIT})
        log.info("{}", LogEvent.GPT_SEND_COMMIT)

    async def clear_audio_buffer(self) -> None:
        """Discard the current audio buffer (e.g. on VAD false-start)."""
        await self._send({"type": CMD_INPUT_AUDIO_CLEAR})

    async def cancel_response(self) -> None:
        """
        Cancel the currently active response (barge-in support).

        Safe to call even when no response is active – the API ignores it.

        Raises:
            WebSocketSendError: If the send fails.
        """
        await self._send({"type": "response.cancel"})
        log.info("{}", LogEvent.GPT_BARGE_IN)

    async def send_proactive_observation(
        self,
        observation_text: str,
        modalities: Optional[List[str]] = None,
    ) -> None:
        """
        Inject a proactive (unsolicited) observation as a user message and
        immediately request a response.

        Used when the VisionService detects something noteworthy in the camera
        feed while the user is not speaking.

        The observation is framed as a user message so it appears naturally
        in the conversation history and can be referenced in future turns.

        Args:
            observation_text: Text to inject (built by DecisionAgent).
            modalities:       Response modalities (default: ["text", "audio"]).

        Raises:
            WebSocketSendError: If either send fails.
        """
        if modalities is None:
            modalities = ["text", "audio"]

        # Step 1: create the conversation item
        await self._send({
            "type": CMD_CONVERSATION_ITEM_CREATE,
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": observation_text}],
            },
        })

        # Step 2: request a response
        await self._send({
            "type": CMD_RESPONSE_CREATE,
            "response": {
                "modalities": modalities,
                "instructions": self._system_prompt,
            },
        })

        log.info(
            "{} | proactive=True | chars={}",
            LogEvent.GPT_REQUEST_RESPONSE,
            len(observation_text),
        )

    async def request_response(
        self,
        instruction: str,
        modalities: Optional[List[str]] = None,
    ) -> None:
        """
        Ask the API to generate a response.

        Vision context is already embedded inside ``instruction`` by
        DecisionAgent.build_instruction() — do not pass it separately.

        Args:
            instruction: Full instruction string (memory context + optional vision).
            modalities:  Response modalities (default: ["text", "audio"]).

        Raises:
            WebSocketSendError: If the send fails.
        """
        if modalities is None:
            modalities = ["text", "audio"]

        # Do NOT include "input" here — that would replace the conversation
        # history (including the committed audio item) with a new isolated
        # context, causing the model to respond to the instruction text instead
        # of the audio the user actually spoke.  Pass context via "instructions"
        # only; the committed audio turn is already in conversation history.
        full_instructions = self._system_prompt
        if instruction:
            full_instructions = f"{self._system_prompt}\n\n{instruction}"

        payload: Dict[str, Any] = {
            "type": CMD_RESPONSE_CREATE,
            "response": {
                "modalities": modalities,
                "instructions": full_instructions,
            },
        }

        await self._send(payload)
        log.info("{} | modalities={}", LogEvent.GPT_REQUEST_RESPONSE, modalities)

    # ── Receive ──────────────────────────────────────────────────────────────

    async def receive(self) -> Dict[str, Any]:
        """
        Wait for and return the next event dict from the WebSocket.

        Raises:
            WebSocketReceiveError: On connection loss or malformed JSON.
        """
        if self._ws is None:
            raise WebSocketReceiveError("WebSocket is not connected")

        try:
            raw = await self._ws.recv()
            msg: Dict[str, Any] = json.loads(raw)
            log.debug(
                "{} | type={}", LogEvent.GPT_RECEIVE_MSG, msg.get("type", "?")
            )
            if msg.get("type") == EVT_ERROR:
                log.error("API error event: {}", msg)
            return msg
        except ConnectionClosed as exc:
            raise WebSocketReceiveError(
                f"WebSocket connection closed unexpectedly: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise WebSocketReceiveError(
                f"Could not parse API message as JSON: {exc}"
            ) from exc

    async def receive_until_done(self) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Async generator that yields events until ``response.done`` is received.

        Usage::

            async for event in client.receive_until_done():
                handle(event)
        """
        while True:
            try:
                event = await self.receive()
            except WebSocketReceiveError as exc:
                log.error("Receive error during response stream: {}", exc)
                break

            yield event

            if event.get("type") == EVT_RESPONSE_DONE:
                log.info("{}", LogEvent.GPT_RESPONSE_DONE)
                break

    # ── Internal ─────────────────────────────────────────────────────────────

    async def _send(self, payload: Dict[str, Any]) -> None:
        """Serialize and send a payload; raise WebSocketSendError on failure."""
        if self._ws is None:
            raise WebSocketSendError("WebSocket is not connected – call connect() first")

        try:
            await self._ws.send(json.dumps(payload))
        except ConnectionClosed as exc:
            raise WebSocketSendError(
                f"Cannot send – WebSocket is closed: {exc}"
            ) from exc
        except WebSocketException as exc:
            raise WebSocketSendError(f"WebSocket send error: {exc}") from exc

    async def _configure_session(self) -> None:
        """
        Send a session.update event to configure voice, audio format, and
        system instructions after the connection is established.
        """
        await self._send({
            "type": CMD_SESSION_UPDATE,
            "session": {
                "modalities": ["text", "audio"],
                "instructions": self._system_prompt,
                "voice": "alloy",
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "input_audio_transcription": {"model": "whisper-1"},
                "turn_detection": None,   # manual VAD – we control commits
            },
        })
        log.info("Session configured | voice=alloy | manual_vad=true")
