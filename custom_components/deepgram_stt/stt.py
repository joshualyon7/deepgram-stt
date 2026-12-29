"""Deepgram Speech-to-Text platform."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable
import contextlib
import logging

from deepgram import AsyncDeepgramClient
from deepgram.core.events import EventType

from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
    SpeechToTextEntity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import (
    AUDIO_IDLE_TIMEOUT,
    CONF_API_KEY,
    CONF_LANGUAGE,
    CONF_MODEL,
    DEFAULT_ENCODING,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    DEFAULT_SAMPLE_RATE,
    TRANSCRIPT_TIMEOUT,
)

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Deepgram STT from config entry."""
    async_add_entities([DeepgramSTTEntity(config_entry)])


class DeepgramSTTEntity(SpeechToTextEntity):
    """Deepgram Speech-to-Text entity."""

    def __init__(self, config_entry: ConfigEntry) -> None:
        """Initialize Deepgram STT."""
        self._attr_name = "Deepgram STT"
        self._attr_unique_id = "deepgram_stt"
        self._api_key = config_entry.data.get(CONF_API_KEY)
        self._model = config_entry.data.get(CONF_MODEL, DEFAULT_MODEL)
        self._language = config_entry.data.get(CONF_LANGUAGE, DEFAULT_LANGUAGE)
        self.config_entry = config_entry
        self._attr_device_info = None  # No physical device for cloud API
        self._client: AsyncDeepgramClient | None = None

    @property
    def api_key(self) -> str:
        """Return configured API key."""
        return self._api_key

    @property
    def model(self) -> str:
        """Return configured model."""
        return self._model

    @property
    def language(self) -> str:
        """Return configured language."""
        return self._language

    @property
    def supported_languages(self) -> list[str]:
        """Return supported languages."""
        return ["pl", "en", "de", "es", "fr", "it", "nl", "pt"]

    @property
    def supported_formats(self) -> list[AudioFormats]:
        """Return supported audio formats."""
        return [AudioFormats.WAV]

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        """Return supported audio codecs."""
        return [AudioCodecs.PCM]

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        """Return supported bit rates."""
        return [AudioBitRates.BITRATE_16]

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        """Return supported sample rates."""
        return [AudioSampleRates.SAMPLERATE_16000]

    @property
    def supported_channels(self) -> list[AudioChannels]:
        """Return supported audio channels."""
        return [AudioChannels.CHANNEL_MONO]

    async def async_process_audio_stream(
        self, metadata: SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> SpeechResult:
        """Process audio stream with Deepgram."""
        if not self._api_key:
            _LOGGER.error("Deepgram API key not configured")
            return SpeechResult("", SpeechResultState.ERROR)

        language = metadata.language or self._language

        try:
            if self._client is None:
                self._client = AsyncDeepgramClient(api_key=self._api_key)
            client = self._client

            final_segments: list[str] = []
            latest_interim = ""
            error_occurred = False
            close_sent = False
            done_event = asyncio.Event()
            messages_received = 0
            metadata_duration: float | None = None
            chunk_count = 0
            total_bytes = 0

            async def on_message(message, **kwargs):
                nonlocal latest_interim, error_occurred, messages_received, metadata_duration
                messages_received += 1

                msg_type = getattr(message, "type", type(message).__name__)
                if msg_type == "Error":
                    desc = getattr(message, "description", None) or getattr(
                        message, "message", str(message)
                    )
                    code = getattr(message, "code", None)
                    _LOGGER.error("Deepgram error message (code=%s): %s", code, desc)
                    error_occurred = True
                    done_event.set()
                    return

                if msg_type == "Metadata":
                    metadata_duration = getattr(message, "duration", None)
                    _LOGGER.debug(
                        "Deepgram Metadata received (duration=%s, channels=%s)",
                        metadata_duration,
                        getattr(message, "channels", None),
                    )
                    if close_sent:
                        done_event.set()
                    return

                if not hasattr(message, "channel"):
                    _LOGGER.debug("Ignoring Deepgram message type=%s", msg_type)
                    return

                alternatives = getattr(message.channel, "alternatives", None)
                if alternatives is None:
                    # UtteranceEnd / SpeechStarted have channel: list[int]
                    return

                is_final_msg = bool(getattr(message, "is_final", False))
                from_finalize = bool(getattr(message, "from_finalize", False))

                if alternatives:
                    sentence = (alternatives[0].transcript or "").strip()
                    if sentence:
                        if is_final_msg:
                            final_segments.append(sentence)
                            latest_interim = ""
                            _LOGGER.debug("Final transcript segment: %s", sentence)
                        else:
                            latest_interim = sentence
                            _LOGGER.debug("Interim transcript: %s", sentence)
                    elif close_sent and is_final_msg:
                        _LOGGER.debug("Empty final transcript after CloseStream")

                if close_sent and from_finalize:
                    done_event.set()

            async def on_error(error, **kwargs):
                nonlocal error_occurred
                _LOGGER.error("Deepgram error: %s", error)
                error_occurred = True
                done_event.set()

            async with client.listen.v1.connect(
                model=self._model,
                language=language,
                encoding=DEFAULT_ENCODING,
                sample_rate=DEFAULT_SAMPLE_RATE,
                channels=1,
                interim_results="true",
            ) as dg_connection:
                dg_connection.on(EventType.MESSAGE, on_message)
                dg_connection.on(EventType.ERROR, on_error)

                listen_task = asyncio.create_task(dg_connection.start_listening())
                _LOGGER.debug("Deepgram connection started, listening task created")

                try:
                    stream_iter = aiter(stream)
                    while not error_occurred and not listen_task.done():
                        try:
                            chunk = await asyncio.wait_for(
                                anext(stream_iter), timeout=AUDIO_IDLE_TIMEOUT
                            )
                        except StopAsyncIteration:
                            break
                        except TimeoutError:
                            _LOGGER.warning(
                                "Audio stream idle for %.1fs after %d chunks (%d bytes); finalizing",
                                AUDIO_IDLE_TIMEOUT,
                                chunk_count,
                                total_bytes,
                            )
                            break

                        total_bytes += len(chunk)
                        chunk_count += 1
                        await dg_connection.send_media(chunk)

                    _LOGGER.debug(
                        "Audio streaming complete: %d chunks, %d bytes total",
                        chunk_count,
                        total_bytes,
                    )

                    close_sent = True
                    if total_bytes > 0 and not error_occurred and not listen_task.done():
                        await dg_connection.send_close_stream()
                        _LOGGER.debug("Sent CloseStream signal to Deepgram")

                        # Wait until Deepgram sends from_finalize/Metadata, closes the socket,
                        # errors, or TRANSCRIPT_TIMEOUT elapses.
                        wait_done = asyncio.create_task(done_event.wait())
                        pending = set()
                        try:
                            _, pending = await asyncio.wait(
                                {wait_done, listen_task},
                                timeout=TRANSCRIPT_TIMEOUT,
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if wait_done in pending and not listen_task.done():
                                _LOGGER.warning(
                                    "Timeout waiting for final transcript after CloseStream"
                                )
                        finally:
                            if not wait_done.done():
                                wait_done.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await wait_done
                except Exception as e:  # noqa: BLE001
                    _LOGGER.error("Error streaming audio: %s", e)
                    return SpeechResult("", SpeechResultState.ERROR)
                finally:
                    if not listen_task.done():
                        listen_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await listen_task

            if error_occurred and not final_segments and not latest_interim:
                return SpeechResult("", SpeechResultState.ERROR)

            parts = list(final_segments)
            if latest_interim:
                parts.append(latest_interim)
            result_text = " ".join(parts).strip()

            if not result_text:
                _LOGGER.warning(
                    "No transcript received (chunks=%d, bytes=%d, msgs=%d, duration=%s, language=%s, model=%s)",
                    chunk_count,
                    total_bytes,
                    messages_received,
                    metadata_duration,
                    language,
                    self._model,
                )
                return SpeechResult("", SpeechResultState.ERROR)

            _LOGGER.debug("Transcription result: %s", result_text)
            return SpeechResult(result_text, SpeechResultState.SUCCESS)

        except Exception as e:  # noqa: BLE001
            _LOGGER.error("Deepgram transcription failed: %s", e)
            return SpeechResult("", SpeechResultState.ERROR)
