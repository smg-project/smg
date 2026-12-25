"""Real OpenAI Python SDK test for native gRPC Realtime transcription.

Manual / harness-driven tests: skipped in CI unless ``SMG_REALTIME_WS_URL`` is
set (for example against the ignored ``serve_native_realtime_sdk_fixture`` test
in ``model_gateway/integration/tests/grpc/realtime_ws_test.rs``), until #14053
wires them into a CI lane.
"""

from __future__ import annotations

import asyncio
import base64
import math
import os
import struct

import pytest

MODEL = os.environ.get("SMG_REALTIME_MODEL", "Qwen/Qwen3-ASR-1.7B")
WS_BASE = os.environ.get("SMG_REALTIME_WS_URL", "")
API_KEY = os.environ.get("SMG_REALTIME_API_KEY", "test-sdk-key")
RECV_TIMEOUT_S = 10.0


def _sine_pcm16(samples: int, sample_rate: int) -> bytes:
    return b"".join(
        struct.pack("<h", int(math.sin(2.0 * math.pi * 440.0 * i / sample_rate) * 12000))
        for i in range(samples)
    )


def _client():
    openai = pytest.importorskip("openai")
    base = WS_BASE.rstrip("/")
    http_base = base.replace("wss://", "https://", 1).replace("ws://", "http://", 1)
    return openai.AsyncOpenAI(
        api_key=API_KEY,
        base_url=http_base,
        websocket_base_url=base,
    )


async def _recv_until(conn, target_type: str) -> dict:
    seen: list[str] = []
    while True:
        ev = await asyncio.wait_for(conn.recv(), timeout=RECV_TIMEOUT_S)
        data = ev.model_dump()
        etype = data.get("type", "")
        seen.append(etype)
        if etype == target_type:
            return data
        if etype == "error":
            raise AssertionError(f"unexpected error event: {data}")
        if etype == "conversation.item.input_audio_transcription.delta":
            assert data.get("delta") != "DO_NOT_EMIT", f"provisional leaked: {data}"


@pytest.mark.gpu(0)
@pytest.mark.skipif(not WS_BASE, reason="SMG_REALTIME_WS_URL not set")
def test_sdk_eager_model_24k_round_trip() -> None:
    async def _run() -> None:
        client = _client()
        pcm = _sine_pcm16(960, 24_000)
        async with client.realtime.connect(model=MODEL) as conn:
            created = await _recv_until(conn, "session.created")
            assert created["session"]["type"] == "transcription"
            assert created["session"]["id"].startswith("sess_")
            await conn.input_audio_buffer.append(audio=base64.b64encode(pcm).decode())
            await conn.input_audio_buffer.commit()
            committed = await _recv_until(conn, "input_audio_buffer.committed")
            completed = await _recv_until(
                conn, "conversation.item.input_audio_transcription.completed"
            )
            assert completed["item_id"] == committed["item_id"]
            assert completed["transcript"].strip()

    asyncio.run(_run())


@pytest.mark.gpu(0)
@pytest.mark.skipif(not WS_BASE, reason="SMG_REALTIME_WS_URL not set")
def test_sdk_deferred_intent_multiturn_clear_and_16k() -> None:
    async def _run() -> None:
        client = _client()
        pcm_16k = _sine_pcm16(640, 16_000)
        async with client.realtime.connect(extra_query={"intent": "transcription"}) as conn:
            created = await _recv_until(conn, "session.created")
            assert created["session"]["type"] == "transcription"
            await conn.session.update(
                session={
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 16000},
                            "transcription": {"model": MODEL, "language": "en"},
                            "turn_detection": None,
                        }
                    },
                }  # type: ignore[arg-type]
            )
            updated = await _recv_until(conn, "session.updated")
            assert updated["session"]["audio"]["input"]["format"]["rate"] == 16000

            await conn.input_audio_buffer.append(audio=base64.b64encode(pcm_16k).decode())
            await conn.input_audio_buffer.clear()
            await _recv_until(conn, "input_audio_buffer.cleared")

            await conn.input_audio_buffer.append(audio=base64.b64encode(pcm_16k).decode())
            await conn.input_audio_buffer.commit()
            c1 = await _recv_until(conn, "input_audio_buffer.committed")
            done1 = await _recv_until(conn, "conversation.item.input_audio_transcription.completed")
            assert done1["item_id"] == c1["item_id"]

            await conn.input_audio_buffer.append(audio=base64.b64encode(pcm_16k).decode())
            await conn.input_audio_buffer.commit()
            c2 = await _recv_until(conn, "input_audio_buffer.committed")
            assert c2.get("previous_item_id") == c1["item_id"]
            done2 = await _recv_until(conn, "conversation.item.input_audio_transcription.completed")
            assert done2["item_id"] == c2["item_id"]

    asyncio.run(_run())
