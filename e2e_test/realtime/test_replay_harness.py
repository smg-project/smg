"""Unit tests for the Realtime replay harness helpers (#14044).

Covers tag stripping, text normalization, WER/CER scoring, 20 ms PCM frame
slicing, percentile/distribution summaries, and resampling verification without
requiring a GPU worker or network access.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import replay_harness
from .replay_harness import (
    LoadedClip,
    OpenAISdkRealtimeDriver,
    SessionTrace,
    SglangRealtimeDriver,
    TurnTrace,
    VllmRealtimeDriver,
    _build_parser,
    _handle_reader_closed,
    _prepare_vllm_clip,
    _validate_clip_audio,
    compute_error_rate,
    load_pcm16_wav,
    normalize_text,
    percentile,
    resample_pcm16,
    run_suite,
    slice_pcm_frames,
    strip_asr_tags,
    summarize_distribution,
    summarize_sessions,
    verify_resampling,
    write_pcm16_wav,
)

MANIFEST_PATH = Path(__file__).parent / "replay_manifest.json"
FIXTURE_WAV = Path(__file__).parent / "fixtures" / "mary_had_lamb_16k.wav"


def test_strip_asr_tags_single_and_concatenated_segments():
    assert strip_asr_tags("language English<asr_text>Hello world.") == "Hello world."
    assert (
        strip_asr_tags(
            "language English<asr_text>First sentence.language English<asr_text>Second sentence."
        )
        == "First sentence. Second sentence."
    )
    assert (
        strip_asr_tags("language Chinese<asr_text>你好language Chinese<asr_text>世界") == "你好世界"
    )
    assert (
        strip_asr_tags(
            "language English<asr_text>I study language every day."
            "language English<asr_text>It helps."
        )
        == "I study language every day. It helps."
    )
    assert (
        strip_asr_tags(
            "language English<asr_text>I study language every day "
            "language English<asr_text>It helps."
        )
        == "I study language every day It helps."
    )
    assert strip_asr_tags("language None<asr_text>") == ""
    assert strip_asr_tags("language Malay<asr_text>Selamat pagi") == "Selamat pagi"
    assert strip_asr_tags("language Mandarin Chinese<asr_text>你好") == "你好"
    assert strip_asr_tags("foo.language English<asr_text>Bar") == "foo. Bar"
    assert (
        strip_asr_tags("I study language every day<asr_text>")
        == "I study language every day<asr_text>"
    )
    assert strip_asr_tags("plain text") == "plain text"


def test_normalize_text_wer_and_cer():
    assert normalize_text("Many people don't—think, 'yes'!", metric="wer") == (
        "many people dont think yes"
    )
    assert normalize_text("language English<asr_text>Hello, WORLD!", metric="wer") == "hello world"
    assert (
        normalize_text("这里几乎都是沙滩，游泳很安全。", metric="cer")
        == "这里几乎都是沙滩游泳很安全"
    )
    assert (
        normalize_text("执政党 (SWAPO) 也保持了多数席位。", metric="cer")
        == "执政党swapo也保持了多数席位"
    )
    with pytest.raises(ValueError, match="Unsupported metric"):
        normalize_text("hi", metric="bleu")


def test_compute_error_rate_wer_and_cer():
    exact = compute_error_rate(
        "Concord returned to its place.", "CONCORD RETURNED TO ITS PLACE", metric="wer"
    )
    assert exact["edits"] == 0
    assert exact["rate"] == 0.0

    sub = compute_error_rate("the cat sat", "the dog sat on", metric="wer")
    assert sub["substitutions"] == 1
    assert sub["insertions"] == 1
    assert sub["deletions"] == 0
    assert sub["edits"] == 2
    assert sub["rate"] == pytest.approx(2 / 3, abs=1e-6)

    cer = compute_error_rate("群島や湖では", "群島や海では", metric="cer")
    assert cer["edits"] == 1
    assert cer["ref_len"] == 6
    assert cer["rate"] == pytest.approx(1 / 6, abs=1e-6)

    empty_ok = compute_error_rate("", "language None<asr_text>", metric="wer")
    assert empty_ok["rate"] == 0.0
    empty_ins = compute_error_rate("", "uh", metric="wer")
    assert empty_ins["insertions"] == 1


def test_slice_pcm_frames_20ms_and_tail():
    pcm_16k = b"\x00\x01" * 1000  # 2000 bytes = 3 * 640 + 80 bytes
    frames = slice_pcm_frames(pcm_16k, 16000, frame_ms=20.0)
    assert [len(f) for f in frames] == [640, 640, 640, 80]
    assert b"".join(frames) == pcm_16k

    pcm_24k = b"\x02\x03" * 480  # exact 20 ms frame = 960 bytes
    frames_24k = slice_pcm_frames(pcm_24k, 24000, frame_ms=20.0)
    assert [len(f) for f in frames_24k] == [960]

    with pytest.raises(ValueError, match="even"):
        slice_pcm_frames(b"\x00\x01\x02", 16000)


def test_percentile_and_distribution():
    assert percentile([], 50) is None
    assert percentile([42.0], 99) == 42.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    summary = summarize_distribution([10.0, 20.0, 30.0])
    assert summary["n"] == 3
    assert summary["min"] == 10.0
    assert summary["p50"] == 20.0
    assert summary["max"] == 30.0
    assert summarize_distribution([])["n"] == 0


def test_wav_roundtrip_and_resampling(tmp_path: Path):
    scipy_signal = pytest.importorskip("scipy.signal")
    assert scipy_signal is not None
    pcm, sr = load_pcm16_wav(FIXTURE_WAV)
    assert sr == 16000
    assert len(pcm) == 128000 * 2

    out = tmp_path / "copy.wav"
    write_pcm16_wav(out, pcm, sr)
    pcm2, sr2 = load_pcm16_wav(out)
    assert (pcm2, sr2) == (pcm, sr)

    pcm_24k = resample_pcm16(pcm, 16000, 24000)
    assert len(pcm_24k) == 192000 * 2
    report = verify_resampling(pcm, pcm_24k, 16000, 24000)
    assert report["roundtrip_snr_db"] is not None
    assert report["roundtrip_snr_db"] > 40.0
    assert abs(report["duration_delta_ms"]) < 0.01


def test_manifest_schema_and_references():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    clips = {c["id"]: c for c in manifest["clips"]}
    assert len(clips) == len(manifest["clips"]), "duplicate clip id in manifest"
    assert "mary_8s" in clips
    for clip in manifest["clips"]:
        assert clip["license"], f"missing license on {clip['id']}"
        assert clip["sample_rate"] in (16000, 24000)
        assert clip["pcm_sha256"], f"missing pcm_sha256 on {clip['id']}"
        src = clip["source"]
        if src["kind"] in ("slice", "insert_silence", "resample_poly"):
            assert src["parent_id"] in clips
    for suite_name, cases in manifest["suites"].items():
        for case in cases:
            assert case["clips"], f"empty case {case['id']} in suite {suite_name}"
            for cid in case["clips"]:
                assert cid in clips, f"unknown clip {cid} in suite {suite_name}"


def test_cli_run_example_parses():
    args = _build_parser().parse_args(
        [
            "run",
            "--manifest",
            "e2e_test/realtime/replay_manifest.json",
            "--audio-dir",
            "/tmp/rt_audio",
            "--driver",
            "vllm",
            "--label",
            "vllm_direct",
            "--url",
            "ws://127.0.0.1:8000/v1/realtime?model=Qwen/Qwen3-ASR-1.7B",
            "--model",
            "Qwen/Qwen3-ASR-1.7B",
            "--output",
            "/tmp/vllm_direct.json",
        ]
    )
    assert args.label == "vllm_direct"
    assert args.driver == "vllm"


def _install_fake_websockets(monkeypatch: pytest.MonkeyPatch, connect_fn):
    ws_mod = types.ModuleType("websockets")
    ws_exc_mod = types.ModuleType("websockets.exceptions")

    class ConnectionClosed(Exception):
        def __init__(self, code: int = 1006, reason: str = "") -> None:
            super().__init__(f"{code}: {reason}")
            self.code = code
            self.reason = reason

    class InvalidStatus(Exception):
        def __init__(self, status_code: int = 400, body: bytes = b"") -> None:
            self.response = SimpleNamespace(status_code=status_code, body=body)

    ws_exc_mod.ConnectionClosed = ConnectionClosed  # type: ignore[attr-defined]
    ws_exc_mod.InvalidStatus = InvalidStatus  # type: ignore[attr-defined]
    ws_mod.exceptions = ws_exc_mod  # type: ignore[attr-defined]
    ws_mod.connect = connect_fn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "websockets", ws_mod)
    monkeypatch.setitem(sys.modules, "websockets.exceptions", ws_exc_mod)


class _FakeRawWs:
    """In-memory async WebSocket yielding queued JSON messages and optional EOF."""

    def __init__(self, on_send) -> None:
        self._on_send = on_send
        self.queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.sent: list[dict] = []
        self.close_code = 1000
        self.close_reason = ""

    async def __aenter__(self) -> _FakeRawWs:
        return self

    async def __aexit__(self, *_exc) -> None:
        return None

    async def send(self, payload: str) -> None:
        msg = json.loads(payload)
        self.sent.append(msg)
        await self._on_send(self, msg)

    async def close(self) -> None:
        await self.queue.put(None)

    def __aiter__(self) -> _FakeRawWs:
        return self

    async def __anext__(self) -> str:
        item = await self.queue.get()
        if item is None:
            raise StopAsyncIteration
        return item


def test_vllm_driver_resamples_24k_to_16k(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("scipy.signal")
    pcm_24k = (b"\x10\x00" + b"\xf0\xff") * 480  # 1920 bytes = 960 samples = 40 ms @ 24 kHz
    clip_24k = LoadedClip(
        clip_id="sample_24k",
        pcm=pcm_24k,
        sample_rate=24000,
        duration_s=0.04,
        language="en",
        metric="wer",
        reference_text="hello world",
    )
    expected_16k = resample_pcm16(pcm_24k, 24000, 16000)
    assert len(expected_16k) == 640 * 2  # 40 ms @ 16 kHz

    prepared, source_sr = _prepare_vllm_clip(clip_24k)
    assert source_sr == 24000
    assert prepared.sample_rate == 16000
    assert prepared.pcm == expected_16k
    assert prepared.reference_text == "hello world"
    assert prepared.metric == "wer"

    clip_16k = LoadedClip(
        clip_id="sample_16k",
        pcm=expected_16k,
        sample_rate=16000,
        duration_s=0.04,
        language="en",
        metric="wer",
        reference_text="hello world",
    )
    same_clip, same_source = _prepare_vllm_clip(clip_16k)
    assert same_clip is clip_16k
    assert same_source is None

    captured_ws: list[_FakeRawWs] = []

    async def _run() -> SessionTrace:
        async def on_send(ws: _FakeRawWs, msg: dict) -> None:
            if msg["type"] == "input_audio_buffer.commit" and msg.get("final"):
                await ws.queue.put(
                    json.dumps(
                        {
                            "type": "transcription.done",
                            "text": "language English<asr_text>hello world",
                        }
                    )
                )

        def connect(_url: str, **_kwargs) -> _FakeRawWs:
            ws = _FakeRawWs(on_send)
            ws.queue.put_nowait(json.dumps({"type": "session.created", "id": "sess-1"}))
            captured_ws.append(ws)
            return ws

        _install_fake_websockets(monkeypatch, connect)
        return await VllmRealtimeDriver().run_session(
            url="ws://127.0.0.1:8000/v1/realtime?model=m",
            headers={},
            model="m",
            clips=[clip_24k],
            case_id="case_24k",
            target_label="test",
            rep=0,
            warmup=False,
            frame_ms=20.0,
            speed=1000.0,
            recv_timeout_s=5.0,
        )

    trace = asyncio.run(_run())
    assert trace.status == "ok"
    assert trace.sample_rate == 16000
    assert len(trace.turns) == 1
    turn = trace.turns[0]
    assert turn.sample_rate == 16000
    assert turn.source_sample_rate == 24000
    assert turn.total_bytes == len(expected_16k)
    assert turn.accuracy is not None and turn.accuracy["rate"] == 0.0
    sent_pcm = b"".join(
        base64.b64decode(m["audio"])
        for m in captured_ws[0].sent
        if m["type"] == "input_audio_buffer.append"
    )
    assert sent_pcm == expected_16k


def _install_fake_openai_sdk(monkeypatch: pytest.MonkeyPatch, on_commit):
    openai_mod = types.ModuleType("openai")

    class _FakeConn:
        def __init__(self) -> None:
            self.queue: asyncio.Queue[dict | None] = asyncio.Queue()
            self.queue.put_nowait({"type": "session.created", "session": {"id": "s1"}})
            self.session = SimpleNamespace(update=self._session_update)
            self.input_audio_buffer = SimpleNamespace(
                append=self._append,
                commit=self._commit,
            )

        async def _session_update(self, **_kwargs) -> None:
            await self.queue.put({"type": "session.updated"})

        async def _append(self, **_kwargs) -> None:
            return None

        async def _commit(self) -> None:
            await on_commit(self)

        async def close(self) -> None:
            await self.queue.put(None)

        async def __aenter__(self) -> _FakeConn:
            return self

        async def __aexit__(self, *_exc) -> None:
            return None

        def __aiter__(self) -> _FakeConn:
            return self

        async def __anext__(self):
            item = await self.queue.get()
            if item is None:
                raise StopAsyncIteration
            return SimpleNamespace(model_dump=lambda i=item: i)

    class _FakeAsyncOpenAI:
        def __init__(self, **_kwargs) -> None:
            self.realtime = SimpleNamespace(connect=lambda **_kw: _FakeConn())

        async def close(self) -> None:
            return None

    openai_mod.AsyncOpenAI = _FakeAsyncOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", openai_mod)


def _sample_clip(clip_id: str = "c0") -> LoadedClip:
    return LoadedClip(
        clip_id=clip_id,
        pcm=b"\x00\x00" * 320,
        sample_rate=16000,
        duration_s=0.02,
        language="en",
        metric="wer",
        reference_text="hi",
    )


def test_reader_clean_eof_wakes_waiters_and_preserves_completed(monkeypatch: pytest.MonkeyPatch):
    _install_fake_websockets(monkeypatch, lambda *_a, **_kw: None)

    async def _run_cases():
        # 1. Helper unit check: EOF wakes active turn, but preserves completed turn.
        ready_ev = asyncio.Event()
        ready_ev.set()
        setup_err_ev = asyncio.Event()
        turn_done_ev = asyncio.Event()
        turn = TurnTrace(0, "c0", "en", 16000, 0.02, 20.0, 1.0, 1, 640, 640)
        ws_closed_err: list[str] = []
        _handle_reader_closed(
            "ConnectionClosed(clean EOF)",
            ready_ev=ready_ev,
            setup_err_ev=setup_err_ev,
            active_turn={"turn": turn},
            turn_done_ev=turn_done_ev,
            ws_closed_err=ws_closed_err,
        )
        assert turn.status == "closed_early"
        assert turn_done_ev.is_set()
        assert not setup_err_ev.is_set()

        done_turn = TurnTrace(0, "c0", "en", 16000, 0.02, 20.0, 1.0, 1, 640, 640, status="ok")
        _handle_reader_closed(
            "ConnectionClosed(clean EOF)",
            ready_ev=ready_ev,
            setup_err_ev=setup_err_ev,
            active_turn={"turn": done_turn},
            turn_done_ev=turn_done_ev,
            ws_closed_err=[],
        )
        assert done_turn.status == "ok"

        # EOF during setup (ready_ev unset) wakes setup_err_ev.
        not_ready = asyncio.Event()
        setup_err = asyncio.Event()
        _handle_reader_closed(
            "ConnectionClosed(clean EOF)",
            ready_ev=not_ready,
            setup_err_ev=setup_err,
            active_turn={"turn": None},
            turn_done_ev=asyncio.Event(),
            ws_closed_err=[],
        )
        assert setup_err.is_set()

        # 2. SDK driver: clean EOF before completed event fails promptly (no 30s timeout).
        async def eof_before_final(conn) -> None:
            await conn.queue.put(None)

        _install_fake_openai_sdk(monkeypatch, eof_before_final)
        t0 = time.monotonic()
        early = await OpenAISdkRealtimeDriver().run_session(
            url="ws://127.0.0.1:8000/v1/realtime?model=m",
            headers={},
            model="m",
            clips=[_sample_clip()],
            case_id="eof_early",
            target_label="test",
            rep=0,
            warmup=False,
            frame_ms=20.0,
            speed=1000.0,
            recv_timeout_s=30.0,
        )
        assert time.monotonic() - t0 < 2.0
        assert early.status == "error"
        assert early.turns[0].status == "closed_early"
        assert "ConnectionClosed(clean EOF)" in early.turns[0].errors

        # 3. SDK driver: clean EOF immediately after completed preserves ok on turn 0,
        # and fails turn 1 immediately as closed_early without waiting for timeout.
        async def complete_then_eof(conn) -> None:
            await conn.queue.put(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "item-1",
                    "transcript": "hi",
                }
            )
            await conn.queue.put(None)

        _install_fake_openai_sdk(monkeypatch, complete_then_eof)
        ok_trace = await OpenAISdkRealtimeDriver().run_session(
            url="ws://127.0.0.1:8000/v1/realtime?model=m",
            headers={},
            model="m",
            clips=[_sample_clip()],
            case_id="eof_after",
            target_label="test",
            rep=0,
            warmup=False,
            frame_ms=20.0,
            speed=1000.0,
            recv_timeout_s=30.0,
        )
        assert ok_trace.status == "ok"
        assert ok_trace.turns[0].status == "ok"

        t1 = time.monotonic()
        two_turn = await OpenAISdkRealtimeDriver().run_session(
            url="ws://127.0.0.1:8000/v1/realtime?model=m",
            headers={},
            model="m",
            clips=[_sample_clip("c0"), _sample_clip("c1")],
            case_id="eof_between",
            target_label="test",
            rep=0,
            warmup=False,
            frame_ms=20.0,
            speed=1000.0,
            recv_timeout_s=30.0,
        )
        assert time.monotonic() - t1 < 2.0
        assert two_turn.status == "error"
        assert two_turn.turns[0].status == "ok"
        assert two_turn.turns[1].status == "closed_early"

        # 4. Raw vLLM & SGLang drivers: clean EOF before final fails promptly.
        async def vllm_eof(ws: _FakeRawWs, msg: dict) -> None:
            if msg["type"] == "input_audio_buffer.commit" and msg.get("final"):
                await ws.queue.put(None)

        def vllm_connect(_url: str, **_kw) -> _FakeRawWs:
            ws = _FakeRawWs(vllm_eof)
            ws.queue.put_nowait(json.dumps({"type": "session.created", "id": "v1"}))
            return ws

        _install_fake_websockets(monkeypatch, vllm_connect)
        v_trace = await VllmRealtimeDriver().run_session(
            url="ws://127.0.0.1:8000/v1/realtime?model=m",
            headers={},
            model="m",
            clips=[_sample_clip()],
            case_id="vllm_eof",
            target_label="test",
            rep=0,
            warmup=False,
            frame_ms=20.0,
            speed=1000.0,
            recv_timeout_s=30.0,
        )
        assert v_trace.turns[0].status == "closed_early"

        async def sglang_eof(ws: _FakeRawWs, msg: dict) -> None:
            if msg["type"] == "session.update":
                await ws.queue.put(json.dumps({"type": "session.updated"}))
            elif msg["type"] == "input_audio_buffer.commit":
                await ws.queue.put(None)

        def sglang_connect(_url: str, **_kw) -> _FakeRawWs:
            ws = _FakeRawWs(sglang_eof)
            ws.queue.put_nowait(json.dumps({"type": "session.created", "session": {"id": "s1"}}))
            return ws

        _install_fake_websockets(monkeypatch, sglang_connect)
        s_trace = await SglangRealtimeDriver().run_session(
            url="ws://127.0.0.1:30000/v1/realtime?model=m",
            headers={},
            model="m",
            clips=[_sample_clip()],
            case_id="sglang_eof",
            target_label="test",
            rep=0,
            warmup=False,
            frame_ms=20.0,
            speed=1000.0,
            recv_timeout_s=30.0,
        )
        assert s_trace.turns[0].status == "closed_early"

    asyncio.run(_run_cases())


def _make_ok_session(
    case_id: str, clip_id: str, lang: str | None, ref: str, hyp: str
) -> SessionTrace:
    turn = TurnTrace(0, clip_id, lang, 16000, 1.0, 20.0, 1.0, 50, 32000, 640, status="ok")
    turn.raw_transcript = hyp
    turn.deltas_joined = hyp
    turn.finalize_metrics(ref, "wer")
    return SessionTrace(
        case_id=case_id,
        driver="sglang",
        target_label="test",
        rep=0,
        warmup=False,
        model="m",
        sample_rate=16000,
        url_redacted="ws://example/v1/realtime",
        status="ok",
        turns=[turn],
    )


def test_summarize_sessions_retains_empty_ref_insertions():
    labeled = _make_ok_session("en_case", "en_0", "en", "hello", "hello")
    silence = _make_ok_session("silence_3s", "silence_3s", None, "", "uh")

    summary = summarize_sessions([labeled, silence])
    by_lang = summary["accuracy_by_language"]
    assert by_lang["en_wer"]["rate"] == 0.0
    assert by_lang["unknown_wer"]["clips"] == 1
    assert by_lang["unknown_wer"]["edits"] == 1
    assert by_lang["unknown_wer"]["ref_len"] == 0
    assert by_lang["unknown_wer"]["ins"] == 1
    assert by_lang["unknown_wer"]["rate"] is None

    overall = summary["accuracy_overall"]["wer"]
    assert overall["clips"] == 2
    assert overall["edits"] == 1
    assert overall["ref_len"] == 1
    assert overall["empty_ref_clips"] == 1
    assert overall["empty_ref_insertions"] == 1
    assert overall["rate"] == 1.0

    labeled_only = summary["accuracy_labeled_overall"]["wer"]
    assert labeled_only == {"clips": 1, "edits": 0, "ref_len": 1, "rate": 0.0}

    silence_only = summarize_sessions([silence])
    assert silence_only["accuracy_by_language"]["unknown_wer"]["rate"] is None
    assert silence_only["accuracy_overall"]["wer"]["rate"] is None
    assert silence_only["accuracy_labeled_overall"] == {}


def test_validate_clip_audio_and_run_suite_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pcm = b"\x01\x00" * 320
    digest = hashlib.sha256(pcm).hexdigest()
    meta = {"id": "clip_a", "filename": "clip_a.wav", "sample_rate": 16000, "pcm_sha256": digest}
    _validate_clip_audio(meta, pcm, 16000)

    with pytest.raises(ValueError, match="clip_a.*sample_rate 24000 != 16000"):
        _validate_clip_audio(meta, pcm, 24000)

    with pytest.raises(ValueError, match="clip_a.*pcm_sha256"):
        _validate_clip_audio(meta, b"\x02\x00" * 320, 16000)

    manifest = {
        "schema_version": 1,
        "clips": [
            meta,
            {
                "id": "unused_clip",
                "filename": "unused.wav",
                "sample_rate": 16000,
                "pcm_sha256": digest,
            },
        ],
        "suites": {"only_a": [{"id": "case_a", "clips": ["clip_a"], "reps": 1}]},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()

    def _forbid(*_a, **_kw):
        raise AssertionError("should not connect or scrape before clip validation")

    monkeypatch.setattr(replay_harness, "_make_driver", _forbid)
    monkeypatch.setattr(replay_harness, "_scrape_metrics", _forbid)
    monkeypatch.setattr(replay_harness, "_fetch_workers_load", _forbid)

    args = _build_parser().parse_args(
        [
            "run",
            "--manifest",
            str(manifest_path),
            "--audio-dir",
            str(audio_dir),
            "--driver",
            "sglang",
            "--suite",
            "only_a",
            "--label",
            "test",
            "--no-warmup",
            "--url",
            "ws://127.0.0.1:30000/v1/realtime?model=m",
            "--output",
            str(tmp_path / "out.json"),
        ]
    )

    with pytest.raises(FileNotFoundError, match="clip_a"):
        asyncio.run(run_suite(args))

    # Wrong sample rate.
    write_pcm16_wav(audio_dir / "clip_a.wav", pcm, 24000)
    with pytest.raises(ValueError, match="sample_rate 24000 != 16000"):
        asyncio.run(run_suite(args))

    # Wrong PCM digest.
    write_pcm16_wav(audio_dir / "clip_a.wav", b"\x02\x00" * 320, 16000)
    with pytest.raises(ValueError, match="pcm_sha256"):
        asyncio.run(run_suite(args))

    # Valid selected clip passes validation even when an unselected clip is absent,
    # while selecting that absent clip as warmup fails before connecting.
    write_pcm16_wav(audio_dir / "clip_a.wav", pcm, 16000)
    args_warmup = _build_parser().parse_args(
        [
            "run",
            "--manifest",
            str(manifest_path),
            "--audio-dir",
            str(audio_dir),
            "--driver",
            "sglang",
            "--suite",
            "only_a",
            "--label",
            "test",
            "--warmup-clip",
            "unused_clip",
            "--url",
            "ws://127.0.0.1:30000/v1/realtime?model=m",
            "--output",
            str(tmp_path / "out.json"),
        ]
    )
    with pytest.raises(FileNotFoundError, match="unused_clip"):
        asyncio.run(run_suite(args_warmup))

    class _StubDriver:
        async def run_session(self, **_kw) -> SessionTrace:
            return _make_ok_session("case_a", "clip_a", "en", "hi", "hi")

    monkeypatch.setattr(replay_harness, "_make_driver", lambda _name: _StubDriver())
    monkeypatch.setattr(replay_harness, "_scrape_metrics", lambda _url: {})
    monkeypatch.setattr(replay_harness, "_fetch_workers_load", lambda _url: [])
    payload = asyncio.run(run_suite(args))
    assert payload["summary"]["n_sessions_ok"] == 1
