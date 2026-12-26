"""Paced speech replay harness for Realtime WebSocket ASR baselines (#14044).

Streams mono PCM16 audio at playback speed (default 1.0x) in 20 ms frames while
reading server events concurrently, recording monotonic-clock timestamps
(``time.monotonic_ns()``), raw/stripped transcripts, item IDs, usage, errors,
and normalized WER/CER metrics.

Separate drivers isolate engine/contract wire protocols:
- ``VllmRealtimeDriver``: ``session.update{model}`` -> empty initial
  ``input_audio_buffer.commit`` -> paced ``input_audio_buffer.append`` ->
  ``input_audio_buffer.commit{final: true}``.
- ``SglangRealtimeDriver``: ``session.update{session: {type: "transcription",
  ...}}`` -> wait ``session.updated`` -> paced ``input_audio_buffer.append`` ->
  manual ``input_audio_buffer.commit``.
- ``OpenAISdkRealtimeDriver``: standard ``openai.AsyncOpenAI.realtime.connect``
  (either ``?model=...`` or ``?intent=transcription``) with GA
  ``session.audio.input.transcription.model`` and manual commit.

Usage:
    python3 e2e_test/realtime/replay_harness.py prepare \\
        --manifest e2e_test/realtime/replay_manifest.json \\
        --audio-dir /tmp/rt_audio

    python3 e2e_test/realtime/replay_harness.py run \\
        --manifest e2e_test/realtime/replay_manifest.json \\
        --audio-dir /tmp/rt_audio \\
        --driver vllm \\
        --label vllm_direct \\
        --url ws://127.0.0.1:8000/v1/realtime?model=Qwen/Qwen3-ASR-1.7B \\
        --model Qwen/Qwen3-ASR-1.7B \\
        --output /tmp/vllm_direct.json
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hashlib
import importlib.metadata
import io
import json
import math
import platform
import re
import shutil
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Text stripping, normalization, and WER / CER scoring
# ---------------------------------------------------------------------------

# Match Qwen3-ASR ``language <Name><asr_text>`` headers (1-3 capitalized
# identifier tokens such as ``English``, ``None``, or ``Mandarin Chinese``)
# without spanning newlines, punctuation, or lowercase prose containing the
# word "language".
_ASR_TAG_RE = re.compile(
    r"(?i:language)[ \t]+(?!(?i:language)\b)[A-Z][A-Za-z0-9_-]*"
    r"(?:[ \t]+(?!(?i:language)\b)[A-Z][A-Za-z0-9_-]*){0,2}(?i:<asr_text>)"
)
_APOSTROPHE_RE = re.compile(r"(?<=\w)['\u2019](?=\w)")


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3400 <= code <= 0x4DBF  # CJK Unified Ideographs Extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0xF900 <= code <= 0xFAFF  # CJK Compatibility Ideographs
        or 0x3040 <= code <= 0x309F  # Hiragana
        or 0x30A0 <= code <= 0x30FF  # Katakana
        or 0x31F0 <= code <= 0x31FF  # Katakana Phonetic Extensions
        or 0xAC00 <= code <= 0xD7AF  # Hangul Syllables
        or 0xFF66 <= code <= 0xFF9D  # Halfwidth Katakana
    )


def strip_asr_tags(text: str) -> str:
    """Strip Qwen3-ASR ``language <Lang><asr_text>`` prefixes cleanly.

    vLLM concatenates 5-second segments without inserting whitespace before a
    subsequent segment's tag (e.g. ``foo.language English<asr_text>Bar``). Insert
    a single space when removing an interior tag between non-whitespace,
    non-CJK neighbors so adjacent Latin words are not fused together.
    """

    def _replace(match: re.Match[str]) -> str:
        start, end = match.span()
        if start == 0 or end == len(text):
            return ""
        left = text[start - 1]
        right = text[end]
        if left.isspace() or right.isspace() or _is_cjk_char(left) or _is_cjk_char(right):
            return ""
        return " "

    return _ASR_TAG_RE.sub(_replace, text).strip()


def normalize_text(text: str, *, metric: str = "wer") -> str:
    """Normalize transcript text for deterministic WER or CER computation.

    Rules:
    1. Strip ``language <Lang><asr_text>`` prefixes.
    2. Apply Unicode NFKC normalization and ``casefold()``.
    3. Remove apostrophes strictly between word characters (``don't`` -> ``dont``).
    4. Replace all remaining Unicode punctuation (``P*``) and symbols (``S*``)
       with a single space so dashes/em-dashes separate adjacent words.
    5. For ``metric == "wer"``, collapse runs of whitespace to one space and strip.
       For ``metric == "cer"``, remove all whitespace (standard CJK CER).
    """
    cleaned = strip_asr_tags(text)
    cleaned = unicodedata.normalize("NFKC", cleaned).casefold()
    cleaned = _APOSTROPHE_RE.sub("", cleaned)
    chars = [" " if unicodedata.category(ch)[0] in ("P", "S") else ch for ch in cleaned]
    joined = "".join(chars)
    if metric == "cer":
        return "".join(joined.split())
    if metric == "wer":
        return " ".join(joined.split())
    raise ValueError(f"Unsupported metric: {metric!r} (expected 'wer' or 'cer')")


def levenshtein_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    """Return ``(edits, substitutions, deletions, insertions)``."""
    m, n = len(ref), len(hyp)
    if m == 0:
        return n, 0, 0, n
    if n == 0:
        return m, 0, m, 0

    # Each cell stores (edits, subs, dels, ins).
    prev = [(j, 0, 0, j) for j in range(n + 1)]
    for i in range(1, m + 1):
        curr = [(i, 0, i, 0)] + [(0, 0, 0, 0)] * n
        r_tok = ref[i - 1]
        for j in range(1, n + 1):
            if r_tok == hyp[j - 1]:
                curr[j] = prev[j - 1]
                continue
            sub = prev[j - 1]
            sub_c = (sub[0] + 1, sub[1] + 1, sub[2], sub[3])
            dl = prev[j]
            dl_c = (dl[0] + 1, dl[1], dl[2] + 1, dl[3])
            ins = curr[j - 1]
            ins_c = (ins[0] + 1, ins[1], ins[2], ins[3] + 1)
            curr[j] = min(sub_c, dl_c, ins_c, key=lambda x: x[0])
        prev = curr
    return prev[n]


def compute_error_rate(reference: str, hypothesis: str, *, metric: str) -> dict[str, Any]:
    """Compute normalized WER or CER between ``reference`` and ``hypothesis``."""
    ref_norm = normalize_text(reference, metric=metric)
    hyp_norm = normalize_text(hypothesis, metric=metric)
    if metric == "wer":
        ref_units = ref_norm.split()
        hyp_units = hyp_norm.split()
    elif metric == "cer":
        ref_units = list(ref_norm)
        hyp_units = list(hyp_norm)
    else:
        raise ValueError(f"Unsupported metric: {metric!r}")

    edits, subs, dels, ins = levenshtein_counts(ref_units, hyp_units)
    if not ref_units:
        rate = 0.0 if not hyp_units else float(len(hyp_units))
    else:
        rate = edits / len(ref_units)
    return {
        "metric": metric,
        "ref_norm": ref_norm,
        "hyp_norm": hyp_norm,
        "ref_len": len(ref_units),
        "hyp_len": len(hyp_units),
        "edits": edits,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "rate": round(rate, 6),
    }


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (0 <= q <= 100), matching numpy default."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def summarize_distribution(values: list[float]) -> dict[str, float | int | None]:
    """Return count, min, p50, p95, p99, max, and mean for a metric series."""
    if not values:
        return {
            "n": 0,
            "min": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
        }
    return {
        "n": len(values),
        "min": round(min(values), 3),
        "p50": round(percentile(values, 50.0) or 0.0, 3),
        "p95": round(percentile(values, 95.0) or 0.0, 3),
        "p99": round(percentile(values, 99.0) or 0.0, 3),
        "max": round(max(values), 3),
        "mean": round(sum(values) / len(values), 3),
    }


# ---------------------------------------------------------------------------
# Audio loading, chunking, and deterministic resampling verification
# ---------------------------------------------------------------------------


def load_pcm16_wav(path: Path) -> tuple[bytes, int]:
    """Load a mono PCM16 WAV file and return ``(pcm_bytes, sample_rate)``."""
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1:
            raise ValueError(f"{path}: expected mono audio, got {wf.getnchannels()} channels")
        if wf.getsampwidth() != 2:
            raise ValueError(f"{path}: expected PCM16 (2 bytes/sample), got {wf.getsampwidth()}")
        sr = wf.getframerate()
        pcm = wf.readframes(wf.getnframes())
    return pcm, sr


def write_pcm16_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    """Write raw mono PCM16 little-endian bytes to a WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def slice_pcm_frames(pcm: bytes, sample_rate: int, frame_ms: float = 20.0) -> list[bytes]:
    """Split PCM16 bytes into fixed ``frame_ms`` frames, preserving a short tail."""
    if len(pcm) % 2 != 0:
        raise ValueError(f"PCM16 byte length must be even, got {len(pcm)}")
    samples_per_frame = round(sample_rate * frame_ms / 1000.0)
    frame_bytes = samples_per_frame * 2
    if frame_bytes <= 0:
        raise ValueError(
            f"Invalid frame_bytes={frame_bytes} for sr={sample_rate}, frame_ms={frame_ms}"
        )
    return [pcm[i : i + frame_bytes] for i in range(0, len(pcm), frame_bytes)]


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Deterministically resample mono PCM16 via ``scipy.signal.resample_poly``."""
    if src_rate == dst_rate:
        return pcm
    import numpy as np
    from scipy.signal import resample_poly

    arr = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
    gcd = math.gcd(src_rate, dst_rate)
    resampled = resample_poly(arr, up=dst_rate // gcd, down=src_rate // gcd)
    clipped = np.clip(np.round(resampled * 32768.0), -32768, 32767).astype("<i2")
    return clipped.tobytes()


def verify_resampling(
    src_pcm: bytes,
    dst_pcm: bytes,
    src_rate: int,
    dst_rate: int,
) -> dict[str, Any]:
    """Verify a resampled PCM16 waveform via round-trip RMS, SNR, and max diff."""
    import numpy as np

    rt_pcm = resample_pcm16(dst_pcm, dst_rate, src_rate)
    src = np.frombuffer(src_pcm, dtype="<i2").astype(np.float64)
    rt = np.frombuffer(rt_pcm, dtype="<i2").astype(np.float64)
    n = min(len(src), len(rt))
    diff = src[:n] - rt[:n]
    sig_rms = float(np.sqrt(np.mean(src[:n] ** 2))) if n else 0.0
    err_rms = float(np.sqrt(np.mean(diff**2))) if n else 0.0
    snr_db = float(20.0 * np.log10(sig_rms / err_rms)) if err_rms > 0 and sig_rms > 0 else None
    max_diff = int(np.max(np.abs(diff))) if n else 0
    return {
        "src_rate": src_rate,
        "dst_rate": dst_rate,
        "src_samples": len(src_pcm) // 2,
        "dst_samples": len(dst_pcm) // 2,
        "roundtrip_samples": len(rt_pcm) // 2,
        "src_pcm_sha256": hashlib.sha256(src_pcm).hexdigest(),
        "dst_pcm_sha256": hashlib.sha256(dst_pcm).hexdigest(),
        "sig_rms_int16": round(sig_rms, 4),
        "err_rms_int16": round(err_rms, 4),
        "roundtrip_snr_db": round(snr_db, 2) if snr_db is not None else None,
        "max_abs_diff_int16": max_diff,
        "max_abs_diff_norm": round(max_diff / 32768.0, 6),
        "duration_delta_ms": round(
            ((len(dst_pcm) // 2) / dst_rate - (len(src_pcm) // 2) / src_rate) * 1000.0,
            6,
        ),
    }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Telemetry structures
# ---------------------------------------------------------------------------


@dataclass
class TurnTrace:
    turn_index: int
    clip_id: str
    language: str | None
    sample_rate: int
    duration_s: float
    frame_ms: float
    speed: float
    num_frames: int
    total_bytes: int
    last_frame_bytes: int
    source_sample_rate: int | None = None
    status: str = "pending"
    turn_start_commit_ns: int | None = None
    first_audio_ns: int | None = None
    last_audio_ns: int | None = None
    commit_ns: int | None = None
    committed_ack_ns: int | None = None
    first_partial_ns: int | None = None
    final_ns: int | None = None
    pacing_wall_ms: float | None = None
    pacing_drift_ms: float | None = None
    speech_to_first_partial_ms: float | None = None
    first_partial_pre_commit: bool | None = None
    last_audio_to_commit_ms: float | None = None
    commit_to_committed_ack_ms: float | None = None
    commit_to_final_ms: float | None = None
    delta_count: int = 0
    deltas_joined: str = ""
    raw_transcript: str = ""
    stripped_transcript: str = ""
    delta_matches_final: bool | None = None
    delta_matches_final_ws_norm: bool | None = None
    item_ids: list[str] = field(default_factory=list)
    duplicate_item_id: bool = False
    previous_item_id: str | None = None
    usage: dict[str, Any] | None = None
    errors: list[Any] = field(default_factory=list)
    event_sequence: list[dict[str, Any]] = field(default_factory=list)
    accuracy: dict[str, Any] | None = None

    def finalize_metrics(self, reference: str | None, metric: str | None) -> None:
        if self.first_audio_ns is not None and self.last_audio_ns is not None:
            self.pacing_wall_ms = round((self.last_audio_ns - self.first_audio_ns) / 1e6, 3)
            expected_ms = max(0, self.num_frames - 1) * (self.frame_ms / self.speed)
            self.pacing_drift_ms = round(self.pacing_wall_ms - expected_ms, 3)
        if self.first_audio_ns is not None and self.first_partial_ns is not None:
            self.speech_to_first_partial_ms = round(
                (self.first_partial_ns - self.first_audio_ns) / 1e6, 3
            )
            if self.commit_ns is not None:
                self.first_partial_pre_commit = self.first_partial_ns < self.commit_ns
        if self.last_audio_ns is not None and self.commit_ns is not None:
            self.last_audio_to_commit_ms = round((self.commit_ns - self.last_audio_ns) / 1e6, 3)
        if self.commit_ns is not None and self.committed_ack_ns is not None:
            self.commit_to_committed_ack_ms = round(
                (self.committed_ack_ns - self.commit_ns) / 1e6, 3
            )
        if self.commit_ns is not None and self.final_ns is not None:
            self.commit_to_final_ms = round((self.final_ns - self.commit_ns) / 1e6, 3)
        self.stripped_transcript = strip_asr_tags(self.raw_transcript)
        if self.status == "ok":
            self.delta_matches_final = self.deltas_joined == self.raw_transcript
            self.delta_matches_final_ws_norm = " ".join(self.deltas_joined.split()) == " ".join(
                self.raw_transcript.split()
            )
            if reference is not None and metric in ("wer", "cer"):
                self.accuracy = compute_error_rate(reference, self.raw_transcript, metric=metric)


@dataclass
class SessionTrace:
    case_id: str
    driver: str
    target_label: str
    rep: int
    warmup: bool
    model: str
    sample_rate: int
    url_redacted: str
    status: str = "pending"
    session_id: str | None = None
    connect_start_ns: int = 0
    connect_done_ns: int | None = None
    session_created_ns: int | None = None
    session_updated_ns: int | None = None
    disconnect_ns: int | None = None
    connect_to_session_created_ms: float | None = None
    open_to_ready_ms: float | None = None
    close_code: int | None = None
    close_reason: str | None = None
    error: str | None = None
    error_detail: Any = None
    session_events: list[dict[str, Any]] = field(default_factory=list)
    turns: list[TurnTrace] = field(default_factory=list)

    def finalize_metrics(self, *, ready_on_updated: bool) -> None:
        if self.session_created_ns is not None:
            self.connect_to_session_created_ms = round(
                (self.session_created_ns - self.connect_start_ns) / 1e6, 3
            )
        ready_ns = self.session_updated_ns if ready_on_updated else self.session_created_ns
        if ready_ns is not None:
            self.open_to_ready_ms = round((ready_ns - self.connect_start_ns) / 1e6, 3)
        seen_turn_items: set[str] = set()
        for turn in self.turns:
            for item_id in turn.item_ids:
                if item_id in seen_turn_items:
                    turn.duplicate_item_id = True
            seen_turn_items.update(turn.item_ids)


@dataclass
class LoadedClip:
    clip_id: str
    pcm: bytes
    sample_rate: int
    duration_s: float
    language: str | None
    metric: str | None
    reference_text: str | None


def _rel_ms(origin_ns: int, now_ns: int) -> float:
    return round((now_ns - origin_ns) / 1e6, 3)


def _record_event_compact(origin_ns: int, now_ns: int, event: dict[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {"t_ms": _rel_ms(origin_ns, now_ns), "type": event.get("type")}
    if "item_id" in event and event["item_id"] is not None:
        entry["item_id"] = event["item_id"]
    if "delta" in event and isinstance(event["delta"], str):
        entry["delta_len"] = len(event["delta"])
    if event.get("type") in ("error", "conversation.item.input_audio_transcription.failed"):
        entry["error"] = event.get("error")
    return entry


def _make_turn_trace(
    clip: LoadedClip, turn_index: int, frame_ms: float, speed: float
) -> tuple[TurnTrace, list[bytes]]:
    frames = slice_pcm_frames(clip.pcm, clip.sample_rate, frame_ms=frame_ms)
    trace = TurnTrace(
        turn_index=turn_index,
        clip_id=clip.clip_id,
        language=clip.language,
        sample_rate=clip.sample_rate,
        duration_s=round(clip.duration_s, 6),
        frame_ms=frame_ms,
        speed=speed,
        num_frames=len(frames),
        total_bytes=len(clip.pcm),
        last_frame_bytes=len(frames[-1]) if frames else 0,
    )
    return trace, frames


async def _paced_send_frames(
    frames: list[bytes],
    *,
    frame_ms: float,
    speed: float,
    turn: TurnTrace,
    send_b64,
    abort_event: asyncio.Event,
) -> None:
    """Send PCM16 frames on an absolute monotonic deadline schedule."""
    interval_ns = int(round((frame_ms / speed) * 1_000_000))
    origin_ns: int | None = None
    for idx, frame in enumerate(frames):
        if abort_event.is_set():
            break
        if idx > 0 and origin_ns is not None and interval_ns > 0:
            target_ns = origin_ns + idx * interval_ns
            wait_s = (target_ns - time.monotonic_ns()) / 1e9
            if wait_s > 0:
                await asyncio.sleep(wait_s)
        if abort_event.is_set():
            break
        b64 = base64.b64encode(frame).decode("ascii")
        send_ns = time.monotonic_ns()
        if idx == 0:
            origin_ns = send_ns
            turn.first_audio_ns = send_ns
        await send_b64(b64)
        turn.last_audio_ns = time.monotonic_ns()


def _redact_url(url: str) -> str:
    return re.sub(r"(api_key|token|key)=[^&]+", r"\1=REDACTED", url, flags=re.IGNORECASE)


_VLLM_SAMPLE_RATE = 16000


def _prepare_vllm_clip(clip: LoadedClip) -> tuple[LoadedClip, int | None]:
    """Return a 16 kHz clip for vLLM along with its original rate when resampled."""
    if clip.sample_rate == _VLLM_SAMPLE_RATE:
        return clip, None
    pcm = resample_pcm16(clip.pcm, clip.sample_rate, _VLLM_SAMPLE_RATE)
    resampled = LoadedClip(
        clip_id=clip.clip_id,
        pcm=pcm,
        sample_rate=_VLLM_SAMPLE_RATE,
        duration_s=(len(pcm) // 2) / _VLLM_SAMPLE_RATE,
        language=clip.language,
        metric=clip.metric,
        reference_text=clip.reference_text,
    )
    return resampled, clip.sample_rate


def _handle_reader_closed(
    reason: str,
    *,
    ready_ev: asyncio.Event,
    setup_err_ev: asyncio.Event,
    active_turn: dict[str, TurnTrace | None],
    turn_done_ev: asyncio.Event,
    ws_closed_err: list[str],
    turn_status: str = "closed_early",
    always_set_setup_err: bool = False,
) -> None:
    """Record reader termination and wake any unfinished setup or turn waiter."""
    if not ws_closed_err:
        ws_closed_err.append(reason)
    if always_set_setup_err or not ready_ev.is_set():
        setup_err_ev.set()
    cur = active_turn["turn"]
    if cur is not None and not turn_done_ev.is_set():
        cur.status = turn_status
        cur.errors.append(ws_closed_err[-1])
        turn_done_ev.set()


# ---------------------------------------------------------------------------
# Driver 1: vLLM (start commit -> paced append -> final=true commit)
# ---------------------------------------------------------------------------


class VllmRealtimeDriver:
    """Driver for vLLM 0.35.0 ``ws /v1/realtime`` start/final commit protocol."""

    name = "vllm"

    async def run_session(
        self,
        *,
        url: str,
        headers: dict[str, str],
        model: str,
        clips: list[LoadedClip],
        case_id: str,
        target_label: str,
        rep: int,
        warmup: bool,
        frame_ms: float,
        speed: float,
        recv_timeout_s: float,
        setup_timeout_s: float = 15.0,
    ) -> SessionTrace:
        import websockets
        import websockets.exceptions

        # vLLM's realtime endpoint has no sample-rate negotiation and reads
        # incoming PCM16 as 16 kHz. Resample before opening the socket so
        # open_to_ready telemetry excludes resampling overhead.
        prepared_clips = [_prepare_vllm_clip(clip) for clip in clips]
        session = SessionTrace(
            case_id=case_id,
            driver=self.name,
            target_label=target_label,
            rep=rep,
            warmup=warmup,
            model=model,
            sample_rate=_VLLM_SAMPLE_RATE,
            url_redacted=_redact_url(url),
            connect_start_ns=time.monotonic_ns(),
        )

        try:
            async with websockets.connect(url, additional_headers=headers, max_size=None) as ws:
                session.connect_done_ns = time.monotonic_ns()
                created_ev = asyncio.Event()
                setup_err_ev = asyncio.Event()
                turn_done_ev = asyncio.Event()
                active_turn: dict[str, TurnTrace | None] = {"turn": None}
                active_deltas: list[str] = []
                ws_closed_err: list[str] = []

                async def reader() -> None:
                    try:
                        async for raw in ws:
                            now_ns = time.monotonic_ns()
                            try:
                                event = json.loads(raw)
                            except json.JSONDecodeError:
                                session.session_events.append(
                                    {
                                        "t_ms": _rel_ms(session.connect_start_ns, now_ns),
                                        "type": "non_json",
                                    }
                                )
                                continue
                            etype = event.get("type")
                            cur = active_turn["turn"]
                            if etype == "session.created":
                                session.session_created_ns = now_ns
                                session.session_id = event.get("id")
                                session.session_events.append(
                                    _record_event_compact(session.connect_start_ns, now_ns, event)
                                )
                                created_ev.set()
                            elif cur is not None:
                                cur.event_sequence.append(
                                    _record_event_compact(session.connect_start_ns, now_ns, event)
                                )
                                if etype == "transcription.delta":
                                    if cur.first_partial_ns is None:
                                        cur.first_partial_ns = now_ns
                                    cur.delta_count += 1
                                    active_deltas.append(event.get("delta", ""))
                                elif etype == "transcription.done":
                                    cur.final_ns = now_ns
                                    cur.deltas_joined = "".join(active_deltas)
                                    cur.raw_transcript = event.get("text", cur.deltas_joined)
                                    cur.usage = event.get("usage")
                                    cur.status = "ok"
                                    turn_done_ev.set()
                                elif etype == "error":
                                    cur.errors.append(event)
                                    cur.status = "error"
                                    turn_done_ev.set()
                            else:
                                session.session_events.append(
                                    _record_event_compact(session.connect_start_ns, now_ns, event)
                                )
                                if etype == "error":
                                    session.error = (
                                        f"server_error: {event.get('code') or event.get('error')}"
                                    )
                                    session.error_detail = event
                                    setup_err_ev.set()
                        _handle_reader_closed(
                            "ConnectionClosed(clean EOF)",
                            ready_ev=created_ev,
                            setup_err_ev=setup_err_ev,
                            active_turn=active_turn,
                            turn_done_ev=turn_done_ev,
                            ws_closed_err=ws_closed_err,
                        )
                    except websockets.exceptions.ConnectionClosed as exc:
                        _handle_reader_closed(
                            f"ConnectionClosed(code={exc.code}, reason={exc.reason!r})",
                            ready_ev=created_ev,
                            setup_err_ev=setup_err_ev,
                            active_turn=active_turn,
                            turn_done_ev=turn_done_ev,
                            ws_closed_err=ws_closed_err,
                        )
                    except Exception as exc:
                        _handle_reader_closed(
                            f"{type(exc).__name__}: {exc}",
                            ready_ev=created_ev,
                            setup_err_ev=setup_err_ev,
                            active_turn=active_turn,
                            turn_done_ev=turn_done_ev,
                            ws_closed_err=ws_closed_err,
                            turn_status="reader_error",
                            always_set_setup_err=True,
                        )

                reader_task = asyncio.create_task(reader())
                try:
                    done, pending = await asyncio.wait(
                        [
                            asyncio.create_task(created_ev.wait()),
                            asyncio.create_task(setup_err_ev.wait()),
                        ],
                        timeout=setup_timeout_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    if not created_ev.is_set():
                        session.status = "error" if setup_err_ev.is_set() else "timeout"
                        if not session.error:
                            session.error = (
                                ws_closed_err[0]
                                if ws_closed_err
                                else "timeout waiting for session.created"
                            )
                        return session

                    # vLLM does not emit session.updated after session.update.
                    await ws.send(json.dumps({"type": "session.update", "model": model}))

                    for t_idx, (send_clip, source_sr) in enumerate(prepared_clips):
                        turn, frames = _make_turn_trace(send_clip, t_idx, frame_ms, speed)
                        turn.source_sample_rate = source_sr
                        session.turns.append(turn)
                        active_deltas.clear()
                        turn_done_ev.clear()
                        active_turn["turn"] = turn

                        if ws_closed_err:
                            turn.status = "closed_early"
                            turn.errors.append(ws_closed_err[-1])
                        else:
                            turn.turn_start_commit_ns = time.monotonic_ns()
                            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

                            await _paced_send_frames(
                                frames,
                                frame_ms=frame_ms,
                                speed=speed,
                                turn=turn,
                                send_b64=lambda b64: ws.send(
                                    json.dumps({"type": "input_audio_buffer.append", "audio": b64})
                                ),
                                abort_event=turn_done_ev,
                            )
                            if not turn_done_ev.is_set():
                                if ws_closed_err:
                                    turn.status = "closed_early"
                                    turn.errors.append(ws_closed_err[-1])
                                else:
                                    turn.commit_ns = time.monotonic_ns()
                                    await ws.send(
                                        json.dumps(
                                            {"type": "input_audio_buffer.commit", "final": True}
                                        )
                                    )
                                    try:
                                        await asyncio.wait_for(
                                            turn_done_ev.wait(), timeout=recv_timeout_s
                                        )
                                    except TimeoutError:
                                        turn.status = "timeout"
                                        turn.errors.append(
                                            "timeout waiting for transcription.done "
                                            f"after {recv_timeout_s}s"
                                        )

                        turn.finalize_metrics(send_clip.reference_text, send_clip.metric)
                        active_turn["turn"] = None
                        if turn.status != "ok":
                            session.status = "error"
                            session.error = (
                                f"turn {t_idx} ({send_clip.clip_id}) status={turn.status}"
                            )
                            session.error_detail = turn.errors
                            break
                    else:
                        session.status = "ok"
                finally:
                    await ws.close()
                    session.disconnect_ns = time.monotonic_ns()
                    session.close_code = ws.close_code
                    session.close_reason = ws.close_reason
                    reader_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await reader_task
        except websockets.exceptions.InvalidStatus as exc:
            session.disconnect_ns = time.monotonic_ns()
            session.status = "handshake_error"
            body = ""
            with contextlib.suppress(Exception):
                body = exc.response.body.decode("utf-8", errors="replace")[:500]
            session.error = f"HTTP {exc.response.status_code}: {body or exc}"
            session.error_detail = {"http_status": exc.response.status_code, "body": body}
        except Exception as exc:
            session.disconnect_ns = time.monotonic_ns()
            session.status = "error"
            session.error = f"{type(exc).__name__}: {exc}"
        finally:
            session.finalize_metrics(ready_on_updated=False)
        return session


# ---------------------------------------------------------------------------
# Driver 2: SGLang (session.update -> session.updated -> append -> commit)
# ---------------------------------------------------------------------------


class SglangRealtimeDriver:
    """Driver for SGLang 0.5.23 manual-commit ``ws /v1/realtime`` protocol."""

    name = "sglang"

    async def run_session(
        self,
        *,
        url: str,
        headers: dict[str, str],
        model: str,
        clips: list[LoadedClip],
        case_id: str,
        target_label: str,
        rep: int,
        warmup: bool,
        frame_ms: float,
        speed: float,
        recv_timeout_s: float,
        setup_timeout_s: float = 15.0,
    ) -> SessionTrace:
        import websockets
        import websockets.exceptions

        sample_rate = clips[0].sample_rate
        session = SessionTrace(
            case_id=case_id,
            driver=self.name,
            target_label=target_label,
            rep=rep,
            warmup=warmup,
            model=model,
            sample_rate=sample_rate,
            url_redacted=_redact_url(url),
            connect_start_ns=time.monotonic_ns(),
        )

        try:
            async with websockets.connect(url, additional_headers=headers, max_size=None) as ws:
                session.connect_done_ns = time.monotonic_ns()
                created_ev = asyncio.Event()
                updated_ev = asyncio.Event()
                setup_err_ev = asyncio.Event()
                turn_done_ev = asyncio.Event()
                active_turn: dict[str, TurnTrace | None] = {"turn": None}
                active_deltas: list[str] = []
                ws_closed_err: list[str] = []

                async def reader() -> None:
                    try:
                        async for raw in ws:
                            now_ns = time.monotonic_ns()
                            try:
                                event = json.loads(raw)
                            except json.JSONDecodeError:
                                session.session_events.append(
                                    {
                                        "t_ms": _rel_ms(session.connect_start_ns, now_ns),
                                        "type": "non_json",
                                    }
                                )
                                continue
                            etype = event.get("type")
                            cur = active_turn["turn"]
                            if etype == "session.created":
                                session.session_created_ns = now_ns
                                sess_obj = event.get("session") or {}
                                session.session_id = sess_obj.get("id") or event.get("id")
                                session.session_events.append(
                                    _record_event_compact(session.connect_start_ns, now_ns, event)
                                )
                                created_ev.set()
                            elif etype == "session.updated":
                                session.session_updated_ns = now_ns
                                session.session_events.append(
                                    _record_event_compact(session.connect_start_ns, now_ns, event)
                                )
                                updated_ev.set()
                            elif cur is not None:
                                cur.event_sequence.append(
                                    _record_event_compact(session.connect_start_ns, now_ns, event)
                                )
                                item_id = event.get("item_id")
                                if item_id is None and isinstance(event.get("item"), dict):
                                    item_id = event["item"].get("id")
                                if item_id and item_id not in cur.item_ids:
                                    cur.item_ids.append(item_id)
                                if etype == "conversation.item.input_audio_transcription.delta":
                                    if cur.first_partial_ns is None:
                                        cur.first_partial_ns = now_ns
                                    cur.delta_count += 1
                                    active_deltas.append(event.get("delta", ""))
                                elif etype == "input_audio_buffer.committed":
                                    cur.committed_ack_ns = now_ns
                                    cur.previous_item_id = event.get("previous_item_id")
                                elif (
                                    etype == "conversation.item.input_audio_transcription.completed"
                                ):
                                    cur.final_ns = now_ns
                                    cur.deltas_joined = "".join(active_deltas)
                                    cur.raw_transcript = event.get("transcript", cur.deltas_joined)
                                    cur.usage = event.get("usage")
                                    cur.status = "ok"
                                    turn_done_ev.set()
                                elif etype in (
                                    "conversation.item.input_audio_transcription.failed",
                                    "error",
                                ):
                                    cur.errors.append(event)
                                    cur.status = "error"
                                    turn_done_ev.set()
                            else:
                                session.session_events.append(
                                    _record_event_compact(session.connect_start_ns, now_ns, event)
                                )
                                if etype == "error":
                                    err_obj = event.get("error") or {}
                                    session.error = f"server_error: {err_obj.get('code')}: {err_obj.get('message')}"
                                    session.error_detail = event
                                    setup_err_ev.set()
                        _handle_reader_closed(
                            "ConnectionClosed(clean EOF)",
                            ready_ev=updated_ev,
                            setup_err_ev=setup_err_ev,
                            active_turn=active_turn,
                            turn_done_ev=turn_done_ev,
                            ws_closed_err=ws_closed_err,
                        )
                    except websockets.exceptions.ConnectionClosed as exc:
                        _handle_reader_closed(
                            f"ConnectionClosed(code={exc.code}, reason={exc.reason!r})",
                            ready_ev=updated_ev,
                            setup_err_ev=setup_err_ev,
                            active_turn=active_turn,
                            turn_done_ev=turn_done_ev,
                            ws_closed_err=ws_closed_err,
                        )
                    except Exception as exc:
                        _handle_reader_closed(
                            f"{type(exc).__name__}: {exc}",
                            ready_ev=updated_ev,
                            setup_err_ev=setup_err_ev,
                            active_turn=active_turn,
                            turn_done_ev=turn_done_ev,
                            ws_closed_err=ws_closed_err,
                            turn_status="reader_error",
                            always_set_setup_err=True,
                        )

                reader_task = asyncio.create_task(reader())
                try:
                    for ev, label in ((created_ev, "session.created"),):
                        _, pending = await asyncio.wait(
                            [
                                asyncio.create_task(ev.wait()),
                                asyncio.create_task(setup_err_ev.wait()),
                            ],
                            timeout=setup_timeout_s,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for task in pending:
                            task.cancel()
                        if not ev.is_set():
                            session.status = "error" if setup_err_ev.is_set() else "timeout"
                            if not session.error:
                                session.error = (
                                    ws_closed_err[0]
                                    if ws_closed_err
                                    else f"timeout waiting for {label}"
                                )
                            return session

                    await ws.send(
                        json.dumps(
                            {
                                "type": "session.update",
                                "session": {
                                    "type": "transcription",
                                    "audio": {
                                        "input": {
                                            "format": {"type": "audio/pcm", "rate": sample_rate},
                                            "transcription": {"model": model},
                                            "turn_detection": None,
                                            "noise_reduction": None,
                                        }
                                    },
                                },
                            }
                        )
                    )
                    _, pending = await asyncio.wait(
                        [
                            asyncio.create_task(updated_ev.wait()),
                            asyncio.create_task(setup_err_ev.wait()),
                        ],
                        timeout=setup_timeout_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    if not updated_ev.is_set():
                        session.status = "error" if setup_err_ev.is_set() else "timeout"
                        if not session.error:
                            session.error = (
                                ws_closed_err[0]
                                if ws_closed_err
                                else "timeout waiting for session.updated"
                            )
                        return session

                    for t_idx, clip in enumerate(clips):
                        turn, frames = _make_turn_trace(clip, t_idx, frame_ms, speed)
                        session.turns.append(turn)
                        active_deltas.clear()
                        turn_done_ev.clear()
                        active_turn["turn"] = turn

                        if ws_closed_err:
                            turn.status = "closed_early"
                            turn.errors.append(ws_closed_err[-1])
                        else:
                            await _paced_send_frames(
                                frames,
                                frame_ms=frame_ms,
                                speed=speed,
                                turn=turn,
                                send_b64=lambda b64: ws.send(
                                    json.dumps({"type": "input_audio_buffer.append", "audio": b64})
                                ),
                                abort_event=turn_done_ev,
                            )
                            if not turn_done_ev.is_set():
                                if ws_closed_err:
                                    turn.status = "closed_early"
                                    turn.errors.append(ws_closed_err[-1])
                                else:
                                    turn.commit_ns = time.monotonic_ns()
                                    await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
                                    try:
                                        await asyncio.wait_for(
                                            turn_done_ev.wait(), timeout=recv_timeout_s
                                        )
                                    except TimeoutError:
                                        turn.status = "timeout"
                                        turn.errors.append(
                                            "timeout waiting for transcription.completed "
                                            f"after {recv_timeout_s}s"
                                        )

                        turn.finalize_metrics(clip.reference_text, clip.metric)
                        active_turn["turn"] = None
                        if turn.status != "ok":
                            session.status = "error"
                            session.error = f"turn {t_idx} ({clip.clip_id}) status={turn.status}"
                            session.error_detail = turn.errors
                            break
                    else:
                        session.status = "ok"
                finally:
                    await ws.close()
                    session.disconnect_ns = time.monotonic_ns()
                    session.close_code = ws.close_code
                    session.close_reason = ws.close_reason
                    reader_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await reader_task
        except websockets.exceptions.InvalidStatus as exc:
            session.disconnect_ns = time.monotonic_ns()
            session.status = "handshake_error"
            body = ""
            with contextlib.suppress(Exception):
                body = exc.response.body.decode("utf-8", errors="replace")[:500]
            session.error = f"HTTP {exc.response.status_code}: {body or exc}"
            session.error_detail = {"http_status": exc.response.status_code, "body": body}
        except Exception as exc:
            session.disconnect_ns = time.monotonic_ns()
            session.status = "error"
            session.error = f"{type(exc).__name__}: {exc}"
        finally:
            session.finalize_metrics(ready_on_updated=True)
        return session


# ---------------------------------------------------------------------------
# Driver 3: OpenAI Python SDK contract driver
# ---------------------------------------------------------------------------


class OpenAISdkRealtimeDriver:
    """Driver using ``openai.AsyncOpenAI.realtime.connect`` GA transcription schema.

    ``connect_mode="model"`` connects with ``model=<model>`` (``?model=...``).
    ``connect_mode="intent"`` connects with ``extra_query={"intent": "transcription"}``
    (omitting ``?model=``, matching OpenAI's standalone transcription WS URL).
    """

    def __init__(self, *, connect_mode: str = "model") -> None:
        if connect_mode not in ("model", "intent"):
            raise ValueError(f"Unsupported connect_mode: {connect_mode!r}")
        self.connect_mode = connect_mode
        self.name = f"sdk_{connect_mode}"

    async def run_session(
        self,
        *,
        url: str,
        headers: dict[str, str],
        model: str,
        clips: list[LoadedClip],
        case_id: str,
        target_label: str,
        rep: int,
        warmup: bool,
        frame_ms: float,
        speed: float,
        recv_timeout_s: float,
        setup_timeout_s: float = 8.0,
    ) -> SessionTrace:
        import websockets.exceptions
        from openai import AsyncOpenAI

        # ``url`` is the full WS URL (e.g. ws://host:port/v1/realtime?model=...).
        # AsyncOpenAI.realtime.connect expects ``websocket_base_url`` at ``.../v1``.
        ws_base = url.split("?", 1)[0]
        if ws_base.endswith("/realtime"):
            ws_base = ws_base[: -len("/realtime")]
        http_base = ws_base.replace("wss://", "https://", 1).replace("ws://", "http://", 1)

        auth = headers.get("Authorization", "")
        api_key = auth.split(" ", 1)[1] if auth.lower().startswith("bearer ") else "local-e2e"
        extra_headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}

        sample_rate = clips[0].sample_rate
        display_url = (
            f"{ws_base}/realtime?model={model}"
            if self.connect_mode == "model"
            else f"{ws_base}/realtime?intent=transcription"
        )
        session = SessionTrace(
            case_id=case_id,
            driver=self.name,
            target_label=target_label,
            rep=rep,
            warmup=warmup,
            model=model,
            sample_rate=sample_rate,
            url_redacted=_redact_url(display_url),
            connect_start_ns=time.monotonic_ns(),
        )

        client = AsyncOpenAI(
            api_key=api_key,
            base_url=http_base,
            websocket_base_url=ws_base,
        )
        connect_kwargs: dict[str, Any] = {
            "extra_headers": extra_headers,
            "websocket_connection_options": {"max_size": None},
        }
        if self.connect_mode == "model":
            connect_kwargs["model"] = model
        else:
            connect_kwargs["extra_query"] = {"intent": "transcription"}

        try:
            async with client.realtime.connect(**connect_kwargs) as conn:
                session.connect_done_ns = time.monotonic_ns()
                created_ev = asyncio.Event()
                updated_ev = asyncio.Event()
                setup_err_ev = asyncio.Event()
                turn_done_ev = asyncio.Event()
                active_turn: dict[str, TurnTrace | None] = {"turn": None}
                active_deltas: list[str] = []
                ws_closed_err: list[str] = []

                def _event_to_dict(ev: Any) -> dict[str, Any]:
                    if hasattr(ev, "model_dump"):
                        return ev.model_dump()
                    return {"type": getattr(ev, "type", type(ev).__name__), "raw": str(ev)}

                async def reader() -> None:
                    try:
                        async for ev in conn:
                            now_ns = time.monotonic_ns()
                            event = _event_to_dict(ev)
                            etype = event.get("type")
                            cur = active_turn["turn"]
                            if etype == "session.created":
                                session.session_created_ns = now_ns
                                sess_obj = event.get("session")
                                if isinstance(sess_obj, dict):
                                    session.session_id = sess_obj.get("id")
                                else:
                                    session.session_id = event.get("id")
                                session.session_events.append(
                                    _record_event_compact(session.connect_start_ns, now_ns, event)
                                )
                                created_ev.set()
                            elif etype == "session.updated":
                                session.session_updated_ns = now_ns
                                session.session_events.append(
                                    _record_event_compact(session.connect_start_ns, now_ns, event)
                                )
                                updated_ev.set()
                            elif cur is not None:
                                cur.event_sequence.append(
                                    _record_event_compact(session.connect_start_ns, now_ns, event)
                                )
                                item_id = event.get("item_id")
                                if item_id is None and isinstance(event.get("item"), dict):
                                    item_id = event["item"].get("id")
                                if item_id and item_id not in cur.item_ids:
                                    cur.item_ids.append(item_id)
                                if etype == "conversation.item.input_audio_transcription.delta":
                                    if cur.first_partial_ns is None:
                                        cur.first_partial_ns = now_ns
                                    cur.delta_count += 1
                                    active_deltas.append(event.get("delta") or "")
                                elif etype == "input_audio_buffer.committed":
                                    cur.committed_ack_ns = now_ns
                                    cur.previous_item_id = event.get("previous_item_id")
                                elif (
                                    etype == "conversation.item.input_audio_transcription.completed"
                                ):
                                    cur.final_ns = now_ns
                                    cur.deltas_joined = "".join(active_deltas)
                                    cur.raw_transcript = event.get("transcript", cur.deltas_joined)
                                    cur.usage = event.get("usage")
                                    cur.status = "ok"
                                    turn_done_ev.set()
                                elif etype in (
                                    "conversation.item.input_audio_transcription.failed",
                                    "error",
                                ):
                                    cur.errors.append(event)
                                    cur.status = "error"
                                    turn_done_ev.set()
                            else:
                                session.session_events.append(
                                    _record_event_compact(session.connect_start_ns, now_ns, event)
                                )
                                if etype == "error":
                                    err_obj = event.get("error")
                                    if isinstance(err_obj, dict):
                                        msg = f"{err_obj.get('code')}: {err_obj.get('message')}"
                                    else:
                                        msg = f"{event.get('code')}: {err_obj}"
                                    session.error = f"server_error: {msg}"
                                    session.error_detail = event
                                    setup_err_ev.set()
                        _handle_reader_closed(
                            "ConnectionClosed(clean EOF)",
                            ready_ev=updated_ev,
                            setup_err_ev=setup_err_ev,
                            active_turn=active_turn,
                            turn_done_ev=turn_done_ev,
                            ws_closed_err=ws_closed_err,
                        )
                    except websockets.exceptions.ConnectionClosed as exc:
                        _handle_reader_closed(
                            f"ConnectionClosed(code={exc.code}, reason={exc.reason!r})",
                            ready_ev=updated_ev,
                            setup_err_ev=setup_err_ev,
                            active_turn=active_turn,
                            turn_done_ev=turn_done_ev,
                            ws_closed_err=ws_closed_err,
                        )
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        if not session.error:
                            session.error = err_msg
                        _handle_reader_closed(
                            err_msg,
                            ready_ev=updated_ev,
                            setup_err_ev=setup_err_ev,
                            active_turn=active_turn,
                            turn_done_ev=turn_done_ev,
                            ws_closed_err=ws_closed_err,
                            turn_status="sdk_error",
                            always_set_setup_err=True,
                        )

                reader_task = asyncio.create_task(reader())
                try:
                    _, pending = await asyncio.wait(
                        [
                            asyncio.create_task(created_ev.wait()),
                            asyncio.create_task(setup_err_ev.wait()),
                        ],
                        timeout=setup_timeout_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    if not created_ev.is_set():
                        session.status = "error" if setup_err_ev.is_set() else "timeout"
                        if not session.error:
                            session.error = (
                                ws_closed_err[0]
                                if ws_closed_err
                                else "timeout waiting for session.created"
                            )
                        return session

                    await conn.session.update(
                        session={
                            "type": "transcription",
                            "audio": {
                                "input": {
                                    "format": {"type": "audio/pcm", "rate": sample_rate},
                                    "transcription": {"model": model},
                                    "turn_detection": None,
                                }
                            },
                        }  # type: ignore[arg-type]
                    )
                    _, pending = await asyncio.wait(
                        [
                            asyncio.create_task(updated_ev.wait()),
                            asyncio.create_task(setup_err_ev.wait()),
                        ],
                        timeout=setup_timeout_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    if not updated_ev.is_set():
                        session.status = "error" if setup_err_ev.is_set() else "timeout"
                        if not session.error:
                            session.error = (
                                ws_closed_err[0]
                                if ws_closed_err
                                else "timeout waiting for session.updated"
                            )
                        return session

                    for t_idx, clip in enumerate(clips):
                        turn, frames = _make_turn_trace(clip, t_idx, frame_ms, speed)
                        session.turns.append(turn)
                        active_deltas.clear()
                        turn_done_ev.clear()
                        active_turn["turn"] = turn

                        if ws_closed_err:
                            turn.status = "closed_early"
                            turn.errors.append(ws_closed_err[-1])
                        else:
                            await _paced_send_frames(
                                frames,
                                frame_ms=frame_ms,
                                speed=speed,
                                turn=turn,
                                send_b64=lambda b64: conn.input_audio_buffer.append(audio=b64),
                                abort_event=turn_done_ev,
                            )
                            if not turn_done_ev.is_set():
                                if ws_closed_err:
                                    turn.status = "closed_early"
                                    turn.errors.append(ws_closed_err[-1])
                                else:
                                    turn.commit_ns = time.monotonic_ns()
                                    await conn.input_audio_buffer.commit()
                                    try:
                                        await asyncio.wait_for(
                                            turn_done_ev.wait(), timeout=recv_timeout_s
                                        )
                                    except TimeoutError:
                                        turn.status = "timeout"
                                        turn.errors.append(
                                            "timeout waiting for transcription.completed "
                                            f"after {recv_timeout_s}s"
                                        )

                        turn.finalize_metrics(clip.reference_text, clip.metric)
                        active_turn["turn"] = None
                        if turn.status != "ok":
                            session.status = "error"
                            session.error = f"turn {t_idx} ({clip.clip_id}) status={turn.status}"
                            session.error_detail = turn.errors
                            break
                    else:
                        session.status = "ok"
                finally:
                    with contextlib.suppress(Exception):
                        await conn.close()
                    session.disconnect_ns = time.monotonic_ns()
                    reader_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await reader_task
        except websockets.exceptions.InvalidStatus as exc:
            session.disconnect_ns = time.monotonic_ns()
            session.status = "handshake_error"
            body = ""
            with contextlib.suppress(Exception):
                body = exc.response.body.decode("utf-8", errors="replace")[:500]
            session.error = f"HTTP {exc.response.status_code}: {body or exc}"
            session.error_detail = {"http_status": exc.response.status_code, "body": body}
        except Exception as exc:
            session.disconnect_ns = time.monotonic_ns()
            session.status = "error"
            session.error = f"{type(exc).__name__}: {exc}"
        finally:
            await client.close()
            session.finalize_metrics(ready_on_updated=True)
        return session


# ---------------------------------------------------------------------------
# Manifest preparation
# ---------------------------------------------------------------------------


def _validate_clip_audio(clip_meta: dict[str, Any], pcm: bytes, sample_rate: int) -> None:
    """Validate loaded PCM16 audio against a manifest clip's sample rate and digest."""
    clip_id = clip_meta["id"]
    expected_sr = int(clip_meta["sample_rate"])
    errors: list[str] = []
    if sample_rate != expected_sr:
        errors.append(f"sample_rate {sample_rate} != {expected_sr}")
    expected_pcm_sha = clip_meta.get("pcm_sha256")
    if expected_pcm_sha:
        actual_pcm_sha = _sha256_bytes(pcm)
        if actual_pcm_sha != expected_pcm_sha:
            errors.append(f"pcm_sha256 {actual_pcm_sha} != {expected_pcm_sha}")
    if errors:
        raise ValueError(f"{clip_id}: " + "; ".join(errors))


def prepare_audio(manifest_path: Path, audio_dir: Path, *, repo_root: Path) -> dict[str, Any]:
    """Download pinned HF clips and synthesize derived WAV files per manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audio_dir.mkdir(parents=True, exist_ok=True)
    clips_by_id = {c["id"]: c for c in manifest["clips"]}
    resampling_reports: list[dict[str, Any]] = []

    # Step 1: repo fixtures & HF dataset rows.
    hf_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for clip in manifest["clips"]:
        src = clip["source"]
        dst = audio_dir / clip["filename"]
        if src["kind"] == "repo_fixture":
            fixture_path = repo_root / src["path"]
            if not dst.exists() or _sha256_bytes(dst.read_bytes()) != clip.get("wav_sha256"):
                shutil.copyfile(fixture_path, dst)
        elif src["kind"] == "hf_parquet":
            if dst.exists() and clip.get("pcm_sha256"):
                pcm, sr = load_pcm16_wav(dst)
                try:
                    _validate_clip_audio(clip, pcm, sr)
                except ValueError:
                    pass
                else:
                    continue
            key = (src["dataset"], src["revision"], src["file"])
            hf_groups.setdefault(key, []).append(clip)

    if hf_groups:
        import numpy as np
        import pyarrow.parquet as pq
        import soundfile as sf
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()
        for (dataset, revision, rel_file), items in hf_groups.items():
            hf_uri = f"datasets/{dataset}@{revision}/{rel_file}"
            with fs.open(hf_uri, "rb") as fh:
                pf = pq.ParquetFile(fh)
                rg_offsets: list[tuple[int, int]] = []
                offset = 0
                for rg_idx in range(pf.num_row_groups):
                    n_rows = pf.metadata.row_group(rg_idx).num_rows
                    rg_offsets.append((offset, offset + n_rows))
                    offset += n_rows
                by_rg: dict[int, list[tuple[int, dict[str, Any]]]] = {}
                for clip in items:
                    row_idx = int(clip["source"]["row"])
                    for rg_idx, (lo, hi) in enumerate(rg_offsets):
                        if lo <= row_idx < hi:
                            by_rg.setdefault(rg_idx, []).append((row_idx - lo, clip))
                            break
                for rg_idx, rg_items in by_rg.items():
                    tbl = pf.read_row_group(rg_idx, columns=["audio"])
                    for local_idx, clip in rg_items:
                        raw_bytes = tbl["audio"][local_idx].as_py()["bytes"]
                        if clip["source"].get("encoding") == "flac_int16":
                            data, sr = sf.read(io.BytesIO(raw_bytes), dtype="int16")
                            if data.ndim > 1:
                                data = data[:, 0]
                            pcm = data.astype("<i2").tobytes()
                        else:
                            data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                            if data.ndim > 1:
                                data = data[:, 0]
                            pcm = (
                                np.clip(np.round(data * 32767.0), -32768, 32767)
                                .astype("<i2")
                                .tobytes()
                            )
                        write_pcm16_wav(audio_dir / clip["filename"], pcm, int(sr))

    # Step 2: derived clips (silence, slice, insert_silence, resample_poly).
    for clip in manifest["clips"]:
        src = clip["source"]
        dst = audio_dir / clip["filename"]
        kind = src["kind"]
        if kind == "silence":
            sr = int(clip["sample_rate"])
            n_samples = int(src["num_samples"])
            write_pcm16_wav(dst, b"\x00\x00" * n_samples, sr)
        elif kind == "slice":
            parent = clips_by_id[src["parent_id"]]
            pcm, sr = load_pcm16_wav(audio_dir / parent["filename"])
            start = int(src["start_sample"]) * 2
            end = int(src["end_sample"]) * 2
            write_pcm16_wav(dst, pcm[start:end], sr)
        elif kind == "insert_silence":
            parent = clips_by_id[src["parent_id"]]
            pcm, sr = load_pcm16_wav(audio_dir / parent["filename"])
            at = int(src["at_sample"]) * 2
            pad = b"\x00\x00" * int(src["silence_samples"])
            write_pcm16_wav(dst, pcm[:at] + pad + pcm[at:], sr)
        elif kind == "resample_poly":
            parent = clips_by_id[src["parent_id"]]
            src_pcm, src_rate = load_pcm16_wav(audio_dir / parent["filename"])
            dst_rate = int(clip["sample_rate"])
            dst_pcm = resample_pcm16(src_pcm, src_rate, dst_rate)
            write_pcm16_wav(dst, dst_pcm, dst_rate)
            report = verify_resampling(src_pcm, dst_pcm, src_rate, dst_rate)
            report["clip_id"] = clip["id"]
            report["parent_id"] = parent["id"]
            resampling_reports.append(report)

    # Step 3: verify sample rates and SHA-256 digests when pinned.
    mismatches: list[str] = []
    for clip in manifest["clips"]:
        dst = audio_dir / clip["filename"]
        pcm, sr = load_pcm16_wav(dst)
        try:
            _validate_clip_audio(clip, pcm, sr)
        except ValueError as exc:
            mismatches.append(str(exc))
    if mismatches:
        raise RuntimeError("Audio verification failed:\n  " + "\n  ".join(mismatches))
    return {"clip_count": len(manifest["clips"]), "resampling": resampling_reports}


# ---------------------------------------------------------------------------
# Run orchestration, aggregation, and metrics scraping
# ---------------------------------------------------------------------------


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _scrape_metrics(url: str | None) -> dict[str, str]:
    if not url:
        return {}
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"_error": str(exc)}
    wanted = (
        "vllm:websocket_connections_active",
        "vllm:websocket_connections_total",
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "smg_http_requests_total",
        "smg_http_responses_total",
        "smg_router_requests_total",
        "smg_router_errors_total",
    )
    out: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if any(line.startswith(prefix) for prefix in wanted) and (
            "realtime" in line or line.startswith("vllm:")
        ):
            key, _, val = line.rpartition(" ")
            out[key] = val
    return out


def _fetch_workers_load(gateway_base_url: str | None) -> list[dict[str, Any]]:
    if not gateway_base_url:
        return []
    try:
        with urllib.request.urlopen(f"{gateway_base_url.rstrip('/')}/workers", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [
            {
                "id": w.get("id"),
                "url": w.get("url"),
                "load": w.get("load"),
                "is_healthy": w.get("is_healthy"),
            }
            for w in data.get("workers", [])
        ]
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return [{"_error": str(exc)}]


def summarize_sessions(sessions: list[SessionTrace]) -> dict[str, Any]:
    """Compute latency distributions, pass/fail counts, and WER/CER summaries."""
    measured = [s for s in sessions if not s.warmup]
    ok_sessions = [s for s in measured if s.status == "ok"]
    failed_sessions = [s for s in measured if s.status != "ok"]

    open_to_ready = [s.open_to_ready_ms for s in ok_sessions if s.open_to_ready_ms is not None]
    connect_to_created = [
        s.connect_to_session_created_ms
        for s in ok_sessions
        if s.connect_to_session_created_ms is not None
    ]

    ok_turns = [t for s in ok_sessions for t in s.turns if t.status == "ok"]
    speech_to_first = [
        t.speech_to_first_partial_ms for t in ok_turns if t.speech_to_first_partial_ms is not None
    ]
    pre_commit_first = [
        t.speech_to_first_partial_ms
        for t in ok_turns
        if t.speech_to_first_partial_ms is not None and t.first_partial_pre_commit
    ]
    commit_to_final = [t.commit_to_final_ms for t in ok_turns if t.commit_to_final_ms is not None]
    commit_to_ack = [
        t.commit_to_committed_ack_ms for t in ok_turns if t.commit_to_committed_ack_ms is not None
    ]
    pacing_drift = [t.pacing_drift_ms for t in ok_turns if t.pacing_drift_ms is not None]

    # Per-case breakdown.
    by_case: dict[str, list[SessionTrace]] = {}
    for s in measured:
        by_case.setdefault(s.case_id, []).append(s)
    case_summary: dict[str, Any] = {}
    for cid, grp in by_case.items():
        grp_ok = [s for s in grp if s.status == "ok"]
        grp_turns = [t for s in grp_ok for t in s.turns if t.status == "ok"]
        case_summary[cid] = {
            "n_total": len(grp),
            "n_ok": len(grp_ok),
            "n_fail": len(grp) - len(grp_ok),
            "open_to_ready_ms": summarize_distribution(
                [s.open_to_ready_ms for s in grp_ok if s.open_to_ready_ms is not None]
            ),
            "speech_to_first_partial_ms": summarize_distribution(
                [
                    t.speech_to_first_partial_ms
                    for t in grp_turns
                    if t.speech_to_first_partial_ms is not None
                ]
            ),
            "commit_to_final_ms": summarize_distribution(
                [t.commit_to_final_ms for t in grp_turns if t.commit_to_final_ms is not None]
            ),
            "delta_mismatch_count": sum(1 for t in grp_turns if t.delta_matches_final is False),
            "delta_mismatch_ws_norm_count": sum(
                1 for t in grp_turns if t.delta_matches_final_ws_norm is False
            ),
            "duplicate_item_id_count": sum(1 for t in grp_turns if t.duplicate_item_id),
            "failures": [
                {"rep": s.rep, "status": s.status, "error": s.error}
                for s in grp
                if s.status != "ok"
            ],
        }

    # Accuracy: deduplicate by clip_id (rep 0) so repeated core clips do not
    # overweight micro-averaged WER/CER, and separate resampled 24 kHz
    # duplicates when the 16 kHz source clip is also present. Empty-reference
    # clips (e.g. silence_3s) are retained in accuracy_by_language and
    # accuracy_overall so insertion hallucinations are never dropped (with
    # rate=None whenever ref_len == 0); accuracy_labeled_overall excludes them.
    seen_clips: dict[str, TurnTrace] = {}
    for s in sorted(ok_sessions, key=lambda x: x.rep):
        for t in s.turns:
            if t.status == "ok" and t.accuracy is not None and t.clip_id not in seen_clips:
                seen_clips[t.clip_id] = t

    primary_clips = {
        cid: t
        for cid, t in seen_clips.items()
        if not (cid.endswith("_24k") and cid[:-4] in seen_clips)
    }

    acc_by_group: dict[str, dict[str, Any]] = {}
    for t in primary_clips.values():
        acc = t.accuracy
        assert acc is not None
        group_key = f"{t.language or 'unknown'}_{acc['metric']}"
        bucket = acc_by_group.setdefault(
            group_key,
            {
                "metric": acc["metric"],
                "clips": 0,
                "edits": 0,
                "ref_len": 0,
                "subs": 0,
                "dels": 0,
                "ins": 0,
            },
        )
        bucket["clips"] += 1
        bucket["edits"] += acc["edits"]
        bucket["ref_len"] += acc["ref_len"]
        bucket["subs"] += acc["substitutions"]
        bucket["dels"] += acc["deletions"]
        bucket["ins"] += acc["insertions"]
    for bucket in acc_by_group.values():
        bucket["rate"] = (
            round(bucket["edits"] / bucket["ref_len"], 6) if bucket["ref_len"] else None
        )

    overall_acc: dict[str, dict[str, Any]] = {}
    labeled_overall_acc: dict[str, dict[str, Any]] = {}
    for t in primary_clips.values():
        acc = t.accuracy
        assert acc is not None
        m = acc["metric"]
        bucket = overall_acc.setdefault(
            m,
            {
                "clips": 0,
                "edits": 0,
                "ref_len": 0,
                "empty_ref_clips": 0,
                "empty_ref_insertions": 0,
            },
        )
        bucket["clips"] += 1
        bucket["edits"] += acc["edits"]
        bucket["ref_len"] += acc["ref_len"]
        if acc["ref_len"] == 0:
            bucket["empty_ref_clips"] += 1
            bucket["empty_ref_insertions"] += acc["insertions"]
        else:
            lb = labeled_overall_acc.setdefault(m, {"clips": 0, "edits": 0, "ref_len": 0})
            lb["clips"] += 1
            lb["edits"] += acc["edits"]
            lb["ref_len"] += acc["ref_len"]
    for bucket in overall_acc.values():
        bucket["rate"] = (
            round(bucket["edits"] / bucket["ref_len"], 6) if bucket["ref_len"] else None
        )
    for bucket in labeled_overall_acc.values():
        bucket["rate"] = (
            round(bucket["edits"] / bucket["ref_len"], 6) if bucket["ref_len"] else None
        )

    return {
        "n_sessions_total": len(measured),
        "n_sessions_ok": len(ok_sessions),
        "n_sessions_fail": len(failed_sessions),
        "n_turns_ok": len(ok_turns),
        "n_warmup": sum(1 for s in sessions if s.warmup),
        "connect_to_session_created_ms": summarize_distribution(connect_to_created),
        "open_to_ready_ms": summarize_distribution(open_to_ready),
        "speech_to_first_partial_ms": summarize_distribution(speech_to_first),
        "speech_to_first_partial_pre_commit_ms": summarize_distribution(pre_commit_first),
        "commit_to_committed_ack_ms": summarize_distribution(commit_to_ack),
        "commit_to_final_ms": summarize_distribution(commit_to_final),
        "pacing_drift_ms": summarize_distribution(pacing_drift),
        "delta_mismatch_count": sum(1 for t in ok_turns if t.delta_matches_final is False),
        "delta_mismatch_ws_norm_count": sum(
            1 for t in ok_turns if t.delta_matches_final_ws_norm is False
        ),
        "duplicate_item_id_count": sum(1 for t in ok_turns if t.duplicate_item_id),
        "accuracy_by_language": acc_by_group,
        "accuracy_overall": overall_acc,
        "accuracy_labeled_overall": labeled_overall_acc,
        "by_case": case_summary,
        "failures": [
            {
                "case_id": s.case_id,
                "rep": s.rep,
                "status": s.status,
                "error": s.error,
                "error_detail": s.error_detail,
            }
            for s in failed_sessions
        ],
    }


def _make_driver(name: str):
    if name == "vllm":
        return VllmRealtimeDriver()
    if name == "sglang":
        return SglangRealtimeDriver()
    if name == "sdk_model":
        return OpenAISdkRealtimeDriver(connect_mode="model")
    if name == "sdk_intent":
        return OpenAISdkRealtimeDriver(connect_mode="intent")
    raise ValueError(f"Unknown driver: {name!r}")


async def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest)
    audio_dir = Path(args.audio_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    suites = manifest["suites"]
    if args.suite not in suites:
        raise ValueError(f"Unknown suite {args.suite!r}; available: {sorted(suites)}")
    suite_cases = suites[args.suite]
    clips_by_id = {c["id"]: c for c in manifest["clips"]}

    # Collect every selected clip (warmup + suite) and validate sample rate and
    # pinned PCM16 digest before scraping metrics or opening any session.
    selected_ids: list[str] = []
    seen_ids: set[str] = set()
    if args.warmup_clip and not args.no_warmup:
        selected_ids.append(args.warmup_clip)
        seen_ids.add(args.warmup_clip)
    for case in suite_cases:
        for cid in case["clips"]:
            if cid not in seen_ids:
                selected_ids.append(cid)
                seen_ids.add(cid)

    loaded_clips: dict[str, LoadedClip] = {}
    for cid in selected_ids:
        clip = clips_by_id.get(cid)
        if clip is None:
            raise ValueError(f"Unknown clip {cid!r} referenced by suite or warmup")
        path = audio_dir / clip["filename"]
        if not path.exists():
            raise FileNotFoundError(f"Missing audio file for clip {cid!r}: {path}")
        pcm, sr = load_pcm16_wav(path)
        _validate_clip_audio(clip, pcm, sr)
        loaded_clips[cid] = LoadedClip(
            clip_id=cid,
            pcm=pcm,
            sample_rate=sr,
            duration_s=(len(pcm) // 2) / sr,
            language=clip.get("language"),
            metric=clip.get("metric"),
            reference_text=clip.get("reference_text"),
        )

    headers: dict[str, str] = {}
    if args.bearer_token:
        headers["Authorization"] = f"Bearer {args.bearer_token}"

    driver = _make_driver(args.driver)
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    metrics_before = _scrape_metrics(args.metrics_url)
    workers_before = _fetch_workers_load(args.gateway_url)

    sessions: list[SessionTrace] = []
    if args.warmup_clip and not args.no_warmup:
        wclip = loaded_clips[args.warmup_clip]
        print(f"[{args.label}] warmup clip={wclip.clip_id} ({wclip.duration_s:.2f}s)", flush=True)
        wsess = await driver.run_session(
            url=args.url,
            headers=headers,
            model=args.model,
            clips=[wclip],
            case_id=f"warmup_{wclip.clip_id}",
            target_label=args.label,
            rep=0,
            warmup=True,
            frame_ms=args.frame_ms,
            speed=args.speed,
            recv_timeout_s=args.recv_timeout,
            setup_timeout_s=args.setup_timeout,
        )
        sessions.append(wsess)
        print(f"[{args.label}] warmup status={wsess.status} err={wsess.error}", flush=True)

    for case in suite_cases:
        case_id = case["id"]
        clip_ids = case["clips"]
        clips = [loaded_clips[cid] for cid in clip_ids]
        reps = int(case.get("reps", 1))
        if args.max_reps is not None:
            reps = min(reps, args.max_reps)
        for rep in range(reps):
            trace = await driver.run_session(
                url=args.url,
                headers=headers,
                model=args.model,
                clips=clips,
                case_id=case_id,
                target_label=args.label,
                rep=rep,
                warmup=False,
                frame_ms=args.frame_ms,
                speed=args.speed,
                recv_timeout_s=args.recv_timeout,
                setup_timeout_s=args.setup_timeout,
            )
            sessions.append(trace)
            if trace.status == "ok":
                c2f = [t.commit_to_final_ms for t in trace.turns]
                s2fp = [t.speech_to_first_partial_ms for t in trace.turns]
                print(
                    f"[{args.label}] {case_id} rep={rep}: OK ready={trace.open_to_ready_ms}ms "
                    f"s2fp={s2fp}ms c2f={c2f}ms",
                    flush=True,
                )
            else:
                print(
                    f"[{args.label}] {case_id} rep={rep}: {trace.status} err={trace.error}",
                    flush=True,
                )
            if args.inter_session_sleep > 0:
                await asyncio.sleep(args.inter_session_sleep)

    await asyncio.sleep(0.3)
    finished_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    metrics_after = _scrape_metrics(args.metrics_url)
    workers_after = _fetch_workers_load(args.gateway_url)

    payload = {
        "schema_version": 1,
        "label": args.label,
        "driver": args.driver,
        "suite": args.suite,
        "model": args.model,
        "url_redacted": _redact_url(args.url),
        "frame_ms": args.frame_ms,
        "speed": args.speed,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "client_env": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "websockets": _pkg_version("websockets"),
            "openai": _pkg_version("openai"),
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
        },
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "workers_before": workers_before,
        "workers_after": workers_after,
        "summary": summarize_sessions(sessions),
        "sessions": [asdict(s) for s in sessions],
    }
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SMG Realtime paced speech replay harness (#14044)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="Download and synthesize manifest audio clips")
    prep.add_argument("--manifest", required=True, help="Path to replay_manifest.json")
    prep.add_argument("--audio-dir", required=True, help="Output directory for WAV clips")
    prep.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parents[2]),
        help="Repository root for locating repo_fixture clips",
    )

    run = sub.add_parser("run", help="Execute a paced replay suite")
    run.add_argument("--manifest", required=True)
    run.add_argument("--audio-dir", required=True)
    run.add_argument(
        "--driver", required=True, choices=["vllm", "sglang", "sdk_model", "sdk_intent"]
    )
    run.add_argument("--suite", default="full")
    run.add_argument("--label", required=True)
    run.add_argument("--url", required=True)
    run.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    run.add_argument("--bearer-token", default=None)
    run.add_argument("--frame-ms", type=float, default=20.0)
    run.add_argument("--speed", type=float, default=1.0)
    run.add_argument("--recv-timeout", type=float, default=45.0)
    run.add_argument("--setup-timeout", type=float, default=10.0)
    run.add_argument("--warmup-clip", default="mary_8s")
    run.add_argument("--no-warmup", action="store_true")
    run.add_argument("--max-reps", type=int, default=None)
    run.add_argument("--inter-session-sleep", type=float, default=0.1)
    run.add_argument("--metrics-url", default=None)
    run.add_argument("--gateway-url", default=None)
    run.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "prepare":
        report = prepare_audio(
            Path(args.manifest), Path(args.audio_dir), repo_root=Path(args.repo_root)
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "run":
        payload = asyncio.run(run_suite(args))
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{args.label}] wrote {out_path}", flush=True)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
