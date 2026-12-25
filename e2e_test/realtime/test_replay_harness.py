"""Unit tests for the Realtime replay harness helpers (#14044).

Covers tag stripping, text normalization, WER/CER scoring, 20 ms PCM frame
slicing, percentile/distribution summaries, and resampling verification without
requiring a GPU worker or network access.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from .replay_harness import (
    compute_error_rate,
    load_pcm16_wav,
    normalize_text,
    percentile,
    resample_pcm16,
    slice_pcm_frames,
    strip_asr_tags,
    summarize_distribution,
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
