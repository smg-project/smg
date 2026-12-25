use base64::{engine::general_purpose::STANDARD, Engine as _};
use smg_worker::realtime::RealtimeSessionLimits;

use super::super::audio::{decode_pcm16_base64, effective_audio_chunk_bytes, AudioPipeline};

#[test]
fn decode_rejects_empty_malformed_unpadded_whitespace_url_safe_and_odd_bytes() {
    assert_eq!(
        decode_pcm16_base64("", 1024).unwrap_err().code,
        "invalid_audio_data"
    );
    assert_eq!(
        decode_pcm16_base64("!!!=", 1024).unwrap_err().code,
        "invalid_audio_data"
    );
    assert_eq!(
        decode_pcm16_base64("AAA", 1024).unwrap_err().code,
        "invalid_audio_data"
    );
    assert_eq!(
        decode_pcm16_base64("AA A=", 1024).unwrap_err().code,
        "invalid_audio_data"
    );
    assert_eq!(
        decode_pcm16_base64("AA==", 1024).unwrap_err().code,
        "invalid_audio_data"
    );
    assert_eq!(
        decode_pcm16_base64("AAB=", 1024).unwrap_err().code,
        "invalid_audio_data"
    );
    assert_eq!(
        decode_pcm16_base64("-_==", 1024).unwrap_err().code,
        "invalid_audio_data"
    );
    assert_eq!(
        decode_pcm16_base64("AAAA", 1024).unwrap_err().code,
        "invalid_audio_data"
    );

    let valid = STANDARD.encode([1_u8, 2, 3, 4]);
    assert_eq!(decode_pcm16_base64(&valid, 1024).unwrap(), vec![1, 2, 3, 4]);
    assert_eq!(
        decode_pcm16_base64(&valid, 2).unwrap_err().code,
        "frame_too_large"
    );
}

#[test]
fn effective_chunk_bytes_respects_frame_overhead_and_even_alignment() {
    let mut limits = RealtimeSessionLimits {
        max_frame_bytes: 200,
        max_audio_chunk_bytes: 180,
        ..Default::default()
    };
    assert_eq!(effective_audio_chunk_bytes(limits), Some(136));

    limits.max_frame_bytes = 201;
    assert_eq!(effective_audio_chunk_bytes(limits), Some(136));

    limits.max_frame_bytes = 65;
    assert_eq!(effective_audio_chunk_bytes(limits), None);
}

#[test]
fn passthrough_and_resampling_pipeline_chunk_and_flush_cleanly() {
    let limits = RealtimeSessionLimits {
        max_frame_bytes: 128,
        max_audio_chunk_bytes: 16,
        ..Default::default()
    };

    let mut pass = AudioPipeline::new(16_000, 16_000, limits, 1024).unwrap();
    let raw: Vec<u8> = (0_u8..40).collect();
    let chunks = pass.append_base64(&STANDARD.encode(&raw)).unwrap();
    assert_eq!(chunks.len(), 3);
    assert_eq!(
        chunks.iter().map(|c| c.bytes.len()).collect::<Vec<_>>(),
        vec![16, 16, 8]
    );
    let joined: Vec<u8> = chunks
        .iter()
        .flat_map(|c| c.bytes.iter().copied())
        .collect();
    assert_eq!(joined, raw);
    assert!(pass.flush().unwrap().is_empty());

    let mut rs =
        AudioPipeline::new(24_000, 16_000, RealtimeSessionLimits::default(), 4096).unwrap();
    let one_sample = STANDARD.encode(1000_i16.to_le_bytes());
    let early = rs.append_base64(&one_sample).unwrap();
    assert!(early.is_empty());
    assert!(rs.has_buffered());
    let flushed = rs.flush().unwrap();
    assert_eq!(flushed.iter().map(|c| c.samples).sum::<u64>(), 1);
    assert!(!rs.has_buffered());

    let mut total_out = 0_u64;
    let pcm_480: Vec<u8> = (0..480)
        .flat_map(|i| {
            let s = (((i as f32) * 0.1).sin() * 16_000.0) as i16;
            s.to_le_bytes()
        })
        .collect();
    for chunk in rs.append_base64(&STANDARD.encode(&pcm_480)).unwrap() {
        total_out += chunk.samples;
    }
    for chunk in rs.flush().unwrap() {
        total_out += chunk.samples;
    }
    assert_eq!(total_out, 320);
}

#[test]
fn rejected_append_does_not_mutate_buffer_state() {
    let limits = RealtimeSessionLimits {
        max_buffered_bytes: 640,
        ..Default::default()
    };
    let mut rs = AudioPipeline::new(24_000, 16_000, limits, 4096).unwrap();
    let ok_240 = STANDARD.encode(vec![0_u8; 480]);
    let first: u64 = rs
        .append_base64(&ok_240)
        .unwrap()
        .iter()
        .map(|c| c.samples)
        .sum();
    let too_big = STANDARD.encode(vec![0_u8; 1000]);
    assert_eq!(
        rs.append_base64(&too_big).unwrap_err().code,
        "buffer_exceeded"
    );
    assert_eq!(
        rs.append_base64("not-base64").unwrap_err().code,
        "invalid_audio_data"
    );
    let second: u64 = rs
        .append_base64(&ok_240)
        .unwrap()
        .iter()
        .map(|c| c.samples)
        .sum();
    let flushed: u64 = rs.flush().unwrap().iter().map(|c| c.samples).sum();
    assert_eq!(first + second + flushed, 320);
}

#[test]
fn deferred_projection_accounts_for_upsampling_downsampling_and_flush_tail() {
    let cap = 1024 * 1024;
    let limits = RealtimeSessionLimits {
        max_buffered_bytes: 8 * 1024 * 1024,
        max_buffered_audio_ms: 120_000,
        ..Default::default()
    };

    let mut up = AudioPipeline::new(16_000, 24_000, limits, 512 * 1024).unwrap();
    let chunk_384k = STANDARD.encode(vec![0_u8; 384_000]);
    assert_eq!(
        up.projected_additional_worker_bytes(192_000).unwrap(),
        576_000
    );
    let mut deferred = up
        .append_base64_within(&chunk_384k, cap)
        .unwrap()
        .iter()
        .map(|c| c.bytes.len())
        .sum::<usize>();
    assert_eq!(deferred, up.emitted_worker_bytes());
    let err = up
        .append_base64_within(&chunk_384k, cap - deferred)
        .unwrap_err();
    assert_eq!(err.code, "buffer_exceeded");
    deferred += up
        .flush()
        .unwrap()
        .iter()
        .map(|c| c.bytes.len())
        .sum::<usize>();
    assert_eq!(deferred, 576_000);

    let mut down = AudioPipeline::new(24_000, 16_000, limits, 512 * 1024).unwrap();
    let chunk_480k = STANDARD.encode(vec![0_u8; 480_000]);
    assert_eq!(
        down.projected_additional_worker_bytes(240_000).unwrap(),
        320_000
    );
    let mut down_deferred = 0_usize;
    for _ in 0..3 {
        down_deferred += down
            .append_base64_within(&chunk_480k, cap - down_deferred)
            .unwrap()
            .iter()
            .map(|c| c.bytes.len())
            .sum::<usize>();
    }
    down_deferred += down
        .flush()
        .unwrap()
        .iter()
        .map(|c| c.bytes.len())
        .sum::<usize>();
    assert_eq!(down_deferred, 960_000);

    let mut tail = AudioPipeline::new(16_000, 24_000, limits, 1024).unwrap();
    let one_sample = STANDARD.encode(123_i16.to_le_bytes());
    assert_eq!(tail.projected_additional_worker_bytes(1).unwrap(), 4);
    assert_eq!(
        tail.append_base64_within(&one_sample, 2).unwrap_err().code,
        "buffer_exceeded"
    );
    assert!(!tail.has_buffered());
    let emitted = tail.append_base64_within(&one_sample, 4).unwrap();
    let tail_bytes: usize = emitted
        .iter()
        .chain(tail.flush().unwrap().iter())
        .map(|c| c.bytes.len())
        .sum();
    assert_eq!(tail_bytes, 4);
}
