//! Runs in its own process so no concurrent `--lib` test can race the process-wide `F32_SHELF`,
//! and declares the counting allocator for audio shelf allocation pins.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use common::counting_alloc::{counted, refuse, Counting};
use llm_multimodal::{
    audio::{
        AudioPreProcessor, DecodedAudio, MuseSparkAudioProcessor, NemotronTranscribeAudioProcessor,
        ParakeetAudioProcessor,
    },
    buffer_pool,
    encoder_inputs::{EncoderDtype, EncoderInput},
    error::TransformError,
    types::{AudioClip, AudioSource},
};
use ndarray::{ArrayD, IxDyn};
use serde_json::json;

#[global_allocator]
static GLOBAL: Counting = Counting;

static SHELF_GUARD: Mutex<()> = Mutex::new(());

fn clear_shelf() {
    buffer_pool::trim_if_quiet();
    buffer_pool::trim_if_quiet();
}

fn plant_poisoned_on_shelf(elem_len: usize) -> usize {
    std::thread::spawn(move || {
        let dirty = vec![f32::NAN; elem_len];
        let ptr = dirty.as_ptr() as usize;
        let arr = ArrayD::from_shape_vec(IxDyn(&[elem_len]), dirty).unwrap();
        let _ = EncoderInput::F32(arr)
            .into_bytes_as(EncoderDtype::Float32)
            .unwrap();
        ptr
    })
    .join()
    .unwrap()
}

fn make_clip(samples: Vec<f32>) -> Arc<AudioClip> {
    Arc::new(AudioClip::new(
        Bytes::new(),
        DecodedAudio {
            samples,
            sample_rate: 16_000,
        },
        AudioSource::InlineBytes,
        String::new(),
    ))
}

fn nemotron_processor() -> NemotronTranscribeAudioProcessor {
    NemotronTranscribeAudioProcessor::from_config(&json!({
        "perception": { "preprocessor": { "sample_rate": 16_000 } }
    }))
    .unwrap()
}

#[test]
fn parakeet_cross_thread_poisoned_shelf_and_shorter_clip_match_fresh() {
    let _guard = SHELF_GUARD.lock().unwrap_or_else(PoisonError::into_inner);
    clear_shelf();
    let clip_30 = make_clip(
        (0..16_000 * 30)
            .map(|i| (i as f32 * 0.017).sin() * 0.4)
            .collect(),
    );
    let clip_22 = make_clip(
        (0..16_000 * 22)
            .map(|i| (i as f32 * 0.019).cos() * 0.35)
            .collect(),
    );
    let processor = ParakeetAudioProcessor::default();
    let fresh_30: Vec<u32> = processor
        .preprocess(std::slice::from_ref(&clip_30))
        .unwrap()
        .encoder_input
        .as_f32()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let fresh_22: Vec<u32> = processor
        .preprocess(std::slice::from_ref(&clip_22))
        .unwrap()
        .encoder_input
        .as_f32()
        .iter()
        .map(|v| v.to_bits())
        .collect();

    let dirty_ptr = plant_poisoned_on_shelf(fresh_30.len());
    let (out1, ptr1) = std::thread::spawn({
        let clip_30 = Arc::clone(&clip_30);
        move || {
            let proc = ParakeetAudioProcessor::default();
            let out = proc.preprocess(std::slice::from_ref(&clip_30)).unwrap();
            let ptr = out.encoder_input.as_f32().as_slice().unwrap().as_ptr() as usize;
            (out, ptr)
        }
    })
    .join()
    .unwrap();
    assert_eq!(ptr1, dirty_ptr, "must reuse shelf buffer across threads");
    let bits1: Vec<u32> = out1
        .encoder_input
        .as_f32()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(bits1, fresh_30);

    std::thread::spawn(move || {
        let wire = out1
            .encoder_input
            .into_wire_bytes_as(EncoderDtype::Float32)
            .unwrap();
        drop(wire);
    })
    .join()
    .unwrap();

    let (bits2, ptr2) = std::thread::spawn(move || {
        let proc = ParakeetAudioProcessor::default();
        let out = proc.preprocess(std::slice::from_ref(&clip_22)).unwrap();
        let ptr = out.encoder_input.as_f32().as_slice().unwrap().as_ptr() as usize;
        let bits: Vec<u32> = out
            .encoder_input
            .as_f32()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        (bits, ptr)
    })
    .join()
    .unwrap();
    assert_eq!(
        ptr2, dirty_ptr,
        "shorter clip must reuse wire-dropped shelf buffer"
    );
    assert_eq!(bits2, fresh_22);
    clear_shelf();
}

#[test]
fn nemotron_transcribe_cross_thread_poisoned_shelf_and_padded_batch_match_fresh() {
    let _guard = SHELF_GUARD.lock().unwrap_or_else(PoisonError::into_inner);
    clear_shelf();
    let clip_a = make_clip(
        (0..16_000 * 30)
            .map(|i| (i as f32 * 0.011).cos() * 0.4)
            .collect(),
    );
    let clip_b = make_clip(
        (0..16_000 * 10)
            .map(|i| (i as f32 * 0.017).sin() * 0.3)
            .collect(),
    );
    let processor = nemotron_processor();
    let fresh_single: Vec<u32> = processor
        .preprocess(std::slice::from_ref(&clip_a))
        .unwrap()
        .encoder_input
        .as_f32()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let fresh_batch: Vec<u32> = processor
        .preprocess(&[Arc::clone(&clip_b), Arc::clone(&clip_a)])
        .unwrap()
        .encoder_input
        .as_f32()
        .iter()
        .map(|v| v.to_bits())
        .collect();

    let dirty_ptr = plant_poisoned_on_shelf(fresh_single.len());
    let (out1, ptr1) = std::thread::spawn({
        let clip_a = Arc::clone(&clip_a);
        move || {
            let proc = nemotron_processor();
            let out = proc.preprocess(std::slice::from_ref(&clip_a)).unwrap();
            let ptr = out.encoder_input.as_f32().as_slice().unwrap().as_ptr() as usize;
            (out, ptr)
        }
    })
    .join()
    .unwrap();
    assert_eq!(ptr1, dirty_ptr, "must reuse shelf buffer across threads");
    let bits1: Vec<u32> = out1
        .encoder_input
        .as_f32()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(bits1, fresh_single);

    std::thread::spawn(move || {
        let wire = out1
            .encoder_input
            .into_wire_bytes_as(EncoderDtype::Float32)
            .unwrap();
        drop(wire);
    })
    .join()
    .unwrap();

    let (bits2, ptr2) = std::thread::spawn({
        let clip_a = Arc::clone(&clip_a);
        move || {
            let proc = nemotron_processor();
            let out = proc.preprocess(std::slice::from_ref(&clip_a)).unwrap();
            let ptr = out.encoder_input.as_f32().as_slice().unwrap().as_ptr() as usize;
            let bits: Vec<u32> = out
                .encoder_input
                .as_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            (bits, ptr)
        }
    })
    .join()
    .unwrap();
    assert_eq!(ptr2, dirty_ptr, "must reuse wire-dropped buffer via shelf");
    assert_eq!(bits2, fresh_single);

    let batch_ptr = plant_poisoned_on_shelf(fresh_batch.len());
    let (bits_b, ptr_b) = std::thread::spawn(move || {
        let proc = nemotron_processor();
        let out = proc.preprocess(&[clip_b, clip_a]).unwrap();
        let ptr = out.encoder_input.as_f32().as_slice().unwrap().as_ptr() as usize;
        let bits: Vec<u32> = out
            .encoder_input
            .as_f32()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        (bits, ptr)
    })
    .join()
    .unwrap();
    assert_eq!(ptr_b, batch_ptr, "batch must reuse poisoned shelf buffer");
    assert_eq!(bits_b, fresh_batch);
    let pad_start = 16_000 * 10;
    let row_width = 16_000 * 30;
    assert!(
        bits_b[pad_start..row_width]
            .iter()
            .all(|&b| b == 0.0_f32.to_bits()),
        "right-padded tail must be zero-filled over NaN"
    );
    clear_shelf();
}

fn run_nemotron_non_native_shelf_reuse(requests: usize) {
    let _guard = SHELF_GUARD.lock().unwrap_or_else(PoisonError::into_inner);
    for rate in [48_000_usize, 44_100] {
        clear_shelf();
        let clip_non_native = Arc::new(AudioClip::new(
            Bytes::new(),
            DecodedAudio {
                samples: (0..rate * 30)
                    .map(|i| (i as f32 * 0.013).sin() * 0.4)
                    .collect(),
                sample_rate: rate,
            },
            AudioSource::InlineBytes,
            String::new(),
        ));
        let fresh_bits: Vec<u32> = nemotron_processor()
            .preprocess(std::slice::from_ref(&clip_non_native))
            .unwrap()
            .encoder_input
            .as_f32()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let expected_len = fresh_bits.len();
        assert_eq!(expected_len, 16_000 * 30, "rate={rate} fresh length");
        clear_shelf();

        let shelf_cap = expected_len + 4_096;
        let dirty_ptr = plant_poisoned_on_shelf(shelf_cap);
        for req in 0..requests {
            let clip = Arc::clone(&clip_non_native);
            let (out, ptr) = std::thread::spawn(move || {
                let proc = nemotron_processor();
                let out = proc.preprocess(std::slice::from_ref(&clip)).unwrap();
                let ptr = out.encoder_input.as_f32().as_slice().unwrap().as_ptr() as usize;
                (out, ptr)
            })
            .join()
            .unwrap();
            assert_eq!(
                ptr, dirty_ptr,
                "rate={rate} req={req} must reuse single shelf buffer"
            );
            if req == 0 || req + 1 == requests {
                let bits: Vec<u32> = out
                    .encoder_input
                    .as_f32()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(bits.len(), expected_len, "rate={rate} req={req} length");
                assert!(
                    bits.iter().all(|&b| !f32::from_bits(b).is_nan()),
                    "rate={rate} req={req} must contain no NaN"
                );
                assert_eq!(
                    bits, fresh_bits,
                    "rate={rate} req={req} must match fresh unpoisoned bits"
                );
            }
            std::thread::spawn(move || {
                let wire = out
                    .encoder_input
                    .into_wire_bytes_as(EncoderDtype::Float32)
                    .unwrap();
                drop(wire);
            })
            .join()
            .unwrap();
        }
        let _ = buffer_pool::trim_if_quiet();
        let freed = buffer_pool::trim_if_quiet();
        assert_eq!(
            freed,
            shelf_cap * size_of::<f32>(),
            "rate={rate}: exactly one shelf buffer must remain after {requests} wire-dropped requests"
        );
        clear_shelf();
    }
}

#[test]
fn nemotron_transcribe_non_native_single_clip_reuses_shelf() {
    run_nemotron_non_native_shelf_reuse(4);
}

#[test]
fn nemotron_transcribe_non_native_shelf_reuse_catches_periodic_leak_over_16_cycles() {
    let _guard = SHELF_GUARD.lock().unwrap_or_else(PoisonError::into_inner);
    clear_shelf();
    // 8 kHz -> 16 kHz at 131,072 samples yields exact 262,144 floats (1 MiB = SHELF_FLOOR).
    let clip = Arc::new(AudioClip::new(
        Bytes::new(),
        DecodedAudio {
            samples: (0..131_072)
                .map(|i| (i as f32 * 0.013).sin() * 0.4)
                .collect(),
            sample_rate: 8_000,
        },
        AudioSource::InlineBytes,
        String::new(),
    ));
    let expected_len = 262_144;
    let shelf_cap = expected_len;
    let dirty_ptr = plant_poisoned_on_shelf(shelf_cap);
    let proc = nemotron_processor();
    for req in 0..16 {
        let out = proc.preprocess(std::slice::from_ref(&clip)).unwrap();
        let ptr = out.encoder_input.as_f32().as_slice().unwrap().as_ptr() as usize;
        assert_eq!(
            ptr, dirty_ptr,
            "8 kHz 1 MiB cycle {req} must reuse single shelf buffer"
        );
        let wire = out
            .encoder_input
            .into_wire_bytes_as(EncoderDtype::Float32)
            .unwrap();
        drop(wire);
    }
    let _ = buffer_pool::trim_if_quiet();
    assert_eq!(
        buffer_pool::trim_if_quiet(),
        shelf_cap * size_of::<f32>(),
        "exactly one 1 MiB shelf buffer must remain after 16 cycles"
    );
    clear_shelf();
}

#[test]
fn nemotron_transcribe_refused_shelf_slot_preserves_error_and_held_accounting() {
    let _guard = SHELF_GUARD.lock().unwrap_or_else(PoisonError::into_inner);
    clear_shelf();
    let processor = nemotron_processor();
    // Coprime 257 Hz x 4,369 samples fails kernel construction after taking a 272,000-f32 buffer.
    let bad_rate_clip = DecodedAudio {
        samples: (0..257 * 17)
            .map(|i| (i as f32 * 0.013).sin() * 0.4)
            .collect(),
        sample_rate: 257,
    };
    let expected_len = (bad_rate_clip.samples.len() * 16_000).div_ceil(257);
    let expected_bytes = expected_len * size_of::<f32>();

    let slot_size = counted(|| {
        let mut v: Vec<Vec<f32>> = std::hint::black_box(Vec::new());
        v.try_reserve(1).expect("probe slot reserve");
        v
    })
    .1
    .bytes;
    assert!(slot_size > 0, "slot reserve probe must allocate");

    // Control without refusal: after one trim empties `came_back`, failing request returns buffer.
    let _ = plant_poisoned_on_shelf(expected_len);
    assert_eq!(buffer_pool::trim_if_quiet(), 0);
    let ctrl_err = processor
        .preprocess_decoded(std::slice::from_ref(&bad_rate_clip))
        .unwrap_err();
    assert!(
        matches!(&ctrl_err, TransformError::ShapeError(m) if m.contains("no resampling kernel")),
        "control error expected kernel size error, got {ctrl_err:?}"
    );
    assert_eq!(
        buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet(),
        expected_bytes,
        "unrefused post-trim error must return buffer to shelf"
    );

    // Refused slot: `came_back.try_reserve(1)` fails; original error returns and buffer drops.
    let _ = plant_poisoned_on_shelf(expected_len);
    assert_eq!(buffer_pool::trim_if_quiet(), 0);
    let err = {
        let _refusal = refuse(slot_size);
        processor
            .preprocess_decoded(std::slice::from_ref(&bad_rate_clip))
            .unwrap_err()
    };
    assert!(
        matches!(&err, TransformError::ShapeError(m) if m.contains("no resampling kernel")),
        "refused shelf slot must preserve original kernel error, got {err:?}"
    );
    assert_eq!(
        buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet(),
        0,
        "refused shelf slot must drop buffer instead of parking (proves refusal branch reached)"
    );

    // Full-bound check: if `held` leaked on the refused slot, a 256 MiB buffer would be turned away.
    let bound_elems = (256 << 20) / size_of::<f32>();
    std::thread::spawn(move || {
        let mut buf = Vec::with_capacity(bound_elems);
        buf.push(0.0_f32);
        assert_eq!(
            buf.capacity(),
            bound_elems,
            "full-bound reservation capacity"
        );
        let arr = ArrayD::from_shape_vec(IxDyn(&[1]), buf).unwrap();
        let _ = EncoderInput::F32(arr)
            .into_bytes_as(EncoderDtype::Float32)
            .unwrap();
    })
    .join()
    .unwrap();
    assert_eq!(
        buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet(),
        256 << 20,
        "full 256 MiB shelf bound must still park after refused slot (no held leak)"
    );
    clear_shelf();
}

#[test]
#[ignore = "200-request release soak (~3s in --release): cargo test --release -p llm-multimodal --test audio_shelf_reuse -- --ignored"]
fn nemotron_transcribe_non_native_single_clip_reuses_shelf_over_200_requests() {
    run_nemotron_non_native_shelf_reuse(200);
}

#[test]
fn nemotron_transcribe_single_resampled_clip_allocates_no_second_waveform_buffer() {
    let _guard = SHELF_GUARD.lock().unwrap_or_else(PoisonError::into_inner);
    let cfg = json!({
        "audio_config": {
            "preprocessor": {"sample_rate": 16000, "hop_length": 160, "n_fft": 512},
            "asr_encoder": {"subsampling_factor": 8}
        }
    });
    let processor = NemotronTranscribeAudioProcessor::from_config(&cfg).expect("nemotron");
    #[cfg(target_arch = "x86_64")]
    let uses_convolve_rows =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let uses_convolve_rows = false;

    for rate in [48_000_usize, 44_100] {
        clear_shelf();
        let clip = DecodedAudio {
            samples: (0..rate * 30)
                .map(|i| (i as f32 * 0.013).sin() * 0.4)
                .collect(),
            sample_rate: rate,
        };

        std::thread::scope(|s| {
            s.spawn(|| {
                let warm = processor
                    .preprocess_decoded(std::slice::from_ref(&clip))
                    .expect("warm");
                drop(
                    warm.encoder_input
                        .into_wire_bytes_as(EncoderDtype::Float32)
                        .expect("warm wire"),
                );
            })
            .join()
            .expect("warm thread");
        });

        let (out, count) = std::thread::scope(|s| {
            s.spawn(|| {
                counted(|| {
                    processor
                        .preprocess_decoded(std::slice::from_ref(&clip))
                        .expect("single 30 s clip")
                })
            })
            .join()
            .expect("counted thread")
        });
        if uses_convolve_rows {
            assert_eq!(
                count.large, 0,
                "rate={rate}: warm single clip must not allocate a second 1.92 MB waveform buffer: {count:?}"
            );
            assert!(
                count.bytes < 192 * 1024,
                "rate={rate}: warm single clip allocated {} B beyond tile scratch: {count:?}",
                count.bytes
            );
        } else {
            // Without AVX2+FMA `convolve_blocks` allocates one padded input buffer and no second output.
            let padded_input_bytes = (rate * 30 + 600) * size_of::<f32>();
            assert_eq!(
                count.large, 1,
                "rate={rate}: without AVX2+FMA only the padded input buffer should be large: {count:?}"
            );
            assert!(
                count.bytes < padded_input_bytes + 64 * 1024,
                "rate={rate}: without AVX2+FMA allocated {} B beyond padded input buffer: {count:?}",
                count.bytes
            );
        }
        assert_eq!(
            out.encoder_input.as_f32().len(),
            16_000 * 30,
            "rate={rate}: output length"
        );
        std::thread::scope(|s| {
            s.spawn(move || {
                drop(
                    out.encoder_input
                        .into_wire_bytes_as(EncoderDtype::Float32)
                        .expect("wire"),
                );
            })
            .join()
            .expect("drop thread");
        });
        let _ = buffer_pool::trim_if_quiet();
        assert_eq!(
            buffer_pool::trim_if_quiet(),
            16_000 * 30 * size_of::<f32>(),
            "rate={rate}: exactly one shelf buffer must stay parked"
        );
        assert_eq!(buffer_pool::trim_if_quiet(), 0, "rate={rate}: shelf empty");
    }
}

#[test]
fn muse_spark_shelf_direct_resample_reuses_poisoned_lease_and_bounds_memory() {
    let _guard = SHELF_GUARD.lock().unwrap_or_else(PoisonError::into_inner);
    clear_shelf();

    let processor = MuseSparkAudioProcessor::default();
    // Output lengths are right-padded to whole `samples_per_token` (1,920) tokens:
    // 30 s -> 720,000 = 375 * 1,920; 15 s -> ceil(360,000 / 1,920) * 1,920 = 360,960.
    for (rate, secs, unpadded_len, expected_len) in [
        (16_000_usize, 30_usize, 720_000_usize, 720_000_usize),
        (44_100, 15, 360_000, 360_960),
        (48_000, 30, 720_000, 720_000),
        (8_000, 15, 360_000, 360_960),
    ] {
        clear_shelf();
        let expected_bytes = expected_len * size_of::<f32>();
        let clip = DecodedAudio {
            samples: (0..rate * secs)
                .map(|i| (i as f32 * 0.013).sin() * 0.4)
                .collect(),
            sample_rate: rate,
        };

        let fresh_bits: Vec<u32> = std::thread::scope(|s| {
            s.spawn(|| {
                processor
                    .preprocess_decoded(std::slice::from_ref(&clip))
                    .expect("fresh")
                    .encoder_input
                    .as_f32()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            })
            .join()
            .expect("fresh thread")
        });
        assert_eq!(fresh_bits.len(), expected_len, "rate={rate}: len");

        let dirty_ptr = plant_poisoned_on_shelf(expected_len);
        let (out, count) = std::thread::scope(|s| {
            s.spawn(|| {
                counted(|| {
                    processor
                        .preprocess_decoded(std::slice::from_ref(&clip))
                        .expect("warm 30 s clip")
                })
            })
            .join()
            .expect("counted thread")
        });
        let arr = out.encoder_input.as_f32();
        let slice = arr.as_slice().expect("contiguous");
        assert_eq!(
            slice.len(),
            expected_len,
            "rate={rate}: warm output length must include right padding"
        );
        assert_eq!(
            slice.as_ptr() as usize,
            dirty_ptr,
            "rate={rate}: must write straight into poisoned shelf lease"
        );
        assert!(
            slice
                .iter()
                .zip(&fresh_bits)
                .all(|(v, &want)| v.to_bits() == want),
            "rate={rate}: poisoned lease output differs from fresh"
        );
        assert!(
            slice[unpadded_len..].iter().all(|v| v.to_bits() == 0),
            "rate={rate}: right-padding tail must overwrite poison with zero"
        );
        assert!(
            count.bytes < expected_bytes / 2,
            "rate={rate}: warm request allocated {} B (must not allocate output buffer): {count:?}",
            count.bytes
        );

        std::thread::scope(|s| {
            s.spawn(move || {
                drop(
                    out.encoder_input
                        .into_wire_bytes_as(EncoderDtype::Float32)
                        .expect("wire"),
                );
            })
            .join()
            .expect("drop thread");
        });
        assert_eq!(buffer_pool::trim_if_quiet(), 0, "rate={rate}: first tick");
        assert_eq!(
            buffer_pool::trim_if_quiet(),
            expected_bytes,
            "rate={rate}: exactly one shelf buffer parked"
        );
        assert_eq!(buffer_pool::trim_if_quiet(), 0, "rate={rate}: drained");
    }

    let burst_secs = 15_usize;
    let burst_bytes = 360_960 * size_of::<f32>();
    let clip_16k = DecodedAudio {
        samples: (0..16_000 * burst_secs)
            .map(|i| (i as f32 * 0.011).sin() * 0.35)
            .collect(),
        sample_rate: 16_000,
    };
    for burst in [1_usize, 4, 16] {
        clear_shelf();
        let outputs: Vec<_> = (0..burst)
            .map(|_| {
                std::thread::scope(|s| {
                    s.spawn(|| {
                        processor
                            .preprocess_decoded(std::slice::from_ref(&clip_16k))
                            .expect("burst")
                    })
                    .join()
                    .expect("burst thread")
                })
            })
            .collect();
        for out in outputs {
            std::thread::scope(|s| {
                s.spawn(move || {
                    drop(
                        out.encoder_input
                            .into_wire_bytes_as(EncoderDtype::Float32)
                            .expect("wire"),
                    );
                })
                .join()
                .expect("drop thread");
            });
        }
        assert_eq!(buffer_pool::trim_if_quiet(), 0, "burst={burst}: tick 1");
        let freed = buffer_pool::trim_if_quiet();
        assert_eq!(
            freed,
            burst * burst_bytes,
            "burst={burst}: expected exact burst parking"
        );
        assert!(
            freed <= buffer_pool::BOUND,
            "burst={burst}: held {freed} > existing shelf bound {}",
            buffer_pool::BOUND
        );
        assert_eq!(buffer_pool::trim_if_quiet(), 0, "burst={burst}: drained");
    }
}
