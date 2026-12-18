//! Cross-thread `F32_SHELF` reuse pins for audio processors in their own
//! process so no concurrent `--lib` test can race the process-wide shelf.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use llm_multimodal::{
    audio::{
        AudioPreProcessor, DecodedAudio, NemotronTranscribeAudioProcessor, ParakeetAudioProcessor,
    },
    buffer_pool,
    encoder_inputs::{EncoderDtype, EncoderInput},
    types::{AudioClip, AudioSource},
};
use ndarray::{ArrayD, IxDyn};
use serde_json::json;

/// Serializes the tests inside this binary on the process-wide `F32_SHELF`.
static SHELF_GUARD: Mutex<()> = Mutex::new(());

fn clear_shelf() {
    buffer_pool::trim_if_quiet();
    buffer_pool::trim_if_quiet();
}

/// Plants a `NaN`-filled `Vec<f32>` of `elem_len` on `F32_SHELF` from a fresh
/// consumer thread using only public APIs, returning its allocation address.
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

/// Pins Parakeet cross-thread poisoned-shelf reuse and shorter-clip truncation.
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

    // Gateway wire drop on a separate worker returns the buffer to F32_SHELF.
    std::thread::spawn(move || {
        let wire = out1
            .encoder_input
            .into_wire_bytes_as(EncoderDtype::Float32)
            .unwrap();
        drop(wire);
    })
    .join()
    .unwrap();

    // Shorter 22 s clip reuses the 30 s shelf buffer and truncates to its length.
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

/// Pins Nemotron cross-thread poisoned-shelf reuse and right-padded batches.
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

    // Poison shelf at batch size and verify right-padded tail zeros overwrite NaN.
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
