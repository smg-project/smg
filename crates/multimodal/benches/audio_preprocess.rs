//! Track absolute regressions in Qwen3 resampling and Whisper-compatible log-mel extraction.
//! Run `cargo bench -p llm-multimodal --bench audio_preprocess -- --save-baseline <name>`.
//! Use `--baseline <name>` on a later run. Pin to one core (`taskset -c 0`) on a shared host.
//!
//! Avoid comparing implementations by Criterion ID. Sequential runs can fold changes in host
//! load or memory bandwidth into the ratio. Instead, interleave samples in one process and
//! report the distribution of paired ratios.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use llm_multimodal::audio::{DecodedAudio, Qwen3AudioProcessor};

/// Fixed-seed noise spreads energy across mel bins while keeping inputs identical across runs.
fn waveform(sample_rate: usize, seconds: usize) -> Vec<f32> {
    let n = sample_rate * seconds;
    let mut state = 0x243f_6a88_u32;
    (0..n)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let noise = (state as f32 / u32::MAX as f32) * 2.0 - 1.0;
            (i as f32 * 0.001).sin() * 0.45 + noise * 0.05
        })
        .collect()
}

/// Matching the processor's sample rate skips resampling to isolate STFT and mel projection.
fn bench_log_mel(c: &mut Criterion) {
    let processor = Qwen3AudioProcessor::new();
    let rate = processor.params().sample_rate;
    let mut group = c.benchmark_group("qwen3_audio_log_mel_16khz");
    group
        .sample_size(10)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(3));

    for seconds in [1_usize, 10] {
        let clip = DecodedAudio {
            samples: waveform(rate, seconds),
            sample_rate: rate,
        };
        group.throughput(Throughput::Elements(clip.samples.len() as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{seconds}s")),
            &clip,
            |b, clip| {
                b.iter(|| processor.preprocess_decoded_clips(&[clip]).unwrap());
            },
        );
    }
    group.finish();
}

/// At equal duration, the gap from `qwen3_audio_log_mel_16khz` estimates resampling cost.
fn bench_resample_and_log_mel(c: &mut Criterion) {
    let processor = Qwen3AudioProcessor::new();
    let mut group = c.benchmark_group("qwen3_audio_resample_and_log_mel");
    group
        .sample_size(10)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(5));

    for (rate, seconds) in [(44_100_usize, 1_usize), (44_100, 10), (48_000, 10)] {
        let clip = DecodedAudio {
            samples: waveform(rate, seconds),
            sample_rate: rate,
        };
        group.throughput(Throughput::Elements(clip.samples.len() as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{}khz_{seconds}s", rate / 1000)),
            &clip,
            |b, clip| {
                b.iter(|| processor.preprocess_decoded_clips(&[clip]).unwrap());
            },
        );
    }
    group.finish();
}

/// Each clip contributes its own frames even though the batch is as wide as the longest clip.
fn bench_ragged_batch(c: &mut Criterion) {
    let processor = Qwen3AudioProcessor::new();
    let rate = processor.params().sample_rate;
    let clips: Vec<DecodedAudio> = [5_usize, 2, 1]
        .iter()
        .map(|seconds| DecodedAudio {
            samples: waveform(rate, *seconds),
            sample_rate: rate,
        })
        .collect();

    let mut group = c.benchmark_group("qwen3_audio_ragged_batch");
    group
        .sample_size(10)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(3));
    let borrowed: Vec<&DecodedAudio> = clips.iter().collect();
    group.bench_function("5s_2s_1s", |b| {
        b.iter(|| processor.preprocess_decoded_clips(&borrowed).unwrap());
    });
    group.finish();
}

criterion_group!(
    audio,
    bench_log_mel,
    bench_resample_and_log_mel,
    bench_ragged_batch
);
criterion_main!(audio);
