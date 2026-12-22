//! Allocation pins for the AVX2 stride-2 exact audio resampling strip scratch.
//! Runs in its own binary so counting-allocator measurements stay isolated.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::{Mutex, MutexGuard, PoisonError};

use common::counting_alloc::{counted, Counting};

#[global_allocator]
static GLOBAL: Counting = Counting;

static WINDOW: Mutex<()> = Mutex::new(());

fn window() -> MutexGuard<'static, ()> {
    WINDOW.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn muse_spark_multi_strip_stride2_avoids_per_strip_allocations() {
    use std::process::Command;

    use common::counting_alloc::{record, recorded};
    use llm_multimodal::audio::{DecodedAudio, MuseSparkAudioProcessor};

    const CHILD: &str = "SMG_MUSE_SPARK_STRIDE2_PIN_CHILD";
    const PINNED_CAP_BYTES: usize = 2 * 1024 * 1024;
    let Some(completed) = std::env::var_os(CHILD) else {
        // Pin SMG_AUDIO_MAX_DECODED_BYTES in a child process so a low host cap cannot refuse
        // the 8-strip 16 kHz clip (1,572,864 resampled bytes).
        let dir = tempfile::tempdir().expect("completion directory");
        let completed = dir.path().join("completed");
        let output = Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "muse_spark_multi_strip_stride2_avoids_per_strip_allocations",
                "--nocapture",
            ])
            .env(CHILD, &completed)
            .env("SMG_AUDIO_MAX_DECODED_BYTES", PINNED_CAP_BYTES.to_string())
            .output()
            .expect("run muse_spark stride2 pin child");
        assert!(
            output.status.success(),
            "muse_spark stride2 child failed ({}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            completed.exists(),
            "muse_spark stride2 child did not finish"
        );
        return;
    };

    let _window = window();
    let processor = MuseSparkAudioProcessor::default();
    for sample_rate in [48_000_usize, 16_000] {
        // Warm the exact polyphase kernel cache before counting allocations.
        let warm = DecodedAudio {
            samples: vec![0.1_f32; 64],
            sample_rate,
        };
        let _ = processor
            .preprocess_decoded(std::slice::from_ref(&warm))
            .expect("warm muse_spark");

        let make = |n: usize| DecodedAudio {
            samples: (0..n).map(|i| (i as f32 * 0.013).sin() * 0.5).collect(),
            sample_rate,
        };
        let clip_3 = make(32_768 * 3);
        let clip_8 = make(32_768 * 8);
        let (out_3, count_3) =
            counted(|| processor.preprocess_decoded(std::slice::from_ref(&clip_3)));
        let (out_8, count_8) =
            counted(|| processor.preprocess_decoded(std::slice::from_ref(&clip_8)));
        assert!(!out_3.expect("3-strip").encoder_input.as_f32().is_empty());
        assert!(!out_8.expect("8-strip").encoder_input.as_f32().is_empty());
        assert_eq!(
            count_8.calls, count_3.calls,
            "rate={sample_rate}: multi-strip clip added per-strip allocations (3-strip={count_3:?}, 8-strip={count_8:?})"
        );
        assert!(
            count_8.large <= 5,
            "rate={sample_rate}: expected <= 5 large allocations on 8-strip clip, got {count_8:?}"
        );
    }

    // Ratio 4 (96 -> 24 kHz) must reserve 0 B of stride-2 deinterleave scratch.
    let warm_96k = DecodedAudio {
        samples: vec![0.1_f32; 64],
        sample_rate: 96_000,
    };
    let _ = processor
        .preprocess_decoded(std::slice::from_ref(&warm_96k))
        .expect("warm 96 kHz");
    let clip_96k = DecodedAudio {
        samples: (0..32_768)
            .map(|i| (i as f32 * 0.013).sin() * 0.5)
            .collect(),
        sample_rate: 96_000,
    };
    let recording = record();
    let out_96k = processor.preprocess_decoded(std::slice::from_ref(&clip_96k));
    drop(recording);
    let (sizes, seen) = recorded();
    assert!(!out_96k.expect("96 kHz").encoder_input.as_f32().is_empty());
    // 96 -> 24 kHz (orig_freq=4, width=25, kernel_len=54): only the quantized strip
    // ((32_768 / 4 - 1) * 4 + 54 + limb_pad) * 8 B is >= LARGE; 0 B of stride-2 scratch.
    #[cfg(target_arch = "x86_64")]
    let limb_pad = usize::from(std::arch::is_x86_feature_detected!("avx2")) * 3;
    #[cfg(not(target_arch = "x86_64"))]
    let limb_pad = 0;
    let want_strip_bytes = ((32_768 / 4 - 1) * 4 + 54 + limb_pad) * size_of::<i64>();
    assert_eq!(
        (seen, sizes.as_slice()),
        (1, &[want_strip_bytes][..]),
        "96 -> 24 kHz (orig_freq=4) must allocate only the {want_strip_bytes}-byte strip (limb_pad={limb_pad}), got seen={seen} sizes={sizes:?}"
    );
    std::fs::write(&completed, b"ok").expect("record child completion");
}
