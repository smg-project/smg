//! Allocation pins for Muse Spark exact stride-2 resampling scratch and first-clip buffer moves.
#![allow(clippy::expect_used)]

mod common;

use common::counting_alloc::{counted, record, recorded, Counting};

#[global_allocator]
static GLOBAL: Counting = Counting;

#[test]
fn muse_spark_multi_strip_stride2_avoids_per_strip_allocations() {
    use std::process::Command;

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

#[test]
fn muse_spark_first_resampled_clip_moves_without_copy_allocation() {
    use std::process::Command;

    use llm_multimodal::audio::{DecodedAudio, MuseSparkAudioProcessor};

    const CHILD: &str = "SMG_MUSE_SPARK_MOVE_PIN_CHILD";
    const PINNED_CAP_BYTES: usize = 4 * 1024 * 1024;
    let Some(completed) = std::env::var_os(CHILD) else {
        let dir = tempfile::tempdir().expect("completion directory");
        let completed = dir.path().join("completed");
        let output = Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "muse_spark_first_resampled_clip_moves_without_copy_allocation",
                "--nocapture",
            ])
            .env(CHILD, &completed)
            .env("SMG_AUDIO_MAX_DECODED_BYTES", PINNED_CAP_BYTES.to_string())
            .output()
            .expect("run muse_spark move pin child");
        assert!(
            output.status.success(),
            "muse_spark move pin child failed ({}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            completed.exists(),
            "muse_spark move pin child did not finish"
        );
        return;
    };

    let processor = MuseSparkAudioProcessor::default();
    // Warm the 16 -> 24 kHz exact polyphase kernel cache before recording allocations.
    let warm = DecodedAudio {
        samples: vec![0.1_f32; 64],
        sample_rate: 16_000,
    };
    let _ = processor
        .preprocess_decoded(std::slice::from_ref(&warm))
        .expect("warm 16 kHz");

    let clip_10s = DecodedAudio {
        samples: (0..160_000)
            .map(|i| (i as f32 * 0.011).sin() * 0.45)
            .collect(),
        sample_rate: 16_000,
    };
    let recording = record();
    let (out_10s, count_10s) =
        counted(|| processor.preprocess_decoded(std::slice::from_ref(&clip_10s)));
    drop(recording);
    let (sizes_10s, seen_10s) = recorded();
    let out_10s = out_10s.expect("10 s resampled clip");
    let flat_10s = out_10s.encoder_input.flat_f32();
    assert_eq!(flat_10s.len(), 240_000);
    assert_eq!(out_10s.feature_token_counts, vec![125]);
    assert_ne!(
        flat_10s[..8]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        clip_10s.samples[..8]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "16 kHz clip must run the resampler"
    );
    let output_buf_bytes = 240_000 * size_of::<f32>();
    // 16 -> 24 kHz strip buffer: runtime AVX2 adds stride-2 deinterleave scratch (524,568 B);
    // static AVX2 keeps 3 limb-pad lanes without deinterleave scratch (262,280 B); portable
    // non-AVX2 / non-x86 allocates 262,256 B.
    let want_strip_bytes: usize = {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                524_568
            } else {
                262_256
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            262_280
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            262_256
        }
    };
    assert_eq!(
        (seen_10s, sizes_10s.as_slice()),
        (2, &[want_strip_bytes, output_buf_bytes][..]),
        "moving resampled clip 0 must allocate only the strip ({want_strip_bytes} B) and output ({output_buf_bytes} B), got seen={seen_10s} sizes={sizes_10s:?} count={count_10s:?}"
    );
    let max_bytes = want_strip_bytes + output_buf_bytes + 4_096;
    assert!(
        count_10s.bytes <= max_bytes,
        "moving clip 0 exceeded {max_bytes} B byte budget (no second output copy allowed): count={count_10s:?}"
    );

    let native_10s = DecodedAudio {
        samples: (0..240_000)
            .map(|i| (i as f32 * 0.007).cos() * 0.3)
            .collect(),
        sample_rate: 24_000,
    };
    let recording_nat = record();
    let (out_nat, count_nat) =
        counted(|| processor.preprocess_decoded(std::slice::from_ref(&native_10s)));
    drop(recording_nat);
    let (sizes_nat, seen_nat) = recorded();
    let out_nat = out_nat.expect("10 s native clip");
    assert_eq!(
        out_nat.encoder_input.flat_f32(),
        native_10s.samples.as_slice()
    );
    assert_eq!(
        (seen_nat, sizes_nat.as_slice()),
        (1, &[output_buf_bytes][..]),
        "native-rate clip must allocate only the {output_buf_bytes}-byte output copy, got seen={seen_nat} sizes={sizes_nat:?} count={count_nat:?}"
    );

    std::fs::write(&completed, b"ok").expect("record child completion");
}
