//! Per-thread allocation pins for Nemotron-H Omni video validation and scratch reuse.
//! Runs in its own test binary so process-wide pools never race with other crate tests.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::mem::size_of;

use common::counting_alloc::{Counting, OWN};
use llm_multimodal::{
    configure_parallelism,
    encoder_inputs::ModelSpecificValue,
    error::TransformError,
    types::{RgbFrameRef, VideoSamplingInfo},
    vision::{
        processor::{VideoClipOptions, VisionPreProcessor},
        processors::nemotron_omni::{NemotronGeometry, NemotronOmniProcessor, VideoFrameSize},
    },
    Parallelism,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

fn counted<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    let [calls, bytes, _] = OWN.get();
    let out = f();
    let [calls_after, bytes_after, _] = OWN.get();
    (out, bytes_after - bytes, calls_after - calls)
}

fn pattern_rgb(width: usize, height: usize, seed: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            out.push(((x * 7 + y * 3 + seed as usize * 17) & 0xff) as u8);
            out.push(((x * 5 + y * 11 + seed as usize * 29) & 0xff) as u8);
            out.push(((x * 13 + y * 2 + seed as usize * 41) & 0xff) as u8);
        }
    }
    out
}

fn assert_shape_refusal<T: std::fmt::Debug>(
    name: &str,
    res: Result<T, TransformError>,
    bytes: usize,
) {
    assert!(
        matches!(res, Err(TransformError::ShapeError(_))),
        "{name}: expected ShapeError, got {res:?}"
    );
    let Err(TransformError::ShapeError(msg)) = res else {
        return;
    };
    assert!(
        bytes >= msg.len(),
        "{name}: counted {bytes} B for a {}-byte error message; counter saw no refusal",
        msg.len()
    );
    assert!(
        bytes < 512,
        "{name}: refused clip allocated {bytes} B before returning error"
    );
}

/// Hostile unbacked sizes, mismatched frame sizes, and short frames are refused
/// before reserving clip storage or building resize weights.
#[test]
fn hostile_and_mismatched_video_clips_refuse_without_buffer_or_weight_allocations() {
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pin counts the calling thread alone: this test must own the process's mode"
    );
    let proc = NemotronOmniProcessor::new();
    let clip = VideoClipOptions::sampled_at(1.0);
    let tiny = [1u8, 2, 3];
    let good = pattern_rgb(64, 48, 1);
    let other = pattern_rgb(48, 32, 2);

    // `EmptyBatch` is a unit error variant with no message String, so 0 B is exact
    // once a first call has warmed the clip byte limit's `OnceLock` (reading a set
    // `SMG_VIDEO_MAX_DECODED_BYTES` allocates its value String on first use).
    drop(proc.preprocess_video_rgb(&[], &clip));
    let (empty_res, empty_bytes, _) = counted(|| proc.preprocess_video_rgb(&[], &clip));
    assert!(
        matches!(empty_res, Err(TransformError::EmptyBatch)),
        "empty: expected EmptyBatch, got {empty_res:?}"
    );
    assert_eq!(
        empty_bytes, 0,
        "empty: unit refusal allocated {empty_bytes} B"
    );

    let second_frame_cases: [(&str, [RgbFrameRef<'_>; 2]); 2] = [
        (
            "second_frame_mismatched_size",
            [
                RgbFrameRef {
                    width: 64,
                    height: 48,
                    data: &good,
                },
                RgbFrameRef {
                    width: 48,
                    height: 32,
                    data: &other,
                },
            ],
        ),
        (
            "second_frame_short_bytes",
            [
                RgbFrameRef {
                    width: 64,
                    height: 48,
                    data: &good,
                },
                RgbFrameRef {
                    width: 64,
                    height: 48,
                    data: &good[..good.len() - 3],
                },
            ],
        ),
    ];

    // Every ShapeError refusal allocates its formatted error String (>= msg.len())
    // and nothing large (< 512 B) — never clip storage or resize weight tables.
    let cases: [(&str, Vec<RgbFrameRef<'_>>); 6] = [
        (
            "zero_width",
            vec![RgbFrameRef {
                width: 0,
                height: 10,
                data: &[],
            }],
        ),
        (
            "million_square_unbacked",
            vec![RgbFrameRef {
                width: 1_000_000,
                height: 1_000_000,
                data: &tiny,
            }],
        ),
        (
            "u32_max_square_unbacked",
            vec![RgbFrameRef {
                width: u32::MAX,
                height: u32::MAX,
                data: &tiny,
            }],
        ),
        (
            "two_pow_31_by_1_unbacked",
            vec![RgbFrameRef {
                width: 1 << 31,
                height: 1,
                data: &tiny,
            }],
        ),
        (second_frame_cases[0].0, second_frame_cases[0].1.to_vec()),
        (second_frame_cases[1].0, second_frame_cases[1].1.to_vec()),
    ];

    for (name, frames) in cases {
        let (res, bytes, _) = counted(|| proc.preprocess_video_rgb(&frames, &clip));
        assert_shape_refusal(name, res, bytes);
    }

    // Wrapping declared sizes (`usize` wrap and `u32` wrap) across packed and
    // reference layouts (Square, Patches keep_aspect=false/true), RGB & sampled.
    let b509 = vec![0u8; 509];
    let b175k = vec![0u8; 175_436];
    let wrap_cases: [(&str, u32, u32, &[u8]); 3] = [
        ("usize_wrap_509", 3_070_130_189, 2_002_818_875, &b509),
        ("u32_wrap_0", 65_536, 65_536, &[]),
        ("u32_wrap_175436", 37_838, 37_838, &b175k),
    ];
    let sampling_2 = VideoSamplingInfo {
        frame_indices: vec![0, 1],
        source_fps: 1.0,
    };
    let make_ref = |vfs: VideoFrameSize| {
        NemotronOmniProcessor::reference(NemotronGeometry {
            patch_size: 16,
            downsample_ratio: 0.5,
            image_size: 512,
            use_thumbnail: true,
            norm_mean: [0.48145466, 0.4578275, 0.40821073],
            norm_std: [0.26862954, 0.26130258, 0.27577711],
            dynamic: Some((1024, 13312)),
            video_frame_size: vfs,
            video_temporal_patch_size: 2,
            max_num_tiles: 12,
        })
    };
    let ref_procs = [
        make_ref(VideoFrameSize::Square),
        make_ref(VideoFrameSize::Patches {
            patches: 1024,
            keep_aspect: false,
        }),
        make_ref(VideoFrameSize::Patches {
            patches: 1024,
            keep_aspect: true,
        }),
    ];

    // Malformed later frames (frame 0 valid) must also refuse before allocating
    // clip storage or weights in every reference-layout configuration.
    for (name, frames) in &second_frame_cases {
        for (i, rp) in ref_procs.iter().enumerate() {
            let (res, bytes, _) =
                counted(|| rp.preprocess_video_rgb_sampled(frames, &clip, Some(&sampling_2)));
            assert_shape_refusal(&format!("{name} ref[{i}]"), res, bytes);
        }
    }

    for (name, w, h, data) in wrap_cases {
        let frames = [
            RgbFrameRef {
                width: w,
                height: h,
                data,
            },
            RgbFrameRef {
                width: w,
                height: h,
                data,
            },
        ];
        for (entry, res, bytes) in [
            {
                let (r, b, _) = counted(|| proc.preprocess_video_rgb(&frames, &clip));
                ("packed/rgb", r, b)
            },
            {
                let (r, b, _) = counted(|| {
                    proc.preprocess_video_rgb_sampled(&frames, &clip, Some(&sampling_2))
                });
                ("packed/sampled", r, b)
            },
        ] {
            assert_shape_refusal(&format!("{name} {entry}"), res, bytes);
        }
        for (i, rp) in ref_procs.iter().enumerate() {
            let (res, bytes, _) =
                counted(|| rp.preprocess_video_rgb_sampled(&frames, &clip, Some(&sampling_2)));
            assert_shape_refusal(&format!("{name} ref[{i}]"), res, bytes);
        }
    }
}

/// Multi-frame packed video clips reuse `TorchAaScratch` across frames instead of
/// allocating fresh window, band, and strip buffers per frame.
#[test]
fn multi_frame_packed_video_reuses_resize_scratch_buffers() {
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pin counts the calling thread alone: this test must own the process's mode"
    );
    let proc = NemotronOmniProcessor::new();
    let clip = VideoClipOptions::sampled_at(1.0);
    let raw: Vec<Vec<u8>> = (0..4).map(|i| pattern_rgb(320, 180, i as u8 + 1)).collect();
    let refs: Vec<RgbFrameRef<'_>> = raw
        .iter()
        .map(|d| RgbFrameRef {
            width: 320,
            height: 180,
            data: d,
        })
        .collect();

    // Warm once on this thread and derive the planned output grid from the clip.
    let warm = proc.preprocess_video_rgb(&refs[..1], &clip).unwrap();
    let grid_val = warm.model_specific.get("video_grid_thw");
    assert!(
        matches!(grid_val, Some(ModelSpecificValue::IntTensor { .. })),
        "expected video_grid_thw IntTensor, got {grid_val:?}"
    );
    let Some(ModelSpecificValue::IntTensor { data, .. }) = grid_val else {
        return;
    };
    let (out_h, out_w) = (data[1] as usize * 16, data[2] as usize * 16);
    let expected_shape = warm.encoder_input.shape().to_vec();
    drop(warm);

    // Build a kept-grid frame of the same output dimensions (no resize, same metadata
    // and output tensor) to separate resize allocations from unrelated post-resize work.
    let kept_raw = pattern_rgb(out_w, out_h, 9);
    let kept_ref = [RgbFrameRef {
        width: out_w as u32,
        height: out_h as u32,
        data: &kept_raw,
    }];
    drop(proc.preprocess_video_rgb(&kept_ref, &clip).unwrap());
    let (r_kept, bytes_kept, calls_kept) =
        counted(|| proc.preprocess_video_rgb(&kept_ref, &clip).unwrap());
    assert_eq!(r_kept.encoder_input.shape(), expected_shape.as_slice());
    drop(r_kept);

    let (r1, bytes_1, calls_1) = counted(|| proc.preprocess_video_rgb(&refs[..1], &clip).unwrap());
    assert_eq!(r1.encoder_input.shape(), expected_shape.as_slice());
    drop(r1);
    let (r4, _, calls_4) = counted(|| proc.preprocess_video_rgb(&refs[..4], &clip).unwrap());
    drop(r4);

    // A resized frame must allocate at least one 16-row f32 strip buffer (plus weights
    // and workspace) beyond a same-output kept-grid frame on this thread.
    let strip_bytes = 16 * out_w * 3 * size_of::<f32>();
    assert!(
        bytes_1 >= bytes_kept + strip_bytes,
        "1-frame resized clip allocated {bytes_1} B vs kept-grid {bytes_kept} B \
         (need at least +{strip_bytes} B for one 16-row strip); counter saw no resize"
    );
    assert!(
        calls_1 >= calls_kept + 4,
        "1-frame resized clip made {calls_1} allocs vs kept-grid {calls_kept}; counter saw no resize"
    );
    // Without scratch reuse, 3 extra frames would add >= 9 heap allocations (rows, band, out).
    assert!(
        calls_4 <= calls_1 + 2,
        "4-frame clip made {calls_4} allocs vs 1-frame {calls_1}; resize scratch was not reused"
    );
}
