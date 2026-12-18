//! Per-thread allocation pins for Nemotron-H Omni packed video validation and scratch reuse.
//! Runs in its own test binary so process-wide pools never race with other crate tests.
#![allow(clippy::unwrap_used, clippy::expect_used, unsafe_code)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use llm_multimodal::{
    error::TransformError,
    types::{RgbFrameRef, VideoSamplingInfo},
    vision::{
        processor::{VideoClipOptions, VisionPreProcessor},
        processors::nemotron_omni::{NemotronGeometry, NemotronOmniProcessor, VideoFrameSize},
    },
};

struct ThreadCountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: ThreadCountingAlloc = ThreadCountingAlloc;

unsafe impl GlobalAlloc for ThreadCountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|on| {
            if on.get() {
                BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
                CALLS.with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|on| {
            if on.get() {
                BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
                CALLS.with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING.with(|on| {
            if on.get() {
                BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
                CALLS.with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn counted<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    BYTES.with(|b| b.set(0));
    CALLS.with(|c| c.set(0));
    COUNTING.with(|on| on.set(true));
    let out = f();
    COUNTING.with(|on| on.set(false));
    (out, BYTES.with(Cell::get), CALLS.with(Cell::get))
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

/// Hostile unbacked sizes, mismatched frame sizes, and short frames are refused
/// before reserving clip storage or building resize weights.
#[test]
fn hostile_and_mismatched_video_clips_refuse_without_buffer_or_weight_allocations() {
    let proc = NemotronOmniProcessor::new();
    let clip = VideoClipOptions::sampled_at(1.0);
    let tiny = [1u8, 2, 3];
    let good = pattern_rgb(64, 48, 1);
    let other = pattern_rgb(48, 32, 2);

    // Every refused shape may allocate at most its short error String (< 512 B),
    // never clip storage or resize weight tables.
    let cases: [(&str, Vec<RgbFrameRef<'_>>); 7] = [
        ("empty", vec![]),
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
        (
            "second_frame_mismatched_size",
            vec![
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
            vec![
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

    for (name, frames) in cases {
        let (res, bytes, _) = counted(|| proc.preprocess_video_rgb(&frames, &clip));
        assert!(
            matches!(
                res,
                Err(TransformError::EmptyBatch | TransformError::ShapeError(_))
            ),
            "{name}: expected refusal, got {res:?}"
        );
        assert!(
            bytes < 512,
            "{name}: refused clip allocated {bytes} B before returning error"
        );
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
            assert!(
                matches!(res, Err(TransformError::ShapeError(_))),
                "{name} {entry}: expected ShapeError, got {res:?}"
            );
            assert!(
                bytes < 512,
                "{name} {entry}: allocated {bytes} B before refusal"
            );
        }
        for (i, rp) in ref_procs.iter().enumerate() {
            let (res, bytes, _) =
                counted(|| rp.preprocess_video_rgb_sampled(&frames, &clip, Some(&sampling_2)));
            assert!(
                matches!(res, Err(TransformError::ShapeError(_))),
                "{name} ref[{i}]: expected ShapeError, got {res:?}"
            );
            assert!(
                bytes < 512,
                "{name} ref[{i}]: allocated {bytes} B before refusal"
            );
        }
    }
}

/// Multi-frame packed video clips reuse `TorchAaScratch` across frames instead of
/// allocating fresh window, band, and strip buffers per frame.
#[test]
fn multi_frame_packed_video_reuses_resize_scratch_buffers() {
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

    // Warm once on this thread so one-time runtime/pool init is excluded.
    let _ = proc.preprocess_video_rgb(&refs[..1], &clip).unwrap();

    let (r1, _, calls_1) = counted(|| proc.preprocess_video_rgb(&refs[..1], &clip).unwrap());
    drop(r1);
    let (r4, _, calls_4) = counted(|| proc.preprocess_video_rgb(&refs[..4], &clip).unwrap());
    drop(r4);

    // Without scratch reuse, 3 extra frames would add >= 9 heap allocations (rows, band, out).
    assert!(
        calls_4 <= calls_1 + 2,
        "4-frame clip made {calls_4} allocs vs 1-frame {calls_1}; resize scratch was not reused"
    );
}
