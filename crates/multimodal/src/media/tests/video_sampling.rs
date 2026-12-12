use super::{super::*, limited_video_budget};
use crate::{error::MediaFault, test_support::video_tools_available};

fn cfg() -> VideoFetchConfig {
    VideoFetchConfig {
        min_frames: 4,
        max_frames: 8,
        sample_fps: 2.0,
        max_long_side_pixel: None,
        sampling: FrameSampling::Even,
        loader_fps: None,
    }
}

/// The interval walk under the connector's default bounds (`min_frames` 4,
/// `max_frames` 768), as a request reaches it.
fn interval_cfg(sample_fps: f64) -> VideoFetchConfig {
    VideoFetchConfig {
        sample_fps,
        sampling: FrameSampling::Interval,
        ..VideoFetchConfig::default()
    }
}

#[test]
fn interval_sampling_takes_one_frame_per_interval_and_keeps_the_last() {
    assert_eq!(
        sampled_frame_indices(360, 30.0, interval_cfg(1.0)),
        vec![0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 359]
    );
    assert_eq!(
        sampled_frame_indices(60, 30.0, interval_cfg(1.0)),
        vec![0, 30, 59]
    );
    assert_eq!(
        sampled_frame_indices(100, 25.0, interval_cfg(0.5)),
        vec![0, 50, 99]
    );
    assert_eq!(
        sampled_frame_indices(300, 29.97, interval_cfg(2.0)),
        vec![
            0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180, 195, 210, 225, 240, 255, 270,
            285, 299
        ]
    );
}

/// The walk's picks are its loader's whatever their number: a clip shorter
/// than four intervals gives the frames the loader takes (no four-frame
/// floor), a clip of more than 768 intervals every one of them (no thinning).
/// The picks are the family's video loader's own on these clips.
#[test]
fn interval_sampling_takes_the_loaders_count_below_the_floor_and_above_the_cap() {
    // Half a second, one second and two seconds at 30 fps: the first frame,
    // then the last.
    assert_eq!(
        sampled_frame_indices(15, 30.0, interval_cfg(1.0)),
        vec![0, 14]
    );
    assert_eq!(
        sampled_frame_indices(30, 30.0, interval_cfg(1.0)),
        vec![0, 29]
    );
    assert_eq!(
        sampled_frame_indices(60, 30.0, interval_cfg(1.0)),
        vec![0, 30, 59]
    );
    // Three seconds at 24 fps and five seconds at the NTSC rate.
    assert_eq!(
        sampled_frame_indices(72, 24.0, interval_cfg(1.0)),
        vec![0, 24, 48, 71]
    );
    assert_eq!(
        sampled_frame_indices(150, 29.97, interval_cfg(1.0)),
        vec![0, 30, 60, 90, 120, 149]
    );
    // A single frame, and a clip of two frames at 1 fps.
    assert_eq!(sampled_frame_indices(1, 30.0, interval_cfg(1.0)), vec![0]);
    assert_eq!(sampled_frame_indices(2, 1.0, interval_cfg(1.0)), vec![0, 1]);
    // A clip of 800 seconds at 1 fps: every frame is a pick, past the 768 bound.
    let long = sampled_frame_indices(800, 1.0, interval_cfg(1.0));
    assert_eq!(long.len(), 800);
    assert_eq!(&long[..4], &[0, 1, 2, 3]);
    assert_eq!(&long[796..], &[796, 797, 798, 799]);
    // Twenty minutes at 30 fps: 1200 intervals and the last frame.
    let twenty_minutes = sampled_frame_indices(36_000, 30.0, interval_cfg(1.0));
    assert_eq!(twenty_minutes.len(), 1201);
    assert_eq!(&twenty_minutes[..3], &[0, 30, 60]);
    assert_eq!(&twenty_minutes[1198..], &[35_940, 35_970, 35_999]);
}

fn up_to_then_rate_cfg(sample_fps: f64) -> VideoFetchConfig {
    VideoFetchConfig {
        sample_fps,
        sampling: FrameSampling::UpToThenRate {
            max_frames: 32,
            rate_max_frames: 2048,
        },
        ..VideoFetchConfig::default()
    }
}

#[test]
fn budgeted_up_to_then_rate_admits_both_lists_before_sampling() {
    let cfg = VideoFetchConfig {
        sampling: FrameSampling::UpToThenRate {
            max_frames: usize::MAX,
            rate_max_frames: 4,
        },
        ..up_to_then_rate_cfg(2.0)
    };
    let large = metadata(Some(30.0), Some(1_000_000));
    let limited = limited_video_budget(4096);
    assert!(matches!(
        ensure_probed_video_picks_fit(large, cfg, Some(&limited)),
        Err(MediaConnectorError::InputBudgetExhausted(_))
    ));

    // Four resampled picks need room for the temporary fifth pick that
    // establishes the spread. The 90 loader picks still own their buffer.
    let probed = metadata(Some(30.0), Some(90));
    let bytes = (90 + 5) * PICK_RECORD_BYTES;
    let limited = limited_video_budget(bytes - 1);
    assert!(matches!(
        ensure_probed_video_picks_fit(probed, cfg, Some(&limited)),
        Err(MediaConnectorError::InputBudgetExhausted(_))
    ));
    let budget = limited_video_budget(bytes);
    ensure_probed_video_picks_fit(probed, cfg, Some(&budget)).unwrap();
    assert_eq!(budget.usage.lock().unwrap().pick_records, bytes);
    let expected = vec![0, 29, 59, 89];
    let selection = FrameSelection::from_metadata(probed, cfg).expect("loader selection");
    assert_eq!(selection.frame_indices, expected);
    assert_eq!(sampled_frame_indices(90, 30.0, cfg), expected);
}

/// A rate binary32 cannot hold (0.3, 0.7, 0.9 or 3.3 frames a second, from
/// a request or a checkpoint's video processor config) reaches the pick
/// arithmetic as the double the model's reference processor computes
/// with. The expected picks are the reference formulas evaluated in
/// double precision; every case picks differently once the rate is
/// narrowed to binary32 and widened back (20 frames at 3 fps sampled at
/// 0.3: `[0, 10]` instead of the reference's `[0, 11]`).
#[test]
fn a_rate_binary32_cannot_hold_picks_the_references_frames() {
    let loader_then_rate = |max_frames| FrameSampling::UpToThenRate {
        max_frames,
        rate_max_frames: 2048,
    };
    let temporal_groups = FrameSampling::TemporalGroups {
        frame_factor: 2,
        max_frames: 96,
    };
    let cases: &[(FrameSampling, usize, f64, f64, &[usize])] = &[
        // The GLM-5-Next rule over a clip the loader kept whole.
        (loader_then_rate(32), 20, 3.0, 0.3, &[0, 11]),
        (loader_then_rate(32), 21, 3.0, 0.3, &[0, 11]),
        (loader_then_rate(32), 30, 3.0, 0.3, &[0, 11, 21, 21]),
        (
            loader_then_rate(32),
            30,
            3.0,
            0.7,
            &[0, 5, 9, 13, 18, 22, 26, 26],
        ),
        (loader_then_rate(32), 10, 3.0, 0.9, &[0, 4, 7, 7]),
        (loader_then_rate(32), 21, 3.0, 0.9, &[0, 4, 8, 12, 16, 20]),
        (loader_then_rate(2048), 80, 12.0, 0.3, &[0, 41]),
        (
            loader_then_rate(2048),
            80,
            8.0,
            0.7,
            &[0, 12, 23, 35, 46, 58, 69, 69],
        ),
        (loader_then_rate(2048), 40, 12.0, 0.9, &[0, 14, 27, 27]),
        (
            loader_then_rate(2048),
            40,
            12.0,
            3.3,
            &[0, 3, 6, 9, 13, 16, 19, 23, 26, 29, 33, 33],
        ),
        // The connector's even rule.
        (FrameSampling::Even, 55, 3.0, 0.3, &[0, 13, 27, 40, 54]),
        (FrameSampling::Even, 15, 3.0, 0.9, &[0, 3, 7, 10, 14]),
        (FrameSampling::Even, 5, 3.0, 3.3, &[0, 0, 1, 2, 3, 4]),
        // The rounded even rule.
        (
            FrameSampling::EvenRounded,
            70,
            3.0,
            0.3,
            &[0, 14, 28, 41, 55, 69],
        ),
        (
            FrameSampling::EvenRounded,
            30,
            3.0,
            0.7,
            &[0, 5, 10, 14, 19, 24, 29],
        ),
        (
            FrameSampling::EvenRounded,
            20,
            3.0,
            0.9,
            &[0, 4, 8, 11, 15, 19],
        ),
        // The temporal-group rule.
        (temporal_groups, 20, 3.0, 0.9, &[0, 3, 7, 11, 15, 19]),
        (
            temporal_groups,
            60,
            3.0,
            0.7,
            &[0, 4, 9, 13, 18, 22, 27, 31, 36, 40, 45, 49, 54, 59],
        ),
    ];
    for (sampling, total_frames, fps, sample_fps, expected) in cases {
        let cfg = VideoFetchConfig {
            sample_fps: *sample_fps,
            sampling: *sampling,
            ..VideoFetchConfig::default()
        };
        assert_eq!(
            sampled_frame_indices(*total_frames, *fps, cfg),
            *expected,
            "{total_frames} frames at {fps} fps sampled at {sample_fps} under {sampling:?}"
        );
    }
}

/// A clip the loader keeps whole is resampled by the GLM-5-Next reference
/// processor's `sample_frames`; the expected picks are transformers' own
/// for each clip (`total_frames`, `fps`, sampling rate). A longer clip
/// keeps the loader's picks, and a clip shorter than one sampling
/// interval, which the reference refuses, keeps the loader's frames.
#[test]
fn up_to_then_rate_resamples_a_clip_the_loader_kept_whole() {
    let cases: &[(usize, f64, f64, &[usize])] = &[
        (32, 8.0, 2.0, &[0, 4, 8, 12, 16, 20, 24, 28]),
        (30, 30.0, 2.0, &[0, 15]),
        (17, 8.0, 2.0, &[0, 4, 8, 12]),
        (31, 10.0, 2.0, &[0, 5, 10, 15, 20, 25]),
        (25, 29.97, 2.0, &[0, 0]),
        (12, 2.0, 2.0, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
        (7, 1.0, 2.0, &[0, 1, 2, 3, 4, 5, 6, 6]),
        (10, 3.0, 2.0, &[0, 2, 3, 5, 6, 8]),
        (32, 8.0, 1.0, &[0, 8, 16, 24]),
        (
            20,
            4.0,
            5.0,
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
            ],
        ),
        (24, 23.976, 2.0, &[0, 12]),
        (30, 29.97, 1.0, &[0, 0]),
        (3, 1.0, 2.0, &[0, 1, 2, 2]),
        (1, 30.0, 2.0, &[0]),
    ];
    for &(total, fps, rate, expected) in cases {
        assert_eq!(
            sampled_frame_indices(total, fps, up_to_then_rate_cfg(rate)),
            expected,
            "{total} frames at {fps} fps, sampled at {rate}"
        );
    }
    assert_eq!(
        glm5_next_frame_indices(90, 30.0, 2.0, 2048),
        Some(vec![0, 15, 30, 45, 60, 75])
    );
    assert_eq!(
        glm5_next_frame_indices(58, 29.97, 2.0, 2048),
        Some(vec![0, 7, 15, 15])
    );
    // The cap on the reference's count: a 32-frame clip at 1 fps sampled
    // at 2 fps asks for 64 frames, capped to 16 of the loop's 32 picks by
    // `linspace(0, 31, 16)`; at 8 the cap equals the count.
    assert_eq!(
        glm5_next_frame_indices(32, 1.0, 2.0, 16),
        Some(vec![
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 31
        ])
    );
    assert_eq!(
        glm5_next_frame_indices(32, 8.0, 2.0, 8),
        Some(vec![0, 4, 8, 12, 16, 20, 24, 28])
    );
    assert_eq!(glm5_next_frame_indices(5, 24.0, 2.0, 2048), None);
    assert_eq!(glm5_next_frame_indices(1, 30.0, 2.0, 2048), None);
    assert_eq!(
        sampled_frame_indices(5, 24.0, up_to_then_rate_cfg(2.0)),
        vec![0, 1, 2, 3, 4]
    );
    assert_eq!(
        sampled_frame_indices(50, 10.0, up_to_then_rate_cfg(2.0)),
        sampled_frame_indices(50, 10.0, up_to_cfg(32))
    );
    assert_eq!(
        FrameSampling::UpToThenRate {
            max_frames: 32,
            rate_max_frames: 2048
        }
        .with_frame_budget(Some(16)),
        FrameSampling::UpToThenRate {
            max_frames: 16,
            rate_max_frames: 2048
        }
    );
}

fn rate_walk_cfg(sample_fps: f64, max_frames: usize) -> VideoFetchConfig {
    VideoFetchConfig {
        sample_fps,
        sampling: FrameSampling::RateWalk {
            max_frames,
            temporal_patch_size: 2,
        },
        ..VideoFetchConfig::default()
    }
}

/// The GLM-5 family's own loader rule: the expected picks are the engine's
/// own sampler's for each clip (`total_frames`, `fps`, rate, cap), each
/// distinct pick once as its read hands them on. The first three are the
/// clips measured against the engine's own server.
#[test]
fn rate_walk_picks_what_the_familys_loader_picks() {
    let cases: &[(usize, f64, f64, usize, &[usize])] = &[
        (32, 8.0, 2.0, 2048, &[0, 4, 8, 13, 17, 22, 26, 31]),
        (50, 10.0, 2.0, 2048, &[0, 5, 10, 16, 21, 27, 32, 38, 43, 49]),
        (36, 12.0, 2.0, 2048, &[0, 7, 14, 21, 28, 35]),
        (
            278,
            30.0,
            2.0,
            2048,
            &[
                0, 16, 32, 48, 65, 81, 97, 114, 130, 146, 162, 179, 195, 211, 228, 244, 260, 277,
            ],
        ),
        // Fewer frames than the count: `floor(i x n / count)`, every frame
        // once; and a source at the rate itself, where the walk takes each
        // frame.
        (7, 1.0, 2.0, 2048, &[0, 1, 2, 3, 4, 5, 6]),
        (3, 1.0, 2.0, 2048, &[0, 1, 2]),
        (12, 2.0, 2.0, 2048, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
        (2, 2.0, 2.0, 2048, &[0, 1]),
        // An odd count stays odd (the reference's repeat of the last pick
        // never reaches the processor, which pads it).
        (28, 8.0, 2.0, 2048, &[0, 4, 9, 13, 18, 22, 27]),
        // Non-integer source rates.
        (58, 29.97, 2.0, 2048, &[0, 28, 57]),
        (24, 23.976, 2.0, 2048, &[0, 23]),
        (30, 30.0, 2.0, 2048, &[0, 29]),
        (300, 29.97, 0.7, 2048, &[0, 49, 99, 149, 199, 249, 299]),
        // The cap on the count: 32 frames at 1 fps ask for 64, 16 of them
        // by `linspace(0, 31, 16)`; 60 at 30 fps ask for 4 under a cap of 8.
        (
            32,
            1.0,
            2.0,
            16,
            &[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 31],
        ),
        (60, 30.0, 2.0, 8, &[0, 19, 39, 59]),
        // Request rates: a walk at 1 / (2 x 0.3) seconds over 20 frames
        // at 3 fps, re-spread to two; a sub-second clip at 5 a second
        // under-collects and is re-spread onto its one frame.
        (20, 3.0, 0.3, 2048, &[0, 19]),
        (20, 30.0, 5.0, 2048, &[0]),
        // A clip shorter than one sampling interval (1 / rate s) picks nothing.
        (5, 24.0, 2.0, 2048, &[]),
        (1, 30.0, 2.0, 2048, &[]),
        // A container claiming no frames: the reference's one-second
        // fallback picks the first frame; at 1 fps it picks nothing.
        (0, 8.0, 2.0, 2048, &[0]),
        (0, 1.0, 2.0, 2048, &[]),
    ];
    for &(total, fps, rate, cap, expected) in cases {
        assert_eq!(
            sampled_frame_indices(total, fps, rate_walk_cfg(rate, cap)),
            expected,
            "{total} frames at {fps} fps, sampled at {rate}, at most {cap}"
        );
    }
    assert!(rate_walk_frame_indices(32, 0.0, 2.0, 2048, 2).is_empty());
    assert!(rate_walk_frame_indices(32, 8.0, 0.0, 2048, 2).is_empty());
    assert!(rate_walk_frame_indices(32, 8.0, 2.0, 2048, 0).is_empty());
    // A forged header claiming billions of frames costs the picks, not
    // the frames: at 1 fps every frame passes the walk, which ends once
    // it holds more picks than the count; at a billion fps the walk jumps
    // a quarter of a billion frames per pick. Both answer in microseconds.
    let started = Instant::now();
    let forged = rate_walk_frame_indices(u32::MAX as usize, 1.0, 2.0, 2048, 2);
    assert_eq!(
        forged,
        numpy_linspace_indices(0.0, (u32::MAX - 1) as f64, 2048)
    );
    assert_eq!(forged.len(), 2048);
    assert_eq!(
        rate_walk_frame_indices(4_000_000_000, 1.0e9, 2.0, 2048, 2),
        numpy_linspace_indices(0.0, 3_999_999_999.0, 8)
    );
    assert!(started.elapsed() < Duration::from_secs(5));
    // The loader's frame budget is not a factor for this rule.
    let walk = FrameSampling::RateWalk {
        max_frames: 2048,
        temporal_patch_size: 2,
    };
    assert_eq!(walk.with_frame_budget(Some(16)), walk);
    assert_eq!(walk.with_frame_budget(Some(0)), walk);
    assert!(walk.follows_the_loader());
    // The rounded even spread is a loader's rule as well: its engine loader
    // picks over the container's claim like the walk's.
    assert!(FrameSampling::EvenRounded.follows_the_loader());
    assert!(!FrameSampling::Even.follows_the_loader());
    assert!(!FrameSampling::Interval.follows_the_loader());
}

/// Under the stepped-groups rule a container that states a rate but no
/// frame count is told to state its count, not to lengthen the clip; a
/// counted clip too short for one temporal group keeps the group sentence,
/// and a clip the rule samples passes.
#[test]
fn a_rate_without_a_frame_count_names_the_missing_count() {
    let probed = |fps, frames| VideoMetadata {
        width: 64,
        height: 48,
        duration_seconds: None,
        source_fps: fps,
        total_frames: frames,
        container_frames: frames,
        from_container: false,
    };
    let cfg = VideoFetchConfig {
        sampling: FrameSampling::SteppedGroups {
            temporal_patch_size: 2,
            max_frames: 768,
        },
        ..VideoFetchConfig::default()
    };
    assert_eq!(
        refused_by_the_familys_rule(probed(Some(30.0), None), cfg).as_deref(),
        Some(
            "the model's video sampling needs the clip's frame count, which the container does \
             not state (30 fps)"
        )
    );
    let short = refused_by_the_familys_rule(probed(Some(30.0), Some(1)), cfg).expect("refused");
    assert!(
        short.contains("1 frames at 30 fps: shorter than one temporal group of 2 frames"),
        "{short}"
    );
    assert_eq!(
        refused_by_the_familys_rule(probed(Some(30.0), Some(30)), cfg),
        None
    );
}

/// Rounded spreads charge their picks for both stated and assumed frame rates.
#[test]
fn managed_rounded_spread_reserves_pick_records_with_or_without_a_rate() {
    let cfg = VideoFetchConfig {
        min_frames: 1,
        max_frames: 32,
        sample_fps: 2.0,
        sampling: FrameSampling::EvenRounded,
        ..VideoFetchConfig::default()
    };
    for (source_fps, picks) in [(Some(30.0), 8), (None, 10)] {
        let probed = VideoMetadata {
            width: 64,
            height: 48,
            duration_seconds: None,
            source_fps,
            total_frames: Some(120),
            container_frames: Some(122),
            from_container: false,
        };
        assert_eq!(
            FrameSelection::from_metadata(probed, cfg)
                .unwrap()
                .frame_indices
                .len(),
            picks
        );
        let bytes = picks * PICK_RECORD_BYTES;
        let limited = limited_video_budget(bytes - 1);
        assert!(matches!(
            ensure_probed_video_picks_fit(probed, cfg, Some(&limited)),
            Err(MediaConnectorError::InputBudgetExhausted(_))
        ));
        let exact = limited_video_budget(bytes);
        ensure_probed_video_picks_fit(probed, cfg, Some(&exact)).unwrap();

        let empty = VideoMetadata {
            total_frames: Some(0),
            ..probed
        };
        assert!(FrameSelection::from_metadata(empty, cfg).is_none());
        let refusal = refused_by_the_familys_rule(empty, cfg);
        assert_eq!(refusal.is_some(), source_fps.is_some());
        ensure_probed_video_picks_fit(empty, cfg, Some(&limited_video_budget(0))).unwrap();
    }
}

/// Under the rounded even spread a container that states a rate and a
/// stream count but no claim its loader would read (a format duration under
/// one frame) is refused before any decode, as the engine's loader, holding
/// a count of zero, hands its processor no frame rather than the stream's
/// count; the default loader's rule reads its first frame alone there, a
/// claimed clip passes, and the processor-side spread is never refused.
#[test]
fn a_container_claiming_no_frames_is_refused_under_the_rounded_spread_as_its_loader_reads_nothing()
{
    let probed = |claim| VideoMetadata {
        width: 64,
        height: 48,
        duration_seconds: Some(3.0),
        source_fps: Some(30.0),
        total_frames: Some(90),
        container_frames: claim,
        from_container: false,
    };
    let rounded = VideoFetchConfig {
        sampling: FrameSampling::EvenRounded,
        ..VideoFetchConfig::default()
    };
    for claim in [None, Some(0)] {
        assert_eq!(
            refused_by_the_familys_rule(probed(claim), rounded).as_deref(),
            Some(
                "the model's video sampling needs the clip's frame count, which the container \
                 does not state (30 fps)"
            ),
            "{claim:?}"
        );
        assert_eq!(FrameSelection::from_metadata(probed(claim), rounded), None);
        let first = FrameSelection::from_metadata(probed(claim), up_to_cfg(32))
            .expect("the generic loader reads the first frame of such a container");
        assert_eq!(first.frame_indices, vec![0]);
        assert_eq!(
            refused_by_the_familys_rule(probed(claim), up_to_cfg(32)),
            None
        );
        assert_eq!(
            refused_by_the_familys_rule(probed(claim), VideoFetchConfig::default()),
            None
        );
    }
    assert_eq!(refused_by_the_familys_rule(probed(Some(90)), rounded), None);
}

/// A clip the family's rule picks nothing of is refused before any
/// decode, with the clip's numbers in the reason; a clip it samples, a
/// clip whose rate the probe did not state, and any other rule pass.
#[test]
fn a_clip_the_rate_walk_picks_nothing_of_is_refused_before_the_decode() {
    let probed = |fps, frames| VideoMetadata {
        width: 64,
        height: 48,
        duration_seconds: None,
        source_fps: fps,
        total_frames: frames,
        container_frames: frames,
        from_container: false,
    };
    let reason = refused_by_the_familys_rule(probed(Some(24.0), Some(5)), rate_walk_cfg(2.0, 2048))
        .expect("refused");
    assert!(reason.contains("5 frames at 24 fps"), "{reason}");
    assert!(
        refused_by_the_familys_rule(probed(Some(1.0), Some(0)), rate_walk_cfg(2.0, 2048)).is_some()
    );
    assert_eq!(
        refused_by_the_familys_rule(probed(Some(8.0), Some(32)), rate_walk_cfg(2.0, 2048)),
        None
    );
    assert_eq!(
        refused_by_the_familys_rule(probed(Some(8.0), Some(0)), rate_walk_cfg(2.0, 2048)),
        None
    );
    assert_eq!(
        refused_by_the_familys_rule(probed(None, Some(5)), rate_walk_cfg(2.0, 2048)),
        None
    );
    let even_rounded = VideoFetchConfig {
        sampling: FrameSampling::EvenRounded,
        ..VideoFetchConfig::default()
    };
    assert_eq!(
        refused_by_the_familys_rule(probed(Some(24.0), Some(5)), even_rounded),
        None
    );
}

fn up_to_cfg(max_frames: usize) -> VideoFetchConfig {
    VideoFetchConfig {
        sampling: FrameSampling::UpTo { max_frames },
        ..VideoFetchConfig::default()
    }
}

/// A rate stated for the engine's loader bounds the budget sampler: the
/// loader takes the smaller of its count and `floor(duration x rate)`, one
/// frame at least, and spreads them as it spreads the budget.
#[test]
fn a_stated_loader_rate_bounds_the_budget_sampler() {
    let cfg = VideoFetchConfig {
        loader_fps: Some(1.0),
        ..up_to_cfg(32)
    };
    // 300 frames at 30 a second are 10 seconds: 10 frames, not the 32 of the
    // budget.
    let ten = vec![0, 33, 66, 99, 132, 166, 199, 232, 265, 299];
    assert_eq!(sampled_frame_indices(300, 30.0, cfg), ten);
    assert_eq!(loader_frames(300, 300, 30.0, cfg), (300, ten));
    // The rate never raises the budget: 60 seconds keep its 32 frames.
    assert_eq!(sampled_frame_indices(1800, 30.0, cfg).len(), 32);
    // Half a second is under one frame of the rate: the loader takes one.
    assert_eq!(sampled_frame_indices(15, 30.0, cfg), vec![0]);
    // No rate stated: the budget alone.
    assert_eq!(sampled_frame_indices(300, 30.0, up_to_cfg(32)).len(), 32);
}

/// The loader reads a clip whose own rate is unknown as zero seconds long:
/// under a stated rate it takes one frame, the first; with no rate stated
/// the budget stands.
#[test]
fn a_stated_loader_rate_leaves_a_clip_of_unknown_rate_its_first_frame() {
    let stated = VideoFetchConfig {
        loader_fps: Some(1.0),
        ..up_to_cfg(32)
    };
    let budget = sampled_frame_indices(300, 30.0, up_to_cfg(32));
    for unknown in [0.0, -1.0, f64::NAN] {
        assert_eq!(
            sampled_frame_indices(300, unknown, stated),
            vec![0],
            "{unknown}"
        );
        assert_eq!(
            loader_frames(300, 300, unknown, stated),
            (300, vec![0]),
            "{unknown}"
        );
        assert_eq!(
            sampled_frame_indices(300, unknown, up_to_cfg(32)),
            budget,
            "{unknown}"
        );
    }
}

#[test]
fn budgeted_probe_charges_loader_picks_at_an_unknown_rate() {
    let probed = VideoMetadata {
        container_frames: Some(300),
        ..metadata(None, Some(12))
    };
    for (loader_fps, picks) in [(Some(1.0), 1), (None, 12)] {
        let config = VideoFetchConfig {
            loader_fps,
            ..up_to_cfg(32)
        };
        let bytes = picks * PICK_RECORD_BYTES;
        let limited = limited_video_budget(bytes - 1);
        assert!(matches!(
            ensure_probed_video_picks_fit(probed, config, Some(&limited)),
            Err(MediaConnectorError::InputBudgetExhausted(_))
        ));
        let budget = limited_video_budget(bytes);
        ensure_probed_video_picks_fit(probed, config, Some(&budget)).unwrap();
        assert_eq!(budget.usage.lock().unwrap().pick_records, bytes);
        let selection = FrameSelection::from_metadata(probed, config).expect("loader selection");
        assert_eq!(selection.frame_indices.len(), picks);
    }
}

/// A probe that states no frame rate: the budget rule reads the clip as the
/// engine's loader does, zero seconds long, so a stated loader rate leaves
/// its first frame alone and the bare budget spreads as over a clip that
/// states a rate; every other rule but the rounded even spread builds no
/// selection of it, the other loader rules included, and the clip takes the
/// generic filter as before.
#[test]
fn a_probe_that_states_no_rate_is_sampled_by_the_budget_rule_alone() {
    let no_rate = metadata(None, Some(300));
    let stated = VideoFetchConfig {
        loader_fps: Some(1.0),
        ..up_to_cfg(32)
    };
    let first = FrameSelection::from_metadata(no_rate, stated)
        .expect("the budget rule reads a clip of unknown rate");
    assert_eq!(first.frame_indices, vec![0]);
    let spread = FrameSelection::from_metadata(no_rate, up_to_cfg(32))
        .expect("the budget rule reads a clip of unknown rate");
    assert_eq!(
        spread.frame_indices,
        loader_frames(300, 300, 30.0, up_to_cfg(32)).1
    );
    assert_eq!(spread.frame_indices.len(), 32);
    for sampling in [
        FrameSampling::UpToThenRate {
            max_frames: 32,
            rate_max_frames: 32,
        },
        FrameSampling::RateWalk {
            max_frames: 32,
            temporal_patch_size: 2,
        },
        FrameSampling::SteppedGroups {
            temporal_patch_size: 2,
            max_frames: 32,
        },
        FrameSampling::TemporalGroups {
            frame_factor: 2,
            max_frames: 32,
        },
        FrameSampling::Interval,
        FrameSampling::Even,
    ] {
        let cfg = VideoFetchConfig {
            sampling,
            ..VideoFetchConfig::default()
        };
        assert_eq!(
            FrameSelection::from_metadata(no_rate, cfg),
            None,
            "{sampling:?}"
        );
    }
}

/// A probe that states a frame count and no rate under the rounded even
/// spread: the family's loader reads such a clip at 24 frames a second, so
/// the selection is the one of a clip that states 24, picks and rate of the
/// prompt's times alike; a probe that states neither builds no selection and
/// the clip takes the generic filter as before.
#[test]
fn a_counted_clip_of_unknown_rate_is_spread_at_24_frames_a_second() {
    let cfg = VideoFetchConfig {
        sampling: FrameSampling::EvenRounded,
        ..VideoFetchConfig::default()
    };
    let no_rate = FrameSelection::from_metadata(metadata(None, Some(240)), cfg)
        .expect("the rounded spread reads a counted clip of unknown rate");
    let at_24 = FrameSelection::from_metadata(metadata(Some(24.0), Some(240)), cfg)
        .expect("a stated rate builds a selection");
    assert_eq!(no_rate.frame_indices.len(), 20);
    assert_eq!(no_rate.sampling_info(), at_24.sampling_info());
    assert_eq!(
        FrameSelection::from_metadata(metadata(None, None), cfg),
        None
    );
}

/// The loader reads a rate only above zero: a rate of zero or below, or one
/// that is no number, states none and the budget stands alone.
#[test]
fn a_loader_rate_of_zero_or_below_states_none() {
    let budget = sampled_frame_indices(300, 30.0, up_to_cfg(32));
    for rate in [0.0, -1.0, f64::NAN] {
        let cfg = VideoFetchConfig {
            loader_fps: Some(rate),
            ..up_to_cfg(32)
        };
        assert_eq!(sampled_frame_indices(300, 30.0, cfg), budget, "{rate}");
        assert_eq!(
            loader_frames(300, 300, 30.0, cfg),
            (300, budget.clone()),
            "{rate}"
        );
    }
}

/// The loader holds a stated rate to no range: one outside the range a part's
/// own rate is held to counts frames all the same, `floor(duration x rate)`
/// under the budget. A clip of 60 seconds and 1,800 frames at a rate of 0.1
/// gives 6 frames, and one of 2 seconds and 60 frames at a rate of 10 gives
/// 20, each spread as the budget rule spreads that count.
#[test]
fn a_loader_rate_outside_a_parts_range_counts_frames_all_the_same() {
    for (total, rate, count) in [(1800, 0.1, 6), (60, 10.0, 20)] {
        let cfg = VideoFetchConfig {
            loader_fps: Some(rate),
            ..up_to_cfg(32)
        };
        // No loader rate: the budget alone, the 32 frames such a request got before.
        let bare = sampled_frame_indices(total, 30.0, up_to_cfg(32));
        assert_eq!(bare.len(), 32, "{rate}");
        let picks = sampled_frame_indices(total, 30.0, cfg);
        assert_eq!(picks.len(), count, "{rate}");
        assert_eq!(
            picks,
            sampled_frame_indices(total, 30.0, up_to_cfg(count)),
            "{rate}"
        );
        assert_eq!(
            loader_frames(total, total, 30.0, cfg),
            (total, picks),
            "{rate}"
        );
    }
    let slow = VideoFetchConfig {
        loader_fps: Some(0.1),
        ..up_to_cfg(32)
    };
    assert_eq!(
        sampled_frame_indices(1800, 30.0, slow),
        vec![0, 359, 719, 1079, 1439, 1799]
    );
}

/// The loader's rate is the budget sampler's word alone: the placement that
/// resamples behind the loader keeps its picks under it.
#[test]
fn a_loader_rate_leaves_the_resampling_placement_alone() {
    let stated = VideoFetchConfig {
        loader_fps: Some(1.0),
        ..up_to_then_rate_cfg(2.0)
    };
    assert_eq!(
        sampled_frame_indices(300, 30.0, stated),
        sampled_frame_indices(300, 30.0, up_to_then_rate_cfg(2.0)),
    );
    assert_eq!(
        loader_frames(300, 300, 30.0, stated),
        loader_frames(300, 300, 30.0, up_to_then_rate_cfg(2.0)),
    );
}

/// `numpy.linspace(0, n - 1, min(n, 32), dtype=int)`, the engine's default
/// video loader; the min/max frame counts and the rate play no part.
#[test]
fn up_to_sampling_takes_every_frame_or_spreads_the_budget() {
    assert_eq!(
        sampled_frame_indices(16, 8.0, up_to_cfg(32)),
        (0..16).collect::<Vec<_>>()
    );
    assert_eq!(
        sampled_frame_indices(32, 30.0, up_to_cfg(32)),
        (0..32).collect::<Vec<_>>()
    );
    assert_eq!(
        sampled_frame_indices(50, 10.0, up_to_cfg(32)),
        vec![
            0, 1, 3, 4, 6, 7, 9, 11, 12, 14, 15, 17, 18, 20, 22, 23, 25, 26, 28, 30, 31, 33, 34,
            36, 37, 39, 41, 42, 44, 45, 47, 49
        ]
    );
    assert_eq!(
        sampled_frame_indices(36, 12.0, up_to_cfg(32)),
        vec![
            0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24, 25,
            27, 28, 29, 30, 31, 32, 33, 35
        ]
    );
    let long = sampled_frame_indices(1000, 30.0, up_to_cfg(32));
    assert_eq!(long.len(), 32);
    assert_eq!((long[0], long[1], long[16], long[31]), (0, 32, 515, 999));
    assert_eq!(sampled_frame_indices(1, 30.0, up_to_cfg(32)), vec![0]);
    assert_eq!(sampled_frame_indices(2, 30.0, up_to_cfg(32)), vec![0, 1]);
    assert_eq!(sampled_frame_indices(5, 30.0, up_to_cfg(0)), vec![0]);
    // The loader reads the first frame of a clip whose count it does not know.
    assert_eq!(sampled_frame_indices(0, 30.0, up_to_cfg(32)), vec![0]);
}

/// A budget under the clip's length is spread with numpy's two roundings
/// (`i x step`, then truncation), not the exact quotient: at 31 frames and
/// 23 picks, `11 x (30 / 22)` falls just short of 15 in float64, so the
/// loader's position 11 is frame 14.
#[test]
fn a_short_budget_is_spread_with_numpys_roundings() {
    let picks = vec![
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 19, 20, 21, 23, 24, 25, 27, 28, 30,
    ];
    assert_eq!(sampled_frame_indices(31, 30.0, up_to_cfg(23)), picks);
    assert_eq!(loader_frames(31, 31, 30.0, up_to_cfg(23)), (31, picks));
    // A stated rate lowers the budget the same way: 741 frames at 8 a second
    // under a rate of 0.25 are 23 picks, position 11 frame 369.
    let stated = VideoFetchConfig {
        loader_fps: Some(0.25),
        ..up_to_cfg(32)
    };
    let picks = sampled_frame_indices(741, 8.0, stated);
    assert_eq!(
        (picks.len(), picks[10], picks[11], picks[12]),
        (23, 336, 369, 403)
    );
}

/// Past the list cutoff those picks are described, not listed: 403 frames
/// under a budget of 201 are `i x (402 / 200)` truncated (position 100 is
/// frame 200, not 201), and the last step falls just short of frame 402,
/// which numpy takes all the same.
#[test]
fn a_budget_past_the_list_cutoff_is_described_with_numpys_roundings() {
    let selection = FrameSelection::from_metadata(metadata(Some(30.0), Some(403)), up_to_cfg(201))
        .expect("frame rate and count are known");
    assert!(selection.unique_count() > FFMPEG_MAX_SELECT_TERMS);
    assert_eq!(
        selection.select_filter().expect("described"),
        r"select='eq(n\,max(floor(ceil(n*200/402)*(402/200))\,eq(ceil(n*200/402)\,200)*402))'"
    );
    // The frames that expression picks, read as ffmpeg reads it, are the picks.
    let picked: Vec<usize> = (0..403_usize)
        .filter(|index| {
            let step = (*index as f64 * 200.0 / 402.0).ceil();
            let pinned = usize::from(step as usize == 200) * 402;
            ((step * (402.0 / 200.0)).floor() as usize).max(pinned) == *index
        })
        .collect();
    let listed: Vec<usize> = selection
        .unique_frames
        .iter()
        .map(|(index, _)| *index)
        .collect();
    assert_eq!((listed[100], listed.last()), (200, Some(&402)));
    assert_eq!(picked, listed);
}

/// Every budget past the list cutoff is described, also where the stride is
/// under 2: there a pick truncation moved one frame down sits more than half
/// a step below its own, so the truncated spread finds its step by `ceil`
/// (295 frames under a budget of 162, 337 under 185).
#[test]
fn every_budget_past_the_list_cutoff_is_described() {
    for total in 102..=340 {
        for max_frames in FFMPEG_MAX_SELECT_TERMS + 1..total {
            let selection = FrameSelection::from_metadata(
                metadata(Some(30.0), Some(total)),
                up_to_cfg(max_frames),
            )
            .expect("frame rate and count are known");
            let filter = selection.select_filter().expect("described");
            assert!(
                filter.matches("eq(n\\,").count() <= FFMPEG_SPREAD_EXTRA_TERMS + 1,
                "total={total} max_frames={max_frames}: listed, not described"
            );
        }
    }
}

#[test]
fn the_loader_sizes_a_clip_by_what_it_can_see() {
    // The claim holds: the usual spread; nothing claimed: the first frame.
    assert_eq!(loader_frame_indices(60, 60, 32), spread_evenly(60, 32));
    assert_eq!(
        loader_frame_indices(16, 16, 32),
        (0..16).collect::<Vec<_>>()
    );
    assert_eq!(loader_frame_indices(16, 16, 0), vec![0]);
    assert_eq!(loader_frame_indices(0, 0, 32), vec![0]);
    // A claim two or more frames too long gives way to the visible count.
    assert_eq!(loader_frame_total(58, 40), 40);
    assert_eq!(loader_frame_indices(58, 40, 32), spread_evenly(40, 32));
    assert_eq!(loader_frame_indices(77, 60, 32), spread_evenly(60, 32));
    // One frame too long: the claim stands and the pick past the end is left out.
    assert_eq!(loader_frame_total(61, 60), 61);
    let expected: Vec<usize> = spread_evenly(61, 32)
        .into_iter()
        .filter(|index| *index < 60)
        .collect();
    assert_eq!(expected.len(), 31);
    assert_eq!(expected.last(), Some(&58));
    assert_eq!(loader_frame_indices(61, 60, 32), expected);
    // Nothing visible at all: nothing to read.
    assert_eq!(loader_frame_indices(60, 0, 32), Vec::<usize>::new());
}

/// The connector's bounds, however tight or wide, leave the walk's picks
/// alone: a budget of 10 frames does not thin a 100 s clip, the 768 default
/// does not thin a 30 minute one, and the four-frame minimum does not pad a
/// two-frame clip; an empty clip has no picks.
#[test]
fn interval_sampling_ignores_the_frame_budget_and_the_minimum() {
    let tight = VideoFetchConfig {
        min_frames: 4,
        max_frames: 10,
        ..interval_cfg(1.0)
    };
    let hundred_seconds = sampled_frame_indices(3000, 30.0, tight);
    assert_eq!(hundred_seconds.len(), 101);
    assert_eq!(&hundred_seconds[..3], &[0, 30, 60]);
    assert_eq!(&hundred_seconds[99..], &[2970, 2999]);
    let long = sampled_frame_indices(54_000, 30.0, interval_cfg(1.0));
    assert_eq!(long.len(), 1801);
    assert_eq!(long.last(), Some(&53_999));
    assert_eq!(sampled_frame_indices(2, 30.0, tight), vec![0, 1]);
    assert_eq!(sampled_frame_indices(0, 30.0, tight), Vec::<usize>::new());
}

fn metadata(source_fps: Option<f64>, total_frames: Option<usize>) -> VideoMetadata {
    VideoMetadata {
        width: 64,
        height: 48,
        duration_seconds: Some(2.0),
        source_fps,
        total_frames,
        container_frames: total_frames,
        from_container: false,
    }
}

/// Frames and sampling of a decode, whichever runner produced them.
fn frames_and_sampling(decoded: DecodedVideoFrames) -> (Vec<Vec<u8>>, Option<VideoSamplingInfo>) {
    match decoded {
        DecodedVideoFrames::Rgb {
            video, sampling, ..
        } => (
            video
                .frame_refs()
                .expect("frame refs")
                .iter()
                .map(|frame| frame.data.to_vec())
                .collect(),
            sampling,
        ),
        DecodedVideoFrames::Images {
            frames, sampling, ..
        } => (
            frames
                .iter()
                .map(|frame| frame.to_rgb8().into_raw())
                .collect(),
            sampling,
        ),
    }
}

/// `false` when ffmpeg is not on PATH or will not write the clip.
async fn generate_clip(path: &Path, source: &str, output_args: &[&str]) -> bool {
    let generated = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            source,
        ])
        .args(output_args)
        .arg("-y")
        .arg(path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await;
    let probed = Command::new("ffprobe")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await;
    matches!((generated, probed), (Ok(generated), Ok(probed)) if generated.success() && probed.success())
}

#[test]
fn both_backends_sample_the_same_source_indices() {
    assert_eq!(sampled_frame_indices(60, 30.0, cfg()), vec![0, 19, 39, 59]);
    // Long clips clamp to max_frames; short ones repeat frames up to min_frames.
    assert_eq!(
        sampled_frame_indices(300, 30.0, cfg()),
        vec![0, 42, 85, 128, 170, 213, 256, 299]
    );
    assert_eq!(sampled_frame_indices(2, 30.0, cfg()), vec![0, 0, 0, 1]);
}

#[test]
fn frame_selection_needs_a_frame_rate_and_a_frame_count() {
    assert_eq!(
        FrameSelection::from_metadata(metadata(None, Some(60)), cfg()),
        None
    );
    assert_eq!(
        FrameSelection::from_metadata(metadata(Some(30.0), None), cfg()),
        None
    );
    assert_eq!(
        FrameSelection::from_metadata(metadata(Some(30.0), Some(0)), cfg()),
        None
    );

    let selection = FrameSelection::from_metadata(metadata(Some(30.0), Some(60)), cfg())
        .expect("frame rate and count are known");
    assert_eq!(selection.frame_indices, vec![0, 19, 39, 59]);
    assert_eq!(
        selection.unique_frames,
        vec![(0, 1), (19, 1), (39, 1), (59, 1)]
    );
    assert_eq!(
        selection.sampling_info(),
        VideoSamplingInfo {
            source_fps: 30.0,
            frame_indices: vec![0, 19, 39, 59],
        }
    );
}

#[test]
fn up_to_selection_follows_the_container_claim_and_the_stream_length() {
    let cfg = up_to_cfg(32);
    // No frame count anywhere: the loader reads one frame.
    let selection = FrameSelection::from_metadata(
        VideoMetadata {
            total_frames: None,
            container_frames: None,
            ..metadata(Some(25.0), None)
        },
        cfg,
    )
    .expect("a frame rate is enough");
    assert_eq!(selection.frame_indices, vec![0]);
    assert_eq!(
        selection.sampling_info(),
        VideoSamplingInfo {
            source_fps: 25.0,
            frame_indices: vec![0],
        }
    );
    // No frame rate either, and still no frame claimed: no loader rate stands here, so
    // the length is never read; the pick over no frames is the loader's one frame at
    // least, the first, as above. The prompt side is handed the rate as zero.
    assert_eq!(
        FrameSelection::from_metadata(metadata(None, None), cfg).map(|bare| bare.sampling_info()),
        Some(VideoSamplingInfo {
            source_fps: 0.0,
            frame_indices: vec![0],
        })
    );
    // The container runs longer than the stream (an audio tail): sized by the stream.
    let selection = FrameSelection::from_metadata(
        VideoMetadata {
            total_frames: Some(60),
            container_frames: Some(77),
            ..metadata(Some(30.0), None)
        },
        cfg,
    )
    .expect("frame rate and counts");
    assert_eq!(selection.total_frames, 60);
    assert_eq!(selection.frame_indices, spread_evenly(60, 32));
    // A decode one frame under the stream's estimate: the recovery sizes the
    // clip against the container's claim of 77, which the loader cuts to the
    // 59 frames seen, not against the 60 it was first cut to (a claim one
    // frame long would stand and keep the pick past the end out instead).
    let Resized::Selection(cut) = selection.sized_to_visible(59, cfg) else {
        panic!("one frame under the estimate: a selection over the visible frames");
    };
    assert_eq!(cut.total_frames, 59);
    assert_eq!(cut.frame_indices, spread_evenly(59, 32));
    // Longer by one frame: the claim stands, the pick past the end is left out.
    let selection = FrameSelection::from_metadata(
        VideoMetadata {
            total_frames: Some(60),
            container_frames: Some(61),
            ..metadata(Some(30.0), None)
        },
        cfg,
    )
    .expect("frame rate and counts");
    assert_eq!(selection.total_frames, 61);
    assert_eq!(selection.frame_indices.len(), 31);
    assert_eq!(selection.frame_indices.last(), Some(&58));
    // A decode that shows the stream shorter than claimed resizes the loader's way.
    let claimed = FrameSelection::from_metadata(metadata(Some(30.0), Some(58)), cfg)
        .expect("frame rate and count");
    assert_eq!(claimed.frame_indices, spread_evenly(58, 32));
    let Resized::Selection(resized) = claimed.sized_to_visible(40, cfg) else {
        panic!("shorter than claimed: a selection over the visible frames");
    };
    assert_eq!(resized.total_frames, 40);
    assert_eq!(resized.frame_indices, spread_evenly(40, 32));
    assert_eq!(resized.unique_count(), 32);
    assert_eq!(claimed.sized_to_visible(58, cfg), Resized::Unchanged);
    assert_eq!(claimed.sized_to_visible(0, cfg), Resized::Unchanged);
    // The rate walk: a visible clip shorter than one sampling interval is
    // empty, told apart from unchanged, so the decode refuses it the way a
    // probe of the true length would instead of resampling it by rate.
    let walk = VideoFetchConfig {
        sampling: FrameSampling::RateWalk {
            max_frames: 2048,
            temporal_patch_size: 2,
        },
        sample_fps: 2.0,
        ..cfg
    };
    let walked = FrameSelection::from_metadata(metadata(Some(30.0), Some(300)), walk)
        .expect("frame rate and count");
    assert_eq!(
        walked.sized_to_visible(10, walk),
        Resized::Empty { total_frames: 10 },
        "10 frames at 30 fps is 0.33 s, under the 0.5 s interval at 2 fps"
    );
    assert!(matches!(
        walked.sized_to_visible(60, walk),
        Resized::Selection(_)
    ));
    // A probe that decoded no frame says nothing about the length: unchanged, so the
    // decode reports its own errors instead of a length refusal.
    assert_eq!(walked.sized_to_visible(0, walk), Resized::Unchanged);
    assert!(the_familys_rule_picks_nothing(10, 30.0, walk).ends_with("(0.500 s)"));
    // The rate is shown as configured, not widened.
    let tenth = VideoFetchConfig {
        sample_fps: 0.3,
        ..walk
    };
    assert!(
        the_familys_rule_picks_nothing(10, 30.0, tenth)
            .contains("at 0.3 frames a second (3.333 s)"),
        "{}",
        the_familys_rule_picks_nothing(10, 30.0, tenth)
    );
    // The rate-based samplings keep needing a count and are never resized.
    assert_eq!(
        FrameSelection::from_metadata(
            VideoMetadata {
                total_frames: None,
                container_frames: None,
                ..metadata(Some(25.0), None)
            },
            self::cfg(),
        ),
        None
    );
    let even = FrameSelection::from_metadata(metadata(Some(30.0), Some(60)), self::cfg())
        .expect("frame rate and count");
    assert_eq!(even.sized_to_visible(40, self::cfg()), Resized::Unchanged);
    // The rounded even spread follows its loader like the budgeted rules: the
    // container's claim cut to the stream where that runs two or more frames
    // shorter, a claim one frame too long kept with the pick past the end
    // left out, and a decode that shows the stream shorter resized the
    // loader's way.
    let rounded = VideoFetchConfig {
        sampling: FrameSampling::EvenRounded,
        ..VideoFetchConfig::default()
    };
    let selection = FrameSelection::from_metadata(
        VideoMetadata {
            total_frames: Some(60),
            container_frames: Some(77),
            ..metadata(Some(30.0), None)
        },
        rounded,
    )
    .expect("frame rate and counts");
    assert_eq!(selection.total_frames, 60);
    assert_eq!(selection.frame_indices, vec![0, 20, 39, 59]);
    let Resized::Selection(cut) = selection.sized_to_visible(59, rounded) else {
        panic!("one frame under the estimate: a selection over the visible frames");
    };
    assert_eq!(cut.total_frames, 59);
    assert_eq!(cut.frame_indices, vec![0, 19, 39, 58]);
    let selection = FrameSelection::from_metadata(
        VideoMetadata {
            total_frames: Some(60),
            container_frames: Some(61),
            ..metadata(Some(30.0), None)
        },
        rounded,
    )
    .expect("frame rate and counts");
    assert_eq!(selection.total_frames, 61);
    assert_eq!(selection.frame_indices, vec![0, 20, 40]);
    let claimed = FrameSelection::from_metadata(metadata(Some(30.0), Some(58)), rounded)
        .expect("frame rate and count");
    assert_eq!(claimed.frame_indices, vec![0, 19, 38, 57]);
    let Resized::Selection(resized) = claimed.sized_to_visible(40, rounded) else {
        panic!("shorter than claimed: a selection over the visible frames");
    };
    assert_eq!(resized.total_frames, 40);
    assert_eq!(resized.frame_indices, vec![0, 13, 26, 39]);
    assert_eq!(claimed.sized_to_visible(58, rounded), Resized::Unchanged);
    assert_eq!(claimed.sized_to_visible(0, rounded), Resized::Unchanged);
}

#[test]
fn select_filter_escapes_commas_and_lists_each_distinct_index_once() {
    let selection = FrameSelection::from_metadata(metadata(Some(30.0), Some(2)), cfg())
        .expect("frame rate and count are known");
    assert_eq!(selection.frame_indices, vec![0, 0, 0, 1]);
    assert_eq!(selection.unique_count(), 2);
    assert_eq!(
        selection.select_filter().expect("two terms are listed"),
        r"select='eq(n\,0)+eq(n\,1)'"
    );

    let selection = FrameSelection::from_metadata(metadata(Some(30.0), Some(60)), cfg())
        .expect("frame rate and count are known");
    assert_eq!(
        selection.select_filter().expect("four terms are listed"),
        r"select='eq(n\,0)+eq(n\,19)+eq(n\,39)+eq(n\,59)'"
    );
}

#[test]
fn a_long_selection_is_described_rather_than_listed() {
    // The nearest-frame spread spells ties-to-even out of floor, gt, eq and
    // mod, as spread_select_filter documents; x is the picker's own position.
    let x = "round(n*767/17999)*(17999/767)";
    for (sampling, expected) in [
        (
            FrameSampling::Even,
            r"select='eq(n\,floor(round(n*767/17999)*17999/767))'".to_string(),
        ),
        (
            FrameSampling::EvenRounded,
            format!(
                r"select='eq(n\,floor({x})+gt({x}-floor({x})\,0.5)+eq({x}-floor({x})\,0.5)*mod(floor({x})\,2))'"
            ),
        ),
    ] {
        let long = VideoFetchConfig {
            max_frames: 768,
            sampling,
            ..cfg()
        };
        let selection = FrameSelection::from_metadata(metadata(Some(30.0), Some(18_000)), long)
            .expect("frame rate and count are known");
        assert!(selection.unique_count() > FFMPEG_MAX_SELECT_TERMS);

        let filter = selection.select_filter().expect("described");
        assert_eq!(filter, expected, "{sampling:?}");
        assert!(
            filter.matches('+').count() < FFMPEG_MAX_SELECT_TERMS,
            "a selection past the cutoff is described, not listed"
        );
    }
}

/// A long interval selection is described, not listed, while its stride is
/// stable: its picks are a fixed stride from the first frame plus the clip's
/// last frame, so the filter is the spread of its own frames plus one
/// trailing term, a string of constant size (what [`PICK_RECORD_BYTES`]
/// counts on for these clips). A stride that sits by a whole number (a
/// request rate of 1.999600079984003 at 30 fps, a container rate of
/// 30.003000300030003 at 1 fps) flips between two values and is listed
/// instead; that path is priced in the same constant and bounded by the
/// argument length, a known limit.
#[test]
fn a_long_interval_selection_is_described_in_constant_size_at_a_stable_stride() {
    let interval = VideoFetchConfig {
        sampling: FrameSampling::Interval,
        sample_fps: 1.0,
        ..cfg()
    };
    for fps in [30.0, 29.97, 25.0, 24.0, 23.976, 60.0, 15.0] {
        let selection =
            FrameSelection::from_metadata(metadata(Some(fps), Some(1_080_000)), interval)
                .expect("frame rate and count are known");
        assert!(selection.unique_count() > FFMPEG_MAX_SELECT_TERMS, "{fps}");
        let filter = selection.select_filter().expect("described");
        assert!(
            filter.starts_with("select='eq(n\\,floor("),
            "{fps}: described, not listed: {filter}"
        );
        assert!(
            filter.matches('+').count() <= FFMPEG_SPREAD_EXTRA_TERMS && filter.len() < 256,
            "{fps}: {} explicit terms, {} bytes: {filter}",
            filter.matches('+').count(),
            filter.len()
        );
    }
}

/// The selection run through ffmpeg itself, where it is installed: a
/// synthetic clip longer than the list cutoff, the filter as the crate
/// builds it in both of its shapes (the described spread and the explicit
/// list), the frames ffmpeg hands back read as the source indices they
/// carry, so the frames picked are the Rust selection's.
#[tokio::test]
async fn the_selection_picks_the_same_frames_through_ffmpeg() {
    use std::process::{Command as Sync, Stdio};
    if !video_tools_available() {
        return;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let total = 900usize;
    let fps = 30.0;
    let path = dir.path().join("clip.mkv");
    // Frame i carries i in its pixels: sixteen 4x4 blocks, white where
    // the bit is set, black elsewhere, kept exact by a lossless codec
    // every ffmpeg build carries, so a decoded frame names its own index.
    let side = 16usize;
    let mut raw = Vec::with_capacity(total * side * side * 3);
    for index in 0..total {
        for y in 0..side {
            for x in 0..side {
                let bit = (y / 4) * 4 + x / 4;
                let value = if (index >> bit) & 1 == 1 { 255u8 } else { 0u8 };
                raw.extend_from_slice(&[value, value, value]);
            }
        }
    }
    let mut encode = Sync::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "16x16",
            "-r",
            "30",
            "-i",
            "pipe:0",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "ffv1",
        ])
        .arg(&path)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("ffmpeg runs");
    {
        use std::io::Write;
        let mut stdin = encode.stdin.take().expect("ffmpeg stdin");
        stdin.write_all(&raw).expect("frames written");
    }
    let encoded = encode.wait_with_output().expect("ffmpeg finishes");
    assert!(
        encoded.status.success(),
        "ffmpeg encode: {}",
        String::from_utf8_lossy(&encoded.stderr)
    );
    // every frame, decoded the way the selected frames are decoded
    let mut all = ffmpeg_decode_command(2, true);
    all.arg(&path);
    all.args([
        "-vf",
        RGB_CONVERSION,
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]);
    let all = run_video_command_output(all, "ffmpeg", 0, usize::MAX)
        .await
        .expect("full decode");
    assert!(all.status.success());
    let every_frame = parse_ppm_stream(&all.stdout).expect("ppm frames");
    assert_eq!(every_frame.len(), total, "the clip holds every frame");
    let index_of = |frame: &image::DynamicImage| -> usize {
        let rgb = frame.to_rgb8();
        assert_eq!((rgb.width(), rgb.height()), (16, 16));
        (0..16u32).fold(0usize, |index, bit| {
            let (x, y) = (bit % 4 * 4 + 2, bit / 4 * 4 + 2);
            let bright = rgb.get_pixel(x, y)[0] > 127;
            index | (usize::from(bright) << bit)
        })
    };
    assert_eq!(
        every_frame.iter().map(index_of).collect::<Vec<_>>(),
        (0..total).collect::<Vec<_>>(),
        "the clip's frames decode to their own indices, in order"
    );
    // The loader's spread, an exact rate spread, and a rate whose picks
    // end on the clip's last frame (the spread plus one explicit term):
    // all three are the described form, and all three go through ffmpeg.
    for (label, config, extra_terms) in [
        ("loader spread", up_to_cfg(300), 0),
        (
            "rate spread ending on the last frame",
            interval_cfg(15.0),
            1,
        ),
        (
            "exact rate spread",
            VideoFetchConfig {
                sample_fps: 12.0,
                max_frames: 768,
                ..cfg()
            },
            0,
        ),
    ] {
        let selection = FrameSelection::from_metadata(metadata(Some(fps), Some(total)), config)
            .expect("frame rate and count are known");
        assert!(
            selection.unique_count() > FFMPEG_MAX_SELECT_TERMS,
            "{label}: {} distinct frames are past the list limit",
            selection.unique_count()
        );
        let filter = selection.select_filter().expect("described");
        assert!(
            filter.starts_with("select='eq(n\\,floor("),
            "{label}: described, not listed: {filter}"
        );
        assert_eq!(
            filter.matches('+').count(),
            extra_terms,
            "{label}: explicit terms beyond the spread: {filter}"
        );
        let mut command = ffmpeg_decode_command(2, true);
        command.arg(&path);
        FfmpegFrameArgs::selected(&selection)
            .await
            .expect("described, under the list bound")
            .apply(&mut command);
        command.args([
            "-f",
            "image2pipe",
            "-vcodec",
            "ppm",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]);
        let output = run_video_command_output(command, "ffmpeg", 0, usize::MAX)
            .await
            .expect("selected decode");
        assert!(
            output.status.success(),
            "{label}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let picked = parse_ppm_stream(&output.stdout).expect("ppm frames");
        let indices: Vec<usize> = picked.iter().map(index_of).collect();
        let expected: Vec<usize> = selection
            .unique_frames
            .iter()
            .map(|(index, _)| *index)
            .collect();
        assert_eq!(
            indices, expected,
            "{label}: ffmpeg picked other frames than the selection"
        );
    }
}

/// `(offset, header length, size)` of the first `kind` box in
/// `bytes[start..end]`.
fn mp4_child(bytes: &[u8], start: usize, end: usize, kind: [u8; 4]) -> (usize, usize, usize) {
    let mut offset = start;
    while offset + 8 <= end {
        let stated = u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap());
        let (size, header) = match stated {
            1 => (
                u64::from_be_bytes(bytes[offset + 8..offset + 16].try_into().unwrap()) as usize,
                16,
            ),
            0 => (end - offset, 8),
            stated => (stated as usize, 8),
        };
        if bytes[offset + 4..offset + 8] == kind {
            return (offset, header, size);
        }
        offset += size;
    }
    panic!("no {} box", String::from_utf8_lossy(&kind));
}

/// The payload bounds of the box at the end of `kinds`, each kind
/// the first of its name inside the previous one.
pub(super) fn mp4_payload(bytes: &[u8], kinds: &[[u8; 4]]) -> (usize, usize) {
    let (mut start, mut end) = (0, bytes.len());
    for kind in kinds {
        let (offset, header, size) = mp4_child(bytes, start, end, *kind);
        start = offset + header;
        end = offset + size;
    }
    (start, end)
}

/// Writes `width` into the first track's first sample entry, the muxer's
/// stated size the container reader reports: a clip whose stated size is
/// not the decoder's.
fn narrow_first_sample_entry(path: &Path, width: u16) {
    use std::fs as std_fs;
    let mut bytes = std_fs::read(path).expect("clip bytes");
    let (stsd, _) = mp4_payload(
        &bytes,
        &[*b"moov", *b"trak", *b"mdia", *b"minf", *b"stbl", *b"stsd"],
    );
    // After the sample description's version, flags and entry count, the
    // first entry: its width sits 32 bytes in (the sample entry header,
    // then the visual entry's reserved fields).
    let entry = stsd + 8;
    bytes[entry + 32..entry + 34].copy_from_slice(&width.to_be_bytes());
    std_fs::write(path, bytes).expect("clip rewritten");
}

/// Writes a 90-degree display rotation into the first track's header
/// matrix, the way a phone stores a portrait recording: the rotation lives
/// in the container, the coded size stays what it was. Written by hand
/// because not every ffmpeg build turns a `rotate` tag into the matrix.
fn rotate_first_track(path: &Path) {
    use std::fs as std_fs;
    let mut bytes = std_fs::read(path).expect("clip bytes");
    let (tkhd, _) = mp4_payload(&bytes, &[*b"moov", *b"trak", *b"tkhd"]);
    let payload = tkhd;
    let matrix = payload + if bytes[payload] == 1 { 52 } else { 40 };
    let rotated: [i32; 9] = [0, 65536, 0, -65536, 0, 0, 0, 0, 1 << 30];
    let (slots, _) = bytes[matrix..matrix + 36].as_chunks_mut::<4>();
    for (slot, value) in slots.iter_mut().zip(rotated) {
        *slot = value.to_be_bytes();
    }
    std_fs::write(path, bytes).expect("clip rewritten");
}

/// A one-second 64x48 clip at 24 fps written by ffmpeg into `dir`, or
/// `None` where the tools are not installed.
fn small_clip(dir: &Path, name: &str) -> Option<PathBuf> {
    use std::process::Command as Sync;
    if !video_tools_available() {
        return None;
    }
    let path = dir.join(name);
    let encoded = Sync::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x48:rate=24:duration=1",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "mpeg4",
        ])
        .arg(&path)
        .output()
        .expect("ffmpeg runs");
    assert!(
        encoded.status.success(),
        "ffmpeg wrote the clip: {}",
        String::from_utf8_lossy(&encoded.stderr)
    );
    Some(path)
}

/// A clip stored with a 90-degree display rotation (the portrait phone
/// shape) through both runners, where the tools are installed: the headed
/// decode autorotates and hands back the transposed size, which the size
/// check accepts on the first decode; the raw runner, without
/// autorotation, frames the coded size.
#[tokio::test]
async fn a_rotated_clip_decodes_through_both_runners() {
    let dir = tempfile::tempdir().expect("temp dir");
    let Some(path) = small_clip(dir.path(), "rotated.mp4") else {
        return;
    };
    rotate_first_track(&path);
    let metadata = probe_video_metadata(&path).await.expect("metadata");
    assert_eq!(
        (metadata.width, metadata.height),
        (64, 48),
        "the coded size"
    );
    let config = up_to_cfg(4);
    let selection =
        FrameSelection::from_metadata(metadata, config).expect("frame rate and count are known");
    let headed = decode_video_with_ffmpeg_ppm(&path, config, metadata, Some(&selection), None)
        .await
        .expect("the headed decode accepts the transposed frames");
    assert_eq!(headed.frames.len(), selection.frame_indices.len());
    assert_eq!((headed.frames[0].width, headed.frames[0].height), (48, 64));
    let raw = decode_video_with_ffmpeg_raw(&path, config, metadata, Some(&selection), None)
        .await
        .expect("the raw decode frames the coded size");
    assert_eq!(raw.frames.len(), selection.frame_indices.len());
    assert_eq!((raw.frames[0].width, raw.frames[0].height), (64, 48));
}

/// A clip whose sample entry states half its width: the container path
/// reports that size, the headed decode fails on the frames' real size,
/// the probe is read, and the second headed decode returns the frames at
/// the probe's size.
#[tokio::test]
async fn a_container_size_the_decoder_disagrees_with_is_re_read_from_the_probe() {
    let dir = tempfile::tempdir().expect("temp dir");
    let Some(path) = small_clip(dir.path(), "narrow.mp4") else {
        return;
    };
    narrow_first_sample_entry(&path, 32);
    let metadata = probe_video_metadata(&path).await.expect("metadata");
    assert!(metadata.from_container, "read from the container's tables");
    assert_eq!(
        (metadata.width, metadata.height),
        (32, 48),
        "the stated size"
    );
    let config = up_to_cfg(4);
    let selection =
        FrameSelection::from_metadata(metadata, config).expect("frame rate and count are known");
    let input_bytes = std::fs::metadata(&path).expect("clip size").len() as usize;
    let planned = selection.unique_count() * (32 * 48 * 3 + 64);
    let budget = limited_video_budget(planned);
    let refused = decode_video_with_ffmpeg_runners(
        &path,
        input_bytes,
        config,
        Some(metadata),
        Some(&selection),
        Some(&budget),
    )
    .await;
    assert!(matches!(
        refused,
        Err(MediaConnectorError::InputBudgetExhausted(_))
    ));
    assert_eq!(budget.usage.lock().unwrap().peak, planned);

    let decoded = decode_video_with_ffmpeg_runners(
        &path,
        input_bytes,
        config,
        Some(metadata),
        Some(&selection),
        None,
    )
    .await
    .expect("the retry on the probe's size succeeds");
    let DecodedVideoFrames::Rgb { video, .. } = decoded else {
        panic!("the second headed decode returns raw RGB frames");
    };
    assert_eq!(video.frames.len(), selection.frame_indices.len());
    assert_eq!((video.frames[0].width, video.frames[0].height), (64, 48));
}

/// The same clip with the probe unable to run: the mismatch stands and
/// the request ends in the headed PNG runner, whose frames carry their
/// own size, never framed raw by the container's.
#[tokio::test]
async fn a_container_size_mismatch_with_no_probe_ends_in_the_headed_png_runner() {
    let dir = tempfile::tempdir().expect("temp dir");
    let Some(path) = small_clip(dir.path(), "narrow-no-probe.mp4") else {
        return;
    };
    narrow_first_sample_entry(&path, 32);
    let metadata = probe_video_metadata(&path).await.expect("metadata");
    assert!(metadata.from_container);
    let config = up_to_cfg(4);
    let selection =
        FrameSelection::from_metadata(metadata, config).expect("frame rate and count are known");
    let input_bytes = std::fs::metadata(&path).expect("clip size").len() as usize;
    let limit = 256 * 1024;
    let budget = limited_video_budget(limit);
    probe_switch::UNAVAILABLE.with(|off| off.set(true));
    let decoded = decode_video_with_ffmpeg_runners(
        &path,
        input_bytes,
        config,
        Some(metadata),
        Some(&selection),
        Some(&budget),
    )
    .await;
    probe_switch::UNAVAILABLE.with(|off| off.set(false));
    let DecodedVideoFrames::Images { frames, .. } = decoded.expect("the headed PNG runner") else {
        panic!("a size mismatch without a probe ends in the headed PNG runner");
    };
    assert_eq!(frames.len(), selection.frame_indices.len());
    assert_eq!((frames[0].width(), frames[0].height()), (64, 48));
    let pixels: usize = frames.iter().map(|frame| frame.as_bytes().len()).sum();
    let peak = budget.usage.lock().unwrap().peak;
    assert!(
        peak > pixels && peak <= limit,
        "charged {peak} bytes for {pixels} bytes of pixels"
    );
}

#[test]
fn the_described_selection_covers_the_same_frames() {
    // ffmpeg evaluates the expression per frame with its own `round` (half
    // away from zero); the clips include the parity set's 10-minute clip at
    // 24 fps and the shapes the nearest-frame spread is checked against.
    let cases = [
        (30.0, 9_000, 768),
        (30.0, 18_000, 768),
        (30.0, 36_000, 768),
        (30.0, 7_500, 300),
        (24.0, 14_400, 768),
        (30.0, 1_800, 768),
        (24.0, 2_400, 768),
        (24.0, 1_500, 768),
        // 103 picks over 1238 frames: pick 51 falls on 618.5 exactly, a tie
        // whose floor is even (the connector takes 618, ffmpeg's `round`
        // would take 619).
        (24.0, 1_238, 768),
        (25.0, 1_289, 768),
        // 139 picks over 1672 frames: step 69 is a tie in exact arithmetic
        // (835.5) that the picker's `i * step` lands just under (835).
        (24.0, 1_672, 768),
    ];
    for sampling in [FrameSampling::Even, FrameSampling::EvenRounded] {
        for (fps, total, max_frames) in cases {
            let selection = FrameSelection::from_metadata(
                metadata(Some(fps), Some(total)),
                VideoFetchConfig {
                    max_frames,
                    sampling,
                    ..cfg()
                },
            )
            .expect("frame rate and count are known");
            assert!(selection.unique_count() > FFMPEG_MAX_SELECT_TERMS);
            let last = total - 1;
            let denom = selection.frame_indices.len() - 1;
            let frame_at = |step: f64| match sampling {
                // The picker's arithmetic: the stride rounded once, then scaled.
                FrameSampling::EvenRounded => {
                    (step * (last as f64 / denom as f64)).round_ties_even() as usize
                }
                _ => (step * last as f64 / denom as f64).floor() as usize,
            };
            let described: Vec<usize> = (0..total)
                .filter(|index| {
                    let step = ((index * denom) as f64 / last as f64).round();
                    frame_at(step) == *index
                })
                .collect();
            let listed: Vec<usize> = selection
                .unique_frames
                .iter()
                .map(|(index, _)| *index)
                .collect();
            assert_eq!(
                described, listed,
                "{sampling:?} total={total} max_frames={max_frames}"
            );
            assert!(
                selection.spread_select_filter().is_some(),
                "{sampling:?} total={total} max_frames={max_frames}: not described"
            );
        }
    }
    // The same shapes under the rounded spread with the container claiming
    // one frame past the stream: the pick at the claimed end is dropped, and
    // the expression (the spread of one step more, bounded below that frame,
    // plus its explicit terms) selects exactly the remaining picks.
    for (fps, total, max_frames) in cases {
        let claimed = total + 1;
        let selection = FrameSelection::from_metadata(
            VideoMetadata {
                total_frames: Some(total),
                container_frames: Some(claimed),
                ..metadata(Some(fps), None)
            },
            VideoFetchConfig {
                max_frames,
                sampling: FrameSampling::EvenRounded,
                ..cfg()
            },
        )
        .expect("frame rate and counts are known");
        let last = claimed - 1;
        assert_eq!(selection.total_frames, claimed);
        assert!(selection
            .frame_indices
            .last()
            .is_some_and(|end| *end < last));
        let filter = selection
            .spread_select_filter()
            .unwrap_or_else(|| panic!("cut: total={total} max_frames={max_frames}: not described"));
        assert!(
            filter.contains(&format!("*lt(n\\,{last})")),
            "cut: total={total} max_frames={max_frames}: {filter}"
        );
        // The planned spread had one pick more than the selection keeps.
        let denom = selection.frame_indices.len();
        let frame_at = |step: f64| (step * (last as f64 / denom as f64)).round_ties_even() as usize;
        let mut described: Vec<usize> = (0..last)
            .filter(|index| {
                let step = ((index * denom) as f64 / last as f64).round();
                frame_at(step) == *index
            })
            .collect();
        described.extend(explicit_terms(&filter));
        described.sort_unstable();
        described.dedup();
        let listed: Vec<usize> = selection
            .unique_frames
            .iter()
            .map(|(index, _)| *index)
            .collect();
        assert_eq!(
            described, listed,
            "cut: total={total} max_frames={max_frames}"
        );
    }
}

/// The frames a described filter lists explicitly beside its spread, the
/// `+eq(n\,N)` terms.
fn explicit_terms(filter: &str) -> Vec<usize> {
    filter
        .split("+eq(n\\,")
        .skip(1)
        .filter_map(|rest| rest.split(')').next()?.parse().ok())
        .collect()
}

#[test]
fn a_nearest_frame_tie_is_described_to_even() {
    // 10 frames at 4 fps, 5 picks at 0, 2.25, 4.5, 6.75 and 9: the connector
    // takes 0, 2, 4 (the tie, to even), 7 and 9. ffmpeg's `round` would take
    // the tie to 5 and its `floor` would take 6.75 to 6; the ties-to-even
    // expression picks this set. Five frames are still listed (under the
    // term limit), but the description is there for a longer clip.
    let rounded = VideoFetchConfig {
        sampling: FrameSampling::EvenRounded,
        ..cfg()
    };
    assert_eq!(sampled_frame_indices(10, 4.0, rounded), vec![0, 2, 4, 7, 9]);
    let selection = FrameSelection::from_metadata(metadata(Some(4.0), Some(10)), rounded)
        .expect("frame rate and count are known");
    let described = selection
        .spread_select_filter()
        .expect("a tie to even is described");
    assert!(described.contains("mod(floor("), "{described}");
    assert_eq!(
        selection.select_filter().expect("five terms are listed"),
        r"select='eq(n\,0)+eq(n\,2)+eq(n\,4)+eq(n\,7)+eq(n\,9)'"
    );
}

/// Every nearest-frame spread over the term limit is described, ties
/// included: a sweep over the clip lengths from 51 s to 400 s at the
/// common frame rates (every length at 24 fps, every 13th at the others),
/// where the half-away-from-zero form left about one clip in five listed.
#[test]
fn every_nearest_frame_spread_over_the_term_limit_is_described() {
    let rounded = VideoFetchConfig {
        max_frames: 768,
        sampling: FrameSampling::EvenRounded,
        ..cfg()
    };
    let mut checked = 0usize;
    for (fps, stride) in [(24usize, 1usize), (25, 13), (30, 13), (60, 13)] {
        for total in (51 * fps..=400 * fps).step_by(stride) {
            let selection =
                FrameSelection::from_metadata(metadata(Some(fps as f64), Some(total)), rounded)
                    .expect("frame rate and count are known");
            if selection.unique_count() <= FFMPEG_MAX_SELECT_TERMS {
                continue;
            }
            checked += 1;
            assert!(
                selection.spread_select_filter().is_some(),
                "{fps} fps, {total} frames ({} picks): listed, not described",
                selection.unique_count()
            );
        }
    }
    assert!(checked > 8_000, "{checked} selections checked");
    // The same lengths with the container claiming one frame past the
    // stream: the loader's read drops the pick at the claimed end, and the
    // selection is still described (the spread of one step more, bounded
    // below that frame) rather than listed.
    let mut checked_cut = 0usize;
    for (fps, stride) in [(24usize, 1usize), (25, 13), (30, 13), (60, 13)] {
        for total in (51 * fps..=400 * fps).step_by(stride) {
            let selection = FrameSelection::from_metadata(
                VideoMetadata {
                    total_frames: Some(total),
                    container_frames: Some(total + 1),
                    ..metadata(Some(fps as f64), None)
                },
                rounded,
            )
            .expect("frame rate and counts are known");
            if selection.unique_count() <= FFMPEG_MAX_SELECT_TERMS {
                continue;
            }
            checked_cut += 1;
            assert_eq!(selection.total_frames, total + 1);
            assert!(
                selection.spread_select_filter().is_some(),
                "{fps} fps, {total} of {} frames ({} picks): listed, not described",
                total + 1,
                selection.unique_count()
            );
        }
    }
    assert!(checked_cut > 8_000, "{checked_cut} cut selections checked");
}

/// A selection with no even spread in it (gaps alternating 4 and 2) keeps
/// the explicit list; one that is its own even spread plus a trailing
/// frame, which the picker's whole-stream spread misses, is described by
/// that spread, bounded to its last frame, plus the frame.
#[test]
fn a_selection_the_formula_misses_keeps_the_explicit_list() {
    let mut selection = FrameSelection::from_metadata(metadata(Some(30.0), Some(18_000)), cfg())
        .expect("frame rate and count are known");
    selection.unique_frames = (0..FFMPEG_MAX_SELECT_TERMS + 1)
        .map(|index| (index * 3 + index % 2, 1))
        .collect();
    assert!(selection.spread_select_filter().is_none());
    assert!(selection
        .select_filter()
        .expect("a short list is built")
        .starts_with(r"select='eq(n\,0)+"));

    selection.unique_frames = (0..FFMPEG_MAX_SELECT_TERMS + 1)
        .map(|index| (index * 3, 1))
        .collect();
    let filter = selection.select_filter().expect("described");
    assert_eq!(
        filter,
        r"select='eq(n\,floor(round(n*99/297)*297/99))*lte(n\,297)+eq(n\,300)'"
    );
}

#[test]
fn a_frame_count_the_container_made_up_still_builds_a_filter() {
    // The count is whatever the file claims. Walking every frame of it to
    // find the ones the formula picks turns a made-up claim into a stall
    // before ffmpeg is even started.
    let selection = FrameSelection::from_metadata(
        metadata(Some(30.0), Some(usize::MAX / 2)),
        VideoFetchConfig {
            max_frames: 768,
            ..cfg()
        },
    )
    .expect("frame rate and count are known");

    let filter = selection.select_filter().expect("described");
    assert!(
        filter.contains("floor(round("),
        "described, not listed: {filter}"
    );
}

/// An interval walk no spread describes (two picks a second less a hair, at
/// 30 fps: strides of 15 and 16) is stated as the walk itself, in constant
/// size whatever the clip's length, the first frame named outright (not
/// through the start value of `prev_selected_n`, which differs between
/// ffmpeg builds) and the clip's last frame named when the walk kept it; a
/// walk a spread describes keeps the spread.
#[test]
fn an_interval_walk_no_spread_describes_is_stated_as_the_walk() {
    let rate = 1.999_600_079_984_003;
    let long =
        FrameSelection::from_metadata(metadata(Some(30.0), Some(600_000)), interval_cfg(rate))
            .expect("frame rate and count are known");
    assert!(long.spread_select_filter().is_none());
    assert_eq!(long.unique_frames.last(), Some(&(599_999, 1)));
    let filter = long.select_filter().expect("stated, not listed");
    assert_eq!(
        filter,
        r"select='eq(n\,0)+eq(n\,max(ceil(((prev_selected_n/30.0)+(1/1.999600079984003)-0.0001)*30.0)\,prev_selected_n+1))+eq(n\,599999)'"
    );
    assert!(filter.len() < 180, "{}", filter.len());
    // The same length for a clip a thousand times shorter.
    let short =
        FrameSelection::from_metadata(metadata(Some(30.0), Some(6_000)), interval_cfg(rate))
            .expect("frame rate and count are known");
    assert_eq!(
        short.select_filter().expect("stated").len(),
        filter.len() - 2,
        "two digits fewer in the last frame"
    );
    // A stable stride keeps the proven spread.
    let stable =
        FrameSelection::from_metadata(metadata(Some(30.0), Some(600_000)), interval_cfg(1.0))
            .expect("frame rate and count are known");
    assert!(stable
        .select_filter()
        .expect("described")
        .starts_with(r"select='eq(n\,floor("));
    // Under the term cutoff the picks are listed as before.
    let few = FrameSelection::from_metadata(metadata(Some(30.0), Some(900)), interval_cfg(rate))
        .expect("frame rate and count are known");
    assert!(few.unique_count() <= FFMPEG_MAX_SELECT_TERMS);
    assert!(few
        .select_filter()
        .expect("listed")
        .starts_with(r"select='eq(n\,0)+eq(n\,"));
    // A selection built without the walk's rate (the OpenCV path's, a test's)
    // is not stated as the walk.
    let unmarked = FrameSelection::new(30.0, 600_000, 600_000, long.frame_indices.clone());
    assert!(unmarked.interval_walk_filter().is_none());
}

/// A list longer than the decoder can be given is refused before it is
/// built, with its own error naming the picks, the list's length and the
/// bound; a list under the bound is built, past 64 KiB as under it. No rule
/// builds such a list today (the interval walk is stated as itself), so the
/// selection is built by hand from the walk's picks.
#[test]
fn a_listed_selection_longer_than_the_decoder_can_be_given_is_refused() {
    let rate = 1.999_600_079_984_003;
    let long = FrameSelection::new(
        30.0,
        600_000,
        600_000,
        sampled_frame_indices(600_000, 30.0, interval_cfg(rate)),
    );
    assert!(long.spread_select_filter().is_none());
    let listed = format!(
        "select='{}'",
        long.unique_indices()
            .iter()
            .map(|index| format!("eq(n\\,{index})"))
            .collect::<Vec<_>>()
            .join("+")
    );
    assert!(listed.len() > FFMPEG_MAX_LISTED_FILTER_BYTES);
    let error = long.select_filter().expect_err("too long to be given");
    assert!(
        matches!(
            error,
            MediaConnectorError::FrameListTooLong { picks, bytes, limit }
                if picks == long.unique_count()
                    && bytes == listed.len()
                    && limit == FFMPEG_MAX_LISTED_FILTER_BYTES
        ),
        "{error}"
    );
    assert_eq!(error.fault(), MediaFault::Client);
    assert_eq!(error.code().as_str(), "media_too_large");

    let mut lengths = Vec::new();
    for total_frames in [60_000, 120_000] {
        let short = FrameSelection::new(
            30.0,
            total_frames,
            total_frames,
            sampled_frame_indices(total_frames, 30.0, interval_cfg(rate)),
        );
        assert!(short.unique_count() > FFMPEG_MAX_SELECT_TERMS);
        let filter = short.select_filter().expect("under the bound, listed");
        assert_eq!(filter.len(), short.listed_filter_len());
        assert!(filter.starts_with(r"select='eq(n\,0)+eq(n\,"), "{filter}");
        lengths.push(filter.len());
    }
    assert!(
        lengths[0] < 64 * 1024 && lengths[1] > 64 * 1024,
        "a list past 64 KiB is built like one under it: {lengths:?}"
    );
}

#[test]
fn expanding_selected_frames_repeats_them_to_match_the_indices() {
    let selection = FrameSelection::from_metadata(metadata(Some(30.0), Some(2)), cfg())
        .expect("frame rate and count are known");
    assert_eq!(
        selection
            .expand(vec!['a', 'b'])
            .expect("one frame per distinct index"),
        vec!['a', 'a', 'a', 'b']
    );
    // A short or long decode fails the runner instead of misaligning the indices.
    assert!(selection.expand(vec!['a']).is_err());
    assert!(selection.expand(vec!['a', 'b', 'c']).is_err());
}

/// A stated release of 5.1 or later takes the current flag, and so does a
/// build that states no release: a git snapshot (the static downloads), a
/// dated build, an empty banner, unless its `libavcodec` line is older than
/// release 5.1's (59.37). A stated release before 5.1 takes the flag those
/// builds know, and so does a snapshot with that older library line.
#[test]
fn passthrough_flag_follows_the_ffmpeg_version() {
    // A static snapshot build's `-version` output: banner and library lines.
    const SNAPSHOT: &str = "ffmpeg version N-128433-gdb8537d8cc-20261105 Copyright (c) 2000-2026 the FFmpeg developers\nbuilt with gcc 16.2.0 (crosstool-NG 1.29.0.7_b1a94f6)\nconfiguration: --prefix=/ffbuild/prefix --enable-gpl\nlibavutil      61. 20.100 / 61. 20.100\nlibavcodec     63. 26.101 / 63. 26.101\nlibavformat    63. 18.100 / 63. 18.100\n";
    // Snapshots on either side of release 5.1's libavcodec 59.37.
    const SNAPSHOT_AT_5_1: &str = "ffmpeg version N-107000-g0123456789-20220722 Copyright (c) 2000-2022 the FFmpeg developers\nlibavutil      57. 28.100 / 57. 28.100\nlibavcodec     59. 37.100 / 59. 37.100\n";
    const SNAPSHOT_BEFORE_5_1: &str = "ffmpeg version N-105000-g0123456789-20220501 Copyright (c) 2000-2022 the FFmpeg developers\nbuilt with gcc 11\nlibavutil      57. 17.100 / 57. 17.100\nlibavcodec     59. 18.100 / 59. 18.100\n";
    for version in [
        SNAPSHOT,
        SNAPSHOT_AT_5_1,
        "ffmpeg version 6.1.1 Copyright (c) 2000-2023 the FFmpeg developers\nbuilt with gcc",
        "ffmpeg version 5.1.4-0+deb12u1 Copyright (c) 2000-2023 the FFmpeg developers",
        "ffmpeg version n7.0.2-6-gabcdef Copyright (c) 2000-2024 the FFmpeg developers",
        "ffmpeg version 7.1-full_build-www.gyan.dev Copyright (c) 2000-2024",
        "ffmpeg version N-128406-g1fe6854fd9-20261104 Copyright (c) 2000-2026 the FFmpeg developers",
        "ffmpeg version N-112345-gabcdef Copyright (c) 2000-2023 the FFmpeg developers",
        "ffmpeg version 2025-10-30-git-abcdef1234-full_build-www.gyan.dev Copyright (c) 2000-2025",
        "",
    ] {
        assert_eq!(
            passthrough_flag_for_version(version),
            FPS_MODE_PASSTHROUGH,
            "{version}"
        );
    }
    for version in [
        "ffmpeg version 5.0.3 Copyright (c) 2000-2022 the FFmpeg developers",
        "ffmpeg version 4.4.2-0ubuntu0.22.04.1 Copyright (c) 2000-2021 the FFmpeg developers",
        SNAPSHOT_BEFORE_5_1,
    ] {
        assert_eq!(
            passthrough_flag_for_version(version),
            VSYNC_PASSTHROUGH,
            "{version}"
        );
    }
    assert_eq!(libavcodec_version(SNAPSHOT), Some((63, 26)));
    assert_eq!(libavcodec_version(SNAPSHOT_BEFORE_5_1), Some((59, 18)));
    assert_eq!(libavcodec_version("ffmpeg version N-1-gabc\n"), None);
}

/// The fallback tells a selection that came back short, a property of the
/// clip, from a run the decoder refused.
#[test]
fn a_short_selection_is_told_from_a_refused_run() {
    assert!(is_short_selection(&short_selection(9, 10)));
    assert_eq!(
        short_selection(9, 10).to_string(),
        "video decode error: ffmpeg produced 9 selected frames, expected 10"
    );
    assert!(!is_short_selection(&MediaConnectorError::VideoDecode(
        external_decode_failed("ffmpeg")
    )));
}

#[test]
fn ffprobe_prefers_avg_frame_rate_and_nb_frames() {
    let output = br#"{
        "streams": [{
            "width": 640,
            "height": 360,
            "duration": "10.010000",
            "r_frame_rate": "30/1",
            "avg_frame_rate": "30000/1001",
            "nb_frames": "300"
        }]
    }"#;
    let info = parse_ffprobe_video_info(output).expect("valid ffprobe output");
    let source_fps = info.source_fps.expect("frame rate");
    assert!((source_fps - 30000.0 / 1001.0).abs() < 1e-9, "{source_fps}");
    assert_eq!(info.total_frames, Some(300));
}

#[test]
fn ffprobe_falls_back_to_r_frame_rate() {
    // An unknown average rate is reported as `0/0`.
    let output = br#"{"streams": [{"width": 640, "height": 360, "r_frame_rate": "25/1", "avg_frame_rate": "0/0"}]}"#;
    let info = parse_ffprobe_video_info(output).expect("valid ffprobe output");
    assert_eq!(info.source_fps, Some(25.0));
    assert_eq!(info.total_frames, None);

    let output = br#"{"streams": [{"width": 640, "height": 360, "r_frame_rate": "25/1"}]}"#;
    let info = parse_ffprobe_video_info(output).expect("valid ffprobe output");
    assert_eq!(info.source_fps, Some(25.0));
}

#[test]
fn ffprobe_derives_the_frame_count_from_the_duration() {
    for nb_frames in [r#""nb_frames": "N/A","#, r#""nb_frames": "0","#, ""] {
        let output = format!(
            r#"{{"streams": [{{"width": 640, "height": 360, "duration": "2.500000", "avg_frame_rate": "24/1", {nb_frames} "time_base": "1/24"}}]}}"#
        );
        let info = parse_ffprobe_video_info(output.as_bytes()).expect("valid ffprobe output");
        assert_eq!(info.total_frames, Some(60), "{nb_frames}");
    }
}

#[test]
fn ffprobe_sizes_the_container_claim_by_the_format_duration_first() {
    // The container outlasts its video stream (an audio tail).
    let output = br#"{"streams": [{"width": 320, "height": 240, "duration": "2.000000", "avg_frame_rate": "30/1"}], "format": {"duration": "2.566667"}}"#;
    let info = parse_ffprobe_video_info(output).expect("valid ffprobe output");
    assert_eq!(info.total_frames, Some(60));
    assert_eq!(info.container_frames, Some(77));
    // nb_frames settles both.
    let output = br#"{"streams": [{"width": 320, "height": 240, "duration": "2.000000", "avg_frame_rate": "30/1", "nb_frames": "40"}], "format": {"duration": "2.566667"}}"#;
    let info = parse_ffprobe_video_info(output).expect("valid ffprobe output");
    assert_eq!(
        (info.total_frames, info.container_frames),
        (Some(40), Some(40))
    );
    // A live-muxed container states no duration at all.
    let output = br#"{"streams": [{"width": 320, "height": 240, "avg_frame_rate": "25/1", "r_frame_rate": "25/1"}], "format": {}}"#;
    let info = parse_ffprobe_video_info(output).expect("valid ffprobe output");
    assert_eq!(info.source_fps, Some(25.0));
    assert_eq!((info.total_frames, info.container_frames), (None, None));
}

#[test]
fn a_timed_out_command_is_told_apart_from_other_decode_failures() {
    assert!(is_video_command_timeout(&MediaConnectorError::VideoDecode(
        "ffmpeg timed out after 30.000 seconds".to_string()
    )));
    assert!(!is_video_command_timeout(
        &MediaConnectorError::VideoDecode("ffmpeg produced 31 frames, expected 32".to_string())
    ));
    assert!(!is_video_command_timeout(&MediaConnectorError::Timeout {
        url: "https://media.example/clip.mp4".to_string(),
        budget: Duration::from_secs(30),
    }));
}

#[test]
fn ffprobe_without_a_frame_rate_reports_nothing() {
    let output = br#"{"streams": [{"width": 640, "height": 360, "duration": "2.0", "avg_frame_rate": "0/0", "r_frame_rate": "0/0", "nb_frames": "N/A"}]}"#;
    let info = parse_ffprobe_video_info(output).expect("valid ffprobe output");
    assert_eq!(info.source_fps, None);
    assert_eq!(info.total_frames, None);
}

/// A probe that states no size keeps the clip's frames and duration, so
/// the clip gets its selection, and goes straight to the headed PNG
/// runner: the selection's frames come back, each at its own size, and
/// the decode ends at the last pick rather than resampling every source
/// frame. Skipped when ffmpeg or ffprobe is not on PATH.
#[tokio::test]
async fn a_probe_that_states_no_size_goes_straight_to_the_png_runner() {
    unsized_clip_decodes(24, 4).await;
}

/// The same clip behind a probe that states no size and twice the frames
/// the stream holds (an estimate, as such probes' durations are): the
/// PNG runner comes back short of the selection, and the recovery a
/// sized clip gets runs for this one too: the decoded count is probed,
/// the selection sized to it, and the frames come back. Skipped when
/// ffmpeg or ffprobe is not on PATH.
#[tokio::test]
async fn a_probe_that_states_no_size_and_too_many_frames_recovers_as_a_sized_clip_does() {
    unsized_clip_decodes(48, 4).await;
}

/// A one-second 24 fps clip (not an MP4, so the probe answers for it)
/// decoded under a stated `0x0` probe with `probed_frames`, four frames
/// asked for: the frames come back from the PNG runner, `expected` of
/// them, at the clip's size.
async fn unsized_clip_decodes(probed_frames: usize, expected: usize) {
    let dir = tempfile::tempdir().expect("temp dir");
    // Not an MP4 whose tables are read: the probe answers for the clip.
    let Some(path) = small_clip(dir.path(), "unsized.avi") else {
        return;
    };
    let input_bytes = std::fs::metadata(&path).expect("clip size").len() as usize;
    probe_switch::ANSWER.with(|answer| {
        answer.set(Some(ProbedVideoInfo {
            width: Some(0),
            height: Some(0),
            duration_seconds: Some(probed_frames as f64 / 24.0),
            source_fps: Some(24.0),
            total_frames: Some(probed_frames),
            container_frames: Some(probed_frames),
        }));
    });
    let decoded = decode_video_with_ffmpeg(&path, input_bytes, up_to_cfg(expected), None).await;
    probe_switch::ANSWER.with(|answer| answer.set(None));
    let DecodedVideoFrames::Images {
        frames, sampling, ..
    } = decoded.expect("the headed PNG runner decodes the clip")
    else {
        panic!("a probe that states no size goes to the headed PNG runner");
    };
    let sampling = sampling.expect("the clip kept its selection");
    assert_eq!(sampling.source_fps, 24.0);
    assert_eq!(sampling.frame_indices.len(), expected);
    assert!(
        sampling.frame_indices.iter().all(|&index| index < 24),
        "every pick is a frame the stream holds: {:?}",
        sampling.frame_indices
    );
    assert_eq!(
        frames.len(),
        expected,
        "the selection's frames, not every source frame"
    );
    assert_eq!((frames[0].width(), frames[0].height()), (64, 48));
}

/// A clip that states a frame count and no rate, under the rounded even
/// spread, whose selection a budget refuses: the probe states the small
/// clip's size and length and `claimed` frames. With a stated rate of 24 the
/// budget `refused` tells ends the decode before a decoder starts, which
/// needs no tools and no clip. With no rate the same picks are an
/// assumption: the driver then decodes the clip without a selection and
/// answers with those frames, four of them at this length. That decode is
/// skipped where the tools are not installed.
async fn a_refused_selection_of_an_assumed_rate_is_decoded_without_one(
    claimed: usize,
    cfg: VideoFetchConfig,
    refused: fn(&MediaConnectorError) -> bool,
) {
    let stated = |source_fps| ProbedVideoInfo {
        width: Some(64),
        height: Some(48),
        duration_seconds: Some(1.0),
        source_fps,
        total_frames: Some(claimed),
        container_frames: Some(claimed),
    };
    let probed = video_metadata_from(stated(None), false).expect("the probe states a size");
    assert!(
        FrameSelection::from_metadata(probed, cfg).is_some(),
        "the rounded spread reads a counted clip of unknown rate"
    );
    let dir = tempfile::tempdir().expect("temp dir");
    probe_switch::ANSWER.with(|answer| answer.set(Some(stated(Some(24.0)))));
    let refusal = decode_video_with_ffmpeg(&dir.path().join("counted.avi"), 0, cfg, None).await;
    probe_switch::ANSWER.with(|answer| answer.set(None));
    let Err(refusal) = refusal else {
        panic!("the budget refuses the selection of a stated rate");
    };
    assert!(refused(&refusal), "{refusal}");

    // Not an MP4 whose tables are read: the probe answers for the clip.
    let Some(path) = small_clip(dir.path(), "counted.avi") else {
        return;
    };
    let input_bytes = std::fs::metadata(&path).expect("clip size").len() as usize;
    probe_switch::ANSWER.with(|answer| answer.set(Some(stated(None))));
    let decoded = decode_video_with_ffmpeg(&path, input_bytes, cfg, None).await;
    probe_switch::ANSWER.with(|answer| answer.set(None));
    let (frames, sampling) =
        frames_and_sampling(decoded.expect("the clip is decoded without a selection"));
    let unselected =
        decode_video_with_ffmpeg_runners(&path, input_bytes, cfg, Some(probed), None, None)
            .await
            .expect("the decode without a selection");
    let (unselected, no_sampling) = frames_and_sampling(unselected);
    assert_eq!(sampling, None);
    assert_eq!(no_sampling, None);
    assert_eq!(frames.len(), 4);
    assert_eq!(frames, unselected);
}

/// The work cap refuses, before a decoder starts, the selection of a clip
/// that states no rate and more frames than the cap lets a decode run
/// through; the clip is then decoded without a selection.
#[tokio::test]
async fn a_counted_clip_of_unknown_rate_over_the_work_cap_is_decoded_without_a_selection() {
    // A quarter more frames of 64x48 than the cap holds (406,901,040 at the
    // default of 10^12 pixels); the last of the eight picks ends the clip.
    let claimed = (video_max_decode_pixels() / (64 * 48)) as usize / 4 * 5;
    a_refused_selection_of_an_assumed_rate_is_decoded_without_one(
        claimed,
        VideoFetchConfig {
            sampling: FrameSampling::EvenRounded,
            ..cfg()
        },
        |refusal| {
            matches!(refusal, MediaConnectorError::VideoDecode(message)
                if message.contains(VIDEO_MAX_DECODE_PIXELS_KNOB))
        },
    )
    .await;
}

/// The decoded bytes refuse the selection of a clip that states no rate and
/// frames for more picks at 24 frames a second than the cap holds; the clip
/// is then decoded without a selection, whose count follows its length.
#[tokio::test]
async fn a_counted_clip_of_unknown_rate_over_the_decoded_bytes_is_decoded_without_a_selection() {
    // One 64x48 frame more than the cap holds (116,509 at the default of
    // 1 GiB), a pick every twelfth frame.
    let picks = video_max_decoded_bytes() / (64 * 48 * 3) + 1;
    a_refused_selection_of_an_assumed_rate_is_decoded_without_one(
        picks * 12,
        VideoFetchConfig {
            max_frames: picks,
            sampling: FrameSampling::EvenRounded,
            ..cfg()
        },
        |refusal| matches!(refusal, MediaConnectorError::DecodedTooLarge { .. }),
    )
    .await;
}

/// The decode of a clip that is not there and states `frames` frames and no
/// rate, under the rounded even spread, where the pass without a selection
/// answers `refusal` by the switch: what the decode answers, and the passes
/// without a selection that ran.
async fn an_absent_clip_decoded_at_an_assumed_rate(
    frames: usize,
    refusal: fn() -> MediaConnectorError,
) -> (Result<DecodedVideoFrames, MediaConnectorError>, usize) {
    an_absent_clip_decoded_within_a_budget(frames, refusal, None).await
}

/// [`an_absent_clip_decoded_at_an_assumed_rate`] with the decode held to
/// `budget`.
async fn an_absent_clip_decoded_within_a_budget(
    frames: usize,
    refusal: fn() -> MediaConnectorError,
    budget: Option<&VideoByteBudget>,
) -> (Result<DecodedVideoFrames, MediaConnectorError>, usize) {
    let stated = ProbedVideoInfo {
        width: Some(64),
        height: Some(48),
        duration_seconds: Some(1.0),
        source_fps: None,
        total_frames: Some(frames),
        container_frames: Some(frames),
    };
    let cfg = VideoFetchConfig {
        sampling: FrameSampling::EvenRounded,
        ..cfg()
    };
    let probed = video_metadata_from(stated, false).expect("the probe states a size");
    assert!(
        FrameSelection::from_metadata(probed, cfg).is_some_and(|selection| selection.rate_assumed),
        "the rounded spread reads the clip at an assumed rate"
    );
    let dir = tempfile::tempdir().expect("temp dir");
    probe_switch::ANSWER.with(|answer| answer.set(Some(stated)));
    unselected_switch::PASSES.with(|passes| passes.set(0));
    unselected_switch::REFUSAL.with(|switch| switch.set(Some(refusal)));
    let decoded = decode_video_with_ffmpeg(&dir.path().join("absent.avi"), 0, cfg, budget).await;
    probe_switch::ANSWER.with(|answer| answer.set(None));
    unselected_switch::REFUSAL.with(|switch| switch.set(None));
    let passes = unselected_switch::PASSES.with(|passes| passes.get());
    (decoded, passes)
}

/// A clip that states a frame count and no rate, whose selection fails for no
/// budget and whose decode without a selection a budget then refuses: that
/// decode ran once, and its refusal ends the clip. The clip is not there, so
/// the selection fails with or without the tools; the pass without a
/// selection answers by the switch.
#[tokio::test]
async fn a_budget_that_refuses_the_decode_without_a_selection_ends_the_clip_after_one_pass() {
    let (decoded, passes) =
        an_absent_clip_decoded_at_an_assumed_rate(24, || MediaConnectorError::DecodedTooLarge {
            media: "video RGB",
            bytes: 2,
            limit: 1,
            knob: VIDEO_DECODED_BYTES_KNOB,
        })
        .await;
    let Err(refusal) = decoded else {
        panic!("the budget refuses the decode without a selection");
    };
    assert!(
        matches!(refusal, MediaConnectorError::DecodedTooLarge { .. }),
        "{refusal}"
    );
    assert_eq!(passes, 1, "the passes without a selection");
}

/// A clip that states a frame count and no rate, whose selection the work cap
/// refuses before a decoder starts: the decode without a selection then runs
/// once, and what it answers ends the clip. The clip is not there, so no tool
/// is needed; the pass without a selection answers by the switch, and the
/// refusal read is that pass's, not the cap's.
#[tokio::test]
async fn a_work_cap_refusal_at_an_assumed_rate_runs_one_pass_without_a_selection() {
    // A quarter more frames of 64x48 than the cap holds, as in the case of
    // the work cap above.
    let claimed = (video_max_decode_pixels() / (64 * 48)) as usize / 4 * 5;
    // The pass behind a refusal of the cap hands back what it answers as it
    // comes; the resampling fallback behind a selection that failed for no
    // budget would wrap a decode error in its own message. So the exact text
    // tells which of the two ran.
    let (decoded, passes) = an_absent_clip_decoded_at_an_assumed_rate(claimed, || {
        MediaConnectorError::VideoDecode("the pass without a selection".to_string())
    })
    .await;
    let Err(refusal) = decoded else {
        panic!("the switch refuses the decode without a selection");
    };
    assert!(
        matches!(&refusal, MediaConnectorError::VideoDecode(message)
            if message == "the pass without a selection"),
        "{refusal}"
    );
    assert_eq!(passes, 1, "the passes without a selection");
}

/// The budget rule reads a clip that states no rate at the rate 0 and
/// assumes none, so a refusal of a budget stands for its selection.
#[test]
fn the_budget_rule_assumes_no_rate_for_a_clip_that_states_none() {
    let stated = ProbedVideoInfo {
        width: Some(64),
        height: Some(48),
        duration_seconds: Some(1.0),
        source_fps: None,
        total_frames: Some(24),
        container_frames: Some(24),
    };
    let probed = video_metadata_from(stated, false).expect("the probe states a size");
    assert!(
        FrameSelection::from_metadata(probed, up_to_cfg(cfg().max_frames))
            .is_some_and(|selection| !selection.rate_assumed)
    );
}

/// A clip that states a frame count and no rate, whose selection a byte
/// budget refuses: a refusal by memory ends the decode by rule, at an assumed
/// rate too, so no pass without a selection runs and the refusal read is the
/// budget's. The clip is not there, so no tool is needed; a pass without a
/// selection would answer by the switch and be counted.
#[tokio::test]
async fn a_memory_refusal_at_an_assumed_rate_runs_no_pass_without_a_selection() {
    // Room for the pick records of the selection and for no frame.
    let budget = limited_video_budget(cfg().max_frames * PICK_RECORD_BYTES);
    let (decoded, passes) = an_absent_clip_decoded_within_a_budget(
        24,
        || MediaConnectorError::VideoDecode("the pass without a selection".to_string()),
        Some(&budget),
    )
    .await;
    assert_eq!(passes, 0, "the passes without a selection");
    let Err(refusal) = decoded else {
        panic!("a budget with no room for a frame refuses the decode");
    };
    assert!(
        matches!(&refusal, MediaConnectorError::InputBudgetExhausted(_)),
        "{refusal}"
    );
}

/// Skipped when ffmpeg or ffprobe is not on PATH.
#[tokio::test]
async fn ffmpeg_path_decodes_exactly_the_sampled_source_frames() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("clip.mp4");
    if !generate_clip(
        &path,
        "testsrc=size=64x48:rate=30:duration=2",
        &["-c:v", "mpeg4", "-pix_fmt", "yuv420p"],
    )
    .await
    {
        return;
    }

    let metadata = probe_video_metadata(&path).await.expect("ffprobe metadata");
    assert_eq!(metadata.total_frames, Some(60));
    assert_eq!(metadata.source_fps, Some(30.0));

    let input_bytes = fs::read(&path).await.expect("generated clip").len();
    let decoded = decode_video_with_ffmpeg(&path, input_bytes, cfg(), None)
        .await
        .expect("ffmpeg decode");
    let (frames, sampling) = frames_and_sampling(decoded);
    let sampling = sampling.expect("ffprobe reports the frame rate and count");
    assert!(
        (sampling.source_fps - 30.0).abs() < 1e-6,
        "{}",
        sampling.source_fps
    );
    assert_eq!(
        sampling.frame_indices,
        sampled_frame_indices(60, 30.0, cfg())
    );
    assert_eq!(sampling.frame_indices, vec![0, 19, 39, 59]);
    assert_eq!(frames.len(), sampling.frame_indices.len());
    // Distinct source frames: padding to a constant rate would repeat frame 0 instead.
    for pair in frames.windows(2) {
        assert_ne!(pair[0], pair[1]);
    }

    // A frame count past the stream's end leaves the selection short and fails the runner.
    let overshoot = VideoMetadata {
        total_frames: Some(61),
        ..metadata
    };
    let selection = FrameSelection::from_metadata(overshoot, cfg()).expect("frame rate and count");
    assert_eq!(selection.frame_indices, vec![0, 20, 40, 60]);
    let error = decode_video_with_ffmpeg_ppm(&path, cfg(), overshoot, Some(&selection), None)
        .await
        .expect_err("frame 60 does not exist");
    assert!(error.to_string().contains("expected 4"), "{error}");
}

/// Every frame of a generated clip as the engine's own loader hands it
/// over: libswscale's 32-bit RGB conversion, padding byte dropped.
async fn engine_loader_frames(path: &Path, width: usize, height: usize) -> Vec<Vec<u8>> {
    let output = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("ffmpeg");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let frame_bytes = width * height * 4;
    assert_eq!(output.stdout.len() % frame_bytes, 0);
    output
        .stdout
        .chunks_exact(frame_bytes)
        .map(|frame| {
            frame
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|pixel| pixel[..3].iter().copied())
                .collect()
        })
        .collect()
}

/// The pipeline's frames are the engine loader's frames, pixel for pixel,
/// on every ffmpeg runner. Skipped when ffmpeg or ffprobe is not on PATH.
#[tokio::test]
async fn ffmpeg_path_converts_frames_like_the_engine_loader() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("clip.mp4");
    // Rows of 16 pixels and an even height: the sizes the SIMD converters take.
    if !generate_clip(
        &path,
        "testsrc=size=64x48:rate=30:duration=1",
        &["-c:v", "mpeg4", "-pix_fmt", "yuv420p"],
    )
    .await
    {
        return;
    }

    let reference = engine_loader_frames(&path, 64, 48).await;
    assert_eq!(reference.len(), 30);
    let metadata = probe_video_metadata(&path).await.expect("ffprobe metadata");
    assert_eq!((metadata.width, metadata.height), (64, 48));
    let selection = FrameSelection::from_metadata(metadata, cfg()).expect("frame rate and count");
    assert_eq!(selection.frame_indices, vec![0, 9, 19, 29]);

    let input_bytes = fs::read(&path).await.expect("generated clip").len();
    let decoded = decode_video_with_ffmpeg(&path, input_bytes, cfg(), None)
        .await
        .expect("ffmpeg decode");
    let (frames, sampling) = frames_and_sampling(decoded);
    let sampling = sampling.expect("ffprobe reports the frame rate and count");
    assert_eq!(sampling.frame_indices, selection.frame_indices);
    let raw = decode_video_with_ffmpeg_raw(&path, cfg(), metadata, Some(&selection), None)
        .await
        .expect("rawvideo decode");
    let raw: Vec<Vec<u8>> = raw
        .frame_refs()
        .expect("frame refs")
        .iter()
        .map(|frame| frame.data.to_vec())
        .collect();
    let (png, _) =
        decode_video_with_ffmpeg_png(&path, cfg(), Some(metadata), Some(&selection), None)
            .await
            .expect("png decode");
    let png: Vec<Vec<u8>> = png.iter().map(|frame| frame.to_rgb8().into_raw()).collect();

    for (runner, frames) in [("ppm", &frames), ("rawvideo", &raw), ("png", &png)] {
        assert_eq!(frames.len(), selection.frame_indices.len(), "{runner}");
        for (frame, &index) in frames.iter().zip(&selection.frame_indices) {
            let expected = &reference[index];
            assert_eq!(frame.len(), expected.len(), "{runner} frame {index}");
            let differing = frame.iter().zip(expected).filter(|(a, b)| a != b).count();
            assert_eq!(
                differing, 0,
                "{runner} frame {index}: {differing} of {} bytes differ from the engine loader's conversion",
                frame.len()
            );
        }
    }
}

/// Skipped when ffmpeg or ffprobe is not on PATH. A container that states
/// no frame count makes the engine's loader read one frame; one that claims
/// more frames than its stream holds makes it sample over what it can see.
#[tokio::test]
async fn up_to_sampling_without_frame_metadata_follows_the_engine_loader() {
    let dir = tempfile::tempdir().expect("temp dir");
    let cfg = up_to_cfg(32);

    // A live-muxed Matroska stream: a frame rate (the track's default
    // duration), no duration, no frame count.
    let live = dir.path().join("live.mkv");
    if !generate_clip(
        &live,
        "testsrc=size=64x48:rate=25:duration=2",
        &[
            "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-f", "matroska", "-live", "1",
        ],
    )
    .await
    {
        return;
    }
    let metadata = probe_video_metadata(&live).await.expect("ffprobe metadata");
    assert_eq!(metadata.source_fps, Some(25.0));
    assert_eq!(
        (metadata.total_frames, metadata.container_frames),
        (None, None)
    );
    let input_bytes = fs::read(&live).await.expect("generated clip").len();
    let decoded = decode_video_with_ffmpeg(&live, input_bytes, cfg, None)
        .await
        .expect("ffmpeg decode");
    let (frames, sampling) = frames_and_sampling(decoded);
    assert_eq!(
        sampling,
        Some(VideoSamplingInfo {
            source_fps: 25.0,
            frame_indices: vec![0],
        })
    );
    assert_eq!(frames.len(), 1);

    // A fragmented MP4 (empty moov): no nb_frames, the duration at the
    // frame rate claims the 60 frames the stream holds.
    let fragmented = dir.path().join("fragmented.mp4");
    if !generate_clip(
        &fragmented,
        "testsrc=size=64x48:rate=30:duration=2",
        &[
            "-c:v",
            "mpeg4",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "frag_keyframe+empty_moov",
        ],
    )
    .await
    {
        return;
    }
    let metadata = probe_video_metadata(&fragmented)
        .await
        .expect("ffprobe metadata");
    assert_eq!(metadata.source_fps, Some(30.0));
    assert_eq!(metadata.container_frames, Some(60));
    let input_bytes = fs::read(&fragmented).await.expect("generated clip").len();
    let decoded = decode_video_with_ffmpeg(&fragmented, input_bytes, cfg, None)
        .await
        .expect("ffmpeg decode");
    let (frames, sampling) = frames_and_sampling(decoded);
    let sampling = sampling.expect("frame rate and claim");
    assert_eq!(sampling.frame_indices, spread_evenly(60, 32));
    assert_eq!(frames.len(), 32);

    // A variable-rate Matroska stream: 30 frames in the first second, 10
    // in the next; the segment's duration at the track's nominal rate
    // claims more frames than the 40 it holds.
    let passthrough = ffmpeg_passthrough_flag().await;
    let variable = dir.path().join("variable.mkv");
    if !generate_clip(
        &variable,
        "testsrc=size=64x48:rate=30:duration=1[a];testsrc=size=64x48:rate=10:duration=1[b];[a][b]concat=n=2:v=1:a=0",
        &[passthrough[0], passthrough[1], "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-f", "matroska"],
    )
    .await
    {
        return;
    }
    let metadata = probe_video_metadata(&variable)
        .await
        .expect("ffprobe metadata");
    assert_eq!(metadata.source_fps, Some(30.0));
    let claimed = metadata
        .container_frames
        .expect("duration at the nominal rate");
    assert!(claimed > 41, "{claimed}");
    let input_bytes = fs::read(&variable).await.expect("generated clip").len();
    let decoded = decode_video_with_ffmpeg(&variable, input_bytes, cfg, None)
        .await
        .expect("ffmpeg decode");
    let (frames, sampling) = frames_and_sampling(decoded);
    let sampling = sampling.expect("frame rate and claim");
    assert_eq!(sampling.frame_indices, spread_evenly(40, 32));
    assert_eq!(frames.len(), 32);
    for pair in frames.windows(2) {
        assert_ne!(pair[0], pair[1]);
    }
}

#[cfg(feature = "opencv-video")]
#[test]
fn opencv_path_reports_the_source_fps_and_one_index_per_frame() {
    use opencv::core::{Scalar, Size, CV_8UC3};

    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("clip.avi");
    let fourcc = videoio::VideoWriter::fourcc('M', 'J', 'P', 'G').expect("fourcc");
    let mut writer = videoio::VideoWriter::new(
        path.to_str().expect("utf-8 path"),
        fourcc,
        30.0,
        Size::new(64, 48),
        true,
    )
    .expect("video writer");
    for shade in 0..60 {
        let frame =
            Mat::new_rows_cols_with_default(48, 64, CV_8UC3, Scalar::all(f64::from(shade) * 4.0))
                .expect("frame");
        writer.write(&frame).expect("write frame");
    }
    writer.release().expect("release writer");

    let planned = 5 * 64 * 48 * 3;
    let budget = VideoByteBudget {
        reserve: Arc::new(move |bytes| {
            (bytes <= planned)
                .then_some(())
                .ok_or_else(|| "OpenCV plan exceeds the request budget".to_string())
        }),
        usage: Mutex::default(),
    };
    let decoded =
        decode_video_with_opencv_file(&path, cfg(), Some(&budget)).expect("opencv decode");
    assert_eq!(budget.usage.lock().unwrap().peak, planned);
    let DecodedVideoFrames::Rgb {
        video, sampling, ..
    } = decoded
    else {
        panic!("expected RGB");
    };
    let sampling = sampling.expect("CAP_PROP_FPS is known");
    assert!(
        (sampling.source_fps - 30.0).abs() < 1e-6,
        "{}",
        sampling.source_fps
    );
    assert_eq!(sampling.frame_indices.len(), video.frames.len());
    assert_eq!(sampling.frame_indices, vec![0, 19, 39, 59]);
}

#[cfg(feature = "opencv-video")]
#[test]
fn opencv_admits_a_larger_bgr_frame_even_when_the_rgb_output_fits() {
    let dir = tempfile::tempdir().expect("temp dir");
    for (index, width) in [100, 140, 60, 60].into_iter().enumerate() {
        image::RgbImage::new(width, 100)
            .save(dir.path().join(format!("frame-{index}.png")))
            .expect("write frame");
    }
    let pattern = dir.path().join("frame-%d.png");
    let open = || {
        videoio::VideoCapture::from_file(pattern.to_str().unwrap(), videoio::CAP_IMAGES)
            .expect("read images at their own dimensions")
    };
    let config = VideoFetchConfig {
        min_frames: 4,
        max_frames: 4,
        ..cfg()
    };
    let initial = 5 * 100 * 100 * 3;
    let pick_bytes = config.max_frames * PICK_RECORD_BYTES;
    let budget = limited_video_budget(initial + pick_bytes);
    assert!(matches!(
        decode_video_from_opencv_capture(open(), config, Some(&budget)),
        Err(MediaConnectorError::InputBudgetExhausted(_))
    ));
    assert_eq!(budget.usage.lock().unwrap().peak, initial);

    let peak = initial + 40 * 100 * 3;
    let budget = limited_video_budget(peak + pick_bytes);
    let decoded = decode_video_from_opencv_capture(open(), config, Some(&budget))
        .expect("the wider BGR frame fits");
    let DecodedVideoFrames::Rgb { video, .. } = decoded else {
        panic!("expected RGB");
    };
    assert_eq!(video.frames[1].width, 140);
    assert!(video.data.len() < 4 * 100 * 100 * 3);
    let usage = budget.usage.lock().unwrap();
    assert_eq!(usage.peak, peak);
    assert_eq!(usage.pick_records, pick_bytes);
}

fn up_to_then_segments_cfg(sample_fps: f64) -> VideoFetchConfig {
    VideoFetchConfig {
        sample_fps,
        sampling: FrameSampling::UpToThenSegments {
            max_frames: 32,
            segment_min_frames: 4,
            segment_max_frames: 100,
        },
        ..VideoFetchConfig::default()
    }
}

/// vLLM's default loader keeps 32 evenly spread frames of a clip longer than
/// that and hands them to the HY4-VL processor with `do_sample_frames`
/// false, so a 60 s clip at 8 fps gives the loader's 32 frames, not the
/// processor's 2 fps rule over the whole clip (120 frames, over its 100).
#[test]
fn up_to_then_segments_keeps_the_loader_picks_of_a_long_clip() {
    let cfg = up_to_then_segments_cfg(2.0);
    // numpy's `linspace(0, 479, 32, dtype=int)`.
    let loader = vec![
        0, 15, 30, 46, 61, 77, 92, 108, 123, 139, 154, 169, 185, 200, 216, 231, 247, 262, 278, 293,
        309, 324, 339, 355, 370, 386, 401, 417, 432, 448, 463, 479,
    ];
    assert_eq!(sampled_frame_indices(480, 8.0, cfg), loader);
    assert_eq!(loader_frames(480, 480, 8.0, cfg), (480, loader.clone()));
    let selection =
        FrameSelection::from_metadata(metadata(Some(8.0), Some(480)), cfg).expect("selection");
    assert_eq!(selection.frame_indices, loader);
}

/// A clip the loader keeps whole is resampled by the processor's own rule:
/// segment midpoints at the processor's rate, at least four frames.
#[test]
fn up_to_then_segments_resamples_a_clip_the_loader_kept_whole() {
    let cfg = up_to_then_segments_cfg(2.0);
    assert_eq!(sampled_frame_indices(20, 10.0, cfg), vec![2, 7, 12, 16]);
    assert_eq!(
        sampled_frame_indices(32, 8.0, cfg),
        vec![2, 6, 10, 14, 17, 21, 25, 29]
    );
    // Thirty seconds at 1 fps ask for 60 frames, capped at the clip's 30;
    // the midpoints repeat a frame where segments are shorter than one.
    let mut every_frame: Vec<usize> = (0..29).collect();
    every_frame.insert(15, 14);
    assert_eq!(sampled_frame_indices(30, 1.0, cfg), every_frame);
    assert_eq!(
        FrameSelection::from_metadata(metadata(Some(10.0), Some(20)), cfg)
            .expect("selection")
            .frame_indices,
        vec![2, 7, 12, 16]
    );
}

/// A container claiming one frame more than it can decode keeps its claim, so
/// the loader reads one frame fewer than the clip's length and the processor
/// does not resample; a claim two frames too long gives way to the visible
/// count, which the loader then reads whole.
#[test]
fn up_to_then_segments_leaves_a_clip_one_frame_short_alone() {
    let cfg = up_to_then_segments_cfg(2.0);
    assert_eq!(
        loader_frames(21, 20, 10.0, cfg),
        (21, (0..20).collect::<Vec<_>>())
    );
    let one_short = VideoMetadata {
        container_frames: Some(21),
        ..metadata(Some(10.0), Some(20))
    };
    assert_eq!(
        FrameSelection::from_metadata(one_short, cfg)
            .expect("selection")
            .frame_indices,
        (0..20).collect::<Vec<_>>()
    );
    assert_eq!(loader_frames(22, 20, 10.0, cfg), (20, vec![2, 7, 12, 16]));
}

/// A request's rate is the loader's: it lowers the loader's budget, and a
/// clip it leaves whole is still resampled at the processor's own rate.
#[test]
fn up_to_then_segments_reads_a_request_rate_as_the_loaders() {
    let cfg = |loader_fps| VideoFetchConfig {
        loader_fps,
        ..up_to_then_segments_cfg(2.0)
    };
    assert_eq!(sampled_frame_indices(20, 10.0, cfg(Some(1.0))), vec![0, 19]);
    assert_eq!(loader_frames(20, 20, 10.0, cfg(Some(1.0))).1, vec![0, 19]);
    assert_eq!(
        sampled_frame_indices(10, 5.0, cfg(Some(5.0))),
        vec![1, 3, 5, 8]
    );
}

#[test]
fn up_to_then_segments_takes_the_engine_budget_and_admits_both_lists() {
    let segments = |max_frames| FrameSampling::UpToThenSegments {
        max_frames,
        segment_min_frames: 4,
        segment_max_frames: 100,
    };
    assert_eq!(segments(32).with_frame_budget(Some(16)), segments(16));
    assert_eq!(
        segments(32).with_frame_budget(Some(0)),
        segments(usize::MAX)
    );
    assert_eq!(segments(32).with_frame_budget(None), segments(32));
    assert!(segments(32).follows_the_loader());

    // Twenty loader picks and the four midpoints share the budget.
    let cfg = up_to_then_segments_cfg(2.0);
    let probed = metadata(Some(10.0), Some(20));
    let bytes = (20 + 4) * PICK_RECORD_BYTES;
    let limited = limited_video_budget(bytes - 1);
    assert!(matches!(
        ensure_probed_video_picks_fit(probed, cfg, Some(&limited)),
        Err(MediaConnectorError::InputBudgetExhausted(_))
    ));
    let budget = limited_video_budget(bytes);
    ensure_probed_video_picks_fit(probed, cfg, Some(&budget)).unwrap();
    assert_eq!(budget.usage.lock().unwrap().pick_records, bytes);
}

/// Every expected list below is the reference `sample_frames` formula
/// (`np.round` included) evaluated in Python.
#[test]
fn hy_v4_frame_indices_picks_segment_midpoints_at_the_reference_rate() {
    // 240 frames at 24 fps sampled at 2 fps: floor(240 / 24 x 2) = 20 picks,
    // segment 239 / 20 = 11.95.
    assert_eq!(
        hy_v4_frame_indices(240, 24.0, 2.0, 4, 100).unwrap(),
        vec![
            6, 18, 30, 42, 54, 66, 78, 90, 102, 114, 125, 137, 149, 161, 173, 185, 197, 209, 221,
            233
        ]
    );
    // A fractional count floors: floor(29 / 10 x 2) = floor(5.8) = 5.
    assert_eq!(
        hy_v4_frame_indices(29, 10.0, 2.0, 4, 100).unwrap(),
        vec![3, 8, 14, 19, 25]
    );
    // A fractional container rate: floor(7 / 29.97 x 2) = 0, raised to 4.
    assert_eq!(
        hy_v4_frame_indices(7, 29.97, 2.0, 4, 100).unwrap(),
        vec![1, 2, 3, 5]
    );
}

#[test]
fn hy_v4_frame_indices_round_half_to_even() {
    // Segment 5 / 2 = 2.5 rounds to 2, so the picks are 1 and 3, not 1 and 4.
    assert_eq!(
        hy_v4_frame_indices(6, 24.0, 2.0, 2, 100).unwrap(),
        vec![1, 3]
    );
    // Segment 0.5 rounds to 0: both picks are frame 0.
    assert_eq!(
        hy_v4_frame_indices(2, 2.0, 2.0, 1, 100).unwrap(),
        vec![0, 0]
    );
    // Segment 1.5 rounds to 2.
    assert_eq!(
        hy_v4_frame_indices(4, 24.0, 2.0, 2, 100).unwrap(),
        vec![1, 2]
    );
    // Segment 10 / 4 = 2.5 again, reached through the frame floor.
    assert_eq!(
        hy_v4_frame_indices(11, 24.0, 2.0, 4, 100).unwrap(),
        vec![1, 3, 6, 9]
    );
}

#[test]
fn hy_v4_frame_indices_clamp_the_count() {
    // floor(10000 / 24 x 2) = 833 is capped at 100.
    let capped = hy_v4_frame_indices(10_000, 24.0, 2.0, 4, 100).unwrap();
    assert_eq!(capped.len(), 100);
    assert_eq!((capped[0], capped[49], capped[99]), (50, 4950, 9949));
    // floor(8 / 24 x 2) = 0 is raised to 4.
    assert_eq!(
        hy_v4_frame_indices(8, 24.0, 2.0, 4, 100).unwrap(),
        vec![1, 3, 4, 6]
    );
    // A clip shorter than the floor gives its own length, the last frame
    // repeated.
    assert_eq!(
        hy_v4_frame_indices(3, 24.0, 2.0, 4, 100).unwrap(),
        vec![0, 1, 1]
    );
    // No frames or an unusable rate: the reference refuses.
    assert_eq!(hy_v4_frame_indices(0, 24.0, 2.0, 4, 100), None);
    assert_eq!(hy_v4_frame_indices(240, 0.0, 2.0, 4, 100), None);
    assert_eq!(hy_v4_frame_indices(240, -1.0, 2.0, 4, 100), None);
    assert_eq!(hy_v4_frame_indices(240, f64::NAN, 2.0, 4, 100), None);
}
