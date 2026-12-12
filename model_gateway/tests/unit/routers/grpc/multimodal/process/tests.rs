use bytes::Bytes;
use llm_multimodal::{
    audio::DecodedAudio, vision::processors::Qwen2VLProcessor, AudioSource, ImageDetail,
    ImageSource, ModelRegistry, Tokenizer, VideoSamplingInfo, VideoSource,
};

use super::*;
use crate::observability::metrics::test_support::global_recorder;

/// A tokenizer with no vocabulary, for a spec lookup that reads the model's
/// config alone.
struct NoTokenizer;
impl Tokenizer for NoTokenizer {
    fn token_to_id(&self, _token: &str) -> Option<u32> {
        None
    }
    fn id_to_token(&self, _id: u32) -> Option<String> {
        None
    }
    fn encode_text(&self, _text: &str) -> Option<Vec<u32>> {
        None
    }
}

/// The queue wait is measured on the pool thread before the work and
/// recorded there: a task behind the one held thread records at least
/// the time from its queueing to the hold's release and at most the time
/// from just before its queueing to the drain's end, once every record is
/// in (the test's own instants bracket each wait from both sides, so a
/// wait measured from an instant taken too early fails too), a task whose
/// awaiting future was dropped while it queued records its wait all the
/// same, and the record is taken before the work runs.
#[test]
fn the_pool_queue_wait_is_recorded_on_the_pool_thread() {
    use std::{
        collections::BTreeMap,
        future::Future,
        sync::{
            atomic::{AtomicBool, Ordering},
            mpsc as std_mpsc,
        },
        task::Poll,
    };

    use tokio::sync::{mpsc, oneshot};

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .expect("a runtime");
    runtime.block_on(async {
        // Each record: who, the wait, and whether the work had run.
        let (tx, mut rx) = mpsc::unbounded_channel::<(&'static str, f64, bool)>();
        // The hold takes the pool's one thread, says so, and keeps it
        // until the test releases it once both tasks are queued behind.
        let (taken_tx, taken_rx) = oneshot::channel();
        let (release_tx, release_rx) = std_mpsc::channel::<()>();
        let hold = tokio::task::spawn_blocking(move || {
            let _ = taken_tx.send(());
            let _ = release_rx.recv();
        });
        taken_rx.await.expect("the hold took the thread");

        // Polled once, so its task is queued behind the hold, then dropped.
        let dropped_tx = tx.clone();
        let mut dropped = Box::pin(on_pool_recording(
            || (),
            move |waited| {
                let _ = dropped_tx.send(("dropped", waited, false));
            },
        ));
        // Stamped before the poll, so the task's own clock starts after it.
        let dropped_before = Instant::now();
        std::future::poll_fn(|cx| {
            let _ = dropped.as_mut().poll(cx);
            Poll::Ready(())
        })
        .await;
        // Stamped after the poll, so the task's own clock started first.
        let dropped_queued = Instant::now();
        drop(dropped);

        // Queued behind both, then awaited; its work sets a flag the
        // record closure reads, so the order of the two is recorded.
        let worked = Arc::new(AtomicBool::new(false));
        let worked_by_work = Arc::clone(&worked);
        let worked_by_record = Arc::clone(&worked);
        let awaited_tx = tx.clone();
        let mut awaited = Box::pin(on_pool_recording(
            move || {
                worked_by_work.store(true, Ordering::SeqCst);
                7
            },
            move |waited| {
                let _ = awaited_tx.send((
                    "awaited",
                    waited,
                    worked_by_record.load(Ordering::SeqCst),
                ));
            },
        ));
        let awaited_before = Instant::now();
        std::future::poll_fn(|cx| {
            let _ = awaited.as_mut().poll(cx);
            Poll::Ready(())
        })
        .await;
        let awaited_queued = Instant::now();

        // Stamped before the release, so no record can precede it.
        let released = Instant::now();
        release_tx.send(()).expect("the hold is waiting");
        let value = awaited.await.expect("the work ran");
        assert_eq!(value, 7);
        hold.await.expect("the hold ran");
        drop(tx);

        let mut seen = BTreeMap::new();
        while let Some((who, waited, worked_first)) = rx.recv().await {
            seen.insert(who, (waited, worked_first));
        }
        // Stamped once every sender is gone: each record was sent before
        // its sender dropped, whatever order the pool ran the tasks in.
        let done = Instant::now();
        for (who, before, queued) in [
            ("dropped", dropped_before, dropped_queued),
            ("awaited", awaited_before, awaited_queued),
        ] {
            let (waited, _) = seen
                .get(who)
                .unwrap_or_else(|| panic!("{who}: no wait recorded"));
            let held = released.duration_since(queued).as_secs_f64();
            assert!(
                *waited >= held,
                "{who}: waited {waited} s, queued {held} s before the release"
            );
            let bracket = done.duration_since(before).as_secs_f64();
            assert!(
                *waited <= bracket,
                "{who}: waited {waited} s, but {bracket} s passed from before its queueing to the drain's end"
            );
        }
        let (_, worked_first) = seen["awaited"];
        assert!(!worked_first, "the wait was recorded after the work ran");
    });
}

/// A request dropped while its task queues behind a busy pool withdraws its
/// work: at the drop the closure and what it owns are freed, and once the
/// pool has drained every task has recorded its wait and none ran its work.
#[test]
fn a_dropped_request_withdraws_its_queued_pool_work() {
    use std::{
        future::Future,
        sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc as std_mpsc,
        },
        task::Poll,
    };

    use tokio::sync::oneshot;

    const PAYLOAD: usize = 65_536;
    /// Bytes a queued closure owns, taken off the count when they are freed.
    struct Held(Vec<u8>, Arc<AtomicUsize>);
    impl Drop for Held {
        fn drop(&mut self) {
            self.1.fetch_sub(self.0.len(), Ordering::SeqCst);
        }
    }

    for requests in [8_usize, 64, 512] {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .expect("a runtime");
        let ran = Arc::new(AtomicUsize::new(0));
        let recorded = Arc::new(AtomicUsize::new(0));
        let held = Arc::new(AtomicUsize::new(0));
        runtime.block_on(async {
            // The pool's one thread is held, so every task below queues.
            let (taken_tx, taken_rx) = oneshot::channel();
            let (release_tx, release_rx) = std_mpsc::channel::<()>();
            let hold = tokio::task::spawn_blocking(move || {
                let _ = taken_tx.send(());
                let _ = release_rx.recv();
            });
            taken_rx.await.expect("the hold took the thread");

            for _ in 0..requests {
                held.fetch_add(PAYLOAD, Ordering::SeqCst);
                let payload = Held(vec![7_u8; PAYLOAD], Arc::clone(&held));
                let ran = Arc::clone(&ran);
                let recorded = Arc::clone(&recorded);
                let mut request = Box::pin(on_pool_recording(
                    move || {
                        ran.fetch_add(1, Ordering::SeqCst);
                        payload.0.len()
                    },
                    move |_waited| {
                        recorded.fetch_add(1, Ordering::SeqCst);
                    },
                ));
                // Polled once, so its task is queued behind the hold, then dropped.
                std::future::poll_fn(|cx| {
                    let _ = request.as_mut().poll(cx);
                    Poll::Ready(())
                })
                .await;
                drop(request);
            }
            assert_eq!(
                held.load(Ordering::SeqCst),
                0,
                "{requests} dropped requests still hold their work"
            );

            release_tx.send(()).expect("the hold is waiting");
            hold.await.expect("the hold ran");
            // One thread and a queue in order: this task runs behind every one above.
            tokio::task::spawn_blocking(|| ())
                .await
                .expect("the marker ran");
        });
        assert_eq!(ran.load(Ordering::SeqCst), 0, "withdrawn work ran");
        assert_eq!(
            recorded.load(Ordering::SeqCst),
            requests,
            "a withdrawn task records its wait all the same"
        );
    }
}

/// The production wiring: `on_pool` records the wait as the `pool_queue`
/// stage of the model's histogram. The record happens on the pool thread,
/// so the test reads the binary's one process-wide recorder
/// (`test_support::global_recorder`), which the local recorders of the
/// other tests take precedence over on their threads.
#[test]
fn the_pool_queue_stage_is_recorded_under_the_models_label() {
    let handle = global_recorder();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let value = runtime
        .block_on(on_pool("the-pool-queue-model", || 11))
        .expect("the work ran");
    assert_eq!(value, 11);
    let rendered = handle.render();
    let counted = rendered.lines().any(|line| {
        line.starts_with("smg_mm_processing_seconds_count{")
            && line.contains("model=\"the-pool-queue-model\"")
            && line.contains("stage=\"pool_queue\"")
            && line.rsplit(' ').next().and_then(|n| n.parse::<u64>().ok()) >= Some(1)
    });
    assert!(
        counted,
        "no pool_queue count under the model in:\n{rendered}"
    );
}

/// A processor whose RGB path refuses the clip with the error it holds; its
/// frame path must not run.
struct RefusedRgb(fn() -> TransformError);

impl VisionPreProcessor for RefusedRgb {
    fn default_mean(&self) -> [f64; 3] {
        [0.0; 3]
    }
    fn default_std(&self) -> [f64; 3] {
        [1.0; 3]
    }
    fn calculate_num_tokens(&self, _: u32, _: u32) -> Result<usize, TransformError> {
        Ok(1)
    }
    fn model_name(&self) -> &'static str {
        "refused"
    }
    fn preprocess(
        &self,
        _: &[&image::DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        Err(TransformError::ShapeError("images".to_string()))
    }
    fn preprocess_video(
        &self,
        _: &[image::DynamicImage],
        _: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        panic!("the frame path ran")
    }
    fn preprocess_video_rgb(
        &self,
        _: &[llm_multimodal::RgbFrameRef<'_>],
        _: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        Err((self.0)())
    }
}

/// What the Qwen frame plan answers for a one-pixel frame under a pixel floor
/// (2^28) that sizes it past the allocation limit of the image decoder.
fn qwen_frame_plan_refusal() -> TransformError {
    let config =
        PreProcessorConfig::from_json(r#"{"min_pixels":268435456,"max_pixels":268435456}"#)
            .unwrap();
    let frame = llm_multimodal::types::DecodedRgbFrame {
        width: 1,
        height: 1,
        offset: 0,
        len: 3,
    };
    let video =
        llm_multimodal::types::DecodedRgbVideo::new(Bytes::from_static(&[0; 3]), vec![frame]);
    let clip = VideoClip::new_rgb(video, Bytes::new(), VideoSource::InlineBytes, String::new());
    let frames = clip.rgb_video().unwrap().frame_refs().unwrap();
    Qwen2VLProcessor::from_preprocessor_config(&config)
        .preprocess_video_rgb(&frames, &video_clip_options(&clip))
        .expect_err("the plan refuses the frame")
}

#[test]
fn a_refused_rgb_clip_is_answered_without_the_frame_path() {
    let frame = llm_multimodal::types::DecodedRgbFrame {
        width: 1,
        height: 1,
        offset: 0,
        len: 3,
    };
    let video = VideoClip::new_rgb(
        llm_multimodal::types::DecodedRgbVideo::new(Bytes::from_static(&[0; 3]), vec![frame]),
        Bytes::new(),
        VideoSource::InlineBytes,
        "video-hash".to_string(),
    );

    // Its output refused, a shape its plan refuses, and the refusal of the
    // Qwen frame plan: each is answered from the RGB path, with no copy of
    // the frames and no second pass.
    for (processor, text) in [
        (
            RefusedRgb(|| TransformError::ReserveRefused("no room".to_string())),
            "no room",
        ),
        (
            RefusedRgb(|| TransformError::ShapeError("no plan".to_string())),
            "no plan",
        ),
        (
            RefusedRgb(qwen_frame_plan_refusal),
            "a 1x1 frame resizes to 16408x16408 with a float tensor of 3230669568 bytes, above the 536870912 bytes the image decoder admits for one decoded image",
        ),
    ] {
        let error = preprocess_clip(&processor, &video).expect_err("refused");

        assert_eq!(
            error.to_string(),
            format!("Video preprocessing failed: Shape error: {text}")
        );
    }
}

/// A processor with neither video path of its own: both trait defaults.
struct NoVideoPath;

impl VisionPreProcessor for NoVideoPath {
    fn default_mean(&self) -> [f64; 3] {
        [0.0; 3]
    }
    fn default_std(&self) -> [f64; 3] {
        [1.0; 3]
    }
    fn calculate_num_tokens(&self, _: u32, _: u32) -> Result<usize, TransformError> {
        Ok(1)
    }
    fn model_name(&self) -> &'static str {
        "no-video"
    }
    fn preprocess(
        &self,
        _: &[&image::DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        Err(TransformError::ShapeError("images".to_string()))
    }
}

#[test]
fn a_clip_for_a_processor_with_no_video_path_reads_the_frame_path_refusal() {
    let frame = llm_multimodal::types::DecodedRgbFrame {
        width: 1,
        height: 1,
        offset: 0,
        len: 3,
    };
    let video = VideoClip::new_rgb(
        llm_multimodal::types::DecodedRgbVideo::new(Bytes::from_static(&[0; 3]), vec![frame]),
        Bytes::new(),
        VideoSource::InlineBytes,
        "video-hash".to_string(),
    );

    let error = preprocess_clip(&NoVideoPath, &video).expect_err("refused");

    assert_eq!(
        error.to_string(),
        "Video preprocessing failed: Shape error: no-video does not support video preprocessing"
    );
}

/// A processor whose outputs carry the source index of each frame: it refuses
/// a clip handed no sampling and keeps the indices it was handed.
struct NeedsSampling(std::sync::Mutex<Vec<usize>>);

impl VisionPreProcessor for NeedsSampling {
    fn default_mean(&self) -> [f64; 3] {
        [0.0; 3]
    }
    fn default_std(&self) -> [f64; 3] {
        [1.0; 3]
    }
    fn calculate_num_tokens(&self, _: u32, _: u32) -> Result<usize, TransformError> {
        Ok(1)
    }
    fn model_name(&self) -> &'static str {
        "needs-sampling"
    }
    fn preprocess(
        &self,
        _: &[&image::DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        Err(TransformError::ShapeError("images".to_string()))
    }
    fn preprocess_video_rgb_sampled(
        &self,
        frames: &[llm_multimodal::RgbFrameRef<'_>],
        _: &VideoClipOptions,
        sampling: Option<&VideoSamplingInfo>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let sampling =
            sampling.ok_or_else(|| TransformError::ShapeError("no sampling".to_string()))?;
        self.0
            .lock()
            .expect("indices")
            .clone_from(&sampling.frame_indices);
        Ok(PreprocessedEncoderInputs::new(
            ndarray::Array2::<f32>::zeros((frames.len(), 1)),
            vec![1; frames.len()],
            vec![(1, 1); frames.len()],
        ))
    }
}

#[test]
fn a_clip_hands_the_sampling_its_decoder_reported_to_the_processor() {
    let frame = |offset| llm_multimodal::types::DecodedRgbFrame {
        width: 1,
        height: 1,
        offset,
        len: 3,
    };
    let video = VideoClip::new_rgb(
        llm_multimodal::types::DecodedRgbVideo::new(
            Bytes::from_static(&[0; 6]),
            vec![frame(0), frame(3)],
        ),
        Bytes::new(),
        VideoSource::InlineBytes,
        "video-hash".to_string(),
    )
    .with_sampling(Some(VideoSamplingInfo {
        source_fps: 30.0,
        frame_indices: vec![0, 15],
    }));

    let processor = NeedsSampling(std::sync::Mutex::new(Vec::new()));

    preprocess_clip(&processor, &video).expect("answered");

    assert_eq!(*processor.0.lock().expect("indices"), vec![0, 15]);
}

#[test]
fn decoded_video_sample_fps_overrides_processor_default() {
    let video = VideoClip::new_with_sample_fps(
        Vec::new(),
        Bytes::new(),
        VideoSource::InlineBytes,
        "video-hash".to_string(),
        0.8,
    );

    let clip = video_clip_options(&video);

    assert_eq!(clip.sample_fps, 0.8);
    assert!(clip.max_long_side_pixel.is_none());
}

#[test]
fn decoded_video_tier_reaches_the_processor() {
    let video = VideoClip::new_with_sample_fps(
        Vec::new(),
        Bytes::new(),
        VideoSource::InlineBytes,
        "video-hash".to_string(),
        2.0,
    )
    .with_max_long_side_pixel(Some(1008));

    let clip = video_clip_options(&video);

    assert_eq!(clip.max_long_side_pixel, Some(1008));
}

#[test]
fn media_item_infos_carry_video_sampling_per_clip() {
    let sampling = VideoSamplingInfo {
        source_fps: 30.0,
        frame_indices: vec![0, 15, 30],
    };
    let sampled = VideoClip::new(
        Vec::new(),
        Bytes::new(),
        VideoSource::InlineBytes,
        "sampled".to_string(),
    )
    .with_sampling(Some(sampling.clone()));
    let unsampled = VideoClip::new(
        Vec::new(),
        Bytes::new(),
        VideoSource::InlineBytes,
        "unsampled".to_string(),
    );

    let infos = media_item_infos(&MediaBatch::Videos(vec![
        Arc::new(sampled),
        Arc::new(unsampled),
    ]));

    assert_eq!(
        infos,
        vec![
            MediaItemInfo {
                video_sampling: Some(sampling)
            },
            MediaItemInfo::default()
        ]
    );
}

#[test]
fn media_item_infos_default_for_every_image() {
    let image = || {
        Arc::new(ImageFrame::new(
            image::DynamicImage::new_rgb8(1, 1),
            Bytes::new(),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            "hash".to_string(),
        ))
    };

    let infos = media_item_infos(&MediaBatch::Images(vec![image(), image(), image()]));

    assert_eq!(infos, vec![MediaItemInfo::default(); 3]);
}

#[test]
fn preprocessor_config_for_video_is_the_video_config_when_shipped() {
    let image_config = PreProcessorConfig {
        temporal_patch_size: Some(2),
        ..Default::default()
    };
    let video_config = PreProcessorConfig {
        temporal_patch_size: Some(4),
        ..Default::default()
    };
    let with_video = MultimodalModelConfig::new(
        serde_json::json!({}),
        image_config.clone(),
        Some(video_config),
    );
    let without_video = MultimodalModelConfig::new(serde_json::json!({}), image_config, None);

    let temporal = |config: &MultimodalModelConfig, modality| {
        preprocessor_config_for(config, modality).temporal_patch_size
    };
    assert_eq!(temporal(&with_video, Modality::Video), Some(4));
    assert_eq!(temporal(&with_video, Modality::Image), Some(2));
    assert_eq!(temporal(&with_video, Modality::Audio), Some(2));
    assert_eq!(temporal(&without_video, Modality::Video), Some(2));
}

/// The samplers read the config the video processor is built from: the
/// checkpoint's video config when it ships one, else its shared one, so a
/// family whose reference reads its rate and frame budget from that config
/// samples a clip the way its processor groups it.
#[test]
fn video_sampling_reads_the_processors_config() {
    let model = serde_json::json!({
        "model_type": "muse_spark", "image_token_id": 1, "video_token_id": 2
    });
    let registry = ModelRegistry::new();
    let spec = registry
        .lookup(&ModelMetadata {
            model_id: "muse-spark",
            tokenizer: &NoTokenizer,
            config: &model,
        })
        .expect("a family whose sampler reads its processor config");
    let config = |fps: f64, num_frames: usize| {
        PreProcessorConfig::from_value(serde_json::json!({"fps": fps, "num_frames": num_frames}))
            .unwrap()
    };
    let shared_only = MultimodalModelConfig::new(serde_json::json!({}), config(1.0, 8), None);
    let with_video = MultimodalModelConfig::new(
        serde_json::json!({}),
        config(1.0, 8),
        Some(config(2.0, 600)),
    );

    assert_eq!(
        video_sampling(spec, &shared_only, None, None, None, None),
        (
            Some(1.0),
            FrameSampling::TemporalGroups {
                frame_factor: 2,
                max_frames: 8,
            }
        )
    );
    assert_eq!(
        video_sampling(spec, &with_video, None, None, None, None),
        (
            Some(2.0),
            FrameSampling::TemporalGroups {
                frame_factor: 2,
                max_frames: 600,
            }
        )
    );
    // A rate the engine's start states goes ahead of the config's, and a rate
    // the request states ahead of both.
    assert_eq!(
        video_sampling(spec, &with_video, None, Some(4.0), None, None).0,
        Some(4.0)
    );
    for start_fps in [None, Some(4.0)] {
        assert_eq!(
            video_sampling(spec, &with_video, None, start_fps, Some(0.5), None).0,
            Some(0.5)
        );
    }
}

/// A rate the request states outside the range a part's own rate is held to
/// is read by [`FrameSampling::UpTo`] alone, whose loader holds a rate to no
/// range; under every other placement it is no rate, and the rate of the
/// start or of the family stands, as for a request that states none.
#[test]
fn a_requests_rate_outside_a_parts_range_is_the_budget_loaders_alone() {
    let registry = ModelRegistry::new();
    let mut budgeted = 0;
    for name in registry.spec_names() {
        let config = MultimodalModelConfig::new(
            serde_json::json!({"model_type": name}),
            PreProcessorConfig::default(),
            None,
        );
        let Some(spec) = registry.lookup(&ModelMetadata {
            model_id: name,
            tokenizer: &NoTokenizer,
            config: &config.config,
        }) else {
            continue;
        };
        let read = |start, request| video_sampling(spec, &config, None, start, request, None);
        let (unstated, placement) = read(None, None);
        let budget_rule = matches!(placement, FrameSampling::UpTo { .. });
        budgeted += usize::from(budget_rule);
        for wide in [0.1, 0.19, 5.1, 10.0] {
            for start in [None, Some(4.0)] {
                let expected = if budget_rule {
                    Some(wide)
                } else {
                    start.or(unstated)
                };
                assert_eq!(
                    read(start, Some(wide)).0,
                    expected,
                    "{name}: {wide} {start:?}"
                );
            }
        }
        // Both ends of the range are a rate under every placement.
        for edge in [0.2, 5.0] {
            assert_eq!(read(Some(4.0), Some(edge)).0, Some(edge), "{name}: {edge}");
        }
    }
    assert!(budgeted > 0, "no family's placement reads a frame budget");
}

/// A count of frames the request states lowers the frame budget in force (the
/// engine start's, else the family's own) for every family sampled as
/// [`FrameSampling::UpTo`], never raises it, and moves no other placement.
#[test]
fn a_requests_frame_count_lowers_the_frame_budget_in_force() {
    let registry = ModelRegistry::new();
    let mut budgeted = 0;
    for name in registry.spec_names() {
        let config = MultimodalModelConfig::new(
            serde_json::json!({"model_type": name}),
            PreProcessorConfig::default(),
            None,
        );
        let Some(spec) = registry.lookup(&ModelMetadata {
            model_id: name,
            tokenizer: &NoTokenizer,
            config: &config.config,
        }) else {
            continue;
        };
        let placement =
            |start, request| video_sampling(spec, &config, start, None, None, request).1;
        let own = placement(None, None);
        let FrameSampling::UpTo {
            max_frames: own_budget,
        } = own
        else {
            // No budget a count lowers: no count moves the placement.
            let started = placement(Some(16), None);
            for request in [Some(1), Some(60_000)] {
                assert_eq!(placement(Some(16), request), started, "{name}: {request:?}");
            }
            continue;
        };
        budgeted += 1;
        // The rate handed to the clips is the loader's under this placement:
        // a default of the family's own would bound every clip by it.
        assert_eq!(
            video_sampling(spec, &config, None, None, None, None).0,
            None,
            "{name}"
        );

        // (the start's budget, the request's count, the budget in force)
        for (start, request, budget) in [
            (Some(16), None, 16),
            (Some(16), Some(8), 8),
            (Some(16), Some(16), 16),
            (Some(16), Some(64), 16),
            (None, Some(1), 1),
            (None, Some(60_000), own_budget.min(60_000)),
            // A start's budget of 0 keeps every frame, and a count lowers it.
            (Some(0), None, 0),
            (Some(0), Some(8), 8),
        ] {
            assert_eq!(
                placement(start, request),
                own.with_frame_budget(Some(budget)),
                "{name}: {start:?} {request:?}"
            );
        }
    }
    assert!(budgeted > 0, "no family's placement reads a frame budget");
}

#[test]
fn test_explicit_feature_ranges_keep_non_uniform_strides() {
    let replacements = vec![
        PromptReplacement::sequence(Modality::Video, "<video>", vec![7; 48]).with_feature_ranges(
            vec![
                PlaceholderRange {
                    offset: 5,
                    length: 4,
                },
                PlaceholderRange {
                    offset: 19,
                    length: 4,
                },
                PlaceholderRange {
                    offset: 40,
                    length: 4,
                },
            ],
        ),
    ];
    let expansion = ModalityExpansion {
        modality: Modality::Video,
        search_token_id: Some(100),
        placeholder_token_id: Some(7),
        replacements: &replacements,
    };

    let result = expand_tokens_for_modalities(&[1, 2, 100, 3], &[expansion]).unwrap();

    assert_eq!(result.token_ids.len(), 3 + 48);
    assert_eq!(result.bindings[0][0].structural.offset, 2);
    assert_eq!(result.bindings[0][0].structural.length, 48);
    assert_eq!(
        result.bindings[0][0].patches,
        vec![
            PlaceholderRange {
                offset: 7,
                length: 4,
            },
            PlaceholderRange {
                offset: 21,
                length: 4,
            },
            PlaceholderRange {
                offset: 42,
                length: 4,
            },
        ]
    );
}

#[test]
fn test_expand_tokens_basic() {
    let token_ids = vec![1, 2, 100, 3, 4]; // 100 is the placeholder
    let replacements = vec![PromptReplacement {
        modality: Modality::Image,
        placeholder_token: "<image>".to_string(),
        tokens: vec![50, 50, 50, 50], // Expand to 4 tokens
        feature_ranges: None,
        structural_prefix: 0,
        wrapper: None,
    }];

    let expansion = ModalityExpansion {
        modality: Modality::Image,
        search_token_id: Some(100),
        placeholder_token_id: None,
        replacements: &replacements,
    };
    let result = expand_tokens_for_modalities(&token_ids, &[expansion]).unwrap();

    assert_eq!(result.token_ids, vec![1, 2, 50, 50, 50, 50, 3, 4]);
    assert_eq!(result.bindings[0].len(), 1);
    assert_eq!(result.bindings[0][0].structural.offset, 2);
    assert_eq!(result.bindings[0][0].structural.length, 4);
    assert!(result.bindings[0][0].patches.is_empty());
}

#[test]
fn test_expand_tokens_structural_prefix_folds_leading_marker() {
    // Qwen video: the chat template emits <VS><video_pad><VE> (777, 100, 778).
    // The replacement declares structural_prefix=1, so the reported range must
    // start on the leading <VS> (offset 2, not 3) and grow by one, letting a
    // backend that scans the range for <VS> (vLLM's per-frame video mrope) find
    // it. The token stream is unchanged — the marker is not re-emitted.
    let token_ids = vec![1, 2, 777, 100, 778, 3]; // 100 is the placeholder
    let replacements = vec![PromptReplacement {
        modality: Modality::Video,
        placeholder_token: "<|video_pad|>".to_string(),
        tokens: vec![50, 50, 50], // expands to 3 video tokens
        feature_ranges: None,
        structural_prefix: 1,
        wrapper: None,
    }];

    let expansion = ModalityExpansion {
        modality: Modality::Video,
        search_token_id: Some(100),
        placeholder_token_id: None,
        replacements: &replacements,
    };
    let result = expand_tokens_for_modalities(&token_ids, &[expansion]).unwrap();

    assert_eq!(result.token_ids, vec![1, 2, 777, 50, 50, 50, 778, 3]);
    assert_eq!(result.bindings[0].len(), 1);
    // Range starts on <VS> (index 2) and covers it + the 3 video tokens.
    assert_eq!(result.bindings[0][0].structural.offset, 2);
    assert_eq!(result.bindings[0][0].structural.length, 4);
}

#[test]
fn test_expand_tokens_no_placeholder() {
    let token_ids = vec![1, 2, 3];
    let replacements = Vec::new();
    let expansion = ModalityExpansion {
        modality: Modality::Image,
        search_token_id: None,
        placeholder_token_id: None,
        replacements: &replacements,
    };
    let result = expand_tokens_for_modalities(&token_ids, &[expansion]).unwrap();

    assert_eq!(result.token_ids, vec![1, 2, 3]);
    assert!(result.bindings[0].is_empty());
}

#[test]
fn test_expand_tokens_multiple_images() {
    let token_ids = vec![1, 100, 2, 100, 3]; // Two placeholder tokens
    let replacements = vec![
        PromptReplacement {
            modality: Modality::Image,
            placeholder_token: "<image>".to_string(),
            tokens: vec![50, 50], // 2 tokens for first image
            feature_ranges: None,
            structural_prefix: 0,
            wrapper: None,
        },
        PromptReplacement {
            modality: Modality::Image,
            placeholder_token: "<image>".to_string(),
            tokens: vec![60, 60, 60], // 3 tokens for second image
            feature_ranges: None,
            structural_prefix: 0,
            wrapper: None,
        },
    ];

    let expansion = ModalityExpansion {
        modality: Modality::Image,
        search_token_id: Some(100),
        placeholder_token_id: None,
        replacements: &replacements,
    };
    let result = expand_tokens_for_modalities(&token_ids, &[expansion]).unwrap();

    assert_eq!(result.token_ids, vec![1, 50, 50, 2, 60, 60, 60, 3]);
    assert_eq!(result.bindings[0].len(), 2);
    assert_eq!(result.bindings[0][0].structural.offset, 1);
    assert_eq!(result.bindings[0][0].structural.length, 2);
    assert_eq!(result.bindings[0][1].structural.offset, 4);
    assert_eq!(result.bindings[0][1].structural.length, 3);
}

#[test]
fn image_prompt_tokens_are_the_image_replacements_alone() {
    let images = PromptReplacement::repeated_per_item(Modality::Image, "<image>", 7, &[324, 576]);
    let video = PromptReplacement::repeated_per_item(Modality::Video, "<video>", 8, &[48]);
    assert_eq!(
        image_prompt_tokens([
            (Modality::Video, video.as_slice()),
            (Modality::Image, images.as_slice()),
        ]),
        Some(900)
    );
    assert_eq!(
        image_prompt_tokens([(Modality::Video, video.as_slice())]),
        None,
        "a video's placeholders are not image tokens"
    );
    assert_eq!(image_prompt_tokens(std::iter::empty()), None);
}

/// The intermediate takes the spec's answer to whether the language model
/// reads the grid tensors: MiniMax M3's grids feed only its vision tower,
/// and Qwen2-VL keeps the default, that its positions read them.
#[test]
fn the_intermediate_carries_the_specs_answer_on_the_grids() {
    let registry = ModelRegistry::new();
    let intermediate = |model_id: &str, model_type: &str| {
        let config = serde_json::json!({ "model_type": model_type });
        let spec = registry
            .lookup(&ModelMetadata {
                model_id,
                tokenizer: &NoTokenizer,
                config: &config,
            })
            .expect("the family's spec");
        let image = Arc::new(ImageFrame::new(
            image::RgbImage::new(28, 28).into(),
            Default::default(),
            Default::default(),
            ImageSource::InlineBytes,
            model_id.to_string(),
        ));
        let part = PreparedMultimodalPart {
            preprocessed: PreprocessedEncoderInputs::new(
                ndarray::Array2::<f32>::zeros((1, 1)),
                vec![1],
                vec![(28, 28)],
            ),
            media: MediaBatch::Images(vec![image]),
            prompt_replacements: Vec::new(),
            search_token_id: None,
            placeholder_token_id: None,
            field_layouts: spec.encoder_field_layouts_for(Modality::Image),
            keep_on_cpu_keys: Vec::new(),
            encoder_input_key: None,
        };
        intermediate_of(vec![part], vec![Vec::new()], spec).expect("one image batch")
    };

    assert!(!intermediate("MiniMax-M3", "minimax_m3_vl").language_model_reads_grids());
    assert!(intermediate("Qwen2-VL-7B-Instruct", "qwen2_vl").language_model_reads_grids());
}

/// Assembly reads an audio clip for its hash alone: a clip the batch alone
/// holds reaches the intermediate with no upload and no samples, its hash,
/// source and sample rate kept; a clip held elsewhere too stays whole.
#[test]
fn an_audio_clip_reaches_the_intermediate_without_its_upload_and_samples() {
    let registry = ModelRegistry::new();
    let config = serde_json::json!({ "model_type": "qwen2_vl" });
    let spec = registry
        .lookup(&ModelMetadata {
            model_id: "Qwen2-VL-7B-Instruct",
            tokenizer: &NoTokenizer,
            config: &config,
        })
        .expect("the family's spec");
    let clip = |hash: &str| {
        Arc::new(AudioClip::new(
            Bytes::from(vec![7u8; 44]),
            DecodedAudio {
                samples: vec![0.25; 160],
                sample_rate: 16000,
            },
            AudioSource::InlineBytes,
            hash.to_string(),
        ))
    };
    let shared = clip("shared");
    let part = PreparedMultimodalPart {
        preprocessed: PreprocessedEncoderInputs::new(
            ndarray::Array2::<f32>::zeros((2, 1)),
            vec![1, 1],
            vec![(1, 1), (1, 1)],
        ),
        media: MediaBatch::Audios(vec![clip("alone"), Arc::clone(&shared)]),
        prompt_replacements: Vec::new(),
        search_token_id: None,
        placeholder_token_id: None,
        field_layouts: spec.encoder_field_layouts_for(Modality::Audio),
        keep_on_cpu_keys: Vec::new(),
        encoder_input_key: None,
    };

    let intermediate =
        intermediate_of(vec![part], vec![Vec::new()], spec).expect("one audio batch");

    let MediaBatch::Audios(clips) = &intermediate.batches()[0].media else {
        panic!("the batch stays an audio batch");
    };
    let alone = &clips[0];
    assert!(alone.raw_bytes.is_empty());
    assert!(alone.decoded.samples.is_empty());
    assert_eq!(alone.decoded.sample_rate, 16000);
    assert_eq!(alone.hash, "alone");
    assert!(matches!(alone.source, AudioSource::InlineBytes));
    assert!(Arc::ptr_eq(&clips[1], &shared));
    assert_eq!(shared.raw_bytes.len(), 44);
    assert_eq!(shared.decoded.samples.len(), 160);
}

#[test]
fn test_expand_tokens_patch_offsets_with_structural() {
    // Simulates Llama-4: placeholder expands to structural + patch tokens
    // 88=image_start, 92=patch(im_token_id), 93=separator, 89=image_end
    let token_ids = vec![1, 100, 2]; // 100 is the placeholder
    let replacements = vec![PromptReplacement {
        modality: Modality::Image,
        placeholder_token: "<image>".to_string(),
        tokens: vec![88, 92, 92, 92, 93, 92, 92, 92, 89], // start + patches + sep + patches + end
        feature_ranges: None,
        structural_prefix: 0,
        wrapper: None,
    }];

    let expansion = ModalityExpansion {
        modality: Modality::Image,
        search_token_id: Some(100),
        placeholder_token_id: Some(92),
        replacements: &replacements,
    };
    let result = expand_tokens_for_modalities(&token_ids, &[expansion]).unwrap();

    // Full structural range
    assert_eq!(result.bindings[0].len(), 1);
    assert_eq!(result.bindings[0][0].structural.offset, 1);
    assert_eq!(result.bindings[0][0].structural.length, 9);

    // Patch-only offsets: two runs of token 92
    let patch = &result.bindings[0][0].patches;
    assert_eq!(patch.len(), 2);
    assert_eq!((patch[0].offset, patch[0].length), (2, 3));
    assert_eq!((patch[1].offset, patch[1].length), (6, 3));
}

#[test]
fn test_explicit_feature_range_excludes_same_id_structural_header() {
    let replacements = vec![PromptReplacement::sequence(
        Modality::Image,
        "<|content_image|>",
        vec![200005, 200005, 200005, 200005],
    )
    .with_feature_span(1, 3)];
    let expansion = ModalityExpansion {
        modality: Modality::Image,
        search_token_id: Some(200005),
        placeholder_token_id: Some(200005),
        replacements: &replacements,
    };

    let result = expand_tokens_for_modalities(&[1, 200005, 2], &[expansion]).unwrap();

    assert_eq!(result.token_ids, vec![1, 200005, 200005, 200005, 200005, 2]);
    assert_eq!(result.bindings[0][0].structural.offset, 1);
    assert_eq!(result.bindings[0][0].structural.length, 4);
    assert_eq!(result.bindings[0][0].patches.len(), 1);
    assert_eq!(result.bindings[0][0].patches[0].offset, 2);
    assert_eq!(result.bindings[0][0].patches[0].length, 3);
}

#[test]
fn test_explicit_feature_range_must_fit_replacement() {
    let replacements = vec![
        PromptReplacement::sequence(Modality::Image, "<image>", vec![50, 50])
            .with_feature_span(1, 2),
    ];
    let expansion = ModalityExpansion {
        modality: Modality::Image,
        search_token_id: Some(100),
        placeholder_token_id: Some(50),
        replacements: &replacements,
    };

    let error = expand_tokens_for_modalities(&[100], &[expansion]).unwrap_err();
    assert!(format!("{error:#}").contains("exceeds replacement length"));
}

#[test]
fn test_expand_tokens_preserves_template_owned_audio_end() {
    // The template owns the audio end marker. Expansion preserves the
    // anchor, adds feature tokens, and must not inject another end marker.
    let audio_anchor: u32 = 100;
    let audio_placeholder: u32 = 101;
    let audio_end: u32 = 102;
    let message_end: u32 = 103;
    let token_ids = vec![1, audio_anchor, audio_end, message_end];
    let replacements = vec![PromptReplacement {
        modality: Modality::Audio,
        placeholder_token: "<audio>".to_string(),
        tokens: vec![
            audio_anchor as i32,
            audio_placeholder as i32,
            audio_placeholder as i32,
        ],
        feature_ranges: None,
        structural_prefix: 0,
        wrapper: None,
    }];

    let expansion = ModalityExpansion {
        modality: Modality::Audio,
        search_token_id: Some(audio_anchor),
        placeholder_token_id: Some(audio_placeholder),
        replacements: &replacements,
    };
    let result = expand_tokens_for_modalities(&token_ids, &[expansion]).unwrap();

    assert_eq!(
        result.token_ids,
        vec![
            1,
            audio_anchor,
            audio_placeholder,
            audio_placeholder,
            audio_end,
            message_end
        ]
    );
    assert_eq!(
        result
            .token_ids
            .iter()
            .filter(|&&token| token == audio_end)
            .count(),
        1
    );
    assert_eq!(result.bindings[0][0].patches.len(), 1);
    assert_eq!(result.bindings[0][0].patches[0].offset, 2);
    assert_eq!(result.bindings[0][0].patches[0].length, 2);
}

#[test]
fn test_expand_tokens_mixed_image_audio_offsets_follow_final_prompt() {
    let audio_anchor: u32 = 100;
    let audio_placeholder: u32 = 101;
    let audio_end: u32 = 102;
    let image_anchor: u32 = 200;
    let image_placeholder: u32 = 201;
    let message_end: u32 = 103;
    let token_ids = vec![
        1,
        audio_anchor,
        audio_end,
        message_end,
        2,
        image_anchor,
        message_end,
    ];
    let audio_replacements = vec![PromptReplacement {
        modality: Modality::Audio,
        placeholder_token: "<audio>".to_string(),
        tokens: vec![
            audio_anchor as i32,
            audio_placeholder as i32,
            audio_placeholder as i32,
        ],
        feature_ranges: None,
        structural_prefix: 0,
        wrapper: None,
    }];
    let image_replacements = vec![PromptReplacement {
        modality: Modality::Image,
        placeholder_token: "<image>".to_string(),
        tokens: vec![
            image_anchor as i32,
            image_placeholder as i32,
            image_placeholder as i32,
            image_placeholder as i32,
        ],
        feature_ranges: None,
        structural_prefix: 0,
        wrapper: None,
    }];
    let expansions = vec![
        ModalityExpansion {
            modality: Modality::Image,
            search_token_id: Some(image_anchor),
            placeholder_token_id: Some(image_placeholder),
            replacements: &image_replacements,
        },
        ModalityExpansion {
            modality: Modality::Audio,
            search_token_id: Some(audio_anchor),
            placeholder_token_id: Some(audio_placeholder),
            replacements: &audio_replacements,
        },
    ];

    let result = expand_tokens_for_modalities(&token_ids, &expansions).unwrap();

    assert_eq!(
        result.token_ids,
        vec![
            1,
            audio_anchor,
            audio_placeholder,
            audio_placeholder,
            audio_end,
            message_end,
            2,
            image_anchor,
            image_placeholder,
            image_placeholder,
            image_placeholder,
            message_end,
        ]
    );
    assert_eq!(result.bindings[0][0].structural.offset, 7);
    assert_eq!(result.bindings[0][0].structural.length, 4);
    assert_eq!(result.bindings[0][0].patches[0].offset, 8);
    assert_eq!(result.bindings[0][0].patches[0].length, 3);
    assert_eq!(result.bindings[0][0].prompt_ordinal, 1);
    assert_eq!(result.bindings[1][0].structural.offset, 1);
    assert_eq!(result.bindings[1][0].structural.length, 3);
    assert_eq!(result.bindings[1][0].patches[0].offset, 2);
    assert_eq!(result.bindings[1][0].patches[0].length, 2);
    assert_eq!(result.bindings[1][0].prompt_ordinal, 0);
}

#[test]
fn test_expand_tokens_three_modalities_follow_final_prompt() {
    let image_replacements = vec![PromptReplacement {
        modality: Modality::Image,
        placeholder_token: "<image>".to_string(),
        tokens: vec![110, 101, 111],
        feature_ranges: None,
        structural_prefix: 0,
        wrapper: None,
    }];
    let video_replacements = vec![PromptReplacement {
        modality: Modality::Video,
        placeholder_token: "<video>".to_string(),
        tokens: vec![210, 201, 201, 211],
        feature_ranges: None,
        structural_prefix: 0,
        wrapper: None,
    }];
    let audio_replacements = vec![PromptReplacement {
        modality: Modality::Audio,
        placeholder_token: "<audio>".to_string(),
        tokens: vec![310, 301, 301],
        feature_ranges: None,
        structural_prefix: 0,
        wrapper: None,
    }];
    let expansions = vec![
        ModalityExpansion {
            modality: Modality::Image,
            search_token_id: Some(100),
            placeholder_token_id: Some(101),
            replacements: &image_replacements,
        },
        ModalityExpansion {
            modality: Modality::Video,
            search_token_id: Some(200),
            placeholder_token_id: Some(201),
            replacements: &video_replacements,
        },
        ModalityExpansion {
            modality: Modality::Audio,
            search_token_id: Some(300),
            placeholder_token_id: Some(301),
            replacements: &audio_replacements,
        },
    ];

    let result = expand_tokens_for_modalities(&[300, 9, 100, 8, 200], &expansions).unwrap();

    assert_eq!(
        result.token_ids,
        vec![310, 301, 301, 9, 110, 101, 111, 8, 210, 201, 201, 211]
    );
    let image = &result.bindings[0][0];
    let video = &result.bindings[1][0];
    let audio = &result.bindings[2][0];
    assert_eq!(image.prompt_ordinal, 1);
    assert_eq!((image.structural.offset, image.patches[0].offset), (4, 5));
    assert_eq!(video.prompt_ordinal, 2);
    assert_eq!((video.structural.offset, video.patches[0].offset), (8, 9));
    assert_eq!(audio.prompt_ordinal, 0);
    assert_eq!((audio.structural.offset, audio.patches[0].offset), (0, 1));
}

#[test]
fn test_expand_tokens_more_placeholders_than_replacements() {
    // Two prompt anchors for one replacement must fail instead of silently
    // binding user/template text to the wrong media item.
    let token_ids = vec![1, 100, 2, 100, 3];
    let replacements = vec![PromptReplacement {
        modality: Modality::Image,
        placeholder_token: "<image>".to_string(),
        tokens: vec![50, 50],
        feature_ranges: None,
        structural_prefix: 0,
        wrapper: None,
    }];

    let expansion = ModalityExpansion {
        modality: Modality::Image,
        search_token_id: Some(100),
        placeholder_token_id: None,
        replacements: &replacements,
    };
    let error = expand_tokens_for_modalities(&token_ids, &[expansion]).unwrap_err();
    assert!(error.to_string().contains("Extra prompt anchor"));
}

#[test]
fn test_expand_tokens_rejects_missing_anchor() {
    let replacements = vec![PromptReplacement {
        modality: Modality::Image,
        placeholder_token: "<image>".to_string(),
        tokens: vec![50, 50],
        feature_ranges: None,
        structural_prefix: 0,
        wrapper: None,
    }];

    let expansion = ModalityExpansion {
        modality: Modality::Image,
        search_token_id: Some(100),
        placeholder_token_id: None,
        replacements: &replacements,
    };
    let error = expand_tokens_for_modalities(&[1, 2, 3], &[expansion]).unwrap_err();
    assert!(error.to_string().contains("Missing prompt anchors"));
}

#[test]
fn test_expand_tokens_rejects_shared_anchor_id() {
    let image_replacements = vec![PromptReplacement {
        modality: Modality::Image,
        placeholder_token: "<image>".to_string(),
        tokens: vec![50],
        feature_ranges: None,
        structural_prefix: 0,
        wrapper: None,
    }];
    let audio_replacements = vec![PromptReplacement {
        modality: Modality::Audio,
        placeholder_token: "<audio>".to_string(),
        tokens: vec![60],
        feature_ranges: None,
        structural_prefix: 0,
        wrapper: None,
    }];
    let expansions = [
        ModalityExpansion {
            modality: Modality::Image,
            search_token_id: Some(100),
            placeholder_token_id: Some(50),
            replacements: &image_replacements,
        },
        ModalityExpansion {
            modality: Modality::Audio,
            search_token_id: Some(100),
            placeholder_token_id: Some(60),
            replacements: &audio_replacements,
        },
    ];

    let error = expand_tokens_for_modalities(&[100, 100], &expansions).unwrap_err();
    assert!(error.to_string().contains("anchors must be unique"));
}

/// Every anchor expands the next replacement of its own modality; an anchor
/// past its replacements and an anchor two modalities share are refused, the
/// shared one naming its first holder.
#[test]
fn three_anchors_expand_apart_and_an_extra_or_shared_one_is_refused() {
    let replacement = |modality, tokens| PromptReplacement {
        modality,
        placeholder_token: String::new(),
        tokens,
        feature_ranges: None,
        structural_prefix: 0,
    };
    let images = vec![
        replacement(Modality::Image, vec![110, 111]),
        replacement(Modality::Image, vec![120]),
    ];
    let videos = vec![replacement(Modality::Video, vec![210])];
    let audios = vec![replacement(Modality::Audio, vec![310, 311, 312])];
    let expansions = [
        ModalityExpansion {
            modality: Modality::Image,
            search_token_id: Some(100),
            placeholder_token_id: None,
            replacements: &images,
        },
        ModalityExpansion {
            modality: Modality::Video,
            search_token_id: Some(200),
            placeholder_token_id: None,
            replacements: &videos,
        },
        ModalityExpansion {
            modality: Modality::Audio,
            search_token_id: Some(300),
            placeholder_token_id: None,
            replacements: &audios,
        },
    ];

    let result = expand_tokens_for_modalities(&[300, 1, 100, 200, 2, 100], &expansions).unwrap();
    assert_eq!(
        result.token_ids,
        vec![310, 311, 312, 1, 110, 111, 210, 2, 120]
    );
    let ordinals: Vec<Vec<(usize, usize)>> = result
        .bindings
        .iter()
        .map(|bindings| {
            bindings
                .iter()
                .map(|binding| (binding.item_index, binding.prompt_ordinal))
                .collect()
        })
        .collect();
    assert_eq!(
        ordinals,
        vec![vec![(0, 1), (1, 3)], vec![(0, 2)], vec![(0, 0)]]
    );

    let extra =
        expand_tokens_for_modalities(&[300, 1, 100, 300, 200, 100], &expansions).unwrap_err();
    assert_eq!(
        extra.to_string(),
        "Extra prompt anchor for audio at input token offset 3: expected 1 anchors"
    );

    let shared = [
        ModalityExpansion {
            modality: Modality::Image,
            search_token_id: Some(100),
            placeholder_token_id: None,
            replacements: &images,
        },
        ModalityExpansion {
            modality: Modality::Video,
            search_token_id: Some(200),
            placeholder_token_id: None,
            replacements: &videos,
        },
        ModalityExpansion {
            modality: Modality::Audio,
            search_token_id: Some(100),
            placeholder_token_id: None,
            replacements: &audios,
        },
    ];
    let error = expand_tokens_for_modalities(&[100], &shared).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Prompt anchor token ID 100 is shared by image and audio; anchors must be unique"
    );
}

#[test]
fn test_expand_tokens_rejects_negative_replacement_token() {
    let replacements = vec![PromptReplacement {
        modality: Modality::Image,
        placeholder_token: "<image>".to_string(),
        tokens: vec![50, -1],
        feature_ranges: None,
        structural_prefix: 0,
        wrapper: None,
    }];

    let expansion = ModalityExpansion {
        modality: Modality::Image,
        search_token_id: Some(100),
        placeholder_token_id: Some(50),
        replacements: &replacements,
    };
    let error = expand_tokens_for_modalities(&[100], &[expansion]).unwrap_err();
    assert!(error.to_string().contains("Invalid negative token ID"));
}

/// A long-side cap the request states reaches the part the gateway's own
/// pipeline fetches under the family that sizes a part by a cap, and under no
/// other: the frame the tracker hands back is sized by the aligned rule under
/// the cap there, and keeps its source size elsewhere.
#[tokio::test]
async fn a_requests_cap_sizes_the_part_fetched_under_the_family_that_reads_it() {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    use llm_multimodal::MediaContentPart;

    use crate::routers::grpc::multimodal::{
        config::MultimodalConfigRegistry, settings::MultimodalSettings,
    };

    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(image::RgbImage::new(448, 224))
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    let url = Arc::new(format!("data:image/png;base64,{}", STANDARD.encode(png)));
    let components = MultimodalComponents::new(
        Arc::new(MultimodalConfigRegistry::new()),
        None,
        None,
        &MultimodalSettings::default(),
    )
    .unwrap();
    // (model type, the size of the frame the tracker hands back)
    for (model_type, sized) in [("minimax_m3_vl", (224, 112)), ("qwen2_vl", (448, 224))] {
        let config = MultimodalModelConfig::new(
            serde_json::json!({"model_type": model_type}),
            PreProcessorConfig::default(),
            None,
        );
        let spec = components
            .model_registry
            .lookup(&ModelMetadata {
                model_id: model_type,
                tokenizer: &NoTokenizer,
                config: &config.config,
            })
            .unwrap_or_else(|| panic!("{model_type}: no spec"));
        let ctx = PlanContext {
            components: &components,
            model_id: model_type,
            model_type: Some(model_type),
            spec,
            tokenizer_id: "tok",
            model_config: &config,
            vision_processors: config.vision_processors(spec),
            image_wire_dtype: None,
            image_wire_cap: None,
            transparency: TransparencyPolicy::KeepAlpha,
            encoder_budget: None,
        };
        let plan = MediaPlan::new([MediaContentPart::ImageUrl {
            url: url.clone(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        }])
        .with_request_words(|| (None, None), || (Some(224), None));

        let fetched = fetch_media(plan, &ctx).await.unwrap();
        let size = fetched.images[0].size();
        assert_eq!((size.width, size.height), sized, "{model_type}");
    }
}

/// A count of frames the request states reaches the clips the gateway's own
/// pipeline fetches: under every family sampled as [`FrameSampling::UpTo`]
/// the one-second clip of eight frames comes back as the two frames the
/// request asks for, where the family's own budget keeps all eight. A rate
/// the request states bounds them as the engine's loader counts, and clips
/// of different frames share no hash.
#[tokio::test]
#[expect(
    clippy::print_stderr,
    reason = "a skip says so; the harness shows it under --nocapture"
)]
async fn a_requests_frame_count_samples_the_clip_the_gateway_fetches() {
    use std::num::NonZeroU16;

    use base64::{engine::general_purpose::STANDARD, Engine as _};
    use llm_multimodal::MediaContentPart;

    use crate::routers::grpc::multimodal::{
        config::MultimodalConfigRegistry, settings::MultimodalSettings,
    };

    // A clip decodes only where this process has a decoder: without one a
    // failure where the video tools are required, else a skip said on stderr.
    if let Some(why) = llm_multimodal::missing_video_decoder() {
        let required =
            std::env::var_os("SMG_REQUIRE_VIDEO_TOOLS").is_some_and(|value| !value.is_empty());
        assert!(!required, "{why}, and SMG_REQUIRE_VIDEO_TOOLS is set");
        eprintln!("{why}: skipping");
        return;
    }
    let clip = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../crates/multimodal/tests/fixtures/videos/testsrc_128x96_8fps_1s.mp4"
    ));
    let url = Arc::new(format!("data:video/mp4;base64,{}", STANDARD.encode(clip)));
    let components = MultimodalComponents::new(
        Arc::new(MultimodalConfigRegistry::new()),
        None,
        None,
        &MultimodalSettings::default(),
    )
    .unwrap();
    let mut budgeted = 0;
    for name in components.model_registry.spec_names() {
        let config = MultimodalModelConfig::new(
            serde_json::json!({"model_type": name}),
            PreProcessorConfig::default(),
            None,
        );
        let Some(spec) = components.model_registry.lookup(&ModelMetadata {
            model_id: name,
            tokenizer: &NoTokenizer,
            config: &config.config,
        }) else {
            continue;
        };
        let own = video_sampling(spec, &config, None, None, None, None).1;
        if !matches!(own, FrameSampling::UpTo { .. }) {
            continue;
        }
        budgeted += 1;
        let ctx = PlanContext {
            components: &components,
            model_id: name,
            model_type: Some(name),
            spec,
            tokenizer_id: "tok",
            model_config: &config,
            vision_processors: config.vision_processors(spec),
            image_wire_dtype: None,
            image_wire_cap: None,
            transparency: TransparencyPolicy::KeepAlpha,
            encoder_budget: None,
        };
        // (the rate and the count the request states, the frames of the clip
        // fetched): the clip is one second long, so a rate of 5 gives five of
        // its eight frames, as the engine's loader takes the smaller of its
        // count and `floor(duration x rate)`. A rate of 2 is the rate a clip
        // is sampled at when none is stated. The loader holds a rate to no
        // range: 0.1 gives no whole frame, so the one frame at least, and 7.5
        // gives seven, both outside the range a part's own rate is held to.
        let mut identities = HashMap::new();
        for (rate, count, frames) in [
            (None, None, 8),
            (Some(0.1), None, 1),
            (Some(7.5), None, 7),
            (None, NonZeroU16::new(2), 2),
            (Some(5.0), None, 5),
            (Some(5.0), NonZeroU16::new(2), 2),
            (Some(2.0), None, 2),
        ] {
            let plan = MediaPlan::new([MediaContentPart::VideoUrl {
                url: url.clone(),
                detail: None,
                uuid: None,
                fps: None,
                max_long_side_pixel: None,
            }])
            .with_request_words(|| (rate, count), || (None, None));

            let fetched = fetch_media(plan, &ctx).await.unwrap();
            assert_eq!(
                fetched.counts().video_frames,
                frames,
                "{name}: {rate:?} {count:?}"
            );
            // Clips of different frames never share the identity the caches
            // and the engine key off.
            if let Some(seen) = identities.insert(fetched.videos[0].hash.clone(), frames) {
                assert_eq!(seen, frames, "{name}: {rate:?} {count:?} shares a hash");
            }
        }
    }
    assert!(budgeted > 0, "no family's placement reads a frame budget");
}
